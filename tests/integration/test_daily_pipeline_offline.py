"""Acquisition-to-panel integration using actual strict Daily software only."""

from dataclasses import replace
from datetime import timedelta

import pytest

from asm_ml.data.contracts import InstrumentType
from asm_ml.data.pipeline import DailyDataPipeline, PipelineStatus
from unit.pipeline_fixtures import SyntheticProvider, pipeline_request, synthetic_bundle


def test_full_daily_offline_flow_preserves_raw_normalizes_validates_and_assembles():
    rows, metadata, policy = synthetic_bundle()
    provider = SyntheticProvider(rows)
    request = pipeline_request()
    result = DailyDataPipeline(provider=provider, policy=policy).execute(
        request, metadata=metadata, exceptions=(),
    )
    assert result.status is PipelineStatus.SUCCEEDED
    assert result.error_codes == ()
    assert provider.calls == [request.acquisition]
    assert result.batch.records == result.validation.records == rows
    assert len(result.validation.accepted) == len(rows) == 48
    assert result.validation.quarantine == ()
    panel = result.panel
    assert panel is not None and panel.dataset_id == request.dataset_id
    assert {row.symbol for row in panel.records if row.instrument_type is InstrumentType.STOCK} == set(policy.universe.stock_tickers)
    assert {row.symbol for row in panel.records if row.instrument_type is InstrumentType.INDEX} == set(policy.universe.market_indices)
    for symbol in policy.universe.all_tickers:
        assert panel.sessions[symbol] == policy.expected_sessions[symbol]
        assert tuple(row.trading_date for row in panel.records_for(symbol)) == policy.expected_sessions[symbol]
    assert set(result.quality["dimensions"]) == {
        "completeness", "validity", "uniqueness", "consistency",
        "temporal_continuity", "provider_coverage", "provenance_completeness",
    }
    assert set(result.quality["dimensions"].values()) == {"PASS"}
    assert result.quality["validation_report"]["totals"]["raw_count"] == 48
    assert result.quality["validation_report"]["totals"]["accepted_count"] == 48
    assert all(not sessions for sessions in result.quality["missing_sessions"].values())


def test_interleaved_instruments_keep_provider_input_order_and_independent_session_history():
    rows, metadata, policy = synthetic_bundle()
    positions = tuple(sorted(range(len(rows)), key=lambda index: (rows[index].fields["trading_date"], -index)))
    interleaved = tuple(rows[index] for index in positions)
    interleaved_metadata = tuple(metadata[index] for index in positions)
    result = DailyDataPipeline(provider=SyntheticProvider(interleaved), policy=policy).execute(
        pipeline_request(), metadata=interleaved_metadata, exceptions=(),
    )
    assert result.status is PipelineStatus.SUCCEEDED
    assert result.batch.records == result.validation.records == interleaved
    actual_keys = tuple((row.symbol, row.trading_date) for row in result.panel.records)
    assert actual_keys == tuple(sorted(actual_keys))
    for symbol in policy.universe.all_tickers:
        assert tuple(row.trading_date for row in result.panel.records_for(symbol)) == policy.expected_sessions[symbol]


def test_missing_internal_session_is_reported_and_cannot_produce_an_accepted_only_panel():
    rows, metadata, policy = synthetic_bundle()
    missing_symbol = metadata[1].symbol
    missing_date = rows[1].fields["trading_date"]
    incomplete = rows[:1] + rows[2:]
    incomplete_metadata = metadata[:1] + metadata[2:]
    result = DailyDataPipeline(provider=SyntheticProvider(incomplete), policy=policy).execute(
        pipeline_request(), metadata=incomplete_metadata, exceptions=(),
    )
    assert result.status is PipelineStatus.REJECTED
    assert result.panel is None
    assert result.validation.records == incomplete and len(incomplete) == 47
    assert missing_date in result.quality["missing_sessions"][missing_symbol]
    assert result.quality["dimensions"]["completeness"] == "FAIL"
    assert all(not (row.fields["ticker"] == missing_symbol and row.fields["trading_date"] == missing_date)
               for row in result.batch.records)


@pytest.mark.parametrize("missing_evidence", ["mapping", "availability", "calendar"])
def test_required_unknown_evidence_never_turns_into_an_assembled_dataset(missing_evidence):
    rows, metadata, policy = synthetic_bundle()
    if missing_evidence == "mapping":
        metadata = (replace(metadata[0], facts_verified=False), *metadata[1:])
    elif missing_evidence == "availability":
        provenance = replace(rows[0].provenance, available_at=None, availability_basis=None, availability_evidence=None)
        rows = (replace(rows[0], provenance=provenance), *rows[1:])
    else:
        policy = replace(policy, calendar_verified=None, calendar_evidence=None)
    result = DailyDataPipeline(provider=SyntheticProvider(rows), policy=policy).execute(
        pipeline_request(), metadata=metadata, exceptions=(),
    )
    assert result.status is PipelineStatus.REJECTED
    assert result.panel is None
    assert result.error_codes
    assert result.quality["validation_report"]["software_quality_status"] != "PASS"
    assert any(status != "PASS" for status in result.quality["dimensions"].values())
    assert result.summary["data_readiness"] == "NOT_READY"
    assert result.summary["real_readiness_eligible"] is False


def test_late_retrieval_is_rejected_without_replacing_its_clock_or_raw_evidence():
    rows, metadata, policy = synthetic_bundle()
    late_provenance = replace(rows[0].provenance, retrieved_at=policy.as_of + timedelta(microseconds=1))
    late_row = replace(rows[0], provenance=late_provenance)
    rows = (late_row, *rows[1:])
    result = DailyDataPipeline(provider=SyntheticProvider(rows), policy=policy).execute(
        pipeline_request(), metadata=metadata, exceptions=(),
    )
    assert result.status is PipelineStatus.REJECTED
    assert result.panel is None
    assert result.batch.records[0] is late_row
    assert result.batch.records[0].provenance.retrieved_at == policy.as_of + timedelta(microseconds=1)
    assert result.batch.records[0].provenance.available_at == late_provenance.available_at
    assert result.validation.quarantine


def test_available_empty_source_is_not_successful_daily_acquisition():
    _, _, policy = synthetic_bundle()
    result = DailyDataPipeline(provider=SyntheticProvider(), policy=policy).execute(
        pipeline_request(), metadata=(), exceptions=(),
    )
    assert result.status is PipelineStatus.REJECTED
    assert result.batch.records == ()
    assert result.panel is None
    assert result.error_codes
    assert result.quality["dimensions"]["completeness"] == "FAIL"
