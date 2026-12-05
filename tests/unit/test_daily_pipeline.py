"""Daily orchestration behavior with independent synthetic fixtures only."""

from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
from decimal import Decimal

import pytest

from asm_ml.core.errors import ContractError, ProviderError
from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.pipeline import DailyDataPipeline, PipelineStatus
from asm_ml.data.providers import ProviderBatch, ProviderStatus
from unit.pipeline_fixtures import SYMBOLS, SyntheticProvider, pipeline_request, synthetic_bundle


DIMENSIONS = frozenset({
    "completeness", "validity", "uniqueness", "consistency", "temporal_continuity",
    "provider_coverage", "provenance_completeness",
})


def _run(*, rows=None, metadata=None, policy=None, request=None, exceptions=()):
    generated_rows, generated_metadata, generated_policy = synthetic_bundle()
    provider = SyntheticProvider(generated_rows if rows is None else rows)
    pipeline = DailyDataPipeline(provider=provider, policy=generated_policy if policy is None else policy)
    request = pipeline_request() if request is None else request
    result = pipeline.execute(
        request, metadata=generated_metadata if metadata is None else metadata,
        exceptions=exceptions,
    )
    return result, provider, pipeline


def _with_fields(row, **fields):
    return RawMarketRecord(row.record_id, {**row.fields, **fields}, row.provenance)


def _issue_codes(result):
    return {issue.code for issue in result.validation.issues}


def test_valid_full_universe_reaches_panel_with_fixed_offline_governance():
    rows, metadata, policy = synthetic_bundle()
    request = pipeline_request()
    result, provider, pipeline = _run(rows=rows, metadata=metadata, policy=policy, request=request)
    assert provider.calls == [request.acquisition]
    assert result.status is PipelineStatus.SUCCEEDED
    assert result.error_codes == ()
    assert result.validation.is_valid and len(result.validation.accepted) == 48
    assert result.batch.records == rows and result.validation.records == rows
    assert result.validation.metadata == metadata
    assert result.validation.accepted_raw_indices == tuple(range(48))
    assert set(result.quality["dimensions"]) == DIMENSIONS
    assert set(result.quality["dimensions"].values()) == {"PASS"}
    assert result.quality["validation_report"]["software_quality_status"] == "PASS"
    assert set(result.quality["missing_sessions"]) == set(SYMBOLS)
    assert all(value == () for value in result.quality["missing_sessions"].values())
    assert result.panel.evidence_class is EvidenceClass.SYNTHETIC
    assert len(result.panel.records) == 48 and result.panel.real_readiness_eligible is False
    assert result.summary["real_readiness_eligible"] is False
    assert result.summary["selected_provider_id"] is None
    assert pipeline.history == (result,)


@pytest.mark.parametrize("status", [ProviderStatus.UNAVAILABLE, ProviderStatus.UNVERIFIED, ProviderStatus.BLOCKED])
def test_declared_unavailable_provider_blocks_before_dispatch(status):
    _, metadata, policy = synthetic_bundle()
    provider = SyntheticProvider(status=status)
    pipeline = DailyDataPipeline(provider=provider, policy=policy)
    result = pipeline.execute(pipeline_request(), metadata=metadata, exceptions=())
    assert result.status is PipelineStatus.BLOCKED
    assert provider.calls == [] and result.panel is None


def test_available_empty_batch_is_rejected_without_fabricating_rows():
    result, provider, _ = _run(rows=(), metadata=())
    assert provider.calls and result.status is PipelineStatus.REJECTED
    assert result.batch.status is ProviderStatus.AVAILABLE
    assert result.batch.records == () and result.panel is None
    assert "EMPTY_BATCH" in _issue_codes(result)


@pytest.mark.parametrize(("fields", "code"), [
    ({"high": 99}, "INVALID_OHLC_RELATIONSHIP"),
    ({"open": -1}, "NON_POSITIVE_PRICE"),
    ({"close": Decimal("NaN")}, "NON_NUMERIC_PRICE"),
    ({"close": Decimal("Infinity")}, "NON_NUMERIC_PRICE"),
    ({"open": None}, "MISSING_OHLC"),
    ({"volume": None}, "MISSING_VOLUME"),
    ({"volume": -1}, "NEGATIVE_VOLUME"),
    ({"close": True}, "NON_NUMERIC_PRICE"),
    ({"volume": "invalid"}, "NON_NUMERIC_VOLUME"),
])
def test_invalid_ohlcv_is_rejected_with_original_evidence_retained(fields, code):
    rows, metadata, _ = synthetic_bundle()
    changed = _with_fields(rows[0], **fields)
    supplied = (changed, *rows[1:])
    result, _, _ = _run(rows=supplied, metadata=metadata)
    assert result.status is PipelineStatus.REJECTED and result.panel is None
    assert code in _issue_codes(result)
    assert result.batch.records == supplied
    assert result.validation.records[0] is changed
    assert any(item.raw_record is changed for item in result.validation.quarantine)
    assert 0 not in result.validation.accepted_raw_indices
    assert result.quality["dimensions"]["validity"] == "FAIL"


def test_duplicate_observations_are_all_quarantined_without_deduplication():
    rows, metadata, _ = synthetic_bundle()
    supplied = (rows[0], rows[0], *rows[1:])
    facts = (metadata[0], metadata[0], *metadata[1:])
    result, _, _ = _run(rows=supplied, metadata=facts)
    assert result.status is PipelineStatus.REJECTED and result.panel is None
    assert len(result.validation.records) == 49
    assert result.validation.records[:2] == (rows[0], rows[0])
    assert "DUPLICATE_SYMBOL_DATE" in _issue_codes(result)
    assert not {0, 1}.intersection(result.validation.accepted_raw_indices)
    assert result.quality["dimensions"]["uniqueness"] == "FAIL"


def test_out_of_order_input_is_detected_before_panel_can_sort_it():
    rows, metadata, _ = synthetic_bundle()
    supplied = (rows[1], rows[0], *rows[2:])
    facts = (metadata[1], metadata[0], *metadata[2:])
    result, _, _ = _run(rows=supplied, metadata=facts)
    assert result.status is PipelineStatus.REJECTED and result.panel is None
    assert result.validation.records == supplied and result.validation.metadata == facts
    assert "OUT_OF_ORDER" in _issue_codes(result)


def test_missing_middle_session_is_explicit_and_never_filled():
    rows, metadata, policy = synthetic_bundle()
    result, _, _ = _run(rows=rows[:1] + rows[2:], metadata=metadata[:1] + metadata[2:])
    assert result.status is PipelineStatus.REJECTED and result.panel is None
    assert len(result.validation.records) == 47
    assert result.quality["missing_sessions"]["VIC"] == (policy.expected_sessions["VIC"][1],)
    assert "MISSING_TRADING_SESSION" in _issue_codes(result)
    assert result.quality["dimensions"]["completeness"] == "FAIL"
    assert result.quality["dimensions"]["temporal_continuity"] == "FAIL"


@pytest.mark.parametrize(("field", "code"), [
    ("available_at", "AVAILABILITY_AFTER_CUTOFF"),
    ("retrieved_at", "RETRIEVAL_AFTER_CUTOFF"),
])
def test_future_source_clock_cannot_become_accepted_historical_input(field, code):
    rows, metadata, policy = synthetic_bundle()
    provenance = replace(rows[0].provenance, **{field: policy.as_of + timedelta(minutes=1)})
    changed = replace(rows[0], provenance=provenance)
    result, _, _ = _run(rows=(changed, *rows[1:]), metadata=metadata)
    assert result.status is PipelineStatus.REJECTED and result.panel is None
    assert code in _issue_codes(result)


def test_unknown_availability_is_not_invented_from_retrieval():
    rows, metadata, _ = synthetic_bundle()
    changed = replace(rows[0], provenance=replace(rows[0].provenance, available_at=None))
    result, _, _ = _run(rows=(changed, *rows[1:]), metadata=metadata)
    assert result.status is not PipelineStatus.SUCCEEDED and result.panel is None
    assert "AVAILABILITY_UNKNOWN" in _issue_codes(result)
    assert result.validation.records[0].provenance.available_at is None
    assert result.quality["dimensions"]["provenance_completeness"] == "UNKNOWN"


def test_unknown_exception_review_blocks_assembly_despite_valid_observations():
    result, _, _ = _run(exceptions=None)
    assert result.validation.is_valid
    assert result.quality["validation_report"]["software_quality_status"] == "NOT_VERIFIABLE"
    assert result.status is not PipelineStatus.SUCCEEDED and result.panel is None


@pytest.mark.parametrize(("field", "code"), [
    ("run_id", "DUPLICATE_PIPELINE_RUN"),
    ("dataset_version", "DATASET_VERSION_EXISTS"),
])
def test_existing_run_or_dataset_version_is_never_replaced_or_refetched(field, code):
    result, provider, pipeline = _run()
    duplicate = replace(result.request, dataset_version="2") if field == "run_id" else replace(result.request, run_id="new-run")
    with pytest.raises(ContractError) as exc:
        pipeline.execute(duplicate, metadata=result.validation.metadata, exceptions=())
    assert exc.value.code == code
    assert len(provider.calls) == 1 and pipeline.history == (result,)


def test_new_dataset_version_is_append_only_in_history():
    first, provider, pipeline = _run()
    second_request = replace(first.request, run_id="synthetic-run-002", dataset_version="2")
    second = pipeline.execute(second_request, metadata=first.validation.metadata, exceptions=())
    assert second.status is PipelineStatus.SUCCEEDED
    assert pipeline.history == (first, second)
    assert len(provider.calls) == 2
    assert first.request.dataset_version == "1" and second.request.dataset_version == "2"
    assert first.content_digest != second.content_digest


@pytest.mark.parametrize("evidence", [EvidenceClass.REAL_MARKET, EvidenceClass.OFFLINE_DEVELOPMENT])
def test_non_synthetic_request_is_denied_before_provider_dispatch(evidence):
    rows, metadata, policy = synthetic_bundle()
    provider = SyntheticProvider(rows)
    pipeline = DailyDataPipeline(provider=provider, policy=policy)
    with pytest.raises(ContractError) as exc:
        request = replace(pipeline_request(), evidence_class=evidence)
        pipeline.execute(request, metadata=metadata, exceptions=())
    assert exc.value.code == "OFFLINE_PIPELINE_ONLY"
    assert provider.calls == [] and pipeline.history == ()


@pytest.mark.parametrize("field", ["run_id", "dataset_id", "dataset_version"])
@pytest.mark.parametrize("value", ["", "  ", None, 1])
def test_request_identity_requires_explicit_nonempty_strings(field, value):
    with pytest.raises(ContractError) as exc:
        replace(pipeline_request(), **{field: value})
    assert exc.value.code == "INVALID_PIPELINE_REQUEST"


def test_provider_identity_mismatch_is_not_relabelled():
    _, metadata, policy = synthetic_bundle()
    provider = SyntheticProvider(batch=ProviderBatch("different_synthetic_source", ProviderStatus.AVAILABLE))
    pipeline = DailyDataPipeline(provider=provider, policy=policy)
    result = pipeline.execute(pipeline_request(), metadata=metadata, exceptions=())
    assert result.status is not PipelineStatus.SUCCEEDED and result.panel is None
    assert "PIPELINE_PROVIDER_MISMATCH" in result.error_codes


@pytest.mark.parametrize("mode", ["symbol", "date", "records"])
def test_provider_response_must_fit_the_exact_acquisition_scope(mode):
    rows, metadata, _ = synthetic_bundle()
    request = pipeline_request()
    if mode == "symbol":
        acquisition = replace(request.acquisition, tickers=("VIC",))
    elif mode == "date":
        acquisition = replace(request.acquisition, start_date=request.acquisition.end_date)
    else:
        acquisition = replace(request.acquisition, max_records=len(rows) - 1)
    result, _, _ = _run(rows=rows, metadata=metadata, request=replace(request, acquisition=acquisition))
    assert result.status is not PipelineStatus.SUCCEEDED and result.panel is None
    expected = "PIPELINE_RECORD_LIMIT_EXCEEDED" if mode == "records" else "PIPELINE_SCOPE_MISMATCH"
    assert expected in result.error_codes


@pytest.mark.parametrize(("error", "code"), [
    (RuntimeError("untrusted-provider-diagnostic"), "PIPELINE_PROVIDER_FAILED"),
    (ProviderError("PROVIDER_TIMEOUT", "untrusted-provider-diagnostic"), "PROVIDER_TIMEOUT"),
])
def test_provider_failure_keeps_only_safe_stable_error_codes(error, code):
    _, metadata, policy = synthetic_bundle()
    provider = SyntheticProvider(error=error)
    pipeline = DailyDataPipeline(provider=provider, policy=policy)
    result = pipeline.execute(pipeline_request(), metadata=metadata, exceptions=())
    assert result.status is PipelineStatus.FAILED and result.panel is None
    assert result.error_codes == (code,)
    assert "untrusted-provider-diagnostic" not in repr(result.summary)
    assert "untrusted-provider-diagnostic" not in repr(result)


def test_frozen_results_and_nested_quality_cannot_be_mutated():
    result, _, pipeline = _run()
    with pytest.raises(FrozenInstanceError):
        result.status = PipelineStatus.FAILED
    with pytest.raises(TypeError):
        result.quality["dimensions"]["validity"] = "FAIL"
    with pytest.raises(TypeError):
        result.quality["validation_report"]["software_quality_status"] = "FAIL"
    with pytest.raises(TypeError):
        result.batch.records[0].fields["close"] = 0
    assert pipeline.history == (result,)


def test_identical_input_is_deterministic_and_changed_input_has_distinct_binding():
    first, _, _ = _run()
    repeated, _, _ = _run()
    assert first.request_digest == repeated.request_digest
    assert first.input_digest == repeated.input_digest
    assert first.content_digest == repeated.content_digest
    rows, metadata, _ = synthetic_bundle()
    changed, _, _ = _run(rows=(_with_fields(rows[0], close=101), *rows[1:]), metadata=metadata)
    assert changed.status is PipelineStatus.SUCCEEDED
    assert changed.request_digest == first.request_digest
    assert changed.input_digest != first.input_digest
    assert changed.content_digest != first.content_digest
