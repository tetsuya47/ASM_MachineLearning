"""Complete generated Intraday workflow with no live transport or model calls."""

from dataclasses import replace
from datetime import timedelta

import pytest

from asm_ml.core.errors import ProviderTimeoutError, ProviderUnavailableError
from asm_ml.data.panel import EvidenceClass
from asm_ml.intraday.datasets import IntradayTargetSpec
from asm_ml.intraday.features import IntradayFeatureConfig
from asm_ml.intraday.pipeline import IntradayDataPipeline
from asm_ml.intraday.schema import IntradayProviderStatus, RecordDisposition
from unit.intraday_fixtures import (
    CandleInterval, IntradayHorizon, SuppliedSessionCalendar, SyntheticIntradayProvider,
    batch_for, changed_raw, freshness_policy, raw_records, raw_without, request_for, supplied_session,
)


def _setup(*, interval=CandleInterval.ONE_MINUTE, symbols=("VIC",), market_symbol=None,
           records=None, provider=None, **changes):
    session = supplied_session()
    records = raw_records(interval=interval, session=session, symbols=symbols) if records is None else tuple(records)
    request = request_for(interval=interval, session=session, symbols=symbols)
    provider = SyntheticIntradayProvider(records) if provider is None else provider
    targets = tuple(symbol for symbol in symbols if symbol != market_symbol)
    arguments = {
        "run_id": "synthetic-intraday-integration", "dataset_id": "synthetic-intraday-dataset",
        "dataset_version": "1", "freshness_policy": freshness_policy(),
        "feature_config": IntradayFeatureConfig(targets, market_symbol=market_symbol),
        "feature_cutoffs": tuple((record.provenance.identity.symbol, record.fields["event_time"],
                                   record.fields["end_time"] + timedelta(seconds=10))
                                  for record in records if record.provenance.identity.symbol in targets),
        "target": IntradayTargetSpec(IntradayHorizon(interval, 5)),
    }
    arguments.update(changes)
    pipeline = IntradayDataPipeline(provider=provider, calendar=SuppliedSessionCalendar((session,)))
    return pipeline, provider, request, arguments


@pytest.mark.parametrize("interval", tuple(CandleInterval))
def test_generated_raw_to_quality_features_and_provisional_dataset(interval, isolation_active):
    pipeline, provider, request, arguments = _setup(interval=interval)
    result = pipeline.execute(request, **arguments)
    assert isolation_active is True
    assert result.status.value == "SUCCEEDED", result.error_codes
    assert provider.calls == [request]
    assert result.error_codes == ()
    assert result.batch.provider_id == request.provider_id
    assert result.quality.status is RecordDisposition.VALID
    assert result.quality.missing == ()
    assert len(result.features.rows) == len(result.quality.accepted)
    assert len(result.dataset.rows) == len(result.features.rows)
    assert result.dataset.features.content_digest == result.features.content_digest
    assert result.features.quality_digest == result.quality.content_digest
    assert result.dataset.feature_version == "intraday-features-v1"
    assert result.dataset.horizon == f"intraday:{interval.value}:5bars"
    assert result.dataset.target_spec.status == "PROVISIONAL"
    assert result.dataset.target_spec.production_approved is False
    assert all(row.target is None for row in result.dataset.rows)
    assert result.data_readiness == "NOT_READY"
    assert result.production_readiness == "BLOCKED"
    assert result.real_readiness_eligible is False
    for row in result.features.rows:
        assert all(source.raw_record.provenance.lineage.raw_record_digest is not None for source in row.dependencies)
        assert all(source.candle.available_at <= row.decision_at for source in row.dependencies)


def test_pipeline_optional_market_context_keeps_index_as_dependency_only():
    pipeline, _, request, arguments = _setup(symbols=("VIC", "VNINDEX"), market_symbol="VNINDEX")
    result = pipeline.execute(request, **arguments)
    assert result.status.value == "SUCCEEDED", result.error_codes
    assert {row.symbol for row in result.features.rows} == {"VIC"}
    position = result.features.names.index("market_return")
    assert any(row.values[position] is not None for row in result.features.rows)
    assert any(source.candle.symbol == "VNINDEX" for row in result.features.rows for source in row.dependencies)


def test_pipeline_rejects_bad_raw_without_constructing_feature_or_dataset():
    records = list(raw_records())
    records[0] = raw_without(records[0], "close")
    pipeline, provider, request, arguments = _setup(records=records)
    result = pipeline.execute(request, **arguments)
    assert result.status.value == "REJECTED"
    assert provider.calls == [request]
    assert result.quality.rejected
    assert result.features is None and result.dataset is None
    assert result.error_codes


def test_pipeline_quarantines_missing_intervals_without_filling_or_model_fallback():
    records = raw_records()
    records = records[:3] + records[4:]
    pipeline, _, request, arguments = _setup(records=records)
    result = pipeline.execute(request, **arguments)
    assert result.status.value == "QUARANTINED"
    assert result.quality.missing
    assert result.features is None and result.dataset is None
    assert result.data_readiness == "NOT_READY" and result.production_readiness == "BLOCKED"


def test_open_raw_candle_cannot_supply_final_close_to_features():
    records = list(raw_records())
    records[-1] = changed_raw(records[-1], closed=False)
    pipeline, _, request, arguments = _setup(records=records)
    result = pipeline.execute(request, **arguments)
    assert result.status.value == "QUARANTINED"
    assert result.features is None and result.dataset is None
    assert "INTRADAY_OPEN_CANDLE" in result.error_codes


@pytest.mark.parametrize("status", [
    IntradayProviderStatus.BLOCKED, IntradayProviderStatus.UNVERIFIED,
    IntradayProviderStatus.UNAVAILABLE, IntradayProviderStatus.FAILED, IntradayProviderStatus.TIMEOUT,
])
def test_non_available_provider_is_blocked_before_any_fetch(status):
    provider = SyntheticIntradayProvider(status=status)
    pipeline, _, request, arguments = _setup(provider=provider)
    result = pipeline.execute(request, **arguments)
    assert result.status.value == "BLOCKED"
    assert provider.calls == []
    assert result.batch is None and result.features is None and result.dataset is None


@pytest.mark.parametrize("error,expected_code", [
    (ProviderTimeoutError(), "PROVIDER_TIMEOUT"),
    (ProviderUnavailableError(), "PROVIDER_UNAVAILABLE"),
])
def test_typed_provider_failure_has_explicit_code_without_empty_success(error, expected_code):
    provider = SyntheticIntradayProvider(error=error)
    pipeline, _, request, arguments = _setup(provider=provider)
    result = pipeline.execute(request, **arguments)
    assert result.status.value in {"BLOCKED", "FAILED"}
    assert provider.calls == [request]
    assert expected_code in result.error_codes
    assert result.features is None and result.dataset is None


def test_unexpected_provider_failure_does_not_expose_original_message():
    provider = SyntheticIntradayProvider(error=RuntimeError("synthetic-internal-provider-detail"))
    pipeline, _, request, arguments = _setup(provider=provider)
    result = pipeline.execute(request, **arguments)
    assert result.status.value == "FAILED"
    assert result.error_codes
    assert "synthetic-internal-provider-detail" not in repr(result)
    assert result.batch is None and result.dataset is None


@pytest.mark.parametrize("field,value", [("provider_id", "other-source"), ("request_id", "other-request")])
def test_response_scope_conflicts_are_not_accepted(field, value):
    records = raw_records()
    request = request_for()
    batch = replace(batch_for(records, request), **{field: value})
    provider = SyntheticIntradayProvider(batch=batch)
    pipeline, _, request, arguments = _setup(provider=provider)
    result = pipeline.execute(request, **arguments)
    assert result.status.value in {"QUARANTINED", "FAILED", "BLOCKED"}
    assert result.features is None and result.dataset is None
    assert result.error_codes


def test_non_synthetic_provider_is_blocked_before_execution():
    provider = SyntheticIntradayProvider(evidence_class=EvidenceClass.REAL_MARKET)
    pipeline, _, request, arguments = _setup(provider=provider)
    result = pipeline.execute(request, **arguments)
    assert result.status.value == "BLOCKED"
    assert provider.calls == []
    assert result.quality is None and result.features is None and result.dataset is None


def test_missing_explicit_session_is_blocked_without_calendar_discovery():
    pipeline, provider, request, arguments = _setup()
    result = pipeline.execute(replace(request, session_id="not-supplied"), **arguments)
    assert result.status.value in {"BLOCKED", "FAILED", "REJECTED"}
    assert provider.calls == []
    assert result.error_codes
    assert result.features is None and result.dataset is None


def test_identical_synthetic_workflow_has_reproducible_bound_result_digest():
    first_pipeline, _, request, arguments = _setup()
    second_pipeline, _, _, _ = _setup()
    first = first_pipeline.execute(request, **arguments)
    second = second_pipeline.execute(request, **arguments)
    assert first.status.value == second.status.value == "SUCCEEDED"
    assert first.content_digest == second.content_digest
    assert first.features.content_digest == second.features.content_digest
    assert first.dataset.content_digest == second.dataset.content_digest


def test_horizon_interval_mismatch_is_blocked_before_provider_fetch():
    pipeline, provider, request, arguments = _setup()
    arguments["target"] = IntradayTargetSpec(IntradayHorizon(CandleInterval.FIVE_MINUTES, 5))
    result = pipeline.execute(request, **arguments)
    assert result.status.value == "BLOCKED"
    assert provider.calls == []
    assert result.error_codes == ("INTRADAY_DATASET_SCHEMA_MISMATCH",)


def test_unknown_provider_error_code_and_message_are_not_exposed():
    from asm_ml.core.errors import ProviderError

    provider = SyntheticIntradayProvider(error=ProviderError("synthetic-private-code", "synthetic-private-message"))
    pipeline, _, request, arguments = _setup(provider=provider)
    result = pipeline.execute(request, **arguments)
    assert result.status.value == "FAILED"
    assert result.error_codes == ("INTRADAY_PROVIDER_FAILED",)
    assert "synthetic-private" not in repr(result)


@pytest.mark.parametrize("code", ["synthetic-private-detail", "synthetic/private/detail"])
def test_unknown_calendar_error_code_is_sanitized_before_fetch(code):
    from asm_ml.core.errors import ContractError
    from asm_ml.intraday.calendar import SessionCalendar

    class FailingCalendar(SessionCalendar):
        def get_session(self, session_id):
            raise ContractError(code, "synthetic-private-message")

    _, provider, request, arguments = _setup()
    pipeline = IntradayDataPipeline(provider=provider, calendar=FailingCalendar())
    result = pipeline.execute(request, **arguments)
    assert result.status.value == "BLOCKED"
    assert result.error_codes == ("INTRADAY_CALENDAR_FAILED",)
    assert provider.calls == []
    assert "synthetic-private" not in repr(result)
