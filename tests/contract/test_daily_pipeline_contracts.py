"""Daily pipeline contracts over declared synthetic inputs, without external I/O."""

import builtins
from dataclasses import FrozenInstanceError, replace
import importlib
import io
import os
import socket
import sys

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.lineage import SERIES_IDENTITY_FIELDS, checked_source_lineage, lineage_digest
from asm_ml.data.pipeline import DailyDataPipeline, DailyPipelineRequest, PipelineStatus
from asm_ml.data.readiness.evidence import canonical_digest
from unit.pipeline_fixtures import SyntheticProvider, pipeline_request, synthetic_bundle


def test_pipeline_import_and_execution_need_no_configuration_factory_environment_or_io(monkeypatch):
    """Application I/O is forbidden; Python's source import loader is unchanged."""
    import asm_ml.config as config
    import asm_ml.config.loader as loader
    import asm_ml.data as parent
    import asm_ml.data.providers as providers

    rows, metadata, policy = synthetic_bundle()
    supplied = pipeline_request()
    provider = SyntheticProvider(rows)
    name = "asm_ml.data.pipeline"
    original = sys.modules[name]
    previous_attribute = getattr(parent, "pipeline")
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(True)
        pytest.fail("Daily offline pipeline must not load configuration, environment or external resources")

    try:
        with monkeypatch.context() as isolated:
            isolated.delitem(sys.modules, name)
            isolated.setattr(config, "load_config", forbidden)
            isolated.setattr(loader, "load_config", forbidden)
            isolated.setattr(providers, "create_controlled_daily_provider", forbidden)
            isolated.setattr(providers, "create_vn_market_data_provider", forbidden)
            isolated.setattr(builtins, "open", forbidden)
            isolated.setattr(io, "open", forbidden)
            isolated.setattr(os, "getenv", forbidden)
            isolated.setattr(socket, "create_connection", forbidden)
            isolated.setattr(socket, "getaddrinfo", forbidden)
            module = importlib.import_module(name)
            request = module.DailyPipelineRequest(
                supplied.run_id, supplied.dataset_id, supplied.dataset_version,
                supplied.acquisition, supplied.evidence_class,
            )
            result = module.DailyDataPipeline(provider=provider, policy=policy).execute(
                request, metadata=metadata, exceptions=(),
            )
            assert result.status is module.PipelineStatus.SUCCEEDED
    finally:
        sys.modules[name] = original
        parent.pipeline = previous_attribute
    assert calls == []
    assert provider.calls == [supplied.acquisition]


def test_normalized_pipeline_output_retains_full_identity_and_exact_raw_binding():
    rows, metadata, policy = synthetic_bundle()
    result = DailyDataPipeline(provider=SyntheticProvider(rows), policy=policy).execute(
        pipeline_request(), metadata=metadata, exceptions=(),
    )
    assert result.status is PipelineStatus.SUCCEEDED
    assert result.validation.records == rows
    assert result.batch.records == rows
    assert len(result.panel.records) == len(rows)
    normalized = {(row.symbol, row.trading_date): row for row in result.panel.records}
    for raw, supplied_metadata in zip(rows, metadata):
        record = normalized[supplied_metadata.symbol, raw.fields["trading_date"]]
        lineage = record.lineage
        assert len(SERIES_IDENTITY_FIELDS) == 17
        assert lineage.identity.series_identity == supplied_metadata.series_identity
        assert lineage.raw_record_id == raw.record_id
        assert lineage.raw_record_digest == lineage_digest({
            "record_id": raw.record_id, "fields": raw.fields,
            "provenance": raw.provenance, "schema_version": raw.schema_version,
        })
        assert lineage.provenance == raw.provenance
        assert lineage.event_time is None
        assert lineage.finalized_at == supplied_metadata.finalized_at
        assert record.trading_date == raw.fields["trading_date"]
    assert checked_source_lineage(result.panel.lineage) == result.panel.lineage
    assert result.panel.lineage_status == "COMPLETE"


def test_request_dataset_version_and_supplied_input_are_bound_separately():
    rows, metadata, policy = synthetic_bundle()
    request = pipeline_request()

    def execute(selected_request, selected_rows=rows, selected_metadata=metadata):
        return DailyDataPipeline(provider=SyntheticProvider(selected_rows), policy=policy).execute(
            selected_request, metadata=selected_metadata, exceptions=(),
        )

    first = execute(request)
    repeated = execute(request)
    versioned = execute(replace(request, dataset_version="2"))
    changed_rows = (replace(rows[0], fields={**rows[0].fields, "close": 106}), *rows[1:])
    changed = execute(request, changed_rows)
    assert all(result.status is PipelineStatus.SUCCEEDED for result in (first, repeated, versioned, changed))
    assert first.request_digest == repeated.request_digest
    assert first.input_digest == repeated.input_digest
    assert first.content_digest == repeated.content_digest
    assert versioned.request.dataset_version == "2"
    assert first.request_digest != versioned.request_digest
    assert first.content_digest != versioned.content_digest
    assert first.input_digest != changed.input_digest
    assert first.content_digest != changed.content_digest
    assert changed.panel.lineage.content_digest != first.panel.lineage.content_digest


def test_execution_history_quality_and_request_are_immutable_and_do_not_promote_gates():
    rows, metadata, policy = synthetic_bundle()
    request = pipeline_request()
    pipeline = DailyDataPipeline(provider=SyntheticProvider(rows), policy=policy)
    result = pipeline.execute(request, metadata=metadata, exceptions=())
    assert pipeline.history == (result,)
    assert isinstance(pipeline.history, tuple)
    with pytest.raises(FrozenInstanceError):
        request.dataset_version = "overwritten"
    with pytest.raises(FrozenInstanceError):
        result.request = replace(request, dataset_version="overwritten")
    with pytest.raises(TypeError):
        result.quality["dimensions"]["validity"] = "FAIL"
    summary = result.summary
    assert summary["data_readiness"] == "NOT_READY"
    assert summary["real_readiness_eligible"] is False
    assert summary["selected_provider_id"] is None
    assert result.panel.real_readiness_eligible is False
    assert result.validation.real_readiness_eligible is False


def test_pipeline_request_uses_the_existing_daily_acquisition_contract():
    request = pipeline_request()
    assert isinstance(request, DailyPipelineRequest)
    assert request.acquisition.start_date <= request.acquisition.end_date
    assert request.acquisition.max_records == 1000
    assert len(request.acquisition.tickers) == 16
    assert request.evidence_class.value == "synthetic"


@pytest.mark.parametrize("tamper", ["request", "panel", "request_digest", "input_digest"])
def test_successful_result_rejects_reconstructed_request_panel_or_digest_mismatch(tamper):
    rows, metadata, policy = synthetic_bundle()
    result = DailyDataPipeline(provider=SyntheticProvider(rows), policy=policy).execute(
        pipeline_request(), metadata=metadata, exceptions=(),
    )
    assert result.status is PipelineStatus.SUCCEEDED
    changes = {
        "request": {"request": replace(result.request, run_id="another-synthetic-run")},
        "panel": {"panel": replace(result.panel, dataset_id="another-synthetic-dataset")},
        "request_digest": {"request_digest": ""},
        "input_digest": {"input_digest": None},
    }
    with pytest.raises(ContractError) as rejected:
        replace(result, **changes[tamper])
    assert rejected.value.code == "INVALID_PIPELINE_RESULT"


def test_rejected_history_detaches_mutable_malformed_metadata_without_repairing_it():
    rows, metadata, policy = synthetic_bundle()
    malformed_exchange = [metadata[0].exchange]
    supplied_metadata = (replace(metadata[0], exchange=malformed_exchange), *metadata[1:])
    pipeline = DailyDataPipeline(provider=SyntheticProvider(rows), policy=policy)
    result = pipeline.execute(pipeline_request(), metadata=supplied_metadata, exceptions=())
    assert result.status is PipelineStatus.REJECTED
    assert result.panel is None
    original_exchange = tuple(result.validation.metadata[0].exchange)
    original_validation_digest = canonical_digest(result.validation)
    original_result_digest = result.content_digest

    malformed_exchange.append("caller-change-after-execution")
    assert tuple(result.validation.metadata[0].exchange) == original_exchange
    assert original_exchange == (metadata[0].exchange,)
    assert canonical_digest(result.validation) == original_validation_digest
    assert result.content_digest == original_result_digest
    assert pipeline.history == (result,)
    assert result.validation.quarantine


def test_caller_owned_universe_lists_cannot_change_the_constructed_pipeline_scope():
    rows, metadata, policy = synthetic_bundle()
    stocks = list(policy.universe.stock_tickers)
    indices = list(policy.universe.market_indices)
    expected_stocks, expected_indices = tuple(stocks), tuple(indices)
    caller_universe = replace(policy.universe, stock_tickers=stocks, market_indices=indices)
    supplied_policy = replace(policy, universe=caller_universe)
    provider = SyntheticProvider(rows)
    pipeline = DailyDataPipeline(provider=provider, policy=supplied_policy)
    request = pipeline_request()

    stocks.clear()
    indices.clear()
    result = pipeline.execute(request, metadata=metadata, exceptions=())
    assert result.status is PipelineStatus.SUCCEEDED
    assert result.panel.universe.stock_tickers == expected_stocks
    assert result.panel.universe.market_indices == expected_indices
    assert provider.calls == [request.acquisition]
