"""Intraday-only contracts and offline side-effect boundaries."""

import builtins
from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
import io
import os
import socket

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import EvidenceClass
from asm_ml.intraday.datasets import IntradayTargetSpec, build_intraday_dataset
from asm_ml.intraday.features import IntradayFeatureConfig, build_intraday_features
from asm_ml.intraday.pipeline import IntradayDataPipeline
from asm_ml.intraday.schema import IntradayProviderStatus
from unit.intraday_fixtures import (
    CandleInterval, IntradayHorizon, SuppliedSessionCalendar, SyntheticIntradayProvider,
    feature_cutoffs, feature_fixture, freshness_policy, raw_records, request_for, supplied_session,
)


def _pipeline_inputs():
    session = supplied_session()
    records = raw_records(session=session)
    provider = SyntheticIntradayProvider(records)
    request = request_for(session=session)
    cutoffs = tuple((record.provenance.identity.symbol, record.fields["event_time"],
                      record.fields["end_time"] + timedelta(seconds=10)) for record in records)
    arguments = {
        "run_id": "synthetic-contract-run", "dataset_id": "synthetic-intraday-dataset",
        "dataset_version": "1", "freshness_policy": freshness_policy(),
        "feature_config": IntradayFeatureConfig(("VIC",)), "feature_cutoffs": cutoffs,
        "target": IntradayTargetSpec(IntradayHorizon(CandleInterval.ONE_MINUTE, 5)),
    }
    pipeline = IntradayDataPipeline(provider=provider, calendar=SuppliedSessionCalendar((session,)))
    return pipeline, provider, request, arguments


def test_pipeline_needs_no_environment_config_files_network_or_model_runtime(monkeypatch):
    pipeline, provider, request, arguments = _pipeline_inputs()
    from asm_ml.config import loader
    from asm_ml.forecasting import training
    from asm_ml.serving.offline_daily import OfflineDailyInference

    def forbidden(*args, **kwargs):
        pytest.fail("Synthetic Intraday workflow attempted external I/O, environment lookup or model execution")
    with monkeypatch.context() as isolated:
        for owner, name in ((builtins, "open"), (io, "open"), (os, "getenv"),
                            (socket, "getaddrinfo"), (socket, "create_connection"),
                            (loader, "load_config"), (training, "fit_daily_candidate"),
                            (training, "fit_asm_candidates"), (training, "fit_gradient_boosting_candidate"),
                            (OfflineDailyInference, "predict")):
            isolated.setattr(owner, name, forbidden)
        result = pipeline.execute(request, **arguments)
    assert result.status.value == "SUCCEEDED"
    assert provider.calls == [request]
    assert result.real_readiness_eligible is False
    assert result.data_readiness == "NOT_READY"
    assert result.production_readiness == "BLOCKED"


def test_intraday_dataset_cannot_substitute_daily_feature_or_horizon_namespaces():
    from asm_ml.features.daily import FeatureConfig

    features, _, _, _, _, _ = feature_fixture()
    with pytest.raises(ContractError):
        IntradayTargetSpec("1d")
    with pytest.raises(ContractError):
        build_intraday_dataset(
            features, IntradayTargetSpec(IntradayHorizon(CandleInterval.FIVE_MINUTES, 1)),
            dataset_id="different-interval", dataset_version="1")
    assert FeatureConfig().schema_version == "1.0.0"
    assert features.feature_version == "intraday-features-v1"


def test_intraday_contracts_preserve_legacy_import_type_identities():
    from asm_ml import intraday
    from asm_ml.intraday import contracts

    assert intraday.CandleInterval is contracts.CandleInterval
    assert intraday.IntradayCandle is contracts.IntradayCandle
    assert intraday.IntradayHorizon is contracts.IntradayHorizon
    assert intraday.build_intraday_snapshot is contracts.build_intraday_snapshot


def test_pipeline_outputs_are_immutable_and_do_not_promote_readiness():
    pipeline, _, request, arguments = _pipeline_inputs()
    result = pipeline.execute(request, **arguments)
    assert result.status.value == "SUCCEEDED"
    assert result.dataset.status == "UNLABELED_PROVISIONAL"
    assert all(row.target is None for row in result.dataset.rows)
    assert all(row.target_status == "NOT_COMPUTED_PROVISIONAL" for row in result.dataset.rows)
    assert result.real_readiness_eligible is False
    with pytest.raises(FrozenInstanceError):
        result.data_readiness = "READY"


def test_declared_unverified_provider_cannot_be_mistaken_for_available():
    pipeline, provider, request, arguments = _pipeline_inputs()
    provider._status = IntradayProviderStatus.UNVERIFIED
    result = pipeline.execute(request, **arguments)
    assert result.status.value == "BLOCKED"
    assert provider.calls == []
    assert result.features is None and result.dataset is None


def test_non_synthetic_provider_evidence_is_blocked_before_fetch():
    pipeline, provider, request, arguments = _pipeline_inputs()
    provider._evidence_class = EvidenceClass.REAL_MARKET
    result = pipeline.execute(request, **arguments)
    assert result.status.value == "BLOCKED"
    assert provider.calls == []
    assert result.error_codes
