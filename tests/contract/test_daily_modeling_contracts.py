"""Offline Daily modeling lineage, metadata and resource boundary contracts."""

import builtins
from dataclasses import FrozenInstanceError, replace
import io
import os
import socket

import pytest

from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.forecasting.modeling import DailyModelingWorkflow, ModelingStatus
from asm_ml.forecasting.training import ModelKind, SupplementalModelKind
from unit.modeling_fixtures import make_source, modeling_request


@pytest.fixture(scope="module")
def modeled():
    source = make_source()
    request = modeling_request(source)
    result = DailyModelingWorkflow().execute(source, request)
    assert result.status is ModelingStatus.SUCCEEDED, result.error_codes
    return source, request, result


def test_metadata_binds_exact_pipeline_version_train_manifest_and_heldout_evaluation(modeled):
    source, request, result = modeled
    assert result.source_result_digest == source.content_digest
    assert result.request == request
    for model_id, metadata in result.metadata.items():
        manifest = result.candidates[model_id].manifest
        assert metadata.model_id == manifest.model_id == model_id
        assert metadata.model_version == manifest.model_version == "1.0.0"
        assert metadata.dataset_id == manifest.dataset_id == source.request.dataset_id
        assert metadata.dataset_version == source.request.dataset_version
        assert metadata.pipeline_run_id == source.request.run_id
        assert metadata.pipeline_result_digest == source.content_digest
        assert metadata.pipeline_input_digest == source.input_digest
        assert metadata.feature_version == manifest.feature_version == result.dataset.train.feature_version
        assert metadata.schema_digest == manifest.schema_digest == result.dataset.train.schema_digest
        assert metadata.train_partition_digest == manifest.train_digest == result.dataset.train.content_digest
        assert metadata.manifest_digest == manifest.content_digest
        assert metadata.training_recorded_at == request.training_recorded_at
        assert metadata.trained_through == manifest.trained_through
        assert metadata.trained_through <= metadata.training_recorded_at
        assert manifest.panel_digest == source.panel.content_digest
        assert manifest.lineage == result.dataset.train.lineage
        for role in ("validation", "test"):
            partition = getattr(result.dataset, role)
            prediction = result.predictions[model_id][role]
            report = result.evaluations[model_id][role]
            assert metadata.evaluation_digests[role] == report.content_digest
            assert report.model_manifest_digest == manifest.content_digest
            assert report.prediction_digest == prediction.content_digest
            assert report.partition_digest == prediction.partition_digest == partition.content_digest
            assert report.panel_digest == source.panel.content_digest
            assert report.training_lineage == manifest.lineage
            assert report.evaluation_lineage == partition.lineage
            assert report.evaluation_as_of == request.evaluation_as_of


def test_result_metadata_and_nested_reports_are_immutable_without_gate_promotion(modeled):
    _, _, result = modeled
    model_id = next(iter(result.metadata))
    with pytest.raises(FrozenInstanceError):
        result.source_result_digest = "f" * 64
    with pytest.raises(FrozenInstanceError):
        result.metadata[model_id].dataset_version = "overwritten"
    with pytest.raises(TypeError):
        result.metadata["invented-model"] = result.metadata[model_id]
    with pytest.raises(TypeError):
        result.evaluations[model_id]["test"] = result.evaluations[model_id]["validation"]
    with pytest.raises(TypeError):
        result.class_counts["train"]["0"] = -1
    assert result.summary["data_readiness"] == "NOT_READY"
    assert result.summary["selected_provider_id"] is None
    assert result.summary["real_readiness_eligible"] is False
    assert result.summary["selected_model_id"] is None
    assert result.summary["production_runtime"] == "BLOCKED"


def test_supplemental_gradient_boosting_does_not_change_the_four_mandatory_model_kinds(modeled):
    assert {kind.value for kind in ModelKind} == {
        "logistic_regression", "knn", "decision_tree", "random_forest",
    }
    assert {kind.value for kind in SupplementalModelKind} == {"gradient_boosting"}
    result = modeled[2]
    assert set(result.candidates) == {
        "asm_daily_logistic_regression", "asm_daily_knn", "asm_daily_decision_tree",
        "asm_daily_random_forest", "asm_daily_gradient_boosting",
    }
    assert all(candidate.manifest.acceptance_status == "OFFLINE_CANDIDATE"
               for candidate in result.candidates.values())


def test_execution_needs_no_provider_factory_environment_io_oof_or_master_model(modeled, monkeypatch):
    import asm_ml.config as config
    import asm_ml.config.loader as loader
    import asm_ml.data.providers as providers
    import asm_ml.forecasting as forecasting
    import asm_ml.forecasting.oof as oof
    import asm_ml.forecasting.stacking as stacking

    # The module fixture has exercised real fit/evaluation before application
    # resource hooks are forbidden, so optional dependency import I/O is separate.
    source, request, _ = modeled
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(True)
        pytest.fail("Daily baseline modeling must not acquire data, access resources or execute a master model")

    with monkeypatch.context() as isolated:
        isolated.setattr(config, "load_config", forbidden)
        isolated.setattr(loader, "load_config", forbidden)
        isolated.setattr(providers, "create_controlled_daily_provider", forbidden)
        isolated.setattr(providers, "create_vn_market_data_provider", forbidden)
        isolated.setattr(forecasting, "generate_daily_oof", forbidden)
        isolated.setattr(forecasting, "fit_meta_candidate", forbidden)
        isolated.setattr(oof, "generate_daily_oof", forbidden)
        isolated.setattr(stacking, "fit_meta_candidate", forbidden)
        isolated.setattr(builtins, "open", forbidden)
        isolated.setattr(io, "open", forbidden)
        isolated.setattr(os, "getenv", forbidden)
        isolated.setattr(socket, "create_connection", forbidden)
        isolated.setattr(socket, "getaddrinfo", forbidden)
        result = DailyModelingWorkflow().execute(source, request)
    assert calls == []
    assert result.status is ModelingStatus.SUCCEEDED, result.error_codes
    assert result.source_result_digest == source.content_digest


def test_changed_pipeline_digest_cannot_be_treated_as_verified_modeling_input(modeled):
    source, request, _ = modeled
    tampered = replace(source)
    object.__setattr__(tampered, "content_digest", "f" * 64)
    assert canonical_digest(tampered.request) == tampered.request_digest
    result = DailyModelingWorkflow().execute(tampered, request)
    assert result.status is ModelingStatus.BLOCKED
    assert result.error_codes
    assert not result.candidates


def test_evaluation_cannot_precede_future_heldout_target_availability(modeled):
    source, request, accepted = modeled
    last_decision = max(sample.feature_decision_at for sample in accepted.dataset.test.samples)
    assert max(sample.target_available_at for sample in accepted.dataset.test.samples) > last_decision
    result = DailyModelingWorkflow().execute(source, replace(request, evaluation_as_of=last_decision))
    assert result.status is ModelingStatus.BLOCKED
    assert result.error_codes
    assert not result.candidates
