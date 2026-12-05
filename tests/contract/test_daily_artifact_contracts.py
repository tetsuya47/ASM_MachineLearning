"""Stable offline artifact boundaries preserve earlier Daily contracts."""

from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
import json

import pytest

from asm_ml.forecasting.training import ModelKind, SupplementalModelKind
from asm_ml.registry.artifacts import ArtifactReference
from asm_ml.serving.offline_daily import OfflineDailyInference
from unit.artifact_fixtures import MODEL_IDS, artifact_models, assert_code, request_for, saved_artifacts


def test_explicit_artifact_reference_is_immutable_and_versioned():
    reference = ArtifactReference("synthetic-artifact", MODEL_IDS[0], "1.0.0", "1" * 64)
    with pytest.raises(FrozenInstanceError):
        reference.artifact_id = "other"
    assert_code("ARTIFACT_REFERENCE_INVALID", lambda: replace(reference, model_version="2.0.0"))
    assert_code("ARTIFACT_REFERENCE_INVALID", lambda: replace(reference, manifest_sha256="unknown"))


def test_artifact_phase_does_not_change_the_mandatory_four_model_contract():
    assert tuple(kind.value for kind in ModelKind) == (
        "logistic_regression", "knn", "decision_tree", "random_forest",
    )
    assert tuple(kind.value for kind in SupplementalModelKind) == ("gradient_boosting",)


def test_artifact_manifest_preserves_daily_only_candidate_governance(saved_artifacts):
    for reference in saved_artifacts.references.values():
        manifest = json.loads((saved_artifacts.root / reference.artifact_id / "manifest.json").read_bytes())
        assert manifest["horizon"] == "1d"
        assert manifest["evidence_class"] == "synthetic"
        assert manifest["threshold"] == 0.5
        assert manifest["calibration"] == "none"
        assert manifest["acceptance_status"] == "OFFLINE_CANDIDATE"
        assert manifest["production_readiness"] == "BLOCKED"
        assert manifest["real_readiness_eligible"] is False
        assert manifest["model_id"] == reference.model_id
        assert manifest["model_version"] == reference.model_version


def test_inference_output_contract_has_traceability_and_no_fabricated_target(saved_artifacts):
    reference = saved_artifacts.references[MODEL_IDS[0]]
    request = request_for(reference, saved_artifacts.features)
    result = OfflineDailyInference(saved_artifacts.store).predict(saved_artifacts.features, request)
    assert result.request_id == request.request_id
    assert result.status == "predicted_offline"
    assert result.horizon == "1d"
    assert result.model_id == reference.model_id
    assert result.model_version == reference.model_version
    assert len(result.input_snapshot_id) == len(result.content_digest) == 64
    assert result.trained_through < result.prediction_as_of
    assert not hasattr(result, "target")
    assert not hasattr(result, "next_close")
    assert not hasattr(result, "accepted")
    with pytest.raises(FrozenInstanceError):
        result.prediction = 1 - result.prediction


def test_inference_request_has_no_default_latest_model_or_freshness_policy(saved_artifacts):
    reference = saved_artifacts.references[MODEL_IDS[0]]
    request = request_for(reference, saved_artifacts.features)
    assert request.reference == reference
    assert request.max_feature_age == timedelta(hours=1)
    assert_code("INVALID_INFERENCE_REQUEST", lambda: replace(request, reference=None))
    assert_code("INVALID_INFERENCE_REQUEST", lambda: replace(request, max_feature_age=None))


def test_model_identity_and_version_are_not_inferred_from_a_directory(saved_artifacts):
    reference = saved_artifacts.references[MODEL_IDS[0]]
    forged = replace(reference, model_id=MODEL_IDS[1])
    assert_code("ARTIFACT_IDENTITY_MISMATCH", lambda: saved_artifacts.store.load(forged))
