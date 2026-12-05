"""Guarded writer/reader nodes usable in separate explicit pytest processes.

Run the writer and then reader with basetemp directories sharing a fresh parent.
Both retain the normal pre-collection data/network/subprocess isolation guard.
The test body never creates a subprocess or weakens the guard.
"""

from dataclasses import asdict
from datetime import timedelta
import json
import os

import pytest

from asm_ml.registry.artifacts import ArtifactReference, OfflineDailyArtifactStore
from asm_ml.serving.offline_daily import OfflineDailyInference
from unit.artifact_fixtures import (
    MODEL_IDS, artifact_models, generated_inputs, json_bytes, request_for,
)


def _handoff(tmp_path_factory):
    return tmp_path_factory.getbasetemp().parent / "phase4-cross-process"


def test_01_writer_saves_actual_phase3_candidates_and_predictions(artifact_models, tmp_path_factory, isolation_active):
    assert isolation_active is True
    source, request, features, models = artifact_models
    handoff = _handoff(tmp_path_factory)
    handoff.mkdir(exist_ok=False)
    store = OfflineDailyArtifactStore(handoff / "artifacts")
    recorded = {}
    for model_id in MODEL_IDS:
        reference = store.save(models.candidates[model_id], models.metadata[model_id],
                               artifact_id="fresh-" + model_id.removeprefix("asm_daily_"),
                               created_at=request.training_recorded_at + timedelta(minutes=1))
        inference_request = request_for(reference, features)
        prediction = OfflineDailyInference(store).predict(features, inference_request)
        recorded[model_id] = {
            "reference": asdict(reference), "probability_up": prediction.probability_up,
            "prediction": prediction.prediction, "content_digest": prediction.content_digest,
            "input_snapshot_id": prediction.input_snapshot_id,
            "metadata_digest": models.metadata[model_id].content_digest,
        }
    evidence = {
        "writer_pid": os.getpid(), "source_result_digest": source.content_digest,
        "input_feature_digest": features.content_digest, "models": recorded,
    }
    with (handoff / "references.json").open("xb") as stream:
        stream.write(json_bytes(evidence))
    print("PHASE4_WRITER_EVIDENCE=" + str(handoff / "references.json"))
    assert set(recorded) == set(MODEL_IDS)


def test_02_reader_loads_without_training_and_reproduces_predictions(tmp_path_factory, monkeypatch, isolation_active):
    assert isolation_active is True
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from asm_ml.forecasting import training
    from asm_ml.forecasting.modeling import DailyModelingWorkflow
    from asm_ml.registry.candidates import CandidateRegistry

    def forbidden(*args, **kwargs):
        pytest.fail("Fresh reader attempted training, preprocessing fit or model fallback")
    for owner in (Pipeline, SimpleImputer, StandardScaler, LogisticRegression,
                  KNeighborsClassifier, DecisionTreeClassifier, DecisionTreeRegressor,
                  RandomForestClassifier, GradientBoostingClassifier):
        monkeypatch.setattr(owner, "fit", forbidden)
    for owner, name in ((training, "fit_daily_candidate"), (training, "fit_asm_candidates"),
                        (training, "fit_gradient_boosting_candidate"),
                        (DailyModelingWorkflow, "execute"), (CandidateRegistry, "resolve_production")):
        monkeypatch.setattr(owner, name, forbidden)
    handoff = _handoff(tmp_path_factory)
    evidence = json.loads((handoff / "references.json").read_bytes())
    source, _, features = generated_inputs()
    assert source.content_digest == evidence["source_result_digest"]
    assert features.content_digest == evidence["input_feature_digest"]
    store = OfflineDailyArtifactStore(handoff / "artifacts")
    largest_difference = 0.0
    actual = {}
    for model_id in MODEL_IDS:
        expected = evidence["models"][model_id]
        reference = ArtifactReference(**expected["reference"])
        loaded = store.load(reference)
        assert loaded.metadata.content_digest == expected["metadata_digest"]
        prediction = OfflineDailyInference(store).predict(features, request_for(reference, features))
        difference = abs(prediction.probability_up - expected["probability_up"])
        largest_difference = max(largest_difference, difference)
        assert difference <= 1e-12
        assert prediction.prediction == expected["prediction"]
        assert prediction.input_snapshot_id == expected["input_snapshot_id"]
        assert prediction.content_digest == expected["content_digest"]
        actual[model_id] = prediction.content_digest
    reader_evidence = {
        "writer_pid": evidence["writer_pid"], "reader_pid": os.getpid(),
        "separate_process": evidence["writer_pid"] != os.getpid(),
        "max_absolute_probability_difference": largest_difference,
        "models": actual, "fit_called": False,
    }
    with (tmp_path_factory.getbasetemp() / "reader-evidence.json").open("xb") as stream:
        stream.write(json_bytes(reader_evidence))
    print("PHASE4_READER_EVIDENCE=" + str(tmp_path_factory.getbasetemp() / "reader-evidence.json"))
    assert len(actual) == 5
