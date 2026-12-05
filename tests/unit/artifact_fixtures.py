"""Generated Phase 2/3 inputs and bounded temporary Phase 4 artifacts only."""

from dataclasses import replace
from datetime import timedelta
from functools import lru_cache
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.features import build_daily_features
from asm_ml.forecasting.modeling import DailyModelingWorkflow, ModelingStatus
from asm_ml.registry.artifacts import ArtifactReference, OfflineDailyArtifactStore
from asm_ml.serving.offline_daily import DailyInferenceRequest
from unit.modeling_fixtures import make_source, modeling_request


MODEL_IDS = (
    "asm_daily_logistic_regression", "asm_daily_knn", "asm_daily_decision_tree",
    "asm_daily_random_forest", "asm_daily_gradient_boosting",
)


@lru_cache(maxsize=1)
def generated_inputs():
    # Dates are supplied generated fixture sessions, never an exchange calendar.
    source = make_source(count=24, dataset_id="synthetic-phase4-source")
    request = modeling_request(source, run_id="synthetic-phase4-modeling")
    return source, request, build_daily_features(source.panel, request.feature_config)


@lru_cache(maxsize=1)
def generated_models():
    source, request, features = generated_inputs()
    result = DailyModelingWorkflow().execute(source, request)
    assert result.status is ModelingStatus.SUCCEEDED, result.error_codes
    assert tuple(sorted(result.candidates)) == tuple(sorted(MODEL_IDS))
    return source, request, features, result


@pytest.fixture(scope="session")
def artifact_models():
    return generated_models()


def request_for(reference, features, **changes):
    row = max((item for item in features.rows if item.symbol == "VIC"),
              key=lambda item: item.trading_date)
    values = {
        "reference": reference, "symbol": row.symbol, "trading_date": row.trading_date,
        "prediction_as_of": max(row.available_at, row.latest_retrieved_at) + timedelta(minutes=15),
        "max_feature_age": timedelta(hours=1), "request_id": "synthetic-phase4-prediction",
    }
    values.update(changes)
    return DailyInferenceRequest(**values)


@pytest.fixture(scope="session")
def saved_artifacts(artifact_models, tmp_path_factory):
    source, request, features, result = artifact_models
    root = tmp_path_factory.mktemp("phase4-saved")
    store = OfflineDailyArtifactStore(root)
    created_at = request.training_recorded_at + timedelta(minutes=1)
    references = {
        model_id: store.save(result.candidates[model_id], result.metadata[model_id],
                             artifact_id="candidate-" + model_id.removeprefix("asm_daily_"),
                             created_at=created_at, code_revision="abcdef1234567")
        for model_id in MODEL_IDS
    }
    return SimpleNamespace(root=root, store=store, references=references, source=source,
                           modeling_request=request, features=features, result=result,
                           created_at=created_at)


@pytest.fixture
def artifact_copy(saved_artifacts, tmp_path):
    """Copy two exact known fixture files; no tree walk or discovery."""
    reference = saved_artifacts.references[MODEL_IDS[0]]
    root = tmp_path / "private-store"
    directory = root / reference.artifact_id
    directory.mkdir(parents=True)
    for name in ("manifest.json", "pipeline.json"):
        (directory / name).write_bytes((saved_artifacts.root / reference.artifact_id / name).read_bytes())
    return SimpleNamespace(root=root, directory=directory, reference=reference,
                           store=OfflineDailyArtifactStore(root), saved=saved_artifacts)


def json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def alter_manifest(copied, change):
    path = copied.directory / "manifest.json"
    manifest = json.loads(path.read_bytes())
    change(manifest)
    raw = json_bytes(manifest)
    path.write_bytes(raw)
    return replace(copied.reference, manifest_sha256=sha256(raw).hexdigest())


def alter_payload(copied, change):
    path = copied.directory / "pipeline.json"
    value = json.loads(path.read_bytes())
    change(value)
    raw = json_bytes(value)
    path.write_bytes(raw)
    return alter_manifest(copied, lambda manifest: manifest.update(
        payload_sha256=sha256(raw).hexdigest(), payload_bytes=len(raw)))


def assert_code(expected, operation):
    with pytest.raises(ContractError) as caught:
        operation()
    if isinstance(expected, tuple):
        assert caught.value.code in expected
    else:
        assert caught.value.code == expected
    assert ":\\" not in caught.value.message
    return caught.value


__all__ = ["MODEL_IDS", "artifact_models", "saved_artifacts", "artifact_copy",
           "generated_inputs", "generated_models", "request_for", "json_bytes",
           "alter_manifest", "alter_payload", "assert_code", "ArtifactReference"]
