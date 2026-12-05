"""Integrity, compatibility and append-only behavior of generated artifacts."""

from dataclasses import replace
from datetime import datetime, timedelta
from hashlib import sha256
import json

import pytest

from asm_ml.registry import artifacts as artifact_module
from asm_ml.registry._artifact_metadata import decode_metadata, encode_metadata
from asm_ml.registry.artifacts import ARTIFACT_FORMAT, ArtifactReference, OfflineDailyArtifactStore
from unit.artifact_fixtures import (
    MODEL_IDS, alter_manifest, alter_payload, artifact_copy, artifact_models,
    assert_code, json_bytes, saved_artifacts,
)


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_save_load_roundtrip_preserves_metadata_pipeline_and_predictions(saved_artifacts, model_id):
    import numpy as np

    reference = saved_artifacts.references[model_id]
    loaded = saved_artifacts.store.load(reference)
    candidate = saved_artifacts.result.candidates[model_id]
    source = saved_artifacts.result.dataset.validation
    matrix = np.asarray([sample.values for sample in source.samples], dtype=float)
    assert loaded.reference == reference
    assert loaded.metadata.content_digest == saved_artifacts.result.metadata[model_id].content_digest
    assert loaded.manifest.content_digest == candidate.manifest.content_digest
    assert loaded.manifest.training_evidence.source_partition.content_digest == candidate.manifest.train_digest
    assert loaded.feature_names == source.feature_names
    assert loaded.feature_config == source.feature_config
    assert loaded.created_at == saved_artifacts.created_at
    assert np.allclose(loaded._pipeline.predict_proba(matrix), candidate._pipeline.predict_proba(matrix),
                       rtol=0, atol=1e-12)
    assert tuple(loaded._pipeline.classes_) == (0, 1)
    for name in ("statistics_",):
        assert np.array_equal(getattr(loaded._pipeline.named_steps["imputer"], name),
                              getattr(candidate._pipeline.named_steps["imputer"], name))
    for name in ("mean_", "scale_", "var_"):
        assert np.array_equal(getattr(loaded._pipeline.named_steps["scaler"], name),
                              getattr(candidate._pipeline.named_steps["scaler"], name))


def test_manifest_contains_bound_identity_provenance_and_explicit_label(saved_artifacts):
    reference = saved_artifacts.references[MODEL_IDS[0]]
    directory = saved_artifacts.root / reference.artifact_id
    raw = (directory / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    payload = (directory / "pipeline.json").read_bytes()
    metadata = saved_artifacts.result.metadata[reference.model_id]
    assert sha256(raw).hexdigest() == reference.manifest_sha256
    assert manifest["format"] == ARTIFACT_FORMAT
    assert manifest["payload_sha256"] == sha256(payload).hexdigest()
    assert manifest["payload_bytes"] == len(payload)
    assert manifest["schema_digest"] == metadata.schema_digest
    assert manifest["metadata_digest"] == metadata.content_digest
    assert manifest["train_digest"] == metadata.train_partition_digest
    assert manifest["dataset_version"] == metadata.dataset_version
    assert manifest["target_rule"] == "next_session_close_gt_current_close"
    assert manifest["label_definition"] == {
        "1": "next_session_close > current_session_close",
        "0": "next_session_close <= current_session_close",
    }
    assert manifest["acceptance_status"] == "OFFLINE_CANDIDATE"
    assert manifest["production_readiness"] == "BLOCKED"
    assert manifest["real_readiness_eligible"] is False
    assert manifest["code_revision"] == "abcdef1234567"


def test_duplicate_save_never_overwrites_existing_artifact(saved_artifacts):
    reference = saved_artifacts.references[MODEL_IDS[0]]
    directory = saved_artifacts.root / reference.artifact_id
    before = tuple((directory / name).read_bytes() for name in ("manifest.json", "pipeline.json"))
    assert_code("ARTIFACT_ALREADY_EXISTS", lambda: saved_artifacts.store.save(
        saved_artifacts.result.candidates[reference.model_id], saved_artifacts.result.metadata[reference.model_id],
        artifact_id=reference.artifact_id, created_at=saved_artifacts.created_at))
    assert before == tuple((directory / name).read_bytes() for name in ("manifest.json", "pipeline.json"))


@pytest.mark.parametrize("file_name", ["manifest.json", "pipeline.json"])
def test_missing_artifact_component_is_explicit(artifact_copy, file_name):
    (artifact_copy.directory / file_name).unlink()
    assert_code("ARTIFACT_MISSING", lambda: artifact_copy.store.load(artifact_copy.reference))


def test_unknown_artifact_is_missing_without_discovery_or_fallback(saved_artifacts):
    reference = replace(saved_artifacts.references[MODEL_IDS[0]], artifact_id="unknown-candidate")
    assert_code("ARTIFACT_MISSING", lambda: saved_artifacts.store.load(reference))


@pytest.mark.parametrize("file_name", ["manifest.json", "pipeline.json"])
def test_corrupt_artifact_fails_pinned_checksum_before_deserialization(artifact_copy, monkeypatch, file_name):
    path = artifact_copy.directory / file_name
    path.write_bytes(path.read_bytes() + b"corrupt")
    monkeypatch.setattr(artifact_module, "decode_pipeline", lambda value: pytest.fail("decoder reached after corruption"))
    assert_code("ARTIFACT_INTEGRITY_MISMATCH", lambda: artifact_copy.store.load(artifact_copy.reference))


@pytest.mark.parametrize("change,expected", [
    (lambda value: value.update(format="future-format"), "ARTIFACT_VERSION_INCOMPATIBLE"),
    (lambda value: value.update(model_version="2.0.0"), "ARTIFACT_VERSION_INCOMPATIBLE"),
    (lambda value: value.update(model_id="asm_daily_knn"), "ARTIFACT_IDENTITY_MISMATCH"),
    (lambda value: value.update(runtime_versions={"python": "0", "numpy": "0", "scikit-learn": "0"}),
     "ARTIFACT_RUNTIME_INCOMPATIBLE"),
    (lambda value: value.pop("target_rule"), "ARTIFACT_MANIFEST_INVALID"),
    (lambda value: value.update(unexpected=True), "ARTIFACT_MANIFEST_INVALID"),
    (lambda value: value.update(payload_bytes=True), "ARTIFACT_MANIFEST_INVALID"),
    (lambda value: value.update(payload_sha256="not-a-digest"), "ARTIFACT_MANIFEST_INVALID"),
    (lambda value: value.update(schema_digest="0" * 64), "ARTIFACT_MANIFEST_INVALID"),
    (lambda value: value.update(target_rule="same_session"), "ARTIFACT_MANIFEST_INVALID"),
    (lambda value: value.update(acceptance_status="APPROVED"), "ARTIFACT_MANIFEST_INVALID"),
    (lambda value: value.update(real_readiness_eligible=True), "ARTIFACT_MANIFEST_INVALID"),
    (lambda value: value.update(created_at="not-a-clock"), "ARTIFACT_CLOCK_INVALID"),
])
def test_rebound_manifest_still_requires_supported_contract(artifact_copy, change, expected):
    # Re-pinning exercises schema validation after integrity; it is not approval.
    reference = alter_manifest(artifact_copy, change)
    assert_code(expected, lambda: artifact_copy.store.load(reference))


@pytest.mark.parametrize("kwargs", [
    {"expected_schema_digest": "0" * 64}, {"expected_feature_version": "other-feature-v2"},
])
def test_explicit_feature_compatibility_checks_reject_other_schema(artifact_copy, kwargs):
    assert_code("ARTIFACT_SCHEMA_MISMATCH", lambda: artifact_copy.store.load(artifact_copy.reference, **kwargs))


@pytest.mark.parametrize("raw", [b"{", b'{"metadata":null,"metadata":null,"pipeline":null}',
                                  b'{"metadata":NaN,"pipeline":null}'])
def test_invalid_payload_json_is_rejected_after_integrity(artifact_copy, raw):
    (artifact_copy.directory / "pipeline.json").write_bytes(raw)
    reference = alter_manifest(artifact_copy, lambda manifest: manifest.update(
        payload_bytes=len(raw), payload_sha256=sha256(raw).hexdigest()))
    assert_code("ARTIFACT_JSON_INVALID", lambda: artifact_copy.store.load(reference))


def test_metadata_codec_preserves_full_typed_source_catalog(artifact_models):
    metadata = artifact_models[3].metadata[MODEL_IDS[0]]
    restored = decode_metadata(encode_metadata(metadata))
    assert restored.content_digest == metadata.content_digest
    assert restored.manifest.lineage.to_dict() == metadata.manifest.lineage.to_dict()
    assert restored.manifest.training_evidence.source_partition.content_digest == metadata.manifest.train_digest


@pytest.mark.parametrize("change", [
    lambda value: value["metadata"].update(version="9.0.0"),
    lambda value: value["metadata"]["nodes"][0].update(type="user_supplied.module.Class"),
    lambda value: value["metadata"]["nodes"][0]["args"].update(run_id={"ref": 0}),
    lambda value: value["metadata"]["nodes"][0]["checks"].update(injected=True),
])
def test_metadata_cannot_select_classes_cycles_or_unknown_fields(artifact_copy, change):
    reference = alter_payload(artifact_copy, change)
    assert_code("ARTIFACT_METADATA_INVALID", lambda: artifact_copy.store.load(reference))


def test_metadata_derived_digest_cannot_be_silently_rehashed(artifact_copy):
    def change(value):
        node = next(item for item in value["metadata"]["nodes"] if item["type"] == "ModelManifest")
        node["checks"]["content_digest"] = "0" * 64
    reference = alter_payload(artifact_copy, change)
    assert_code("ARTIFACT_METADATA_INVALID", lambda: artifact_copy.store.load(reference))


@pytest.mark.parametrize("created_at", [datetime(2026, 1, 1), None])
def test_save_requires_explicit_aware_created_clock(artifact_models, tmp_path, created_at):
    _, _, _, result = artifact_models
    assert_code("ARTIFACT_CLOCK_INVALID", lambda: OfflineDailyArtifactStore(tmp_path).save(
        result.candidates[MODEL_IDS[0]], result.metadata[MODEL_IDS[0]],
        artifact_id="invalid-clock", created_at=created_at))


def test_save_cannot_precede_training_record(artifact_models, tmp_path):
    _, request, _, result = artifact_models
    assert_code("ARTIFACT_CLOCK_INVALID", lambda: OfflineDailyArtifactStore(tmp_path).save(
        result.candidates[MODEL_IDS[0]], result.metadata[MODEL_IDS[0]],
        artifact_id="too-early", created_at=request.training_recorded_at - timedelta(seconds=1)))


def test_save_rejects_metadata_for_another_candidate(artifact_models, tmp_path):
    _, request, _, result = artifact_models
    assert_code("ARTIFACT_CANDIDATE_INVALID", lambda: OfflineDailyArtifactStore(tmp_path).save(
        result.candidates[MODEL_IDS[0]], result.metadata[MODEL_IDS[1]],
        artifact_id="wrong-metadata", created_at=request.training_recorded_at))


@pytest.mark.parametrize("value", [None, {}, "candidate-logistic_regression"])
def test_load_requires_explicit_pinned_reference(saved_artifacts, value):
    assert_code("ARTIFACT_REFERENCE_INVALID", lambda: saved_artifacts.store.load(value))


@pytest.mark.parametrize("artifact_id", ["", "../escape", "x/y", "x\\y", "x:y", "x" * 65])
def test_reference_disallows_path_traversal_and_oversized_identifiers(artifact_id):
    assert_code("ARTIFACT_REFERENCE_INVALID", lambda: ArtifactReference(
        artifact_id, MODEL_IDS[0], "1.0.0", "1" * 64))


@pytest.mark.parametrize("root", ["relative-store", "\\\\server\\share\\store", "C:\\store:stream"])
def test_store_disallows_relative_network_and_alternate_stream_roots(root):
    assert_code("ARTIFACT_PATH_INVALID", lambda: OfflineDailyArtifactStore(root))


def test_protected_path_rejection_precedes_metadata_on_disposable_virtual_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(artifact_module, "_REPOSITORY", tmp_path / "virtual-repository")
    def forbidden_probe(*args, **kwargs):
        pytest.fail("Forbidden lexical path reached filesystem metadata")
    monkeypatch.setattr(type(tmp_path), "lstat", forbidden_probe)
    assert_code("ARTIFACT_PATH_FORBIDDEN", lambda: OfflineDailyArtifactStore(
        tmp_path / "virtual-repository" / "data" / "locked-example"))


def test_artifact_errors_do_not_expose_internal_paths(saved_artifacts):
    reference = replace(saved_artifacts.references[MODEL_IDS[0]], artifact_id="unavailable")
    error = assert_code("ARTIFACT_MISSING", lambda: saved_artifacts.store.load(reference))
    assert str(saved_artifacts.root) not in str(error)
