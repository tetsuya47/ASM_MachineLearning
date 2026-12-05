"""Phase 6 registration/artifact identity checks using generated inputs only."""

from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor

import pytest

from asm_ml.registry.candidates import CandidateRegistry
from asm_ml.registry.offline_index import OfflineArtifactIndex, RegisteredArtifact
from asm_ml.serving.daily import DailyPredictionRequest, DailyPredictionService
from unit.artifact_fixtures import (
    MODEL_IDS, alter_manifest, artifact_copy, artifact_models, assert_code, saved_artifacts,
)


def register_saved(saved, *, model_id=MODEL_IDS[0], registered_at=None):
    registry = CandidateRegistry()
    candidate = saved.result.candidates[model_id]
    report = saved.result.evaluations[model_id]["validation"]
    entry = registry.register(candidate, report,
                              registration_id="synthetic-phase6-registration",
                              registered_at=max(saved.created_at, report.evaluation_as_of)
                              if registered_at is None else registered_at)
    return registry, entry


def test_index_binds_registered_identity_to_separately_pinned_artifact(saved_artifacts):
    registry, entry = register_saved(saved_artifacts)
    index = OfflineArtifactIndex(registry, saved_artifacts.store)
    reference = saved_artifacts.references[entry.manifest.model_id]
    binding = index.bind(*entry.key, reference)
    assert type(binding) is RegisteredArtifact
    assert binding.registration_key == entry.key
    assert binding.reference == reference
    assert binding.registration_digest == entry.content_digest
    assert binding.manifest_digest == entry.manifest.content_digest
    assert binding.metadata_digest == saved_artifacts.result.metadata[entry.manifest.model_id].content_digest
    assert binding.schema_digest == entry.manifest.schema_digest
    assert binding.feature_version == entry.manifest.feature_version
    assert index.get(*entry.key) == binding
    assert index.list_bindings() == (binding,)
    event, = index.audit_events
    assert event.sequence_number == 1 and event.binding_digest == binding.content_digest
    assert event.previous_event_digest is None and event.operation == "BIND_OFFLINE_ARTIFACT"
    assert binding.production_readiness == "BLOCKED" and binding.real_readiness_eligible is False
    assert binding.evidence_class == "synthetic" and binding.horizon == "1d"
    with pytest.raises(FrozenInstanceError):
        binding.feature_version = "other"


def test_unregistered_candidate_cannot_bind_and_unbound_key_has_no_fallback(saved_artifacts):
    reference = saved_artifacts.references[MODEL_IDS[0]]
    key = MODEL_IDS[0], "1.0.0", saved_artifacts.modeling_request.run_id
    index = OfflineArtifactIndex(CandidateRegistry(), saved_artifacts.store)
    assert_code("MODEL_NOT_REGISTERED", lambda: index.bind(*key, reference))
    assert_code("ARTIFACT_NOT_BOUND", lambda: index.get(*key))
    assert index.list_bindings() == ()
    assert index.audit_events == ()


def test_reference_for_another_model_cannot_bind_registered_identity(saved_artifacts):
    registry, entry = register_saved(saved_artifacts)
    index = OfflineArtifactIndex(registry, saved_artifacts.store)
    assert_code("ARTIFACT_BINDING_IDENTITY_MISMATCH", lambda: index.bind(
        *entry.key, saved_artifacts.references[MODEL_IDS[1]]))
    assert index.list_bindings() == ()


def test_same_identity_cannot_be_rebound_even_to_the_same_reference(saved_artifacts):
    registry, entry = register_saved(saved_artifacts)
    index = OfflineArtifactIndex(registry, saved_artifacts.store)
    reference = saved_artifacts.references[MODEL_IDS[0]]
    bound = index.bind(*entry.key, reference)
    assert_code("ARTIFACT_BINDING_EXISTS", lambda: index.bind(*entry.key, reference))
    assert index.get(*entry.key) == bound
    assert len(index.audit_events) == 1
    assert registry.audit_events[-1].operation == "REGISTER_OFFLINE_CANDIDATE"


def test_capacity_failure_preserves_existing_binding(saved_artifacts):
    registry, entry = register_saved(saved_artifacts)
    model_id = MODEL_IDS[1]
    second = registry.register(saved_artifacts.result.candidates[model_id],
                               saved_artifacts.result.evaluations[model_id]["validation"],
                               registration_id="synthetic-phase6-second",
                               registered_at=saved_artifacts.modeling_request.evaluation_as_of)
    index = OfflineArtifactIndex(registry, saved_artifacts.store, max_entries=1)
    first = index.bind(*entry.key, saved_artifacts.references[MODEL_IDS[0]])
    assert_code("ARTIFACT_INDEX_CAPACITY_EXCEEDED", lambda: index.bind(
        *second.key, saved_artifacts.references[model_id]))
    assert index.list_bindings() == (first,)


@pytest.mark.parametrize("max_entries", [0, -1, True, 10_001, 1.5])
def test_index_capacity_is_bounded_plain_integer(saved_artifacts, max_entries):
    assert_code("INVALID_ARTIFACT_INDEX", lambda: OfflineArtifactIndex(
        CandidateRegistry(), saved_artifacts.store, max_entries=max_entries))


@pytest.mark.parametrize("registry,store", [(None, None), ({}, None)])
def test_index_requires_controlled_registry_and_store(registry, store):
    assert_code("INVALID_ARTIFACT_INDEX", lambda: OfflineArtifactIndex(registry, store))


@pytest.mark.parametrize("file_name", ["manifest.json", "pipeline.json"])
def test_resolution_rechecks_artifact_integrity_after_binding(artifact_copy, file_name):
    registry, entry = register_saved(artifact_copy.saved)
    index = OfflineArtifactIndex(registry, artifact_copy.store)
    index.bind(*entry.key, artifact_copy.reference)
    path = artifact_copy.directory / file_name
    path.write_bytes(path.read_bytes() + b" ")
    assert_code("ARTIFACT_INTEGRITY_MISMATCH", lambda: index.get(*entry.key))


@pytest.mark.parametrize("field,value,expected", [
    ("format", "unsupported", "ARTIFACT_VERSION_INCOMPATIBLE"),
    ("schema_digest", "a" * 64, "ARTIFACT_SCHEMA_MISMATCH"),
    ("feature_version", "incompatible", "ARTIFACT_SCHEMA_MISMATCH"),
    ("runtime_versions", {}, "ARTIFACT_RUNTIME_INCOMPATIBLE"),
])
def test_binding_reuses_existing_compatibility_guards(artifact_copy, field, value, expected):
    registry, entry = register_saved(artifact_copy.saved)
    index = OfflineArtifactIndex(registry, artifact_copy.store)
    reference = alter_manifest(artifact_copy, lambda manifest: manifest.update({field: value}))
    assert_code(expected, lambda: index.bind(*entry.key, reference))
    assert index.list_bindings() == ()


@pytest.mark.parametrize("delta", [-30, 30])
def test_registration_and_artifact_creation_retain_independent_supplied_clocks(artifact_copy, delta):
    created_at = artifact_copy.saved.modeling_request.evaluation_as_of + timedelta(minutes=2)
    reference = alter_manifest(artifact_copy, lambda manifest: manifest.update(created_at=created_at.isoformat()))
    registered_at = created_at + timedelta(seconds=delta)
    registry, entry = register_saved(artifact_copy.saved, registered_at=registered_at)
    index = OfflineArtifactIndex(registry, artifact_copy.store)
    binding = index.bind(*entry.key, reference)
    assert binding.registered_at == registered_at
    assert binding.artifact_created_at == created_at


def test_registration_cannot_rely_on_validation_from_the_future(saved_artifacts):
    registry, entry = register_saved(saved_artifacts,
                                    registered_at=saved_artifacts.modeling_request.evaluation_as_of - timedelta(seconds=1))
    index = OfflineArtifactIndex(registry, saved_artifacts.store)
    assert_code("REGISTRATION_BEFORE_VALIDATION", lambda: index.bind(
        *entry.key, saved_artifacts.references[MODEL_IDS[0]]))


def test_resolution_rechecks_retained_registration_digest(saved_artifacts, monkeypatch):
    registry, entry = register_saved(saved_artifacts)
    index = OfflineArtifactIndex(registry, saved_artifacts.store)
    index.bind(*entry.key, saved_artifacts.references[MODEL_IDS[0]])
    changed = replace(entry, registration_id="different-registration")
    monkeypatch.setattr(CandidateRegistry, "get", lambda self, *key: changed)
    assert_code("ARTIFACT_BINDING_CHANGED", lambda: index.get(*entry.key))


def test_concurrent_duplicate_binding_has_one_append(saved_artifacts):
    from asm_ml.core.errors import ContractError

    registry, entry = register_saved(saved_artifacts)
    index = OfflineArtifactIndex(registry, saved_artifacts.store)
    reference = saved_artifacts.references[MODEL_IDS[0]]

    def bind():
        try:
            return index.bind(*entry.key, reference).content_digest
        except ContractError as error:
            return error.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = tuple(pool.map(lambda _: bind(), range(2)))
    assert results.count("ARTIFACT_BINDING_EXISTS") == 1
    assert len(index.list_bindings()) == 1
    assert len(index.audit_events) == 1


def test_binding_never_opens_existing_production_gate(saved_artifacts):
    registry, entry = register_saved(saved_artifacts)
    index = OfflineArtifactIndex(registry, saved_artifacts.store)
    index.bind(*entry.key, saved_artifacts.references[MODEL_IDS[0]])
    command = DailyPredictionRequest("VIC", *entry.key, prediction_as_of=saved_artifacts.created_at)
    result = DailyPredictionService(registry=registry).predict(command)
    assert result.runtime_gate == "BLOCKED" and result.probability_up is None
    assert_code("MODEL_NOT_APPROVED", lambda: registry.resolve_production(*entry.key))


@pytest.mark.parametrize("key", [
    (MODEL_IDS[0], "2.0.0", "unregistered-version"),
    (MODEL_IDS[0], "1.0.0", "another-run"),
])
def test_binding_does_not_select_another_version_or_run(saved_artifacts, key):
    registry, entry = register_saved(saved_artifacts)
    index = OfflineArtifactIndex(registry, saved_artifacts.store)
    index.bind(*entry.key, saved_artifacts.references[MODEL_IDS[0]])
    assert_code("ARTIFACT_NOT_BOUND", lambda: index.get(*key))


def test_binding_requires_exact_registered_validation_evidence(saved_artifacts, monkeypatch):
    registry, entry = register_saved(saved_artifacts)
    changed_report = replace(entry.validation_report, prediction_digest="a" * 64)
    changed_entry = replace(entry, validation_report=changed_report,
                            evaluation_digest=changed_report.content_digest)
    monkeypatch.setattr(CandidateRegistry, "get", lambda self, *key: changed_entry)
    index = OfflineArtifactIndex(registry, saved_artifacts.store)
    assert_code("ARTIFACT_BINDING_EVIDENCE_MISMATCH", lambda: index.bind(
        *entry.key, saved_artifacts.references[MODEL_IDS[0]]))


def test_artifact_for_another_run_cannot_bind_a_registered_candidate(saved_artifacts):
    from asm_ml.forecasting.evaluation import evaluate_prediction_batch
    from asm_ml.forecasting.training import ModelKind, fit_daily_candidate

    other = fit_daily_candidate(saved_artifacts.result.dataset.train, ModelKind.LOGISTIC_REGRESSION,
                                run_id="synthetic-phase6-another-run")
    registry = CandidateRegistry()
    entry = registry.register(other, evaluate_prediction_batch(other.predict(saved_artifacts.result.dataset.validation),
                                                              evaluation_as_of=saved_artifacts.modeling_request.evaluation_as_of),
                              registration_id="synthetic-phase6-other-run",
                              registered_at=saved_artifacts.modeling_request.evaluation_as_of)
    index = OfflineArtifactIndex(registry, saved_artifacts.store)
    assert_code("ARTIFACT_BINDING_EVIDENCE_MISMATCH", lambda: index.bind(
        *entry.key, saved_artifacts.references[MODEL_IDS[0]]))
    assert index.audit_events == ()


def test_successful_binding_events_form_an_ordered_digest_chain(saved_artifacts):
    registry, first = register_saved(saved_artifacts)
    model_id = MODEL_IDS[1]
    second = registry.register(saved_artifacts.result.candidates[model_id],
                               saved_artifacts.result.evaluations[model_id]["validation"],
                               registration_id="synthetic-phase6-chain-second",
                               registered_at=saved_artifacts.modeling_request.evaluation_as_of)
    index = OfflineArtifactIndex(registry, saved_artifacts.store)
    index.bind(*first.key, saved_artifacts.references[MODEL_IDS[0]])
    previous_events = index.audit_events
    index.bind(*second.key, saved_artifacts.references[model_id])
    assert len(previous_events) == 1
    assert index.audit_events[1].sequence_number == 2
    assert index.audit_events[1].previous_event_digest == previous_events[0].content_digest


def test_nested_manifest_digest_corruption_is_not_silently_repaired(saved_artifacts, monkeypatch):
    registry, entry = register_saved(saved_artifacts)
    manifest = replace(entry.manifest)
    changed_entry = replace(entry, manifest=manifest)
    object.__setattr__(manifest, "content_digest", "a" * 64)
    monkeypatch.setattr(CandidateRegistry, "get", lambda self, *key: changed_entry)
    index = OfflineArtifactIndex(registry, saved_artifacts.store)
    assert_code("REGISTRATION_BINDING_CHANGED", lambda: index.bind(
        *entry.key, saved_artifacts.references[MODEL_IDS[0]]))


def test_binding_requires_an_explicit_validation_evaluation_clock(saved_artifacts, monkeypatch):
    registry, entry = register_saved(saved_artifacts)
    report = replace(entry.validation_report, evaluation_as_of=None)
    changed_entry = replace(entry, validation_report=report, evaluation_digest=report.content_digest)
    monkeypatch.setattr(CandidateRegistry, "get", lambda self, *key: changed_entry)
    index = OfflineArtifactIndex(registry, saved_artifacts.store)
    assert_code("REGISTRATION_VALIDATION_CLOCK_MISSING", lambda: index.bind(
        *entry.key, saved_artifacts.references[MODEL_IDS[0]]))
