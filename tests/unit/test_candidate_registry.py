"""Offline candidate metadata and a production gate with no external effects."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.forecasting.evaluation import evaluate_prediction_batch
from asm_ml.forecasting.training import ModelKind, OfflineCandidate, fit_daily_candidate
from asm_ml.registry import CandidateRegistry
from asm_ml.serving import DailyPredictionRequest, DailyPredictionService, DailyRuntimeGate
from unit.test_daily_training import synthetic_dataset


_REGISTERED_AT = datetime(2026, 1, 1, tzinfo=timezone.utc)
_MODEL_ID = "asm_daily_decision_tree"


@pytest.fixture(scope="module")
def dataset():
    return synthetic_dataset()


@pytest.fixture(scope="module")
def candidate(dataset):
    return fit_daily_candidate(dataset.train, ModelKind.DECISION_TREE, run_id="synthetic-registry-run")


@pytest.fixture(scope="module")
def validation_report(dataset, candidate):
    return evaluate_prediction_batch(candidate.predict(dataset.validation))


def _register(registry, candidate, report, **changes):
    values = dict(registration_id="synthetic-registration-1", registered_at=_REGISTERED_AT)
    values.update(changes)
    return registry.register(candidate, report, **values)


def _code(expected, operation):
    with pytest.raises(ContractError) as error:
        operation()
    assert error.value.code == expected


def test_registration_binds_exact_candidate_validation_and_audit_event(candidate, validation_report):
    registry = CandidateRegistry()
    entry = _register(registry, candidate, validation_report)
    assert entry.manifest is candidate.manifest
    assert entry.validation_report is validation_report
    assert entry.acceptance_status == "OFFLINE_CANDIDATE"
    assert entry.real_readiness_eligible is False
    assert entry.key == (_MODEL_ID, "1.0.0", "synthetic-registry-run")
    assert registry.get(*entry.key) is entry
    assert registry.list_candidates() == (entry,)
    assert len(entry.evaluation_digest) == len(entry.content_digest) == 64
    event, = registry.audit_events
    assert event.sequence_number == 1 and event.registration_id == entry.registration_id
    assert event.registered_at == _REGISTERED_AT and event.model_key == entry.key
    assert event.manifest_digest == candidate.manifest.content_digest
    assert event.evaluation_digest == entry.evaluation_digest and event.registration_digest == entry.content_digest
    assert event.operation == "REGISTER_OFFLINE_CANDIDATE" and event.outcome == "REGISTERED"


def test_new_run_appends_without_overwriting_and_read_snapshots_stay_immutable(dataset, candidate, validation_report):
    registry = CandidateRegistry()
    first = _register(registry, candidate, validation_report)
    previous_entries, previous_events = registry.list_candidates(), registry.audit_events
    other = fit_daily_candidate(dataset.train, ModelKind.DECISION_TREE, run_id="another-synthetic-run")
    report = evaluate_prediction_batch(other.predict(dataset.validation))
    second = _register(registry, other, report, registration_id="synthetic-registration-2")
    assert previous_entries == (first,) and len(previous_events) == 1
    assert set(entry.key for entry in registry.list_candidates()) == {first.key, second.key}
    assert [event.sequence_number for event in registry.audit_events] == [1, 2]
    assert registry.get(*first.key) is first
    with pytest.raises(FrozenInstanceError):
        first.acceptance_status = "APPROVED"
    with pytest.raises(FrozenInstanceError):
        registry.audit_events[0].outcome = "APPROVED"


def test_duplicate_registration_id_and_model_run_are_rejected_without_mutation(candidate, validation_report):
    registry = CandidateRegistry()
    entry = _register(registry, candidate, validation_report)
    before = registry.list_candidates(), registry.audit_events
    _code("REGISTRATION_ID_EXISTS", lambda: _register(registry, candidate, validation_report))
    _code("MODEL_REGISTRATION_EXISTS", lambda: _register(registry, candidate, validation_report,
                                                        registration_id="other-registration"))
    assert (registry.list_candidates(), registry.audit_events) == before
    assert registry.get(*entry.key) == entry


def test_registry_accepts_only_validation_and_matching_manifest(dataset, candidate, validation_report):
    registry = CandidateRegistry()
    test_report = evaluate_prediction_batch(candidate.predict(dataset.test))
    _code("REGISTRY_VALIDATION_REQUIRED", lambda: _register(registry, candidate, test_report))
    _code("REGISTRY_VALIDATION_REQUIRED", lambda: _register(registry, candidate,
                                                           replace(validation_report, partition_role="train")))
    _code("REGISTRY_MANIFEST_MISMATCH", lambda: _register(registry, candidate,
                                                         replace(validation_report, model_manifest_digest="a" * 64)))
    _code("INVALID_CANDIDATE_REGISTRATION", lambda: _register(registry, candidate,
                                                             replace(validation_report, prediction_digest="not-a-digest")))
    assert registry.list_candidates() == () and registry.audit_events == ()


def test_report_from_another_factory_candidate_cannot_bind_this_candidate(dataset, candidate):
    other = fit_daily_candidate(dataset.train, ModelKind.DECISION_TREE, run_id="different-report-run")
    report = evaluate_prediction_batch(other.predict(dataset.validation))
    _code("REGISTRY_MANIFEST_MISMATCH", lambda: _register(CandidateRegistry(), candidate, report))


def test_arbitrary_candidate_and_untyped_report_are_rejected(candidate, validation_report):
    _code("UNTRUSTED_REGISTRY_CANDIDATE", lambda: _register(CandidateRegistry(), object(), validation_report))
    _code("INVALID_REGISTRY_EVALUATION", lambda: _register(CandidateRegistry(), candidate, {}))
    _code("UNTRUSTED_MODEL_CONSTRUCTION", lambda: OfflineCandidate(candidate.manifest, object(), ()))


@pytest.mark.parametrize("registered_at", [None, datetime(2026, 1, 1), datetime(2020, 1, 1, tzinfo=timezone.utc)])
def test_registration_requires_aware_clock_after_training(candidate, validation_report, registered_at):
    registry = CandidateRegistry()
    _code("INVALID_CANDIDATE_REGISTRATION", lambda: _register(registry, candidate, validation_report,
                                                             registered_at=registered_at))
    assert registry.audit_events == ()


@pytest.mark.parametrize("registration_id", ["", "../registration", "C:\\model", "x" * 129, True])
def test_registration_id_is_bounded_and_path_free(candidate, validation_report, registration_id):
    _code("INVALID_CANDIDATE_REGISTRATION", lambda: _register(CandidateRegistry(), candidate, validation_report,
                                                             registration_id=registration_id))


def test_production_lookup_rejects_registered_and_unregistered_candidate_identities(candidate, validation_report):
    registry = CandidateRegistry()
    entry = _register(registry, candidate, validation_report)
    _code("MODEL_NOT_APPROVED", lambda: registry.resolve_production(*entry.key))
    _code("MODEL_NOT_APPROVED", lambda: registry.resolve_production(_MODEL_ID, "1.0.0", "missing-run"))
    _code("MODEL_NOT_REGISTERED", lambda: registry.get(_MODEL_ID, "1.0.0", "missing-run"))
    assert registry.get(*entry.key).acceptance_status == "OFFLINE_CANDIDATE"


def test_capacity_is_explicit_and_previous_registration_is_retained(dataset, candidate, validation_report):
    registry = CandidateRegistry(max_entries=1)
    first = _register(registry, candidate, validation_report)
    other = fit_daily_candidate(dataset.train, ModelKind.DECISION_TREE, run_id="capacity-overflow")
    report = evaluate_prediction_batch(other.predict(dataset.validation))
    _code("REGISTRY_CAPACITY_EXCEEDED", lambda: _register(registry, other, report, registration_id="second-registration"))
    assert registry.list_candidates() == (first,) and len(registry.audit_events) == 1


@pytest.mark.parametrize("limit", [0, True, 10_001, 1.0, None])
def test_invalid_registry_capacity_is_rejected(limit):
    _code("INVALID_REGISTRY_LIMIT", lambda: CandidateRegistry(max_entries=limit))


@pytest.mark.parametrize("identity", [("../model", "1.0.0", "run"), (_MODEL_ID, "../version", "run"),
                                      (_MODEL_ID, "1.0.0", "../../artifact"), (_MODEL_ID, "1.0.0", "a" * 129)])
def test_registry_queries_reject_paths_and_unbounded_identity(identity):
    registry = CandidateRegistry()
    _code("INVALID_REGISTRY_IDENTITY", lambda: registry.get(*identity))
    _code("INVALID_REGISTRY_IDENTITY", lambda: registry.resolve_production(*identity))


def _request(**changes):
    values = dict(stock="VIC", model_id=_MODEL_ID, model_version="1.0.0", run_id="synthetic-registry-run",
                  prediction_as_of=_REGISTERED_AT)
    values.update(changes)
    return DailyPredictionRequest(**values)


class _NoOperationsAllowed:
    def __getattribute__(self, name):
        raise AssertionError("The blocked serving gate must precede registry/model/provider operations.")


def test_serving_gate_is_blocked_before_every_registry_model_or_provider_operation():
    service = DailyPredictionService(registry=_NoOperationsAllowed(), provider=_NoOperationsAllowed())
    request = _request()
    response = service.predict(request)
    assert response.request is request
    assert service.runtime_gate.status == response.runtime_gate == "BLOCKED"
    assert response.status == "blocked" and response.error_code == "RUNTIME_GATE_BLOCKED"
    assert response.prediction is None and response.probability_up is None
    assert response.feature_version is None and response.input_snapshot_id is None
    assert response.real_readiness_eligible is False
    assert "pending data and model acceptance" in response.error_message
    with pytest.raises(FrozenInstanceError):
        service.runtime_gate.status = "READY"
    with pytest.raises(FrozenInstanceError):
        response.probability_up = 0.5
    with pytest.raises(TypeError):
        DailyRuntimeGate(status="READY")


def test_registered_synthetic_model_cannot_bypass_runtime_gate(candidate, validation_report):
    registry = CandidateRegistry()
    _register(registry, candidate, validation_report)
    response = DailyPredictionService(registry).predict(_request())
    assert response.error_code == "RUNTIME_GATE_BLOCKED" and response.probability_up is None
    assert len(registry.audit_events) == 1


@pytest.mark.parametrize("changes,code", [
    ({"stock": "VNINDEX"}, "INVALID_PREDICTION_STOCK"),
    ({"stock": "UNKNOWN"}, "INVALID_PREDICTION_STOCK"),
    ({"model_id": "os.system"}, "INVALID_PREDICTION_MODEL"),
    ({"model_id": "C:\\models\\candidate.pkl"}, "INVALID_PREDICTION_MODEL"),
    ({"model_version": "../../artifact"}, "INVALID_PREDICTION_IDENTITY"),
    ({"run_id": "../../artifact"}, "INVALID_PREDICTION_IDENTITY"),
    ({"run_id": "module:PythonClass"}, "INVALID_PREDICTION_IDENTITY"),
    ({"run_id": "a" * 129}, "INVALID_PREDICTION_IDENTITY"),
    ({"run_id": None}, "INVALID_PREDICTION_IDENTITY"),
    ({"prediction_as_of": None}, "INVALID_PREDICTION_AS_OF"),
    ({"prediction_as_of": datetime(2026, 1, 1)}, "INVALID_PREDICTION_AS_OF"),
    ({"horizon": "5m"}, "UNSUPPORTED_PREDICTION_CONTRACT"),
    ({"schema_version": "2.0.0"}, "UNSUPPORTED_PREDICTION_CONTRACT"),
])
def test_serving_request_validation_is_bounded_and_rejects_paths_or_other_horizons(changes, code):
    _code(code, lambda: _request(**changes))


def test_service_rejects_untyped_input_and_revalidates_before_blocking():
    service = DailyPredictionService(registry=_NoOperationsAllowed(), provider=_NoOperationsAllowed())
    _code("INVALID_PREDICTION_REQUEST", lambda: service.predict({"stock": "VIC"}))
    request = _request()
    # Verify the service boundary still validates an object changed through
    # Python's explicit frozen-dataclass escape hatch.
    object.__setattr__(request, "horizon", "5m")
    _code("UNSUPPORTED_PREDICTION_CONTRACT", lambda: service.predict(request))
