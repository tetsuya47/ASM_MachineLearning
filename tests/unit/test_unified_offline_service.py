"""Actual Daily delegation and fail-closed isolated Intraday routing."""

from dataclasses import FrozenInstanceError, replace
from datetime import timedelta

import pytest

from asm_ml.data.panel import EvidenceClass
from asm_ml.intraday.contracts import CandleInterval, IntradayHorizon
from asm_ml.registry.offline_index import OfflineArtifactIndex
from asm_ml.serving.offline_daily import OfflineDailyInference
from asm_ml.serving.unified import (
    OfflineUnifiedPredictionService, UnifiedPredictionRequest, checked_receipt,
)
from unit.artifact_fixtures import MODEL_IDS, artifact_models, saved_artifacts, assert_code
from unit.intraday_fixtures import feature_fixture
from unit.phase6_fixtures import service_fixture


@pytest.fixture(scope="module")
def unified(saved_artifacts):
    return service_fixture(saved_artifacts)


@pytest.mark.parametrize("model_id", MODEL_IDS[:4])
def test_registered_models_delegate_to_actual_daily_engine_and_replay(saved_artifacts, model_id):
    fixture = service_fixture(saved_artifacts, model_id=model_id)
    result = fixture.service.predict(fixture.request)
    expected = fixture.daily.predict(saved_artifacts.features, replace(fixture.daily_request, request_id=fixture.request.request_id))
    assert result.result == expected
    assert result.snapshot_id == expected.input_snapshot_id
    assert result.snapshot_digest == fixture.snapshot.content_digest
    assert result.registration_digest == fixture.binding.content_digest
    assert result.reference == fixture.binding.reference
    assert result.result.input_provenance == expected.input_provenance
    assert result.data_readiness == "NOT_READY" and result.production_readiness == "BLOCKED"
    assert result.real_readiness_eligible is False
    assert result.evidence_class == "synthetic" and result.status == "PREDICTED_OFFLINE"
    assert fixture.service.replay(result.request.request_id).content_digest == result.content_digest
    assert len(fixture.service.receipts) == 1
    with pytest.raises(FrozenInstanceError):
        result.symbol = "HPG"


@pytest.mark.parametrize("interval", tuple(CandleInterval))
def test_intraday_missing_model_never_calls_daily_or_registry(unified, monkeypatch, interval):
    features = feature_fixture(interval=interval)[0]
    row = features.rows[-1]
    horizon = IntradayHorizon(interval, 3)
    snapshot = unified.snapshots.capture_intraday(
        features, horizon, row.symbol, row.event_time, row.decision_at, timedelta(minutes=1),
        evidence_class=EvidenceClass.SYNTHETIC)

    def forbidden(*args, **kwargs):
        pytest.fail("Intraday must not execute a Daily model or resolve a Daily registry binding")

    monkeypatch.setattr(OfflineDailyInference, "predict", forbidden)
    monkeypatch.setattr(OfflineArtifactIndex, "get", forbidden)
    request = UnifiedPredictionRequest("intraday-unavailable-" + interval.value, snapshot.snapshot_id, horizon.horizon, None)
    receipt = unified.service.predict(request)
    assert receipt.result is None and receipt.reference is None
    assert receipt.status == "BLOCKED" and receipt.error_code == "INTRADAY_MODEL_UNAVAILABLE"
    assert unified.service.replay(request.request_id) == receipt


def test_horizon_mismatch_rejects_before_resolving_model(unified, monkeypatch):
    monkeypatch.setattr(OfflineArtifactIndex, "get", lambda *a: pytest.fail("No registry lookup for a mismatched horizon"))
    request = UnifiedPredictionRequest("wrong-route", unified.snapshot.snapshot_id, "intraday:1m:3bars", None)
    assert_code("HORIZON_ROUTING_MISMATCH", lambda: unified.service.predict(request))


def test_append_only_request_and_capacity_are_checked_before_execution(saved_artifacts, monkeypatch):
    fixture = service_fixture(saved_artifacts, max_receipts=1)
    receipt = fixture.service.predict(fixture.request)
    monkeypatch.setattr(OfflineDailyInference, "predict", lambda *a: pytest.fail("No repeated execution"))
    assert_code("PREDICTION_REQUEST_EXISTS", lambda: fixture.service.predict(fixture.request))
    assert_code("PREDICTION_CAPACITY_EXCEEDED", lambda: fixture.service.predict(replace(fixture.request, request_id="second")))
    assert fixture.service.receipts == (receipt,)


def test_replay_detects_changed_output_and_preserves_original(saved_artifacts, monkeypatch):
    fixture = service_fixture(saved_artifacts)
    receipt = fixture.service.predict(fixture.request)
    different = 0.25 if receipt.result.probability_up != 0.25 else 0.75
    changed = replace(receipt.result, probability_up=different, prediction=int(different >= 0.5))
    monkeypatch.setattr(OfflineDailyInference, "predict", lambda *a: changed)
    assert_code("PREDICTION_REPLAY_MISMATCH", lambda: fixture.service.replay(fixture.request.request_id))
    assert fixture.service.get_receipt(fixture.request.request_id) == receipt


def test_registration_after_cutoff_is_not_retrospective_model_availability(saved_artifacts):
    first = service_fixture(saved_artifacts)
    fixture = service_fixture(saved_artifacts, registered_at=first.snapshot.prediction_as_of + timedelta(seconds=1))
    assert_code("MODEL_NOT_YET_REGISTERED", lambda: fixture.service.predict(fixture.request))
    assert fixture.service.receipts == ()


@pytest.mark.parametrize("change", [
    {"snapshot_id": "a" * 64}, {"schema_digest": "a" * 64}, {"symbol": "HPG"},
    {"feature_version": "other"}, {"error_code": "bad"}, {"result": None},
])
def test_receipt_must_bind_actual_daily_result(saved_artifacts, change):
    fixture = service_fixture(saved_artifacts)
    receipt = fixture.service.predict(fixture.request)
    assert_code(("UNIFIED_RESULT_BINDING_MISMATCH", "INVALID_UNIFIED_RECEIPT"), lambda: replace(receipt, **change))


def test_receipt_stored_digest_cannot_be_silently_rewritten(saved_artifacts):
    fixture = service_fixture(saved_artifacts)
    receipt = fixture.service.predict(fixture.request)
    changed = replace(receipt)
    object.__setattr__(changed, "content_digest", "a" * 64)
    assert_code("UNIFIED_RECEIPT_CHANGED", lambda: checked_receipt(changed))


@pytest.mark.parametrize("horizon", ["5m", "daily", "intraday:1m:0bars", "intraday:5m:10001bars", "intraday:1m:01bars", None])
def test_unsupported_routes_cannot_fallback(unified, horizon):
    assert_code("INVALID_UNIFIED_REQUEST", lambda: replace(unified.request, horizon=horizon))


def test_intraday_cannot_request_daily_model_key(unified):
    assert_code("INTRADAY_MODEL_UNAVAILABLE", lambda: replace(unified.request, horizon="intraday:1m:3bars"))


def test_missing_explicit_snapshot_and_receipt_have_safe_errors(unified):
    assert_code("SNAPSHOT_MISSING", lambda: unified.service.predict(replace(
        unified.request, snapshot_id="a" * 64, request_id="missing-snapshot")))
    assert_code("PREDICTION_NOT_FOUND", lambda: unified.service.get_receipt("absent"))


@pytest.mark.parametrize("capacity", [0, -1, True, 10001, 1.5])
def test_service_requires_bounded_capacity(unified, capacity):
    assert_code("INVALID_UNIFIED_SERVICE", lambda: OfflineUnifiedPredictionService(
        unified.index, unified.snapshots, unified.daily, max_receipts=capacity))


def test_reconstructed_registries_and_snapshots_reproduce_exact_receipt(saved_artifacts):
    first = service_fixture(saved_artifacts)
    second = service_fixture(saved_artifacts)
    before = first.service.predict(first.request)
    after = second.service.predict(second.request)
    assert before.content_digest == after.content_digest
    assert first.binding.content_digest == second.binding.content_digest
    assert first.snapshot.content_digest == second.snapshot.content_digest
    assert before.result.content_digest == after.result.content_digest
