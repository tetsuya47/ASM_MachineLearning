"""Pure inference governance with synthetic supplied metadata and fake clocks."""

from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.lineage import RecordLineage, SourceLineageCatalog, SourceSeriesIdentity
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.registry.acceptance import AcceptanceDecision, ModelState
from asm_ml.serving import (
    DailyPredictionRequest, DailyPredictionService, InferenceInputSnapshot,
    InferenceModelMetadata, InferencePolicy, assess_inference_batch, assess_inference_eligibility,
)


NOW = datetime(2026, 12, 3, 10, tzinfo=timezone.utc)
EVENT = NOW - timedelta(minutes=10)
AVAILABLE = NOW - timedelta(minutes=9)
RETRIEVED = NOW - timedelta(minutes=8)
H = "a" * 64


def request(**changes):
    values = dict(stock="VIC", model_id="asm_daily_decision_tree", model_version="1.0.0",
                  run_id="synthetic-run", prediction_as_of=NOW)
    return DailyPredictionRequest(**(values | changes))


def catalog(*, event=EVENT, available=AVAILABLE, retrieved=RETRIEVED, vintage="synthetic-v1", symbol="VIC",
            finalized=EVENT, session=date(2026, 12, 3)):
    source = ProviderProvenance("synthetic-provider", "Synthetic provider", "synthetic-source-record",
                                retrieved, available, "synthetic-availability", "synthetic-evidence")
    identity = SourceSeriesIdentity(
        "synthetic-provider", "synthetic-service", symbol, symbol, "STOCK", "SYNTHETIC",
        "VND", "VND", Decimal("1"), "shares", "unadjusted", "synthetic-v1", "synthetic-v1",
        "synthetic-v1", vintage, "1d", "1D")
    item = RecordLineage(identity, "synthetic-raw", H, source, session,
                         "synthetic-validator", event, finalized,
                         {"reference": "synthetic-evidence"}, {"operation": "synthetic-normalization"})
    return SourceLineageCatalog({(symbol, session): item})


def model(**changes):
    values = dict(model_id="asm_daily_decision_tree", model_version="1.0.0", run_id="synthetic-run",
                  dataset_id="synthetic-dataset", schema_digest=H, feature_version="synthetic-features-v1",
                  feature_names=("return_1", "sma_2"), manifest_digest=H,
                  trained_through=NOW - timedelta(days=1), lineage=catalog(
                      event=EVENT - timedelta(days=1), available=AVAILABLE - timedelta(days=1),
                      retrieved=RETRIEVED - timedelta(days=1), finalized=EVENT - timedelta(days=1),
                      session=date(2026, 12, 2)))
    return InferenceModelMetadata(**(values | changes))


def snapshot(**changes):
    values = dict(snapshot_id="synthetic-snapshot", symbol="VIC", dataset_id="synthetic-dataset",
                  schema_digest=H, feature_version="synthetic-features-v1", feature_names=("return_1", "sma_2"),
                  values=(0.1, 100.0), event_time=EVENT, available_at=AVAILABLE,
                  retrieved_at=RETRIEVED, lineage=catalog())
    return InferenceInputSnapshot(**(values | changes))


def decision(**changes):
    values = dict(decision_id="synthetic-decision", candidate_id="synthetic-candidate",
                  model_id="asm_daily_decision_tree", model_version="1.0.0", run_id="synthetic-run",
                  manifest_digest=H, evaluation_digest=H, policy_digest=H, policy_id="synthetic-policy",
                  policy_version="1.0.0", state=ModelState.BLOCKED, reason_codes=("SYNTHETIC_EVIDENCE",),
                  decided_at=NOW - timedelta(hours=1), provenance_ref="synthetic-review",
                  dataset_id="synthetic-dataset", panel_digest=H, schema_digest=H,
                  feature_version="synthetic-features-v1", training_lineage_digest=model().lineage.content_digest,
                  evaluation_lineage_digest=H)
    return AcceptanceDecision(**(values | changes))


def assess(*, command=None, supplied_model=None, supplied_snapshot=None, acceptance=None, policy=None, observed=NOW):
    return assess_inference_eligibility(command or request(), model=model() if supplied_model is None else supplied_model,
        snapshot=snapshot() if supplied_snapshot is None else supplied_snapshot,
        acceptance=decision() if acceptance is None else acceptance,
        policy=policy or InferencePolicy(max_snapshot_age_seconds=600), assessed_at=observed)


def code(expected, function):
    with pytest.raises(ContractError) as error:
        function()
    assert error.value.code == expected


def test_consistent_metadata_is_still_blocked_by_unaccepted_state_and_runtime_gate():
    result = assess()
    assert result.reason_codes == ("RUNTIME_GATE_BLOCKED", "MODEL_TRAINING_EVIDENCE_MISSING", "MODEL_NOT_ACCEPTED")
    assert result.runtime_gate == "BLOCKED" and result.production_eligible is False
    assert result.real_readiness_eligible is False and result.metadata_check_passed is False
    assert result.executed_lineage_ref is None
    assert result.model_state == "BLOCKED"


def test_missing_dependencies_are_distinct_without_resolution_or_neutral_probability():
    result = assess_inference_eligibility(request(), assessed_at=NOW)
    assert result.reason_codes == ("RUNTIME_GATE_BLOCKED", "MODEL_METADATA_MISSING",
                                  "MODEL_ACCEPTANCE_MISSING", "INPUT_SNAPSHOT_MISSING")
    assert "probability_up" not in result.summary()


@pytest.mark.parametrize("changes,reason", [
    ({"model_version": "2.0.0"}, "MODEL_VERSION_MISMATCH"),
    ({"model_id": "asm_daily_knn"}, "MODEL_IDENTITY_MISMATCH"),
    ({"run_id": "another-run"}, "MODEL_IDENTITY_MISMATCH"),
    ({"trained_through": NOW + timedelta(seconds=1)}, "MODEL_TRAINED_AFTER_CUTOFF"),
    ({"lineage": None}, "MODEL_LINEAGE_INCOMPLETE"),
])
def test_supplied_model_preflight_detects_version_identity_and_training_cutoff(changes, reason):
    assert reason in assess(supplied_model=model(**changes)).reason_codes


@pytest.mark.parametrize("changes,reason", [
    ({"symbol": "HPG"}, "INPUT_IDENTITY_MISMATCH"),
    ({"dataset_id": "other-dataset"}, "INPUT_DATASET_MISMATCH"),
    ({"schema_digest": "b" * 64}, "INPUT_SCHEMA_MISMATCH"),
    ({"feature_version": "features-v2"}, "INPUT_FEATURE_VERSION_MISMATCH"),
    ({"feature_names": ("sma_2", "return_1")}, "INPUT_FEATURE_ORDER_MISMATCH"),
    ({"values": (0.1,)}, "INPUT_FEATURES_INVALID"),
    ({"values": (None, 100.0)}, "INPUT_FEATURES_INVALID"),
    ({"values": (True, 100.0)}, "INPUT_FEATURES_INVALID"),
    ({"values": (float("nan"), 100.0)}, "INPUT_FEATURES_INVALID"),
    ({"values": (float("inf"), 100.0)}, "INPUT_FEATURES_INVALID"),
    ({"event_time": None}, "INPUT_TIMESTAMPS_UNKNOWN"),
    ({"available_at": None}, "INPUT_TIMESTAMPS_UNKNOWN"),
    ({"retrieved_at": None}, "INPUT_TIMESTAMPS_UNKNOWN"),
    ({"event_time": NOW + timedelta(seconds=1)}, "INPUT_EVENT_AFTER_CUTOFF"),
    ({"available_at": NOW + timedelta(seconds=1)}, "INPUT_AVAILABLE_AFTER_CUTOFF"),
    ({"retrieved_at": NOW + timedelta(seconds=1)}, "INPUT_RETRIEVED_AFTER_CUTOFF"),
    ({"lineage": None}, "INPUT_LINEAGE_INCOMPLETE"),
])
def test_input_schema_feature_number_time_and_lineage_failures_are_distinct(changes, reason):
    assert reason in assess(supplied_snapshot=snapshot(**changes)).reason_codes


def test_freshness_uses_explicit_event_age_at_prediction_cutoff_with_equality_allowed():
    assert "INPUT_STALE" not in assess().reason_codes
    assert "INPUT_STALE" in assess(policy=InferencePolicy(max_snapshot_age_seconds=599)).reason_codes
    assert "FRESHNESS_POLICY_MISSING" in assess(policy=InferencePolicy()).reason_codes
    assert "PREDICTION_CUTOFF_IN_FUTURE" in assess(observed=NOW - timedelta(seconds=1)).reason_codes


def test_source_identity_and_timestamp_binding_cannot_be_replaced_by_same_numeric_features():
    changed = snapshot(lineage=catalog(vintage="synthetic-v2"))
    assert changed.values == snapshot().values
    assert "INPUT_SOURCE_MISMATCH" in assess(supplied_snapshot=changed).reason_codes
    assert "INPUT_PROVENANCE_MISMATCH" in assess(supplied_snapshot=snapshot(retrieved_at=NOW)).reason_codes
    assert "INPUT_PROVENANCE_MISMATCH" in assess(supplied_snapshot=snapshot(lineage=catalog(event=None))).reason_codes


def test_acceptance_binding_and_review_clock_are_checked_separately_from_reserved_acceptance():
    result = assess(acceptance=decision(manifest_digest="b" * 64, decided_at=NOW + timedelta(seconds=1)))
    assert "MODEL_ACCEPTANCE_BINDING_MISMATCH" in result.reason_codes
    assert "MODEL_ACCEPTANCE_AFTER_CUTOFF" in result.reason_codes
    assert "MODEL_NOT_ACCEPTED" in result.reason_codes
    code("INVALID_ACCEPTANCE_DECISION", lambda: decision(state=ModelState.ACCEPTED))


def test_acceptance_identity_is_checked_even_when_model_metadata_is_missing():
    result = assess_inference_eligibility(request(), acceptance=decision(run_id="another-run"), assessed_at=NOW)
    assert "MODEL_ACCEPTANCE_BINDING_MISMATCH" in result.reason_codes


def test_newer_context_event_does_not_substitute_for_the_target_stock_event():
    stock = catalog(event=EVENT - timedelta(minutes=1))
    context = catalog(symbol="HPG")
    combined = SourceLineageCatalog(dict(stock.entries) | dict(context.entries))
    result = assess(supplied_snapshot=snapshot(lineage=combined))
    assert "INPUT_PROVENANCE_MISMATCH" in result.reason_codes


def test_assessment_summary_is_bounded_detached_utc_and_has_no_input_payload_or_execution_claim():
    local = timezone(timedelta(hours=7))
    result = assess(observed=NOW.astimezone(local))
    assert result.assessed_at.tzinfo is timezone.utc
    summary = result.summary()
    assert summary == result.to_dict()
    assert summary["assessed_at"] == "2026-12-03T10:00:00Z"
    assert set(summary) == {"schema_version", "policy_version", "assessed_at", "model_state", "reason_codes",
                            "metadata_check_passed", "production_eligible", "runtime_gate", "assessment_digest"}
    summary["reason_codes"].append("changed")
    assert "changed" not in result.reason_codes
    assert "synthetic-source-record" not in json.dumps(result.to_dict())
    with pytest.raises(FrozenInstanceError):
        result.reason_codes = ()


def test_fake_clock_and_forbidden_dependencies_preserve_original_blocked_prediction_contract():
    class Forbidden:
        def __getattribute__(self, name):
            raise AssertionError("Preflight and blocked prediction must not resolve dependencies")
    calls = []
    service = DailyPredictionService(Forbidden(), Forbidden(), clock=lambda: calls.append("clock") or NOW)
    result = service.predict(request())
    assert calls == []
    assert result.probability_up is result.prediction is result.input_snapshot_id is None
    assert result.lineage_verification is result.executed_lineage_ref is None
    assert result.error_code == "RUNTIME_GATE_BLOCKED"
    assessment = service.assess(request(), model=model(), snapshot=snapshot(), acceptance=decision(),
                                policy=InferencePolicy(max_snapshot_age_seconds=600))
    assert calls == ["clock"] and assessment.assessed_at == NOW
    requested = service.predict(request(dataset_ref="synthetic-dataset", snapshot_ref="synthetic-snapshot", lineage_ref="synthetic-lineage"))
    assert requested.lineage_verification == "UNVERIFIED" and requested.executed_lineage_ref is None


@pytest.mark.parametrize("batch", [[], [request()] * 11, "request", {"requests": [request()]}])
def test_batch_limits_reject_empty_oversized_or_implicit_batches(batch):
    code("INVALID_BATCH_REQUEST", lambda: assess_inference_batch(batch, assessed_at=NOW))


def test_bounded_batch_preflight_validates_all_inputs_and_keeps_order_without_recording():
    requests = (request(), request(stock="HPG"))
    results = assess_inference_batch(requests, snapshots=(snapshot(), snapshot(symbol="HPG")), assessed_at=NOW)
    assert len(results) == 2 and results[0].request_digest != results[1].request_digest
    assert all(result.runtime_gate == "BLOCKED" for result in results)
    code("INVALID_BATCH_REQUEST", lambda: assess_inference_batch(requests, policy=InferencePolicy(max_batch_size=1), assessed_at=NOW))
    code("INVALID_INFERENCE_GOVERNANCE", lambda: assess_inference_batch(requests, models=(model(),), assessed_at=NOW))
    code("INVALID_INFERENCE_GOVERNANCE", lambda: assess_inference_batch((request(), object()), assessed_at=NOW))


@pytest.mark.parametrize("operation", [
    lambda: InferencePolicy(max_snapshot_age_seconds=True),
    lambda: InferencePolicy(max_snapshot_age_seconds=-1),
    lambda: InferencePolicy(max_batch_size=True),
    lambda: InferencePolicy(max_batch_size=11),
    lambda: snapshot(snapshot_id="../private"),
    lambda: snapshot(event_time=datetime(2026, 1, 1)),
    lambda: snapshot(feature_names=("same", "same")),
    lambda: assess_inference_eligibility(request(), model={"model_id": "asm_daily_decision_tree"}, assessed_at=NOW),
    lambda: assess_inference_eligibility(request(), assessed_at=datetime(2026, 1, 1)),
    lambda: DailyPredictionService(clock=1),
])
def test_invalid_governance_objects_have_safe_stable_errors(operation):
    code("INVALID_INFERENCE_GOVERNANCE", operation)


def test_changed_supplied_metadata_digest_is_rejected_before_assessment():
    changed = model()
    object.__setattr__(changed, "manifest_digest", "b" * 64)
    code("INVALID_INFERENCE_GOVERNANCE", lambda: assess(supplied_model=changed))
