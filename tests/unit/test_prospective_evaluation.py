"""Synthetic prediction-before-outcome behavior and fixed metric reuse."""

from dataclasses import FrozenInstanceError, replace
from datetime import timedelta, timezone

import pytest

from asm_ml.forecasting.evaluation import EvaluationPolicy, evaluate_binary
from asm_ml.forecasting.prospective import ProspectiveLedger, ProspectiveOutcome
from unit.artifact_fixtures import artifact_models, saved_artifacts, assert_code
from unit.phase6_fixtures import service_fixture


@pytest.fixture(scope="module")
def receipts(saved_artifacts):
    fixture = service_fixture(saved_artifacts)
    return tuple(fixture.service.predict(replace(fixture.request, request_id=f"prospective-{number}")) for number in range(2))


def record(ledger, receipt, **changes):
    cutoff = receipt.prediction_as_of
    values = {"issued_at": cutoff, "recorded_at": cutoff + timedelta(seconds=1),
              "target_end_at": cutoff + timedelta(days=1)}
    values.update(changes)
    return ledger.record_prediction(receipt, **values)


def outcome(prediction, **changes):
    receipt = prediction.receipt
    values = {"prediction_id": prediction.prediction_id, "prediction_digest": prediction.content_digest,
              "symbol": receipt.symbol, "horizon": receipt.horizon, "model_key": receipt.request.model_key,
              "snapshot_id": receipt.snapshot_id, "target_end_at": prediction.target_end_at, "target": 1,
              "available_at": prediction.target_end_at + timedelta(seconds=1),
              "retrieved_at": prediction.target_end_at + timedelta(seconds=2),
              "provenance_ref": "synthetic:explicit-outcome-assertion", "evidence_class": "synthetic"}
    values.update(changes)
    return ProspectiveOutcome(**values)


def test_prediction_is_pending_then_missing_then_evaluated_and_matches_existing_metrics(receipts):
    ledger = ProspectiveLedger(EvaluationPolicy())
    predictions = tuple(record(ledger, receipt) for receipt in receipts)
    cutoff = receipts[0].prediction_as_of
    pending = ledger.evaluate(as_of=cutoff + timedelta(hours=1))
    group, = pending.groups
    assert group.pending_ids == ("prospective-0", "prospective-1") and group.metrics is None
    assert group.status == "INSUFFICIENT_DATA"
    missing = ledger.evaluate(as_of=predictions[0].target_end_at)
    assert missing.groups[0].missing_ids == group.pending_ids
    for index, prediction in enumerate(predictions):
        observed = outcome(prediction, target=index)
        ledger.record_outcome(observed, recorded_at=observed.retrieved_at + timedelta(seconds=1))
    report = ledger.evaluate(as_of=predictions[0].target_end_at + timedelta(minutes=1))
    group, = report.groups
    assert group.evaluated_ids == ("prospective-0", "prospective-1")
    assert group.metrics == evaluate_binary((0, 1), tuple(receipt.result.probability_up for receipt in receipts))
    assert not group.pending_ids and not group.missing_ids
    assert report.data_readiness == "NOT_READY" and report.production_readiness == "BLOCKED"
    assert report.real_readiness_eligible is False and report.evidence_class == "synthetic"
    assert report.content_digest == ledger.evaluate(as_of=report.evaluated_at).content_digest
    with pytest.raises(FrozenInstanceError):
        predictions[0].target_end_at = cutoff


def test_historical_asof_excludes_future_prediction_and_future_recorded_outcome(receipts):
    ledger = ProspectiveLedger(EvaluationPolicy())
    prediction = record(ledger, receipts[0])
    observed = outcome(prediction)
    ledger.record_outcome(observed, recorded_at=observed.retrieved_at + timedelta(hours=1))
    assert ledger.evaluate(as_of=receipts[0].prediction_as_of).groups == ()
    past = ledger.evaluate(as_of=observed.retrieved_at)
    assert past.groups[0].metrics is None and past.groups[0].missing_ids == (prediction.prediction_id,)
    assert past.outcome_digests == ()


@pytest.mark.parametrize("change", [
    {"symbol": "HPG"}, {"model_key": ("asm_daily_random_forest", "1.0.0", "other-run")},
    {"snapshot_id": "b" * 64}, {"prediction_digest": "b" * 64},
])
def test_outcomes_cannot_cross_prediction_scope(receipts, change):
    ledger = ProspectiveLedger(EvaluationPolicy())
    prediction = record(ledger, receipts[0])
    observed = outcome(prediction, **change)
    assert_code("PROSPECTIVE_OUTCOME_MISMATCH", lambda: ledger.record_outcome(
        observed, recorded_at=observed.retrieved_at))
    assert ledger.outcomes == ()


def test_outcome_event_must_be_exact_declared_target(receipts):
    ledger = ProspectiveLedger(EvaluationPolicy())
    prediction = record(ledger, receipts[0])
    observed = outcome(prediction, target_end_at=prediction.target_end_at - timedelta(minutes=1))
    assert_code("PROSPECTIVE_OUTCOME_MISMATCH", lambda: ledger.record_outcome(observed, recorded_at=observed.retrieved_at))


def test_outcomes_require_prior_prediction_and_cannot_overwrite(receipts):
    ledger = ProspectiveLedger(EvaluationPolicy())
    other = ProspectiveLedger(EvaluationPolicy())
    prediction = record(other, receipts[0])
    observed = outcome(prediction)
    assert_code("PROSPECTIVE_PREDICTION_MISSING", lambda: ledger.record_outcome(observed, recorded_at=observed.retrieved_at))
    record(ledger, receipts[0])
    ledger.record_outcome(observed, recorded_at=observed.retrieved_at)
    assert_code("PROSPECTIVE_OUTCOME_EXISTS", lambda: ledger.record_outcome(
        replace(observed, target=0), recorded_at=observed.retrieved_at))
    assert ledger.outcomes[0].outcome.target == 1


@pytest.mark.parametrize("clock", ["issued_at", "recorded_at"])
def test_predictions_cannot_be_backdated_before_cutoff(receipts, clock):
    ledger = ProspectiveLedger(EvaluationPolicy())
    assert_code("PROSPECTIVE_LOOKAHEAD", lambda: record(ledger, receipts[0], **{
        clock: receipts[0].prediction_as_of - timedelta(seconds=1)}))


def test_no_retrospective_insertion_after_outcome_event_has_been_recorded(receipts):
    ledger = ProspectiveLedger(EvaluationPolicy())
    first = record(ledger, receipts[0])
    observed = outcome(first)
    ledger.record_outcome(observed, recorded_at=observed.retrieved_at)
    assert_code("PROSPECTIVE_RECORD_BACKDATED", lambda: record(ledger, receipts[1]))
    assert len(ledger.predictions) == 1


def test_outcome_must_be_available_and_retrieved_before_recording(receipts):
    ledger = ProspectiveLedger(EvaluationPolicy())
    prediction = record(ledger, receipts[0])
    observed = outcome(prediction)
    assert_code("PROSPECTIVE_OUTCOME_FUTURE", lambda: ledger.record_outcome(
        observed, recorded_at=prediction.target_end_at))


def test_explicit_timezone_equivalence_reproduces_ledger_digest(receipts):
    first, second = ProspectiveLedger(EvaluationPolicy()), ProspectiveLedger(EvaluationPolicy())
    cutoff = receipts[0].prediction_as_of
    before = record(first, receipts[0])
    after = record(second, receipts[0], issued_at=cutoff.astimezone(timezone(timedelta(hours=7))))
    assert before.content_digest == after.content_digest


@pytest.mark.parametrize("target", [True, False, 0.5, None, 2, -1])
def test_target_contract_retains_missing_and_invalid_states(receipts, target):
    prediction = record(ProspectiveLedger(EvaluationPolicy()), receipts[0])
    assert_code("INVALID_PROSPECTIVE_OUTCOME", lambda: outcome(prediction, target=target))


def test_non_synthetic_outcomes_rejected_before_admission(receipts):
    prediction = record(ProspectiveLedger(EvaluationPolicy()), receipts[0])
    assert_code("REAL_DATA_EXECUTION_BLOCKED", lambda: outcome(prediction, evidence_class="real"))


def test_duplicate_prediction_and_capacity_do_not_mutate_evidence(receipts):
    ledger = ProspectiveLedger(EvaluationPolicy(), max_predictions=1)
    prediction = record(ledger, receipts[0])
    assert_code("PROSPECTIVE_PREDICTION_EXISTS", lambda: record(ledger, receipts[0]))
    assert_code("PROSPECTIVE_CAPACITY_EXCEEDED", lambda: record(ledger, receipts[1]))
    assert ledger.predictions == (prediction,)


def test_no_threshold_retuning_is_allowed_for_existing_daily_output(receipts):
    assert_code("INVALID_PROSPECTIVE_POLICY", lambda: ProspectiveLedger(EvaluationPolicy(threshold=0.6)))


def test_empty_ledger_has_no_fabricated_metrics(receipts):
    report = ProspectiveLedger(EvaluationPolicy()).evaluate(as_of=receipts[0].prediction_as_of)
    assert report.groups == () and not report.prediction_digests and not report.outcome_digests


def test_corrupted_prediction_digest_is_rejected_at_readback(receipts):
    ledger = ProspectiveLedger(EvaluationPolicy())
    prediction = record(ledger, receipts[0])
    object.__setattr__(ledger._predictions[prediction.prediction_id], "content_digest", "b" * 64)
    assert_code("PROSPECTIVE_PREDICTION_CHANGED", lambda: ledger.evaluate(as_of=prediction.target_end_at))


def test_same_session_outcome_event_cannot_masquerade_as_daily_horizon(receipts):
    ledger = ProspectiveLedger(EvaluationPolicy())
    assert_code("PROSPECTIVE_LOOKAHEAD", lambda: record(ledger, receipts[0],
        target_end_at=receipts[0].prediction_as_of + timedelta(minutes=1)))


def test_outcome_readback_checks_outer_recorded_digest(receipts):
    ledger = ProspectiveLedger(EvaluationPolicy())
    prediction = record(ledger, receipts[0])
    observed = outcome(prediction)
    saved = ledger.record_outcome(observed, recorded_at=observed.retrieved_at)
    object.__setattr__(ledger._outcomes[prediction.prediction_id], "recorded_at", saved.recorded_at + timedelta(minutes=1))
    assert_code("PROSPECTIVE_OUTCOME_CHANGED", lambda: ledger.outcomes)


def test_predeclared_policy_cannot_be_changed_after_prediction(receipts):
    ledger = ProspectiveLedger(EvaluationPolicy())
    record(ledger, receipts[0])
    object.__setattr__(ledger._policy, "threshold", 0.6)
    assert_code("PROSPECTIVE_POLICY_CHANGED", lambda: ledger.evaluate(as_of=receipts[0].prediction_as_of))
