"""Explicit synthetic governance reviews; never production acceptance."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.lineage import SourceLineageCatalog
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.forecasting import ModelKind, TrainingConfig, fit_asm_candidates
from asm_ml.forecasting.comparison import compare_model_batches
from asm_ml.forecasting.evaluation import evaluate_binary
from asm_ml.forecasting.oof import generate_daily_oof
from asm_ml.forecasting.stacking import fit_meta_candidate
from asm_ml.registry import (
    AcceptanceDecision, AcceptanceLedger, AcceptancePolicy, CandidateRegistry,
    MetricCriterion, ModelState, assess_model_acceptance,
)
from asm_ml.serving import DailyPredictionRequest, DailyPredictionService, InferenceModelMetadata
from contract.test_model_lineage import with_lineage
from unit.test_daily_oof import configuration
from unit.test_daily_training import synthetic_dataset


@pytest.fixture(scope="module")
def evidence():
    dataset = synthetic_dataset(count=64)
    train, validation = with_lineage(dataset.train), with_lineage(dataset.validation)
    config = TrainingConfig(forest_estimators=4)
    candidates = fit_asm_candidates(train, run_id="synthetic-acceptance-bases", config=config)
    oof = generate_daily_oof(train, configuration(train), run_id="synthetic-acceptance-oof", training_config=config)
    meta = fit_meta_candidate(oof, run_id="synthetic-acceptance-meta")
    batches = {kind: candidate.predict(validation) for kind, candidate in candidates.items()}
    now = max(sample.known_through for sample in validation.samples) + timedelta(hours=1)
    comparison = compare_model_batches(batches, meta.predict(batches), validation_partition=validation,
                                       comparison_as_of=now, oof_set=oof)
    candidate = candidates[ModelKind.DECISION_TREE]
    return candidate, meta, comparison, now


def policy_for(manifest, report, *, criteria=(MetricCriterion("sample_count", "gte", 1),)):
    return AcceptancePolicy("synthetic-acceptance", "1.0.0", manifest.model_id, manifest.model_version,
                            manifest.dataset_id, manifest.panel_digest, manifest.schema_digest,
                            manifest.feature_version, canonical_digest(manifest.config),
                            canonical_digest(report.policy), criteria)


def decide(evidence, **changes):
    candidate, _, comparison, now = evidence
    manifest = candidate.manifest
    report = comparison.reports[manifest.model_id]
    values = dict(policy=policy_for(manifest, report), decision_id="synthetic-decision",
                  candidate_id="synthetic-candidate", decided_at=now,
                  provenance_ref="synthetic-owner-review", comparison=comparison)
    values.update(changes)
    return assess_model_acceptance(manifest, report, **values)


def ledger_for(evidence, **limits):
    candidate, _, comparison, now = evidence
    registry = CandidateRegistry()
    registry.register(candidate, comparison.reports[candidate.manifest.model_id],
                      registration_id="synthetic-registration", registered_at=now)
    ledger = AcceptanceLedger(registry, **limits)
    ledger.record_candidate(candidate.manifest, candidate_id="synthetic-candidate",
                            recorded_at=now, provenance_ref="synthetic-review-origin")
    return ledger, registry


def test_complete_passing_synthetic_evidence_is_blocked_even_with_owner_reference(evidence):
    decision = decide(evidence, owner_approval_ref="owner-approval-assertion")
    assert decision.state is ModelState.BLOCKED and decision.offline_checks_passed
    assert set(decision.reason_codes) == {"SYNTHETIC_EVIDENCE_NOT_ELIGIBLE", "TRUSTED_REAL_EVIDENCE_UNAVAILABLE",
                                        "OWNER_APPROVAL_UNVERIFIED", "PRODUCTION_GATE_BLOCKED"}
    assert not decision.production_eligible and not decision.real_readiness_eligible
    assert decision.runtime_gate == "BLOCKED" and decision.approval_status == "UNVERIFIED"
    assert decision.manifest_digest == evidence[0].manifest.content_digest
    with pytest.raises(FrozenInstanceError):
        decision.state = ModelState.ACCEPTED
    with pytest.raises(ContractError) as error:
        replace(decision, state=ModelState.ACCEPTED)
    assert error.value.code == "INVALID_ACCEPTANCE_DECISION"


def test_empty_criteria_and_missing_comparison_have_explicit_blockers(evidence):
    candidate, _, comparison, _ = evidence
    report = comparison.reports[candidate.manifest.model_id]
    decision = decide(evidence, policy=policy_for(candidate.manifest, report, criteria=()), comparison=None)
    assert not decision.offline_checks_passed
    assert {"COMPARISON_REPORT_REQUIRED", "ACCEPTANCE_CRITERIA_UNSPECIFIED"}.issubset(decision.reason_codes)


def test_explicit_failed_policy_criteria_produce_rejection_without_tuning(evidence):
    candidate, _, comparison, _ = evidence
    report = comparison.reports[candidate.manifest.model_id]
    policy = policy_for(candidate.manifest, report,
                        criteria=(MetricCriterion("sample_count", "gte", report.overall.sample_count + 1),))
    decision = decide(evidence, policy=policy)
    assert decision.state is ModelState.REJECTED
    assert decision.reason_codes[0] == "METRIC_CRITERIA_NOT_MET"
    result, = decision.criterion_results
    assert result.observed == report.overall.sample_count and not result.satisfied
    assert result.criterion.threshold == report.overall.sample_count + 1


@pytest.mark.parametrize("field,value,code", [
    ("model_version", "2.0.0", "MODEL_VERSION_MISMATCH"),
    ("dataset_id", "another-dataset", "DATASET_BINDING_MISMATCH"),
    ("panel_digest", "a" * 64, "DATASET_BINDING_MISMATCH"),
    ("schema_digest", "b" * 64, "FEATURE_SCHEMA_MISMATCH"),
    ("feature_version", "different-features", "FEATURE_SCHEMA_MISMATCH"),
    ("training_config_digest", "c" * 64, "TRAINING_CONFIG_MISMATCH"),
    ("evaluation_policy_digest", "d" * 64, "EVALUATION_POLICY_MISMATCH"),
])
def test_policy_identity_mismatch_rejects_before_using_metrics(evidence, field, value, code):
    candidate, _, comparison, _ = evidence
    policy = policy_for(candidate.manifest, comparison.reports[candidate.manifest.model_id])
    decision = decide(evidence, policy=replace(policy, **{field: value}))
    assert decision.state is ModelState.REJECTED and code in decision.reason_codes
    assert not decision.criterion_results


@pytest.mark.parametrize("role", ["test", "train"])
def test_test_or_train_reports_cannot_support_acceptance(evidence, role):
    candidate, _, comparison, now = evidence
    report = comparison.reports[candidate.manifest.model_id]
    with pytest.raises(ContractError) as error:
        assess_model_acceptance(candidate.manifest, replace(report, partition_role=role),
            policy=policy_for(candidate.manifest, report), decision_id="forbidden-report",
            candidate_id="synthetic-candidate", decided_at=now, provenance_ref="synthetic-review")
    assert error.value.code == "ACCEPTANCE_VALIDATION_REQUIRED"


def test_metrics_cannot_be_replaced_without_disagreeing_with_comparison_evidence(evidence):
    candidate, _, comparison, now = evidence
    report = comparison.reports[candidate.manifest.model_id]
    changed = replace(report, prediction_digest="a" * 64)
    decision = assess_model_acceptance(candidate.manifest, changed,
        policy=policy_for(candidate.manifest, report), decision_id="forged-report",
        candidate_id="synthetic-candidate", decided_at=now, provenance_ref="synthetic-review", comparison=comparison)
    assert decision.state is ModelState.REJECTED and "COMPARISON_BINDING_MISMATCH" in decision.reason_codes


def test_ledger_appends_ordered_candidate_evaluation_and_terminal_audit(evidence):
    candidate, _, comparison, now = evidence
    report = comparison.reports[candidate.manifest.model_id]
    ledger, registry = ledger_for(evidence)
    previous = ledger.audit_events
    assert ledger.state("synthetic-candidate") is ModelState.CANDIDATE
    assert ledger.latest_decision(*registry.list_candidates()[0].key) is None
    ledger.record_evaluation("synthetic-candidate", report, recorded_at=now, provenance_ref="synthetic-evaluator")
    decision = ledger.decide("synthetic-candidate", policy=policy_for(candidate.manifest, report),
        decision_id="synthetic-decision", decided_at=now, provenance_ref="synthetic-owner-review", comparison=comparison)
    assert [event.state for event in ledger.audit_events] == [ModelState.CANDIDATE, ModelState.EVALUATED, ModelState.BLOCKED]
    assert [event.sequence_number for event in ledger.audit_events] == [1, 2, 3]
    assert len(previous) == 1
    for first, second in zip(ledger.audit_events, ledger.audit_events[1:]):
        assert second.previous_event_digest == first.content_digest
    assert ledger.decisions == (decision,) and ledger.latest_decision(*registry.list_candidates()[0].key) is decision
    assert registry.list_candidates()[0].acceptance_status == "OFFLINE_CANDIDATE"
    with pytest.raises(ContractError) as error:
        registry.resolve_production(*registry.list_candidates()[0].key)
    assert error.value.code == "MODEL_NOT_APPROVED"
    before = ledger.audit_events, ledger.decisions
    with pytest.raises(ContractError) as error:
        ledger.record_evaluation("synthetic-candidate", report, recorded_at=now, provenance_ref="cannot-reopen")
    assert error.value.code == "INVALID_ACCEPTANCE_TRANSITION"
    assert (ledger.audit_events, ledger.decisions) == before


def test_ledger_capacity_failure_preserves_every_prior_event(evidence):
    candidate, _, comparison, now = evidence
    report = comparison.reports[candidate.manifest.model_id]
    ledger, _ = ledger_for(evidence, max_events=1)
    before = ledger.audit_events
    with pytest.raises(ContractError) as error:
        ledger.record_evaluation("synthetic-candidate", report, recorded_at=now, provenance_ref="synthetic-evaluator")
    assert error.value.code == "ACCEPTANCE_CAPACITY_EXCEEDED"
    assert ledger.audit_events == before and ledger.state("synthetic-candidate") is ModelState.CANDIDATE


def test_meta_reviews_do_not_expand_the_old_base_only_registry_contract(evidence):
    _, meta, comparison, now = evidence
    registry, ledger = CandidateRegistry(), AcceptanceLedger()
    report = comparison.reports[meta.manifest.model_id]
    with pytest.raises(ContractError) as error:
        registry.register(meta, report, registration_id="meta-artifact", registered_at=now)
    assert error.value.code == "UNTRUSTED_REGISTRY_CANDIDATE"
    ledger.record_candidate(meta.manifest, candidate_id="synthetic-meta", recorded_at=now, provenance_ref="meta-origin")
    ledger.record_evaluation("synthetic-meta", report, recorded_at=now, provenance_ref="meta-evaluation")
    decision = ledger.decide("synthetic-meta", policy=policy_for(meta.manifest, report),
        decision_id="synthetic-meta-decision", decided_at=now, provenance_ref="meta-review", comparison=comparison)
    assert decision.state is ModelState.BLOCKED and decision.offline_checks_passed
    assert not registry.list_candidates()


def test_legacy_missing_lineage_and_evaluation_clock_remain_explicit_blockers(evidence):
    candidate, _, comparison, now = evidence
    manifest = replace(candidate.manifest, lineage=None)
    report = comparison.reports[candidate.manifest.model_id]
    report = replace(report, model_manifest_digest=manifest.content_digest, training_lineage=None,
                     evaluation_lineage=SourceLineageCatalog({key: None for key in report.evaluation_lineage.entries}),
                     policy=None, evaluation_as_of=None)
    decision = assess_model_acceptance(manifest, report, policy=policy_for(candidate.manifest,
        comparison.reports[candidate.manifest.model_id]), decision_id="legacy-decision", candidate_id="legacy-candidate",
        decided_at=now, provenance_ref="legacy-review")
    assert decision.state is ModelState.BLOCKED
    assert {"LINEAGE_INCOMPLETE", "EVALUATION_POLICY_MISSING", "EVALUATION_CLOCK_MISSING"}.issubset(decision.reason_codes)
    assert not decision.offline_checks_passed


def test_review_clock_cannot_precede_training_registration_or_known_evaluation(evidence):
    candidate, _, comparison, now = evidence
    for instant in (datetime(2026, 1, 1), candidate.manifest.trained_through - timedelta(microseconds=1)):
        with pytest.raises(ContractError) as error:
            decide(evidence, decided_at=instant)
        assert error.value.code == "INVALID_ACCEPTANCE_CLOCK"
    registry = CandidateRegistry()
    report = comparison.reports[candidate.manifest.model_id]
    registry.register(candidate, report, registration_id="clock-registration", registered_at=now)
    ledger = AcceptanceLedger(registry)
    with pytest.raises(ContractError) as error:
        ledger.record_candidate(candidate.manifest, candidate_id="clock-candidate",
                                 recorded_at=now - timedelta(seconds=1), provenance_ref="clock-origin")
    assert error.value.code == "INVALID_ACCEPTANCE_CLOCK" and not ledger.audit_events
    ledger.record_candidate(candidate.manifest, candidate_id="clock-candidate", recorded_at=now, provenance_ref="clock-origin")
    future_report = replace(report, evaluation_as_of=now + timedelta(seconds=1))
    before = ledger.audit_events
    with pytest.raises(ContractError) as error:
        ledger.record_evaluation("clock-candidate", future_report, recorded_at=now, provenance_ref="clock-evaluation")
    assert error.value.code == "INVALID_ACCEPTANCE_CLOCK" and ledger.audit_events == before


def test_concurrent_candidate_tracking_has_one_append_and_no_duplicate_identity(evidence):
    candidate, _, comparison, now = evidence
    registry = CandidateRegistry()
    registry.register(candidate, comparison.reports[candidate.manifest.model_id],
                      registration_id="concurrent-registration", registered_at=now)
    ledger = AcceptanceLedger(registry)
    def record(index):
        try:
            ledger.record_candidate(candidate.manifest, candidate_id=f"concurrent-{index}",
                                     recorded_at=now, provenance_ref="concurrent-review")
            return "recorded"
        except ContractError as error:
            return error.code
    with ThreadPoolExecutor(max_workers=4) as executor:
        outcomes = tuple(executor.map(record, range(4)))
    assert outcomes.count("recorded") == 1 and outcomes.count("ACCEPTANCE_CANDIDATE_EXISTS") == 3
    assert len(ledger.audit_events) == 1


@pytest.mark.parametrize("field,value", [("decision_id", "../decision"), ("candidate_id", "C:/candidate"),
                                          ("provenance_ref", "https://example.invalid"), ("owner_approval_ref", True)])
def test_decision_provenance_and_identity_are_bounded_opaque_refs(evidence, field, value):
    with pytest.raises(ContractError) as error:
        decide(evidence, **{field: value}, comparison=None)
    assert error.value.code == "INVALID_ACCEPTANCE_DECISION"


@pytest.mark.parametrize("value", [True, None, 0, 100_001])
def test_invalid_audit_capacity_has_a_stable_error(value):
    with pytest.raises(ContractError) as error:
        AcceptanceLedger(max_events=value)
    assert error.value.code == "INVALID_ACCEPTANCE_LIMIT"


@pytest.mark.parametrize("metric,operator,threshold", [
    ("accuracy", "gte", True), ("accuracy", "gte", float("nan")),
    ("accuracy", "gte", 10**10000), ("accuracy", "gte", 1.1),
    ("unknown_metric", "gte", 0.5), ("accuracy", "tune", 0.5),
    ("sample_count", "gte", 1.5),
], ids=("boolean", "nan", "huge-int", "range", "unknown-metric", "tuning", "fractional-count"))
def test_metric_rules_are_explicit_bounded_and_never_autotuned(metric, operator, threshold):
    with pytest.raises(ContractError) as error:
        MetricCriterion(metric, operator, threshold)
    assert error.value.code == "INVALID_ACCEPTANCE_CRITERION"


def decision_with_metrics(evidence, metrics, criteria):
    """Isolate metric review; missing comparison stays an explicit blocker."""
    candidate, _, comparison, now = evidence
    original = comparison.reports[candidate.manifest.model_id]
    report = replace(original, overall=metrics, by_symbol={"VIC": metrics}, by_window={}, windows=(),
                     window_undefined_reasons={}, by_regime={}, regime_unassigned_count=metrics.sample_count)
    return assess_model_acceptance(candidate.manifest, report,
        policy=policy_for(candidate.manifest, report, criteria=criteria), decision_id="metric-definedness",
        candidate_id="metric-candidate", decided_at=now, provenance_ref="synthetic-metric-review")


@pytest.mark.parametrize("metric", ["accuracy", "precision", "recall", "f1", "roc_auc"])
def test_observed_zero_is_a_valid_metric_and_exact_threshold_boundary(evidence, metric):
    metrics = evaluate_binary((0, 1), (1.0, 0.0))
    decision = decision_with_metrics(evidence, metrics, (MetricCriterion(metric, "lte", 0.0),))
    result, = decision.criterion_results
    assert result.observed == 0.0 and result.status == "VALID" and result.reason is None and result.satisfied
    assert "REQUIRED_METRIC_UNAVAILABLE" not in decision.reason_codes
    assert decision.state is ModelState.BLOCKED and not decision.production_eligible


@pytest.mark.parametrize("metric,targets,scores,status,reason", [
    ("precision", (0, 1), (0.1, 0.2), "UNDEFINED", "NO_PREDICTED_POSITIVES"),
    ("recall", (0, 0), (0.8, 0.9), "CLASS_DISTRIBUTION", "NO_POSITIVE_CLASS"),
    ("f1", (0, 0), (0.1, 0.2), "CLASS_DISTRIBUTION", "NO_POSITIVE_CLASS_OR_PREDICTIONS"),
    ("roc_auc", (0, 0), (0.1, 0.9), "CLASS_DISTRIBUTION", "SINGLE_TRUE_CLASS"),
    ("balanced_accuracy", (1, 1), (0.1, 0.9), "CLASS_DISTRIBUTION", "SINGLE_TRUE_CLASS"),
    ("pr_auc", (0, 0), (0.1, 0.9), "CLASS_DISTRIBUTION", "NO_POSITIVE_CLASS"),
])
@pytest.mark.parametrize("operator", ["lte", "gte"])
def test_required_undefined_metric_blocks_without_zero_substitution_or_silent_skip(
        evidence, metric, targets, scores, status, reason, operator):
    decision = decision_with_metrics(evidence, evaluate_binary(targets, scores),
                                     (MetricCriterion(metric, operator, 0.0),))
    result, = decision.criterion_results
    assert result.observed is None and not result.satisfied and result.status == status and result.reason == reason
    assert decision.state is ModelState.BLOCKED
    assert "REQUIRED_METRIC_UNAVAILABLE" in decision.reason_codes
    assert "METRIC_CRITERIA_NOT_MET" not in decision.reason_codes
    assert not decision.offline_checks_passed


def test_required_uncomputed_metric_has_a_missing_status_and_blocks(evidence):
    metrics = replace(evaluate_binary((0, 1), (0.1, 0.9)), pr_auc=None)
    decision = decision_with_metrics(evidence, metrics, (MetricCriterion("pr_auc", "gte", 0.0),))
    result, = decision.criterion_results
    assert (result.observed, result.status, result.reason) == (None, "MISSING", "NOT_COMPUTED")
    assert "METRIC_MISSING" in decision.reason_codes and decision.state is ModelState.BLOCKED


def test_missing_required_precision_blocks_even_when_valid_recall_fails_its_threshold(evidence):
    decision = decision_with_metrics(evidence, evaluate_binary((0, 1), (0.1, 0.2)), (
        MetricCriterion("precision", "gte", 0.0), MetricCriterion("recall", "gte", 0.5)))
    missing, failed = decision.criterion_results
    assert missing.observed is None and missing.status == "UNDEFINED" and not missing.satisfied
    assert failed.observed == 0.0 and failed.status == "VALID" and not failed.satisfied
    assert decision.state is ModelState.BLOCKED and not decision.offline_checks_passed
    assert {"REQUIRED_METRIC_UNAVAILABLE", "METRIC_CRITERIA_NOT_MET"}.issubset(decision.reason_codes)


def test_insufficient_required_metric_blocks_a_bound_review_with_another_failed_criterion(evidence):
    candidate, _, comparison, _ = evidence
    report = comparison.reports[candidate.manifest.model_id]
    count = report.overall.sample_count
    decision = decide(evidence, policy=policy_for(candidate.manifest, report, criteria=(
        MetricCriterion("accuracy", "gte", 0.0, minimum_samples=count + 1),
        MetricCriterion("sample_count", "gte", count + 1))))
    unavailable, failed = decision.criterion_results
    assert unavailable.status == "INSUFFICIENT_SAMPLES" and unavailable.observed is None
    assert failed.status == "VALID" and failed.observed == count and not failed.satisfied
    assert decision.state is ModelState.BLOCKED and not decision.offline_checks_passed
    assert {"METRIC_INSUFFICIENT_SAMPLES", "METRIC_CRITERIA_NOT_MET"}.issubset(decision.reason_codes)


def test_explicit_metric_sample_minimum_has_an_inclusive_boundary(evidence):
    candidate, _, comparison, _ = evidence
    report = comparison.reports[candidate.manifest.model_id]
    count = report.overall.sample_count
    at_boundary = decide(evidence, policy=policy_for(candidate.manifest, report,
        criteria=(MetricCriterion("accuracy", "gte", 0.0, minimum_samples=count),)))
    assert at_boundary.offline_checks_passed and at_boundary.criterion_results[0].status == "VALID"
    insufficient = decide(evidence, policy=policy_for(candidate.manifest, report,
        criteria=(MetricCriterion("accuracy", "lte", 1.0, minimum_samples=count + 1),)))
    result, = insufficient.criterion_results
    assert (result.observed, result.status, result.reason) == (None, "INSUFFICIENT_SAMPLES", "MINIMUM_SAMPLES_NOT_MET")
    assert "METRIC_INSUFFICIENT_SAMPLES" in insufficient.reason_codes
    assert insufficient.state is ModelState.BLOCKED and not insufficient.offline_checks_passed


def test_ledger_candidate_evaluation_acceptance_blocks_insufficient_samples(evidence):
    candidate, _, comparison, now = evidence
    report = comparison.reports[candidate.manifest.model_id]
    ledger, registry = ledger_for(evidence)
    ledger.record_evaluation("synthetic-candidate", report, recorded_at=now, provenance_ref="sample-evaluator")
    decision = ledger.decide("synthetic-candidate", policy=policy_for(candidate.manifest, report,
        criteria=(MetricCriterion("accuracy", "gte", 0.0, minimum_samples=report.overall.sample_count + 1),)),
        decision_id="insufficient-decision", decided_at=now, provenance_ref="sample-review", comparison=comparison)
    assert [event.state for event in ledger.audit_events] == [ModelState.CANDIDATE, ModelState.EVALUATED, ModelState.BLOCKED]
    assert decision.state is ModelState.BLOCKED and not decision.offline_checks_passed
    with pytest.raises(ContractError) as error:
        registry.resolve_production(*registry.list_candidates()[0].key)
    assert error.value.code == "MODEL_NOT_APPROVED"


@pytest.mark.parametrize("minimum", [None, True, 0, -1, 1.0, "2", 1_000_001])
def test_malformed_metric_sample_minimum_is_rejected(minimum):
    with pytest.raises(ContractError) as error:
        MetricCriterion("accuracy", "gte", 0.0, minimum_samples=minimum)
    assert error.value.code == "INVALID_ACCEPTANCE_CRITERION"


@pytest.mark.parametrize("field,value", [("brier_score", float("nan")), ("roc_auc", "0.5"),
                                       ("confusion_matrix", ((True, 0), (0, 1)))])
def test_acceptance_recursively_rejects_malformed_nested_metric_evidence(evidence, field, value):
    candidate, _, comparison, now = evidence
    report = replace(comparison.reports[candidate.manifest.model_id])
    malformed = replace(report.overall)
    object.__setattr__(malformed, field, value)
    object.__setattr__(report, "overall", malformed)
    with pytest.raises(ContractError) as error:
        assess_model_acceptance(candidate.manifest, report,
            policy=policy_for(candidate.manifest, report), decision_id="malformed-metrics",
            candidate_id="malformed-candidate", decided_at=now, provenance_ref="malformed-review")
    assert error.value.code == "INVALID_BINARY_METRICS"


@pytest.mark.parametrize("fail_criteria,expected", [(False, ModelState.BLOCKED), (True, ModelState.REJECTED)])
def test_candidate_review_preflight_and_predict_never_execute_an_unaccepted_model(evidence, fail_criteria, expected):
    candidate, _, comparison, now = evidence
    manifest = candidate.manifest
    report = comparison.reports[manifest.model_id]
    criteria = (MetricCriterion("sample_count", "gte", report.overall.sample_count + int(fail_criteria)),)
    ledger, _ = ledger_for(evidence)
    ledger.record_evaluation("synthetic-candidate", report, recorded_at=now, provenance_ref="e2e-evaluator")
    decision = ledger.decide("synthetic-candidate", policy=policy_for(manifest, report, criteria=criteria),
        decision_id="e2e-decision", decided_at=now, provenance_ref="e2e-review", comparison=comparison)
    assert decision.state is expected and decision.offline_checks_passed is not fail_criteria
    metadata = InferenceModelMetadata(manifest.model_id, manifest.model_version, manifest.run_id,
        manifest.dataset_id, manifest.schema_digest, manifest.feature_version,
        comparison.validation_partition.feature_names, manifest.content_digest,
        manifest.trained_through, manifest.lineage, training_evidence=manifest.training_evidence)
    command = DailyPredictionRequest("VIC", manifest.model_id, manifest.model_version, manifest.run_id, now)
    class ForbiddenDependency:
        def __getattribute__(self, name):
            raise AssertionError("Blocked preflight/predict must not resolve a dependency.")
    service = DailyPredictionService(ForbiddenDependency(), ForbiddenDependency(), clock=lambda: now)
    assessment = service.assess(command, model=metadata, acceptance=decision)
    assert assessment.model_state == expected.value and "MODEL_NOT_ACCEPTED" in assessment.reason_codes
    assert not assessment.production_eligible and not assessment.metadata_check_passed
    response = service.predict(command)
    assert response.status == "blocked" and response.runtime_gate == "BLOCKED"
    assert response.prediction is response.probability_up is None


@pytest.mark.parametrize("clock", ["event_time", "finalized_at"])
def test_unknown_training_dependency_clock_blocks_acceptance_without_fabrication(evidence, clock):
    candidate, _, comparison, now = evidence
    entries = dict(candidate.manifest.lineage.entries)
    key = next(iter(entries))
    entries[key] = replace(entries[key], **{clock: None})
    lineage = SourceLineageCatalog(entries)
    manifest = replace(candidate.manifest, lineage=lineage, training_evidence=None)
    original = comparison.reports[candidate.manifest.model_id]
    report = replace(original, model_manifest_digest=manifest.content_digest, training_lineage=lineage)
    decision = assess_model_acceptance(manifest, report, policy=policy_for(manifest, report),
        decision_id="unknown-clock-decision", candidate_id="unknown-clock-candidate",
        decided_at=now, provenance_ref="synthetic-unknown-clock")
    assert decision.state is ModelState.BLOCKED and not decision.offline_checks_passed
    assert "TRAINING_DEPENDENCY_TIMESTAMPS_UNKNOWN" in decision.reason_codes
    assert getattr(entries[key], clock) is None
