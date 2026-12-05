"""Phase 6 cross-module contracts using generated fixtures and temporary artifacts.

Explicit target instants below are synthetic assertions, never inferred trading
sessions. No real provider, historical dataset or production service is used.
"""

from dataclasses import replace
from datetime import timedelta

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import EvidenceClass
from asm_ml.forecasting.evaluation import EvaluationPolicy
from asm_ml.forecasting.prospective import ProspectiveLedger, ProspectiveOutcome
from asm_ml.intraday.contracts import IntradayHorizon
from asm_ml.registry.candidates import CandidateRegistry
from asm_ml.registry.offline_index import OfflineArtifactIndex
from asm_ml.serving.daily import DailyPredictionRequest, DailyPredictionService
from asm_ml.serving.monitoring import (
    DriftObservation, DriftPolicy, DriftWindow, MonitoringScope, compare_drift,
)
from asm_ml.serving.offline_daily import OfflineDailyInference
from asm_ml.serving.snapshots import OfflineSnapshotManager
from asm_ml.serving.unified import OfflineUnifiedPredictionService, UnifiedPredictionRequest
from unit.artifact_fixtures import (
    MODEL_IDS, artifact_models, assert_code, request_for, saved_artifacts,
)
from unit.intraday_fixtures import feature_fixture


def daily_runtime(saved):
    model_id = MODEL_IDS[0]
    registry = CandidateRegistry()
    entry = registry.register(saved.result.candidates[model_id],
                              saved.result.evaluations[model_id]["validation"],
                              registration_id="synthetic-phase6-contract-registration",
                              registered_at=max(saved.created_at, saved.modeling_request.evaluation_as_of))
    index = OfflineArtifactIndex(registry, saved.store)
    binding = index.bind(*entry.key, saved.references[model_id])
    snapshots = OfflineSnapshotManager()
    service = OfflineUnifiedPredictionService(index, snapshots, OfflineDailyInference(saved.store))
    return registry, entry, binding, snapshots, service


def capture_daily(saved, snapshots, entry, request_id, *, extra_delay=timedelta(0)):
    reference = saved.references[entry.manifest.model_id]
    changes = {"request_id": request_id, "max_feature_age": timedelta(hours=2),
               "prediction_as_of": entry.registered_at + timedelta(minutes=1) + extra_delay}
    request = request_for(reference, saved.features, **changes)
    return snapshots.capture_daily(saved.features, request)


def synthetic_outcome(prediction, *, target=1):
    receipt = prediction.receipt
    return ProspectiveOutcome(
        prediction.prediction_id, prediction.content_digest, receipt.symbol, receipt.horizon,
        receipt.request.model_key, receipt.snapshot_id, prediction.target_end_at, target,
        prediction.target_end_at + timedelta(seconds=1), prediction.target_end_at + timedelta(seconds=2),
        "synthetic-phase6-contract-outcome", "synthetic")


def test_traceable_daily_registry_snapshot_prediction_outcome_monitoring_and_replay(saved_artifacts):
    registry, entry, binding, snapshots, service = daily_runtime(saved_artifacts)
    row = max((row for row in saved_artifacts.features.rows if row.symbol == "VIC"),
              key=lambda row: row.trading_date)
    ledger = ProspectiveLedger(EvaluationPolicy())
    receipts, retained, outcomes, windows = [], [], [], []
    for number in range(2):
        snapshot = capture_daily(saved_artifacts, snapshots, entry, f"synthetic-phase6-contract-{number}",
                                 extra_delay=timedelta(minutes=number))
        receipt = service.predict(UnifiedPredictionRequest(
            f"synthetic-phase6-contract-{number}", snapshot.snapshot_id, "1d", entry.key))
        assert receipt.result.input_snapshot_id == snapshot.snapshot_id
        assert receipt.snapshot_digest == snapshots.get(snapshot.snapshot_id).content_digest
        assert receipt.registration_digest == binding.content_digest
        assert receipt.reference.manifest_sha256 == binding.reference.manifest_sha256
        assert receipt.feature_version == binding.feature_version
        assert receipt.schema_digest == binding.schema_digest
        assert receipt.result.model_id == entry.manifest.model_id
        assert receipt.result.model_version == entry.manifest.model_version
        cutoff = receipt.prediction_as_of
        # These supplied target clocks assert synthetic future events only.
        prediction = ledger.record_prediction(receipt, issued_at=cutoff + timedelta(seconds=1),
                                              recorded_at=cutoff + timedelta(seconds=2),
                                              target_end_at=cutoff + timedelta(days=1))
        scope = MonitoringScope(receipt.symbol, receipt.horizon, receipt.result.model_id,
                                receipt.result.model_version, receipt.feature_version, receipt.schema_digest,
                                receipt.request.model_key[2], receipt.reference.manifest_sha256)
        observation = DriftObservation(cutoff, cutoff, row.values, receipt.result.probability_up)
        windows.append(DriftWindow(scope, cutoff, cutoff + timedelta(seconds=1),
                                   saved_artifacts.features.names, (observation,)))
        receipts.append(receipt)
        retained.append(prediction)
    for prediction in retained:
        outcome = synthetic_outcome(prediction, target=1)
        recorded = ledger.record_outcome(outcome, recorded_at=outcome.retrieved_at)
        outcomes.append(recorded)
    final = ledger.evaluate(as_of=outcomes[-1].recorded_at)
    group, = final.groups
    assert group.evaluated_ids == tuple(item.request.request_id for item in receipts)
    assert group.pending_ids == group.missing_ids == group.unavailable_ids == ()
    assert group.metrics.sample_count == 2
    expected_brier = sum((receipt.result.probability_up - 1) ** 2 for receipt in receipts) / 2
    assert group.metrics.brier_score == pytest.approx(expected_brier)
    assert final.prediction_digests == tuple(sorted(item.content_digest for item in retained))
    assert final.outcome_digests == tuple(sorted(item.content_digest for item in outcomes))
    policy = DriftPolicy("synthetic-phase6-contract-policy", "1", 1, 0.5, 0.5, "gt")
    drift = compare_drift(*windows, policy, assessed_at=windows[-1].window_end)
    assert drift.baseline_digest == windows[0].content_digest
    assert drift.current_digest == windows[1].content_digest
    assert drift.policy_digest == policy.content_digest
    assert drift.probability_metric.baseline_count == drift.probability_metric.current_count == 1
    assert all(metric.ks_statistic == 0.0 for metric in drift.feature_metrics)
    for receipt in receipts:
        assert service.replay(receipt.request.request_id).content_digest == receipt.content_digest
        assert service.get_receipt(receipt.request.request_id).content_digest == receipt.content_digest
    assert len(service.receipts) == len(ledger.predictions) == len(ledger.outcomes) == 2
    assert len(registry_events := registry.audit_events) == 1
    assert registry_events[0].model_key == entry.key
    for evidence in (*receipts, final, drift):
        assert evidence.data_readiness == "NOT_READY"
        assert evidence.production_readiness == "BLOCKED"
        assert evidence.real_readiness_eligible is False


def test_actual_daily_execution_does_not_train_obtain_providers_or_load_configuration(saved_artifacts, monkeypatch):
    import os
    import sklearn.pipeline
    import asm_ml.config.loader as config_module
    import asm_ml.data.providers as provider_module
    import asm_ml.forecasting.modeling as modeling_module
    import asm_ml.forecasting.training as training_module

    registry, entry, _, snapshots, service = daily_runtime(saved_artifacts)
    snapshot = capture_daily(saved_artifacts, snapshots, entry, "synthetic-phase6-no-side-effects")

    def forbidden(*args, **kwargs):
        pytest.fail("Offline Phase 6 execution attempted training, provider, environment or configuration access")

    with monkeypatch.context() as patch:
        patch.setattr(sklearn.pipeline.Pipeline, "fit", forbidden)
        patch.setattr(training_module, "fit_daily_candidate", forbidden)
        patch.setattr(training_module, "fit_asm_candidates", forbidden)
        patch.setattr(modeling_module.DailyModelingWorkflow, "execute", forbidden)
        patch.setattr(config_module, "load_config", forbidden)
        patch.setattr(provider_module, "create_controlled_daily_provider", forbidden)
        patch.setattr(provider_module, "create_vn_market_data_provider", forbidden)
        patch.setattr(os, "getenv", forbidden)
        receipt = service.predict(UnifiedPredictionRequest(
            "synthetic-phase6-no-side-effects", snapshot.snapshot_id, "1d", entry.key))
    assert receipt.status == "PREDICTED_OFFLINE" and receipt.result.probability_up is not None
    command = DailyPredictionRequest("VIC", *entry.key, prediction_as_of=receipt.prediction_as_of)
    production = DailyPredictionService(registry=registry).predict(command)
    assert production.runtime_gate == "BLOCKED" and production.probability_up is None
    assert_code("MODEL_NOT_APPROVED", lambda: registry.resolve_production(*entry.key))


def test_intraday_unavailable_never_routes_into_daily_registry_or_artifact_execution(saved_artifacts, monkeypatch):
    from asm_ml.registry.artifacts import OfflineDailyArtifactStore

    features = feature_fixture()[0]
    row = features.rows[5]
    horizon = IntradayHorizon(features.interval, 3)
    snapshots = OfflineSnapshotManager()
    snapshot = snapshots.capture_intraday(features, horizon, row.symbol, row.event_time,
                                          row.decision_at, timedelta(minutes=1),
                                          evidence_class=EvidenceClass.SYNTHETIC)
    index = OfflineArtifactIndex(CandidateRegistry(), saved_artifacts.store)
    service = OfflineUnifiedPredictionService(index, snapshots, OfflineDailyInference(saved_artifacts.store))

    def forbidden(*args, **kwargs):
        pytest.fail("An unavailable Intraday route must not resolve or execute a Daily model")

    monkeypatch.setattr(OfflineArtifactIndex, "get", forbidden)
    monkeypatch.setattr(CandidateRegistry, "get", forbidden)
    monkeypatch.setattr(OfflineDailyArtifactStore, "load", forbidden)
    monkeypatch.setattr(OfflineDailyInference, "predict", forbidden)
    receipt = service.predict(UnifiedPredictionRequest(
        "synthetic-phase6-intraday-unavailable", snapshot.snapshot_id, horizon.horizon, None))
    assert receipt.status == "BLOCKED" and receipt.error_code == "INTRADAY_MODEL_UNAVAILABLE"
    assert receipt.result is receipt.reference is receipt.registration_digest is None
    assert service.replay(receipt.request.request_id).content_digest == receipt.content_digest
    assert receipt.production_readiness == "BLOCKED" and receipt.data_readiness == "NOT_READY"
    ledger = ProspectiveLedger(EvaluationPolicy())
    assert_code("PROSPECTIVE_PREDICTION_UNAVAILABLE", lambda: ledger.record_prediction(
        receipt, issued_at=row.decision_at, recorded_at=row.decision_at,
        target_end_at=row.decision_at + timedelta(minutes=5)))
    assert ledger.predictions == () and ledger.outcomes == ()


def test_prospective_as_of_reports_never_include_an_outcome_before_recorded_availability(saved_artifacts):
    _, entry, _, snapshots, service = daily_runtime(saved_artifacts)
    snapshot = capture_daily(saved_artifacts, snapshots, entry, "synthetic-phase6-temporal-ledger")
    receipt = service.predict(UnifiedPredictionRequest(
        "synthetic-phase6-temporal-ledger", snapshot.snapshot_id, "1d", entry.key))
    cutoff = receipt.prediction_as_of
    ledger = ProspectiveLedger(EvaluationPolicy())
    prediction = ledger.record_prediction(receipt, issued_at=cutoff, recorded_at=cutoff + timedelta(seconds=1),
                                          target_end_at=cutoff + timedelta(days=1))
    outcome = synthetic_outcome(prediction)
    ledger.record_outcome(outcome, recorded_at=outcome.retrieved_at + timedelta(minutes=1))
    pending, = ledger.evaluate(as_of=cutoff + timedelta(minutes=1)).groups
    assert pending.pending_ids == (prediction.prediction_id,) and pending.metrics is None
    missing, = ledger.evaluate(as_of=outcome.retrieved_at).groups
    assert missing.missing_ids == (prediction.prediction_id,) and missing.metrics is None
    evaluated, = ledger.evaluate(as_of=outcome.retrieved_at + timedelta(minutes=1)).groups
    assert evaluated.evaluated_ids == (prediction.prediction_id,)
    assert evaluated.metrics.sample_count == 1
    assert evaluated.metrics.roc_auc is None


def test_outcome_for_another_snapshot_cannot_enter_executed_prediction_history(saved_artifacts):
    _, entry, _, snapshots, service = daily_runtime(saved_artifacts)
    snapshot = capture_daily(saved_artifacts, snapshots, entry, "synthetic-phase6-mismatched-outcome")
    receipt = service.predict(UnifiedPredictionRequest(
        "synthetic-phase6-mismatched-outcome", snapshot.snapshot_id, "1d", entry.key))
    cutoff = receipt.prediction_as_of
    ledger = ProspectiveLedger(EvaluationPolicy())
    prediction = ledger.record_prediction(receipt, issued_at=cutoff, recorded_at=cutoff,
                                          target_end_at=cutoff + timedelta(days=1))
    outcome = replace(synthetic_outcome(prediction), snapshot_id="a" * 64)
    assert_code("PROSPECTIVE_OUTCOME_MISMATCH", lambda: ledger.record_outcome(
        outcome, recorded_at=outcome.retrieved_at))
    assert ledger.outcomes == ()
    assert service.get_receipt(receipt.request.request_id).content_digest == receipt.content_digest
