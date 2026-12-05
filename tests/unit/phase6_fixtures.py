"""Phase 6 composition of existing generated temporary artifact fixtures."""

from types import SimpleNamespace
from dataclasses import replace
from datetime import timedelta

from asm_ml.registry.candidates import CandidateRegistry
from asm_ml.registry.offline_index import OfflineArtifactIndex
from asm_ml.serving.offline_daily import OfflineDailyInference
from asm_ml.serving.snapshots import OfflineSnapshotManager
from asm_ml.serving.unified import OfflineUnifiedPredictionService, UnifiedPredictionRequest
from unit.artifact_fixtures import MODEL_IDS, request_for


def service_fixture(saved, *, model_id=MODEL_IDS[0], registered_at=None, max_receipts=1000):
    registry = CandidateRegistry()
    entry = registry.register(saved.result.candidates[model_id], saved.result.evaluations[model_id]["validation"],
                              registration_id="synthetic-phase6-registration",
                              registered_at=max(saved.created_at, saved.modeling_request.evaluation_as_of)
                              if registered_at is None else registered_at)
    index = OfflineArtifactIndex(registry, saved.store)
    reference = saved.references[model_id]
    binding = index.bind(*entry.key, reference)
    snapshots = OfflineSnapshotManager()
    daily_request = request_for(reference, saved.features)
    daily_request = replace(daily_request,
                            prediction_as_of=max(daily_request.prediction_as_of,
                                                 saved.modeling_request.evaluation_as_of + timedelta(minutes=1)),
                            max_feature_age=timedelta(hours=2))
    snapshot = snapshots.capture_daily(saved.features, daily_request)
    daily = OfflineDailyInference(saved.store)
    service = OfflineUnifiedPredictionService(index, snapshots, daily, max_receipts=max_receipts)
    request = UnifiedPredictionRequest("synthetic-phase6-prediction", snapshot.snapshot_id, "1d", entry.key)
    return SimpleNamespace(registry=registry, entry=entry, index=index, binding=binding,
                           snapshots=snapshots, snapshot=snapshot, daily=daily, daily_request=daily_request,
                           service=service, request=request)
