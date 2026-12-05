"""Explicit offline routing and reproducible receipts, with no public service.

Daily execution delegates to the established artifact inference boundary.
Intraday has no model and always returns an explicit blocked receipt. No route
constructs a provider, discovers an artifact, trains, selects or promotes a model.
"""

from dataclasses import dataclass, field, replace
from datetime import datetime
from re import fullmatch
from threading import RLock

from asm_ml.core.errors import ContractError
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.registry.artifacts import ArtifactReference
from asm_ml.registry.candidates import _identity
from asm_ml.registry.offline_index import OfflineArtifactIndex
from asm_ml.serving.offline_daily import DailyInferenceRequest, DailyInferenceResult, OfflineDailyInference
from asm_ml.serving.snapshots import OfflineSnapshotManager


def _fail(code, message):
    raise ContractError(code, message)


def _id(value):
    return type(value) is str and fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", value) is not None


def _digest(value):
    return type(value) is str and fullmatch(r"[0-9a-f]{64}", value) is not None


def _horizon(value):
    if value == "1d":
        return True
    if type(value) is not str:
        return False
    match = fullmatch(r"intraday:(1m|5m):([1-9][0-9]{0,4})bars", value)
    return match is not None and int(match[2]) <= 10000


@dataclass(frozen=True, slots=True)
class UnifiedPredictionRequest:
    request_id: str
    snapshot_id: str
    horizon: str
    model_key: tuple[str, str, str] | None

    def __post_init__(self):
        if not _id(self.request_id) or not _digest(self.snapshot_id) or not _horizon(self.horizon):
            _fail("INVALID_UNIFIED_REQUEST", "An explicit request, snapshot and supported horizon are required.")
        if self.horizon == "1d":
            if not isinstance(self.model_key, (tuple, list)) or len(self.model_key) != 3:
                _fail("INVALID_UNIFIED_REQUEST", "Daily routing requires an exact registered model/version/run key.")
            _identity(*self.model_key)
            object.__setattr__(self, "model_key", tuple(self.model_key))
        elif self.model_key is not None:
            _fail("INTRADAY_MODEL_UNAVAILABLE", "No Intraday model identity is available in this offline implementation.")


@dataclass(frozen=True, slots=True)
class UnifiedPredictionReceipt:
    request: UnifiedPredictionRequest
    snapshot_id: str
    snapshot_digest: str
    symbol: str
    prediction_as_of: datetime
    feature_version: str
    schema_digest: str
    registration_digest: str | None
    reference: ArtifactReference | None
    result: DailyInferenceResult | None
    status: str
    error_code: str | None
    evidence_class: str = field(default="synthetic", init=False)
    data_readiness: str = field(default="NOT_READY", init=False)
    production_readiness: str = field(default="BLOCKED", init=False)
    real_readiness_eligible: bool = field(default=False, init=False)
    content_digest: str = field(init=False)

    def __post_init__(self):
        from asm_ml.forecasting.evaluation import _utc

        if (type(self.request) is not UnifiedPredictionRequest or not _id(self.symbol)
                or not _digest(self.snapshot_id) or not _digest(self.snapshot_digest)
                or not _digest(self.schema_digest) or type(self.feature_version) is not str
                or not 1 <= len(self.feature_version) <= 128):
            _fail("INVALID_UNIFIED_RECEIPT", "A receipt must bind an explicit immutable prediction scope.")
        request = replace(self.request)
        cutoff = _utc(self.prediction_as_of)
        if request.snapshot_id != self.snapshot_id:
            _fail("UNIFIED_RESULT_BINDING_MISMATCH", "The request must bind the exact retained snapshot.")
        result, reference = self.result, self.reference
        if request.horizon == "1d":
            if (type(result) is not DailyInferenceResult or type(reference) is not ArtifactReference
                    or not _digest(self.registration_digest) or self.status != "PREDICTED_OFFLINE"
                    or self.error_code is not None):
                _fail("INVALID_UNIFIED_RECEIPT", "Successful Daily receipts require a registered artifact and actual result.")
            reference = replace(reference)
            checked = replace(result)
            if (checked.content_digest != result.content_digest
                    or checked.request_id != request.request_id
                    or (checked.model_id, checked.model_version) != request.model_key[:2]
                    or checked.symbol != self.symbol or checked.prediction_as_of != cutoff
                    or checked.input_snapshot_id != self.snapshot_id
                    or checked.feature_version != self.feature_version or checked.schema_digest != self.schema_digest
                    or (checked.artifact_id, checked.artifact_manifest_sha256) != (
                        reference.artifact_id, reference.manifest_sha256)
                    or (checked.model_id, checked.model_version) != (reference.model_id, reference.model_version)):
                _fail("UNIFIED_RESULT_BINDING_MISMATCH", "The Daily result must retain exact request, model and input identities.")
            result = checked
        elif (result is not None or reference is not None or self.registration_digest is not None
              or self.status != "BLOCKED" or self.error_code != "INTRADAY_MODEL_UNAVAILABLE"):
            _fail("INVALID_UNIFIED_RECEIPT", "Unavailable Intraday models cannot produce a numeric prediction.")
        object.__setattr__(self, "request", request)
        object.__setattr__(self, "prediction_as_of", cutoff)
        object.__setattr__(self, "reference", reference)
        object.__setattr__(self, "result", result)
        object.__setattr__(self, "content_digest", canonical_digest({
            "request": request, "snapshot_id": self.snapshot_id, "snapshot_digest": self.snapshot_digest,
            "symbol": self.symbol,
            "prediction_as_of": cutoff, "feature_version": self.feature_version,
            "schema_digest": self.schema_digest, "registration_digest": self.registration_digest,
            "reference": reference, "result": None if result is None else result.content_digest,
            "status": self.status, "error_code": self.error_code,
            "evidence_class": "synthetic", "data_readiness": "NOT_READY", "production_readiness": "BLOCKED",
        }))

    @property
    def horizon(self):
        return self.request.horizon


def checked_receipt(receipt):
    """Revalidate content bindings; hashes are not proof of trusted issuance."""
    if type(receipt) is not UnifiedPredictionReceipt:
        _fail("INVALID_UNIFIED_RECEIPT", "An executed offline receipt is required.")
    checked = replace(receipt)
    if checked.content_digest != receipt.content_digest:
        _fail("UNIFIED_RECEIPT_CHANGED", "The retained receipt no longer matches its recorded digest.")
    return checked


class OfflineUnifiedPredictionService:
    def __init__(self, index, snapshots, daily, *, max_receipts=1000):
        if (type(index) is not OfflineArtifactIndex or type(snapshots) is not OfflineSnapshotManager
                or type(daily) is not OfflineDailyInference or type(max_receipts) is not int
                or not 1 <= max_receipts <= 10000):
            _fail("INVALID_UNIFIED_SERVICE", "Controlled offline dependencies and a bounded receipt capacity are required.")
        self._index, self._snapshots, self._daily = index, snapshots, daily
        self._max_receipts, self._history, self._lock = max_receipts, {}, RLock()

    def _execute(self, request):
        snapshot = self._snapshots.get(request.snapshot_id)
        if snapshot.horizon != request.horizon:
            _fail("HORIZON_ROUTING_MISMATCH", "The route must match the exact stored horizon.")
        if request.horizon != "1d":
            return UnifiedPredictionReceipt(
                request, snapshot.snapshot_id, snapshot.content_digest, snapshot.symbol, snapshot.prediction_as_of,
                snapshot.feature_version, snapshot.schema_digest, None, None, None,
                "BLOCKED", "INTRADAY_MODEL_UNAVAILABLE")
        binding = self._index.get(*request.model_key)
        if (snapshot.prediction_as_of < binding.registered_at
                or snapshot.prediction_as_of < binding.artifact_created_at):
            _fail("MODEL_NOT_YET_REGISTERED", "The decision must follow recorded registration and artifact creation.")
        if (binding.feature_version != snapshot.feature_version or binding.schema_digest != snapshot.schema_digest):
            _fail("MODEL_FEATURE_VERSION_MISMATCH", "The registered model must match the snapshot feature schema.")
        daily_request = DailyInferenceRequest(
            binding.reference, snapshot.symbol, snapshot.trading_date, snapshot.prediction_as_of,
            snapshot.max_feature_age, request.request_id)
        result = self._daily.predict(snapshot.features, daily_request)
        return UnifiedPredictionReceipt(
            request, snapshot.snapshot_id, snapshot.content_digest, snapshot.symbol, snapshot.prediction_as_of,
            snapshot.feature_version, snapshot.schema_digest, binding.content_digest,
            binding.reference, result, "PREDICTED_OFFLINE", None)

    def predict(self, request):
        if type(request) is not UnifiedPredictionRequest:
            _fail("INVALID_UNIFIED_REQUEST", "A typed explicit offline routing request is required.")
        request = replace(request)
        with self._lock:
            if request.request_id in self._history:
                _fail("PREDICTION_REQUEST_EXISTS", "Request identities are append-only; replay must be explicit.")
            if len(self._history) >= self._max_receipts:
                _fail("PREDICTION_CAPACITY_EXCEEDED", "The declared offline receipt capacity has been reached.")
            receipt = self._execute(request)
            self._history[request.request_id] = receipt
            return checked_receipt(receipt)

    def get_receipt(self, request_id):
        if not _id(request_id):
            _fail("INVALID_UNIFIED_REQUEST", "A bounded request identity is required.")
        with self._lock:
            receipt = self._history.get(request_id)
            if receipt is None:
                _fail("PREDICTION_NOT_FOUND", "No offline receipt exists for that explicit request.")
            return checked_receipt(receipt)

    def replay(self, request_id):
        """Reexecute pinned input/model; never fallback or overwrite a receipt."""
        with self._lock:
            original = self.get_receipt(request_id)
            replayed = self._execute(original.request)
            if replayed.content_digest != original.content_digest:
                _fail("PREDICTION_REPLAY_MISMATCH", "Pinned execution did not reproduce the recorded result.")
            return replayed

    @property
    def receipts(self):
        with self._lock:
            return tuple(checked_receipt(item) for item in self._history.values())


__all__ = ["UnifiedPredictionRequest", "UnifiedPredictionReceipt", "OfflineUnifiedPredictionService", "checked_receipt"]
