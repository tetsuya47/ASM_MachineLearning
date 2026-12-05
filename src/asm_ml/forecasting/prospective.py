"""Append-only synthetic prediction-before-outcome evidence, not a backtester.

Clocks, outcome maturity and provenance are explicit caller assertions. A local
monotonic record clock prevents backdating within this ledger instance; it is
not a trusted clock, durable audit store, outcome source or production approval.
Existing fixed-policy binary metrics are reused, never tuned on these outcomes.
"""

from dataclasses import dataclass, field, replace
from datetime import datetime
from threading import RLock
from zoneinfo import ZoneInfo

from asm_ml.core.errors import ContractError
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.forecasting.evaluation import EvaluationPolicy, BinaryMetrics, evaluate_binary, _utc
from asm_ml.registry.candidates import _identity
from asm_ml.serving.unified import UnifiedPredictionReceipt, checked_receipt, _id, _digest


def _fail(code, message):
    raise ContractError(code, message)


def _scope(receipt):
    return (receipt.symbol, receipt.horizon, *receipt.request.model_key,
            receipt.feature_version, receipt.schema_digest, receipt.reference.manifest_sha256)


@dataclass(frozen=True, slots=True)
class ProspectivePrediction:
    receipt: UnifiedPredictionReceipt
    issued_at: datetime
    recorded_at: datetime
    target_end_at: datetime
    policy_digest: str
    content_digest: str = field(init=False)

    def __post_init__(self):
        receipt = checked_receipt(self.receipt)
        if receipt.status != "PREDICTED_OFFLINE" or receipt.result is None:
            _fail("PROSPECTIVE_PREDICTION_UNAVAILABLE", "Only an actual offline model result may enter prospective evaluation.")
        issued, recorded, target = map(_utc, (self.issued_at, self.recorded_at, self.target_end_at))
        if (not receipt.prediction_as_of <= issued <= recorded < target or not _digest(self.policy_digest)
                or target.astimezone(ZoneInfo("Asia/Ho_Chi_Minh")).date() <= receipt.result.trading_date):
            _fail("PROSPECTIVE_LOOKAHEAD", "Prediction issuance and recording must precede its explicit outcome event.")
        for name, value in (("receipt", receipt), ("issued_at", issued), ("recorded_at", recorded), ("target_end_at", target)):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "content_digest", canonical_digest({
            "receipt": receipt.content_digest, "issued_at": issued, "recorded_at": recorded,
            "target_end_at": target, "policy_digest": self.policy_digest,
        }))

    @property
    def prediction_id(self):
        return self.receipt.request.request_id

    @property
    def scope(self):
        return _scope(self.receipt)


@dataclass(frozen=True, slots=True)
class ProspectiveOutcome:
    prediction_id: str
    prediction_digest: str
    symbol: str
    horizon: str
    model_key: tuple[str, str, str]
    snapshot_id: str
    target_end_at: datetime
    target: int
    available_at: datetime
    retrieved_at: datetime
    provenance_ref: str
    evidence_class: str
    content_digest: str = field(init=False)

    def __post_init__(self):
        if self.evidence_class != "synthetic":
            _fail("REAL_DATA_EXECUTION_BLOCKED", "Prospective outcomes must be explicitly declared synthetic.")
        if (not _id(self.prediction_id) or not _digest(self.prediction_digest) or not _id(self.symbol)
                or not _digest(self.snapshot_id) or self.horizon != "1d"
                or not isinstance(self.model_key, (tuple, list)) or len(self.model_key) != 3
                or any(type(item) is not str or not item for item in self.model_key)
                or type(self.target) is not int or self.target not in (0, 1)
                or not _id(self.provenance_ref)):
            _fail("INVALID_PROSPECTIVE_OUTCOME", "An exact binary outcome needs prediction, scope and provenance identity.")
        _identity(*self.model_key)
        event, available, retrieved = map(_utc, (self.target_end_at, self.available_at, self.retrieved_at))
        if available < event or retrieved < event:
            _fail("PROSPECTIVE_OUTCOME_FUTURE", "Outcome availability and retrieval cannot precede its event.")
        object.__setattr__(self, "model_key", tuple(self.model_key))
        for name, value in (("target_end_at", event), ("available_at", available), ("retrieved_at", retrieved)):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "content_digest", canonical_digest({
            name: getattr(self, name) for name in self.__dataclass_fields__ if name != "content_digest"
        }))


@dataclass(frozen=True, slots=True)
class RecordedOutcome:
    outcome: ProspectiveOutcome
    recorded_at: datetime
    content_digest: str = field(init=False)

    def __post_init__(self):
        if type(self.outcome) is not ProspectiveOutcome:
            _fail("INVALID_PROSPECTIVE_OUTCOME", "A typed synthetic outcome is required.")
        outcome, recorded = replace(self.outcome), _utc(self.recorded_at)
        if outcome.content_digest != self.outcome.content_digest or recorded < max(outcome.available_at, outcome.retrieved_at):
            _fail("PROSPECTIVE_OUTCOME_FUTURE", "The recorded outcome must already be available and retrieved.")
        object.__setattr__(self, "outcome", outcome)
        object.__setattr__(self, "recorded_at", recorded)
        object.__setattr__(self, "content_digest", canonical_digest({"outcome": outcome.content_digest, "recorded_at": recorded}))


@dataclass(frozen=True, slots=True)
class ProspectiveGroup:
    scope: tuple[str, ...]
    prediction_ids: tuple[str, ...]
    evaluated_ids: tuple[str, ...]
    pending_ids: tuple[str, ...]
    missing_ids: tuple[str, ...]
    unavailable_ids: tuple[str, ...]
    metrics: BinaryMetrics | None

    @property
    def status(self):
        return "EVALUATED_SYNTHETIC" if self.metrics is not None else "INSUFFICIENT_DATA"


@dataclass(frozen=True, slots=True)
class ProspectiveReport:
    evaluated_at: datetime
    policy: EvaluationPolicy
    groups: tuple[ProspectiveGroup, ...]
    prediction_digests: tuple[str, ...]
    outcome_digests: tuple[str, ...]
    evidence_class: str = field(default="synthetic", init=False)
    data_readiness: str = field(default="NOT_READY", init=False)
    production_readiness: str = field(default="BLOCKED", init=False)
    real_readiness_eligible: bool = field(default=False, init=False)

    @property
    def content_digest(self):
        return canonical_digest(self)


class ProspectiveLedger:
    """One process, explicit monotonic record clocks, no retrospective overwrite."""

    def __init__(self, policy, *, max_predictions=1000):
        if (type(policy) is not EvaluationPolicy or policy.threshold != 0.5
                or type(max_predictions) is not int or not 1 <= max_predictions <= 10000):
            _fail("INVALID_PROSPECTIVE_POLICY", "Predeclare the fixed Daily 0.5 evaluation policy and bounded capacity.")
        self._policy = replace(policy)
        self._policy_digest = self._policy.content_digest
        self._max_predictions = max_predictions
        self._predictions, self._outcomes, self._clock, self._lock = {}, {}, None, RLock()

    def _check_clock(self, instant):
        if self._clock is not None and instant < self._clock:
            _fail("PROSPECTIVE_RECORD_BACKDATED", "Append operations cannot precede the ledger's last recorded event.")

    def _checked_policy(self):
        policy = replace(self._policy)
        if policy.content_digest != self._policy_digest:
            _fail("PROSPECTIVE_POLICY_CHANGED", "The predeclared evaluation policy cannot change after ledger creation.")
        return policy

    def _checked_prediction(self, item):
        checked = replace(item)
        if checked.content_digest != item.content_digest or checked.policy_digest != self._policy_digest:
            _fail("PROSPECTIVE_PREDICTION_CHANGED", "A retained prediction no longer matches its issuance digest.")
        return checked

    @staticmethod
    def _checked_outcome(item):
        checked = replace(item)
        if checked.content_digest != item.content_digest:
            _fail("PROSPECTIVE_OUTCOME_CHANGED", "A retained outcome no longer matches its recorded digest.")
        return checked

    def record_prediction(self, receipt, *, issued_at, recorded_at, target_end_at):
        with self._lock:
            policy = self._checked_policy()
            prediction = ProspectivePrediction(receipt, issued_at, recorded_at, target_end_at, policy.content_digest)
            if prediction.prediction_id in self._predictions:
                _fail("PROSPECTIVE_PREDICTION_EXISTS", "Predictions cannot be replaced after recording.")
            if len(self._predictions) >= self._max_predictions:
                _fail("PROSPECTIVE_CAPACITY_EXCEEDED", "The declared prediction capacity has been reached.")
            self._check_clock(prediction.recorded_at)
            self._predictions[prediction.prediction_id] = prediction
            self._clock = prediction.recorded_at
            return self._checked_prediction(prediction)

    def record_outcome(self, outcome, *, recorded_at):
        recorded = RecordedOutcome(outcome, recorded_at)
        with self._lock:
            self._checked_policy()
            item = self._predictions.get(recorded.outcome.prediction_id)
            if item is None:
                _fail("PROSPECTIVE_PREDICTION_MISSING", "An outcome requires an already recorded prediction.")
            prediction = self._checked_prediction(item)
            receipt = prediction.receipt
            if (recorded.outcome.prediction_digest != prediction.content_digest
                    or recorded.outcome.symbol != receipt.symbol or recorded.outcome.horizon != receipt.horizon
                    or recorded.outcome.model_key != receipt.request.model_key
                    or recorded.outcome.snapshot_id != receipt.snapshot_id
                    or recorded.outcome.target_end_at != prediction.target_end_at
                    or min(recorded.outcome.available_at, recorded.outcome.retrieved_at) <= prediction.recorded_at):
                _fail("PROSPECTIVE_OUTCOME_MISMATCH", "The mature outcome must bind the exact previously recorded prediction scope.")
            if prediction.prediction_id in self._outcomes:
                _fail("PROSPECTIVE_OUTCOME_EXISTS", "Outcome revisions cannot overwrite prospective evidence.")
            self._check_clock(recorded.recorded_at)
            self._outcomes[prediction.prediction_id] = recorded
            self._clock = recorded.recorded_at
            return self._checked_outcome(recorded)

    def evaluate(self, *, as_of):
        """Point-in-time report using only evidence recorded/known by as_of."""
        cutoff = _utc(as_of)
        with self._lock:
            policy = self._checked_policy()
            predictions = tuple(self._checked_prediction(item) for item in self._predictions.values())
            outcomes = {}
            for key, item in self._outcomes.items():
                outcomes[key] = self._checked_outcome(item)
        eligible = tuple(item for item in predictions if item.recorded_at <= cutoff)
        groups = []
        used_outcomes = []
        for scope in sorted({item.scope for item in eligible}):
            members = tuple(sorted((item for item in eligible if item.scope == scope), key=lambda item: item.prediction_id))
            evaluated, pending, missing, unavailable, targets, scores = [], [], [], [], [], []
            for prediction in members:
                key = prediction.prediction_id
                outcome = outcomes.get(key)
                if prediction.target_end_at > cutoff:
                    pending.append(key)
                elif outcome is None or outcome.recorded_at > cutoff:
                    missing.append(key)
                elif max(outcome.outcome.available_at, outcome.outcome.retrieved_at) > cutoff:
                    unavailable.append(key)
                else:
                    evaluated.append(key)
                    targets.append(outcome.outcome.target)
                    scores.append(prediction.receipt.result.probability_up)
                    used_outcomes.append(outcome.content_digest)
            metrics = evaluate_binary(targets, scores, threshold=policy.threshold,
                                      calibration_bins=policy.calibration_bins) if targets else None
            groups.append(ProspectiveGroup(scope, tuple(item.prediction_id for item in members), tuple(evaluated),
                                          tuple(pending), tuple(missing), tuple(unavailable), metrics))
        return ProspectiveReport(cutoff, policy, tuple(groups),
                                 tuple(sorted(item.content_digest for item in eligible)), tuple(sorted(used_outcomes)))

    @property
    def predictions(self):
        with self._lock:
            return tuple(self._checked_prediction(item) for item in self._predictions.values())

    @property
    def outcomes(self):
        with self._lock:
            return tuple(self._checked_outcome(item) for item in self._outcomes.values())


__all__ = ["ProspectivePrediction", "ProspectiveOutcome", "RecordedOutcome", "ProspectiveGroup",
           "ProspectiveReport", "ProspectiveLedger"]
