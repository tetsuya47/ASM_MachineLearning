"""Bounded synthetic drift comparison, with no performance or readiness claim.

The two-sample empirical KS statistic is the largest absolute difference between
empirical CDFs, including ties. Missing-rate delta is signed current minus
baseline; its absolute value is compared with the explicit policy threshold.
Neither is a significance test, a trained detector, or an investment metric.
Probability drift describes model outputs, not predictive performance. Labels,
model selection, threshold tuning, persistence and production promotion are
deliberately outside this pure in-memory boundary.
"""

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from math import isfinite
from re import fullmatch

from asm_ml.core.errors import ContractError
from asm_ml.data.readiness.evidence import canonical_digest


_VERSION = "offline-drift-v1"
_MAX_ROWS = 10000
_MAX_COLUMNS = 512
_MAX_VALUES = 1000000


def _invalid(message):
    raise ContractError("INVALID_OFFLINE_MONITORING", message)


def _identifier(value):
    return type(value) is str and fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", value) is not None


def _utc(value):
    try:
        if type(value) is datetime and value.utcoffset() is not None:
            return value.astimezone(timezone.utc)
    except (ValueError, TypeError, OverflowError):
        pass
    _invalid("Explicit timezone-aware monitoring instants are required.")


def _number(value):
    try:
        if type(value) in (int, float) and isfinite(value):
            return float(value)
    except (ValueError, OverflowError):
        pass
    _invalid("Monitoring numbers must be finite plain numeric values or explicit missing values.")


def _sequence(value, maximum, message):
    if type(value) not in (tuple, list) or len(value) > maximum:
        _invalid(message)
    return tuple(value)


@dataclass(frozen=True, slots=True)
class MonitoringScope:
    symbol: str
    horizon: str
    model_id: str
    model_version: str
    feature_version: str
    schema_digest: str
    run_id: str
    artifact_manifest_sha256: str

    def __post_init__(self):
        if type(self.symbol) is not str or fullmatch(r"[A-Z][A-Z0-9]{0,19}", self.symbol) is None:
            _invalid("A canonical bounded monitoring symbol is required.")
        match = fullmatch(r"intraday:(1m|5m):([1-9][0-9]{0,4})bars", self.horizon) if type(self.horizon) is str else None
        if self.horizon != "1d" and (match is None or int(match[2]) > 10000):
            _invalid("An exact Daily or namespaced Intraday monitoring horizon is required.")
        if any(not _identifier(getattr(self, name)) for name in ("model_id", "model_version", "run_id")):
            _invalid("Bounded explicit model, version and training-run identities are required.")
        if (type(self.feature_version) is not str
                or fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:+-]{0,127}", self.feature_version) is None):
            _invalid("A bounded explicit feature version, including combined context versions, is required.")
        if any(type(value) is not str or fullmatch(r"[a-f0-9]{64}", value) is None
               for value in (self.schema_digest, self.artifact_manifest_sha256)):
            _invalid("Explicit feature-schema and pinned artifact-manifest digests are required.")


@dataclass(frozen=True, slots=True)
class DriftObservation:
    observed_at: datetime
    available_at: datetime
    features: tuple[float | None, ...]
    probability_up: float | None = None

    def __post_init__(self):
        for name in ("observed_at", "available_at"):
            object.__setattr__(self, name, _utc(getattr(self, name)))
        if self.available_at < self.observed_at:
            _invalid("Monitoring availability cannot precede its observation.")
        values = _sequence(self.features, _MAX_COLUMNS, "A bounded explicit feature vector is required.")
        if not values:
            _invalid("A nonempty ordered feature vector is required.")
        object.__setattr__(self, "features", tuple(None if value is None else _number(value) for value in values))
        if self.probability_up is not None:
            probability = _number(self.probability_up)
            if not 0 <= probability <= 1:
                _invalid("A model probability must lie between zero and one.")
            object.__setattr__(self, "probability_up", probability)


@dataclass(frozen=True, slots=True)
class DriftWindow:
    """An explicitly synthetic, complete supplied window; not provider evidence.

    Observation timestamps are unique and ordered in [window_start, window_end).
    Every supplied observation must already be available by window_end. Gaps
    remain caller-supplied sample gaps; no exchange calendar is inferred.
    """

    scope: MonitoringScope
    window_start: datetime
    window_end: datetime
    feature_names: tuple[str, ...]
    observations: tuple[DriftObservation, ...]
    evidence_class: str = "synthetic"
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (type(self.scope) is not MonitoringScope or type(self.evidence_class) is not str
                or self.evidence_class != "synthetic"):
            _invalid("Only typed explicitly synthetic monitoring windows are supported.")
        object.__setattr__(self, "scope", replace(self.scope))
        for name in ("window_start", "window_end"):
            object.__setattr__(self, name, _utc(getattr(self, name)))
        if self.window_start >= self.window_end:
            _invalid("A positive explicit monitoring window is required.")
        names = _sequence(self.feature_names, _MAX_COLUMNS, "A bounded ordered monitoring feature schema is required.")
        if not names or any(not _identifier(name) for name in names) or len(set(names)) != len(names):
            _invalid("Monitoring feature names must be bounded, unique and ordered.")
        object.__setattr__(self, "feature_names", names)
        observations = _sequence(self.observations, _MAX_ROWS, "Monitoring rows exceed the software resource bound.")
        if len(observations) * len(names) > _MAX_VALUES:
            _invalid("Monitoring values exceed the software resource bound.")
        checked = []
        previous = None
        for item in observations:
            if type(item) is not DriftObservation:
                _invalid("Typed monitoring observations are required.")
            item = replace(item)
            if (len(item.features) != len(names) or not self.window_start <= item.observed_at < self.window_end
                    or item.available_at > self.window_end or previous is not None and item.observed_at <= previous):
                _invalid("Monitoring observations must match their schema and ordered available window.")
            checked.append(item)
            previous = item.observed_at
        object.__setattr__(self, "observations", tuple(checked))
        object.__setattr__(self, "content_digest", canonical_digest(self._payload()))

    def _payload(self):
        return {"version": _VERSION, "scope": self.scope, "window_start": self.window_start,
                "window_end": self.window_end, "feature_names": self.feature_names,
                "observations": self.observations, "evidence_class": self.evidence_class}


@dataclass(frozen=True, slots=True)
class DriftPolicy:
    """Explicit software comparison policy; thresholds have no operational default.

    minimum_samples applies to total counts for missing-rate comparison and to
    nonmissing counts for KS independently. A missing-rate flag may therefore
    remain available while KS and the overall metric status are insufficient.
    boundary is 'gt' for strict >, or 'ge' for inclusive >=, for both thresholds.
    Thresholds and minimum counts are caller decisions, never tuned here.
    """

    policy_id: str
    policy_version: str
    minimum_samples: int
    ks_threshold: float
    missing_rate_threshold: float
    boundary: str
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (not _identifier(self.policy_id) or not _identifier(self.policy_version)
                or type(self.minimum_samples) is not int or not 1 <= self.minimum_samples <= _MAX_ROWS
                or type(self.boundary) is not str or self.boundary not in ("gt", "ge")):
            _invalid("An explicit bounded versioned drift policy and threshold boundary are required.")
        for name in ("ks_threshold", "missing_rate_threshold"):
            value = _number(getattr(self, name))
            if not 0 <= value <= 1:
                _invalid("Drift thresholds must lie between zero and one.")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "content_digest", canonical_digest(self._payload()))

    def _payload(self):
        return {"version": _VERSION, "policy_id": self.policy_id, "policy_version": self.policy_version,
                "minimum_samples": self.minimum_samples, "ks_threshold": self.ks_threshold,
                "missing_rate_threshold": self.missing_rate_threshold, "boundary": self.boundary}


@dataclass(frozen=True, slots=True)
class DriftMetric:
    name: str
    baseline_count: int
    current_count: int
    baseline_nonmissing: int
    current_nonmissing: int
    baseline_missing_rate: float | None
    current_missing_rate: float | None
    missing_rate_delta: float | None
    ks_statistic: float | None
    ks_exceeded: bool | None
    missing_rate_exceeded: bool | None
    status: str


@dataclass(frozen=True, slots=True)
class DriftReport:
    scope: MonitoringScope
    baseline_digest: str
    current_digest: str
    policy_digest: str
    assessed_at: datetime
    feature_metrics: tuple[DriftMetric, ...]
    probability_metric: DriftMetric
    data_status: str
    probability_status: str
    evidence_class: str = field(default="synthetic", init=False)
    data_readiness: str = field(default="NOT_READY", init=False)
    production_readiness: str = field(default="BLOCKED", init=False)
    real_readiness_eligible: bool = field(default=False, init=False)
    content_digest: str = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "content_digest", canonical_digest({
            "version": _VERSION, "scope": self.scope, "baseline_digest": self.baseline_digest,
            "current_digest": self.current_digest, "policy_digest": self.policy_digest,
            "assessed_at": self.assessed_at, "feature_metrics": self.feature_metrics,
            "probability_metric": self.probability_metric, "data_status": self.data_status,
            "probability_status": self.probability_status, "evidence_class": self.evidence_class,
            "data_readiness": self.data_readiness, "production_readiness": self.production_readiness,
            "real_readiness_eligible": self.real_readiness_eligible,
        }))


def _ks(left, right):
    """Linear merge after sorting; equal values update both empirical CDFs."""
    left, right = sorted(left), sorted(right)
    first = second = 0
    largest = 0.0
    while first < len(left) or second < len(right):
        value = min(left[first] if first < len(left) else float("inf"),
                    right[second] if second < len(right) else float("inf"))
        while first < len(left) and left[first] <= value:
            first += 1
        while second < len(right) and right[second] <= value:
            second += 1
        largest = max(largest, abs(first / len(left) - second / len(right)))
    return largest


def _metric(name, baseline, current, policy):
    left = tuple(value for value in baseline if value is not None)
    right = tuple(value for value in current if value is not None)
    left_rate = 1 - len(left) / len(baseline) if baseline else None
    right_rate = 1 - len(right) / len(current) if current else None
    delta = right_rate - left_rate if left_rate is not None and right_rate is not None else None
    enough_total = min(len(baseline), len(current)) >= policy.minimum_samples
    enough_nonmissing = min(len(left), len(right)) >= policy.minimum_samples
    ks = _ks(left, right) if enough_nonmissing else None
    exceeds = (lambda value, threshold: value > threshold) if policy.boundary == "gt" else (lambda value, threshold: value >= threshold)
    ks_flag = exceeds(ks, policy.ks_threshold) if enough_nonmissing else None
    missing_flag = exceeds(abs(delta), policy.missing_rate_threshold) if enough_total else None
    status = "INSUFFICIENT_DATA" if not enough_nonmissing else "DRIFT_DETECTED" if ks_flag or missing_flag else "NO_DRIFT_DETECTED"
    return DriftMetric(name, len(baseline), len(current), len(left), len(right),
                       left_rate, right_rate, delta, ks, ks_flag, missing_flag, status)


def _checked(value, kind):
    if type(value) is not kind:
        _invalid("Typed monitoring windows and policy are required.")
    checked = replace(value)
    if checked.content_digest != value.content_digest:
        raise ContractError("MONITORING_DIGEST_MISMATCH", "Monitoring input no longer matches its immutable content digest.")
    return checked


def compare_drift(baseline, current, policy, *, assessed_at):
    """Compare distinct chronological synthetic windows without changing state.

    Feature data_status is INSUFFICIENT_DATA if any feature lacks sufficient
    nonmissing samples, even if another feature flags drift; per-feature results
    retain that flag. Missing-rate flags remain available with sufficient total
    samples even when nonmissing samples are insufficient for KS. Probability
    status is independent, including when model probabilities were not supplied.
    No missing value is replaced by zero.
    """
    baseline = _checked(baseline, DriftWindow)
    current = _checked(current, DriftWindow)
    policy = _checked(policy, DriftPolicy)
    assessed_at = _utc(assessed_at)
    if baseline.scope != current.scope or baseline.feature_names != current.feature_names:
        raise ContractError("MONITORING_SCOPE_MISMATCH", "Drift comparison requires exact symbol, horizon, model, version, training run, pinned artifact and ordered feature identity.")
    if baseline.window_end > current.window_start or assessed_at < current.window_end:
        raise ContractError("MONITORING_TEMPORAL_MISMATCH", "Baseline and current windows must be chronological, nonoverlapping and already complete.")
    metrics = tuple(_metric(name, tuple(item.features[index] for item in baseline.observations),
                            tuple(item.features[index] for item in current.observations), policy)
                    for index, name in enumerate(baseline.feature_names))
    probability = _metric("probability_up", tuple(item.probability_up for item in baseline.observations),
                          tuple(item.probability_up for item in current.observations), policy)
    states = {item.status for item in metrics}
    data_status = "INSUFFICIENT_DATA" if "INSUFFICIENT_DATA" in states else "DRIFT_DETECTED" if "DRIFT_DETECTED" in states else "NO_DRIFT_DETECTED"
    return DriftReport(baseline.scope, baseline.content_digest, current.content_digest,
                       policy.content_digest, assessed_at, metrics, probability, data_status, probability.status)
