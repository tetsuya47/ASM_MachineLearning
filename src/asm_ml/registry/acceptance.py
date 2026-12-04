"""Versioned, in-memory acceptance review; production approval is unavailable.

References, metrics and digests bind supplied evidence, not its authenticity.
All current manifests and evaluation reports are synthetic. No caller flag,
approval reference or passing metric can create an ACCEPTED decision here.
"""

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from math import isfinite
from re import fullmatch
from threading import RLock

from asm_ml.core.errors import ContractError
from asm_ml.data.lineage import SERIES_IDENTITY_FIELDS
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.forecasting.evaluation import EvaluationReport
from asm_ml.forecasting.stacking import MetaManifest
from asm_ml.forecasting.training import ModelManifest, _lineage_digest, training_validation_scope
from .candidates import CandidateRegistry, _digest, _identifier


class ModelState(str, Enum):
    CANDIDATE = "CANDIDATE"
    EVALUATED = "EVALUATED"
    ACCEPTED = "ACCEPTED"  # Reserved: no trusted real-evidence approval exists.
    REJECTED = "REJECTED"
    BLOCKED = "BLOCKED"


_MODEL_IDS = frozenset({"asm_daily_logistic_regression", "asm_daily_knn",
                        "asm_daily_decision_tree", "asm_daily_random_forest",
                        "asm_daily_oof_logistic_meta"})
_METRICS = frozenset({"sample_count", "accuracy", "precision", "recall", "f1",
                      "balanced_accuracy", "roc_auc", "pr_auc", "brier_score"})


def _error(code, message):
    raise ContractError(code, message)


def _clock(value):
    try:
        if not isinstance(value, datetime) or value.utcoffset() is None:
            raise ValueError
        return value.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        _error("INVALID_ACCEPTANCE_CLOCK", "An explicit timezone-aware review instant is required.")


def _model_identity(model_id, model_version, run_id):
    if (not isinstance(model_id, str) or model_id not in _MODEL_IDS
            or not isinstance(model_version, str)
            or fullmatch(r"[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}", model_version) is None
            or not _identifier(run_id)):
        _error("INVALID_ACCEPTANCE_IDENTITY", "A supported Daily model and bounded version/run identity are required.")


def _manifest(value):
    if type(value) not in (ModelManifest, MetaManifest):
        _error("INVALID_ACCEPTANCE_MANIFEST", "An exact Base or OOF Meta candidate manifest is required.")
    checked = replace(value)
    if checked.content_digest != value.content_digest:
        _error("ACCEPTANCE_MANIFEST_CHANGED", "The manifest no longer matches its recorded digest.")
    return checked


def _report(value):
    if type(value) is not EvaluationReport:
        _error("INVALID_ACCEPTANCE_REPORT", "A typed held-out Validation report is required.")
    # Reject Test before inspecting its metrics. Acceptance never selects or
    # tunes on Test, including a synthetic report with that declared role.
    if value.partition_role != "validation":
        _error("ACCEPTANCE_VALIDATION_REQUIRED", "Only held-out Validation may support acceptance review.")
    return replace(value)


@dataclass(frozen=True, slots=True)
class MetricCriterion:
    """An explicit policy constraint, never a universal financial threshold."""
    metric: str
    operator: str
    threshold: float | int
    minimum_samples: int = 1

    def __post_init__(self):
        if (not isinstance(self.metric, str) or self.metric not in _METRICS
                or not isinstance(self.operator, str) or self.operator not in ("gte", "lte")
                or type(self.threshold) not in (int, float)
                or type(self.minimum_samples) is not int or not 1 <= self.minimum_samples <= 1_000_000):
            _error("INVALID_ACCEPTANCE_CRITERION", "A supported metric, explicit comparator and finite threshold are required.")
        try:
            finite = isfinite(self.threshold)
        except (OverflowError, ValueError, TypeError):
            finite = False
        if (not finite or self.metric == "sample_count" and
                (type(self.threshold) is not int or not 1 <= self.threshold <= 1_000_000)
                or self.metric != "sample_count" and not 0 <= self.threshold <= 1):
            _error("INVALID_ACCEPTANCE_CRITERION", "Metric thresholds must remain within their explicit domain.")


@dataclass(frozen=True, slots=True)
class AcceptancePolicy:
    policy_id: str
    version: str
    model_id: str
    model_version: str
    dataset_id: str
    panel_digest: str
    schema_digest: str
    feature_version: str
    training_config_digest: str
    evaluation_policy_digest: str
    criteria: tuple[MetricCriterion, ...] = ()
    schema_version: str = "1.0.0"
    content_digest: str = field(init=False)

    def __post_init__(self):
        _model_identity(self.model_id, self.model_version, "policy")
        if (not _identifier(self.policy_id) or not isinstance(self.version, str)
                or fullmatch(r"[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}", self.version) is None
                or self.schema_version != "1.0.0"
                or any(not isinstance(value, str) or not value.strip() or len(value) > 128
                       for value in (self.dataset_id, self.feature_version))
                or not all(_digest(value) for value in (self.panel_digest, self.schema_digest,
                    self.training_config_digest, self.evaluation_policy_digest))
                or not isinstance(self.criteria, (tuple, list)) or len(self.criteria) > 32
                or any(type(item) is not MetricCriterion for item in self.criteria)):
            _error("INVALID_ACCEPTANCE_POLICY", "A versioned policy must pin model, data, schema, config and evaluation identities.")
        criteria = tuple(replace(item) for item in self.criteria)
        if len({(item.metric, item.operator) for item in criteria}) != len(criteria):
            _error("INVALID_ACCEPTANCE_POLICY", "Duplicate metric/comparator constraints are ambiguous.")
        object.__setattr__(self, "criteria", criteria)
        object.__setattr__(self, "content_digest", canonical_digest({
            name: getattr(self, name) for name in self.__dataclass_fields__ if name != "content_digest"
        }))


@dataclass(frozen=True, slots=True)
class CriterionResult:
    criterion: MetricCriterion
    observed: float | int | None
    satisfied: bool
    status: str = "VALID"
    reason: str | None = None

    def __post_init__(self):
        if (type(self.criterion) is not MetricCriterion or type(self.satisfied) is not bool
                or self.observed is not None and type(self.observed) not in (int, float)
                or self.status not in ("VALID", "MISSING", "UNDEFINED", "INSUFFICIENT_SAMPLES", "CLASS_DISTRIBUTION")
                or self.status == "VALID" and (self.observed is None or self.reason is not None)
                or self.status != "VALID" and (self.observed is not None or self.satisfied or not _identifier(self.reason))):
            _error("INVALID_ACCEPTANCE_CRITERION", "A criterion result must retain a typed rule and its observed value.")
        replace(self.criterion)
        if self.observed is not None:
            try:
                finite = isfinite(self.observed)
            except (OverflowError, TypeError, ValueError):
                finite = False
            if (not finite or self.criterion.metric == "sample_count" and
                    (type(self.observed) is not int or self.observed < 1)
                    or self.criterion.metric != "sample_count" and not 0 <= self.observed <= 1):
                _error("INVALID_ACCEPTANCE_CRITERION", "Observed metrics must be finite or explicitly undefined.")


def _criterion_result(metrics, criterion):
    """Retain definedness; absence can never satisfy a numeric comparator."""
    if metrics.sample_count < criterion.minimum_samples:
        return CriterionResult(criterion, None, False, "INSUFFICIENT_SAMPLES", "MINIMUM_SAMPLES_NOT_MET")
    if not hasattr(metrics, criterion.metric):
        return CriterionResult(criterion, None, False, "MISSING", "REQUIRED_METRIC_MISSING")
    observed = getattr(metrics, criterion.metric)
    if observed is None:
        reason = getattr(metrics, criterion.metric + "_reason", None) or "METRIC_NOT_DEFINED"
        status = ("CLASS_DISTRIBUTION" if reason in (
            "SINGLE_TRUE_CLASS", "NO_POSITIVE_CLASS", "NO_POSITIVE_CLASS_OR_PREDICTIONS")
            else "MISSING" if reason == "NOT_COMPUTED" else "UNDEFINED")
        return CriterionResult(criterion, None, False, status, reason)
    satisfied = observed >= criterion.threshold if criterion.operator == "gte" else observed <= criterion.threshold
    return CriterionResult(criterion, observed, satisfied)


@dataclass(frozen=True, slots=True)
class AcceptanceDecision:
    decision_id: str
    candidate_id: str
    model_id: str
    model_version: str
    run_id: str
    manifest_digest: str
    evaluation_digest: str
    policy_digest: str
    policy_id: str
    policy_version: str
    state: ModelState
    reason_codes: tuple[str, ...]
    decided_at: datetime
    provenance_ref: str
    dataset_id: str
    panel_digest: str
    schema_digest: str
    feature_version: str
    training_lineage_digest: str | None
    evaluation_lineage_digest: str | None
    criterion_results: tuple[CriterionResult, ...] = ()
    owner_approval_ref: str | None = None
    comparison_digest: str | None = None
    offline_checks_passed: bool = False
    schema_version: str = "1.0.0"
    content_digest: str = field(init=False)

    def __post_init__(self):
        _model_identity(self.model_id, self.model_version, self.run_id)
        if (self.state not in (ModelState.BLOCKED, ModelState.REJECTED)
                or type(self.state) is not ModelState or self.schema_version != "1.0.0"
                or not all(_identifier(value) for value in (self.decision_id, self.candidate_id,
                    self.provenance_ref, self.policy_id))
                or not isinstance(self.policy_version, str)
                or fullmatch(r"[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}", self.policy_version) is None
                or not all(_digest(value) for value in (self.manifest_digest, self.evaluation_digest,
                    self.policy_digest, self.panel_digest, self.schema_digest))
                or any(not isinstance(value, str) or not value.strip() or len(value) > 128
                       for value in (self.dataset_id, self.feature_version))
                or any(value is not None and not _digest(value) for value in (
                    self.training_lineage_digest, self.evaluation_lineage_digest, self.comparison_digest))
                or self.owner_approval_ref is not None and not _identifier(self.owner_approval_ref)
                or not isinstance(self.reason_codes, (tuple, list)) or not self.reason_codes
                or any(not _identifier(code) for code in self.reason_codes)
                or type(self.offline_checks_passed) is not bool
                or self.state is ModelState.REJECTED and self.offline_checks_passed
                or not isinstance(self.criterion_results, (tuple, list))
                or any(type(item) is not CriterionResult for item in self.criterion_results)):
            _error("INVALID_ACCEPTANCE_DECISION", "Only bounded rejected/blocked reviews are supported; trusted acceptance is unavailable.")
        object.__setattr__(self, "decided_at", _clock(self.decided_at))
        object.__setattr__(self, "reason_codes", tuple(dict.fromkeys(self.reason_codes)))
        object.__setattr__(self, "criterion_results", tuple(replace(item) for item in self.criterion_results))
        object.__setattr__(self, "content_digest", canonical_digest({
            name: getattr(self, name) for name in self.__dataclass_fields__ if name != "content_digest"
        }))

    @property
    def production_eligible(self):
        return False

    @property
    def real_readiness_eligible(self):
        return False

    @property
    def runtime_gate(self):
        return "BLOCKED"

    @property
    def approval_status(self):
        return "UNVERIFIED"


@training_validation_scope
def assess_model_acceptance(manifest, report, *, policy, decision_id, candidate_id,
                            decided_at, provenance_ref, owner_approval_ref=None, comparison=None):
    """Review explicit Validation evidence, without artifact I/O or promotion."""
    manifest, report = _manifest(manifest), _report(report)
    if type(policy) is not AcceptancePolicy or replace(policy).content_digest != policy.content_digest:
        _error("INVALID_ACCEPTANCE_POLICY", "An unchanged versioned acceptance policy is required.")
    decided_at = _clock(decided_at)
    if decided_at < manifest.trained_through:
        _error("INVALID_ACCEPTANCE_CLOCK", "Acceptance review cannot precede candidate training.")
    rejected, blocked = [], []
    if getattr(manifest, "training_evidence", None) is None:
        blocked.append("TRAINING_BOUNDARY_EVIDENCE_MISSING")
    if (policy.model_id, policy.model_version) != (manifest.model_id, manifest.model_version):
        rejected.append("MODEL_VERSION_MISMATCH")
    if (policy.dataset_id, policy.panel_digest) != (manifest.dataset_id, manifest.panel_digest):
        rejected.append("DATASET_BINDING_MISMATCH")
    if (policy.schema_digest, policy.feature_version) != (manifest.schema_digest, manifest.feature_version):
        rejected.append("FEATURE_SCHEMA_MISMATCH")
    if policy.training_config_digest != canonical_digest(manifest.config):
        rejected.append("TRAINING_CONFIG_MISMATCH")
    if (report.model_manifest_digest != manifest.content_digest
            or _lineage_digest(report.training_lineage) != _lineage_digest(manifest.lineage)):
        rejected.append("EVALUATION_MANIFEST_MISMATCH")
    if any(getattr(report, name) != getattr(manifest, name) for name in (
            "dataset_id", "panel_digest", "schema_digest", "feature_version")):
        rejected.append("EVALUATION_DATASET_MISMATCH")
    if not _digest(report.prediction_digest) or not _digest(report.partition_digest):
        rejected.append("EVALUATION_BINDING_MISSING")
    evaluation_policy = getattr(report, "policy", None)
    if evaluation_policy is None:
        blocked.append("EVALUATION_POLICY_MISSING")
    elif canonical_digest(evaluation_policy) != policy.evaluation_policy_digest:
        rejected.append("EVALUATION_POLICY_MISMATCH")
    evaluated_at = getattr(report, "evaluation_as_of", None)
    if evaluated_at is None:
        blocked.append("EVALUATION_CLOCK_MISSING")
    elif evaluated_at > decided_at:
        rejected.append("EVALUATION_AFTER_DECISION")
    for catalog in (manifest.lineage, report.evaluation_lineage):
        if (catalog is None or catalog.completeness != "COMPLETE"
                or any(item is None or len(item.identity.series_identity) != len(SERIES_IDENTITY_FIELDS)
                       for item in catalog.entries.values())):
            blocked.append("LINEAGE_INCOMPLETE")
    if manifest.lineage is not None and any(
            item is None or item.provenance is None
            or any(instant is None for instant in (
                item.event_time, item.finalized_at, item.provenance.available_at, item.provenance.retrieved_at))
            for item in manifest.lineage.entries.values()):
        blocked.append("TRAINING_DEPENDENCY_TIMESTAMPS_UNKNOWN")
    if not set(report.by_symbol).issubset(manifest.series_identities):
        rejected.append("EVALUATION_SYMBOL_MISMATCH")
    comparison_digest = None
    if comparison is None:
        blocked.append("COMPARISON_REPORT_REQUIRED")
    else:
        from asm_ml.forecasting.comparison import ModelComparisonReport
        if type(comparison) is not ModelComparisonReport:
            _error("INVALID_ACCEPTANCE_COMPARISON", "A bound four-Base-plus-Meta comparison report is required.")
        checked = replace(comparison)
        comparison_digest = checked.content_digest
        if comparison.content_digest != checked.content_digest:
            rejected.append("COMPARISON_EVIDENCE_CHANGED")
        compared = checked.reports.get(manifest.model_id)
        if (compared is None or canonical_digest(compared) != canonical_digest(report)
                or checked.manifest_digests.get(manifest.model_id) != manifest.content_digest
                or any(getattr(checked, name) != getattr(manifest, name) for name in (
                    "dataset_id", "panel_digest", "schema_digest", "feature_version"))
                or checked.comparison_as_of > decided_at):
            rejected.append("COMPARISON_BINDING_MISMATCH")
        if set(checked.evaluation_keys).intersection(manifest.train_keys):
            rejected.append("TEMPORAL_LEAKAGE_DETECTED")
        if checked.leakage_status != "SYNTHETIC_TEMPORAL_CHECKS_PASSED":
            blocked.append("TEMPORAL_EVIDENCE_UNAVAILABLE")
    results = []
    if not policy.criteria:
        blocked.append("ACCEPTANCE_CRITERIA_UNSPECIFIED")
    # A mismatched report is never used to judge this candidate's metrics.
    if not rejected:
        for criterion in policy.criteria:
            result = _criterion_result(report.overall, criterion)
            results.append(result)
            if result.status != "VALID":
                blocked.extend(("REQUIRED_METRIC_UNAVAILABLE", "METRIC_" + result.status))
        if any(result.status == "VALID" and not result.satisfied for result in results):
            rejected.append("METRIC_CRITERIA_NOT_MET")
    offline_checks_passed = not rejected and not blocked
    if manifest.evidence_class is EvidenceClass.SYNTHETIC:
        blocked.append("SYNTHETIC_EVIDENCE_NOT_ELIGIBLE")
    blocked.extend(("TRUSTED_REAL_EVIDENCE_UNAVAILABLE", "OWNER_APPROVAL_UNVERIFIED", "PRODUCTION_GATE_BLOCKED"))
    # Incomplete required metrics prevent a conclusive metric review, including
    # when another observed metric already misses its explicit threshold.
    state = (ModelState.REJECTED if rejected and all(result.status == "VALID" for result in results)
             else ModelState.BLOCKED)
    return AcceptanceDecision(
        decision_id, candidate_id, manifest.model_id, manifest.model_version, manifest.run_id,
        manifest.content_digest, canonical_digest(report), policy.content_digest, policy.policy_id, policy.version,
        state, tuple(dict.fromkeys(rejected + blocked)),
        decided_at, provenance_ref, manifest.dataset_id, manifest.panel_digest, manifest.schema_digest,
        manifest.feature_version, _lineage_digest(manifest.lineage), _lineage_digest(report.evaluation_lineage),
        tuple(results), owner_approval_ref, comparison_digest, offline_checks_passed,
    )


@dataclass(frozen=True, slots=True)
class AcceptanceEvent:
    sequence_number: int
    candidate_id: str
    model_key: tuple[str, str, str]
    from_state: ModelState | None
    state: ModelState
    recorded_at: datetime
    provenance_ref: str
    manifest_digest: str
    evidence_digest: str | None
    previous_event_digest: str | None
    content_digest: str = field(init=False)

    def __post_init__(self):
        if not isinstance(self.model_key, tuple) or len(self.model_key) != 3:
            _error("INVALID_ACCEPTANCE_EVENT", "Audit events require one fixed model/version/run identity.")
        _model_identity(*self.model_key)
        allowed = ((None, ModelState.CANDIDATE), (ModelState.CANDIDATE, ModelState.EVALUATED),
                   (ModelState.EVALUATED, ModelState.REJECTED), (ModelState.EVALUATED, ModelState.BLOCKED))
        if (type(self.sequence_number) is not int or self.sequence_number < 1
                or not _identifier(self.candidate_id) or not _identifier(self.provenance_ref)
                or (self.from_state, self.state) not in allowed or type(self.state) is not ModelState
                or not _digest(self.manifest_digest)
                or any(value is not None and not _digest(value)
                       for value in (self.evidence_digest, self.previous_event_digest))):
            _error("INVALID_ACCEPTANCE_EVENT", "A review event must represent a supported immutable state transition.")
        object.__setattr__(self, "recorded_at", _clock(self.recorded_at))
        object.__setattr__(self, "content_digest", canonical_digest({
            name: getattr(self, name) for name in self.__dataclass_fields__ if name != "content_digest"
        }))


class AcceptanceLedger:
    """Bounded process-local review history; no auth, persistence or artifacts.

    Base candidates must already exist in the injected CandidateRegistry.
    Meta manifests can be tracked as metadata reviews; this does not change the
    old registry's Base-only registration contract. Terminal reviews are never
    rewritten or reopened; a later experiment needs its own candidate/run.
    """
    def __init__(self, registry=None, *, max_candidates=1000, max_events=10_000):
        if registry is not None and type(registry) is not CandidateRegistry:
            _error("INVALID_ACCEPTANCE_REGISTRY", "An existing in-memory candidate registry is required.")
        if (type(max_candidates) is not int or not 1 <= max_candidates <= 10_000
                or type(max_events) is not int or not 1 <= max_events <= 100_000):
            _error("INVALID_ACCEPTANCE_LIMIT", "Explicit bounded candidate and append-only event capacities are required.")
        self._registry = CandidateRegistry() if registry is None else registry
        self._max_candidates, self._max_events = max_candidates, max_events
        self._candidates, self._keys, self._states, self._reports = {}, {}, {}, {}
        self._decisions, self._decision_ids, self._events = (), set(), ()
        self._lock = RLock()

    def _append(self, candidate_id, state, recorded_at, provenance_ref, evidence_digest):
        if len(self._events) >= self._max_events:
            _error("ACCEPTANCE_CAPACITY_EXCEEDED", "The review audit has reached its explicit capacity.")
        manifest = self._candidates[candidate_id]
        event = AcceptanceEvent(len(self._events) + 1, candidate_id,
            (manifest.model_id, manifest.model_version, manifest.run_id), self._states.get(candidate_id),
            state, recorded_at, provenance_ref, manifest.content_digest, evidence_digest,
            self._events[-1].content_digest if self._events else None)
        self._events += (event,)
        self._states[candidate_id] = state

    def record_candidate(self, manifest, *, candidate_id, recorded_at, provenance_ref):
        manifest, recorded_at = _manifest(manifest), _clock(recorded_at)
        if (not _identifier(candidate_id) or not _identifier(provenance_ref)
                or recorded_at < manifest.trained_through):
            _error("INVALID_ACCEPTANCE_CANDIDATE", "Bounded candidate/provenance references and a post-training clock are required.")
        registration_digest = None
        if type(manifest) is ModelManifest:
            entry = self._registry.get(manifest.model_id, manifest.model_version, manifest.run_id)
            if entry.manifest.content_digest != manifest.content_digest:
                _error("ACCEPTANCE_REGISTRATION_MISMATCH", "Review must reference the exact existing registered candidate.")
            if recorded_at < entry.registered_at:
                _error("INVALID_ACCEPTANCE_CLOCK", "Review cannot precede its candidate registration.")
            registration_digest = entry.content_digest
        key = manifest.model_id, manifest.model_version, manifest.run_id
        with self._lock:
            if candidate_id in self._candidates or key in self._keys:
                _error("ACCEPTANCE_CANDIDATE_EXISTS", "Review identities are append-only and cannot be overwritten.")
            if len(self._candidates) >= self._max_candidates or len(self._events) >= self._max_events:
                _error("ACCEPTANCE_CAPACITY_EXCEEDED", "The review ledger has reached its explicit capacity.")
            self._candidates[candidate_id], self._keys[key] = manifest, candidate_id
            self._append(candidate_id, ModelState.CANDIDATE, recorded_at, provenance_ref, registration_digest)
            return self._events[-1]

    def record_evaluation(self, candidate_id, report, *, recorded_at, provenance_ref):
        report, recorded_at = _report(report), _clock(recorded_at)
        if not _identifier(provenance_ref):
            _error("INVALID_ACCEPTANCE_PROVENANCE", "A bounded review provenance reference is required.")
        with self._lock:
            manifest = self._candidate(candidate_id)
            if self._states[candidate_id] is not ModelState.CANDIDATE:
                _error("INVALID_ACCEPTANCE_TRANSITION", "Only a candidate can enter the evaluated state.")
            if (report.model_manifest_digest != manifest.content_digest
                    or _lineage_digest(report.training_lineage) != _lineage_digest(manifest.lineage)
                    or any(getattr(report, name) != getattr(manifest, name) for name in (
                        "dataset_id", "panel_digest", "schema_digest", "feature_version"))):
                _error("ACCEPTANCE_EVALUATION_MISMATCH", "Evaluation must bind the exact tracked manifest and data references.")
            evaluated_at = getattr(report, "evaluation_as_of", None)
            if recorded_at < self._last_clock(candidate_id) or evaluated_at is not None and evaluated_at > recorded_at:
                _error("INVALID_ACCEPTANCE_CLOCK", "Review history cannot move backwards.")
            self._append(candidate_id, ModelState.EVALUATED, recorded_at, provenance_ref, canonical_digest(report))
            self._reports[candidate_id] = report
            return self._events[-1]

    def decide(self, candidate_id, *, policy, decision_id, decided_at, provenance_ref,
               owner_approval_ref=None, comparison=None):
        if not _identifier(decision_id):
            _error("INVALID_ACCEPTANCE_IDENTITY", "A bounded opaque decision identity is required.")
        with self._lock:
            manifest = self._candidate(candidate_id)
            if self._states[candidate_id] is not ModelState.EVALUATED:
                _error("INVALID_ACCEPTANCE_TRANSITION", "Only an evaluated candidate can receive a terminal review.")
            if decision_id in self._decision_ids:
                _error("ACCEPTANCE_DECISION_EXISTS", "Decision identifiers cannot be reused.")
            decision = assess_model_acceptance(manifest, self._reports[candidate_id], policy=policy,
                decision_id=decision_id, candidate_id=candidate_id, decided_at=decided_at,
                provenance_ref=provenance_ref, owner_approval_ref=owner_approval_ref, comparison=comparison)
            if decision.decided_at < self._last_clock(candidate_id):
                _error("INVALID_ACCEPTANCE_CLOCK", "Review history cannot move backwards.")
            self._append(candidate_id, decision.state, decision.decided_at, provenance_ref, decision.content_digest)
            self._decisions += (decision,)
            self._decision_ids.add(decision_id)
            return decision

    def _candidate(self, candidate_id):
        if not _identifier(candidate_id):
            _error("INVALID_ACCEPTANCE_IDENTITY", "A bounded opaque candidate identity is required.")
        if candidate_id not in self._candidates:
            _error("ACCEPTANCE_CANDIDATE_NOT_FOUND", "The candidate has no review history.")
        return self._candidates[candidate_id]

    def _last_clock(self, candidate_id):
        return next(event.recorded_at for event in reversed(self._events) if event.candidate_id == candidate_id)

    def state(self, candidate_id):
        with self._lock:
            self._candidate(candidate_id)
            return self._states[candidate_id]

    def latest_decision(self, model_id, model_version, run_id):
        _model_identity(model_id, model_version, run_id)
        with self._lock:
            return next((item for item in reversed(self._decisions)
                if (item.model_id, item.model_version, item.run_id) == (model_id, model_version, run_id)), None)

    def state_for_model(self, model_id, model_version, run_id):
        """Read the review lifecycle without treating absence as acceptance."""
        _model_identity(model_id, model_version, run_id)
        with self._lock:
            candidate_id = self._keys.get((model_id, model_version, run_id))
            return None if candidate_id is None else self._states[candidate_id]

    @property
    def decisions(self):
        with self._lock:
            return self._decisions

    @property
    def audit_events(self):
        with self._lock:
            return self._events


__all__ = ["ModelState", "MetricCriterion", "CriterionResult", "AcceptancePolicy", "AcceptanceDecision",
           "AcceptanceEvent", "AcceptanceLedger", "assess_model_acceptance"]
