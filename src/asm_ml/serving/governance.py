"""Pure metadata preflight; no artifact, provider or registry resolution.

Passing these checks is never authorization to execute a model. The production
gate stays BLOCKED, including for hypothetical accepted metadata. Freshness
requires an explicit policy; no market age threshold is inferred here.
"""

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from math import isfinite
from re import fullmatch

from asm_ml.core.errors import ContractError
from asm_ml.data.lineage import SourceLineageCatalog, checked_source_lineage, lineage_digest
from asm_ml.data.validation.strict_daily import _APPROVED_INDICES, _APPROVED_STOCKS
from asm_ml.forecasting.training import TrainingBoundaryEvidence, training_validation_scope
from asm_ml.registry.acceptance import AcceptanceDecision, ModelState


_SCHEMA_VERSION = "1.0.0"
_MODEL_IDS = frozenset(("asm_daily_logistic_regression", "asm_daily_knn", "asm_daily_decision_tree", "asm_daily_random_forest"))
INFERENCE_REASON_CODES = frozenset({
    "RUNTIME_GATE_BLOCKED", "MODEL_METADATA_MISSING", "MODEL_ACCEPTANCE_MISSING",
    "MODEL_NOT_ACCEPTED", "MODEL_IDENTITY_MISMATCH", "MODEL_VERSION_MISMATCH",
    "MODEL_ACCEPTANCE_BINDING_MISMATCH", "MODEL_TRAINED_AFTER_CUTOFF",
    "MODEL_ACCEPTANCE_AFTER_CUTOFF", "MODEL_LINEAGE_INCOMPLETE",
    "INPUT_SNAPSHOT_MISSING", "INPUT_IDENTITY_MISMATCH", "INPUT_DATASET_MISMATCH",
    "INPUT_SCHEMA_MISMATCH", "INPUT_FEATURE_VERSION_MISMATCH", "INPUT_FEATURE_ORDER_MISMATCH",
    "INPUT_FEATURES_INVALID", "INPUT_TIMESTAMPS_UNKNOWN", "INPUT_AVAILABLE_AFTER_CUTOFF",
    "INPUT_RETRIEVED_AFTER_CUTOFF", "INPUT_EVENT_AFTER_CUTOFF", "INPUT_STALE",
    "INPUT_LINEAGE_INCOMPLETE", "INPUT_PROVENANCE_MISMATCH", "INPUT_SOURCE_MISMATCH",
    "FRESHNESS_POLICY_MISSING", "PREDICTION_CUTOFF_IN_FUTURE",
    "MODEL_DEPENDENCY_AFTER_TRAINING", "MODEL_LINEAGE_TIMESTAMPS_UNKNOWN",
    "INPUT_FINALIZED_AFTER_CUTOFF", "INPUT_LINEAGE_TIMESTAMPS_UNKNOWN",
    "INPUT_TIMESTAMP_CONTRADICTION", "MODEL_TIMESTAMP_CONTRADICTION",
    "INPUT_SNAPSHOT_REFERENCE_MISMATCH", "INPUT_LINEAGE_REFERENCE_MISMATCH",
    "MODEL_TRAINING_EVIDENCE_MISSING",
    "MODEL_SOURCE_MISMATCH",
})


def _invalid(message):
    raise ContractError("INVALID_INFERENCE_GOVERNANCE", message)


def _opaque(value):
    return isinstance(value, str) and fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value) is not None


def _digest(value):
    return isinstance(value, str) and fullmatch(r"[a-f0-9]{64}", value) is not None


def _utc(value):
    try:
        if not isinstance(value, datetime) or value.utcoffset() is None:
            raise ValueError
        return value.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        _invalid("Explicit timezone-aware governance instants are required.")


def _names(value):
    if (not isinstance(value, (tuple, list)) or not 1 <= len(value) <= 512
            or any(not isinstance(name, str) or not name.strip() or len(name) > 128 for name in value)
            or len(set(value)) != len(value)):
        _invalid("A bounded unique ordered feature schema is required.")
    return tuple(value)


def _lineage(value):
    if value is None:
        return None
    try:
        return checked_source_lineage(value)
    except ContractError:
        _invalid("Source lineage failed nested schema, identity or integrity validation.")


@dataclass(frozen=True, slots=True)
class InferencePolicy:
    policy_id: str = "offline-inference-governance"
    policy_version: str = _SCHEMA_VERSION
    max_snapshot_age_seconds: int | None = None
    max_batch_size: int = 10

    def __post_init__(self):
        if (not _opaque(self.policy_id) or self.policy_version != _SCHEMA_VERSION
                or type(self.max_batch_size) is not int or not 1 <= self.max_batch_size <= 10
                or self.max_snapshot_age_seconds is not None and (
                    type(self.max_snapshot_age_seconds) is not int or not 0 <= self.max_snapshot_age_seconds <= 31_536_000)):
            _invalid("A versioned bounded inference policy is required.")


@dataclass(frozen=True, slots=True)
class InferenceModelMetadata:
    model_id: str
    model_version: str
    run_id: str
    dataset_id: str
    schema_digest: str
    feature_version: str
    feature_names: tuple[str, ...]
    manifest_digest: str
    trained_through: datetime
    lineage: SourceLineageCatalog | None = None
    schema_version: str = _SCHEMA_VERSION
    training_evidence: TrainingBoundaryEvidence | None = None
    content_digest: str = field(init=False)

    @training_validation_scope
    def __post_init__(self):
        if (self.schema_version != _SCHEMA_VERSION or not isinstance(self.model_id, str) or self.model_id not in _MODEL_IDS
                or not isinstance(self.model_version, str) or fullmatch(r"[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}", self.model_version) is None
                or not _opaque(self.run_id) or not _opaque(self.dataset_id)
                or not _digest(self.schema_digest) or not _digest(self.manifest_digest)
                or not isinstance(self.feature_version, str) or not 1 <= len(self.feature_version) <= 128):
            _invalid("Versioned supplied model metadata is required.")
        object.__setattr__(self, "feature_names", _names(self.feature_names))
        object.__setattr__(self, "trained_through", _utc(self.trained_through))
        object.__setattr__(self, "lineage", _lineage(self.lineage))
        if self.training_evidence is not None:
            if type(self.training_evidence) is not TrainingBoundaryEvidence:
                _invalid("A typed recorded training boundary is required.")
            try:
                evidence = replace(self.training_evidence)
            except (ContractError, AttributeError, TypeError, ValueError, OverflowError, RecursionError):
                _invalid("Training boundary evidence is malformed.")
            if (evidence.content_digest != self.training_evidence.content_digest
                    or evidence.trained_through != self.trained_through
                    or evidence.lineage_digest != (None if self.lineage is None else self.lineage.content_digest)
                    or any(getattr(evidence.source_partition, name) != getattr(self, name)
                           for name in ("dataset_id", "schema_digest", "feature_version", "feature_names"))):
                _invalid("Training metadata must retain its recorded knowledge boundary and lineage.")
            object.__setattr__(self, "training_evidence", evidence)
        object.__setattr__(self, "content_digest", lineage_digest({
            "schema_version": self.schema_version, "model_id": self.model_id,
            "model_version": self.model_version, "run_id": self.run_id, "dataset_id": self.dataset_id,
            "schema_digest": self.schema_digest, "feature_version": self.feature_version,
            "feature_names": self.feature_names, "manifest_digest": self.manifest_digest,
            "trained_through": self.trained_through,
            "lineage_digest": None if self.lineage is None else self.lineage.content_digest,
            "training_evidence_digest": None if self.training_evidence is None else self.training_evidence.content_digest,
        }))


@dataclass(frozen=True, slots=True)
class InferenceInputSnapshot:
    snapshot_id: str
    symbol: str
    dataset_id: str
    schema_digest: str
    feature_version: str
    feature_names: tuple[str, ...]
    values: tuple[float | int | None, ...]
    event_time: datetime | None
    available_at: datetime | None
    retrieved_at: datetime | None
    lineage: SourceLineageCatalog | None = None
    horizon: str = "1d"
    schema_version: str = _SCHEMA_VERSION
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (self.schema_version != _SCHEMA_VERSION or not _opaque(self.snapshot_id)
                or not isinstance(self.symbol, str) or self.symbol not in _APPROVED_STOCKS or not _opaque(self.dataset_id)
                or not _digest(self.schema_digest) or not isinstance(self.feature_version, str)
                or not 1 <= len(self.feature_version) <= 128 or self.horizon != "1d"
                or not isinstance(self.values, (tuple, list)) or len(self.values) > 512
                or any(value is not None and type(value) not in (bool, int, float) for value in self.values)):
            _invalid("A bounded supplied Daily input snapshot is required.")
        object.__setattr__(self, "feature_names", _names(self.feature_names))
        object.__setattr__(self, "values", tuple(self.values))
        for name in ("event_time", "available_at", "retrieved_at"):
            value = getattr(self, name)
            object.__setattr__(self, name, None if value is None else _utc(value))
        object.__setattr__(self, "lineage", _lineage(self.lineage))
        object.__setattr__(self, "content_digest", lineage_digest({
            "schema_version": self.schema_version, "snapshot_id": self.snapshot_id,
            "symbol": self.symbol, "dataset_id": self.dataset_id, "schema_digest": self.schema_digest,
            "feature_version": self.feature_version, "feature_names": self.feature_names, "values": self.values,
            "event_time": self.event_time, "available_at": self.available_at, "retrieved_at": self.retrieved_at,
            "lineage_digest": None if self.lineage is None else self.lineage.content_digest,
            "horizon": self.horizon,
        }))


@dataclass(frozen=True, slots=True)
class InferenceEligibilityAssessment:
    assessed_at: datetime
    policy_id: str
    policy_version: str
    model_state: str | None
    reason_codes: tuple[str, ...]
    request_digest: str
    model_metadata_digest: str | None = None
    snapshot_digest: str | None = None
    acceptance_decision_id: str | None = None
    schema_version: str = _SCHEMA_VERSION
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (self.schema_version != _SCHEMA_VERSION or not _opaque(self.policy_id)
                or self.policy_version != _SCHEMA_VERSION or not _digest(self.request_digest)
                or self.model_state not in (None, *(state.value for state in ModelState))
                or not isinstance(self.reason_codes, (tuple, list))
                or not self.reason_codes or len(set(self.reason_codes)) != len(self.reason_codes)
                or self.reason_codes[0] != "RUNTIME_GATE_BLOCKED"
                or any(reason not in INFERENCE_REASON_CODES for reason in self.reason_codes)
                or any(value is not None and not _digest(value) for value in (self.model_metadata_digest, self.snapshot_digest))
                or self.acceptance_decision_id is not None and not _opaque(self.acceptance_decision_id)):
            _invalid("A fixed blocked assessment with safe reason codes is required.")
        object.__setattr__(self, "assessed_at", _utc(self.assessed_at))
        object.__setattr__(self, "reason_codes", tuple(self.reason_codes))
        object.__setattr__(self, "content_digest", lineage_digest({
            "schema_version": self.schema_version, "assessed_at": self.assessed_at,
            "policy_id": self.policy_id, "policy_version": self.policy_version, "model_state": self.model_state,
            "reason_codes": self.reason_codes, "request_digest": self.request_digest,
            "model_metadata_digest": self.model_metadata_digest, "snapshot_digest": self.snapshot_digest,
            "acceptance_decision_id": self.acceptance_decision_id,
        }))

    @property
    def metadata_check_passed(self):
        return self.reason_codes == ("RUNTIME_GATE_BLOCKED",)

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
    def executed_lineage_ref(self):
        return None

    def summary(self):
        return {"schema_version": self.schema_version, "policy_version": self.policy_version,
                "assessed_at": self.assessed_at.isoformat().replace("+00:00", "Z"),
                "model_state": self.model_state, "reason_codes": list(self.reason_codes),
                "metadata_check_passed": self.metadata_check_passed, "production_eligible": False,
                "runtime_gate": "BLOCKED", "assessment_digest": self.content_digest}

    def to_dict(self):
        return self.summary()


def _source_map(catalog):
    result = {}
    if catalog is not None:
        for (symbol, _), item in catalog.entries.items():
            if item is not None:
                result.setdefault(symbol, set()).add(item.identity.content_digest)
    return result


def _dependency_clocks(catalog):
    """All supplied dependency clocks, without substituting event for knowledge."""
    for record in catalog.entries.values():
        if record is None:
            yield (None, None, None, None)
        else:
            source = record.provenance
            yield (record.event_time, record.finalized_at,
                   None if source is None else source.available_at,
                   None if source is None else source.retrieved_at)


def _daily_sources_valid(catalog):
    for (symbol, _), record in catalog.entries.items():
        if record is None:
            continue
        expected = "STOCK" if symbol in _APPROVED_STOCKS else "INDEX" if symbol in _APPROVED_INDICES else None
        if expected is None or record.identity.instrument_type != expected or record.identity.interval != "1d":
            return False
    return True


def _contradictory(clocks):
    event, finalized, available, _ = clocks
    return (event is not None and any(instant is not None and event > instant
                                     for instant in (finalized, available))
            or finalized is not None and available is not None and finalized > available)


@training_validation_scope
def assess_inference_eligibility(request, *, model=None, acceptance=None, snapshot=None, policy=None, assessed_at):
    """Assess supplied metadata only; never resolve a reference or dependency."""
    from .daily import DailyPredictionRequest

    if type(request) is not DailyPredictionRequest:
        _invalid("A typed Daily request is required for preflight.")
    request.__post_init__()
    if (model is not None and type(model) is not InferenceModelMetadata
            or snapshot is not None and type(snapshot) is not InferenceInputSnapshot
            or acceptance is not None and type(acceptance) is not AcceptanceDecision
            or policy is not None and type(policy) is not InferencePolicy):
        _invalid("Only typed, already supplied governance metadata is supported.")
    policy = InferencePolicy() if policy is None else policy
    for value in (model, snapshot, acceptance):
        if value is not None and replace(value).content_digest != value.content_digest:
            _invalid("Supplied governance metadata no longer matches its digest.")
    policy = replace(policy)
    observed = _utc(assessed_at)
    cutoff = _utc(request.prediction_as_of)
    reasons = ["RUNTIME_GATE_BLOCKED"]
    if cutoff > observed:
        reasons.append("PREDICTION_CUTOFF_IN_FUTURE")
    if model is None:
        reasons.append("MODEL_METADATA_MISSING")
    else:
        if (model.model_id, model.run_id) != (request.model_id, request.run_id):
            reasons.append("MODEL_IDENTITY_MISMATCH")
        if model.model_version != request.model_version:
            reasons.append("MODEL_VERSION_MISMATCH")
        if model.trained_through > cutoff:
            reasons.append("MODEL_TRAINED_AFTER_CUTOFF")
        if model.training_evidence is None:
            reasons.append("MODEL_TRAINING_EVIDENCE_MISSING")
        if model.lineage is None or model.lineage.completeness != "COMPLETE":
            reasons.append("MODEL_LINEAGE_INCOMPLETE")
        if model.lineage is not None:
            if not _daily_sources_valid(model.lineage):
                reasons.append("MODEL_SOURCE_MISMATCH")
            clocks = tuple(_dependency_clocks(model.lineage))
            if not clocks or any(instant is None for row in clocks for instant in row):
                reasons.append("MODEL_LINEAGE_TIMESTAMPS_UNKNOWN")
            if any(instant is not None and instant > model.trained_through for row in clocks for instant in row):
                reasons.append("MODEL_DEPENDENCY_AFTER_TRAINING")
            if any(_contradictory(row) for row in clocks):
                reasons.append("MODEL_TIMESTAMP_CONTRADICTION")
    if acceptance is None:
        reasons.append("MODEL_ACCEPTANCE_MISSING")
    else:
        if acceptance.state is not ModelState.ACCEPTED or not acceptance.production_eligible:
            reasons.append("MODEL_NOT_ACCEPTED")
        if acceptance.decided_at > cutoff:
            reasons.append("MODEL_ACCEPTANCE_AFTER_CUTOFF")
        acceptance_mismatch = (acceptance.model_id, acceptance.model_version, acceptance.run_id) != (
            request.model_id, request.model_version, request.run_id)
        if model is not None:
            acceptance_mismatch = acceptance_mismatch or any((
                (acceptance.model_id, acceptance.model_version, acceptance.run_id)
                != (model.model_id, model.model_version, model.run_id),
                acceptance.manifest_digest != model.manifest_digest,
                acceptance.dataset_id != model.dataset_id, acceptance.schema_digest != model.schema_digest,
                acceptance.feature_version != model.feature_version,
                acceptance.training_lineage_digest != (None if model.lineage is None else model.lineage.content_digest)))
        if acceptance_mismatch:
            reasons.append("MODEL_ACCEPTANCE_BINDING_MISMATCH")
    if snapshot is None:
        reasons.append("INPUT_SNAPSHOT_MISSING")
    else:
        if snapshot.symbol != request.stock or snapshot.horizon != request.horizon:
            reasons.append("INPUT_IDENTITY_MISMATCH")
        if request.dataset_ref is not None and request.dataset_ref != snapshot.dataset_id:
            reasons.append("INPUT_DATASET_MISMATCH")
        if request.snapshot_ref is not None and request.snapshot_ref != snapshot.snapshot_id:
            reasons.append("INPUT_SNAPSHOT_REFERENCE_MISMATCH")
        if request.lineage_ref is not None and (
                snapshot.lineage is None or request.lineage_ref != snapshot.lineage.content_digest):
            reasons.append("INPUT_LINEAGE_REFERENCE_MISMATCH")
        if model is not None:
            for actual, expected, reason in (
                    (snapshot.dataset_id, model.dataset_id, "INPUT_DATASET_MISMATCH"),
                    (snapshot.schema_digest, model.schema_digest, "INPUT_SCHEMA_MISMATCH"),
                    (snapshot.feature_version, model.feature_version, "INPUT_FEATURE_VERSION_MISMATCH"),
                    (snapshot.feature_names, model.feature_names, "INPUT_FEATURE_ORDER_MISMATCH")):
                if actual != expected:
                    if reason not in reasons:
                        reasons.append(reason)
        try:
            valid_values = len(snapshot.values) == len(snapshot.feature_names) and all(
                type(value) in (int, float) and isfinite(value) for value in snapshot.values)
        except (OverflowError, ValueError, TypeError):
            valid_values = False
        if not valid_values:
            reasons.append("INPUT_FEATURES_INVALID")
        if any(value is None for value in (snapshot.event_time, snapshot.available_at, snapshot.retrieved_at)):
            reasons.append("INPUT_TIMESTAMPS_UNKNOWN")
        for instant, reason in ((snapshot.event_time, "INPUT_EVENT_AFTER_CUTOFF"),
                                (snapshot.available_at, "INPUT_AVAILABLE_AFTER_CUTOFF"),
                                (snapshot.retrieved_at, "INPUT_RETRIEVED_AFTER_CUTOFF")):
            if instant is not None and instant > cutoff:
                reasons.append(reason)
        if policy.max_snapshot_age_seconds is None:
            reasons.append("FRESHNESS_POLICY_MISSING")
        elif snapshot.event_time is not None and (cutoff - snapshot.event_time).total_seconds() > policy.max_snapshot_age_seconds:
            reasons.append("INPUT_STALE")
        catalog = snapshot.lineage
        if catalog is not None:
            if not _daily_sources_valid(catalog):
                reasons.append("INPUT_SOURCE_MISMATCH")
            clocks = tuple(_dependency_clocks(catalog))
            if not clocks or any(instant is None for row in clocks for instant in row):
                reasons.append("INPUT_LINEAGE_TIMESTAMPS_UNKNOWN")
            if any(_contradictory(row) for row in clocks):
                reasons.append("INPUT_TIMESTAMP_CONTRADICTION")
            for index, reason in ((0, "INPUT_EVENT_AFTER_CUTOFF"), (1, "INPUT_FINALIZED_AFTER_CUTOFF"),
                                  (2, "INPUT_AVAILABLE_AFTER_CUTOFF"), (3, "INPUT_RETRIEVED_AFTER_CUTOFF")):
                if reason not in reasons and any(row[index] is not None and row[index] > cutoff for row in clocks):
                    reasons.append(reason)
        if catalog is None or catalog.completeness != "COMPLETE":
            reasons.append("INPUT_LINEAGE_INCOMPLETE")
        else:
            provenance = tuple(item.provenance for item in catalog.entries.values())
            event_times = tuple(item.event_time for (symbol, _), item in catalog.entries.items() if symbol == request.stock)
            if (not event_times
                    or snapshot.available_at != max(item.available_at for item in provenance)
                    or snapshot.retrieved_at != max(item.retrieved_at for item in provenance)
                    or any(instant is None for instant in event_times)
                    or snapshot.event_time != max(instant for instant in event_times if instant is not None)):
                reasons.append("INPUT_PROVENANCE_MISMATCH")
            if ("INPUT_EVENT_AFTER_CUTOFF" not in reasons
                    and any(item.event_time is not None and item.event_time > cutoff for item in catalog.entries.values())):
                reasons.append("INPUT_EVENT_AFTER_CUTOFF")
            trained, supplied = _source_map(None if model is None else model.lineage), _source_map(catalog)
            if model is not None and any(symbol not in trained or identity != trained[symbol] for symbol, identity in supplied.items()):
                if "INPUT_SOURCE_MISMATCH" not in reasons:
                    reasons.append("INPUT_SOURCE_MISMATCH")
    return InferenceEligibilityAssessment(
        observed, policy.policy_id, policy.policy_version,
        None if acceptance is None else acceptance.state.value, tuple(dict.fromkeys(reasons)),
        lineage_digest({name: getattr(request, name) for name in (
            "stock", "model_id", "model_version", "run_id", "prediction_as_of", "horizon",
            "schema_version", "dataset_ref", "snapshot_ref", "lineage_ref")}),
        None if model is None else model.content_digest, None if snapshot is None else snapshot.content_digest,
        None if acceptance is None else acceptance.decision_id,
    )


def assess_inference_batch(requests, *, models=None, acceptances=None, snapshots=None, policy=None, assessed_at):
    """Validate the whole bounded batch before calculating any pure assessment."""
    if policy is not None and type(policy) is not InferencePolicy:
        _invalid("A typed inference policy is required.")
    policy = InferencePolicy() if policy is None else policy
    if not isinstance(requests, (tuple, list)) or not 1 <= len(requests) <= policy.max_batch_size:
        raise ContractError("INVALID_BATCH_REQUEST", "Daily preflight requires a bounded explicit request batch.")
    aligned = []
    for values in (models, acceptances, snapshots):
        values = (None,) * len(requests) if values is None else values
        if not isinstance(values, (tuple, list)) or len(values) != len(requests):
            _invalid("Supplied batch metadata must align with every request.")
        aligned.append(tuple(values))
    # This prevalidation has no I/O or mutation; even a later invalid row cannot
    # leave a partially recorded batch because this module records nothing.
    from .daily import DailyPredictionRequest
    for request in requests:
        if type(request) is not DailyPredictionRequest:
            _invalid("Every batch item must be a typed Daily request.")
        request.__post_init__()
    return tuple(assess_inference_eligibility(request, model=model, acceptance=acceptance,
                 snapshot=snapshot, policy=policy, assessed_at=assessed_at)
                 for request, model, acceptance, snapshot in zip(requests, *aligned))


__all__ = ["InferencePolicy", "InferenceModelMetadata", "InferenceInputSnapshot",
           "InferenceEligibilityAssessment", "INFERENCE_REASON_CODES", "assess_inference_eligibility", "assess_inference_batch"]
