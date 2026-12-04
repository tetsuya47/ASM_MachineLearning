"""Append-only metadata registrations for synthetic, validated candidates.

The estimator is deliberately not retained in a registry entry. Entries bind
the exact immutable training manifest and a Validation report; this is not an
artifact store, acceptance decision, authentication system or production
registry. There is no promotion method. Production resolution always fails.
"""

from dataclasses import dataclass, field
from datetime import datetime
from re import fullmatch
from threading import RLock

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.forecasting.datasets import Partition
from asm_ml.forecasting.evaluation import EvaluationReport
from asm_ml.forecasting.training import ModelKind, ModelManifest, OfflineCandidate, _lineage_digest


_MODEL_IDS = frozenset("asm_daily_" + kind.value for kind in ModelKind)


def _identifier(value: object) -> bool:
    return isinstance(value, str) and fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value) is not None


def _digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _aware(value: object) -> bool:
    try:
        return isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() is not None
    except (TypeError, ValueError, OverflowError):
        return False


def _identity(model_id: object, model_version: object, run_id: object) -> None:
    if (not isinstance(model_id, str) or model_id not in _MODEL_IDS
            or not isinstance(model_version, str)
            or fullmatch(r"[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}", model_version) is None
            or not _identifier(run_id)):
        raise ContractError("INVALID_REGISTRY_IDENTITY", "A fixed Daily model and bounded version/run identity are required.")


@dataclass(frozen=True, slots=True)
class CandidateRegistration:
    registration_id: str
    registered_at: datetime
    manifest: ModelManifest
    validation_report: EvaluationReport
    evaluation_digest: str
    acceptance_status: str = field(default="OFFLINE_CANDIDATE", init=False)
    content_digest: str = field(init=False)

    def __post_init__(self) -> None:
        if (not _identifier(self.registration_id) or not _aware(self.registered_at)
                or type(self.manifest) is not ModelManifest or type(self.validation_report) is not EvaluationReport
                or self.validation_report.partition_role != Partition.VALIDATION.value
                or self.validation_report.model_manifest_digest != self.manifest.content_digest
                or _lineage_digest(self.validation_report.training_lineage) != _lineage_digest(self.manifest.lineage)
                or self.validation_report.dataset_id not in (None, self.manifest.dataset_id)
                or self.validation_report.panel_digest not in (None, self.manifest.panel_digest)
                or self.validation_report.schema_digest not in (None, self.manifest.schema_digest)
                or self.validation_report.feature_version not in (None, self.manifest.feature_version)
                or not _digest(self.validation_report.prediction_digest)
                or self.evaluation_digest != canonical_digest(self.validation_report)
                or self.registered_at < self.manifest.trained_through):
            raise ContractError("INVALID_CANDIDATE_REGISTRATION", "A timestamped candidate registration needs its exact Validation report.")
        if self.manifest.lineage is not None and any(value is None for value in (
                self.validation_report.partition_digest, self.validation_report.dataset_id,
                self.validation_report.panel_digest, self.validation_report.schema_digest,
                self.validation_report.feature_version, self.validation_report.evaluation_lineage)):
            raise ContractError("INVALID_CANDIDATE_REGISTRATION", "Lineage-aware candidates require explicit held-out evaluation lineage.")
        _identity(self.manifest.model_id, self.manifest.model_version, self.manifest.run_id)
        if (self.manifest.acceptance_status != "OFFLINE_CANDIDATE"
                or self.manifest.evidence_class is not EvidenceClass.SYNTHETIC
                or not set(self.validation_report.by_symbol).issubset(self.manifest.series_identities)):
            raise ContractError("INVALID_CANDIDATE_REGISTRATION", "Only synthetic candidates and their known validation symbols may be registered.")
        object.__setattr__(self, "content_digest", canonical_digest({
            "registration_id": self.registration_id, "registered_at": self.registered_at,
            "manifest_digest": self.manifest.content_digest, "evaluation_digest": self.evaluation_digest,
            "acceptance_status": self.acceptance_status,
        }))

    @property
    def key(self) -> tuple[str, str, str]:
        return self.manifest.model_id, self.manifest.model_version, self.manifest.run_id

    @property
    def real_readiness_eligible(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class RegistrationEvent:
    sequence_number: int
    registration_id: str
    registered_at: datetime
    model_key: tuple[str, str, str]
    manifest_digest: str
    evaluation_digest: str
    registration_digest: str
    operation: str = field(default="REGISTER_OFFLINE_CANDIDATE", init=False)
    outcome: str = field(default="REGISTERED", init=False)


class CandidateRegistry:
    """Bounded append-only offline metadata, with immutable read snapshots.

    Only successful mutations produce audit events. Failed registration does
    not mutate prior entries. This local object provides no admin transport or
    authorization claim and cannot resolve a model for production execution.
    """

    __slots__ = ("_entries", "_registration_ids", "_events", "_max_entries", "_lock")

    def __init__(self, *, max_entries: int = 1000) -> None:
        if type(max_entries) is not int or not 1 <= max_entries <= 10_000:
            raise ContractError("INVALID_REGISTRY_LIMIT", "A bounded positive plain integer registry capacity is required.")
        self._entries: dict[tuple[str, str, str], CandidateRegistration] = {}
        self._registration_ids: set[str] = set()
        self._events: tuple[RegistrationEvent, ...] = ()
        self._max_entries = max_entries
        self._lock = RLock()

    def register(
        self, candidate: OfflineCandidate, validation_report: EvaluationReport, *,
        registration_id: str, registered_at: datetime,
    ) -> CandidateRegistration:
        if type(candidate) is not OfflineCandidate:
            raise ContractError("UNTRUSTED_REGISTRY_CANDIDATE", "Only a fixed-factory OfflineCandidate may be registered.")
        if type(validation_report) is not EvaluationReport:
            raise ContractError("INVALID_REGISTRY_EVALUATION", "An explicit typed Validation report is required.")
        if validation_report.partition_role != Partition.VALIDATION.value:
            raise ContractError("REGISTRY_VALIDATION_REQUIRED", "Test and Train reports cannot support candidate registration.")
        manifest = candidate.manifest
        if type(manifest) is not ModelManifest or validation_report.model_manifest_digest != manifest.content_digest:
            raise ContractError("REGISTRY_MANIFEST_MISMATCH", "Validation must bind the exact candidate manifest.")
        entry = CandidateRegistration(registration_id, registered_at, manifest, validation_report,
                                      canonical_digest(validation_report))
        with self._lock:
            if registration_id in self._registration_ids:
                raise ContractError("REGISTRATION_ID_EXISTS", "The registration identifier already exists.")
            if entry.key in self._entries:
                raise ContractError("MODEL_REGISTRATION_EXISTS", "The model/version/run identity already exists.")
            if len(self._entries) >= self._max_entries:
                raise ContractError("REGISTRY_CAPACITY_EXCEEDED", "The offline registry has reached its declared capacity.")
            event = RegistrationEvent(len(self._events) + 1, registration_id, registered_at, entry.key,
                                      manifest.content_digest, entry.evaluation_digest, entry.content_digest)
            self._entries[entry.key] = entry
            self._registration_ids.add(registration_id)
            self._events += (event,)
        return entry

    def get(self, model_id: str, model_version: str, run_id: str) -> CandidateRegistration:
        _identity(model_id, model_version, run_id)
        with self._lock:
            entry = self._entries.get((model_id, model_version, run_id))
        if entry is None:
            raise ContractError("MODEL_NOT_REGISTERED", "The requested offline candidate is not registered.")
        return entry

    def list_candidates(self) -> tuple[CandidateRegistration, ...]:
        with self._lock:
            return tuple(self._entries[key] for key in sorted(self._entries))

    @property
    def audit_events(self) -> tuple[RegistrationEvent, ...]:
        with self._lock:
            return self._events

    def resolve_production(self, model_id: str, model_version: str, run_id: str) -> None:
        _identity(model_id, model_version, run_id)
        raise ContractError("MODEL_NOT_APPROVED", "Offline candidates are not approved for production inference.")


__all__ = ["CandidateRegistration", "CandidateRegistry", "RegistrationEvent"]
