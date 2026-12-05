"""Append-only bindings from registered synthetic candidates to pinned artifacts.

This in-memory index reuses the existing registry and artifact loader. It has
no discovery, model selection, promotion, fallback or production execution.
Registration and artifact creation are independent supplied clocks; binding
does not invent a clock or require either publication order.
"""

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from threading import RLock

from asm_ml.core.errors import ContractError
from asm_ml.data.readiness.evidence import canonical_digest
from .artifacts import ArtifactReference, OfflineDailyArtifactStore
from .candidates import CandidateRegistry, _aware, _digest, _identity


def _invalid(code, message):
    raise ContractError(code, message)


@dataclass(frozen=True, slots=True)
class RegisteredArtifact:
    registration_key: tuple[str, str, str]
    reference: ArtifactReference
    feature_version: str
    schema_digest: str
    registration_digest: str
    manifest_digest: str
    metadata_digest: str
    registered_at: datetime
    artifact_created_at: datetime
    horizon: str = field(default="1d", init=False)
    production_readiness: str = field(default="BLOCKED", init=False)
    real_readiness_eligible: bool = field(default=False, init=False)
    evidence_class: str = field(default="synthetic", init=False)
    content_digest: str = field(init=False)

    def __post_init__(self):
        if type(self.registration_key) is not tuple or len(self.registration_key) != 3:
            _invalid("INVALID_ARTIFACT_BINDING", "An exact registered model/version/run key is required.")
        _identity(*self.registration_key)
        if (type(self.reference) is not ArtifactReference
                or not isinstance(self.feature_version, str) or not 1 <= len(self.feature_version) <= 128
                or not all(_digest(value) for value in (
                    self.schema_digest, self.registration_digest, self.manifest_digest, self.metadata_digest))
                or not _aware(self.registered_at) or not _aware(self.artifact_created_at)):
            _invalid("INVALID_ARTIFACT_BINDING", "Pinned identity, schema, evidence digests and explicit clocks are required.")
        reference = replace(self.reference)
        if self.registration_key[:2] != (reference.model_id, reference.model_version):
            _invalid("ARTIFACT_BINDING_IDENTITY_MISMATCH", "The artifact must identify the registered model and version.")
        object.__setattr__(self, "reference", reference)
        object.__setattr__(self, "registered_at", self.registered_at.astimezone(timezone.utc))
        object.__setattr__(self, "artifact_created_at", self.artifact_created_at.astimezone(timezone.utc))
        object.__setattr__(self, "content_digest", canonical_digest({
            name: getattr(self, name) for name in self.__dataclass_fields__ if name != "content_digest"
        }))


@dataclass(frozen=True, slots=True)
class ArtifactBindingEvent:
    """Ordered mutation evidence; no unsupplied wall-clock time is fabricated."""

    sequence_number: int
    binding_digest: str
    previous_event_digest: str | None
    operation: str = field(default="BIND_OFFLINE_ARTIFACT", init=False)
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (type(self.sequence_number) is not int or self.sequence_number < 1
                or not _digest(self.binding_digest)
                or self.previous_event_digest is not None and not _digest(self.previous_event_digest)):
            _invalid("INVALID_ARTIFACT_BINDING_EVENT", "Ordered artifact binding digests are required.")
        object.__setattr__(self, "content_digest", canonical_digest({
            name: getattr(self, name) for name in self.__dataclass_fields__ if name != "content_digest"
        }))


class OfflineArtifactIndex:
    """Bounded local binding index; every resolution rechecks both dependencies."""

    __slots__ = ("_registry", "_store", "_bindings", "_events", "_max_entries", "_lock")

    def __init__(self, registry, store, *, max_entries=1000):
        if type(registry) is not CandidateRegistry or type(store) is not OfflineDailyArtifactStore:
            _invalid("INVALID_ARTIFACT_INDEX", "The controlled candidate registry and Daily artifact store are required.")
        if type(max_entries) is not int or not 1 <= max_entries <= 10_000:
            _invalid("INVALID_ARTIFACT_INDEX", "Artifact binding capacity must be a bounded positive plain integer.")
        self._registry, self._store = registry, store
        self._bindings, self._max_entries, self._lock = {}, max_entries, RLock()
        self._events = ()

    def _registered(self, key):
        entry = self._registry.get(*key)
        # Frozen dataclasses still need revalidation at this trust boundary.
        manifest = replace(entry.manifest)
        if manifest.content_digest != entry.manifest.content_digest:
            _invalid("REGISTRATION_BINDING_CHANGED", "The registered manifest no longer matches its retained digest.")
        checked = replace(entry, manifest=manifest,
                          validation_report=replace(entry.validation_report))
        if checked.key != key or checked.content_digest != entry.content_digest:
            _invalid("REGISTRATION_BINDING_CHANGED", "Registered evidence no longer matches its retained digest.")
        if checked.validation_report.evaluation_as_of is None:
            _invalid("REGISTRATION_VALIDATION_CLOCK_MISSING", "Binding requires an explicit Validation evaluation instant.")
        if checked.registered_at < checked.validation_report.evaluation_as_of:
            _invalid("REGISTRATION_BEFORE_VALIDATION", "Registration cannot rely on Validation evidence from a later instant.")
        return checked

    def _binding(self, key, reference):
        entry = self._registered(key)
        if type(reference) is not ArtifactReference:
            _invalid("ARTIFACT_REFERENCE_INVALID", "A separately retained pinned artifact reference is required.")
        reference = replace(reference)
        if key[:2] != (reference.model_id, reference.model_version):
            _invalid("ARTIFACT_BINDING_IDENTITY_MISMATCH", "The artifact must identify the explicitly registered model and version.")
        artifact = self._store.load(reference, expected_schema_digest=entry.manifest.schema_digest,
                                    expected_feature_version=entry.manifest.feature_version)
        if (artifact.manifest.content_digest != entry.manifest.content_digest
                or (artifact.manifest.model_id, artifact.manifest.model_version, artifact.manifest.run_id) != key
                or artifact.metadata.evaluation_digests.get("validation") != entry.evaluation_digest):
            _invalid("ARTIFACT_BINDING_EVIDENCE_MISMATCH", "The artifact must retain this exact registered training and Validation evidence.")
        if entry.registered_at < artifact.metadata.training_recorded_at:
            _invalid("ARTIFACT_BINDING_CLOCK_INVALID", "Registration cannot precede the artifact's explicitly recorded training.")
        return RegisteredArtifact(key, reference, entry.manifest.feature_version,
                                  entry.manifest.schema_digest, entry.content_digest,
                                  entry.manifest.content_digest, artifact.metadata.content_digest,
                                  entry.registered_at, artifact.created_at)

    def bind(self, model_id, model_version, run_id, reference):
        _identity(model_id, model_version, run_id)
        key = model_id, model_version, run_id
        with self._lock:
            if key in self._bindings:
                _invalid("ARTIFACT_BINDING_EXISTS", "A registered model/version/run binding cannot be replaced.")
            if len(self._bindings) >= self._max_entries:
                _invalid("ARTIFACT_INDEX_CAPACITY_EXCEEDED", "The offline artifact binding index is full.")
            binding = self._binding(key, reference)
            event = ArtifactBindingEvent(len(self._events) + 1, binding.content_digest,
                                         self._events[-1].content_digest if self._events else None)
            self._bindings[key] = binding
            self._events += (event,)
            return binding

    def get(self, model_id, model_version, run_id):
        _identity(model_id, model_version, run_id)
        key = model_id, model_version, run_id
        with self._lock:
            binding = self._bindings.get(key)
            if binding is None:
                _invalid("ARTIFACT_NOT_BOUND", "The explicit registered model/version/run has no artifact binding.")
            checked = replace(binding)
            if checked.content_digest != binding.content_digest:
                _invalid("ARTIFACT_BINDING_CHANGED", "The retained artifact binding no longer matches its digest.")
            current = self._binding(key, checked.reference)
            if current.content_digest != checked.content_digest:
                _invalid("ARTIFACT_BINDING_CHANGED", "Registered artifact evidence changed after the original binding.")
            return checked

    def list_bindings(self):
        """Immutable binding metadata only; execution must resolve with get()."""
        with self._lock:
            return tuple(self._bindings[key] for key in sorted(self._bindings))


    @property
    def audit_events(self):
        with self._lock:
            return self._events


__all__ = ["RegisteredArtifact", "ArtifactBindingEvent", "OfflineArtifactIndex"]
