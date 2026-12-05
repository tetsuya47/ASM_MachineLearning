"""Explicit append-only Daily artifacts for trusted offline/synthetic callers.

This does not promote candidates or participate in the production registry.
A reference with a separately retained manifest digest is required on load.
"""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from re import fullmatch
import stat

from asm_ml.core.errors import ContractError
from asm_ml.forecasting.datasets import feature_schema_digest
from asm_ml.forecasting.labels import _TARGET_RULE
from asm_ml.forecasting.modeling import DailyModelMetadata
from asm_ml.forecasting.training import OfflineCandidate, training_validation_scope
from ._artifact_metadata import decode_metadata, encode_metadata
from ._daily_artifact_codec import decode_pipeline, encode_pipeline, validate_pipeline


ARTIFACT_FORMAT = "asm-daily-offline-json-v1"
_MAX_BYTES = 64 * 1024 * 1024
_MAX_MANIFEST_BYTES = 128 * 1024
_REPOSITORY = Path(__file__).absolute().parents[3]
_MANIFEST_FIELDS = frozenset({
    "format", "artifact_id", "model_id", "model_version", "model_type", "horizon",
    "feature_names", "feature_version", "schema_digest", "training_configuration",
    "dataset_id", "dataset_version", "panel_digest", "train_digest", "run_id",
    "created_at", "training_recorded_at", "trained_through", "target_rule",
    "label_definition", "threshold", "calibration", "acceptance_status",
    "evidence_class", "real_readiness_eligible", "production_readiness",
    "runtime_versions", "metadata_digest", "model_manifest_digest",
    "payload_sha256", "payload_bytes", "code_revision",
})


def _error(code, message):
    raise ContractError(code, message)


def _digest(value):
    return type(value) is str and fullmatch(r"[a-f0-9]{64}", value) is not None


def _identifier(value):
    return type(value) is str and fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value) is not None


def _check_revision(value):
    if value is not None and (type(value) is not str or fullmatch(r"[a-f0-9]{7,64}", value) is None):
        _error("ARTIFACT_MANIFEST_INVALID", "Code revision must be an explicit commit/hash or unknown.")


def _utc(value):
    try:
        if type(value) is not datetime or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError
        return value.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        _error("ARTIFACT_CLOCK_INVALID", "An explicit timezone-aware artifact timestamp is required.")


def _runtime_versions():
    try:
        import numpy
        import sklearn
    except ImportError:
        _error("ARTIFACT_DEPENDENCY_UNAVAILABLE", "Installed NumPy and scikit-learn are required.")
    return {"python": platform.python_version(), "numpy": numpy.__version__, "scikit-learn": sklearn.__version__}


def _json_bytes(value):
    try:
        return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError):
        _error("ARTIFACT_MANIFEST_INVALID", "Artifact values cannot be encoded as supported JSON.")


def _json_load(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError
            result[key] = value
        return result

    def constant(value):
        raise ValueError

    try:
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    except (ValueError, UnicodeError, RecursionError):
        _error("ARTIFACT_JSON_INVALID", "Artifact JSON is malformed or contains duplicate/nonfinite values.")


def _safe_path(path):
    """Reject forbidden lexical paths before any filesystem metadata call."""
    try:
        raw = os.fspath(path)
    except TypeError:
        _error("ARTIFACT_PATH_INVALID", "A trusted absolute local artifact root is required.")
    if not isinstance(raw, str) or not raw or "\x00" in raw or not os.path.isabs(raw):
        _error("ARTIFACT_PATH_INVALID", "A trusted absolute local artifact root is required.")
    value = raw.replace("/", "\\") if os.name == "nt" else raw
    if value.startswith(("\\\\", "//")):
        _error("ARTIFACT_PATH_INVALID", "Network and device artifact roots are not supported.")
    parts = Path(value).parts
    remainder = os.path.splitdrive(value)[1]
    if (any(part in (".", "..") or "~" in part or part.rstrip(" .") != part
            for part in parts[1:]) or os.name == "nt" and ":" in remainder):
        _error("ARTIFACT_PATH_INVALID", "Artifact paths cannot contain aliases or traversal segments.")
    normalized = os.path.normcase(os.path.abspath(value))
    repository = os.path.normcase(str(_REPOSITORY))
    for name in ("data", "results", "logs", ".git", ".venv", ".venv-interfaces"):
        blocked = os.path.join(repository, name)
        if normalized == blocked or normalized.startswith(blocked + os.sep):
            _error("ARTIFACT_PATH_FORBIDDEN", "Historical data, runtime and protected repository areas cannot be artifact roots.")
    return Path(normalized)


def _no_aliases(path):
    # _safe_path is called first, so no protected descendant can be probed here.
    checked = _safe_path(path)
    parts = checked.parts
    for index in range(1, len(parts) + 1):
        parent = Path(*parts[:index])
        try:
            info = parent.lstat()
        except FileNotFoundError:
            break
        except OSError:
            _error("ARTIFACT_IO_FAILED", "Artifact path metadata could not be checked.")
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            _error("ARTIFACT_PATH_INVALID", "Symlink and reparse artifact paths are not supported.")
    return checked


@dataclass(frozen=True, slots=True)
class ArtifactReference:
    artifact_id: str
    model_id: str
    model_version: str
    manifest_sha256: str

    def __post_init__(self):
        if (not _identifier(self.artifact_id) or type(self.model_id) is not str
                or not _identifier(self.model_id) or self.model_version != "1.0.0"
                or not _digest(self.manifest_sha256)):
            _error("ARTIFACT_REFERENCE_INVALID", "An explicit versioned artifact identity and pinned manifest checksum are required.")


@dataclass(frozen=True, slots=True)
class LoadedDailyArtifact:
    """Internal loaded candidate. The pipeline is used only by offline inference."""

    reference: ArtifactReference
    metadata: DailyModelMetadata
    feature_names: tuple[str, ...]
    created_at: datetime
    _pipeline: object

    @property
    def manifest(self):
        return self.metadata.manifest

    @property
    def feature_config(self):
        return self.manifest.training_evidence.source_partition.feature_config


def _manifest(metadata, names, *, artifact_id, created_at, payload, code_revision):
    model = metadata.manifest
    return {
        "format": ARTIFACT_FORMAT, "artifact_id": artifact_id,
        "model_id": model.model_id, "model_version": model.model_version,
        "model_type": model.model_kind.value, "horizon": "1d",
        "feature_names": list(names), "feature_version": model.feature_version,
        "schema_digest": model.schema_digest,
        "training_configuration": {name: getattr(model.config, name) for name in model.config.__dataclass_fields__},
        "dataset_id": model.dataset_id, "dataset_version": metadata.dataset_version,
        "panel_digest": model.panel_digest, "train_digest": model.train_digest,
        "run_id": model.run_id, "created_at": created_at.isoformat(),
        "training_recorded_at": metadata.training_recorded_at.isoformat(),
        "trained_through": model.trained_through.isoformat(), "target_rule": _TARGET_RULE,
        "label_definition": {"1": "next_session_close > current_session_close",
                             "0": "next_session_close <= current_session_close"},
        "threshold": 0.5, "calibration": "none",
        "acceptance_status": "OFFLINE_CANDIDATE", "evidence_class": "synthetic",
        "real_readiness_eligible": False, "production_readiness": "BLOCKED",
        "runtime_versions": _runtime_versions(), "metadata_digest": metadata.content_digest,
        "model_manifest_digest": model.content_digest,
        "payload_sha256": sha256(payload).hexdigest(), "payload_bytes": len(payload),
        "code_revision": code_revision,
    }


class OfflineDailyArtifactStore:
    """No implicit root, discovery, latest alias, model choice or fallback.

    The trusted operator supplies a private root. Preserve references outside
    that directory: checksums do not authenticate an attacker-replaced reference.
    Interrupted saves remain incomplete identities and are never overwritten.
    """

    def __init__(self, root):
        self._root = _no_aliases(root)

    def _directory(self, artifact_id):
        if not _identifier(artifact_id):
            _error("ARTIFACT_REFERENCE_INVALID", "Artifact identifiers must be bounded safe names.")
        return _no_aliases(self._root / artifact_id)

    @training_validation_scope
    def save(self, candidate, metadata, *, artifact_id, created_at, code_revision=None):
        if type(candidate) is not OfflineCandidate or type(metadata) is not DailyModelMetadata:
            _error("ARTIFACT_CANDIDATE_INVALID", "A fitted Phase 3 candidate and its typed metadata are required.")
        metadata = replace(metadata)
        model = replace(candidate.manifest)
        if (metadata.manifest.content_digest != model.content_digest
                or model.content_digest != candidate.manifest.content_digest
                or model.training_evidence is None):
            _error("ARTIFACT_CANDIDATE_INVALID", "Candidate, metadata and inspectable training evidence must agree.")
        _check_revision(code_revision)
        created_at = _utc(created_at)
        if created_at < metadata.training_recorded_at:
            _error("ARTIFACT_CLOCK_INVALID", "Artifact creation cannot precede recorded training.")
        source = model.training_evidence.source_partition
        names = tuple(candidate._feature_names)
        if (names != source.feature_names
                or feature_schema_digest(names, source.feature_config, model.feature_version) != model.schema_digest):
            _error("ARTIFACT_SCHEMA_MISMATCH", "The candidate must retain its exact fitted feature schema.")
        versions = _runtime_versions()
        if any(versions[name] != version for name, version in model.dependency_versions.items()):
            _error("ARTIFACT_RUNTIME_INCOMPATIBLE", "Training and artifact dependency versions must match exactly.")
        validate_pipeline(candidate._pipeline, model.model_kind, len(names), model.config)
        payload = _json_bytes({"metadata": encode_metadata(metadata), "pipeline": encode_pipeline(candidate._pipeline)})
        if len(payload) > _MAX_BYTES:
            _error("ARTIFACT_TOO_LARGE", "The offline artifact exceeds the supported size limit.")
        manifest = _json_bytes(_manifest(metadata, names, artifact_id=artifact_id,
                                        created_at=created_at, payload=payload, code_revision=code_revision))
        if len(manifest) > _MAX_MANIFEST_BYTES:
            _error("ARTIFACT_TOO_LARGE", "The artifact manifest exceeds the supported size limit.")
        directory = self._directory(artifact_id)
        try:
            _no_aliases(self._root)
            self._root.mkdir(exist_ok=True)
            directory.mkdir(exist_ok=False)
        except FileExistsError:
            _error("ARTIFACT_ALREADY_EXISTS", "Artifact identities are append-only and cannot be overwritten.")
        except OSError:
            _error("ARTIFACT_IO_FAILED", "The private artifact directory could not be created.")
        try:
            # Exclusive files and manifest-last publication: partial saves cannot load.
            for name, raw in (("pipeline.json", payload), ("manifest.json", manifest)):
                target = _no_aliases(directory / name)
                with target.open("xb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
        except OSError:
            _error("ARTIFACT_IO_FAILED", "The offline artifact could not be saved completely.")
        return ArtifactReference(artifact_id, model.model_id, model.model_version, sha256(manifest).hexdigest())

    def _read(self, directory, name, limit):
        path = _no_aliases(directory / name)
        try:
            with path.open("rb") as stream:
                raw = stream.read(limit + 1)
        except FileNotFoundError:
            _error("ARTIFACT_MISSING", "The explicitly requested artifact is missing or incomplete.")
        except OSError:
            _error("ARTIFACT_IO_FAILED", "The requested artifact could not be read.")
        if len(raw) > limit:
            _error("ARTIFACT_TOO_LARGE", "The requested artifact exceeds the supported size limit.")
        return raw

    @training_validation_scope
    def load(self, reference, *, expected_schema_digest=None, expected_feature_version=None):
        if type(reference) is not ArtifactReference:
            _error("ARTIFACT_REFERENCE_INVALID", "Loading requires an explicit pinned artifact reference.")
        reference = replace(reference)
        directory = self._directory(reference.artifact_id)
        raw = self._read(directory, "manifest.json", _MAX_MANIFEST_BYTES)
        if sha256(raw).hexdigest() != reference.manifest_sha256:
            _error("ARTIFACT_INTEGRITY_MISMATCH", "The manifest does not match the retained artifact reference.")
        manifest = _json_load(raw)
        if type(manifest) is not dict or set(manifest) != _MANIFEST_FIELDS:
            _error("ARTIFACT_MANIFEST_INVALID", "The artifact manifest must contain the exact supported fields.")
        if manifest["format"] != ARTIFACT_FORMAT or manifest["model_version"] != "1.0.0":
            _error("ARTIFACT_VERSION_INCOMPATIBLE", "The artifact format or model version is unsupported.")
        if any(manifest[name] != getattr(reference, name) for name in ("artifact_id", "model_id", "model_version")):
            _error("ARTIFACT_IDENTITY_MISMATCH", "The manifest does not identify the explicitly requested model artifact.")
        if manifest["runtime_versions"] != _runtime_versions():
            _error("ARTIFACT_RUNTIME_INCOMPATIBLE", "Artifact loading requires the exact recorded Python and ML dependency versions.")
        _check_revision(manifest["code_revision"])
        if (expected_schema_digest is not None and expected_schema_digest != manifest["schema_digest"]
                or expected_feature_version is not None and expected_feature_version != manifest["feature_version"]):
            _error("ARTIFACT_SCHEMA_MISMATCH", "The requested feature schema/version is incompatible with this artifact.")
        if (not _digest(manifest["payload_sha256"]) or type(manifest["payload_bytes"]) is not int
                or not 1 <= manifest["payload_bytes"] <= _MAX_BYTES):
            _error("ARTIFACT_MANIFEST_INVALID", "Artifact integrity metadata must contain a bounded size and SHA-256 digest.")
        payload = self._read(directory, "pipeline.json", _MAX_BYTES)
        if len(payload) != manifest["payload_bytes"] or sha256(payload).hexdigest() != manifest["payload_sha256"]:
            _error("ARTIFACT_INTEGRITY_MISMATCH", "The artifact payload does not match its manifest checksum and size.")
        value = _json_load(payload)
        if type(value) is not dict or set(value) != {"metadata", "pipeline"}:
            _error("ARTIFACT_MANIFEST_INVALID", "The artifact payload must contain its bound metadata and pipeline.")
        metadata = decode_metadata(value["metadata"])
        model = metadata.manifest
        if model.training_evidence is None:
            _error("ARTIFACT_CANDIDATE_INVALID", "Inspectable training evidence is required for offline artifacts.")
        if any(_runtime_versions()[name] != version for name, version in model.dependency_versions.items()):
            _error("ARTIFACT_RUNTIME_INCOMPATIBLE", "Training and artifact dependency versions must match exactly.")
        names = model.training_evidence.source_partition.feature_names
        try:
            created_at = _utc(datetime.fromisoformat(manifest["created_at"]))
        except (TypeError, ValueError):
            _error("ARTIFACT_CLOCK_INVALID", "The artifact creation timestamp is invalid.")
        if created_at < metadata.training_recorded_at:
            _error("ARTIFACT_CLOCK_INVALID", "Artifact creation cannot precede recorded training.")
        expected = _manifest(metadata, names, artifact_id=reference.artifact_id, created_at=created_at,
                             payload=payload, code_revision=manifest["code_revision"])
        if _json_bytes(expected) != _json_bytes(manifest):
            _error("ARTIFACT_MANIFEST_INVALID", "Manifest metadata disagrees with the retained training and feature contracts.")
        if (model.model_id != reference.model_id or model.model_version != reference.model_version
                or feature_schema_digest(names, model.training_evidence.source_partition.feature_config,
                                         model.feature_version) != model.schema_digest):
            _error("ARTIFACT_SCHEMA_MISMATCH", "The loaded artifact has incompatible model or feature bindings.")
        pipeline = decode_pipeline(value["pipeline"])
        validate_pipeline(pipeline, model.model_kind, len(names), model.config)
        return LoadedDailyArtifact(reference, metadata, tuple(names), created_at, pipeline)


__all__ = ["ARTIFACT_FORMAT", "ArtifactReference", "OfflineDailyArtifactStore"]
