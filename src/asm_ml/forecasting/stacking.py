"""Synthetic OOF-only logistic stacking, separate from model approval.

The meta-model sees exactly four held-out probability columns. It never fits
on a Base Model's in-sample predictions, outer Validation or outer Test. Final
Base Models must be refitted on the exact bound outer Train before this
candidate can predict later held-out batches. No artifact I/O exists here.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from types import MappingProxyType
import warnings

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.lineage import SourceLineageCatalog
from asm_ml.data.readiness.evidence import canonical_digest
from .datasets import Partition, _aware, _digest
from .evaluation import EvaluationReport, evaluate_binary
from .oof import OOFSet
from .training import (
    ModelKind, PredictionBatch, PredictionRow, TrainingConfig, _runtime,
    _checked_lineage, _compatible_lineage, _lineage_digest, _require_lineage_keys,
    TrainingBoundaryEvidence, _training_boundary_evidence, _require_training_boundary, _require_training_source,
    training_validation_scope,
    _checked_training_config,
)


_MODEL_ORDER = tuple(ModelKind)
_META_TOKEN = object()


@dataclass(frozen=True, slots=True)
class MetaManifest:
    run_id: str
    oof_digest: str
    outer_train_digest: str
    schema_digest: str
    feature_version: str
    panel_digest: str
    dataset_id: str
    config: TrainingConfig
    train_keys: tuple[tuple[str, date], ...]
    trained_through: datetime
    target_end_session: date
    series_identities: Mapping[str, tuple[object, ...]]
    dependency_versions: Mapping[str, str]
    lineage: SourceLineageCatalog | None = None
    training_evidence: TrainingBoundaryEvidence | None = None
    model_id: str = field(default="asm_daily_oof_logistic_meta", init=False)
    model_version: str = field(default="1.0.0", init=False)
    model_order: tuple[ModelKind, ...] = field(default=_MODEL_ORDER, init=False)
    base_model_versions: tuple[str, ...] = field(default=("1.0.0",) * 4, init=False)
    horizon: str = field(default="1d", init=False)
    evidence_class: EvidenceClass = field(default=EvidenceClass.SYNTHETIC, init=False)
    acceptance_status: str = field(default="OFFLINE_CANDIDATE", init=False)
    content_digest: str = field(init=False)

    @training_validation_scope
    def __post_init__(self):
        object.__setattr__(self, "lineage", _checked_lineage(self.lineage))
        if (not isinstance(self.run_id, str) or not self.run_id.strip() or len(self.run_id) > 128
                or not all(_digest(value) for value in (self.oof_digest, self.outer_train_digest, self.schema_digest, self.panel_digest))
                or not isinstance(self.feature_version, str) or not self.feature_version.strip()
                or not isinstance(self.dataset_id, str) or not self.dataset_id.strip()
                or type(self.config) is not TrainingConfig or not _aware(self.trained_through)
                or type(self.target_end_session) is not date
                or not isinstance(self.train_keys, (tuple, list)) or not self.train_keys
                or any(not isinstance(key, tuple) or len(key) != 2 or not isinstance(key[0], str)
                       or type(key[1]) is not date for key in self.train_keys)
                or tuple(self.train_keys) != tuple(sorted(set(self.train_keys)))
                or self.target_end_session <= max(key[1] for key in self.train_keys)):
            raise ContractError("INVALID_META_MANIFEST", "An OOF meta-model needs versioned source, schema and chronological training bindings.")
        object.__setattr__(self, "config", _checked_training_config(self.config))
        if (not isinstance(self.series_identities, Mapping)
                or any(key[0] not in self.series_identities for key in self.train_keys)
                or any(not isinstance(symbol, str) or not isinstance(identity, (tuple, list)) or len(identity) != 4
                       or any(not isinstance(value, str) or not value.strip() for value in identity)
                       for symbol, identity in self.series_identities.items())
                or not isinstance(self.dependency_versions, Mapping)
                or set(self.dependency_versions) != {"numpy", "scikit-learn"}
                or any(not isinstance(value, str) or not value.strip() for value in self.dependency_versions.values())):
            raise ContractError("INVALID_META_MANIFEST", "Explicit source series and executed dependency versions are required.")
        object.__setattr__(self, "train_keys", tuple(self.train_keys))
        object.__setattr__(self, "series_identities", MappingProxyType({key: tuple(value) for key, value in self.series_identities.items()}))
        object.__setattr__(self, "dependency_versions", MappingProxyType(dict(self.dependency_versions)))
        # This catalog binds outer Train, including OOF/Base Model source
        # dependencies; it is not limited to the meta estimator's OOF row dates.
        _require_lineage_keys(self.lineage, self.train_keys, series_identities=self.series_identities)
        object.__setattr__(self, "trained_through", self.trained_through.astimezone(timezone.utc))
        _require_training_boundary(self.lineage, self.trained_through, evidence=self.training_evidence,
                                   partition_digest=self.outer_train_digest, keys=self.train_keys)
        _require_training_source(self.training_evidence, self)
        object.__setattr__(self, "content_digest", canonical_digest({
            name: getattr(self, name) for name in self.__dataclass_fields__ if name != "content_digest"
        }))


@dataclass(frozen=True, slots=True)
class MetaPredictionBatch:
    manifest: MetaManifest
    partition_digest: str
    role: Partition
    rows: tuple[PredictionRow, ...]
    base_manifest_digests: tuple[str, ...]
    base_prediction_digests: tuple[str, ...]
    lineage: SourceLineageCatalog | None = None
    status: str = field(default="success", init=False)
    content_digest: str = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "lineage", _checked_lineage(self.lineage))
        if (not isinstance(self.manifest, MetaManifest) or not _digest(self.partition_digest)
                or not isinstance(self.role, Partition) or self.role is Partition.TRAIN
                or not isinstance(self.rows, (tuple, list)) or not self.rows
                or any(not isinstance(row, PredictionRow) for row in self.rows)
                or any(not isinstance(values, (tuple, list)) or len(values) != 4
                       or any(not _digest(value) for value in values)
                       for values in (self.base_manifest_digests, self.base_prediction_digests))):
            raise ContractError("INVALID_META_PREDICTION_BATCH", "A meta prediction needs aligned held-out rows and all four Base Model identities.")
        rows = tuple(self.rows)
        keys = tuple(row.key for row in rows)
        _compatible_lineage(self.manifest.lineage, self.lineage)
        _require_lineage_keys(self.lineage, keys, series_identities=self.manifest.series_identities)
        if (keys != tuple(sorted(set(keys))) or set(keys).intersection(self.manifest.train_keys)
                or any(row.trading_date <= self.manifest.target_end_session or row.as_of <= self.manifest.trained_through
                       for row in rows)):
            raise ContractError("META_IN_SAMPLE_PREDICTION_FORBIDDEN", "Meta predictions must follow all meta training outcomes and knowledge instants.")
        for name in ("rows", "base_manifest_digests", "base_prediction_digests"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "content_digest", canonical_digest({
            "manifest": self.manifest.content_digest, "partition": self.partition_digest, "role": self.role,
            "rows": rows, "base_manifests": self.base_manifest_digests, "base_predictions": self.base_prediction_digests,
            "lineage": _lineage_digest(self.lineage),
        }))

    @property
    def real_readiness_eligible(self):
        return False

    @property
    def lineage_status(self):
        return "UNKNOWN" if self.lineage is None else self.lineage.completeness


def _checked_oof(oof):
    if type(oof) is not OOFSet:
        raise ContractError("META_REQUIRES_OOF", "A bound walk-forward OOFSet is required; in-sample Base Model predictions are forbidden.")
    # Re-run source/fold/row contracts before fitting. Existing cached digests
    # are evidence bindings, not a substitute for inspecting the actual values.
    checked = replace(oof)
    if checked.content_digest != oof.content_digest:
        raise ContractError("META_OOF_BINDING_MISMATCH", "The OOF content no longer matches its recorded evidence digest.")
    return checked


class _OfflineMetaCandidate:
    __slots__ = ("_manifest", "_pipeline", "_oof")

    def __init__(self, manifest, pipeline, oof, *, _token=None):
        if _token is not _META_TOKEN:
            raise ContractError("INVALID_META_CANDIDATE", "Meta candidates must be created by the OOF-only fitting boundary.")
        self._manifest, self._pipeline, self._oof = manifest, pipeline, oof

    @property
    def manifest(self):
        return self._manifest

    @property
    def preprocessing_statistics(self):
        scaler = self._pipeline.named_steps["scaler"]
        return MappingProxyType({"mean": tuple(float(value) for value in scaler.mean_),
                                 "scale": tuple(float(value) for value in scaler.scale_)})

    @training_validation_scope
    def predict(self, base_batches: Mapping[ModelKind, PredictionBatch]) -> MetaPredictionBatch:
        checked_manifest = replace(self.manifest)
        if checked_manifest.content_digest != self.manifest.content_digest:
            raise ContractError("META_MANIFEST_BINDING_MISMATCH", "The recorded meta candidate no longer matches its training evidence.")
        if (not isinstance(base_batches, Mapping) or len(base_batches) != 4
                or any(type(kind) is not ModelKind for kind in base_batches) or set(base_batches) != set(_MODEL_ORDER)
                or any(not isinstance(value, PredictionBatch) for value in base_batches.values())):
            raise ContractError("META_BASE_MODEL_SET_MISMATCH", "Exactly the four typed mandatory Base Model batches are required.")
        batches = tuple(base_batches[kind] for kind in _MODEL_ORDER)
        reference, outer = batches[0], self._oof.outer_train
        expected_train_keys = tuple(sample.key for sample in outer.samples)
        expected_trained_through = max(sample.known_through for sample in outer.samples)
        expected_target_end = max(sample.target_end_session for sample in outer.samples)
        for kind, batch in zip(_MODEL_ORDER, batches):
            manifest = batch.manifest
            if (manifest.model_kind is not kind or manifest.model_version != "1.0.0"
                    or manifest.feature_version != self.manifest.feature_version
                    or manifest.schema_digest != self.manifest.schema_digest
                    or manifest.horizon != "1d" or manifest.evidence_class is not EvidenceClass.SYNTHETIC):
                raise ContractError("META_BASE_MODEL_VERSION_MISMATCH", "Base Model kinds, versions, horizon and feature schema must match the OOF contract.")
            if (manifest.train_digest != outer.content_digest or manifest.train_keys != expected_train_keys
                    or manifest.trained_through != expected_trained_through or manifest.target_end_session != expected_target_end
                    or manifest.config != self.manifest.config or manifest.panel_digest != self.manifest.panel_digest
                    or manifest.dataset_id != self.manifest.dataset_id
                    or dict(manifest.series_identities) != dict(self.manifest.series_identities)
                    or dict(manifest.dependency_versions) != dict(self.manifest.dependency_versions)):
                raise ContractError("META_BASE_TRAINING_BINDING_MISMATCH", "Final Base Models must be refitted on the exact bound outer Train with the OOF configuration.")
            if _lineage_digest(manifest.lineage) != _lineage_digest(outer.lineage):
                raise ContractError("META_BASE_TRAINING_BINDING_MISMATCH", "Final Base Model training lineage must match the bound outer Train.")
            if (batch.partition_digest != reference.partition_digest or batch.role is not reference.role
                    or batch.role is Partition.TRAIN or len(batch.rows) != len(reference.rows)
                    or tuple((row.key, row.target, row.as_of, row.input_snapshot_id) for row in batch.rows)
                    != tuple((row.key, row.target, row.as_of, row.input_snapshot_id) for row in reference.rows)):
                raise ContractError("META_BASE_ALIGNMENT_MISMATCH", "All Base Models must describe exactly the same held-out keys, targets, as-of times and snapshots.")
            if _lineage_digest(batch.lineage) != _lineage_digest(reference.lineage):
                raise ContractError("META_BASE_ALIGNMENT_MISMATCH", "All Base Model batches must bind the same held-out source lineage.")
            if any(row.key in set(manifest.train_keys) or row.trading_date <= manifest.target_end_session
                   or row.as_of <= manifest.trained_through or row.key in set(self.manifest.train_keys)
                   or row.trading_date <= self.manifest.target_end_session or row.as_of <= self.manifest.trained_through
                   for row in batch.rows):
                raise ContractError("META_IN_SAMPLE_PREDICTION_FORBIDDEN", "Held-out decisions must follow every Base and Meta training outcome and knowledge instant.")
        np = _runtime()[0]
        try:
            matrix = np.asarray([[batch.rows[index].probability_up for batch in batches]
                                 for index in range(len(reference.rows))], dtype=float)
            probabilities = self._pipeline.predict_proba(matrix)
            if (tuple(int(value) for value in self._pipeline.classes_) != (0, 1)
                    or probabilities.shape != (len(reference.rows), 2) or not np.isfinite(probabilities).all()
                    or (probabilities < 0).any() or (probabilities > 1).any()
                    or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)):
                raise ContractError("INVALID_META_MODEL_OUTPUT", "Meta-model probabilities must be finite normalized binary outputs.")
        except ContractError:
            raise
        except (ValueError, TypeError, OverflowError, FloatingPointError, RuntimeError):
            raise ContractError("META_MODEL_PREDICTION_FAILED", "The offline meta-model could not produce valid predictions.") from None
        rows = tuple(PredictionRow(row.symbol, row.trading_date, row.target, float(probabilities[index, 1]),
                                   int(probabilities[index, 1] >= 0.5), row.as_of, row.input_snapshot_id)
                     for index, row in enumerate(reference.rows))
        return MetaPredictionBatch(self.manifest, reference.partition_digest, reference.role, rows,
                                   tuple(batch.manifest.content_digest for batch in batches),
                                   tuple(batch.content_digest for batch in batches), lineage=reference.lineage)


@training_validation_scope
def fit_meta_candidate(oof: OOFSet, *, run_id: str):
    """Fit one fixed sklearn logistic stacker using held-out OOF values only."""
    checked = _checked_oof(oof)
    if not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 128:
        raise ContractError("INVALID_META_CONFIG", "A bounded nonempty meta-model run identifier is required.")
    if {row.target for row in checked.rows} != {0, 1}:
        raise ContractError("META_REQUIRES_TWO_CLASSES", "Meta-model fitting requires both binary outcomes among OOF rows.")
    outer = checked.outer_train
    boundary = _training_boundary_evidence(outer, keys=tuple(row.key for row in checked.rows))
    _require_training_boundary(_checked_lineage(outer.lineage), boundary.trained_through,
                               evidence=boundary, partition_digest=outer.content_digest,
                               keys=tuple(row.key for row in checked.rows))
    (np, sklearn, convergence, _, scaler, pipeline, logistic, *_) = _runtime()
    config = _checked_training_config(checked.training_config)
    fitted = pipeline([("scaler", scaler()),
                       ("model", logistic(solver="liblinear", random_state=config.seed, max_iter=config.logistic_max_iter))])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", convergence)
            warnings.simplefilter("error", RuntimeWarning)
            fitted.fit(np.asarray([row.probabilities for row in checked.rows], dtype=float),
                       np.asarray([row.target for row in checked.rows], dtype=int))
    except convergence:
        raise ContractError("META_MODEL_NOT_CONVERGED", "The meta-model did not converge under its declared iteration limit.") from None
    except (ValueError, TypeError, OverflowError, FloatingPointError, RuntimeError, RuntimeWarning):
        raise ContractError("META_MODEL_TRAINING_FAILED", "The offline meta-model could not fit the supplied OOF probabilities.") from None
    by_key = {sample.key: sample for sample in outer.samples}
    samples = tuple(by_key[row.key] for row in checked.rows)
    manifest = MetaManifest(run_id, checked.content_digest, outer.content_digest, outer.schema_digest,
                            outer.feature_version, outer.panel_digest, outer.dataset_id, config,
                            tuple(row.key for row in checked.rows), boundary.trained_through,
                            max(sample.target_end_session for sample in samples), outer.series_identities,
                            {"numpy": np.__version__, "scikit-learn": sklearn.__version__}, lineage=outer.lineage,
                            training_evidence=boundary)
    return _OfflineMetaCandidate(manifest, fitted, checked, _token=_META_TOKEN)


def evaluate_meta_prediction_batch(batch: MetaPredictionBatch, *, policy=None, windows=(), regimes=(), evaluation_as_of=None) -> EvaluationReport:
    """Fixed-threshold offline metrics, with no tuning or model acceptance."""
    if not isinstance(batch, MetaPredictionBatch):
        raise ContractError("INVALID_EVALUATION_INPUT", "An explicit MetaPredictionBatch is required.")
    from .evaluation import _evaluate_bound_batch
    return _evaluate_bound_batch(batch, policy=policy, windows=windows, regimes=regimes, evaluation_as_of=evaluation_as_of)


__all__ = ["MetaManifest", "MetaPredictionBatch", "fit_meta_candidate", "evaluate_meta_prediction_batch"]
