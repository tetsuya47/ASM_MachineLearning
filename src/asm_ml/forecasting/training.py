"""Synthetic-only, in-memory ASM candidates using the installed sklearn runtime.

No artifact deserialization, data loading, tuning or model acceptance occurs here.
Each candidate fits its own median imputer and scaler on outer Train only.
"""

from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from enum import Enum
from functools import wraps
from math import isfinite
from types import MappingProxyType
import warnings

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.lineage import SourceLineageCatalog, checked_source_lineage
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.readiness.evidence import canonical_digest
from .datasets import DatasetPartition, Partition, Sample
from asm_ml.features.daily import FeatureConfig
from asm_ml.features.context import MarketContextConfig
from asm_ml.data.validation.strict_daily import _APPROVED_STOCKS


_CANDIDATE_TOKEN = object()
_TRAINING_VALIDATION_CACHE = ContextVar("asm_training_validation_cache", default=None)


def training_validation_scope(function):
    """Deduplicate immutable source checks within one synchronous operation."""
    @wraps(function)
    def checked(*args, **kwargs):
        if _TRAINING_VALIDATION_CACHE.get() is not None:
            return function(*args, **kwargs)
        token = _TRAINING_VALIDATION_CACHE.set({})
        try:
            return function(*args, **kwargs)
        finally:
            _TRAINING_VALIDATION_CACHE.reset(token)
    return checked


def _checked_training_source_partition(partition):
    cache = _TRAINING_VALIDATION_CACHE.get()
    key = id(partition)
    if cache is not None and key in cache and cache[key][0] is partition:
        return cache[key][1]
    if (type(partition) is not DatasetPartition or not isinstance(partition.samples, (tuple, list))
            or any(type(sample) is not Sample for sample in partition.samples)):
        raise ContractError("INVALID_TRAINING_BOUNDARY", "Inspectable typed training source samples are required.")
    _checked_lineage(partition.lineage)
    if type(partition.feature_config) is not FeatureConfig:
        raise ContractError("INVALID_FEATURE_CONFIG", "Training requires the exact feature configuration contract.")
    context = partition.feature_config.market_context
    if context is not None:
        if type(context) is not MarketContextConfig:
            raise ContractError("INVALID_CONTEXT_CONFIG", "Training context requires the exact versioned configuration contract.")
        context = replace(context)
    feature_config = replace(partition.feature_config, market_context=context)
    def provenance(value):
        if type(value) is not ProviderProvenance:
            raise ContractError("INVALID_TRAINING_BOUNDARY", "Training dependencies require typed source provenance.")
        return replace(value)
    try:
        samples = tuple(replace(
            sample, feature_provenance=tuple(provenance(item) for item in sample.feature_provenance),
            current_provenance=provenance(sample.current_provenance),
            successor_provenance=provenance(sample.successor_provenance),
            context_dependencies=tuple(replace(dependency, source_provenance=tuple(
                provenance(item) for item in dependency.source_provenance)) for dependency in sample.context_dependencies),
        ) for sample in partition.samples)
        source = replace(partition, samples=samples, feature_config=feature_config)
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
        raise ContractError("INVALID_TRAINING_BOUNDARY", "Training source contains malformed nested dependencies.") from None
    if source.content_digest != partition.content_digest:
        raise ContractError("TRAINING_BOUNDARY_BINDING_MISMATCH", "Training source no longer matches its recorded sample binding.")
    if cache is not None:
        cache[key] = (partition, source)
    return source


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _aware(value):
    try:
        return isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() is not None
    except (TypeError, ValueError, OverflowError):
        return False


def _checked_lineage(lineage):
    if lineage is None:
        return None
    if type(lineage) is not SourceLineageCatalog:
        raise ContractError("INVALID_MODEL_LINEAGE", "A typed immutable source lineage catalog is required.")
    try:
        return checked_source_lineage(lineage)
    except ContractError:
        raise ContractError("MODEL_LINEAGE_BINDING_MISMATCH", "Source lineage no longer matches its validated nested bindings.") from None


def _lineage_digest(lineage):
    return None if lineage is None else lineage.content_digest


def lineage_summary(lineage):
    """Bounded public metadata; full record/source catalogs stay in memory."""
    checked = _checked_lineage(lineage)
    if checked is not None:
        return checked.summary()
    return {"schema_version": "1.0.0", "content_digest": None, "completeness": "UNKNOWN",
            "record_count": 0, "missing_record_count": 0, "source_count": 0, "source_catalog_digest": None}


def _compatible_lineage(training, heldout):
    training, heldout = _checked_lineage(training), _checked_lineage(heldout)
    if (training is None) != (heldout is None):
        raise ContractError("MODEL_LINEAGE_BINDING_MISMATCH", "Held-out inputs cannot add or discard the declared lineage binding.")
    if training is None:
        return
    def sources(catalog):
        result = {}
        for (symbol, _), record in catalog.entries.items():
            identities, missing = result.setdefault(symbol, (set(), False))
            if record is None:
                result[symbol] = identities, True
            else:
                identities.add(record.identity.content_digest)
        return result
    trained, predicted = sources(training), sources(heldout)
    if any(symbol not in trained or state != trained[symbol] for symbol, state in predicted.items()):
        raise ContractError("MODEL_SERIES_LINEAGE_MISMATCH", "Full source identities and missing-lineage states must remain compatible with training.")


def _require_lineage_keys(lineage, keys, *, series_identities=None, target_end_session=None):
    """Bind declared catalogs to their actual keys without inventing legacy facts.

    A None catalog remains constructible for older callers. Once a catalog is
    declared, every required key must be present, with an explicit None value
    permitted for records whose provenance was not supplied.
    """
    if lineage is None:
        return
    if any(key not in lineage.entries for key in keys):
        raise ContractError("MODEL_LINEAGE_BINDING_MISMATCH", "Declared lineage must retain every required training or prediction key.")
    if target_end_session is not None and any(session > target_end_session for _, session in lineage.entries):
        raise ContractError("MODEL_LINEAGE_BINDING_MISMATCH", "Training lineage cannot contain a source session after its outcome boundary.")
    if series_identities is not None:
        names = ("provider_id", "exchange", "currency", "adjustment_policy")
        for (symbol, _), record in lineage.entries.items():
            # Context index dependencies are retained separately from the stock
            # identities. Their existence never manufactures a stock binding.
            if record is None or symbol not in series_identities:
                continue
            identity = record.identity
            if (identity.instrument_type not in (None, "STOCK")
                    or any(getattr(identity, name) is not None and getattr(identity, name) != expected
                           for name, expected in zip(names, series_identities[symbol]))):
                raise ContractError("MODEL_SERIES_LINEAGE_MISMATCH", "Retained stock source facts conflict with the model's normalized series identity.")


@dataclass(frozen=True, slots=True)
class TrainingBoundaryEvidence:
    """Recorded sample knowledge clocks, independent of editable model metadata.

    The factory derives these clocks from the executed in-memory partition.
    This binds evidence; it does not authenticate synthetic data or approve it.
    """

    partition_digest: str
    sample_clocks: tuple[tuple[str, date, datetime], ...]
    lineage_digest: str | None
    source_partition: DatasetPartition = field(repr=False)
    schema_version: str = "1.0.0"
    content_digest: str = field(init=False)

    @training_validation_scope
    def __post_init__(self):
        if (self.schema_version != "1.0.0" or not _digest(self.partition_digest)
                or self.lineage_digest is not None and not _digest(self.lineage_digest)
                or not isinstance(self.sample_clocks, (tuple, list)) or not self.sample_clocks
                or any(not isinstance(item, tuple) or len(item) != 3
                       or type(item[0]) is not str or item[0] not in _APPROVED_STOCKS
                       or type(item[1]) is not date or not _aware(item[2]) for item in self.sample_clocks)):
            raise ContractError("INVALID_TRAINING_BOUNDARY", "Training evidence requires exact sample identities and aware knowledge instants.")
        clocks = tuple((symbol, session, instant.astimezone(timezone.utc))
                       for symbol, session, instant in self.sample_clocks)
        keys = tuple((symbol, session) for symbol, session, _ in clocks)
        if keys != tuple(sorted(set(keys))):
            raise ContractError("INVALID_TRAINING_BOUNDARY", "Training evidence sample identities must be unique and canonical.")
        source = _checked_training_source_partition(self.source_partition)
        source_keys = {sample.key for sample in source.samples}
        if (source.role is not Partition.TRAIN or source.evidence_class is not EvidenceClass.SYNTHETIC
                or source.content_digest != self.source_partition.content_digest
                or source.content_digest != self.partition_digest
                or _lineage_digest(source.lineage) != self.lineage_digest
                or not set(keys).issubset(source_keys)
                or clocks != tuple((sample.symbol, sample.trading_date, sample.known_through.astimezone(timezone.utc))
                                   for sample in source.samples if sample.key in set(keys))):
            raise ContractError("TRAINING_BOUNDARY_BINDING_MISMATCH", "Recorded clocks must bind the actual immutable training samples and dependency closure.")
        object.__setattr__(self, "sample_clocks", clocks)
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "partition_digest": self.partition_digest,
            "sample_clocks": clocks, "lineage_digest": self.lineage_digest,
        }))

    @property
    def trained_through(self):
        return max(instant for _, _, instant in self.sample_clocks)


def _training_boundary_evidence(partition, *, keys=None):
    selected = None if keys is None else set(keys)
    return TrainingBoundaryEvidence(
        partition.content_digest,
        tuple((sample.symbol, sample.trading_date, sample.known_through)
              for sample in partition.samples if selected is None or sample.key in selected),
        _lineage_digest(partition.lineage),
        partition,
    )


def _require_training_boundary(lineage, trained_through, *, evidence=None, partition_digest=None, keys=None):
    """Every dependency must already be known inside the recorded fit boundary.

    Unknown legacy lineage is retained as unknown. Present clocks are never
    ignored, and no late dependency can advance the sample-derived watermark.
    """
    if not _aware(trained_through):
        raise ContractError("INVALID_TRAINING_BOUNDARY", "A timezone-aware training boundary is required.")
    cutoff = trained_through.astimezone(timezone.utc)
    if evidence is not None:
        if type(evidence) is not TrainingBoundaryEvidence:
            raise ContractError("INVALID_TRAINING_BOUNDARY", "Training clock evidence must have its supported type.")
        checked = replace(evidence)
        if (checked.content_digest != evidence.content_digest or cutoff != checked.trained_through
                or partition_digest != checked.partition_digest
                or tuple(keys) != tuple((symbol, session) for symbol, session, _ in checked.sample_clocks)
                or lineage is not None and _lineage_digest(lineage) != checked.lineage_digest):
            raise ContractError("TRAINING_BOUNDARY_BINDING_MISMATCH", "Model metadata must match the original sample clocks and dependency binding.")
    catalogs = (lineage,) if evidence is None else (lineage, evidence.source_partition.lineage)
    for catalog in catalogs:
        if catalog is None:
            continue
        for item in catalog.entries.values():
            if item is None:
                continue
            clocks = (item.event_time, item.finalized_at)
            if item.provenance is not None:
                clocks += (item.provenance.available_at, item.provenance.retrieved_at)
            for instant in clocks:
                if instant is not None and (not _aware(instant) or instant > cutoff):
                    raise ContractError("TRAINING_DEPENDENCY_AFTER_BOUNDARY", "Every training dependency clock must be known by trained_through.")


def _require_training_source(evidence, manifest):
    if evidence is not None:
        source = evidence.source_partition
        if (any(getattr(source, name) != getattr(manifest, name) for name in (
                "dataset_id", "panel_digest", "schema_digest", "feature_version", "series_identities"))
                or manifest.target_end_session != max(sample.target_end_session for sample in source.samples
                                                     if sample.key in set(manifest.train_keys))):
            raise ContractError("TRAINING_BOUNDARY_BINDING_MISMATCH", "Training identities and target boundary must match the executed source partition.")


class ModelKind(str, Enum):
    LOGISTIC_REGRESSION = "logistic_regression"
    KNN = "knn"
    DECISION_TREE = "decision_tree"
    RANDOM_FOREST = "random_forest"


class SupplementalModelKind(str, Enum):
    """Offline comparison candidates outside the fixed four-model ensemble."""

    GRADIENT_BOOSTING = "gradient_boosting"


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    seed: int = 42
    knn_neighbors: int = 3
    tree_max_depth: int = 5
    forest_estimators: int = 32
    logistic_max_iter: int = 500
    schema_version: str = "1.0.0"

    def __post_init__(self):
        bounds = {"seed": (0, 2**32 - 1), "knn_neighbors": (1, 1000),
                  "tree_max_depth": (1, 64), "forest_estimators": (1, 512),
                  "logistic_max_iter": (1, 10000)}
        if self.schema_version != "1.0.0":
            raise ContractError("INVALID_TRAINING_CONFIG", "Unsupported training configuration version.")
        for name, (low, high) in bounds.items():
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ContractError("INVALID_TRAINING_CONFIG", "Training settings must be bounded integers.", field=name)


def _checked_training_config(value):
    if type(value) is not TrainingConfig:
        raise ContractError("INVALID_TRAINING_CONFIG", "The exact versioned training configuration contract is required.")
    return replace(value)


@dataclass(frozen=True, slots=True)
class GradientBoostingConfig:
    seed: int = 42
    n_estimators: int = 32
    max_depth: int = 3
    learning_rate: float = 0.1
    min_samples_leaf: int = 1
    schema_version: str = "1.0.0"

    def __post_init__(self):
        if self.schema_version != "1.0.0":
            raise ContractError("INVALID_TRAINING_CONFIG", "Unsupported Gradient Boosting configuration version.")
        bounds = {"seed": (0, 2**32 - 1), "n_estimators": (1, 512),
                  "max_depth": (1, 64), "min_samples_leaf": (1, 1000)}
        for name, (low, high) in bounds.items():
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ContractError("INVALID_TRAINING_CONFIG", "Gradient Boosting settings must be bounded integers.", field=name)
        rate = self.learning_rate
        if type(rate) not in (int, float) or not 0 < rate <= 1 or not isfinite(rate):
            raise ContractError("INVALID_TRAINING_CONFIG", "Learning rate must be finite and in (0, 1].", field="learning_rate")


def _checked_gradient_boosting_config(value):
    if type(value) is not GradientBoostingConfig:
        raise ContractError("INVALID_TRAINING_CONFIG", "The exact Gradient Boosting configuration contract is required.")
    return replace(value)


@dataclass(frozen=True, slots=True)
class ModelManifest:
    model_id: str
    model_kind: ModelKind | SupplementalModelKind
    model_version: str
    run_id: str
    feature_version: str
    schema_digest: str
    train_digest: str
    panel_digest: str
    dataset_id: str
    config: TrainingConfig | GradientBoostingConfig
    train_keys: tuple[tuple[str, date], ...]
    trained_through: datetime
    target_end_session: date
    series_identities: Mapping[str, tuple[object, ...]]
    dependency_versions: Mapping[str, str]
    lineage: SourceLineageCatalog | None = None
    training_evidence: TrainingBoundaryEvidence | None = None
    horizon: str = field(default="1d", init=False)
    evidence_class: EvidenceClass = field(default=EvidenceClass.SYNTHETIC, init=False)
    acceptance_status: str = field(default="OFFLINE_CANDIDATE", init=False)
    content_digest: str = field(init=False)

    @training_validation_scope
    def __post_init__(self):
        object.__setattr__(self, "lineage", _checked_lineage(self.lineage))
        mandatory = type(self.model_kind) is ModelKind and type(self.config) is TrainingConfig
        supplemental = (self.model_kind is SupplementalModelKind.GRADIENT_BOOSTING
                        and type(self.config) is GradientBoostingConfig)
        if (not (mandatory or supplemental) or self.model_id != "asm_daily_" + self.model_kind.value
                or self.model_version != "1.0.0"
                or not isinstance(self.feature_version, str) or not self.feature_version.strip()
                or not isinstance(self.dataset_id, str) or not self.dataset_id.strip()
                or not isinstance(self.run_id, str) or not self.run_id.strip() or len(self.run_id) > 128
                or not all(_digest(value) for value in (self.schema_digest, self.train_digest, self.panel_digest))
                or not _aware(self.trained_through) or type(self.target_end_session) is not date):
            raise ContractError("INVALID_MODEL_MANIFEST", "A versioned synthetic candidate needs explicit training and schema bindings.")
        object.__setattr__(self, "config", (_checked_training_config(self.config) if mandatory
                                            else _checked_gradient_boosting_config(self.config)))
        keys = self.train_keys
        if (not isinstance(keys, (tuple, list)) or not keys
                or any(not isinstance(key, tuple) or len(key) != 2 or not isinstance(key[0], str)
                       or key[0] not in _APPROVED_STOCKS or type(key[1]) is not date for key in keys)
                or tuple(keys) != tuple(sorted(set(keys)))
                or self.target_end_session <= max(key[1] for key in keys)):
            raise ContractError("INVALID_MODEL_MANIFEST", "Canonical training keys and their future outcome boundary are required.")
        if (not isinstance(self.series_identities, Mapping)
                or any(key[0] not in self.series_identities for key in keys)
                or any(not isinstance(symbol, str) or symbol not in _APPROVED_STOCKS
                       or not isinstance(identity, (tuple, list)) or len(identity) != 4
                       or any(not isinstance(value, str) or not value.strip() for value in identity)
                       for symbol, identity in self.series_identities.items())
                or not isinstance(self.dependency_versions, Mapping)
                or set(self.dependency_versions) != {"numpy", "scikit-learn"}
                or any(not isinstance(value, str) or not value.strip() for value in self.dependency_versions.values())):
            raise ContractError("INVALID_MODEL_MANIFEST", "Source identities and executed dependency versions are required.")
        object.__setattr__(self, "series_identities", MappingProxyType({key: tuple(value) for key, value in self.series_identities.items()}))
        object.__setattr__(self, "dependency_versions", MappingProxyType(dict(self.dependency_versions)))
        object.__setattr__(self, "train_keys", tuple(self.train_keys))
        _require_lineage_keys(self.lineage, self.train_keys, series_identities=self.series_identities,
                              target_end_session=self.target_end_session)
        object.__setattr__(self, "trained_through", self.trained_through.astimezone(timezone.utc))
        _require_training_boundary(self.lineage, self.trained_through, evidence=self.training_evidence,
                                   partition_digest=self.train_digest, keys=self.train_keys)
        _require_training_source(self.training_evidence, self)
        object.__setattr__(self, "content_digest", canonical_digest({
            name: getattr(self, name) for name in self.__dataclass_fields__ if name != "content_digest"
        }))

    @property
    def lineage_status(self):
        return "UNKNOWN" if self.lineage is None else self.lineage.completeness


@dataclass(frozen=True, slots=True)
class PredictionRow:
    symbol: str
    trading_date: date
    target: int
    probability_up: float
    prediction: int
    as_of: datetime
    input_snapshot_id: str

    def __post_init__(self):
        if (not isinstance(self.symbol, str) or self.symbol not in _APPROVED_STOCKS
                or type(self.trading_date) is not date or not _aware(self.as_of)
                or not _digest(self.input_snapshot_id)
                or type(self.probability_up) is not float or not isfinite(self.probability_up)
                or not 0 <= self.probability_up <= 1 or type(self.prediction) is not int
                or self.prediction != int(self.probability_up >= 0.5)
                or type(self.target) is not int or self.target not in (0, 1)):
            raise ContractError("INVALID_MODEL_OUTPUT", "Binary model probabilities and predictions must agree.")

    @property
    def key(self):
        return self.symbol, self.trading_date


@dataclass(frozen=True, slots=True)
class PredictionBatch:
    manifest: ModelManifest
    partition_digest: str
    role: Partition
    rows: tuple[PredictionRow, ...]
    lineage: SourceLineageCatalog | None = None
    status: str = field(default="success", init=False)
    content_digest: str = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "lineage", _checked_lineage(self.lineage))
        if (not isinstance(self.manifest, ModelManifest) or not isinstance(self.role, Partition)
                or not _digest(self.partition_digest)
                or not isinstance(self.rows, (tuple, list)) or not self.rows
                or any(not isinstance(row, PredictionRow) for row in self.rows)):
            raise ContractError("INVALID_PREDICTION_BATCH", "A bound manifest and nonempty typed predictions are required.")
        _compatible_lineage(self.manifest.lineage, self.lineage)
        rows = tuple(self.rows)
        keys = tuple(row.key for row in rows)
        _require_lineage_keys(self.lineage, keys, series_identities=self.manifest.series_identities)
        if (keys != tuple(sorted(set(keys))) or set(keys).intersection(self.manifest.train_keys)
                or any(row.trading_date <= self.manifest.target_end_session
                       or row.as_of <= self.manifest.trained_through for row in rows)):
            raise ContractError("IN_SAMPLE_PREDICTION_FORBIDDEN", "Offline predictions must be unique held-out keys.")
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "content_digest", canonical_digest({
            "manifest": self.manifest.content_digest, "partition": self.partition_digest,
            "role": self.role, "rows": rows,
            "lineage": _lineage_digest(self.lineage),
        }))

    @property
    def real_readiness_eligible(self):
        return False

    @property
    def lineage_status(self):
        return "UNKNOWN" if self.lineage is None else self.lineage.completeness


def _synthetic_partition(partition):
    if not isinstance(partition, DatasetPartition):
        raise ContractError("INVALID_TRAINING_INPUT", "An explicit in-memory DatasetPartition is required.")
    if partition.evidence_class is not EvidenceClass.SYNTHETIC:
        raise ContractError("REAL_DATA_EXECUTION_BLOCKED", "Only generated synthetic inputs are authorized for offline execution.")


def _runtime():
    # Fixed optional imports only; no classes, paths or modules from caller input.
    try:
        import numpy as np
        import sklearn
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        from sklearn.linear_model import LogisticRegression
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import RandomForestClassifier
    except ImportError:
        raise ContractError("ML_DEPENDENCY_UNAVAILABLE", "Installed NumPy and scikit-learn are required for offline candidates.") from None
    return (np, sklearn, ConvergenceWarning, SimpleImputer, StandardScaler, Pipeline,
            LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier, RandomForestClassifier)


def _matrix(partition, np):
    return np.asarray([[np.nan if value is None else value for value in sample.values]
                       for sample in partition.samples], dtype=float)


class OfflineCandidate:
    """A fitted software candidate, never a production-approved artifact.

    The sklearn estimator stays private and in memory; no file loader exists.
    Prediction is deliberately limited to chronologically later synthetic rows.
    """

    __slots__ = ("_manifest", "_pipeline", "_feature_names")

    def __init__(self, manifest, pipeline, feature_names, *, _token=None):
        if _token is not _CANDIDATE_TOKEN:
            raise ContractError("UNTRUSTED_MODEL_CONSTRUCTION", "Offline candidates must be produced by the fixed training factory.")
        self._manifest = manifest
        self._pipeline = pipeline
        self._feature_names = tuple(feature_names)

    @property
    def manifest(self):
        return self._manifest

    @property
    def preprocessing_statistics(self):
        imputer, scaler = self._pipeline.named_steps["imputer"], self._pipeline.named_steps["scaler"]
        return MappingProxyType({"median": tuple(float(value) for value in imputer.statistics_),
                                 "mean": tuple(float(value) for value in scaler.mean_),
                                 "scale": tuple(float(value) for value in scaler.scale_)})

    @training_validation_scope
    def predict(self, partition: DatasetPartition) -> PredictionBatch:
        _synthetic_partition(partition)
        manifest = replace(self.manifest)
        if manifest.content_digest != self.manifest.content_digest:
            raise ContractError("MODEL_MANIFEST_BINDING_MISMATCH", "The recorded candidate no longer matches its training evidence.")
        if (partition.schema_digest != manifest.schema_digest or partition.feature_names != self._feature_names
                or partition.feature_version != manifest.feature_version):
            raise ContractError("MODEL_FEATURE_VERSION_MISMATCH", "The candidate requires its exact ordered feature schema.")
        if partition.dataset_id != manifest.dataset_id or partition.panel_digest != manifest.panel_digest:
            raise ContractError("MODEL_DATASET_BINDING_MISMATCH", "Offline held-out inputs must belong to the candidate's bound panel.")
        if dict(partition.series_identities) != dict(manifest.series_identities):
            raise ContractError("MODEL_SERIES_MISMATCH", "Provider, units and adjustment identities must match training.")
        _compatible_lineage(manifest.lineage, partition.lineage)
        train_keys = set(manifest.train_keys)
        if any(sample.key in train_keys or sample.trading_date <= manifest.target_end_session
               or sample.feature_decision_at <= manifest.trained_through for sample in partition.samples):
            raise ContractError("IN_SAMPLE_PREDICTION_FORBIDDEN", "Held-out decisions must follow every training outcome and knowledge instant.")
        np = _runtime()[0]
        try:
            probabilities = self._pipeline.predict_proba(_matrix(partition, np))
            classes = tuple(int(value) for value in self._pipeline.classes_)
            if classes != (0, 1) or probabilities.shape != (len(partition.samples), 2):
                raise ContractError("INVALID_MODEL_OUTPUT", "The fitted estimator must expose both ordered binary classes.")
            if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                    or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)):
                raise ContractError("INVALID_MODEL_OUTPUT", "Model probabilities must be finite and normalized.")
        except ContractError:
            raise
        except (ValueError, TypeError, OverflowError, FloatingPointError, RuntimeError):
            raise ContractError("MODEL_PREDICTION_FAILED", "The offline candidate could not produce valid predictions.") from None
        rows = tuple(PredictionRow(sample.symbol, sample.trading_date, sample.target,
                                   float(probabilities[index, 1]), int(probabilities[index, 1] >= 0.5),
                                   sample.feature_decision_at, canonical_digest(sample))
                     for index, sample in enumerate(partition.samples))
        return PredictionBatch(manifest, partition.content_digest, partition.role, rows, lineage=partition.lineage)


@training_validation_scope
def fit_daily_candidate(train: DatasetPartition, model_kind: ModelKind, *, run_id: str,
                        config: TrainingConfig | None = None) -> OfflineCandidate:
    """Fit a fixed ASM algorithm; Validation/Test never enter preprocessing fit."""
    _synthetic_partition(train)
    if train.role is not Partition.TRAIN or any(sample.origin_partition is not Partition.TRAIN for sample in train.samples):
        raise ContractError("OUTER_HOLDOUT_TRAINING_FORBIDDEN", "Only outer Train samples may fit a candidate.")
    config = TrainingConfig() if config is None else config
    if (not isinstance(model_kind, ModelKind) or type(config) is not TrainingConfig
            or not isinstance(run_id, str) or not run_id.strip() or len(run_id) > 128):
        raise ContractError("INVALID_TRAINING_CONFIG", "A fixed model kind, configuration and bounded run identifier are required.")
    config = _checked_training_config(config)
    if {sample.target for sample in train.samples} != {0, 1}:
        raise ContractError("TRAIN_REQUIRES_TWO_CLASSES", "Training must contain both binary outcomes.")
    if any(all(sample.values[index] is None for sample in train.samples) for index in range(len(train.feature_names))):
        raise ContractError("ALL_MISSING_TRAIN_FEATURE", "Every feature needs at least one observed training value for median imputation.")
    if model_kind is ModelKind.KNN and config.knn_neighbors > len(train.samples):
        raise ContractError("INSUFFICIENT_KNN_TRAINING_ROWS", "Neighbor count cannot exceed eligible training rows.")
    boundary = _training_boundary_evidence(train)
    _require_training_boundary(_checked_lineage(train.lineage), boundary.trained_through,
                               evidence=boundary, partition_digest=train.content_digest,
                               keys=tuple(sample.key for sample in train.samples))
    (np, sklearn, convergence, imputer, scaler, pipeline, logistic, knn, tree, forest) = _runtime()
    if model_kind is ModelKind.LOGISTIC_REGRESSION:
        estimator = logistic(solver="liblinear", random_state=config.seed, max_iter=config.logistic_max_iter)
    elif model_kind is ModelKind.KNN:
        estimator = knn(n_neighbors=config.knn_neighbors, n_jobs=1)
    elif model_kind is ModelKind.DECISION_TREE:
        estimator = tree(max_depth=config.tree_max_depth, random_state=config.seed)
    else:
        estimator = forest(n_estimators=config.forest_estimators, max_depth=config.tree_max_depth,
                           random_state=config.seed, n_jobs=1)
    fitted = pipeline([("imputer", imputer(strategy="median")), ("scaler", scaler()), ("model", estimator)])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", convergence)
            warnings.simplefilter("error", RuntimeWarning)
            fitted.fit(_matrix(train, np), np.asarray([sample.target for sample in train.samples], dtype=int))
    except convergence:
        raise ContractError("MODEL_NOT_CONVERGED", "The offline model did not converge under the declared iteration limit.") from None
    except (ValueError, TypeError, OverflowError, FloatingPointError, RuntimeError, RuntimeWarning):
        raise ContractError("MODEL_TRAINING_FAILED", "The offline model could not fit the supplied training partition.") from None
    manifest = ModelManifest(
        "asm_daily_" + model_kind.value, model_kind, "1.0.0", run_id, train.feature_version,
        train.schema_digest, train.content_digest, train.panel_digest, train.dataset_id, config,
        tuple(sample.key for sample in train.samples), boundary.trained_through,
        max(sample.target_end_session for sample in train.samples), train.series_identities,
        {"numpy": np.__version__, "scikit-learn": sklearn.__version__},
        lineage=train.lineage,
        training_evidence=boundary,
    )
    return OfflineCandidate(manifest, fitted, train.feature_names, _token=_CANDIDATE_TOKEN)


def fit_asm_candidates(train: DatasetPartition, *, run_id: str,
                       config: TrainingConfig | None = None) -> Mapping[ModelKind, OfflineCandidate]:
    """Build all four mandatory ASM candidates without selecting a winner."""
    return MappingProxyType({kind: fit_daily_candidate(train, kind, run_id=run_id, config=config) for kind in ModelKind})


@training_validation_scope
def fit_gradient_boosting_candidate(
    train: DatasetPartition, *, run_id: str,
    config: GradientBoostingConfig | None = None,
) -> OfflineCandidate:
    """Fit the supplemental Daily candidate on synthetic outer Train only.

    The four-model ASM/OOF factory remains unchanged. No early stopping or
    random validation split is used; preprocessing fits only supplied Train.
    """
    _synthetic_partition(train)
    if train.role is not Partition.TRAIN or any(sample.origin_partition is not Partition.TRAIN for sample in train.samples):
        raise ContractError("OUTER_HOLDOUT_TRAINING_FORBIDDEN", "Only outer Train samples may fit a candidate.")
    config = GradientBoostingConfig() if config is None else config
    if (type(config) is not GradientBoostingConfig or not isinstance(run_id, str)
            or not run_id.strip() or len(run_id) > 128):
        raise ContractError("INVALID_TRAINING_CONFIG", "A fixed Gradient Boosting configuration and bounded run identifier are required.")
    config = _checked_gradient_boosting_config(config)
    if {sample.target for sample in train.samples} != {0, 1}:
        raise ContractError("TRAIN_REQUIRES_TWO_CLASSES", "Training must contain both binary outcomes.")
    if any(all(sample.values[index] is None for sample in train.samples) for index in range(len(train.feature_names))):
        raise ContractError("ALL_MISSING_TRAIN_FEATURE", "Every feature needs at least one observed training value for median imputation.")
    boundary = _training_boundary_evidence(train)
    _require_training_boundary(_checked_lineage(train.lineage), boundary.trained_through,
                               evidence=boundary, partition_digest=train.content_digest,
                               keys=tuple(sample.key for sample in train.samples))
    (np, sklearn, convergence, imputer, scaler, pipeline, *_) = _runtime()
    try:
        from sklearn.ensemble import GradientBoostingClassifier
    except ImportError:
        raise ContractError("ML_DEPENDENCY_UNAVAILABLE", "Installed scikit-learn Gradient Boosting is required for this offline candidate.") from None
    estimator = GradientBoostingClassifier(
        loss="log_loss", n_estimators=config.n_estimators, max_depth=config.max_depth,
        learning_rate=config.learning_rate, min_samples_leaf=config.min_samples_leaf,
        random_state=config.seed, n_iter_no_change=None, subsample=1.0,
    )
    fitted = pipeline([("imputer", imputer(strategy="median")), ("scaler", scaler()), ("model", estimator)])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", convergence)
            warnings.simplefilter("error", RuntimeWarning)
            fitted.fit(_matrix(train, np), np.asarray([sample.target for sample in train.samples], dtype=int))
    except convergence:
        raise ContractError("MODEL_NOT_CONVERGED", "The offline model did not converge under the declared iteration limit.") from None
    except (ValueError, TypeError, OverflowError, FloatingPointError, RuntimeError, RuntimeWarning):
        raise ContractError("MODEL_TRAINING_FAILED", "The offline model could not fit the supplied training partition.") from None
    kind = SupplementalModelKind.GRADIENT_BOOSTING
    manifest = ModelManifest(
        "asm_daily_" + kind.value, kind, "1.0.0", run_id, train.feature_version,
        train.schema_digest, train.content_digest, train.panel_digest, train.dataset_id, config,
        tuple(sample.key for sample in train.samples), boundary.trained_through,
        max(sample.target_end_session for sample in train.samples), train.series_identities,
        {"numpy": np.__version__, "scikit-learn": sklearn.__version__},
        lineage=train.lineage, training_evidence=boundary,
    )
    return OfflineCandidate(manifest, fitted, train.feature_names, _token=_CANDIDATE_TOKEN)


__all__ = ["ModelKind", "TrainingConfig", "TrainingBoundaryEvidence", "ModelManifest", "PredictionRow", "PredictionBatch",
           "OfflineCandidate", "fit_daily_candidate", "fit_asm_candidates",
           "SupplementalModelKind", "GradientBoostingConfig", "fit_gradient_boosting_candidate"]
