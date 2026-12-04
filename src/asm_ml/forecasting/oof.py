"""Expanding, purged walk-forward predictions on synthetic outer Train only.

Every fold fits all four mandatory ASM models with freshly Train-fitted
preprocessing. A later fold may learn earlier folds' now-known outcomes, while
no row is predicted by a model that fitted it. Outer Validation and Test never
enter this module. Outputs are software evidence, not accepted market models.
"""

from dataclasses import dataclass, field, replace
from datetime import date, datetime
from math import isfinite

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.lineage import SourceLineageCatalog
from asm_ml.data.readiness.evidence import canonical_digest
from .datasets import DatasetPartition, Partition, Sample, _aware, _digest
from .training import ModelKind, ModelManifest, PredictionBatch, PredictionRow, TrainingConfig, fit_asm_candidates, _checked_lineage, _lineage_digest, training_validation_scope


_MODEL_ORDER = tuple(ModelKind)


def _keys(values):
    if (not isinstance(values, (tuple, list)) or not values
            or any(not isinstance(key, tuple) or len(key) != 2
                   or not isinstance(key[0], str) or type(key[1]) is not date for key in values)):
        return False
    return tuple(values) == tuple(sorted(set(values)))


@dataclass(frozen=True, slots=True)
class WalkForwardConfig:
    """Inclusive held-out ranges on observed global dates, in temporal order.

    Training expands from the beginning of outer Train, and is purged before
    each range. Dates outside the explicit ranges receive no OOF prediction;
    no implicit calendar or synthetic session boundary is manufactured.
    """

    fold_ranges: tuple[tuple[date, date], ...]
    schema_version: str = "1.0.0"

    def __post_init__(self):
        ranges = self.fold_ranges
        if (self.schema_version != "1.0.0" or not isinstance(ranges, (tuple, list))
                or not ranges or len(ranges) > 32
                or any(not isinstance(pair, (tuple, list)) or len(pair) != 2
                       or any(type(value) is not date for value in pair)
                       or pair[0] > pair[1] for pair in ranges)):
            raise ContractError("INVALID_OOF_CONFIG", "One to 32 explicit inclusive Daily fold ranges are required.")
        ranges = tuple(tuple(pair) for pair in ranges)
        if any(left[1] >= right[0] for left, right in zip(ranges, ranges[1:])):
            raise ContractError("INVALID_OOF_CONFIG", "Held-out ranges must be ordered and cannot overlap.")
        object.__setattr__(self, "fold_ranges", ranges)


@dataclass(frozen=True, slots=True)
class OOFRow:
    symbol: str
    trading_date: date
    target: int
    probabilities: tuple[float, ...]
    fold_index: int
    as_of: datetime
    input_snapshot_id: str

    def __post_init__(self):
        if (not isinstance(self.symbol, str) or not self.symbol.strip()
                or type(self.trading_date) is not date or type(self.target) is not int
                or self.target not in (0, 1) or type(self.fold_index) is not int or self.fold_index < 0
                or not _aware(self.as_of) or not _digest(self.input_snapshot_id)
                or not isinstance(self.probabilities, (tuple, list))
                or len(self.probabilities) != len(_MODEL_ORDER)
                or any(type(value) is not float or not isfinite(value) or not 0 <= value <= 1
                       for value in self.probabilities)):
            raise ContractError("INVALID_OOF_ROW", "A keyed binary outcome and four finite ordered model probabilities are required.")
        object.__setattr__(self, "probabilities", tuple(self.probabilities))

    @property
    def key(self):
        return self.symbol, self.trading_date


@dataclass(frozen=True, slots=True)
class OOFFold:
    index: int
    validation_start: date
    validation_end: date
    cutoff: datetime
    train_keys: tuple[tuple[str, date], ...]
    heldout_keys: tuple[tuple[str, date], ...]
    purged_keys: tuple[tuple[str, date], ...]
    train_digest: str
    heldout_digest: str
    manifests: tuple[ModelManifest, ...]
    heldout_lineage: SourceLineageCatalog | None = None
    prediction_batches: tuple[PredictionBatch, ...] = ()
    schema_version: str = "1.0.0"
    content_digest: str = field(init=False)

    @training_validation_scope
    def __post_init__(self):
        object.__setattr__(self, "heldout_lineage", _checked_lineage(self.heldout_lineage))
        if (self.schema_version != "1.0.0" or type(self.index) is not int or self.index < 0
                or type(self.validation_start) is not date or type(self.validation_end) is not date
                or self.validation_start > self.validation_end or not _aware(self.cutoff)
                or not _keys(self.train_keys) or not _keys(self.heldout_keys)
                or not isinstance(self.purged_keys, (tuple, list))
                or self.purged_keys and not _keys(self.purged_keys)
                or not _digest(self.train_digest) or not _digest(self.heldout_digest)
                or not isinstance(self.manifests, (tuple, list)) or len(self.manifests) != len(_MODEL_ORDER)
                or any(type(item) is not ModelManifest or item.model_kind is not kind
                       for item, kind in zip(self.manifests, _MODEL_ORDER))
                or not isinstance(self.prediction_batches, (tuple, list))
                or len(self.prediction_batches) != len(_MODEL_ORDER)
                or any(type(batch) is not PredictionBatch for batch in self.prediction_batches)):
            raise ContractError("INVALID_OOF_FOLD", "A fold requires explicit keys, clock, partition digests and ordered ASM manifests.")
        for name in ("train_keys", "heldout_keys", "purged_keys", "manifests", "prediction_batches"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if (set(self.train_keys).intersection(self.heldout_keys)
                or set(self.train_keys).intersection(self.purged_keys)
                or set(self.heldout_keys).intersection(self.purged_keys)):
            raise ContractError("INVALID_OOF_FOLD", "Training, held-out and purged keys must be disjoint.")
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "index": self.index,
            "validation_start": self.validation_start, "validation_end": self.validation_end,
            "cutoff": self.cutoff, "train_keys": self.train_keys, "heldout_keys": self.heldout_keys,
            "purged_keys": self.purged_keys, "train_digest": self.train_digest,
            "heldout_digest": self.heldout_digest,
            "manifests": tuple(item.content_digest for item in self.manifests),
            "prediction_batches": tuple(batch.content_digest for batch in self.prediction_batches),
            "heldout_lineage": _lineage_digest(self.heldout_lineage),
        }))


def _plans(outer_train, config):
    if not isinstance(outer_train, DatasetPartition) or not isinstance(config, WalkForwardConfig):
        raise ContractError("INVALID_OOF_INPUT", "A typed outer Train partition and walk-forward configuration are required.")
    if outer_train.evidence_class is not EvidenceClass.SYNTHETIC:
        raise ContractError("REAL_DATA_EXECUTION_BLOCKED", "OOF execution is restricted to generated synthetic inputs.")
    if outer_train.role is not Partition.TRAIN or any(sample.origin_partition is not Partition.TRAIN for sample in outer_train.samples):
        raise ContractError("OOF_REQUIRES_OUTER_TRAIN", "Outer Validation and Test cannot enter walk-forward model fitting.")
    dates = {sample.trading_date for sample in outer_train.samples}
    plans = []
    for start, end in config.fold_ranges:
        if start not in dates or end not in dates:
            raise ContractError("UNKNOWN_OOF_BOUNDARY", "Each fold boundary must be an observed outer Train global date.")
        heldout = tuple(sample for sample in outer_train.samples if start <= sample.trading_date <= end)
        cutoff = min(sample.feature_decision_at for sample in heldout)
        candidates = tuple(sample for sample in outer_train.samples if sample.trading_date < start)
        train = tuple(sample for sample in candidates if sample.target_end_session < start and sample.known_through < cutoff)
        if not train:
            raise ContractError("EMPTY_OOF_TRAINING_FOLD", "No earlier training outcomes are known before the held-out fold.")
        train_keys = tuple(sample.key for sample in train)
        heldout_keys = tuple(sample.key for sample in heldout)
        train_set = set(train_keys)
        purged_keys = tuple(sample.key for sample in candidates if sample.key not in train_set)
        plans.append((outer_train.subset(train_keys),
                      outer_train.subset(heldout_keys, role=Partition.VALIDATION), cutoff, purged_keys))
    return tuple(plans)


def _run_id(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 100:
        raise ContractError("INVALID_OOF_CONFIG", "A nonempty run identifier of at most 100 characters is required.")


@dataclass(frozen=True, slots=True)
class OOFSet:
    outer_train: DatasetPartition
    walk_forward_config: WalkForwardConfig
    training_config: TrainingConfig
    run_id: str
    folds: tuple[OOFFold, ...]
    rows: tuple[OOFRow, ...]
    schema_version: str = "1.0.0"
    content_digest: str = field(init=False)

    @training_validation_scope
    def __post_init__(self):
        _run_id(self.run_id)
        if (self.schema_version != "1.0.0" or type(self.outer_train) is not DatasetPartition
                or type(self.walk_forward_config) is not WalkForwardConfig
                or not isinstance(self.outer_train.samples, (tuple, list))
                or not self.outer_train.samples
                or any(type(sample) is not Sample for sample in self.outer_train.samples)):
            raise ContractError("INVALID_OOF_SET", "A supported OOF schema and typed source partitions are required.")
        # Validate the actual source values before recomputing fold membership.
        # A cached outer digest alone cannot establish sample/target identity.
        checked_outer = replace(self.outer_train, samples=tuple(replace(sample) for sample in self.outer_train.samples))
        if checked_outer.content_digest != self.outer_train.content_digest:
            raise ContractError("OOF_SOURCE_BINDING_MISMATCH", "Outer Train no longer matches its recorded source evidence.")
        replace(self.walk_forward_config)
        plans = _plans(self.outer_train, self.walk_forward_config)
        if (type(self.training_config) is not TrainingConfig
                or not isinstance(self.folds, (tuple, list)) or len(self.folds) != len(plans)
                or any(type(fold) is not OOFFold for fold in self.folds)
                or not isinstance(self.rows, (tuple, list)) or not self.rows
                or any(type(row) is not OOFRow for row in self.rows)):
            raise ContractError("INVALID_OOF_SET", "An OOF set requires its complete configured folds and typed prediction rows.")
        replace(self.training_config)
        expected_rows = {}
        for index, (fold, plan, declared_range) in enumerate(zip(self.folds, plans, self.walk_forward_config.fold_ranges)):
            train, heldout, cutoff, purged_keys = plan
            train_keys = tuple(sample.key for sample in train.samples)
            heldout_keys = tuple(sample.key for sample in heldout.samples)
            if replace(fold).content_digest != fold.content_digest:
                raise ContractError("OOF_FOLD_BINDING_MISMATCH", "Fold evidence no longer matches its recorded digest.")
            if (fold.index != index or (fold.validation_start, fold.validation_end) != declared_range
                    or fold.cutoff != cutoff or fold.train_keys != train_keys
                    or fold.heldout_keys != heldout_keys or fold.purged_keys != purged_keys
                    or fold.train_digest != train.content_digest or fold.heldout_digest != heldout.content_digest):
                raise ContractError("OOF_FOLD_BINDING_MISMATCH", "Each fold must match its recomputed expanding and purged source partitions.")
            if _lineage_digest(fold.heldout_lineage) != _lineage_digest(heldout.lineage):
                raise ContractError("OOF_FOLD_BINDING_MISMATCH", "Held-out lineage must match the exact fold dependency closure.")
            for kind, manifest in zip(_MODEL_ORDER, fold.manifests):
                if replace(manifest).content_digest != manifest.content_digest:
                    raise ContractError("OOF_MANIFEST_BINDING_MISMATCH", "Fold model content no longer matches its recorded digest.")
                if (manifest.model_kind is not kind or manifest.config != self.training_config
                        or manifest.model_version != "1.0.0" or manifest.horizon != "1d"
                        or manifest.evidence_class is not EvidenceClass.SYNTHETIC
                        or manifest.acceptance_status != "OFFLINE_CANDIDATE"
                        or manifest.run_id != f"{self.run_id}/fold-{index}"
                        or manifest.train_keys != train_keys or manifest.train_digest != train.content_digest
                        or manifest.panel_digest != train.panel_digest or manifest.dataset_id != train.dataset_id
                        or manifest.feature_version != train.feature_version or manifest.schema_digest != train.schema_digest
                        or dict(manifest.series_identities) != dict(train.series_identities)
                        or _lineage_digest(manifest.lineage) != _lineage_digest(train.lineage)
                        or manifest.trained_through != max(sample.known_through for sample in train.samples)
                        or manifest.target_end_session != max(sample.target_end_session for sample in train.samples)):
                    raise ContractError("OOF_MANIFEST_BINDING_MISMATCH", "Every fold model must bind the exact eligible training keys, config and knowledge clocks.")
            expected_predictions = tuple((sample.key, sample.target, sample.feature_decision_at, canonical_digest(sample))
                                         for sample in heldout.samples)
            for manifest, batch in zip(fold.manifests, fold.prediction_batches):
                if (type(batch.manifest) is not ModelManifest
                        or not isinstance(batch.rows, (tuple, list)) or not batch.rows
                        or any(type(row) is not PredictionRow for row in batch.rows)):
                    raise ContractError("OOF_PREDICTION_BINDING_MISMATCH", "Actual fold predictions require typed model and prediction evidence.")
                for row in batch.rows:
                    replace(row)
                if (replace(batch.manifest).content_digest != batch.manifest.content_digest
                        or replace(batch).content_digest != batch.content_digest
                        or batch.manifest.content_digest != manifest.content_digest
                        or batch.manifest != manifest
                        or batch.role is not Partition.VALIDATION
                        or batch.partition_digest != heldout.content_digest
                        or _lineage_digest(batch.lineage) != _lineage_digest(heldout.lineage)
                        or tuple((row.key, row.target, row.as_of, row.input_snapshot_id) for row in batch.rows)
                        != expected_predictions):
                    raise ContractError("OOF_PREDICTION_BINDING_MISMATCH", "Actual fold predictions must bind the exact model, held-out samples, targets, clocks and lineage.")
            expected_rows.update({sample.key: (index, sample) for sample in heldout.samples})
        rows = tuple(self.rows)
        if tuple(row.key for row in rows) != tuple(sorted(expected_rows)):
            raise ContractError("OOF_ROW_BINDING_MISMATCH", "OOF predictions must cover each configured held-out key exactly once.")
        for row in rows:
            replace(row)
            index, sample = expected_rows[row.key]
            if (row.fold_index != index or row.target != sample.target
                    or row.as_of != sample.feature_decision_at or row.input_snapshot_id != canonical_digest(sample)):
                raise ContractError("OOF_ROW_BINDING_MISMATCH", "OOF targets, decision clocks and snapshots must match the held-out source rows.")
            offset = self.folds[index].heldout_keys.index(row.key)
            if row.probabilities != tuple(batch.rows[offset].probability_up
                                          for batch in self.folds[index].prediction_batches):
                raise ContractError("OOF_PREDICTION_BINDING_MISMATCH", "OOF probability columns must equal the four actual held-out model outputs.")
        object.__setattr__(self, "folds", tuple(self.folds))
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "outer_train": self.outer_train.content_digest,
            "walk_forward_config": self.walk_forward_config, "training_config": self.training_config,
            "run_id": self.run_id, "model_order": _MODEL_ORDER,
            "folds": tuple(fold.content_digest for fold in self.folds), "rows": rows,
        }))

    @property
    def model_order(self):
        return _MODEL_ORDER

    @property
    def real_readiness_eligible(self):
        return False


@training_validation_scope
def generate_daily_oof(outer_train: DatasetPartition, walk_forward_config: WalkForwardConfig, *,
                       run_id: str, training_config: TrainingConfig | None = None) -> OOFSet:
    """Fit four fresh sklearn pipelines per explicitly configured temporal fold."""
    _run_id(run_id)
    config = TrainingConfig() if training_config is None else training_config
    if not isinstance(config, TrainingConfig):
        raise ContractError("INVALID_OOF_CONFIG", "A typed training configuration is required.")
    plans = _plans(outer_train, walk_forward_config)
    folds, rows = [], []
    for index, ((train, heldout, cutoff, purged_keys), declared_range) in enumerate(zip(plans, walk_forward_config.fold_ranges)):
        candidates = fit_asm_candidates(train, run_id=f"{run_id}/fold-{index}", config=config)
        batches = tuple(candidates[kind].predict(heldout) for kind in _MODEL_ORDER)
        manifests = tuple(candidates[kind].manifest for kind in _MODEL_ORDER)
        heldout_keys = tuple(sample.key for sample in heldout.samples)
        for batch in batches:
            if (tuple(row.key for row in batch.rows) != heldout_keys
                    or batch.partition_digest != heldout.content_digest):
                raise ContractError("OOF_MODEL_OUTPUT_MISMATCH", "Each mandatory model must return the exact held-out fold keys.")
        folds.append(OOFFold(index, *declared_range, cutoff, tuple(sample.key for sample in train.samples),
                             heldout_keys, purged_keys, train.content_digest, heldout.content_digest, manifests,
                             heldout_lineage=heldout.lineage, prediction_batches=batches))
        for offset, sample in enumerate(heldout.samples):
            rows.append(OOFRow(sample.symbol, sample.trading_date, sample.target,
                               tuple(batch.rows[offset].probability_up for batch in batches), index,
                               sample.feature_decision_at, canonical_digest(sample)))
    return OOFSet(outer_train, walk_forward_config, config, run_id, tuple(folds), tuple(sorted(rows, key=lambda row: row.key)))


__all__ = ["WalkForwardConfig", "OOFRow", "OOFFold", "OOFSet", "generate_daily_oof"]
