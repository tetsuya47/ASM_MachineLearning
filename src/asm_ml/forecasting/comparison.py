"""Validation-only comparison of four Base Models and their OOF meta-model.

All evidence is in memory and synthetic. Metrics never pick a winner, tune a
threshold, accept a model or open the production gate. The explicit partition
is required to bind targets, decision clocks and snapshots to actual samples.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from types import MappingProxyType

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.readiness.evidence import canonical_digest
from .datasets import DatasetPartition, Partition
from .evaluation import EvaluationPolicy, _evaluate_bound_batch, _heldout_digest, _utc
from .oof import OOFSet
from .stacking import MetaPredictionBatch
from .training import ModelKind, PredictionBatch, _lineage_digest, training_validation_scope


@dataclass(frozen=True, slots=True)
class ModelComparisonReport:
    """Revalidated source evidence with derived immutable reports, never a vote."""
    base_batches: Mapping[ModelKind, PredictionBatch]
    meta_batch: MetaPredictionBatch
    validation_partition: DatasetPartition
    comparison_as_of: datetime
    policy: EvaluationPolicy = field(default_factory=EvaluationPolicy)
    windows: tuple = ()
    regimes: tuple = ()
    oof_set: OOFSet | None = None
    schema_version: str = field(default="1.0.0", init=False)
    reports: Mapping = field(init=False)
    content_digest: str = field(init=False)

    @training_validation_scope
    def __post_init__(self):
        partition, meta = self.validation_partition, self.meta_batch
        if (not isinstance(self.base_batches, Mapping) or set(self.base_batches) != set(ModelKind)
                or any(type(kind) is not ModelKind or type(batch) is not PredictionBatch
                       for kind, batch in self.base_batches.items())
                or type(meta) is not MetaPredictionBatch or type(partition) is not DatasetPartition
                or not isinstance(self.policy, EvaluationPolicy)):
            raise ContractError("INVALID_MODEL_COMPARISON", "Four typed Base Models, one meta-model and an explicit Validation partition are required.")
        as_of = _utc(self.comparison_as_of)
        if (partition.role is not Partition.VALIDATION
                or any(sample.origin_partition is not Partition.VALIDATION for sample in partition.samples)
                or any(batch.role is not Partition.VALIDATION for batch in (*self.base_batches.values(), meta))):
            raise ContractError("COMPARISON_VALIDATION_REQUIRED", "Train, Test and relabelled holdout samples cannot support comparison or selection.")
        if partition.evidence_class is not EvidenceClass.SYNTHETIC:
            raise ContractError("REAL_DATA_EXECUTION_BLOCKED", "Only independent synthetic comparison evidence is authorized.")
        if type(self.oof_set) is not OOFSet:
            raise ContractError("COMPARISON_OOF_REQUIRED", "The actual bound OOFSet is required; a manifest digest declaration is insufficient.")
        if replace(partition).content_digest != partition.content_digest:
            raise ContractError("COMPARISON_EVIDENCE_MISMATCH", "Validation content no longer matches its recorded digest.")
        if any(sample.known_through > as_of or sample.target_available_at > as_of for sample in partition.samples):
            raise ContractError("FUTURE_EVALUATION_FORBIDDEN", "All prediction inputs and label outcomes must be known by comparison time.")
        batches = tuple(self.base_batches[kind] for kind in ModelKind)
        reference = batches[0]
        expected_rows = tuple((sample.key, sample.target, sample.feature_decision_at, canonical_digest(sample))
                              for sample in partition.samples)
        for batch in (*batches, meta):
            manifest = batch.manifest
            if (replace(manifest).content_digest != manifest.content_digest
                    or replace(batch).content_digest != batch.content_digest
                    or manifest.evidence_class is not EvidenceClass.SYNTHETIC):
                raise ContractError("COMPARISON_EVIDENCE_MISMATCH", "Prediction and manifest evidence must retain their actual immutable bindings.")
            if (batch.partition_digest != partition.content_digest
                    or tuple((row.key, row.target, row.as_of, row.input_snapshot_id) for row in batch.rows) != expected_rows
                    or _lineage_digest(batch.lineage) != _lineage_digest(partition.lineage)):
                raise ContractError("COMPARISON_ALIGNMENT_MISMATCH", "All five models must bind the exact held-out keys, targets, decisions, snapshots and lineage.")
            if (manifest.dataset_id != partition.dataset_id or manifest.panel_digest != partition.panel_digest
                    or manifest.schema_digest != partition.schema_digest or manifest.feature_version != partition.feature_version
                    or manifest.horizon != "1d" or dict(manifest.series_identities) != dict(partition.series_identities)):
                raise ContractError("COMPARISON_SCHEMA_MISMATCH", "Comparison requires one Daily dataset, ordered feature schema and source series.")
            if any(row.key in set(manifest.train_keys) or row.trading_date <= manifest.target_end_session
                   or row.as_of <= manifest.trained_through or row.as_of > as_of for row in batch.rows):
                raise ContractError("COMPARISON_TEMPORAL_LEAKAGE", "Evaluation decisions must follow all training outcomes and knowledge instants.")
        for kind, batch in zip(ModelKind, batches):
            manifest = batch.manifest
            if (manifest.model_kind is not kind or manifest.train_digest != meta.manifest.outer_train_digest
                    or manifest.train_digest != reference.manifest.train_digest
                    or manifest.train_keys != reference.manifest.train_keys
                    or manifest.trained_through != reference.manifest.trained_through
                    or manifest.target_end_session != reference.manifest.target_end_session
                    or manifest.config != meta.manifest.config
                    or dict(manifest.dependency_versions) != dict(meta.manifest.dependency_versions)
                    or _lineage_digest(manifest.lineage) != _lineage_digest(meta.manifest.lineage)):
                raise ContractError("COMPARISON_TRAINING_MISMATCH", "Final Base Models and OOF meta-model must bind the same outer Train and configuration.")
        if (meta.base_manifest_digests != tuple(batch.manifest.content_digest for batch in batches)
                or meta.base_prediction_digests != tuple(batch.content_digest for batch in batches)
                or not set(meta.manifest.train_keys).issubset(reference.manifest.train_keys)):
            raise ContractError("COMPARISON_META_BINDING_MISMATCH", "The meta-model must consume these exact four Base Model batches and outer-Train OOF keys.")
        oof = replace(self.oof_set)
        if oof.content_digest != self.oof_set.content_digest:
            raise ContractError("COMPARISON_OOF_BINDING_MISMATCH", "Actual OOF source, folds and predictions no longer match their evidence digest.")
        outer, manifest = oof.outer_train, meta.manifest
        samples = {sample.key: sample for sample in outer.samples}
        oof_keys = tuple(row.key for row in oof.rows)
        if (manifest.oof_digest != oof.content_digest
                or manifest.outer_train_digest != outer.content_digest
                or reference.manifest.train_digest != outer.content_digest
                or reference.manifest.train_keys != tuple(samples)
                or manifest.train_keys != oof_keys
                or manifest.config != oof.training_config
                or manifest.model_order != oof.model_order
                or manifest.base_model_versions != tuple(item.model_version for item in oof.folds[0].manifests)
                or any(getattr(manifest, name) != getattr(outer, name) for name in (
                    "dataset_id", "panel_digest", "schema_digest", "feature_version"))
                or dict(manifest.series_identities) != dict(outer.series_identities)
                or _lineage_digest(manifest.lineage) != _lineage_digest(outer.lineage)
                or manifest.trained_through != max(samples[key].known_through for key in oof_keys)
                or manifest.target_end_session != max(samples[key].target_end_session for key in oof_keys)
                or any(tuple(item.model_version for item in fold.manifests) != manifest.base_model_versions
                       or any(dict(item.dependency_versions) != dict(manifest.dependency_versions) for item in fold.manifests)
                       for fold in oof.folds)):
            raise ContractError("COMPARISON_OOF_BINDING_MISMATCH", "The meta-model and final Base Models must bind this exact OOF dataset, fold predictions, training rows, schema and temporal provenance.")
        reports = {batch.manifest.model_id: _evaluate_bound_batch(
            batch, policy=self.policy, windows=self.windows, regimes=self.regimes, evaluation_as_of=as_of)
                   for batch in (*batches, meta)}
        object.__setattr__(self, "base_batches", MappingProxyType({kind: self.base_batches[kind] for kind in ModelKind}))
        object.__setattr__(self, "comparison_as_of", as_of)
        object.__setattr__(self, "windows", tuple(self.windows))
        object.__setattr__(self, "regimes", tuple(self.regimes))
        object.__setattr__(self, "reports", MappingProxyType(reports))
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "policy": self.policy,
            "comparison_as_of": as_of, "partition_digest": partition.content_digest,
            "train_partition_digest": self.train_partition_digest, "heldout_digest": self.heldout_digest,
            "oof_digest": oof.content_digest,
            "manifests": self.manifest_digests, "reports": {key: report.content_digest for key, report in reports.items()},
        }))

    @property
    def manifest_digests(self):
        return MappingProxyType({batch.manifest.model_id: batch.manifest.content_digest
                                 for batch in (*self.base_batches.values(), self.meta_batch)})

    @property
    def heldout_digest(self):
        return _heldout_digest(self.meta_batch.rows)

    @property
    def evaluation_keys(self):
        return tuple(row.key for row in self.meta_batch.rows)

    @property
    def train_partition_digest(self):
        return self.meta_batch.manifest.outer_train_digest

    @property
    def partition_digest(self):
        return self.validation_partition.content_digest

    @property
    def partition_role(self):
        return Partition.VALIDATION.value

    @property
    def dataset_id(self):
        return self.validation_partition.dataset_id

    @property
    def panel_digest(self):
        return self.validation_partition.panel_digest

    @property
    def schema_digest(self):
        return self.validation_partition.schema_digest

    @property
    def feature_version(self):
        return self.validation_partition.feature_version

    @property
    def training_lineage(self):
        return self.meta_batch.manifest.lineage

    @property
    def evaluation_lineage(self):
        return self.validation_partition.lineage

    @property
    def evidence_class(self):
        return "synthetic"

    @property
    def real_readiness_eligible(self):
        return False

    @property
    def selected_model_id(self):
        return None

    @property
    def leakage_status(self):
        return "SYNTHETIC_TEMPORAL_CHECKS_PASSED"

    @property
    def target_known_through(self):
        return max(sample.target_available_at for sample in self.validation_partition.samples)

    @property
    def evaluation_known_through(self):
        return max(sample.known_through for sample in self.validation_partition.samples)


@training_validation_scope
def compare_model_batches(base_batches, meta_batch, *, validation_partition, comparison_as_of,
                          oof_set=None, policy=None, windows=(), regimes=()):
    return ModelComparisonReport(base_batches, meta_batch, validation_partition, comparison_as_of,
                                 EvaluationPolicy() if policy is None else policy, windows, regimes, oof_set)


__all__ = ["ModelComparisonReport", "compare_model_batches"]
