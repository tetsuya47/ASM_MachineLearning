"""Daily baseline modeling over checked synthetic Phase 2 results.

Reuses causal labels/features, purged temporal datasets and fixed candidate/
evaluation factories. No provider, file, environment, artifact or promotion
operation is performed. Validation comparison never selects a winner; Test is
reported under the same predeclared configuration without tuning.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from enum import Enum
from re import fullmatch
from types import MappingProxyType

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.pipeline import DailyPipelineResult, PipelineStatus
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.features import FeatureConfig, build_daily_features
from asm_ml.features.daily import FeatureSet
from .datasets import Partition, TemporalDataset, TemporalSplitConfig, build_temporal_dataset
from .evaluation import EvaluationPolicy, evaluate_prediction_batch
from .labels import LabelSet, generate_daily_labels
from .training import (
    GradientBoostingConfig, ModelKind, ModelManifest, OfflineCandidate,
    TrainingConfig, fit_asm_candidates, fit_gradient_boosting_candidate,
    training_validation_scope,
)


_MODEL_IDS = tuple("asm_daily_" + kind.value for kind in ModelKind) + ("asm_daily_gradient_boosting",)
_HELDOUT = (Partition.VALIDATION, Partition.TEST)
_INSUFFICIENT = frozenset({
    "INSUFFICIENT_SPLIT_DATES", "EMPTY_DATASET_PARTITION", "TRAIN_REQUIRES_TWO_CLASSES",
    "ALL_MISSING_TRAIN_FEATURE", "INSUFFICIENT_KNN_TRAINING_ROWS",
})


def _utc(value):
    try:
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError
        return value.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        raise ContractError("INVALID_MODELING_CLOCK", "Explicit aware modeling clocks are required.") from None


def _id(value):
    return isinstance(value, str) and fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", value) is not None


def _digest(value):
    return isinstance(value, str) and fullmatch(r"[a-f0-9]{64}", value) is not None


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value


class ModelingStatus(str, Enum):
    SUCCEEDED = "SUCCEEDED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class DailyModelingRequest:
    run_id: str
    training_recorded_at: datetime
    evaluation_as_of: datetime
    feature_config: FeatureConfig
    split_config: TemporalSplitConfig
    training_config: TrainingConfig = field(default_factory=TrainingConfig)
    gradient_boosting_config: GradientBoostingConfig = field(default_factory=GradientBoostingConfig)
    evaluation_policy: EvaluationPolicy = field(default_factory=EvaluationPolicy)
    context_cutoffs: tuple[tuple[str, date, datetime], ...] = ()
    imbalance_policy: str = "report_only"

    def __post_init__(self):
        if not _id(self.run_id) or self.imbalance_policy != "report_only":
            raise ContractError("INVALID_MODELING_REQUEST", "A bounded run ID and explicit report-only imbalance policy are required.")
        for name, expected in (("feature_config", FeatureConfig), ("split_config", TemporalSplitConfig),
                               ("training_config", TrainingConfig), ("gradient_boosting_config", GradientBoostingConfig),
                               ("evaluation_policy", EvaluationPolicy)):
            value = getattr(self, name)
            if type(value) is not expected:
                raise ContractError("INVALID_MODELING_REQUEST", "Exact typed modeling configurations are required.", field=name)
            object.__setattr__(self, name, replace(value))
        object.__setattr__(self, "training_recorded_at", _utc(self.training_recorded_at))
        object.__setattr__(self, "evaluation_as_of", _utc(self.evaluation_as_of))
        if self.training_recorded_at > self.evaluation_as_of:
            raise ContractError("INVALID_MODELING_CLOCK", "Evaluation cannot precede the recorded fitting instant.")
        if not isinstance(self.context_cutoffs, (tuple, list)):
            raise ContractError("INVALID_MODELING_CUTOFFS", "Context cutoffs must be explicit symbol/session/instant triples.")
        cutoffs = []
        for item in self.context_cutoffs:
            if (not isinstance(item, (tuple, list)) or len(item) != 3
                    or not isinstance(item[0], str) or type(item[1]) is not date):
                raise ContractError("INVALID_MODELING_CUTOFFS", "Context cutoffs must be typed symbol/session/instant triples.")
            cutoffs.append((item[0], item[1], _utc(item[2])))
        if len({(symbol, day) for symbol, day, _ in cutoffs}) != len(cutoffs):
            raise ContractError("INVALID_MODELING_CUTOFFS", "Context cutoffs cannot repeat a symbol/session key.")
        object.__setattr__(self, "context_cutoffs", tuple(sorted(cutoffs)))

    @property
    def content_digest(self):
        return canonical_digest(self)


@dataclass(frozen=True, slots=True)
class DailyModelMetadata:
    manifest: ModelManifest
    run_id: str
    dataset_version: str
    pipeline_run_id: str
    pipeline_result_digest: str
    pipeline_input_digest: str
    training_recorded_at: datetime
    evaluation_digests: Mapping[str, str]

    @training_validation_scope
    def __post_init__(self):
        if type(self.manifest) is not ModelManifest:
            raise ContractError("INVALID_MODELING_METADATA", "An actual bound candidate manifest is required.")
        manifest = replace(self.manifest)
        if (manifest.content_digest != self.manifest.content_digest or self.run_id != manifest.run_id
                or not _id(self.dataset_version) or not _id(self.pipeline_run_id)
                or not _digest(self.pipeline_result_digest) or not _digest(self.pipeline_input_digest)
                or not isinstance(self.evaluation_digests, Mapping)
                or set(self.evaluation_digests) != {role.value for role in _HELDOUT}
                or any(not _digest(value) for value in self.evaluation_digests.values())):
            raise ContractError("INVALID_MODELING_METADATA", "Model metadata must bind an explicit source version and held-out reports.")
        object.__setattr__(self, "manifest", manifest)
        object.__setattr__(self, "training_recorded_at", _utc(self.training_recorded_at))
        if self.training_recorded_at < manifest.trained_through:
            raise ContractError("INVALID_MODELING_CLOCK", "Recorded training cannot precede its source knowledge boundary.")
        object.__setattr__(self, "evaluation_digests", _freeze(dict(self.evaluation_digests)))

    @property
    def model_id(self):
        return self.manifest.model_id

    @property
    def model_type(self):
        return self.manifest.model_kind.value

    @property
    def model_version(self):
        return self.manifest.model_version

    @property
    def dataset_id(self):
        return self.manifest.dataset_id

    @property
    def feature_version(self):
        return self.manifest.feature_version

    @property
    def schema_digest(self):
        return self.manifest.schema_digest

    @property
    def train_partition_digest(self):
        return self.manifest.train_digest

    @property
    def trained_through(self):
        return self.manifest.trained_through

    @property
    def config(self):
        return self.manifest.config

    @property
    def manifest_digest(self):
        return self.manifest.content_digest

    @property
    def model_status(self):
        return "OFFLINE_CANDIDATE"

    @property
    def content_digest(self):
        return canonical_digest({
            "manifest": self.manifest_digest, "run_id": self.run_id,
            "dataset_version": self.dataset_version, "pipeline_run_id": self.pipeline_run_id,
            "pipeline_result_digest": self.pipeline_result_digest,
            "pipeline_input_digest": self.pipeline_input_digest,
            "training_recorded_at": self.training_recorded_at,
            "evaluation_digests": self.evaluation_digests,
        })


def _bound_evaluation(batch, partition, policy, evaluation_as_of):
    checked = replace(batch)
    if checked.content_digest != batch.content_digest or checked.partition_digest != partition.content_digest or checked.role is not partition.role:
        raise ContractError("MODELING_HELDOUT_BINDING_MISMATCH", "Predictions must identify their actual held-out partition.")
    expected = tuple((sample.key, sample.target, sample.feature_decision_at, canonical_digest(sample))
                     for sample in partition.samples)
    observed = tuple((row.key, row.target, row.as_of, row.input_snapshot_id) for row in checked.rows)
    if expected != observed or any(sample.origin_partition is not partition.role for sample in partition.samples):
        raise ContractError("MODELING_HELDOUT_BINDING_MISMATCH", "Held-out keys, targets, clocks and snapshots must match exactly.")
    if any(sample.known_through > evaluation_as_of or sample.target_available_at > evaluation_as_of
           for sample in partition.samples):
        raise ContractError("FUTURE_EVALUATION_FORBIDDEN", "Every evaluated outcome must be available by the declared evaluation instant.")
    return evaluate_prediction_batch(checked, policy=policy, evaluation_as_of=evaluation_as_of)


@dataclass(frozen=True, slots=True)
class DailyModelingResult:
    request: DailyModelingRequest
    source_result_digest: str
    pipeline_run_id: str
    pipeline_input_digest: str | None
    dataset_id: str
    dataset_version: str
    panel_digest: str | None
    status: ModelingStatus
    error_codes: tuple[str, ...]
    labels: LabelSet | None = None
    features: FeatureSet | None = None
    dataset: TemporalDataset | None = None
    candidates: Mapping = field(default_factory=dict, repr=False)
    predictions: Mapping = field(default_factory=dict, repr=False)
    evaluations: Mapping = field(default_factory=dict)
    metadata: Mapping = field(default_factory=dict)
    class_counts: Mapping = field(default_factory=dict)
    content_digest: str = field(init=False)

    @training_validation_scope
    def __post_init__(self):
        if type(self.request) is not DailyModelingRequest or not isinstance(self.status, ModelingStatus):
            raise ContractError("INVALID_MODELING_RESULT", "A typed modeling request and execution status are required.")
        object.__setattr__(self, "request", replace(self.request))
        object.__setattr__(self, "error_codes", tuple(dict.fromkeys(self.error_codes)))
        for name in ("candidates", "predictions", "evaluations", "metadata", "class_counts"):
            if not isinstance(getattr(self, name), Mapping):
                raise ContractError("INVALID_MODELING_RESULT", "Model outputs must be explicit immutable mappings.")
            object.__setattr__(self, name, _freeze(getattr(self, name)))
        if self.status is ModelingStatus.SUCCEEDED:
            if (self.error_codes or self.labels is None or self.features is None or self.dataset is None
                    or not _digest(self.source_result_digest) or not _digest(self.panel_digest)
                    or not _digest(self.pipeline_input_digest)
                    or self.labels.panel_digest != self.panel_digest
                    or self.features.panel_digest != self.panel_digest
                    or self.features.config != self.request.feature_config
                    or dict(self.features.prediction_as_of or {}) != {
                        (symbol, day): instant for symbol, day, instant in self.request.context_cutoffs}
                    or self.dataset.split_config != self.request.split_config
                    or self.dataset.feature_digest != self.features.content_digest
                    or self.dataset.label_digest != self.labels.content_digest
                    or self.dataset.train.panel_digest != self.panel_digest
                    or self.dataset.train.dataset_id != self.dataset_id
                    or any(set(getattr(self, name)) != set(_MODEL_IDS)
                           for name in ("candidates", "predictions", "evaluations", "metadata"))):
                raise ContractError("INVALID_MODELING_RESULT", "Successful modeling needs complete shared-dataset and model evidence.")
            actual_counts = {role.value: {str(target): sum(sample.target == target for sample in part.samples)
                                        for target in (0, 1)}
                             for role, part in self.dataset.partitions.items()}
            if dict(self.class_counts) != actual_counts:
                raise ContractError("INVALID_MODELING_RESULT", "Class counts must reconcile the actual temporal partitions.")
            for model_id in _MODEL_IDS:
                candidate, meta = self.candidates[model_id], self.metadata[model_id]
                if type(candidate) is not OfflineCandidate or type(meta) is not DailyModelMetadata:
                    raise ContractError("INVALID_MODELING_RESULT", "Actual fitted candidates and checked metadata are required.")
                manifest = replace(candidate.manifest)
                if (manifest.content_digest != candidate.manifest.content_digest
                        or manifest.model_id != model_id or manifest.run_id != self.request.run_id
                        or manifest.train_digest != self.dataset.train.content_digest
                        or manifest.config != (self.request.gradient_boosting_config
                            if model_id == "asm_daily_gradient_boosting" else self.request.training_config)
                        or meta.manifest_digest != manifest.content_digest
                        or meta.dataset_id != self.dataset_id or meta.dataset_version != self.dataset_version
                        or meta.pipeline_result_digest != self.source_result_digest
                        or meta.pipeline_input_digest != self.pipeline_input_digest
                        or meta.pipeline_run_id != self.pipeline_run_id
                        or meta.training_recorded_at != self.request.training_recorded_at
                        or set(self.predictions[model_id]) != {role.value for role in _HELDOUT}
                        or set(self.evaluations[model_id]) != {role.value for role in _HELDOUT}):
                    raise ContractError("INVALID_MODELING_RESULT", "Candidate metadata must bind the same source version and Train partition.")
                for role in _HELDOUT:
                    batch, report = self.predictions[model_id][role.value], self.evaluations[model_id][role.value]
                    expected = _bound_evaluation(batch, self.dataset.partitions[role], self.request.evaluation_policy,
                                                 self.request.evaluation_as_of)
                    if (batch.manifest.content_digest != manifest.content_digest
                            or expected.content_digest != report.content_digest
                            or meta.evaluation_digests[role.value] != report.content_digest):
                        raise ContractError("INVALID_MODELING_RESULT", "Every metric must bind the exact fixed-policy prediction batch.")
        elif any((self.candidates, self.predictions, self.evaluations, self.metadata)):
            raise ContractError("INVALID_MODELING_RESULT", "Unsuccessful modeling cannot expose a fabricated partial model comparison.")
        object.__setattr__(self, "content_digest", canonical_digest({
            "request": self.request, "source_result_digest": self.source_result_digest,
            "pipeline_run_id": self.pipeline_run_id, "pipeline_input_digest": self.pipeline_input_digest,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version, "panel_digest": self.panel_digest,
            "status": self.status, "error_codes": self.error_codes,
            "labels": self.labels.content_digest if self.labels else None,
            "features": self.features.content_digest if self.features else None,
            "dataset": self.dataset.content_digest if self.dataset else None,
            "metadata": {key: value.content_digest for key, value in self.metadata.items()},
            "predictions": {key: {role: batch.content_digest for role, batch in value.items()}
                            for key, value in self.predictions.items()},
            "evaluations": {key: {role: report.content_digest for role, report in value.items()}
                            for key, value in self.evaluations.items()}, "class_counts": self.class_counts,
        }))

    @property
    def selected_model_id(self):
        return None

    @property
    def real_readiness_eligible(self):
        return False

    @property
    def summary(self):
        return MappingProxyType({
            "run_id": self.request.run_id, "status": self.status.value, "error_codes": self.error_codes,
            "dataset_id": self.dataset_id, "dataset_version": self.dataset_version,
            "source_result_digest": self.source_result_digest, "content_digest": self.content_digest,
            "model_ids": tuple(sorted(self.candidates)), "class_counts": self.class_counts,
            "evidence_class": "synthetic", "selected_model_id": None,
            "data_readiness": "NOT_READY", "selected_provider_id": None,
            "real_readiness_eligible": False, "real_dataset_acceptance": "NOT_VERIFIABLE",
            "production_runtime": "BLOCKED",
        })


class DailyModelingWorkflow:
    """Same actual dataset for mandatory-four and supplemental GB, no selection."""

    def __init__(self):
        self._runs = {}

    @property
    def history(self):
        return tuple(self._runs.values())

    def execute(self, source: DailyPipelineResult, request: DailyModelingRequest):
        if type(source) is not DailyPipelineResult:
            raise ContractError("INVALID_MODELING_SOURCE", "A typed Phase 2 pipeline result is required.")
        if type(request) is not DailyModelingRequest:
            raise ContractError("INVALID_MODELING_REQUEST", "An explicit Daily modeling request is required.")
        request = replace(request)
        if request.run_id in self._runs:
            raise ContractError("DUPLICATE_MODELING_RUN", "A recorded modeling run cannot be overwritten.")
        labels = features = dataset = None
        candidates, predictions, evaluations, metadata, counts = {}, {}, {}, {}, {}

        def finish(status, codes):
            result = DailyModelingResult(
                request=request, source_result_digest=source.content_digest,
                pipeline_run_id=source.request.run_id, pipeline_input_digest=source.input_digest,
                dataset_id=source.request.dataset_id,
                dataset_version=source.request.dataset_version,
                panel_digest=source.panel.content_digest if source.panel else None,
                status=status, error_codes=tuple(codes), labels=labels, features=features, dataset=dataset,
                candidates=candidates if status is ModelingStatus.SUCCEEDED else {},
                predictions=predictions if status is ModelingStatus.SUCCEEDED else {},
                evaluations=evaluations if status is ModelingStatus.SUCCEEDED else {},
                metadata=metadata if status is ModelingStatus.SUCCEEDED else {}, class_counts=counts,
            )
            self._runs[request.run_id] = result
            return result

        try:
            checked = replace(source)
            if checked.content_digest != source.content_digest:
                return finish(ModelingStatus.BLOCKED, ("PIPELINE_BINDING_MISMATCH",))
            if checked.status is not PipelineStatus.SUCCEEDED or checked.panel is None:
                return finish(ModelingStatus.BLOCKED, ("PIPELINE_NOT_SUCCESSFUL",))
            panel = checked.panel
            if panel.evidence_class is not EvidenceClass.SYNTHETIC:
                return finish(ModelingStatus.BLOCKED, ("REAL_DATA_EXECUTION_BLOCKED",))
            labels = generate_daily_labels(panel)
            cutoffs = {(symbol, day): instant for symbol, day, instant in request.context_cutoffs}
            features = build_daily_features(panel, config=request.feature_config,
                                            prediction_as_of=cutoffs if cutoffs else None)
            dataset = build_temporal_dataset(panel, features, request.split_config)
            counts = {role.value: {str(target): sum(sample.target == target for sample in part.samples)
                                  for target in (0, 1)} for role, part in dataset.partitions.items()}
            if set(sample.target for sample in dataset.train.samples) != {0, 1}:
                raise ContractError("TRAIN_REQUIRES_TWO_CLASSES", "Eligible Train must include both binary outcomes.")
            if any(all(sample.values[index] is None for sample in dataset.train.samples)
                   for index in range(len(dataset.train.feature_names))):
                raise ContractError("ALL_MISSING_TRAIN_FEATURE", "Every training feature needs an observed value.")
            if request.training_config.knn_neighbors > len(dataset.train.samples):
                raise ContractError("INSUFFICIENT_KNN_TRAINING_ROWS", "Neighbor count exceeds eligible Train rows.")
            if any(sample.known_through > request.training_recorded_at for sample in dataset.train.samples):
                return finish(ModelingStatus.BLOCKED, ("TRAINING_CLOCK_BEFORE_EVIDENCE",))
            if any(sample.known_through > request.evaluation_as_of or sample.target_available_at > request.evaluation_as_of
                   for role in _HELDOUT for sample in dataset.partitions[role].samples):
                return finish(ModelingStatus.BLOCKED, ("FUTURE_EVALUATION_FORBIDDEN",))
            required = fit_asm_candidates(dataset.train, run_id=request.run_id, config=request.training_config)
            candidates = {candidate.manifest.model_id: candidate for candidate in required.values()}
            supplemental = fit_gradient_boosting_candidate(dataset.train, run_id=request.run_id,
                                                           config=request.gradient_boosting_config)
            candidates[supplemental.manifest.model_id] = supplemental
            for model_id, candidate in candidates.items():
                predictions[model_id], evaluations[model_id] = {}, {}
                for role in _HELDOUT:
                    part = dataset.partitions[role]
                    batch = candidate.predict(part)
                    predictions[model_id][role.value] = batch
                    evaluations[model_id][role.value] = _bound_evaluation(
                        batch, part, request.evaluation_policy, request.evaluation_as_of,
                    )
                metadata[model_id] = DailyModelMetadata(
                    candidate.manifest, request.run_id, source.request.dataset_version,
                    source.request.run_id, source.content_digest, source.input_digest,
                    request.training_recorded_at,
                    {role: report.content_digest for role, report in evaluations[model_id].items()},
                )
        except ContractError as error:
            code = error.code if isinstance(error.code, str) and fullmatch(r"[A-Z][A-Z0-9_]{0,95}", error.code) else "MODELING_EXECUTION_FAILED"
            if code in _INSUFFICIENT:
                return finish(ModelingStatus.BLOCKED, ("INSUFFICIENT_DATA", code))
            return finish(ModelingStatus.BLOCKED, (code,))
        except (ValueError, TypeError, OverflowError, RuntimeError):
            return finish(ModelingStatus.FAILED, ("MODELING_EXECUTION_FAILED",))
        return finish(ModelingStatus.SUCCEEDED, ())


__all__ = ["ModelingStatus", "DailyModelingRequest", "DailyModelMetadata", "DailyModelingResult", "DailyModelingWorkflow"]
