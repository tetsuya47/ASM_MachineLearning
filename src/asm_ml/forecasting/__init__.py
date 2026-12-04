"""Offline Daily forecasting contracts; importing performs no I/O."""

from .labels import LabelRow, LabelSet, generate_daily_labels
from .datasets import (
    DatasetPartition, Partition, Sample, TemporalDataset, TemporalSplitConfig,
    build_temporal_dataset, feature_schema_digest,
)
from .evaluation import (BinaryMetrics, CalibrationBin, EvaluationPolicy, EvaluationWindow, PointInTimeRegime,
                         EvaluationReport, evaluate_binary, evaluate_prediction_batch)
from .training import (
    ModelKind, TrainingConfig, ModelManifest, PredictionRow, PredictionBatch,
    OfflineCandidate, fit_daily_candidate, fit_asm_candidates,
)
from .oof import WalkForwardConfig, OOFRow, OOFFold, OOFSet, generate_daily_oof
from .stacking import MetaManifest, MetaPredictionBatch, fit_meta_candidate, evaluate_meta_prediction_batch
from .comparison import ModelComparisonReport, compare_model_batches

__all__ = [
    "LabelRow", "LabelSet", "generate_daily_labels", "Partition", "Sample",
    "DatasetPartition", "TemporalSplitConfig", "TemporalDataset",
    "build_temporal_dataset", "feature_schema_digest",
    "BinaryMetrics", "EvaluationReport", "evaluate_binary", "evaluate_prediction_batch",
    "CalibrationBin", "EvaluationPolicy", "EvaluationWindow", "PointInTimeRegime", "ModelComparisonReport", "compare_model_batches",
    "ModelKind", "TrainingConfig", "ModelManifest", "PredictionRow", "PredictionBatch",
    "OfflineCandidate", "fit_daily_candidate", "fit_asm_candidates",
    "WalkForwardConfig", "OOFRow", "OOFFold", "OOFSet", "generate_daily_oof",
    "MetaManifest", "MetaPredictionBatch", "fit_meta_candidate", "evaluate_meta_prediction_batch",
]
