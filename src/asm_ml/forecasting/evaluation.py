"""Pure binary classification metrics on caller-supplied offline observations.

The threshold is an explicit caller policy, never selected or tuned here.
Predictions use ``probability >= threshold``. Precision, positive-class recall
and F1 remain ``None`` when their denominator is zero. Balanced accuracy and
ROC-AUC are undefined when only one true class is present; they remain ``None`` with
an explicit reason. AUC gives half credit to tied positive/negative scores.

These metrics provide no dataset acceptance, market-performance evidence or
model approval. This module performs no I/O and imports no ML framework.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from math import fsum, isfinite
from types import MappingProxyType
from collections.abc import Mapping

from asm_ml.core.errors import ContractError
from asm_ml.data.lineage import SourceLineageCatalog
from asm_ml.data.readiness.evidence import canonical_digest


def _utc(value, code="INVALID_EVALUATION_CLOCK"):
    try:
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError
        return value.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        raise ContractError(code, "An explicit aware evaluation instant is required.") from None


@dataclass(frozen=True, slots=True)
class EvaluationPolicy:
    policy_id: str = "asm-daily-evaluation"
    version: str = "1.0.0"
    threshold: float = 0.5
    calibration_bins: int = 10
    pr_auc_method: str = "average_precision_stepwise_ties_grouped"

    def __post_init__(self):
        if (not isinstance(self.policy_id, str) or not self.policy_id.strip() or len(self.policy_id) > 128
                or self.version != "1.0.0" or type(self.calibration_bins) is not int
                or not 1 <= self.calibration_bins <= 100
                or self.pr_auc_method != "average_precision_stepwise_ties_grouped"):
            raise ContractError("INVALID_EVALUATION_POLICY", "A bounded versioned fixed evaluation policy is required.")
        object.__setattr__(self, "threshold", _threshold(self.threshold))

    @property
    def content_digest(self):
        return canonical_digest(self)


@dataclass(frozen=True, slots=True)
class EvaluationWindow:
    """Explicit half-open decision-time window; no calendar is inferred."""
    window_id: str
    start_at: datetime
    end_at: datetime

    def __post_init__(self):
        if not isinstance(self.window_id, str) or not self.window_id.strip() or len(self.window_id) > 128:
            raise ContractError("INVALID_EVALUATION_WINDOW", "A bounded explicit window identity is required.")
        for name in ("start_at", "end_at"):
            object.__setattr__(self, name, _utc(getattr(self, name), "INVALID_EVALUATION_WINDOW"))
        if self.start_at >= self.end_at:
            raise ContractError("INVALID_EVALUATION_WINDOW", "Evaluation windows must have positive duration.")


@dataclass(frozen=True, slots=True)
class PointInTimeRegime:
    """Caller-supplied assertion, not an inferred or externally verified regime."""
    symbol: str
    trading_date: date
    regime: str
    available_at: datetime
    provenance_ref: str

    def __post_init__(self):
        from asm_ml.data.validation.strict_daily import _APPROVED_STOCKS, _known
        if (self.symbol not in _APPROVED_STOCKS or type(self.trading_date) is not date
                or any(not _known(value) or len(value) > 128
                       for value in (self.regime, self.provenance_ref))):
            raise ContractError("INVALID_EVALUATION_REGIME", "An explicit stock/session regime with caller provenance is required.")
        object.__setattr__(self, "available_at", _utc(self.available_at, "INVALID_EVALUATION_REGIME"))

    @property
    def key(self):
        return self.symbol, self.trading_date


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_probability: float | None
    positive_rate: float | None

    def __post_init__(self):
        if (not _unit_float(self.lower) or not _unit_float(self.upper) or self.lower >= self.upper
                or type(self.count) is not int or self.count < 0
                or (self.count == 0 and (self.mean_probability is not None or self.positive_rate is not None))
                or (self.count > 0 and (not _unit_float(self.mean_probability) or not _unit_float(self.positive_rate)
                                       or not self.lower <= self.mean_probability <= self.upper))):
            raise ContractError("INVALID_CALIBRATION_BIN", "Observed bins need bounded means; empty bins remain undefined.")

    @property
    def undefined_reason(self):
        return "NO_OBSERVATIONS" if self.count == 0 else None


def _threshold(value: object) -> float:
    try:
        result = float(value) if type(value) in (int, float) else None
    except (ValueError, TypeError, OverflowError):
        result = None
    if result is None or not isfinite(result) or not 0 < result < 1:
        raise ContractError("INVALID_EVALUATION_THRESHOLD", "An explicit finite threshold strictly between zero and one is required.",
                            field="threshold")
    return result


def _unit_float(value: object) -> bool:
    return type(value) is float and isfinite(value) and 0 <= value <= 1


@dataclass(frozen=True, slots=True)
class BinaryMetrics:
    """Immutable confusion counts and probability metrics with derived ratios.

    Confusion rows are true classes and columns are predicted classes, ordered
    as ``((true_negative, false_positive), (false_negative, true_positive))``.
    Accuracy and positive-class ratios derive from these counts so they cannot
    disagree with a separately supplied field.
    """

    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    threshold: float
    brier_score: float
    roc_auc: float | None
    # Extra diagnostics are excluded from equality to preserve the established
    # four-argument metrics constructor and its equality semantics.
    pr_auc: float | None = field(default=None, compare=False)
    calibration: tuple[CalibrationBin, ...] = field(default=(), compare=False)
    expected_calibration_error: float | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        matrix = self.confusion_matrix
        if (not isinstance(matrix, (tuple, list)) or len(matrix) != 2
                or any(not isinstance(row, (tuple, list)) or len(row) != 2 for row in matrix)
                or any(type(count) is not int or count < 0 for row in matrix for count in row)
                or sum(count for row in matrix for count in row) == 0):
            raise ContractError("INVALID_BINARY_METRICS", "A nonempty binary confusion matrix of nonnegative plain integer counts is required.")
        object.__setattr__(self, "confusion_matrix", tuple(tuple(row) for row in matrix))
        object.__setattr__(self, "threshold", _threshold(self.threshold))
        if not _unit_float(self.brier_score):
            raise ContractError("INVALID_BINARY_METRICS", "Brier score must be a finite float between zero and one.", field="brier_score")
        has_both_classes = all(sum(row) > 0 for row in self.confusion_matrix)
        if ((has_both_classes and not _unit_float(self.roc_auc))
                or (not has_both_classes and self.roc_auc is not None)):
            raise ContractError("INVALID_BINARY_METRICS", "ROC-AUC must be finite for two true classes and undefined for a single class.",
                                field="roc_auc")
        if (self.pr_auc is not None and (not _unit_float(self.pr_auc) or sum(self.confusion_matrix[1]) == 0)
                or not isinstance(self.calibration, (tuple, list))
                or any(type(item) is not CalibrationBin for item in self.calibration)):
            raise ContractError("INVALID_BINARY_METRICS", "Probability diagnostics must preserve definedness and typed bins.")
        bins = tuple(replace(item) for item in self.calibration)
        if bins:
            if (bins[0].lower != 0.0 or bins[-1].upper != 1.0
                    or any(left.upper != right.lower for left, right in zip(bins, bins[1:]))
                    or sum(item.count for item in bins) != self.sample_count
                    or not _unit_float(self.expected_calibration_error)
                    or abs(self.expected_calibration_error - fsum(
                        item.count / self.sample_count * abs(item.mean_probability - item.positive_rate)
                        for item in bins if item.count)) > 1e-12):
                raise ContractError("INVALID_BINARY_METRICS", "Reliability bins and weighted calibration error must reconcile.")
        elif self.expected_calibration_error is not None:
            raise ContractError("INVALID_BINARY_METRICS", "Calibration error requires explicit reliability bins.")
        object.__setattr__(self, "calibration", bins)

    @property
    def sample_count(self) -> int:
        return sum(count for row in self.confusion_matrix for count in row)

    @property
    def accuracy(self) -> float:
        return (self.confusion_matrix[0][0] + self.confusion_matrix[1][1]) / self.sample_count

    @property
    def precision(self) -> float | None:
        false_positive, true_positive = self.confusion_matrix[0][1], self.confusion_matrix[1][1]
        denominator = true_positive + false_positive
        return true_positive / denominator if denominator else None

    @property
    def recall(self) -> float | None:
        false_negative, true_positive = self.confusion_matrix[1]
        denominator = true_positive + false_negative
        return true_positive / denominator if denominator else None

    @property
    def f1(self) -> float | None:
        false_positive = self.confusion_matrix[0][1]
        false_negative, true_positive = self.confusion_matrix[1]
        denominator = 2 * true_positive + false_positive + false_negative
        return 2 * true_positive / denominator if denominator else None

    @property
    def balanced_accuracy(self) -> float | None:
        negatives, positives = (sum(row) for row in self.confusion_matrix)
        if not negatives or not positives:
            return None
        return (self.confusion_matrix[0][0] / negatives + self.confusion_matrix[1][1] / positives) / 2

    @property
    def balanced_accuracy_reason(self) -> str | None:
        return "SINGLE_TRUE_CLASS" if self.balanced_accuracy is None else None

    @property
    def roc_auc_reason(self) -> str | None:
        return "SINGLE_TRUE_CLASS" if self.roc_auc is None else None

    @property
    def class_distribution(self):
        return MappingProxyType({"0": sum(self.confusion_matrix[0]), "1": sum(self.confusion_matrix[1])})

    @property
    def precision_reason(self):
        return "NO_PREDICTED_POSITIVES" if self.precision is None else None

    @property
    def recall_reason(self):
        return "NO_POSITIVE_CLASS" if self.recall is None else None

    @property
    def f1_reason(self):
        return "NO_POSITIVE_CLASS_OR_PREDICTIONS" if self.f1 is None else None

    @property
    def pr_auc_reason(self):
        return "NO_POSITIVE_CLASS" if not sum(self.confusion_matrix[1]) else ("NOT_COMPUTED" if self.pr_auc is None else None)


def _auc(targets: tuple[int, ...], scores: tuple[float, ...]) -> float | None:
    positives = sum(targets)
    negatives = len(targets) - positives
    if not positives or not negatives:
        return None
    ranked = sorted(zip(scores, targets))
    index, prior_negatives, twice_concordant = 0, 0, 0
    while index < len(ranked):
        score = ranked[index][0]
        group_positives, group_negatives = 0, 0
        while index < len(ranked) and ranked[index][0] == score:
            if ranked[index][1]:
                group_positives += 1
            else:
                group_negatives += 1
            index += 1
        twice_concordant += group_positives * (2 * prior_negatives + group_negatives)
        prior_negatives += group_negatives
    return twice_concordant / (2 * positives * negatives)


def evaluate_binary(y_true: Sequence[int], probabilities: Sequence[float], *, threshold: float = 0.5,
                    calibration_bins: int = 10) -> BinaryMetrics:
    """Evaluate aligned binary targets/scores, without choosing a threshold.

    Explicit finite sequences are required; generators, paths and text are
    rejected. Targets are plain integers 0/1; probabilities are plain finite
    floats in [0, 1]. Inputs are copied and never mutated.
    """
    cutoff = _threshold(threshold)
    if type(calibration_bins) is not int or not 1 <= calibration_bins <= 100:
        raise ContractError("INVALID_EVALUATION_POLICY", "A bounded plain integer reliability-bin count is required.")
    if (not isinstance(y_true, Sequence) or isinstance(y_true, (str, bytes, bytearray))
            or not isinstance(probabilities, Sequence) or isinstance(probabilities, (str, bytes, bytearray))
            or not y_true or len(y_true) != len(probabilities)):
        raise ContractError("INVALID_EVALUATION_INPUT", "Nonempty aligned explicit target and probability sequences are required.")
    targets, scores = tuple(y_true), tuple(probabilities)
    if any(type(target) is not int or target not in (0, 1) for target in targets):
        raise ContractError("INVALID_EVALUATION_TARGET", "Evaluation targets must be plain integers zero or one.", field="y_true")
    if any(not _unit_float(score) for score in scores):
        raise ContractError("INVALID_EVALUATION_PROBABILITY", "Evaluation probabilities must be finite floats between zero and one.",
                            field="probabilities")
    matrix = [[0, 0], [0, 0]]
    for target, score in zip(targets, scores):
        matrix[target][int(score >= cutoff)] += 1
    brier = fsum((score - target) ** 2 for target, score in zip(targets, scores)) / len(targets)
    # Average precision: group tied scores; sum delta recall * precision after
    # each descending score group. This is stepwise AP, not trapezoidal PR area.
    positive_count = sum(targets)
    ranked, true_positive, seen, precision_terms = sorted(zip(scores, targets), reverse=True), 0, 0, []
    index = 0
    while index < len(ranked):
        score, group_positive = ranked[index][0], 0
        while index < len(ranked) and ranked[index][0] == score:
            group_positive += ranked[index][1]
            index += 1
        true_positive += group_positive
        seen = index
        if positive_count:
            precision_terms.append(group_positive / positive_count * true_positive / seen)
    average_precision = fsum(precision_terms)
    bins = []
    for index in range(calibration_bins):
        members = tuple((target, score) for target, score in zip(targets, scores)
                        if min(int(score * calibration_bins), calibration_bins - 1) == index)
        bins.append(CalibrationBin(float(index / calibration_bins), float((index + 1) / calibration_bins), len(members),
                                   fsum(score for _, score in members) / len(members) if members else None,
                                   sum(target for target, _ in members) / len(members) if members else None))
    ece = fsum(item.count / len(targets) * abs(item.mean_probability - item.positive_rate) for item in bins if item.count)
    return BinaryMetrics(tuple(tuple(row) for row in matrix), cutoff, brier, _auc(targets, scores),
                         average_precision if positive_count else None, tuple(bins), ece)


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Metrics bound to one exact candidate and held-out prediction batch."""

    prediction_digest: str
    model_manifest_digest: str
    partition_role: str
    overall: BinaryMetrics
    by_symbol: Mapping[str, BinaryMetrics]
    partition_digest: str | None = None
    dataset_id: str | None = None
    panel_digest: str | None = None
    schema_digest: str | None = None
    feature_version: str | None = None
    training_lineage: SourceLineageCatalog | None = None
    evaluation_lineage: SourceLineageCatalog | None = None
    policy: EvaluationPolicy | None = None
    evaluation_as_of: datetime | None = None
    heldout_digest: str | None = None
    by_window: Mapping[str, BinaryMetrics | None] = field(default_factory=dict)
    window_undefined_reasons: Mapping[str, str] = field(default_factory=dict)
    by_regime: Mapping[str, BinaryMetrics] = field(default_factory=dict)
    regime_unassigned_count: int | None = None
    windows: tuple[EvaluationWindow, ...] = ()
    regimes: tuple[PointInTimeRegime, ...] = ()

    def __post_init__(self):
        from .training import _checked_lineage, _digest

        references = (self.partition_digest, self.panel_digest, self.schema_digest)
        if (any(value is not None and not _digest(value) for value in references)
                or any(value is not None and (not isinstance(value, str) or not value.strip())
                       for value in (self.dataset_id, self.feature_version))):
            raise ContractError("INVALID_EVALUATION_LINEAGE", "Evaluation references must identify explicit datasets and schema digests.")
        object.__setattr__(self, "training_lineage", _checked_lineage(self.training_lineage))
        object.__setattr__(self, "evaluation_lineage", _checked_lineage(self.evaluation_lineage))
        if (type(self.overall) is not BinaryMetrics or not isinstance(self.by_symbol, Mapping)
                or not self.by_symbol or any(type(value) is not BinaryMetrics for value in self.by_symbol.values())):
            raise ContractError("INVALID_EVALUATION_REPORT", "Overall and per-symbol evaluation counts must reconcile.")
        # Frozen dataclasses still need recursive validation at trust boundaries.
        object.__setattr__(self, "overall", replace(self.overall))
        object.__setattr__(self, "by_symbol", {key: replace(value) for key, value in self.by_symbol.items()})
        if sum(value.sample_count for value in self.by_symbol.values()) != self.overall.sample_count:
            raise ContractError("INVALID_EVALUATION_REPORT", "Overall and per-symbol evaluation counts must reconcile.")
        object.__setattr__(self, "by_symbol", MappingProxyType(dict(sorted(self.by_symbol.items()))))
        if self.policy is not None and (not isinstance(self.policy, EvaluationPolicy)
                                       or self.overall.threshold != self.policy.threshold
                                       or any(value.threshold != self.policy.threshold for value in self.by_symbol.values())):
            raise ContractError("INVALID_EVALUATION_POLICY", "Evaluation metrics must use the declared fixed policy.")
        if self.evaluation_as_of is not None:
            object.__setattr__(self, "evaluation_as_of", _utc(self.evaluation_as_of))
        if self.heldout_digest is not None and not _digest(self.heldout_digest):
            raise ContractError("INVALID_EVALUATION_LINEAGE", "An exact held-out observation digest is required.")
        for name in ("by_window", "by_regime", "window_undefined_reasons"):
            if not isinstance(getattr(self, name), Mapping):
                raise ContractError("INVALID_EVALUATION_REPORT", "Evaluation slices must be explicit bounded mappings.")
            object.__setattr__(self, name, MappingProxyType(dict(sorted(getattr(self, name).items()))))
        if (not isinstance(self.windows, (tuple, list)) or any(not isinstance(item, EvaluationWindow) for item in self.windows)
                or not isinstance(self.regimes, (tuple, list)) or any(not isinstance(item, PointInTimeRegime) for item in self.regimes)
                or any(value is not None and not isinstance(value, BinaryMetrics) for value in self.by_window.values())
                or any(not isinstance(value, BinaryMetrics) for value in self.by_regime.values())
                or set(self.by_window) != {item.window_id for item in self.windows}
                or self.window_undefined_reasons != {key: "NO_OBSERVATIONS" for key, value in self.by_window.items() if value is None}
                or (self.by_window and sum(value.sample_count for value in self.by_window.values() if value) != self.overall.sample_count)
                or (self.regime_unassigned_count is not None and (
                    type(self.regime_unassigned_count) is not int or self.regime_unassigned_count < 0
                    or sum(value.sample_count for value in self.by_regime.values()) + self.regime_unassigned_count != self.overall.sample_count))):
            raise ContractError("INVALID_EVALUATION_REPORT", "Temporal and regime slice counts and missing reasons must reconcile.")
        object.__setattr__(self, "windows", tuple(self.windows))
        object.__setattr__(self, "regimes", tuple(self.regimes))

    @property
    def real_readiness_eligible(self):
        return False

    @property
    def evidence_class(self):
        return "synthetic"

    @property
    def content_digest(self):
        return canonical_digest(self)


def _heldout_digest(rows):
    return canonical_digest(tuple((row.key, row.target, row.as_of, row.input_snapshot_id) for row in rows))


def _evaluate_bound_batch(batch, *, policy=None, windows=(), regimes=(), evaluation_as_of=None):
    policy = EvaluationPolicy() if policy is None else policy
    if not isinstance(policy, EvaluationPolicy):
        raise ContractError("INVALID_EVALUATION_POLICY", "An explicit typed evaluation policy is required.")
    policy = replace(policy)  # Recheck frozen evidence at the execution boundary.
    if (not isinstance(windows, (tuple, list)) or len(windows) > 1000
            or any(not isinstance(item, EvaluationWindow) for item in windows)
            or len({item.window_id for item in windows}) != len(windows)):
        raise ContractError("INVALID_EVALUATION_WINDOW", "Explicit uniquely named disjoint windows are required.")
    windows = tuple(sorted((replace(item) for item in windows), key=lambda item: item.start_at))
    if any(left.end_at > right.start_at for left, right in zip(windows, windows[1:])):
        raise ContractError("INVALID_EVALUATION_WINDOW", "Temporal evaluation windows cannot overlap.")
    if (not isinstance(regimes, (tuple, list)) or len(regimes) > len(batch.rows)
            or any(not isinstance(item, PointInTimeRegime) for item in regimes)
            or len({item.key for item in regimes}) != len(regimes)):
        raise ContractError("INVALID_EVALUATION_REGIME", "Each supplied point-in-time regime must identify one observation.")
    regimes = tuple(replace(item) for item in regimes)
    regime_map, row_map = {item.key: item for item in regimes}, {row.key: row for row in batch.rows}
    if not set(regime_map).issubset(row_map):
        raise ContractError("INVALID_EVALUATION_REGIME", "Regime observations must belong to this held-out sample.")
    if any(item.available_at > row_map[key].as_of for key, item in regime_map.items()):
        raise ContractError("REGIME_FUTURE_LEAKAGE", "Regime assignments must have been available at their prediction decision.")
    if evaluation_as_of is not None:
        evaluation_as_of = _utc(evaluation_as_of)
        if any(row.as_of > evaluation_as_of for row in batch.rows):
            raise ContractError("FUTURE_EVALUATION_FORBIDDEN", "Predictions cannot postdate the explicit evaluation instant.")
    metrics = lambda rows: evaluate_binary(tuple(row.target for row in rows), tuple(row.probability_up for row in rows),
                                           threshold=policy.threshold, calibration_bins=policy.calibration_bins)
    by_window = {}
    for window in windows:
        rows = tuple(row for row in batch.rows if window.start_at <= row.as_of < window.end_at)
        by_window[window.window_id] = metrics(rows) if rows else None
    if windows and sum(value.sample_count for value in by_window.values() if value) != len(batch.rows):
        raise ContractError("EVALUATION_WINDOW_COVERAGE_REQUIRED", "Declared temporal windows must cover every held-out prediction exactly once.")
    by_regime = {name: metrics(tuple(row for row in batch.rows if row.key in regime_map and regime_map[row.key].regime == name))
                 for name in sorted({item.regime for item in regimes})}
    return EvaluationReport(batch.content_digest, batch.manifest.content_digest, batch.role.value,
                            metrics(batch.rows), {symbol: metrics(tuple(row for row in batch.rows if row.symbol == symbol))
                                                 for symbol in sorted({row.symbol for row in batch.rows})},
                            partition_digest=batch.partition_digest, dataset_id=batch.manifest.dataset_id,
                            panel_digest=batch.manifest.panel_digest, schema_digest=batch.manifest.schema_digest,
                            feature_version=batch.manifest.feature_version,
                            training_lineage=batch.manifest.lineage, evaluation_lineage=batch.lineage,
                            policy=policy, evaluation_as_of=evaluation_as_of, heldout_digest=_heldout_digest(batch.rows),
                            by_window=by_window, window_undefined_reasons={key: "NO_OBSERVATIONS" for key, value in by_window.items() if value is None},
                            by_regime=by_regime, regime_unassigned_count=len(batch.rows) - len(regime_map),
                            windows=windows, regimes=tuple(sorted(regimes, key=lambda item: item.key)))


def evaluate_prediction_batch(batch, *, policy=None, windows=(), regimes=(), evaluation_as_of=None) -> EvaluationReport:
    """Report fixed 0.5 decisions, including synthetic held-out Test, without tuning."""
    from .training import PredictionBatch

    if not isinstance(batch, PredictionBatch):
        raise ContractError("INVALID_EVALUATION_INPUT", "An explicit bound PredictionBatch is required.")
    return _evaluate_bound_batch(batch, policy=policy, windows=windows, regimes=regimes, evaluation_as_of=evaluation_as_of)


__all__ = ["BinaryMetrics", "CalibrationBin", "EvaluationPolicy", "EvaluationWindow", "PointInTimeRegime",
           "EvaluationReport", "evaluate_binary", "evaluate_prediction_batch"]
