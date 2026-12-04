"""Hand-calculated classification metrics on synthetic scores only."""

from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from math import nextafter

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.forecasting.evaluation import BinaryMetrics, evaluate_binary


def test_known_binary_metrics_and_confusion_orientation():
    result = evaluate_binary((0, 0, 1, 1), (0.1, 0.6, 0.8, 0.4))
    assert result.sample_count == 4
    assert result.threshold == 0.5
    assert result.confusion_matrix == ((1, 1), (1, 1))
    assert result.accuracy == result.precision == result.recall == result.f1 == result.balanced_accuracy == 0.5
    assert result.brier_score == pytest.approx(0.1925)
    assert result.roc_auc == 0.75
    assert result.roc_auc_reason is result.balanced_accuracy_reason is None


def test_asymmetric_counts_positive_class_ratios_and_tied_auc():
    result = evaluate_binary((0, 0, 0, 1, 1), (0.1, 0.2, 0.8, 0.8, 0.9))
    assert result.confusion_matrix == ((2, 1), (0, 2))
    assert result.accuracy == 0.8
    assert result.precision == pytest.approx(2 / 3)
    assert result.recall == 1.0
    assert result.f1 == 0.8
    assert result.balanced_accuracy == pytest.approx(5 / 6)
    assert result.brier_score == pytest.approx(0.148)
    assert result.roc_auc == pytest.approx(11 / 12)


@pytest.mark.parametrize("targets,scores,expected", [
    ((0, 1), (0.0, 1.0), 1.0),
    ((0, 1), (1.0, 0.0), 0.0),
    ((0, 1), (0.5, 0.5), 0.5),
    ((0, 1, 0, 1), (0.2, 0.2, 0.8, 0.8), 0.5),
    ((0, 0, 1, 1), (0.1, 0.1, 0.9, 0.1), 0.75),
])
def test_auc_pairwise_order_and_half_credit_for_ties(targets, scores, expected):
    assert evaluate_binary(targets, scores).roc_auc == expected


def test_explicit_threshold_boundary_and_probability_endpoints():
    result = evaluate_binary((0, 0, 1, 1), (0.0, nextafter(0.7, 0.0), 0.7, 1.0), threshold=0.7)
    assert result.confusion_matrix == ((2, 0), (0, 2))
    assert result.accuracy == result.precision == result.recall == result.f1 == 1.0


def test_probability_metrics_ignore_threshold_and_input_order():
    targets, scores = (0, 0, 1, 1), (0.1, 0.6, 0.8, 0.4)
    low, high = evaluate_binary(targets, scores, threshold=0.3), evaluate_binary(targets, scores, threshold=0.7)
    assert low.confusion_matrix != high.confusion_matrix
    assert low.roc_auc == high.roc_auc == 0.75
    assert low.brier_score == high.brier_score
    assert evaluate_binary(tuple(reversed(targets)), tuple(reversed(scores)), threshold=0.3) == low


@pytest.mark.parametrize("targets,scores,confusion,precision,recall,f1", [
    ((0, 0), (0.1, 0.2), ((2, 0), (0, 0)), None, None, None),
    ((0, 0), (0.8, 0.9), ((0, 2), (0, 0)), 0.0, None, 0.0),
    ((1, 1), (0.8, 0.9), ((0, 0), (0, 2)), 1.0, 1.0, 1.0),
    ((1, 1), (0.1, 0.2), ((0, 0), (2, 0)), None, 0.0, 0.0),
])
def test_single_class_reports_undefined_auc_and_balanced_accuracy(targets, scores, confusion, precision, recall, f1):
    result = evaluate_binary(targets, scores)
    assert result.confusion_matrix == confusion
    assert (result.precision, result.recall, result.f1) == (precision, recall, f1)
    assert result.roc_auc is result.balanced_accuracy is None
    assert result.roc_auc_reason == result.balanced_accuracy_reason == "SINGLE_TRUE_CLASS"


def test_no_predicted_positive_preserves_undefined_precision_and_valid_zero_recall_f1():
    result = evaluate_binary((0, 1), (0.1, 0.2))
    assert result.precision is None and result.precision_reason == "NO_PREDICTED_POSITIVES"
    assert result.recall == result.f1 == 0.0
    assert result.recall_reason is result.f1_reason is None
    assert result.balanced_accuracy == 0.5
    assert result.roc_auc == 1.0


def test_metric_input_sequences_are_detached_and_outputs_are_immutable():
    targets, scores = [0, 1], [0.0, 1.0]
    result = evaluate_binary(targets, scores)
    targets.clear(); scores.clear()
    assert result.confusion_matrix == ((1, 0), (0, 1))
    assert result.brier_score == 0.0
    with pytest.raises(FrozenInstanceError):
        result.threshold = 0.6
    with pytest.raises(TypeError):
        result.confusion_matrix[0][0] = 0
    supplied = [[1, 0], [0, 1]]
    copied = BinaryMetrics(supplied, 0.5, 0.0, 1.0)
    supplied[0][0] = 999
    assert copied == result


@pytest.mark.parametrize("targets,scores", [
    ((), ()), ((0,), ()), ((0, 1), (0.5,)),
    (None, (0.5,)), ((0,), None), ("0", (0.5,)), ((0,), "0.5"),
    ({0: 0}, (0.5,)), (iter((0,)), (0.5,)), ((0,), iter((0.5,))),
])
def test_invalid_or_unaligned_sequences_have_stable_errors(targets, scores):
    with pytest.raises(ContractError) as error:
        evaluate_binary(targets, scores)
    assert error.value.code == "INVALID_EVALUATION_INPUT"


@pytest.mark.parametrize("target", (True, False, 1.0, "1", -1, 2, None, Decimal(1)))
def test_targets_are_strict_binary_plain_integers(target):
    with pytest.raises(ContractError) as error:
        evaluate_binary((target,), (0.5,))
    assert error.value.code == "INVALID_EVALUATION_TARGET"
    assert error.value.field == "y_true"


@pytest.mark.parametrize("score", (True, False, 0, 1, "0.5", None, Decimal("0.5"),
                                   -0.00001, 1.00001, float("nan"), float("inf"), float("-inf"),
                                   pytest.param(10 ** 10000, id="enormous-integer")))
def test_probability_contract_rejects_invalid_numeric_values(score):
    with pytest.raises(ContractError) as error:
        evaluate_binary((0,), (score,))
    assert error.value.code == "INVALID_EVALUATION_PROBABILITY"
    assert error.value.field == "probabilities"


@pytest.mark.parametrize("threshold", (True, False, 0, 1, -0.1, 1.1, "0.5", None, Decimal("0.5"),
                                       float("nan"), float("inf"), float("-inf"),
                                       pytest.param(10 ** 10000, id="enormous-integer")))
def test_threshold_requires_explicit_finite_open_unit_interval(threshold):
    with pytest.raises(ContractError) as error:
        evaluate_binary((0,), (0.5,), threshold=threshold)
    assert error.value.code == "INVALID_EVALUATION_THRESHOLD"
    assert error.value.field == "threshold"


@pytest.mark.parametrize("changes", (
    {"confusion_matrix": ((0, 0), (0, 0))}, {"confusion_matrix": ((1, -1), (0, 1))},
    {"confusion_matrix": ((True, 0), (0, 1))}, {"confusion_matrix": ((1.0, 0), (0, 1))},
    {"confusion_matrix": ((1, 0, 0), (0, 1))}, {"confusion_matrix": None},
    {"brier_score": float("nan")}, {"brier_score": -0.1}, {"brier_score": 1.1},
    {"roc_auc": None}, {"roc_auc": float("inf")}, {"roc_auc": 1.1},
    {"confusion_matrix": ((1, 1), (0, 0))},
))
def test_public_metric_contract_rejects_inconsistent_or_nonfinite_values(changes):
    result = evaluate_binary((0, 1), (0.1, 0.9))
    with pytest.raises(ContractError) as error:
        replace(result, **changes)
    assert error.value.code == "INVALID_BINARY_METRICS"


@pytest.mark.parametrize("targets,scores,expected", [
    ((0, 0, 1, 1), (0.1, 0.6, 0.8, 0.4), 5 / 6),
    ((0, 1), (0.5, 0.5), 0.5),
    ((1, 1), (0.0, 1.0), 1.0),
    ((0, 0), (0.1, 0.9), None),
    ((0, 1), (1.0, 0.0), 0.5),
    ((1,) * 9, tuple(index / 10 for index in range(1, 10)), 1.0),
])
def test_pr_auc_is_grouped_tie_stepwise_average_precision(targets, scores, expected):
    result = evaluate_binary(targets, scores)
    if expected is None:
        assert result.pr_auc is None and result.pr_auc_reason == "NO_POSITIVE_CLASS"
    else:
        assert result.pr_auc == pytest.approx(expected)
        assert result.pr_auc_reason is None
    assert evaluate_binary(tuple(reversed(targets)), tuple(reversed(scores))).pr_auc == result.pr_auc


def test_reliability_bins_ece_and_class_distribution_are_observations_without_calibration_fit():
    result = evaluate_binary((0, 1), (0.1, 0.9), calibration_bins=2)
    assert dict(result.class_distribution) == {"0": 1, "1": 1}
    assert tuple(item.count for item in result.calibration) == (1, 1)
    assert tuple(item.mean_probability for item in result.calibration) == (0.1, 0.9)
    assert tuple(item.positive_rate for item in result.calibration) == (0.0, 1.0)
    assert result.expected_calibration_error == pytest.approx(0.1)
    assert result.brier_score == pytest.approx(0.01)
    endpoints = evaluate_binary((0, 1), (0.0, 1.0), calibration_bins=4)
    assert tuple(item.count for item in endpoints.calibration) == (1, 0, 0, 1)
    assert endpoints.expected_calibration_error == 0.0
    assert all(item.mean_probability is item.positive_rate is None and item.undefined_reason == "NO_OBSERVATIONS"
               for item in endpoints.calibration[1:3])


def test_zero_denominators_remain_undefined_with_explicit_invalidity_reasons():
    result = evaluate_binary((0, 0), (0.1, 0.2))
    assert result.precision is result.recall is result.f1 is None
    assert result.precision_reason == "NO_PREDICTED_POSITIVES"
    assert result.recall_reason == "NO_POSITIVE_CLASS"
    assert result.f1_reason == "NO_POSITIVE_CLASS_OR_PREDICTIONS"
    assert result.roc_auc_reason == result.balanced_accuracy_reason == "SINGLE_TRUE_CLASS"
    with pytest.raises(ContractError):
        replace(result, expected_calibration_error=0.9)


@pytest.mark.parametrize("bins", [True, 0, 101, 1.0, "10", None])
def test_reliability_bins_must_be_bounded_plain_integers(bins):
    with pytest.raises(ContractError) as error:
        evaluate_binary((0, 1), (0.1, 0.9), calibration_bins=bins)
    assert error.value.code == "INVALID_EVALUATION_POLICY"
