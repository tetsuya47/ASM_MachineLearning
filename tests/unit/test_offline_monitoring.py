"""Hand-calculated synthetic drift windows; no model, provider or file access."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.serving.monitoring import (
    DriftObservation, DriftPolicy, DriftWindow, MonitoringScope, compare_drift,
)


T = datetime(2026, 1, 1, tzinfo=timezone.utc)


def scope(**changes):
    values = {"symbol": "VIC", "horizon": "1d", "model_id": "synthetic-model",
              "model_version": "1.0.0", "feature_version": "features-v1", "schema_digest": "a" * 64,
              "run_id": "synthetic-training-run", "artifact_manifest_sha256": "c" * 64}
    values.update(changes)
    return MonitoringScope(**values)


def policy(**changes):
    values = {"policy_id": "synthetic-drift", "policy_version": "1", "minimum_samples": 2,
              "ks_threshold": 0.5, "missing_rate_threshold": 0.5, "boundary": "gt"}
    values.update(changes)
    return DriftPolicy(**values)


def window(values=(1, 2, 3, 4), *, offset=0, probabilities=None, names=("return_1",), scope_value=None):
    start = T + timedelta(days=offset)
    probabilities = (None,) * len(values) if probabilities is None else probabilities
    observations = [DriftObservation(start + timedelta(seconds=index), start + timedelta(seconds=index),
                                     (value,) if len(names) == 1 else value, probabilities[index])
                    for index, value in enumerate(values)]
    return DriftWindow(scope_value or scope(), start, start + timedelta(hours=1), names, observations)


def compare(baseline=None, current=None, rules=None, **changes):
    return compare_drift(baseline or window(), current or window(offset=1), rules or policy(),
                         assessed_at=changes.get("assessed_at", T + timedelta(days=2)))


def error(code, operation):
    with pytest.raises(ContractError) as caught:
        operation()
    assert caught.value.code == code
    assert ":\\" not in caught.value.message


def test_equal_samples_have_zero_empirical_distance_without_claiming_performance():
    report = compare()
    metric = report.feature_metrics[0]
    assert metric.ks_statistic == metric.missing_rate_delta == 0.0
    assert metric.ks_exceeded is metric.missing_rate_exceeded is False
    assert metric.status == report.data_status == "NO_DRIFT_DETECTED"
    assert report.probability_status == "INSUFFICIENT_DATA"
    assert report.probability_metric.ks_statistic is None
    assert not hasattr(report, "accuracy") and not hasattr(report, "brier_score")
    assert report.data_readiness == "NOT_READY"
    assert report.production_readiness == "BLOCKED"
    assert report.real_readiness_eligible is False


@pytest.mark.parametrize("left,right,expected", [
    ((1, 2, 3, 4), (3, 4, 5, 6), 0.5),
    ((1, 1, 2, 2), (1, 2, 2, 2), 0.25),
    ((0, 0), (1, 1), 1.0),
    ((1, 2, 3), (1, 2, 3), 0.0),
    ((1e308, 1e308), (-1e308, -1e308), 1.0),
    ((0, 1), (0, 0, 1, 1), 0.0),
])
def test_hand_calculated_ks_distance_handles_ties_and_different_sample_sizes(left, right, expected):
    report = compare(window(left), window(right, offset=1))
    assert report.feature_metrics[0].ks_statistic == expected


def test_complete_distribution_shift_is_reported_without_retraining_or_promotion():
    report = compare(window((1, 2)), window((10, 20), offset=1))
    assert report.feature_metrics[0].ks_statistic == 1.0
    assert report.data_status == "DRIFT_DETECTED"
    assert report.policy_digest == policy().content_digest
    assert report.baseline_digest == window((1, 2)).content_digest


@pytest.mark.parametrize("boundary,expected", [("gt", "NO_DRIFT_DETECTED"), ("ge", "DRIFT_DETECTED")])
def test_exact_ks_threshold_has_explicit_strict_or_inclusive_boundary(boundary, expected):
    report = compare(window((1, 2, 3, 4)), window((3, 4, 5, 6), offset=1), policy(boundary=boundary))
    assert report.feature_metrics[0].ks_statistic == 0.5
    assert report.data_status == expected


@pytest.mark.parametrize("boundary,expected", [("gt", False), ("ge", True)])
def test_exact_missing_rate_threshold_obeys_declared_boundary(boundary, expected):
    report = compare(window((1, 1, 1, 1)), window((1, 1, None, None), offset=1), policy(boundary=boundary))
    metric = report.feature_metrics[0]
    assert metric.baseline_missing_rate == 0.0
    assert metric.current_missing_rate == metric.missing_rate_delta == 0.5
    assert metric.ks_statistic == 0.0
    assert metric.missing_rate_exceeded is expected


def test_missing_rate_improvement_is_signed_and_absolute_change_can_flag():
    report = compare(window((1, 1, None, None)), window((1, 1, 1, 1), offset=1), policy(missing_rate_threshold=0.4))
    assert report.feature_metrics[0].missing_rate_delta == -0.5
    assert report.feature_metrics[0].missing_rate_exceeded is True


@pytest.mark.parametrize("values", [(), (1,), (None, None), (1, None, None)])
def test_small_empty_or_all_missing_samples_are_insufficient_not_zero(values):
    metric = compare(window(values), window(values, offset=1)).feature_metrics[0]
    assert metric.status == "INSUFFICIENT_DATA"
    assert metric.ks_statistic is metric.ks_exceeded is None
    assert metric.missing_rate_exceeded is (False if len(values) >= 2 else None)
    if not values:
        assert metric.baseline_missing_rate is metric.current_missing_rate is metric.missing_rate_delta is None


@pytest.mark.parametrize("left,right,expected_delta", [
    ((1, 2, 3, 4), (None, None, None, None), 1.0),
    ((None, None, None, None), (1, 2, 3, 4), -1.0),
])
def test_ample_total_samples_retain_missingness_flag_when_ks_is_insufficient(left, right, expected_delta):
    report = compare(window(left), window(right, offset=1))
    metric = report.feature_metrics[0]
    assert metric.missing_rate_delta == expected_delta
    assert metric.missing_rate_exceeded is True
    assert metric.ks_statistic is metric.ks_exceeded is None
    assert metric.status == report.data_status == "INSUFFICIENT_DATA"


def test_short_total_samples_cannot_produce_missing_rate_flag_despite_observed_delta():
    report = compare(window((1, 2)), window((None, None), offset=1), policy(minimum_samples=3))
    metric = report.feature_metrics[0]
    assert metric.missing_rate_delta == 1.0
    assert metric.missing_rate_exceeded is metric.ks_statistic is None
    assert metric.status == report.data_status == "INSUFFICIENT_DATA"


def test_partial_feature_coverage_preserves_each_metric_and_conservative_data_status():
    left = window(((1, None), (2, None)), names=("first", "second"))
    right = window(((10, None), (20, None)), names=("first", "second"), offset=1)
    report = compare(left, right)
    assert tuple(metric.status for metric in report.feature_metrics) == ("DRIFT_DETECTED", "INSUFFICIENT_DATA")
    assert report.data_status == "INSUFFICIENT_DATA"


def test_probability_shift_is_independent_of_feature_data_and_not_a_performance_score():
    left = window(probabilities=(0.1, 0.1, 0.2, 0.2))
    right = window(offset=1, probabilities=(0.8, 0.8, 0.9, 0.9))
    report = compare(left, right)
    assert report.data_status == "NO_DRIFT_DETECTED"
    assert report.probability_status == "DRIFT_DETECTED"
    assert report.probability_metric.ks_statistic == 1.0


def test_observed_zeros_and_endpoint_probabilities_are_valid_nonmissing_values():
    left = window((0, 0), probabilities=(0, 1))
    right = window((0, 0), offset=1, probabilities=(0, 1))
    report = compare(left, right)
    assert report.data_status == report.probability_status == "NO_DRIFT_DETECTED"
    assert report.feature_metrics[0].baseline_nonmissing == 2
    assert report.probability_metric.ks_statistic == 0.0


def test_missing_probabilities_do_not_become_neutral_predictions():
    report = compare(window(probabilities=(0.1, None, None, None)), window(offset=1, probabilities=(0.9, None, None, None)))
    assert report.probability_metric.baseline_nonmissing == 1
    assert report.probability_metric.baseline_missing_rate == 0.75
    assert report.probability_metric.ks_statistic is None
    assert report.probability_status == "INSUFFICIENT_DATA"


@pytest.mark.parametrize("field,value", [
    ("symbol", "HPG"), ("horizon", "intraday:1m:5bars"), ("model_id", "different-model"),
    ("model_version", "2.0.0"), ("feature_version", "features-v2"), ("schema_digest", "b" * 64),
    ("run_id", "different-training-run"), ("artifact_manifest_sha256", "d" * 64),
])
def test_exact_scope_isolation_rejects_cross_model_horizon_or_schema_comparison(field, value):
    error("MONITORING_SCOPE_MISMATCH", lambda: compare(current=window(offset=1, scope_value=scope(**{field: value}))))


def test_reordered_or_replaced_feature_schema_is_not_comparable():
    error("MONITORING_SCOPE_MISMATCH", lambda: compare(current=window(offset=1, names=("other_return",))))
    left = window(((1, 2), (3, 4)), names=("a", "b"))
    right = window(((1, 2), (3, 4)), names=("b", "a"), offset=1)
    error("MONITORING_SCOPE_MISMATCH", lambda: compare(left, right))


def test_existing_combined_daily_context_feature_version_is_supported_exactly():
    identity = scope(feature_version="daily-technical-v1+market-context-v1")
    report = compare(window(scope_value=identity), window(offset=1, scope_value=identity))
    assert report.scope.feature_version == "daily-technical-v1+market-context-v1"


@pytest.mark.parametrize("horizon", ["1d", "intraday:1m:1bars", "intraday:5m:10000bars"])
def test_canonical_horizons_are_supported_without_contract_changes(horizon):
    identity = scope(horizon=horizon)
    assert compare(window(scope_value=identity), window(offset=1, scope_value=identity)).scope == identity


@pytest.mark.parametrize("horizon", [None, True, "1m", "5m", "intraday:1m:0bars", "intraday:1m:01bars",
                                     "intraday:1m:10001bars", "intraday:15m:1bars", "1d "])
def test_ambiguous_or_unbounded_horizon_is_rejected(horizon):
    error("INVALID_OFFLINE_MONITORING", lambda: scope(horizon=horizon))


@pytest.mark.parametrize("field,value", [("symbol", "vic"), ("symbol", "../VIC"), ("model_id", "../model"),
                                        ("model_version", None), ("feature_version", ""), ("schema_digest", "unknown"),
                                        ("run_id", "../run"), ("run_id", ""),
                                        ("artifact_manifest_sha256", "unknown"), ("artifact_manifest_sha256", None)])
def test_scope_fields_are_typed_bounded_and_path_free(field, value):
    error("INVALID_OFFLINE_MONITORING", lambda: scope(**{field: value}))


@pytest.mark.parametrize("value", [True, "1", float("nan"), float("inf"), -float("inf"), 10 ** 1000])
def test_nonfinite_nonnumeric_and_bool_feature_values_are_rejected(value):
    error("INVALID_OFFLINE_MONITORING", lambda: window((value, 1)))


@pytest.mark.parametrize("value", [True, "0.5", -0.1, 1.1, float("nan"), float("inf")])
def test_probability_validation_rejects_invalid_values_without_fallback(value):
    error("INVALID_OFFLINE_MONITORING", lambda: window(probabilities=(value, 0.5, 0.5, 0.5)))


@pytest.mark.parametrize("field,value", [("minimum_samples", 0), ("minimum_samples", 10001), ("minimum_samples", True),
                                        ("ks_threshold", -0.1), ("ks_threshold", 1.1), ("ks_threshold", True),
                                        ("missing_rate_threshold", float("nan")), ("missing_rate_threshold", "0.5"),
                                        ("boundary", "auto"), ("policy_version", "../version")])
def test_policy_requires_explicit_valid_counts_thresholds_and_boundary(field, value):
    error("INVALID_OFFLINE_MONITORING", lambda: policy(**{field: value}))


def test_policy_has_no_implicit_operational_defaults():
    with pytest.raises(TypeError):
        DriftPolicy()


def test_inclusive_zero_threshold_deliberately_flags_zero_not_a_hidden_default():
    report = compare(rules=policy(ks_threshold=0, missing_rate_threshold=0, boundary="ge"))
    assert report.feature_metrics[0].ks_statistic == 0
    assert report.data_status == "DRIFT_DETECTED"


@pytest.mark.parametrize("change", ["overlap", "reversed", "not_complete"])
def test_comparison_temporal_windows_are_complete_chronological_and_nonoverlapping(change):
    left, right = window(), window(offset=1)
    if change == "overlap":
        right = left
    elif change == "reversed":
        left, right = right, left
    assessed = T if change == "not_complete" else T + timedelta(days=2)
    error("MONITORING_TEMPORAL_MISMATCH", lambda: compare(left, right, assessed_at=assessed))


def test_adjacent_half_open_windows_and_assessment_completion_equality_are_valid():
    left = window()
    start = left.window_end
    items = tuple(DriftObservation(start + timedelta(seconds=i), start + timedelta(seconds=i), (i,)) for i in range(2))
    right = DriftWindow(scope(), start, start + timedelta(hours=1), ("return_1",), items)
    assert compare(left, right, assessed_at=right.window_end).current_digest == right.content_digest


@pytest.mark.parametrize("which", ["start", "end", "observation", "availability", "assessment"])
def test_timezone_naive_clocks_are_rejected_at_every_boundary(which):
    naive = T.replace(tzinfo=None)
    if which == "assessment":
        operation = lambda: compare(assessed_at=naive)
    elif which in ("observation", "availability"):
        operation = lambda: DriftObservation(naive if which == "observation" else T,
                                            naive if which == "availability" else T, (1,))
    else:
        operation = lambda: replace(window(), **{"window_start" if which == "start" else "window_end": naive})
    error("INVALID_OFFLINE_MONITORING", operation)


@pytest.mark.parametrize("change", ["reverse", "duplicate", "outside", "future_availability", "early_availability", "width"])
def test_window_rows_are_ordered_unique_available_and_schema_bound(change):
    original = window()
    items = list(original.observations)
    if change == "reverse":
        items.reverse()
    elif change == "duplicate":
        items[1] = items[0]
    elif change == "outside":
        items[-1] = replace(items[-1], observed_at=original.window_end, available_at=original.window_end)
    elif change == "future_availability":
        items[-1] = replace(items[-1], available_at=original.window_end + timedelta(seconds=1))
    elif change == "early_availability":
        error("INVALID_OFFLINE_MONITORING", lambda: replace(items[0], available_at=T - timedelta(seconds=1)))
        return
    else:
        items[0] = replace(items[0], features=(1, 2))
    error("INVALID_OFFLINE_MONITORING", lambda: replace(original, observations=items))


@pytest.mark.parametrize("which", ["empty_names", "duplicate_names", "too_many_names", "empty_vector", "too_many_rows",
                                     "real_evidence", "bad_row", "generator", "invalid_bounds"])
def test_window_structure_and_resource_limits_fail_closed(which):
    original = window()
    changes = {
        "empty_names": {"feature_names": ()}, "duplicate_names": {"feature_names": ("a", "a")},
        "too_many_names": {"feature_names": tuple(f"f{i}" for i in range(513))},
        "too_many_rows": {"observations": (original.observations[0],) * 10001},
        "real_evidence": {"evidence_class": "real_market"}, "bad_row": {"observations": ({},)},
        "generator": {"observations": iter(original.observations)},
        "invalid_bounds": {"window_end": original.window_start},
    }
    if which == "empty_vector":
        operation = lambda: replace(original.observations[0], features=())
    else:
        operation = lambda: replace(original, **changes[which])
    error("INVALID_OFFLINE_MONITORING", operation)


def test_total_matrix_resource_bound_precedes_nested_row_processing():
    names = tuple(f"feature_{index}" for index in range(101))
    observation = DriftObservation(T, T, tuple(range(101)))
    error("INVALID_OFFLINE_MONITORING", lambda: DriftWindow(
        scope(), T, T + timedelta(hours=1), names, (observation,) * 10000))


def test_caller_lists_are_detached_at_each_level_and_outputs_are_frozen():
    vector = [1]
    row = DriftObservation(T, T, vector)
    rows, names = [row, DriftObservation(T + timedelta(seconds=1), T + timedelta(seconds=1), [2])], ["return_1"]
    original = DriftWindow(scope(), T, T + timedelta(hours=1), names, rows)
    digest = original.content_digest
    vector[0] = 999
    names[0] = "changed"
    rows.clear()
    assert original.observations[0].features == (1.0,)
    assert original.feature_names == ("return_1",)
    assert original.content_digest == digest
    report = compare(original)
    with pytest.raises(FrozenInstanceError):
        report.data_status = "READY"
    with pytest.raises(FrozenInstanceError):
        report.feature_metrics[0].ks_statistic = 0
    assert type(report.feature_metrics) is tuple


def test_equivalent_timezones_and_numeric_representations_have_identical_digests():
    original = window()
    local = timezone(timedelta(hours=7))
    observations = tuple(replace(item, observed_at=item.observed_at.astimezone(local),
                                 available_at=item.available_at.astimezone(local)) for item in original.observations)
    shifted = replace(original, window_start=original.window_start.astimezone(local),
                      window_end=original.window_end.astimezone(local), observations=observations)
    assert shifted.content_digest == original.content_digest
    first = compare(original)
    second = compare(shifted, assessed_at=first.assessed_at.astimezone(local))
    assert first.content_digest == second.content_digest
    assert window((1, 2)).content_digest == window((1.0, 2.0)).content_digest


@pytest.mark.parametrize("target,field,value", [
    ("baseline", "content_digest", "0" * 64), ("current", "content_digest", "0" * 64),
    ("baseline", "evidence_class", "real_market"), ("current", "feature_names", ("changed",)),
    ("policy", "content_digest", "0" * 64), ("policy", "ks_threshold", 0.1),
    ("observation", "features", (999.0,)), ("scope", "model_version", "2.0.0"),
])
def test_comparison_revalidates_forged_nested_dataclasses_and_digests(target, field, value):
    left, right, rules = window(), window(offset=1), policy()
    obj = {"baseline": left, "current": right, "policy": rules,
           "observation": left.observations[0], "scope": left.scope}[target]
    object.__setattr__(obj, field, value)
    with pytest.raises(ContractError) as caught:
        compare(left, right, rules)
    assert caught.value.code in {"INVALID_OFFLINE_MONITORING", "MONITORING_DIGEST_MISMATCH"}


@pytest.mark.parametrize("position", ["baseline", "current", "policy"])
def test_untyped_comparison_inputs_are_rejected(position):
    args = {"baseline": window(), "current": window(offset=1), "policy": policy()}
    args[position] = {}
    error("INVALID_OFFLINE_MONITORING", lambda: compare_drift(**args, assessed_at=T + timedelta(days=2)))


def test_repeated_comparison_is_deterministic_and_does_not_mutate_inputs():
    left, right, rules = window(), window(offset=1), policy()
    before = (left.content_digest, right.content_digest, rules.content_digest)
    assert compare(left, right, rules) == compare(left, right, rules)
    assert (left.content_digest, right.content_digest, rules.content_digest) == before
