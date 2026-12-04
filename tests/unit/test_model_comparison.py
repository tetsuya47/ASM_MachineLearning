"""Validation-only model comparison and diagnostics on independent synthetic inputs."""

from dataclasses import replace
from datetime import timedelta

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.forecasting import (
    EvaluationPolicy, EvaluationWindow, PointInTimeRegime, Partition, ModelKind,
    TrainingConfig, compare_model_batches, evaluate_prediction_batch,
    fit_asm_candidates, fit_meta_candidate, generate_daily_oof,
)
from unit.test_daily_oof import configuration
from unit.test_daily_training import synthetic_dataset


@pytest.fixture(scope="module")
def evidence():
    dataset = synthetic_dataset(count=64)
    config = TrainingConfig(forest_estimators=4)
    models = fit_asm_candidates(dataset.train, run_id="comparison-bases", config=config)
    oof = generate_daily_oof(dataset.train, configuration(dataset.train), run_id="comparison-oof", training_config=config)
    meta = fit_meta_candidate(oof, run_id="comparison-meta")
    batches = {kind: model.predict(dataset.validation) for kind, model in models.items()}
    return dataset, batches, meta.predict(batches), max(sample.known_through for sample in dataset.validation.samples), models, meta


def compare(evidence, **changes):
    dataset, batches, meta, instant, _, _ = evidence
    inputs = {"base_batches": batches, "meta_batch": meta,
              "validation_partition": dataset.validation, "comparison_as_of": instant,
              "oof_set": evidence[5]._oof}
    inputs.update(changes)
    return compare_model_batches(**inputs)


def code(expected, operation):
    with pytest.raises(ContractError) as error:
        operation()
    assert error.value.code == expected


def test_all_five_comparison_reports_bind_same_exact_validation_evidence_without_choosing_a_winner(evidence):
    dataset, batches, meta, instant, _, _ = evidence
    result = compare(evidence)
    assert len(result.reports) == 5
    assert result.selected_model_id is None
    assert result.partition_role == "validation"
    assert result.partition_digest == dataset.validation.content_digest
    assert result.train_partition_digest == dataset.train.content_digest
    assert result.evaluation_keys == tuple(sample.key for sample in dataset.validation.samples)
    assert result.evidence_class == "synthetic" and result.real_readiness_eligible is False
    assert result.policy.version == "1.0.0"
    assert result.policy.pr_auc_method == "average_precision_stepwise_ties_grouped"
    assert result.content_digest == compare(evidence).content_digest
    for model_id, report in result.reports.items():
        assert report.heldout_digest == result.heldout_digest
        assert report.model_manifest_digest == result.manifest_digests[model_id]
        assert report.partition_digest == result.partition_digest
        assert report.evaluation_as_of == instant
        assert report.overall.sample_count == len(dataset.validation.samples)
        assert report.overall.pr_auc is not None
        assert report.overall.expected_calibration_error is not None
        assert report.evaluation_lineage == result.evaluation_lineage
        assert report.training_lineage == result.training_lineage
    with pytest.raises(TypeError):
        result.reports["fake"] = next(iter(result.reports.values()))


@pytest.mark.parametrize("change", ["targets", "snapshot", "clock", "partition_digest", "keys"])
def test_comparison_rejects_heldout_binding_mismatches(evidence, change):
    _, original, _, _, _, _ = evidence
    batches = dict(original)
    first = batches[ModelKind.LOGISTIC_REGRESSION]
    row = first.rows[0]
    if change == "partition_digest":
        first = replace(first, partition_digest="f" * 64)
    elif change == "keys":
        first = replace(first, rows=first.rows[1:])
    else:
        changed = replace(row, **({"target": 1 - row.target} if change == "targets" else
                                 {"input_snapshot_id": "f" * 64} if change == "snapshot" else
                                 {"as_of": row.as_of + timedelta(seconds=1)}))
        first = replace(first, rows=(changed, *first.rows[1:]))
    batches[ModelKind.LOGISTIC_REGRESSION] = first
    code("COMPARISON_ALIGNMENT_MISMATCH", lambda: compare(evidence, base_batches=batches))


def test_comparison_rejects_future_label_outcomes_not_just_future_predictions(evidence):
    dataset = evidence[0]
    last_decision = max(sample.feature_decision_at for sample in dataset.validation.samples)
    assert max(sample.target_available_at for sample in dataset.validation.samples) > last_decision
    code("FUTURE_EVALUATION_FORBIDDEN", lambda: compare(evidence, comparison_as_of=last_decision))


def test_comparison_rejects_test_role_and_relabelled_test_samples(evidence):
    dataset, _, _, _, models, meta = evidence
    batches = {kind: model.predict(dataset.test) for kind, model in models.items()}
    output = meta.predict(batches)
    instant = max(sample.known_through for sample in dataset.test.samples)
    code("COMPARISON_VALIDATION_REQUIRED", lambda: compare(evidence, base_batches=batches, meta_batch=output,
         validation_partition=dataset.test, comparison_as_of=instant))
    # The dataset boundary already forbids an ordinary relabel. Simulate a
    # tampered frozen envelope to prove comparison rechecks original roles.
    code("OUTER_TEST_VALIDATION_FORBIDDEN", lambda: replace(dataset.test, role=Partition.VALIDATION))
    relabelled = replace(dataset.test)
    object.__setattr__(relabelled, "role", Partition.VALIDATION)
    code("COMPARISON_VALIDATION_REQUIRED", lambda: compare(evidence, validation_partition=relabelled, comparison_as_of=instant))


def test_comparison_rejects_missing_base_model_or_unbound_meta_consumption(evidence):
    batches = dict(evidence[1])
    batches.pop(ModelKind.KNN)
    code("INVALID_MODEL_COMPARISON", lambda: compare(evidence, base_batches=batches))
    meta = replace(evidence[2], base_prediction_digests=("f" * 64, *evidence[2].base_prediction_digests[1:]))
    code("COMPARISON_META_BINDING_MISMATCH", lambda: compare(evidence, meta_batch=meta))


def test_comparison_rejects_other_dataset_schema_and_training_references(evidence):
    batches = dict(evidence[1])
    first = batches[ModelKind.LOGISTIC_REGRESSION]
    code("TRAINING_BOUNDARY_BINDING_MISMATCH", lambda: replace(first.manifest, dataset_id="other-synthetic"))
    batches[ModelKind.LOGISTIC_REGRESSION] = replace(first, manifest=replace(
        first.manifest, dataset_id="other-synthetic", training_evidence=None))
    code("COMPARISON_SCHEMA_MISMATCH", lambda: compare(evidence, base_batches=batches))
    code("TRAINING_BOUNDARY_BINDING_MISMATCH", lambda: replace(first.manifest, train_digest="f" * 64))
    batches[ModelKind.LOGISTIC_REGRESSION] = replace(first, manifest=replace(
        first.manifest, config=replace(first.manifest.config, seed=123)))
    code("COMPARISON_TRAINING_MISMATCH", lambda: compare(evidence, base_batches=batches))


def test_explicit_windows_cover_holdout_without_overlap_and_empty_windows_are_undefined(evidence):
    decisions = sorted({row.as_of for row in evidence[2].rows})
    first, middle, end = decisions[0], decisions[len(decisions) // 2], decisions[-1] + timedelta(microseconds=1)
    windows = (EvaluationWindow("early", first, middle), EvaluationWindow("late", middle, end),
               EvaluationWindow("empty", end, end + timedelta(days=1)))
    result = compare(evidence, windows=windows)
    for report in result.reports.values():
        assert sum(value.sample_count for value in report.by_window.values() if value) == report.overall.sample_count
        assert report.by_window["empty"] is None
        assert report.window_undefined_reasons == {"empty": "NO_OBSERVATIONS"}
    code("INVALID_EVALUATION_WINDOW", lambda: compare(evidence, windows=(windows[0], EvaluationWindow("overlap", first, end))))
    code("EVALUATION_WINDOW_COVERAGE_REQUIRED", lambda: compare(evidence, windows=windows[:1]))


def test_point_in_time_regime_slices_require_provenance_and_expose_unassigned_count(evidence):
    rows = evidence[2].rows
    regimes = tuple(PointInTimeRegime(row.symbol, row.trading_date, "synthetic-range", row.as_of,
                                      "synthetic:caller-regime:v1") for row in rows[:3])
    result = compare(evidence, regimes=regimes)
    for report in result.reports.values():
        assert report.by_regime["synthetic-range"].sample_count == 3
        assert report.regime_unassigned_count == len(rows) - 3
        assert report.regimes == regimes
    late = (replace(regimes[0], available_at=rows[0].as_of + timedelta(microseconds=1)),)
    code("REGIME_FUTURE_LEAKAGE", lambda: compare(evidence, regimes=late))
    code("INVALID_EVALUATION_REGIME", lambda: replace(regimes[0], provenance_ref=""))
    code("INVALID_EVALUATION_REGIME", lambda: compare(evidence, regimes=(regimes[0], regimes[0])))


def test_policy_versions_thresholds_and_evidence_change_diagnostics_without_fitting(evidence):
    batch = next(iter(evidence[1].values()))
    policy = EvaluationPolicy(policy_id="synthetic-fixed-diagnostics", threshold=0.7, calibration_bins=3)
    report = evaluate_prediction_batch(batch, policy=policy)
    assert report.policy == policy and report.overall.threshold == 0.7
    assert len(report.overall.calibration) == 3
    assert report.content_digest != evaluate_prediction_batch(batch).content_digest
    assert batch == next(iter(evidence[1].values()))
    code("INVALID_EVALUATION_POLICY", lambda: EvaluationPolicy(version="next"))
    code("INVALID_EVALUATION_THRESHOLD", lambda: EvaluationPolicy(threshold=True))


def test_frozen_policy_and_regime_assertions_are_revalidated_at_comparison_boundary(evidence):
    policy = EvaluationPolicy()
    object.__setattr__(policy, "version", "unapproved")
    code("INVALID_EVALUATION_POLICY", lambda: compare(evidence, policy=policy))
    row = evidence[2].rows[0]
    regime = PointInTimeRegime(row.symbol, row.trading_date, "synthetic-range", row.as_of, "synthetic:regime-v1")
    object.__setattr__(regime, "provenance_ref", "unknown")
    code("INVALID_EVALUATION_REGIME", lambda: compare(evidence, regimes=(regime,)))


def test_comparison_retains_and_revalidates_actual_oof_fold_predictions(evidence):
    result = compare(evidence)
    oof = result.oof_set
    assert result.meta_batch.manifest.oof_digest == oof.content_digest
    assert result.train_partition_digest == oof.outer_train.content_digest
    assert result.meta_batch.manifest.train_keys == tuple(row.key for row in oof.rows)
    for row in oof.rows:
        fold = oof.folds[row.fold_index]
        offset = fold.heldout_keys.index(row.key)
        assert row.probabilities == tuple(batch.rows[offset].probability_up for batch in fold.prediction_batches)
        assert all(batch.manifest.content_digest == manifest.content_digest
                   for batch, manifest in zip(fold.prediction_batches, fold.manifests))
    assert replace(result).content_digest == result.content_digest


@pytest.mark.parametrize("value", [None, {}, "f" * 64, ()])
def test_comparison_refuses_missing_or_metadata_only_oof(evidence, value):
    code("COMPARISON_OOF_REQUIRED", lambda: compare(evidence, oof_set=value))


def test_arbitrary_meta_oof_digest_cannot_stand_in_for_actual_oof_evidence(evidence):
    meta = evidence[2]
    altered = replace(meta, manifest=replace(meta.manifest, oof_digest="f" * 64))
    code("COMPARISON_OOF_BINDING_MISMATCH", lambda: compare(evidence, meta_batch=altered))


def test_valid_oof_from_another_run_cannot_substitute_for_the_bound_training_predictions(evidence):
    oof = evidence[5]._oof
    other = generate_daily_oof(oof.outer_train, oof.walk_forward_config, run_id="another-oof-run",
                               training_config=oof.training_config)
    assert other.rows == oof.rows
    assert other.content_digest != oof.content_digest  # Fold model run identities differ.
    code("COMPARISON_OOF_BINDING_MISMATCH", lambda: compare(evidence, oof_set=other))


def test_comparison_rejects_stale_oof_digest(evidence):
    oof = replace(evidence[5]._oof)
    object.__setattr__(oof, "content_digest", "f" * 64)
    code("COMPARISON_OOF_BINDING_MISMATCH", lambda: compare(evidence, oof_set=oof))


def test_comparison_rejects_changed_oof_probability_even_with_unchanged_outer_metadata(evidence):
    oof = replace(evidence[5]._oof)
    row = oof.rows[0]
    changed = replace(row, probabilities=(1.0 - row.probabilities[0], *row.probabilities[1:]))
    object.__setattr__(oof, "rows", (changed, *oof.rows[1:]))
    code("OOF_PREDICTION_BINDING_MISMATCH", lambda: compare(evidence, oof_set=oof))


def test_comparison_rejects_meta_training_subset_even_when_it_is_inside_outer_train(evidence):
    meta = evidence[2]
    code("TRAINING_BOUNDARY_BINDING_MISMATCH", lambda: replace(meta.manifest, train_keys=meta.manifest.train_keys[1:]))
    # A legacy metadata envelope without pinned fit-clock evidence still has to
    # match the actual OOFSet at the comparison boundary.
    altered = replace(meta, manifest=replace(meta.manifest, train_keys=meta.manifest.train_keys[1:], training_evidence=None))
    code("COMPARISON_OOF_BINDING_MISMATCH", lambda: compare(evidence, meta_batch=altered))
