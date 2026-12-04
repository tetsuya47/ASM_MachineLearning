"""Actual sklearn walk-forward execution on generated outer Train only."""

from dataclasses import FrozenInstanceError, replace
from datetime import date

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import EvidenceClass
from asm_ml.forecasting.datasets import Partition
from asm_ml.forecasting.oof import OOFFold, OOFRow, OOFSet, WalkForwardConfig, generate_daily_oof
from asm_ml.forecasting.training import ModelKind, TrainingConfig
from unit.test_daily_training import synthetic_dataset


def code(expected, operation):
    with pytest.raises(ContractError) as error:
        operation()
    assert error.value.code == expected


@pytest.fixture(scope="module")
def source():
    return synthetic_dataset(count=64).train


def configuration(source):
    dates = tuple(sorted({sample.trading_date for sample in source.samples}))
    return WalkForwardConfig(((dates[10], dates[15]), (dates[18], dates[-1])))


@pytest.fixture(scope="module")
def result(source):
    return generate_daily_oof(source, configuration(source), run_id="synthetic-oof",
                              training_config=TrainingConfig(forest_estimators=4))


def test_all_four_models_execute_in_expanding_global_date_folds(source, result):
    assert isinstance(result, OOFSet)
    assert result.outer_train is source
    assert result.model_order == tuple(ModelKind)
    assert len(result.folds) == 2
    assert len(result.rows) == sum(len(fold.heldout_keys) for fold in result.folds)
    assert set(result.folds[0].train_keys).issubset(result.folds[1].train_keys)
    assert result.real_readiness_eligible is False
    samples = {sample.key: sample for sample in source.samples}
    date_membership = {}
    for fold in result.folds:
        assert isinstance(fold, OOFFold)
        assert tuple(manifest.model_kind for manifest in fold.manifests) == tuple(ModelKind)
        assert not set(fold.train_keys).intersection(fold.heldout_keys)
        assert not set(fold.train_keys).intersection(fold.purged_keys)
        assert fold.purged_keys  # The prior date's next-session target crosses each fold start.
        assert {symbol for symbol, _ in fold.heldout_keys} == {"VIC", "VHM"}
        assert fold.cutoff == min(samples[key].feature_decision_at for key in fold.heldout_keys)
        for key in fold.train_keys:
            assert samples[key].origin_partition is Partition.TRAIN
            assert samples[key].target_end_session < fold.validation_start
            assert samples[key].known_through < fold.cutoff
        for key in fold.heldout_keys:
            assert date_membership.setdefault(key[1], fold.index) == fold.index
        for manifest in fold.manifests:
            assert manifest.train_keys == fold.train_keys
            assert manifest.train_digest == fold.train_digest
            assert manifest.trained_through < fold.cutoff
            assert manifest.target_end_session < fold.validation_start
            assert manifest.config == result.training_config
    assert all(isinstance(row, OOFRow) and len(row.probabilities) == 4 for row in result.rows)
    assert all(0 <= probability <= 1 for row in result.rows for probability in row.probabilities)
    assert {0.0, 1.0}.issubset({probability for row in result.rows for probability in row.probabilities})
    assert tuple(row.key for row in result.rows) == tuple(sorted(row.key for row in result.rows))


def test_repeated_seeded_oof_is_deterministic(source, result):
    again = generate_daily_oof(source, configuration(source), run_id="synthetic-oof",
                               training_config=TrainingConfig(forest_estimators=4))
    assert again == result
    assert again.content_digest == result.content_digest


def test_heldout_future_targets_never_enter_same_or_earlier_fold_fitting(source, result):
    final_start = result.folds[-1].validation_start
    changed = replace(source, samples=tuple(replace(sample, target=1 - sample.target)
                                            if sample.trading_date >= final_start else sample
                                            for sample in source.samples))
    again = generate_daily_oof(changed, configuration(changed), run_id="synthetic-oof",
                               training_config=TrainingConfig(forest_estimators=4))
    assert tuple(row.probabilities for row in again.rows) == tuple(row.probabilities for row in result.rows)
    assert tuple(fold.manifests for fold in again.folds) == tuple(fold.manifests for fold in result.folds)
    assert any(left.target != right.target for left, right in zip(again.rows, result.rows))
    assert again.content_digest != result.content_digest


def test_training_information_known_exactly_at_the_first_heldout_decision_is_purged(source, result):
    key = result.folds[0].train_keys[0]
    sample = next(sample for sample in source.samples if sample.key == key)
    successor = replace(sample.successor_provenance, retrieved_at=result.folds[0].cutoff)
    altered = replace(sample, successor_provenance=successor, latest_retrieved_at=result.folds[0].cutoff)
    changed = replace(source, samples=tuple(altered if item.key == key else item for item in source.samples))
    again = generate_daily_oof(changed, configuration(changed), run_id="synthetic-late-oof",
                               training_config=TrainingConfig(forest_estimators=4))
    assert key not in again.folds[0].train_keys
    assert key in again.folds[0].purged_keys
    assert key in again.folds[1].train_keys  # Expanding training may use it once it is known.


@pytest.mark.parametrize("role", [Partition.VALIDATION, Partition.TEST])
def test_outer_holdouts_are_rejected_before_runtime_execution(role):
    dataset = synthetic_dataset(count=64)
    code("OOF_REQUIRES_OUTER_TRAIN", lambda: generate_daily_oof(dataset.partitions[role],
         configuration(dataset.train), run_id="forbidden"))


@pytest.mark.parametrize("evidence", [EvidenceClass.REAL_MARKET, EvidenceClass.OFFLINE_DEVELOPMENT])
def test_only_generated_synthetic_inputs_may_enter_oof(source, evidence):
    code("REAL_DATA_EXECUTION_BLOCKED", lambda: generate_daily_oof(replace(source, evidence_class=evidence),
         configuration(source), run_id="blocked"))


@pytest.mark.parametrize("ranges", [(), ((date(2026, 1, 2), date(2026, 1, 1)),),
    ((date(2026, 1, 1), date(2026, 1, 2)), (date(2026, 1, 2), date(2026, 1, 3))),
    (("2026-01-01", "2026-01-02"),), ((date(2026, 1, 1),),), None])
def test_invalid_or_overlapping_fold_ranges_have_stable_errors(ranges):
    code("INVALID_OOF_CONFIG", lambda: WalkForwardConfig(ranges))


def test_unknown_boundaries_and_no_earlier_training_fold_are_explicit_errors(source):
    config = WalkForwardConfig(((date(2020, 1, 1), date(2020, 1, 2)),))
    code("UNKNOWN_OOF_BOUNDARY", lambda: generate_daily_oof(source, config, run_id="unknown"))
    first = min(sample.trading_date for sample in source.samples)
    code("EMPTY_OOF_TRAINING_FOLD", lambda: generate_daily_oof(source, WalkForwardConfig(((first, first),)), run_id="empty"))


def test_one_class_or_insufficient_neighbors_never_fabricates_oof_predictions(source):
    one_class = replace(source, samples=tuple(replace(sample, target=1) for sample in source.samples))
    code("TRAIN_REQUIRES_TWO_CLASSES", lambda: generate_daily_oof(one_class, configuration(one_class), run_id="one-class"))
    code("INSUFFICIENT_KNN_TRAINING_ROWS", lambda: generate_daily_oof(source, configuration(source),
         run_id="neighbors", training_config=TrainingConfig(knn_neighbors=1000)))


def test_changed_fold_training_keys_or_cutoffs_cannot_claim_valid_oof_lineage(result):
    fold = result.folds[0]
    for changed in (replace(fold, train_keys=fold.train_keys[:-1]),
                    replace(fold, cutoff=result.folds[1].cutoff),
                    replace(fold, train_digest="0" * 64)):
        code("OOF_FOLD_BINDING_MISMATCH", lambda: replace(result, folds=(changed,) + result.folds[1:]))


def test_changed_manifest_config_or_training_digest_is_detected(result):
    fold = result.folds[0]
    code("TRAINING_BOUNDARY_BINDING_MISMATCH", lambda: replace(fold.manifests[0], train_digest="0" * 64))
    changed = replace(fold.manifests[0], config=replace(fold.manifests[0].config, seed=123))
    changed_fold = replace(fold, manifests=(changed,) + fold.manifests[1:])
    code("OOF_MANIFEST_BINDING_MISMATCH", lambda: replace(result, folds=(changed_fold,) + result.folds[1:]))


@pytest.mark.parametrize("change", [{"target": 0}, {"fold_index": 1}, {"input_snapshot_id": "0" * 64}])
def test_heldout_outcome_snapshot_and_fold_identity_cannot_be_tampered(result, change):
    row = result.rows[0]
    if "target" in change:
        change = {"target": 1 - row.target}
    changed = replace(row, **change)
    code("OOF_ROW_BINDING_MISMATCH", lambda: replace(result, rows=(changed,) + result.rows[1:]))


def test_missing_duplicate_or_reordered_oof_rows_are_rejected(result):
    for rows in (result.rows[1:], (result.rows[0],) + result.rows, tuple(reversed(result.rows))):
        code("OOF_ROW_BINDING_MISMATCH", lambda: replace(result, rows=rows))


@pytest.mark.parametrize("probabilities", [(0.5,), (True, 0.1, 0.2, 0.3),
    (float("nan"), 0.1, 0.2, 0.3), (float("inf"), 0.1, 0.2, 0.3), (-0.1, 0.1, 0.2, 0.3)])
def test_invalid_probabilities_are_rejected(result, probabilities):
    code("INVALID_OOF_ROW", lambda: replace(result.rows[0], probabilities=probabilities))


def test_oof_outputs_and_configuration_are_immutable(result):
    with pytest.raises(FrozenInstanceError):
        result.rows[0].fold_index = 3
    with pytest.raises(FrozenInstanceError):
        result.folds[0].train_keys = ()
    with pytest.raises(FrozenInstanceError):
        result.walk_forward_config.fold_ranges = ()
    code("INVALID_OOF_CONFIG", lambda: generate_daily_oof(result.outer_train, configuration(result.outer_train), run_id=""))


@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_valid_boundary_probabilities_must_still_equal_actual_fold_predictions(result, probability):
    row = result.rows[0]
    index = next((index for index, value in enumerate(row.probabilities) if value != probability), 0)
    probabilities = tuple(probability if offset == index else value for offset, value in enumerate(row.probabilities))
    changed = replace(row, probabilities=probabilities)
    code("OOF_PREDICTION_BINDING_MISMATCH", lambda: replace(result, rows=(changed, *result.rows[1:])))


def test_metadata_only_fold_without_actual_predictions_is_rejected(result):
    code("INVALID_OOF_FOLD", lambda: replace(result.folds[0], prediction_batches=()))


@pytest.mark.parametrize("change", ["model", "partition", "target", "snapshot", "clock", "sample"])
def test_actual_fold_predictions_must_bind_the_fold_source_and_exact_heldout_rows(result, change):
    fold = result.folds[0]
    batch = fold.prediction_batches[0]
    row = batch.rows[0]
    if change == "model":
        changed = fold.prediction_batches[1]
    elif change == "partition":
        changed = replace(batch, partition_digest="f" * 64)
    elif change == "sample":
        changed = replace(batch, rows=batch.rows[1:])
    else:
        from datetime import timedelta
        values = {"target": 1 - row.target} if change == "target" else (
            {"input_snapshot_id": "f" * 64} if change == "snapshot" else
            {"as_of": row.as_of + timedelta(microseconds=1)})
        changed = replace(batch, rows=(replace(row, **values), *batch.rows[1:]))
    changed_fold = replace(fold, prediction_batches=(changed, *fold.prediction_batches[1:]))
    code("OOF_PREDICTION_BINDING_MISMATCH", lambda: replace(result, folds=(changed_fold, *result.folds[1:])))


@pytest.mark.parametrize("version", ["", "2.0.0", None])
def test_oof_schema_version_is_checked_at_each_boundary(result, version):
    code("INVALID_OOF_SET", lambda: replace(result, schema_version=version))
    code("INVALID_OOF_FOLD", lambda: replace(result.folds[0], schema_version=version))


def test_malformed_nested_fold_predictions_fail_closed(result):
    batch = replace(result.folds[0].prediction_batches[0])
    object.__setattr__(batch, "rows", (None,))
    fold = replace(result.folds[0], prediction_batches=(batch, *result.folds[0].prediction_batches[1:]))
    code("OOF_PREDICTION_BINDING_MISMATCH", lambda: replace(result, folds=(fold, *result.folds[1:])))


def test_malformed_outer_samples_fail_closed_before_fold_reconstruction(result):
    outer = replace(result.outer_train)
    object.__setattr__(outer, "samples", (None,))
    code("INVALID_OOF_SET", lambda: replace(result, outer_train=outer))


def test_changed_outer_dataset_identity_cannot_reuse_old_fold_predictions(result):
    outer = replace(result.outer_train, dataset_id="other-synthetic-dataset")
    code("OOF_FOLD_BINDING_MISMATCH", lambda: replace(result, outer_train=outer))
