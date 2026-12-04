"""OOF-only sklearn stacking with aligned generated held-out Base Models."""

from dataclasses import FrozenInstanceError, replace
from statistics import mean

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.forecasting.datasets import Partition
from asm_ml.forecasting.evaluation import evaluate_binary
from asm_ml.forecasting.oof import generate_daily_oof
from asm_ml.forecasting.stacking import MetaManifest, MetaPredictionBatch, evaluate_meta_prediction_batch, fit_meta_candidate
from asm_ml.forecasting.training import ModelKind, TrainingConfig, fit_asm_candidates
from unit.test_daily_oof import configuration
from unit.test_daily_training import synthetic_dataset


def code(expected, operation):
    with pytest.raises(ContractError) as error:
        operation()
    assert error.value.code == expected


@pytest.fixture(scope="module")
def dataset():
    return synthetic_dataset(count=64)


@pytest.fixture(scope="module")
def oof(dataset):
    return generate_daily_oof(dataset.train, configuration(dataset.train), run_id="synthetic-meta-oof",
                              training_config=TrainingConfig(forest_estimators=4))


@pytest.fixture(scope="module")
def meta(oof):
    return fit_meta_candidate(oof, run_id="synthetic-meta")


@pytest.fixture(scope="module")
def candidates(dataset, oof):
    return fit_asm_candidates(dataset.train, run_id="synthetic-final-base", config=oof.training_config)


@pytest.fixture(scope="module")
def batches(dataset, candidates):
    return {kind: candidate.predict(dataset.validation) for kind, candidate in candidates.items()}


def test_meta_fits_only_exact_four_oof_columns_and_binds_actual_source_clocks(dataset, oof, meta):
    manifest = meta.manifest
    assert isinstance(manifest, MetaManifest)
    assert len(tuple(ModelKind)) == 4
    assert manifest.model_order == oof.model_order
    assert manifest.oof_digest == oof.content_digest
    assert manifest.outer_train_digest == dataset.train.content_digest
    assert manifest.train_keys == tuple(row.key for row in oof.rows)
    assert manifest.acceptance_status == "OFFLINE_CANDIDATE"
    assert manifest.horizon == "1d"
    assert manifest.schema_digest == dataset.schema_digest
    assert manifest.config == oof.training_config
    source = {sample.key: sample for sample in dataset.train.samples}
    assert manifest.trained_through == max(source[row.key].known_through for row in oof.rows)
    assert manifest.target_end_session == max(source[row.key].target_end_session for row in oof.rows)
    expected = tuple(mean(row.probabilities[index] for row in oof.rows) for index in range(4))
    assert meta.preprocessing_statistics["mean"] == pytest.approx(expected)
    assert len(meta.preprocessing_statistics["scale"]) == 4


def test_meta_predicts_aligned_validation_and_test_and_reports_fixed_threshold_metrics(dataset, meta, candidates, batches):
    before = dict(meta.preprocessing_statistics)
    for role, base_batches in ((Partition.VALIDATION, batches),
                               (Partition.TEST, {kind: candidate.predict(dataset.test) for kind, candidate in candidates.items()})):
        result = meta.predict(base_batches)
        assert isinstance(result, MetaPredictionBatch)
        assert result.role is role
        assert result.partition_digest == dataset.partitions[role].content_digest
        assert result.real_readiness_eligible is False
        assert tuple(row.key for row in result.rows) == tuple(sample.key for sample in dataset.partitions[role].samples)
        assert result.base_manifest_digests == tuple(base_batches[kind].manifest.content_digest for kind in ModelKind)
        assert result.base_prediction_digests == tuple(base_batches[kind].content_digest for kind in ModelKind)
        assert all(0 <= row.probability_up <= 1 and row.prediction == int(row.probability_up >= 0.5) for row in result.rows)
        report = evaluate_meta_prediction_batch(result)
        assert report.overall == evaluate_binary(tuple(row.target for row in result.rows),
                                                tuple(row.probability_up for row in result.rows))
        assert report.prediction_digest == result.content_digest
        assert report.model_manifest_digest == result.manifest.content_digest
        assert report.overall.sample_count == len(result.rows)
        assert set(report.by_symbol) == {"VIC", "VHM"}
    assert dict(meta.preprocessing_statistics) == before


def test_meta_repeated_fit_is_deterministic(oof, meta, batches):
    again = fit_meta_candidate(oof, run_id="synthetic-meta")
    assert again.manifest == meta.manifest
    assert dict(again.preprocessing_statistics) == dict(meta.preprocessing_statistics)
    assert again.predict(batches) == meta.predict(batches)


@pytest.mark.parametrize("value", [None, (), "predictions.csv"])
def test_non_oof_inputs_cannot_fit_meta(value):
    code("META_REQUIRES_OOF", lambda: fit_meta_candidate(value, run_id="blocked"))


def test_a_valid_base_prediction_batch_cannot_fit_the_meta_model(batches):
    code("META_REQUIRES_OOF", lambda: fit_meta_candidate(batches[ModelKind.KNN], run_id="blocked"))


def test_stale_oof_digest_is_revalidated_before_model_fitting(oof):
    damaged = replace(oof)
    object.__setattr__(damaged, "content_digest", "0" * 64)
    code("META_OOF_BINDING_MISMATCH", lambda: fit_meta_candidate(damaged, run_id="damaged"))


def test_invalid_oof_source_lineage_cannot_reach_meta_fitting(oof):
    damaged = replace(oof)
    object.__setattr__(damaged, "rows", oof.rows[1:])
    code("OOF_ROW_BINDING_MISMATCH", lambda: fit_meta_candidate(damaged, run_id="damaged"))


def test_one_class_oof_outcomes_are_rejected_without_probability_fallback(dataset, oof):
    predicted_keys = {row.key for row in oof.rows}
    source = replace(dataset.train, samples=tuple(replace(sample, target=0) if sample.key in predicted_keys else sample
                                                  for sample in dataset.train.samples))
    one_class = generate_daily_oof(source, configuration(source), run_id="one-class-oof",
                                   training_config=oof.training_config)
    assert {row.target for row in one_class.rows} == {0}
    code("META_REQUIRES_TWO_CLASSES", lambda: fit_meta_candidate(one_class, run_id="one-class-meta"))


@pytest.mark.parametrize("change", ["missing", "string_keys", "wrong_kind"])
def test_missing_or_untyped_or_wrong_base_model_mapping_is_rejected(meta, batches, change):
    changed = dict(batches)
    if change == "missing":
        changed.pop(ModelKind.KNN)
        expected = "META_BASE_MODEL_SET_MISMATCH"
    elif change == "string_keys":
        changed = {kind.value: batch for kind, batch in changed.items()}
        expected = "META_BASE_MODEL_SET_MISMATCH"
    else:
        changed[ModelKind.KNN] = changed[ModelKind.DECISION_TREE]
        expected = "META_BASE_MODEL_VERSION_MISMATCH"
    code(expected, lambda: meta.predict(changed))


def test_wrong_model_version_is_explicit_even_if_a_batch_object_was_corrupted(meta, batches):
    batch = batches[ModelKind.KNN]
    manifest = replace(batch.manifest)
    object.__setattr__(manifest, "model_version", "2.0.0")
    changed = dict(batches)
    changed[ModelKind.KNN] = replace(batch, manifest=manifest)
    code("META_BASE_MODEL_VERSION_MISMATCH", lambda: meta.predict(changed))


@pytest.mark.parametrize("change", ["digest", "config", "schema"])
def test_final_base_models_must_bind_the_same_oof_outer_training_source(meta, batches, change):
    batch = batches[ModelKind.KNN]
    changed = {"train_digest": "0" * 64} if change == "digest" else (
        {"config": replace(batch.manifest.config, seed=123)} if change == "config" else {"schema_digest": "0" * 64})
    if change in ("digest", "schema"):
        code("TRAINING_BOUNDARY_BINDING_MISMATCH", lambda: replace(batch.manifest, **changed))
        # Preserve coverage of downstream consumers of legacy, unverified
        # manifests while bound factory evidence rejects at construction.
        changed["training_evidence"] = None
    mapping = dict(batches)
    mapping[ModelKind.KNN] = replace(batch, manifest=replace(batch.manifest, **changed))
    code("META_BASE_MODEL_VERSION_MISMATCH" if change == "schema" else "META_BASE_TRAINING_BINDING_MISMATCH",
         lambda: meta.predict(mapping))


@pytest.mark.parametrize("change", ["partition", "target", "snapshot", "count"])
def test_base_batches_must_align_exactly_on_partition_and_input_identity(meta, batches, change):
    batch = batches[ModelKind.KNN]
    row = batch.rows[0]
    if change == "partition":
        changed = replace(batch, partition_digest="0" * 64)
    elif change == "count":
        changed = replace(batch, rows=batch.rows[1:])
    else:
        changed_row = replace(row, **({"target": 1 - row.target} if change == "target" else {"input_snapshot_id": "0" * 64}))
        changed = replace(batch, rows=(changed_row,) + batch.rows[1:])
    mapping = dict(batches)
    mapping[ModelKind.KNN] = changed
    code("META_BASE_ALIGNMENT_MISMATCH", lambda: meta.predict(mapping))


def test_oof_fold_models_cannot_stand_in_for_final_full_train_base_models(dataset, oof, meta, batches):
    fold = oof.folds[0]
    prefix = dataset.train.subset(fold.train_keys)
    fold_candidates = fit_asm_candidates(prefix, run_id="fold-not-final", config=oof.training_config)
    mapping = {kind: candidate.predict(dataset.validation) for kind, candidate in fold_candidates.items()}
    code("META_BASE_TRAINING_BINDING_MISMATCH", lambda: meta.predict(mapping))


def test_invalid_run_ids_outputs_and_metadata_remain_guarded_and_immutable(oof, meta, batches):
    for run_id in ("", "x" * 129, None):
        code("INVALID_META_CONFIG", lambda: fit_meta_candidate(oof, run_id=run_id))
    result = meta.predict(batches)
    with pytest.raises(FrozenInstanceError):
        result.manifest.oof_digest = "0" * 64
    with pytest.raises(TypeError):
        meta.preprocessing_statistics["mean"] = ()
    code("INVALID_EVALUATION_INPUT", lambda: evaluate_meta_prediction_batch(batches[ModelKind.KNN]))
