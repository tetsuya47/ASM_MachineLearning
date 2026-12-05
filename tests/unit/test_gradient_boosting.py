"""Supplemental Gradient Boosting over independent in-memory synthetic data."""

from dataclasses import FrozenInstanceError, replace
from statistics import median

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import EvidenceClass
from asm_ml.forecasting.datasets import Partition
from asm_ml.forecasting.evaluation import evaluate_prediction_batch
from asm_ml.forecasting.training import (
    GradientBoostingConfig, ModelKind, SupplementalModelKind, TrainingConfig,
    fit_daily_candidate, fit_gradient_boosting_candidate,
)
from unit.test_daily_training import synthetic_dataset


@pytest.fixture(scope="module")
def dataset():
    return synthetic_dataset()


@pytest.fixture(scope="module")
def candidate(dataset):
    return fit_gradient_boosting_candidate(
        dataset.train, run_id="synthetic-gradient-boosting",
        config=GradientBoostingConfig(n_estimators=6, max_depth=2),
    )


def _code(expected, operation):
    with pytest.raises(ContractError) as error:
        operation()
    assert error.value.code == expected


def test_supplemental_model_preserves_the_four_mandatory_model_kinds(dataset):
    assert tuple(kind.value for kind in ModelKind) == (
        "logistic_regression", "knn", "decision_tree", "random_forest",
    )
    assert tuple(SupplementalModelKind) == (SupplementalModelKind.GRADIENT_BOOSTING,)
    _code("INVALID_TRAINING_CONFIG", lambda: fit_daily_candidate(
        dataset.train, SupplementalModelKind.GRADIENT_BOOSTING, run_id="not-asm-four"))


def test_gradient_boosting_predicts_bound_heldout_rows_with_offline_manifest(dataset, candidate):
    manifest = candidate.manifest
    assert manifest.model_kind is SupplementalModelKind.GRADIENT_BOOSTING
    assert manifest.model_id == "asm_daily_gradient_boosting"
    assert manifest.model_version == "1.0.0"
    assert manifest.config == GradientBoostingConfig(n_estimators=6, max_depth=2)
    assert manifest.train_digest == dataset.train.content_digest
    assert manifest.training_evidence.source_partition.content_digest == dataset.train.content_digest
    assert manifest.trained_through == max(sample.known_through for sample in dataset.train.samples)
    assert manifest.acceptance_status == "OFFLINE_CANDIDATE"
    assert manifest.evidence_class is EvidenceClass.SYNTHETIC and manifest.horizon == "1d"
    for partition in (dataset.validation, dataset.test):
        predictions = candidate.predict(partition)
        assert predictions.partition_digest == partition.content_digest
        assert predictions.role is partition.role and predictions.status == "success"
        assert tuple(row.key for row in predictions.rows) == tuple(sample.key for sample in partition.samples)
        assert tuple(row.target for row in predictions.rows) == tuple(sample.target for sample in partition.samples)
        assert all(0 <= row.probability_up <= 1 for row in predictions.rows)
        assert all(row.prediction == int(row.probability_up >= 0.5) for row in predictions.rows)
        assert predictions.real_readiness_eligible is False
        report = evaluate_prediction_batch(predictions)
        assert report.model_manifest_digest == manifest.content_digest
        assert report.overall.sample_count == len(partition.samples)


def test_preprocessing_statistics_are_fitted_only_on_train_and_never_refit(dataset, candidate):
    expected = tuple(median(sample.values[index] for sample in dataset.train.samples)
                     for index in range(len(dataset.train.feature_names)))
    before = dict(candidate.preprocessing_statistics)
    assert before["median"] == pytest.approx(expected)
    candidate.predict(dataset.validation)
    candidate.predict(dataset.test)
    assert dict(candidate.preprocessing_statistics) == before


def test_retained_missing_features_use_only_train_medians():
    dataset = synthetic_dataset(warmup_policy="retain")
    candidate = fit_gradient_boosting_candidate(
        dataset.train, run_id="synthetic-missing", config=GradientBoostingConfig(n_estimators=3))
    expected = tuple(median(sample.values[index] for sample in dataset.train.samples if sample.values[index] is not None)
                     for index in range(len(dataset.train.feature_names)))
    assert any(value is None for sample in dataset.train.samples for value in sample.values)
    assert candidate.preprocessing_statistics["median"] == pytest.approx(expected)
    assert candidate.predict(dataset.validation).rows


def test_seeded_repeated_fit_reproduces_manifest_and_predictions(dataset, candidate):
    repeated = fit_gradient_boosting_candidate(
        dataset.train, run_id=candidate.manifest.run_id, config=candidate.manifest.config)
    assert repeated.manifest.content_digest == candidate.manifest.content_digest
    assert repeated.predict(dataset.validation) == candidate.predict(dataset.validation)
    another_run = fit_gradient_boosting_candidate(
        dataset.train, run_id="different-run", config=candidate.manifest.config)
    assert another_run.manifest.content_digest != candidate.manifest.content_digest


@pytest.mark.parametrize("role", [Partition.VALIDATION, Partition.TEST])
def test_holdout_partitions_cannot_fit_the_supplemental_model(dataset, role):
    _code("OUTER_HOLDOUT_TRAINING_FORBIDDEN", lambda: fit_gradient_boosting_candidate(
        dataset.partitions[role], run_id="forbidden"))


@pytest.mark.parametrize("evidence", [EvidenceClass.REAL_MARKET, EvidenceClass.OFFLINE_DEVELOPMENT])
def test_non_synthetic_evidence_is_blocked(dataset, evidence):
    _code("REAL_DATA_EXECUTION_BLOCKED", lambda: fit_gradient_boosting_candidate(
        replace(dataset.train, evidence_class=evidence), run_id="forbidden"))


def test_single_class_and_all_missing_training_features_fail_closed(dataset):
    single_class = dataset.train.subset(tuple(sample.key for sample in dataset.train.samples if sample.target == 1))
    _code("TRAIN_REQUIRES_TWO_CLASSES", lambda: fit_gradient_boosting_candidate(single_class, run_id="single-class"))
    missing = replace(dataset.train, samples=tuple(
        replace(sample, values=(None,) + sample.values[1:]) for sample in dataset.train.samples))
    _code("ALL_MISSING_TRAIN_FEATURE", lambda: fit_gradient_boosting_candidate(missing, run_id="missing"))


def test_in_sample_and_incompatible_heldout_inputs_are_rejected(dataset, candidate):
    _code("IN_SAMPLE_PREDICTION_FORBIDDEN", lambda: candidate.predict(dataset.train))
    _code("IN_SAMPLE_PREDICTION_FORBIDDEN", lambda: candidate.predict(replace(dataset.train, role=Partition.VALIDATION)))
    _code("MODEL_DATASET_BINDING_MISMATCH", lambda: candidate.predict(replace(dataset.validation, dataset_id="other")))
    changed = replace(dataset.validation.feature_config, bollinger_std=3.0)
    _code("MODEL_FEATURE_VERSION_MISMATCH", lambda: candidate.predict(replace(dataset.validation, feature_config=changed)))


@pytest.mark.parametrize(("field", "value"), [
    ("seed", True), ("seed", -1), ("seed", 2**32),
    ("n_estimators", 0), ("n_estimators", 513), ("n_estimators", 1.0),
    ("max_depth", 0), ("max_depth", 65), ("max_depth", None),
    ("min_samples_leaf", 0), ("min_samples_leaf", 1001), ("min_samples_leaf", True),
    ("learning_rate", 0), ("learning_rate", -0.1), ("learning_rate", 1.1),
    ("learning_rate", float("nan")), ("learning_rate", float("inf")),
    ("learning_rate", True), ("learning_rate", "0.1"), ("learning_rate", 10**1000),
    ("schema_version", "2.0.0"),
])
def test_gradient_boosting_config_is_finite_typed_and_bounded(field, value):
    _code("INVALID_TRAINING_CONFIG", lambda: GradientBoostingConfig(**{field: value}))


def test_configuration_is_frozen_and_defaults_are_explicit():
    config = GradientBoostingConfig()
    assert (config.seed, config.n_estimators, config.max_depth, config.learning_rate,
            config.min_samples_leaf, config.schema_version) == (42, 32, 3, 0.1, 1, "1.0.0")
    with pytest.raises(FrozenInstanceError):
        config.seed = 1


@pytest.mark.parametrize("config", [TrainingConfig(), {}, "default"])
def test_only_exact_supplemental_config_is_accepted(dataset, config):
    _code("INVALID_TRAINING_CONFIG", lambda: fit_gradient_boosting_candidate(
        dataset.train, run_id="wrong-config", config=config))


@pytest.mark.parametrize("run_id", ["", " " * 3, "r" * 129, None])
def test_invalid_run_identity_is_rejected(dataset, run_id):
    _code("INVALID_TRAINING_CONFIG", lambda: fit_gradient_boosting_candidate(dataset.train, run_id=run_id))


def test_manifest_rejects_crossed_model_kind_configuration_pairs(candidate):
    _code("INVALID_MODEL_MANIFEST", lambda: replace(candidate.manifest, config=TrainingConfig()))
    _code("INVALID_MODEL_MANIFEST", lambda: replace(
        candidate.manifest, model_kind=ModelKind.RANDOM_FOREST, model_id="asm_daily_random_forest"))
    _code("INVALID_MODEL_MANIFEST", lambda: replace(candidate.manifest, model_kind="gradient_boosting"))


def test_supplemental_manifest_and_outputs_keep_existing_immutability(candidate, dataset):
    with pytest.raises(TypeError):
        candidate.manifest.dependency_versions["numpy"] = "changed"
    with pytest.raises(TypeError):
        candidate.preprocessing_statistics["median"] = ()
    with pytest.raises(FrozenInstanceError):
        candidate.predict(dataset.validation).rows[0].probability_up = 0.5


def test_prediction_failure_uses_safe_existing_error_without_fabricated_probability(dataset, candidate, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic-internal-diagnostic")
    monkeypatch.setattr(candidate._pipeline, "predict_proba", fail)
    with pytest.raises(ContractError) as error:
        candidate.predict(dataset.validation)
    assert error.value.code == "MODEL_PREDICTION_FAILED"
    assert "synthetic-internal-diagnostic" not in str(error.value)
