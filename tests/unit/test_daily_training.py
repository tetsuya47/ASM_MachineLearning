"""Real sklearn execution over generated, in-memory software fixtures only."""

from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta, timezone
from statistics import median

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import DailyPanel, EvidenceClass
from asm_ml.features import FeatureConfig, build_daily_features
from asm_ml.forecasting.datasets import Partition, TemporalSplitConfig, build_temporal_dataset
from asm_ml.forecasting.training import ModelKind, TrainingConfig, fit_asm_candidates, fit_daily_candidate
from asm_ml.forecasting.evaluation import evaluate_prediction_batch
from unit.research_fixtures import UNIVERSE, normalized_row


def synthetic_dataset(*, warmup_policy="drop", count=48):
    sessions = tuple(date(2025, 1, 1) + timedelta(days=index) for index in range(count))
    records = tuple(normalized_row(symbol, session, 100 + index % 5 + index / 10)
                    for symbol in ("VIC", "VHM") for index, session in enumerate(sessions))
    panel = DailyPanel(records, UNIVERSE, {symbol: sessions for symbol in ("VIC", "VHM")},
                       EvidenceClass.SYNTHETIC, "synthetic-training")
    features = build_daily_features(panel, FeatureConfig(
        return_windows=(1,), sma_windows=(2,), ema_windows=(2,), rsi_window=2,
        macd_fast=1, macd_slow=2, macd_signal=1, bollinger_window=2,
        volatility_window=2, volume_change_windows=(1,), close_lags=(1,), return_lags=(1,)))
    first, second = sessions[count // 2], sessions[3 * count // 4]
    clock = lambda day: datetime(day.year, day.month, day.day, 9, 5, tzinfo=timezone.utc)
    return build_temporal_dataset(panel, features, TemporalSplitConfig(
        (clock(first), clock(second)), cutoff_dates=(first, second), warmup_policy=warmup_policy))


def code(expected, operation):
    with pytest.raises(ContractError) as error:
        operation()
    assert error.value.code == expected


@pytest.fixture(scope="module")
def dataset():
    return synthetic_dataset()


@pytest.fixture(scope="module")
def candidates(dataset):
    return fit_asm_candidates(dataset.train, run_id="synthetic-test-run")


def test_all_four_required_algorithms_execute_and_preserve_candidate_manifest(dataset, candidates):
    assert set(candidates) == set(ModelKind)
    for kind, candidate in candidates.items():
        manifest = candidate.manifest
        assert manifest.model_kind is kind
        assert manifest.train_digest == dataset.train.content_digest
        assert manifest.schema_digest == dataset.schema_digest
        assert manifest.acceptance_status == "OFFLINE_CANDIDATE"
        assert manifest.evidence_class is EvidenceClass.SYNTHETIC
        assert manifest.horizon == "1d"
        assert manifest.trained_through == max(sample.known_through for sample in dataset.train.samples)
        assert manifest.target_end_session == max(sample.target_end_session for sample in dataset.train.samples)
        assert set(manifest.dependency_versions) == {"numpy", "scikit-learn"}
        for partition in (dataset.validation, dataset.test):
            predictions = candidate.predict(partition)
            assert predictions.role is partition.role
            assert predictions.partition_digest == partition.content_digest
            assert predictions.status == "success"
            assert predictions.real_readiness_eligible is False
            assert [row.key for row in predictions.rows] == [sample.key for sample in partition.samples]
            assert [row.target for row in predictions.rows] == [sample.target for sample in partition.samples]
            assert all(0 <= row.probability_up <= 1 for row in predictions.rows)
            assert all(row.prediction == int(row.probability_up >= 0.5) for row in predictions.rows)
            assert [row.as_of for row in predictions.rows] == [sample.feature_decision_at for sample in partition.samples]


def test_imputer_and_scaler_fit_train_only_and_prediction_never_refits(dataset, candidates):
    expected = tuple(median(sample.values[index] for sample in dataset.train.samples)
                     for index in range(len(dataset.train.feature_names)))
    for candidate in candidates.values():
        before = dict(candidate.preprocessing_statistics)
        assert before["median"] == pytest.approx(expected)
        candidate.predict(dataset.validation)
        candidate.predict(dataset.test)
        assert dict(candidate.preprocessing_statistics) == before


def test_retained_missing_values_use_train_medians_only():
    dataset = synthetic_dataset(warmup_policy="retain")
    assert any(value is None for sample in dataset.train.samples for value in sample.values)
    candidate = fit_daily_candidate(dataset.train, ModelKind.LOGISTIC_REGRESSION, run_id="missing")
    expected = tuple(median(sample.values[index] for sample in dataset.train.samples if sample.values[index] is not None)
                     for index in range(len(dataset.train.feature_names)))
    assert candidate.preprocessing_statistics["median"] == pytest.approx(expected)
    assert candidate.predict(dataset.validation).rows


@pytest.mark.parametrize("kind", list(ModelKind))
def test_seeded_repeated_fit_has_identical_predictions_and_manifest(dataset, candidates, kind):
    again = fit_daily_candidate(dataset.train, kind, run_id="synthetic-test-run")
    assert again.manifest.content_digest == candidates[kind].manifest.content_digest
    assert again.predict(dataset.validation) == candidates[kind].predict(dataset.validation)


@pytest.mark.parametrize("role", [Partition.VALIDATION, Partition.TEST])
def test_holdouts_cannot_fit_any_model(dataset, role):
    code("OUTER_HOLDOUT_TRAINING_FORBIDDEN", lambda: fit_daily_candidate(
        dataset.partitions[role], ModelKind.DECISION_TREE, run_id="forbidden"))


@pytest.mark.parametrize("evidence", [EvidenceClass.REAL_MARKET, EvidenceClass.OFFLINE_DEVELOPMENT])
def test_non_synthetic_inputs_are_blocked_before_any_model_execution(dataset, evidence):
    code("REAL_DATA_EXECUTION_BLOCKED", lambda: fit_daily_candidate(
        replace(dataset.train, evidence_class=evidence), ModelKind.DECISION_TREE, run_id="blocked"))


def test_in_sample_predictions_and_relabelled_holdouts_are_rejected(dataset, candidates):
    candidate = candidates[ModelKind.DECISION_TREE]
    code("IN_SAMPLE_PREDICTION_FORBIDDEN", lambda: candidate.predict(dataset.train))
    # Replacing the partition role alone must not bypass the temporal guard.
    code("IN_SAMPLE_PREDICTION_FORBIDDEN", lambda: candidate.predict(replace(dataset.train, role=Partition.VALIDATION)))


def test_changed_schema_panel_and_series_identities_fail_closed(dataset, candidates):
    candidate = candidates[ModelKind.KNN]
    altered_config = replace(dataset.validation.feature_config, bollinger_std=3.0)
    code("MODEL_FEATURE_VERSION_MISMATCH", lambda: candidate.predict(replace(dataset.validation, feature_config=altered_config)))
    code("MODEL_DATASET_BINDING_MISMATCH", lambda: candidate.predict(replace(dataset.validation, dataset_id="other")))
    identities = {key: (*value[:3], "other-adjustment") for key, value in dataset.validation.series_identities.items()}
    code("MODEL_SERIES_MISMATCH", lambda: candidate.predict(replace(dataset.validation, series_identities=identities)))


def test_one_class_and_all_missing_training_features_fail_explicitly(dataset):
    one_class = dataset.train.subset(tuple(sample.key for sample in dataset.train.samples if sample.target == 1))
    code("TRAIN_REQUIRES_TWO_CLASSES", lambda: fit_daily_candidate(one_class, ModelKind.KNN, run_id="one-class"))
    missing = replace(dataset.train, samples=tuple(replace(sample, values=(None,) + sample.values[1:])
                                                 for sample in dataset.train.samples))
    code("ALL_MISSING_TRAIN_FEATURE", lambda: fit_daily_candidate(missing, ModelKind.DECISION_TREE, run_id="missing-column"))
    code("INSUFFICIENT_KNN_TRAINING_ROWS", lambda: fit_daily_candidate(
        dataset.train, ModelKind.KNN, run_id="knn", config=TrainingConfig(knn_neighbors=1000)))


@pytest.mark.parametrize("field,value", [("seed", True), ("knn_neighbors", 0), ("tree_max_depth", 65),
                                        ("forest_estimators", 513), ("logistic_max_iter", float("inf")),
                                        ("seed", 10**1000), ("schema_version", "2")])
def test_training_configuration_is_bounded_and_typed(field, value):
    code("INVALID_TRAINING_CONFIG", lambda: TrainingConfig(**{field: value}))


def test_invalid_model_kind_input_and_run_id_are_rejected(dataset):
    code("INVALID_TRAINING_INPUT", lambda: fit_daily_candidate("input.csv", ModelKind.KNN, run_id="no-file"))
    code("INVALID_TRAINING_CONFIG", lambda: fit_daily_candidate(dataset.train, "knn", run_id="kind"))
    code("INVALID_TRAINING_CONFIG", lambda: fit_daily_candidate(dataset.train, ModelKind.KNN, run_id=""))


def test_outputs_and_preprocessing_metadata_are_immutable(dataset, candidates):
    candidate = candidates[ModelKind.RANDOM_FOREST]
    with pytest.raises(TypeError):
        candidate.preprocessing_statistics["median"] = ()
    with pytest.raises(TypeError):
        candidate.manifest.dependency_versions["numpy"] = "changed"
    with pytest.raises(FrozenInstanceError):
        candidate.predict(dataset.validation).rows[0].probability_up = 0.5


def test_evaluation_binds_exact_candidate_and_reports_each_stock(dataset, candidates):
    for candidate in candidates.values():
        batch = candidate.predict(dataset.test)
        report = evaluate_prediction_batch(batch)
        assert report.prediction_digest == batch.content_digest
        assert report.model_manifest_digest == candidate.manifest.content_digest
        assert report.partition_role == "test"
        assert report.overall.sample_count == len(dataset.test.samples)
        assert set(report.by_symbol) == {"VIC", "VHM"}
        assert sum(item.sample_count for item in report.by_symbol.values()) == report.overall.sample_count
        assert report.real_readiness_eligible is False
        with pytest.raises(TypeError):
            report.by_symbol["VIC"] = report.overall


@pytest.mark.parametrize("change", [{"train_keys": ()}, {"train_digest": "wrong"}, {"trained_through": None},
                                    {"model_version": "2.0.0"}, {"dependency_versions": {}}])
def test_model_manifest_rejects_missing_or_incompatible_training_metadata(candidates, change):
    code("INVALID_MODEL_MANIFEST", lambda: replace(candidates[ModelKind.KNN].manifest, **change))


def test_model_failures_are_safe_errors_without_a_neutral_probability(dataset, candidates, monkeypatch):
    candidate = candidates[ModelKind.DECISION_TREE]
    def failed_predict(*args, **kwargs):
        raise RuntimeError("sensitive-internal-provider-payload")
    monkeypatch.setattr(candidate._pipeline, "predict_proba", failed_predict)
    with pytest.raises(ContractError) as error:
        candidate.predict(dataset.validation)
    assert error.value.code == "MODEL_PREDICTION_FAILED"
    assert "sensitive" not in str(error.value)


def test_candidate_cannot_wrap_an_arbitrary_estimator(candidates):
    from asm_ml.forecasting.training import OfflineCandidate
    code("UNTRUSTED_MODEL_CONSTRUCTION", lambda: OfflineCandidate(candidates[ModelKind.KNN].manifest, object(), ()))
