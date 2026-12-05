"""Actual synthetic acquisition through five fixed Daily baseline evaluations."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from enum import Enum
import json

import pytest

from asm_ml.forecasting.modeling import DailyModelingWorkflow, ModelingStatus
from unit.modeling_fixtures import make_source, modeling_request


@pytest.fixture(scope="module")
def modeled():
    source = make_source()
    request = modeling_request(source)
    result = DailyModelingWorkflow().execute(source, request)
    assert result.status is ModelingStatus.SUCCEEDED, result.error_codes
    return source, request, result


def _jsonable(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _metrics(metrics):
    return {
        "sample_count": metrics.sample_count,
        "class_counts": dict(metrics.class_distribution),
        "threshold": metrics.threshold,
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "roc_auc": metrics.roc_auc,
        "roc_auc_reason": metrics.roc_auc_reason,
        "precision_reason": metrics.precision_reason,
        "recall_reason": metrics.recall_reason,
        "f1_reason": metrics.f1_reason,
        "confusion_matrix": metrics.confusion_matrix,
    }


def test_real_offline_daily_workflow_evaluates_five_baselines_and_writes_actual_comparison(modeled, tmp_path):
    source, request, result = modeled
    assert result.labels is not None and result.features is not None and result.dataset is not None
    assert result.error_codes == ()
    assert len(result.candidates) == len(result.metadata) == len(result.predictions) == len(result.evaluations) == 5
    assert result.source_result_digest == source.content_digest
    expected_stocks = set(source.panel.universe.stock_tickers)
    assert len(expected_stocks) == 10
    assert len(source.panel.universe.market_indices) == 6
    split_info = {}
    for role in ("train", "validation", "test"):
        partition = getattr(result.dataset, role)
        assert {sample.symbol for sample in partition.samples} == expected_stocks
        counts = {str(target): sum(sample.target == target for sample in partition.samples) for target in (0, 1)}
        assert dict(result.class_counts[role]) == counts
        split_info[role] = {
            "sample_count": len(partition.samples), "class_counts": counts,
            "partition_digest": partition.content_digest,
            "first_session": min(sample.trading_date for sample in partition.samples).isoformat(),
            "last_session": max(sample.trading_date for sample in partition.samples).isoformat(),
            "feature_names": list(partition.feature_names),
        }
    models = {}
    for model_id, candidate in result.candidates.items():
        manifest = candidate.manifest
        assert manifest.train_digest == result.dataset.train.content_digest
        assert manifest.panel_digest == source.panel.content_digest
        assert manifest.trained_through <= request.training_recorded_at
        reports = {}
        for role in ("validation", "test"):
            partition = getattr(result.dataset, role)
            batch = result.predictions[model_id][role]
            report = result.evaluations[model_id][role]
            expected_keys = tuple(sample.key for sample in partition.samples)
            assert tuple(row.key for row in batch.rows) == expected_keys
            assert batch.partition_digest == report.partition_digest == partition.content_digest
            assert report.overall.sample_count == len(partition.samples)
            assert set(report.by_symbol) == expected_stocks
            assert sum(metric.sample_count for metric in report.by_symbol.values()) == report.overall.sample_count
            assert report.policy.threshold == report.overall.threshold == request.evaluation_policy.threshold == 0.5
            assert all(row.prediction == int(row.probability_up >= 0.5) for row in batch.rows)
            assert report.real_readiness_eligible is False and report.evidence_class == "synthetic"
            assert report.evaluation_as_of == request.evaluation_as_of
            assert max(sample.target_available_at for sample in partition.samples) <= report.evaluation_as_of
            assert not set(expected_keys).intersection(manifest.train_keys)
            reports[role] = {
                "overall": _metrics(report.overall),
                "by_ticker": {symbol: _metrics(metric) for symbol, metric in report.by_symbol.items()},
                "prediction_digest": report.prediction_digest,
                "evaluation_digest": report.content_digest,
            }
        metadata = result.metadata[model_id]
        models[model_id] = {
            "metadata": _jsonable({name: getattr(metadata, name) for name in (
                "model_id", "model_type", "model_version", "run_id",
                "dataset_id", "dataset_version", "feature_version", "schema_digest",
                "train_partition_digest", "pipeline_run_id", "pipeline_result_digest",
                "pipeline_input_digest", "training_recorded_at", "trained_through",
                "config", "manifest_digest", "evaluation_digests",
            )}),
            "dependency_versions": dict(manifest.dependency_versions),
            **reports,
        }
    comparison = {
        "evidence_class": "synthetic",
        "real_readiness_eligible": False,
        "selected_model_id": None,
        "dataset": {
            "dataset_id": source.request.dataset_id,
            "dataset_version": source.request.dataset_version,
            "pipeline_run_id": source.request.run_id,
            "pipeline_result_digest": source.content_digest,
            "panel_digest": source.panel.content_digest,
            "schema_digest": result.dataset.train.schema_digest,
        },
        "configuration": {
            "run_id": request.run_id,
            "training_recorded_at": request.training_recorded_at.isoformat(),
            "evaluation_as_of": request.evaluation_as_of.isoformat(),
            "feature_config": _jsonable(request.feature_config),
            "split_config": _jsonable(request.split_config),
            "training_config": _jsonable(request.training_config),
            "gradient_boosting_config": _jsonable(request.gradient_boosting_config),
            "evaluation_policy": _jsonable(request.evaluation_policy),
            "imbalance_policy": request.imbalance_policy,
        },
        "splits": split_info,
        "models": models,
    }
    artifact = tmp_path / "model-comparison.json"
    artifact.write_text(json.dumps(comparison, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    print(f"SYNTHETIC_MODEL_COMPARISON={artifact}")
    assert artifact.is_file()


def test_baseline_evaluation_is_descriptive_and_keeps_all_external_readiness_gates_closed(modeled):
    source, _, result = modeled
    assert result.summary["selected_model_id"] is None
    assert result.summary["selected_provider_id"] is None
    assert result.summary["data_readiness"] == "NOT_READY"
    assert result.summary["real_readiness_eligible"] is False
    assert result.summary["production_runtime"] == "BLOCKED"
    assert source.summary["real_dataset_acceptance"] == "NOT_VERIFIABLE"
    assert set(result.candidates) == {
        "asm_daily_logistic_regression", "asm_daily_knn", "asm_daily_decision_tree",
        "asm_daily_random_forest", "asm_daily_gradient_boosting",
    }
    assert all(set(reports) == {"validation", "test"} for reports in result.evaluations.values())
