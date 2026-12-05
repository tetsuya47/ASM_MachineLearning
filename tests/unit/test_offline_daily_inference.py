"""Unlabeled causal Daily inference with explicit synthetic artifact selection."""

from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import EvidenceClass
from asm_ml.features import MarketContextConfig, build_daily_features
from asm_ml.serving.offline_daily import DailyInferenceRequest, OfflineDailyInference
from unit.artifact_fixtures import (
    MODEL_IDS, artifact_models, assert_code, request_for, saved_artifacts,
)


def _changed_row(features, key, **changes):
    return replace(features, rows=tuple(replace(row, **changes) if row.key == key else row
                                        for row in features.rows))


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_valid_terminal_daily_prediction_uses_artifact_without_successor_label(saved_artifacts, model_id):
    import numpy as np

    reference = saved_artifacts.references[model_id]
    features = saved_artifacts.features
    request = request_for(reference, features)
    result = OfflineDailyInference(saved_artifacts.store).predict(features, request)
    row = features.by_key[request.symbol, request.trading_date]
    label = next(item for item in saved_artifacts.result.labels.rows if item.key == row.key)
    assert label.target is None and label.successor_provenance is None
    assert result.model_id == model_id and result.model_version == reference.model_version
    assert result.artifact_id == reference.artifact_id
    assert result.artifact_manifest_sha256 == reference.manifest_sha256
    assert result.input_dataset_id == features.dataset_id
    assert result.input_panel_digest == features.panel_digest
    assert result.feature_version == features.feature_version
    assert result.schema_digest == saved_artifacts.result.metadata[model_id].schema_digest
    assert result.symbol == request.symbol and result.trading_date == request.trading_date
    assert result.prediction_as_of == request.prediction_as_of
    assert result.source_record_ids == row.source_record_ids
    assert set(result.input_provenance.entries) == {(row.symbol, day) for day in row.source_sessions}
    assert result.input_provenance.completeness == "COMPLETE"
    expected = saved_artifacts.result.candidates[model_id]._pipeline.predict_proba(
        np.asarray([row.values], dtype=float))[0, 1]
    assert result.probability_up == pytest.approx(float(expected), abs=1e-12, rel=0)
    assert result.prediction == int(result.probability_up >= 0.5)
    assert result.status == "predicted_offline" and result.horizon == "1d"
    assert result.real_readiness_eligible is False
    assert result.production_readiness == "BLOCKED"


def test_same_artifact_input_and_request_are_reproducible(saved_artifacts):
    reference = saved_artifacts.references[MODEL_IDS[0]]
    request = request_for(reference, saved_artifacts.features)
    inference = OfflineDailyInference(saved_artifacts.store)
    first = inference.predict(saved_artifacts.features, request)
    second = inference.predict(saved_artifacts.features, request)
    assert first == second
    assert first.content_digest == second.content_digest


def test_prediction_reuses_saved_preprocessing_and_never_fits_or_resolves_other_model(saved_artifacts, monkeypatch):
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from asm_ml.forecasting import training
    from asm_ml.registry.candidates import CandidateRegistry

    def forbidden(*args, **kwargs):
        pytest.fail("Inference called training/refit/production resolution")
    for owner, name in ((Pipeline, "fit"), (SimpleImputer, "fit"), (StandardScaler, "fit"),
                        (training, "fit_daily_candidate"), (training, "fit_asm_candidates"),
                        (training, "fit_gradient_boosting_candidate"), (CandidateRegistry, "resolve_production")):
        monkeypatch.setattr(owner, name, forbidden)
    reference = saved_artifacts.references[MODEL_IDS[0]]
    request = request_for(reference, saved_artifacts.features)
    assert OfflineDailyInference(saved_artifacts.store).predict(saved_artifacts.features, request).model_id == reference.model_id
    missing = replace(reference, artifact_id="not-present")
    assert_code("ARTIFACT_MISSING", lambda: OfflineDailyInference(saved_artifacts.store).predict(
        saved_artifacts.features, replace(request, reference=missing)))


def test_missing_feature_is_rejected_instead_of_silent_imputation(saved_artifacts):
    features = saved_artifacts.features
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], features)
    row = features.by_key[request.symbol, request.trading_date]
    missing = _changed_row(features, row.key, values=(None,) + row.values[1:])
    assert_code("INFERENCE_MISSING_FEATURES", lambda: OfflineDailyInference(saved_artifacts.store).predict(missing, request))


@pytest.mark.parametrize("number", [float("nan"), float("inf"), -float("inf"), True, "1"])
def test_nonfinite_or_nonfloat_feature_cannot_enter_inference(saved_artifacts, number):
    features = saved_artifacts.features
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], features)
    row = features.by_key[request.symbol, request.trading_date]
    assert_code("INVALID_FEATURE_NUMBER", lambda: OfflineDailyInference(saved_artifacts.store).predict(
        _changed_row(features, row.key, values=(number,) + row.values[1:]), request))


def test_missing_column_cannot_enter_inference(saved_artifacts):
    features = saved_artifacts.features
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], features)
    row = features.by_key[request.symbol, request.trading_date]
    assert_code("INVALID_FEATURE_SCHEMA", lambda: OfflineDailyInference(saved_artifacts.store).predict(
        _changed_row(features, row.key, values=row.values[:-1]), request))


def test_feature_settings_with_unchanged_names_still_fail_schema_compatibility(saved_artifacts):
    features = saved_artifacts.features
    changed = build_daily_features(saved_artifacts.source.panel, replace(features.config, bollinger_std=3.0))
    assert changed.names == features.names
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], changed)
    assert_code("ARTIFACT_SCHEMA_MISMATCH", lambda: OfflineDailyInference(saved_artifacts.store).predict(changed, request))


def test_reordered_feature_names_are_rejected_by_existing_contract(saved_artifacts):
    features = saved_artifacts.features
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], features)
    assert_code("INVALID_FEATURE_SCHEMA", lambda: OfflineDailyInference(saved_artifacts.store).predict(
        replace(features, names=tuple(reversed(features.names))), request))


def test_mutated_feature_snapshot_digest_is_revalidated(saved_artifacts):
    features = replace(saved_artifacts.features)
    object.__setattr__(features, "content_digest", "0" * 64)
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], features)
    assert_code("INFERENCE_INPUT_BINDING_MISMATCH", lambda: OfflineDailyInference(saved_artifacts.store).predict(features, request))


@pytest.mark.parametrize("evidence", [EvidenceClass.REAL_MARKET, EvidenceClass.OFFLINE_DEVELOPMENT])
def test_non_synthetic_evidence_is_blocked(saved_artifacts, evidence):
    features = replace(saved_artifacts.features, evidence_class=evidence)
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], features)
    assert_code("REAL_DATA_EXECUTION_BLOCKED", lambda: OfflineDailyInference(saved_artifacts.store).predict(features, request))


def test_absent_stock_session_is_explicit(saved_artifacts):
    features = saved_artifacts.features
    reference = saved_artifacts.references[MODEL_IDS[0]]
    present = request_for(reference, features)
    request = replace(present, trading_date=present.trading_date + timedelta(days=1),
                      prediction_as_of=present.prediction_as_of + timedelta(days=1))
    assert_code("INFERENCE_INPUT_MISSING", lambda: OfflineDailyInference(saved_artifacts.store).predict(features, request))


def test_unknown_availability_remains_unknown_and_cannot_predict(saved_artifacts):
    features = saved_artifacts.features
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], features)
    row = features.by_key[request.symbol, request.trading_date]
    source = replace(row.source_provenance[-1], available_at=None, availability_basis=None,
                     availability_evidence=None)
    lineage = replace(row.source_lineages[-1], provenance=source)
    changed = _changed_row(features, row.key, source_provenance=row.source_provenance[:-1] + (source,),
                           source_lineages=row.source_lineages[:-1] + (lineage,), available_at=None)
    assert_code("INFERENCE_AVAILABILITY_UNKNOWN", lambda: OfflineDailyInference(saved_artifacts.store).predict(changed, request))


def test_future_feature_availability_or_retrieval_cannot_predict(saved_artifacts):
    features = saved_artifacts.features
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], features)
    row = features.by_key[request.symbol, request.trading_date]
    early = replace(request, prediction_as_of=row.available_at - timedelta(seconds=1))
    assert_code("INFERENCE_FUTURE_INPUT", lambda: OfflineDailyInference(saved_artifacts.store).predict(features, early))


def test_future_declared_finality_cannot_hide_behind_old_availability(saved_artifacts):
    features = saved_artifacts.features
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], features)
    row = features.by_key[request.symbol, request.trading_date]
    lineage = replace(row.source_lineages[-1], finalized_at=request.prediction_as_of + timedelta(seconds=1))
    changed = _changed_row(features, row.key, source_lineages=row.source_lineages[:-1] + (lineage,))
    assert_code("INFERENCE_FUTURE_INPUT", lambda: OfflineDailyInference(saved_artifacts.store).predict(changed, request))


def test_stale_current_observation_is_not_refreshed_by_prediction_time(saved_artifacts):
    features = saved_artifacts.features
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], features, max_feature_age=timedelta(minutes=1))
    assert_code("INFERENCE_STALE_INPUT", lambda: OfflineDailyInference(saved_artifacts.store).predict(features, request))


def test_training_sample_is_not_a_future_forecast(saved_artifacts):
    features = saved_artifacts.features
    sample = saved_artifacts.result.dataset.train.samples[-1]
    row = features.by_key[sample.key]
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], features,
                          symbol=row.symbol, trading_date=row.trading_date,
                          prediction_as_of=max(row.available_at, row.latest_retrieved_at) + timedelta(minutes=15))
    assert_code("IN_SAMPLE_PREDICTION_FORBIDDEN", lambda: OfflineDailyInference(saved_artifacts.store).predict(features, request))


@pytest.mark.parametrize("change", [
    {"symbol": "VNINDEX"}, {"symbol": "OTHER"}, {"max_feature_age": timedelta(0)},
    {"max_feature_age": timedelta(days=32)}, {"max_feature_age": 3600},
    {"request_id": ""}, {"request_id": "x" * 129}, {"reference": "latest"},
])
def test_request_requires_explicit_compatible_daily_identity(saved_artifacts, change):
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], saved_artifacts.features)
    assert_code("INVALID_INFERENCE_REQUEST", lambda: replace(request, **change))


def test_naive_or_wrong_session_clock_is_rejected(saved_artifacts):
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], saved_artifacts.features)
    assert_code("INVALID_CONTEXT_CUTOFF", lambda: replace(request, prediction_as_of=request.prediction_as_of.replace(tzinfo=None)))
    assert_code("INVALID_CONTEXT_CUTOFF", lambda: replace(request, prediction_as_of=request.prediction_as_of + timedelta(days=1)))


@pytest.mark.parametrize("value", [None, {}, "features"])
def test_untyped_features_do_not_load_an_artifact(saved_artifacts, value, monkeypatch):
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], saved_artifacts.features)
    monkeypatch.setattr(saved_artifacts.store, "load", lambda *args, **kwargs: pytest.fail("Untyped input reached artifact loader"))
    assert_code("REAL_DATA_EXECUTION_BLOCKED", lambda: OfflineDailyInference(saved_artifacts.store).predict(value, request))


def test_invalid_output_is_not_returned_as_neutral_probability(saved_artifacts, monkeypatch):
    import numpy as np

    reference = saved_artifacts.references[MODEL_IDS[0]]
    loaded = saved_artifacts.store.load(reference)
    monkeypatch.setattr(loaded._pipeline, "predict_proba", lambda value: np.asarray([[0.1, float("nan")]]))
    monkeypatch.setattr(saved_artifacts.store, "load", lambda *args, **kwargs: loaded)
    request = request_for(reference, saved_artifacts.features)
    assert_code("INVALID_MODEL_OUTPUT", lambda: OfflineDailyInference(saved_artifacts.store).predict(saved_artifacts.features, request))


def test_prediction_failure_has_explicit_error_and_no_fallback(saved_artifacts, monkeypatch):
    reference = saved_artifacts.references[MODEL_IDS[0]]
    loaded = saved_artifacts.store.load(reference)
    def fail(value):
        raise RuntimeError("Synthetic estimator failure")
    monkeypatch.setattr(loaded._pipeline, "predict_proba", fail)
    calls = []
    def load(ref, **kwargs):
        calls.append(ref)
        return loaded
    monkeypatch.setattr(saved_artifacts.store, "load", load)
    request = request_for(reference, saved_artifacts.features)
    assert_code("MODEL_PREDICTION_FAILED", lambda: OfflineDailyInference(saved_artifacts.store).predict(saved_artifacts.features, request))
    assert calls == [reference]


@pytest.mark.parametrize("component", ["numeric_tail", "dependency_names"])
def test_joined_context_columns_bind_exact_declared_dependencies_before_loading(saved_artifacts, monkeypatch, component):
    source = saved_artifacts.source
    config = replace(saved_artifacts.features.config, market_context=MarketContextConfig())
    cutoffs = {(row.symbol, row.trading_date): row.retrieved_at for row in source.panel.records
               if row.symbol in source.panel.universe.stock_tickers}
    features = build_daily_features(source.panel, config, prediction_as_of=cutoffs)
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], features)
    row = features.by_key[request.symbol, request.trading_date]
    request = replace(request, prediction_as_of=row.prediction_as_of)
    if component == "numeric_tail":
        altered = _changed_row(features, row.key, values=row.values[:-1] + (row.values[-1] + 1.0,))
    else:
        dependencies = (replace(row.context_dependencies[0], feature_names=("sma_2",)),) + row.context_dependencies[1:]
        altered = _changed_row(features, row.key, context_dependencies=dependencies)
    monkeypatch.setattr(saved_artifacts.store, "load", lambda *args, **kwargs: pytest.fail("Unbound context reached artifact loader"))
    assert_code("INFERENCE_CONTEXT_BINDING_MISMATCH", lambda: OfflineDailyInference(saved_artifacts.store).predict(altered, request))


def test_stock_provider_identity_cannot_change_after_training(saved_artifacts):
    features = saved_artifacts.features
    rows = []
    for row in features.rows:
        if row.symbol != "VIC":
            rows.append(row)
            continue
        provenance = tuple(replace(source, provider_id="other-synthetic-provider")
                           for source in row.source_provenance)
        lineages = tuple(replace(lineage, identity=replace(lineage.identity, provider_id=source.provider_id),
                                 provenance=source)
                         for lineage, source in zip(row.source_lineages, provenance))
        rows.append(replace(row, source_provenance=provenance, source_lineages=lineages))
    altered = replace(features, rows=tuple(rows))
    request = request_for(saved_artifacts.references[MODEL_IDS[0]], altered)
    assert_code("MODEL_SERIES_MISMATCH", lambda: OfflineDailyInference(saved_artifacts.store).predict(altered, request))
