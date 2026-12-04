"""Cross-module research contracts; all observations are generated test fixtures."""

import builtins
from dataclasses import FrozenInstanceError, replace
from datetime import date, timedelta
import socket

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import DailyPanel, EvidenceClass
from asm_ml.features import FeatureConfig, build_daily_features
from asm_ml.forecasting import generate_daily_labels
from asm_ml.forecasting import (
    ModelKind, fit_asm_candidates, evaluate_prediction_batch,
    TrainingConfig, generate_daily_oof, fit_meta_candidate, evaluate_meta_prediction_batch,
)
from asm_ml.research import summarize_daily_panel
from unit.research_fixtures import UNIVERSE, normalized_row


def _panel(count=10):
    sessions = tuple(date(2025, 1, 1) + timedelta(days=i) for i in range(count))
    # This explicit sequence is a synthetic calendar, not real exchange sessions.
    rows = tuple(normalized_row(symbol, session, 100 + (i % 3) + i / 10)
                 for symbol in ("VIC", "VNINDEX") for i, session in enumerate(sessions))
    return DailyPanel(rows, UNIVERSE, {s: sessions for s in ("VIC", "VNINDEX")},
                      EvidenceClass.SYNTHETIC, "synthetic-contract-panel")


def _config():
    return FeatureConfig(
        return_windows=(1,), sma_windows=(2,), ema_windows=(2,), rsi_window=2,
        macd_fast=2, macd_slow=3, macd_signal=2, bollinger_window=2,
        volatility_window=2, volume_change_windows=(1,), close_lags=(1,), return_lags=(1,),
    )


def test_panel_labels_features_share_identity_without_granting_acceptance():
    panel = _panel()
    labels = generate_daily_labels(panel)
    features = build_daily_features(panel, _config())
    assert labels.panel_digest == features.panel_digest == panel.content_digest
    assert labels.dataset_id == features.dataset_id == panel.dataset_id
    assert labels.evidence_class is features.evidence_class is EvidenceClass.SYNTHETIC
    assert {row.symbol for row in labels.rows} == {"VIC"}
    assert {row.symbol for row in features.rows} == {"VIC", "VNINDEX"}
    assert {row.key for row in labels.rows} <= {row.key for row in features.rows}
    assert panel.real_readiness_eligible is labels.real_readiness_eligible is features.real_readiness_eligible is False


def test_research_transforms_do_not_open_files_or_network(monkeypatch):
    panel = _panel()

    def forbidden(*args, **kwargs):
        pytest.fail("Research transforms must remain pure in-memory operations")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    labels = generate_daily_labels(panel)
    features = build_daily_features(panel, _config())
    assert labels.labeled and features.rows


@pytest.mark.parametrize("operation", [generate_daily_labels, build_daily_features])
def test_research_transform_rejects_a_path_instead_of_loading_it(operation):
    with pytest.raises(ContractError):
        operation("not-a-dataset-file.csv")


def test_appending_future_records_changes_no_prior_feature_values_or_completed_labels():
    full = _panel()
    prefix = replace(full, records=tuple(row for row in full.records
                                        if row.trading_date <= full.sessions["VIC"][4]))
    early_features = build_daily_features(prefix, _config())
    later_features = build_daily_features(full, _config())
    values = {row.key: row.values for row in later_features.rows}
    assert all(row.values == values[row.key] for row in early_features.rows)
    early_labels = generate_daily_labels(prefix)
    later_labels = {row.key: row for row in generate_daily_labels(full).rows}
    assert early_labels.rows[-1].target is None
    assert all(row == later_labels[row.key] for row in early_labels.labeled)


def test_feature_metadata_never_references_another_instrument_or_future_observation():
    panel = _panel()
    features = build_daily_features(panel, _config())
    for row in features.rows:
        allowed = {source.provenance.source_record_id for source in panel.records
                   if source.symbol == row.symbol and source.trading_date <= row.trading_date}
        assert set(row.source_record_ids) <= allowed
        assert row.input_end_session == row.trading_date


def test_research_outputs_are_immutable_and_deterministic():
    panel = _panel()
    first = build_daily_features(panel, _config())
    second = build_daily_features(panel, _config())
    assert first.content_digest == second.content_digest
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        first.rows[0].values = (999.0,)


def test_eda_labels_and_features_bind_the_same_panel_without_changing_it():
    panel = _panel()
    before = panel.content_digest
    eda = summarize_daily_panel(panel)
    features, labels = build_daily_features(panel, _config()), generate_daily_labels(panel)
    assert eda.panel_digest == features.panel_digest == labels.panel_digest == before
    assert eda.dataset_id == panel.dataset_id
    assert eda.real_readiness_eligible is False
    assert panel.content_digest == before
    assert {series.symbol for series in eda.series} == {"VIC", "VNINDEX"}


def test_synthetic_dataset_all_asm_models_and_metrics_integrate_without_promoting_readiness():
    from unit.test_daily_training import synthetic_dataset

    dataset = synthetic_dataset()
    models = fit_asm_candidates(dataset.train, run_id="synthetic-contract")
    assert set(models) == set(ModelKind)
    for model in models.values():
        predictions = model.predict(dataset.validation)
        report = evaluate_prediction_batch(predictions)
        assert report.overall.sample_count == len(dataset.validation.samples)
        assert report.prediction_digest == predictions.content_digest
        assert report.model_manifest_digest == model.manifest.content_digest
        assert report.real_readiness_eligible is dataset.real_readiness_eligible is False
        assert model.manifest.acceptance_status == "OFFLINE_CANDIDATE"


def test_synthetic_oof_meta_and_final_models_form_one_bound_heldout_workflow():
    from unit.test_daily_oof import configuration
    from unit.test_daily_training import synthetic_dataset

    dataset = synthetic_dataset(count=64)
    config = TrainingConfig(forest_estimators=4)
    oof = generate_daily_oof(dataset.train, configuration(dataset.train), run_id="contract-oof", training_config=config)
    meta = fit_meta_candidate(oof, run_id="contract-meta")
    final_models = fit_asm_candidates(dataset.train, run_id="contract-final-base", config=config)
    predictions = meta.predict({kind: model.predict(dataset.validation) for kind, model in final_models.items()})
    report = evaluate_meta_prediction_batch(predictions)
    assert predictions.manifest.oof_digest == oof.content_digest
    assert predictions.partition_digest == dataset.validation.content_digest
    assert report.prediction_digest == predictions.content_digest
    assert report.overall.sample_count == len(dataset.validation.samples)
    assert report.real_readiness_eligible is False
