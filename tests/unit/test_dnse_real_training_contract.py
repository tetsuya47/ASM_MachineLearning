"""Offline synthetic contract tests for dnse_real_training.py."""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from asm_ml.core.errors import ContractError
from asm_ml.forecasting.dnse_real_training import (
    OOF_STACKING_NAME,
    RealDNSEArtifactPredictor,
    SELECTION_CRITERION_ID,
    SELECTION_CRITERION_LABEL,
    _evaluate_predictions,
    _selection_score_key,
    train_and_save_dnse_models,
)


def _trading_dates(count: int) -> list[str]:
    out: list[str] = []
    cur = date(2023, 1, 2)
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _create_synthetic_dnse_workspace(tmp_path: Path, n_days: int = 240) -> tuple[Path, Path, Path]:
    data_dir = tmp_path / "dnse"
    indices_dir = data_dir / "indices"
    config_dir = tmp_path / "configs"
    artifacts_dir = tmp_path / "artifacts"
    indices_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)

    stocks = ["AAA", "BBB", "CCC"]
    indices = ["VNINDEX", "VN30"]
    (config_dir / "universe.yaml").write_text(
        json.dumps(
            {
                "instruments": (
                    [{"ticker": s, "role": "prediction_target"} for s in stocks]
                    + [{"ticker": i, "role": "market_context"} for i in indices]
                )
            }
        ),
        encoding="utf-8",
    )

    dates = _trading_dates(n_days)
    rng = np.random.default_rng(42)

    stocks_db = data_dir / "market_data.sqlite"
    with sqlite3.connect(stocks_db) as conn:
        conn.execute(
            """
            CREATE TABLE daily_ohlcv (
                symbol TEXT NOT NULL,
                trading_date TEXT NOT NULL,
                open REAL, high REAL, low REAL, close REAL, volume REAL,
                PRIMARY KEY (symbol, trading_date)
            )
            """
        )
        for s_idx, sym in enumerate(stocks):
            price = 20.0 + s_idx * 5.0
            for d_i, d_str in enumerate(dates):
                drift = 0.002 if (d_i + s_idx) % 3 == 0 else -0.0025
                ret = drift + float(rng.normal(0.0, 0.012))
                close_p = max(5.0, price * (1.0 + ret))
                open_p = price * (1.0 + float(rng.normal(0.0, 0.003)))
                high_p = max(open_p, close_p) * 1.01
                low_p = min(open_p, close_p) * 0.99
                vol = float(100_000 + rng.integers(0, 50_000))
                conn.execute(
                    "INSERT INTO daily_ohlcv VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (sym, d_str, open_p, high_p, low_p, close_p, vol),
                )
                price = close_p

    indices_db = indices_dir / "market_data.sqlite"
    with sqlite3.connect(indices_db) as conn:
        conn.execute(
            """
            CREATE TABLE daily_ohlcv (
                symbol TEXT NOT NULL,
                trading_date TEXT NOT NULL,
                open REAL, high REAL, low REAL, close REAL, volume REAL,
                PRIMARY KEY (symbol, trading_date)
            )
            """
        )
        for i_idx, idx_sym in enumerate(indices):
            price = 1000.0 + i_idx * 100.0
            for d_str in dates:
                close_p = max(100.0, price * (1.0 + float(rng.normal(0.0, 0.008))))
                conn.execute(
                    "INSERT INTO daily_ohlcv VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (idx_sym, d_str, price, max(price, close_p) * 1.005, min(price, close_p) * 0.995, close_p, 1e7),
                )
                price = close_p

    return data_dir, config_dir, artifacts_dir


def test_evaluate_predictions_reports_full_metrics_and_majority_baseline():
    y_true = np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)
    prob_up = np.array([0.1, 0.2, 0.6, 0.3, 0.8, 0.4], dtype=np.float64)
    res = _evaluate_predictions(y_true, prob_up, threshold=0.50, majority_class=0)

    assert res["sample_count"] == 6
    assert res["coverage"] == 1.0
    assert res["threshold"] == 0.5
    assert res["majority_class_from_train"] == 0
    assert res["majority_baseline_accuracy"] == round(4 / 6, 4)
    assert res["confusion_matrix"] == [[3, 1], [1, 1]]
    assert res["balanced_accuracy"] == round(0.5 * (3 / 4 + 1 / 2), 4)
    assert res["class_0_metrics"]["support"] == 4
    assert res["class_1_metrics"]["support"] == 2
    assert res["macro_f1"] > 0.0
    assert res["pr_auc"] is not None
    assert res["log_loss"] > 0.0
    assert res["brier_score"] >= 0.0
    assert res["expected_calibration_error"] is not None


def test_synthetic_end_to_end_contracts_walk_forward_oof_and_provenance(tmp_path):
    data_dir, config_dir, artifacts_dir = _create_synthetic_dnse_workspace(tmp_path, n_days=240)
    summary = train_and_save_dnse_models(
        data_dir=data_dir,
        config_dir=config_dir,
        artifacts_dir=artifacts_dir,
    )
    assert summary.tickers_trained == ("AAA", "BBB", "CCC")

    reg = json.loads((artifacts_dir / "registry.json").read_text(encoding="utf-8"))
    report_md = (artifacts_dir / "training_report.md").read_text(encoding="utf-8")

    # Provenance & readiness limits remain explicitly bounded
    assert reg["data_readiness_status"] == "NOT_READY"
    assert reg["provider_permission_status"] == "NEEDS_PROVIDER_CONFIRMATION"
    assert reg["runtime_gate_status"] == "BLOCKED"
    assert reg["real_readiness_eligible"] is False
    assert reg["holdout_status"] == "CONSUMED_PRIOR_ITERATIONS"
    assert reg["selection_criterion_id"] == SELECTION_CRITERION_ID
    assert reg["selection_criterion"] == SELECTION_CRITERION_LABEL
    assert SELECTION_CRITERION_LABEL in report_md
    assert "NOT_READY" in report_md

    for sym in summary.tickers_trained:
        ev = json.loads((artifacts_dir / sym / "evaluation.json").read_text(encoding="utf-8"))
        assert ev["selection_criterion_id"] == SELECTION_CRITERION_ID
        assert ev["selected_model_selection_basis"] == SELECTION_CRITERION_LABEL
        assert ev["real_readiness_eligible"] is False
        assert ev["coverage"] == 1.0

        # Model selection must match Walk-Forward + Validation _selection_score_key (never Test!)
        eligible_roles = (
            {"ASM Core", "Phase 3/4 Supplemental", "Phase 3/6 OOF Meta-Model"}
            if ev["oof_stacking_status"] == "valid_mode_aligned_oof"
            else {"ASM Core", "Phase 3/4 Supplemental"}
        )
        val_candidates = [m for m in ev["validation_models"] if m["role"] in eligible_roles]
        expected_selected = max(val_candidates, key=_selection_score_key)["model"]
        assert ev["selected_model_name"] == expected_selected

        # Walk-forward folds must be chronological with train_end < val_start
        assert len(ev["walk_forward_folds"]) >= 1
        for fold in ev["walk_forward_folds"]:
            assert fold["train_end"] < fold["val_start"] <= fold["val_end"]

        # OOF stacking artifact must record base_source_modes matching base artifacts
        if ev["oof_stacking_status"] == "valid_mode_aligned_oof":
            oof_doc = json.loads((artifacts_dir / sym / "asm_daily_oof_stacking.json").read_text(encoding="utf-8"))
            modes = oof_doc["pipeline"]["base_source_modes"]
            assert set(modes.values()).issubset({"per_ticker", "pooled"})
            for b_name, b_mode in modes.items():
                b_id = reg["tickers"][sym]["artifacts"][b_name]["model_id"]
                b_doc = json.loads((artifacts_dir / sym / f"{b_id}.json").read_text(encoding="utf-8"))
                assert b_doc["source_mode"] == b_mode

    # Inference via RealDNSEArtifactPredictor respects checksum and Validation-selected threshold
    predictor = RealDNSEArtifactPredictor(artifacts_dir)
    with sqlite3.connect(data_dir / "market_data.sqlite") as conn:
        conn.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT trading_date, open, high, low, close, volume FROM daily_ohlcv WHERE symbol=? ORDER BY trading_date ASC",
                ("AAA",),
            )
        ]
    pred = predictor.predict_latest_session("AAA", rows, data_dir / "indices" / "market_data.sqlite")
    assert pred["predicted_label"] in (0, 1)
    assert pred["model_name"] == reg["tickers"]["AAA"]["selected_model_name"]
    assert pred["signal_band"] in {"high_confidence_up", "high_confidence_down", "neutral_abstain"}
    assert isinstance(pred["is_high_confidence"], bool)
    assert 0.0 < pred["confidence_margin"] < 0.5
    ev_aaa = json.loads((artifacts_dir / "AAA" / "evaluation.json").read_text(encoding="utf-8"))
    assert all("selective_prediction" in m and "selective_coverage" in m for m in ev_aaa["models"])

    if OOF_STACKING_NAME in reg["tickers"]["AAA"]["artifacts"]:
        pred_oof = predictor.predict_latest_session(
            "AAA", rows, data_dir / "indices" / "market_data.sqlite", model_name=OOF_STACKING_NAME
        )
        assert pred_oof["predicted_label"] in (0, 1)


def test_processed_firewall_guard(tmp_path):
    processed_dir = tmp_path / "data" / "processed"
    with pytest.raises(ContractError) as exc_info:
        train_and_save_dnse_models(
            data_dir=processed_dir,
            config_dir=tmp_path / "configs",
            artifacts_dir=tmp_path / "artifacts",
        )
    assert exc_info.value.code == "TEST_FIREWALL_VIOLATION"


def test_multi_horizon_purge_gap_and_metadata(tmp_path):
    data_dir, config_dir, artifacts_dir = _create_synthetic_dnse_workspace(tmp_path, n_days=300)
    summary = train_and_save_dnse_models(
        data_dir=data_dir,
        config_dir=config_dir,
        artifacts_dir=artifacts_dir,
        horizon_sessions=5,
    )
    assert summary.tickers_trained == ("AAA", "BBB", "CCC")
    reg = json.loads((artifacts_dir / "registry.json").read_text(encoding="utf-8"))
    assert reg["horizon"] == "5d"
    assert reg["horizon_sessions"] == 5
    assert reg["purge_gap_sessions"] == 5

    ev = json.loads((artifacts_dir / "AAA" / "evaluation.json").read_text(encoding="utf-8"))
    assert ev["horizon"] == "5d"
    assert ev["purge_gap_sessions"] == 5

    predictor = RealDNSEArtifactPredictor(artifacts_dir)
    with sqlite3.connect(data_dir / "market_data.sqlite") as conn:
        conn.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT trading_date, open, high, low, close, volume FROM daily_ohlcv WHERE symbol=? ORDER BY trading_date ASC",
                ("AAA",),
            )
        ]
    pred = predictor.predict_latest_session("AAA", rows, data_dir / "indices" / "market_data.sqlite")
    assert pred["horizon"] == "5d"
    assert pred["horizon_sessions"] == 5
