"""Unit tests for AI V1 Independent Prospective Evaluation Ledger."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from asm_ml.forecasting.v1_prospective_ledger import (  # noqa: E402
    ProspectiveLedgerV1,
    evaluate_track_prospective,
    issue_track_forecasts,
)

_ICT = timezone(timedelta(hours=7))


def _create_mini_stocks_db(db_path: Path, symbol: str, dates_and_closes: list[tuple[str, float]]) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS daily_ohlcv (
            symbol TEXT NOT NULL,
            trading_date TEXT NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume INTEGER NOT NULL,
            PRIMARY KEY (symbol, trading_date)
        )
        """
    )
    for d, c in dates_and_closes:
        conn.execute(
            "INSERT OR REPLACE INTO daily_ohlcv VALUES (?, ?, ?, ?, ?, ?, ?)",
            (symbol, d, c, c * 1.01, c * 0.99, c, 1_000_000),
        )
    conn.commit()
    conn.close()


def test_duplicate_immutability_fk_and_rollback(tmp_path: Path) -> None:
    db_file = tmp_path / "ledger.sqlite"
    ledger = ProspectiveLedgerV1(db_file)

    r1 = ledger.record_prediction(
        track="v1_production",
        symbol="VIC",
        prediction_created_at="2026-12-11T08:15:00+00:00",
        prediction_session="2026-12-11",
        horizon="1d",
        base_close=100.0,
        model_name="Logistic Regression",
        model_version="1.0.0",
        model_artifact_hash="abc123",
        probability_up=0.62,
        predicted_class=1,
        is_high_confidence=True,
        decision_threshold=0.50,
        data_source="DNSE test",
    )
    assert r1["created"] is True

    # Duplicate prediction must be idempotent and keep exact original hash
    r2 = ledger.record_prediction(
        track="v1_production",
        symbol="VIC",
        prediction_created_at="2026-12-12T09:00:00+00:00",
        prediction_session="2026-12-11",
        horizon="1d",
        base_close=999.0,
        model_name="Logistic Regression",
        model_version="1.0.0",
        model_artifact_hash="abc123",
        probability_up=0.10,
        predicted_class=0,
        is_high_confidence=False,
        decision_threshold=0.50,
        data_source="DNSE test",
    )
    assert r2["created"] is False
    assert r2["prediction_id"] == r1["prediction_id"]
    assert r2["record_sha256"] == r1["record_sha256"]

    # Immutability triggers on v1_predictions + PRAGMA foreign_keys=ON + rollback
    with ledger._connect() as conn:
        fk_on = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_on == 1
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE v1_predictions SET predicted_class = 0 WHERE prediction_id = ?", (r1["prediction_id"],))
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM v1_predictions WHERE prediction_id = ?", (r1["prediction_id"],))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO v1_outcomes VALUES ('nonexistent_id', '2026-12-14', 101.0, 1, 'RESOLVED', '2026-12-14T08:00:00+00:00', 'test', 'h')"
            )

    # Transaction rollback test
    try:
        with ledger._connect() as conn:
            conn.execute(
                """
                INSERT INTO v1_outcomes VALUES (?, '2026-12-14', 102.0, 1, 'RESOLVED', '2026-12-14T08:00:00+00:00', 'test', 'h1')
                """,
                (r1["prediction_id"],),
            )
            raise RuntimeError("force rollback")
    except RuntimeError:
        pass
    assert ledger.list_records(status="RESOLVED") == []


def test_horizon_trading_sessions_outcome_immutability_and_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "ledger.sqlite"
    stocks_db = tmp_path / "market_data.sqlite"
    ledger = ProspectiveLedgerV1(db_file)

    # Only session <= 2026-12-11 exists initially -> must stay PENDING
    base_dates = [("2026-12-10", 99.0), ("2026-12-11", 100.0)]
    _create_mini_stocks_db(stocks_db, "HPG", base_dates)

    for hz in ("1d", "5d", "20d"):
        ledger.record_prediction(
            track="v1_production",
            symbol="HPG",
            prediction_created_at="2026-12-11T08:30:00+00:00",
            prediction_session="2026-12-11",
            horizon=hz,
            base_close=100.0,
            model_name="Gradient Boosting",
            model_version="1.0.0",
            model_artifact_hash="hpg_hash",
            probability_up=0.70,
            predicted_class=1,
            is_high_confidence=True,
            decision_threshold=0.50,
            data_source="DNSE test",
        )

    res0 = ledger.resolve_pending_outcomes(stocks_db)
    assert res0["resolved"] == 0
    assert res0["still_pending"] == 3

    # Add 5 future trading sessions (skipping weekend 2026-12-12/13)
    future_5 = [
        ("2026-12-14", 102.0),  # +1 trading session -> actual_class = 1
        ("2026-12-15", 101.0),
        ("2026-12-16", 99.0),
        ("2026-12-17", 98.0),
        ("2026-12-18", 97.0),   # +5 trading sessions -> actual_class = 0
    ]
    _create_mini_stocks_db(stocks_db, "HPG", base_dates + future_5)
    res1 = ledger.resolve_pending_outcomes(stocks_db)
    assert res1["resolved"] == 2
    assert res1["still_pending"] == 1  # 20d still pending!

    # Restart recovery: open fresh instance
    ledger2 = ProspectiveLedgerV1(db_file)
    recs = {r["horizon"]: r for r in ledger2.list_records(track="v1_production")}
    assert recs["1d"]["evaluation_status"] == "RESOLVED"
    assert recs["1d"]["actual_session"] == "2026-12-14"
    assert recs["1d"]["actual_class"] == 1
    assert recs["5d"]["evaluation_status"] == "RESOLVED"
    assert recs["5d"]["actual_session"] == "2026-12-18"
    assert recs["5d"]["actual_class"] == 0
    assert recs["20d"]["evaluation_status"] == "PENDING"
    assert recs["20d"]["actual_class"] is None

    # Outcome immutability
    with ledger2._connect() as conn:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE v1_outcomes SET actual_class = 0 WHERE prediction_id = ?", (recs["1d"]["prediction_id"],))
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM v1_outcomes WHERE prediction_id = ?", (recs["1d"]["prediction_id"],))

    # Add 15 more trading sessions -> total 20 future trading sessions
    more_15 = [(f"2026-12-{19 + i:02d}", 105.0) for i in range(15)]
    _create_mini_stocks_db(stocks_db, "HPG", base_dates + future_5 + more_15)
    res2 = ledger2.resolve_pending_outcomes(stocks_db)
    assert res2["resolved"] == 1
    assert res2["still_pending"] == 0


def test_one_class_metrics_and_track_isolation(tmp_path: Path) -> None:
    db_file = tmp_path / "ledger.sqlite"
    stocks_db = tmp_path / "market_data.sqlite"
    ledger = ProspectiveLedgerV1(db_file)

    _create_mini_stocks_db(stocks_db, "VCB", [("2026-12-10", 50.0), ("2026-12-11", 51.0)])
    ledger.record_prediction(
        track="v1_production",
        symbol="VCB",
        prediction_created_at="2026-12-10T08:30:00+00:00",
        prediction_session="2026-12-10",
        horizon="1d",
        base_close=50.0,
        model_name="Logistic Regression",
        model_version="1.0.0",
        model_artifact_hash="vcb_prod",
        probability_up=0.65,
        predicted_class=1,
        is_high_confidence=True,
        decision_threshold=0.50,
        data_source="DNSE test",
    )
    ledger.record_prediction(
        track="v1_d2_candidate",
        symbol="VCB",
        prediction_created_at="2026-12-10T08:30:00+00:00",
        prediction_session="2026-12-10",
        horizon="1d",
        base_close=50.0,
        model_name="Gradient Boosting",
        model_version="2.0.0-d2-candidate",
        model_artifact_hash="vcb_cand",
        probability_up=0.40,
        predicted_class=0,
        is_high_confidence=False,
        decision_threshold=0.50,
        data_source="DNSE test",
    )
    ledger.resolve_pending_outcomes(stocks_db)

    rep_prod = evaluate_track_prospective(ledger, track="v1_production")
    rep_cand = evaluate_track_prospective(ledger, track="v1_d2_candidate")

    # One-class resolved -> roc_auc must be None, status must be CHƯA ĐỦ MẪU KẾT LUẬN
    ov_prod = rep_prod["horizons"]["1d"]["overall"]
    ov_cand = rep_cand["horizons"]["1d"]["overall"]
    assert ov_prod["n_samples"] == 1
    assert ov_prod["roc_auc"] is None
    assert ov_prod["accuracy"] == 1.0
    assert ov_prod["status"] == "CHƯA ĐỦ MẪU KẾT LUẬN"
    assert ov_cand["n_samples"] == 1
    assert ov_cand["accuracy"] == 0.0


def test_offline_dnse_sqlite_and_unclosed_today_exclusion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Works offline from market_data.sqlite and excludes unclosed intraday session before 15:00 ICT."""
    db_file = tmp_path / "ledger.sqlite"
    ledger = ProspectiveLedgerV1(db_file)
    data_dir = tmp_path / "data_dnse"
    (data_dir / "indices").mkdir(parents=True)
    stocks_db = data_dir / "market_data.sqlite"
    (data_dir / "indices" / "market_data.sqlite").write_bytes(b"")
    art_dir = tmp_path / "art_1d"
    art_dir.mkdir()
    (art_dir / "registry.json").write_text("{}", encoding="utf-8")

    # 65 completed sessions up to 2026-12-11 + 1 unclosed intraday bar on 2026-12-14
    rows = [(f"2026-09-{i+1:02d}", 100.0 + i * 0.1) for i in range(30)]
    rows += [(f"2026-10-{i+1:02d}", 103.0 + i * 0.1) for i in range(30)]
    rows += [("2026-12-09", 106.0), ("2026-12-10", 106.5), ("2026-12-11", 107.0), ("2026-12-14", 108.0)]
    _create_mini_stocks_db(stocks_db, "VIC", rows)

    class _FakePredictor:
        def __init__(self, *_a, **_kw) -> None:
            pass

        def predict_latest_session(self, sym: str, series: list[dict], *_a, **_kw) -> dict:
            return {
                "ticker": sym,
                "input_session": str(series[-1]["trading_date"]),
                "model_name": "Logistic Regression",
                "model_version": "1.0.0",
                "artifact_sha256": "fake_sha",
                "probability_up": 0.61,
                "predicted_label": 1,
                "is_high_confidence": True,
                "decision_threshold": 0.50,
            }

    import asm_ml.forecasting.v1_prospective_ledger as v1p

    monkeypatch.setattr(v1p, "load_target_stock_symbols", lambda _cfg: ("VIC",))
    monkeypatch.setattr(v1p, "RealDNSEArtifactPredictor", _FakePredictor)

    res = issue_track_forecasts(
        ledger=ledger,
        track="v1_production",
        artifacts_by_horizon={"1d": art_dir},
        data_dir=data_dir,
        config_dir=tmp_path,
        exclude_unclosed_today=True,
        now_ict=datetime(2026, 12, 14, 10, 0, tzinfo=_ICT),
    )
    assert res["created"] == 1
    recs = ledger.list_records(track="v1_production", horizon="1d")
    assert len(recs) == 1
    assert recs[0]["prediction_session"] == "2026-12-11"
    assert recs[0]["base_close"] == 107.0
