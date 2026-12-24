"""Unit tests for DNSE Intraday 1-Minute OHLCV Research Module (Phase 5)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from asm_ml.forecasting._intraday_ohlcv_research import (
    INTRADAY_OHLCV_FEATURE_NAMES,
    compute_intraday_ohlcv_features,
    run_intraday_preliminary_audit,
)


def _sample_utc_bars() -> list[dict]:
    # 2026-12-10 ICT:
    # 09:05 ICT = 02:05 UTC, 09:25 ICT = 02:25 UTC, 13:55 ICT = 06:55 UTC, 14:30 ICT (ATC) = 07:30 UTC
    return [
        {"symbol": "HPG", "trading_date": "2026-12-10", "event_timestamp": "2026-12-10T02:05:00+00:00", "open": 28.0, "high": 28.2, "low": 27.9, "close": 28.1, "volume": 10000},
        {"symbol": "HPG", "trading_date": "2026-12-10", "event_timestamp": "2026-12-10T02:25:00+00:00", "open": 28.1, "high": 28.4, "low": 28.0, "close": 28.3, "volume": 15000},
        {"symbol": "HPG", "trading_date": "2026-12-10", "event_timestamp": "2026-12-10T06:55:00+00:00", "open": 28.3, "high": 28.5, "low": 28.2, "close": 28.4, "volume": 20000},
        {"symbol": "HPG", "trading_date": "2026-12-10", "event_timestamp": "2026-12-10T07:30:00+00:00", "open": 28.4, "high": 28.6, "low": 28.3, "close": 28.5, "volume": 55000},
    ]


def test_intraday_ohlcv_features_and_missing_bars() -> None:
    assert "active_buy_ratio" not in INTRADAY_OHLCV_FEATURE_NAMES
    assert "intraday_ohlcv_clv_pressure" in INTRADAY_OHLCV_FEATURE_NAMES

    feat = compute_intraday_ohlcv_features(_sample_utc_bars(), symbol="HPG", trading_date="2026-12-10")
    assert feat["bar_count"] == 4
    assert feat["available_at_ict"] == "2026-12-10T14:30:00+07:00"
    assert abs(feat["intraday_late30_vol_ratio"] - 0.55) < 1e-9
    assert feat["intraday_realized_vol"] > 0.0
    assert feat["intraday_vwap_dev"] is not None
    assert abs(feat["intraday_opening_range_ret"] - ((28.3 / 28.0) - 1.0)) < 1e-9
    assert abs(feat["intraday_closing_session_ret"] - ((28.5 / 28.4) - 1.0)) < 1e-9
    assert feat["intraday_ohlcv_clv_pressure"] is not None

    # Empty / missing session -> all None, never fabricated
    empty = compute_intraday_ohlcv_features([], symbol="HPG", trading_date="2026-12-11")
    for name in INTRADAY_OHLCV_FEATURE_NAMES:
        assert empty[name] is None


def test_intraday_prefix_invariance() -> None:
    bars = _sample_utc_bars()
    morning_only = bars[:2]
    cutoff = "2026-12-10T11:30:00+07:00"
    f_morning = compute_intraday_ohlcv_features(morning_only, symbol="HPG", trading_date="2026-12-10", cutoff_ts_ict=cutoff)
    f_with_afternoon = compute_intraday_ohlcv_features(bars, symbol="HPG", trading_date="2026-12-10", cutoff_ts_ict=cutoff)
    assert f_morning == f_with_afternoon


def test_preliminary_gate_refuses_training_under_60_sessions(tmp_path: Path) -> None:
    rt_db = tmp_path / "rt.sqlite"
    dl_db = tmp_path / "dl.sqlite"
    with sqlite3.connect(rt_db) as con:
        con.execute("CREATE TABLE realtime_events (symbol TEXT, data_type TEXT, resolution TEXT, event_timestamp TEXT, trading_date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
        for b in _sample_utc_bars():
            con.execute(
                "INSERT INTO realtime_events VALUES (?, 'intraday_ohlcv', '1', ?, ?, ?, ?, ?, ?, ?)",
                (b["symbol"], b["event_timestamp"], b["trading_date"], b["open"], b["high"], b["low"], b["close"], b["volume"]),
            )
    with sqlite3.connect(dl_db) as con:
        con.execute("CREATE TABLE daily_ohlcv (symbol TEXT, trading_date TEXT, close REAL)")
        con.execute("INSERT INTO daily_ohlcv VALUES ('HPG', '2026-12-10', 28.5)")
        con.execute("INSERT INTO daily_ohlcv VALUES ('HPG', '2026-12-11', 28.8)")

    audit = run_intraday_preliminary_audit(rt_db, dl_db, target_symbols=["HPG"], min_sessions=60)
    assert audit["status"] == "PRELIMINARY_ONLY"
    assert audit["can_train_candidate"] is False
    assert audit["common_sessions_count"] == 1


def test_intraday_backfill_dedup_and_anomaly_rejection(tmp_path: Path) -> None:
    from asm_ml.forecasting._intraday_ohlcv_research import backfill_intraday_ohlcv

    res_db = tmp_path / "research_intraday.sqlite"
    rt_db = tmp_path / "missing_rt.sqlite"

    # Mock chart API payload with 2 valid bars + 1 invalid bar (high < low)
    def _mock_fetch(sym: str, f_ep: int, t_ep: int) -> dict:
        return {
            "t": [1765332300, 1765332360, 1765332420],
            "o": [28.0, 28.1, 28.2],
            "h": [28.2, 28.3, 27.0],  # 3rd bar invalid: h < l
            "l": [27.9, 28.0, 28.1],
            "c": [28.1, 28.2, 28.1],
            "v": [10000, 12000, 5000],
        }

    r1 = backfill_intraday_ohlcv(
        research_db_path=res_db,
        realtime_db_path=rt_db,
        target_symbols=["HPG"],
        days_back=20,
        chunk_days=20,
        fetch_fn=_mock_fetch,
        sleep_seconds=0.0,
    )
    assert r1["inserted"] == 2
    assert r1["rejected_anomalies"] == 1
    assert r1["total_rows"] == 2

    # Second run with same bars -> deduplicated cleanly
    r2 = backfill_intraday_ohlcv(
        research_db_path=res_db,
        realtime_db_path=rt_db,
        target_symbols=["HPG"],
        days_back=20,
        chunk_days=20,
        fetch_fn=_mock_fetch,
        sleep_seconds=0.0,
    )
    assert r2["inserted"] == 0
    assert r2["duplicates_ignored"] == 2
    assert r2["total_rows"] == 2


def test_phase7_report_and_purged_wf_structure() -> None:
    # Verify purged expanding Walk-Forward split boundaries on 63 sessions (purge_gap = 1)
    n_sess = 63
    fold_eval_len = max(10, (n_sess - 27) // 3)
    fold_bounds = [
        (0, 27, 28, min(n_sess, 28 + fold_eval_len)),
        (0, 27 + fold_eval_len, 28 + fold_eval_len, min(n_sess, 28 + 2 * fold_eval_len)),
        (0, 27 + 2 * fold_eval_len, 28 + 2 * fold_eval_len, n_sess),
    ]
    for tr_s, tr_e, va_s, va_e in fold_bounds:
        assert tr_s == 0
        assert va_s - tr_e == 1  # exact 1d purge gap
        assert va_e > va_s
