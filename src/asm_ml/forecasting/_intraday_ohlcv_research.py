"""DNSE Intraday 1-Minute OHLCV Research Module (Phase 5).

Strictly isolated from Production E1/Opt60, API, Frontend, DNSE realtime, and
the 9 microstructure features. Reads `realtime_market.sqlite` in read-only mode,
computes 6 strictly causal intraday OHLCV features in Asia/Ho_Chi_Minh (+07:00),
and enforces a >= 60 session gate before any Candidate training is permitted.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
import json
from math import sqrt
from pathlib import Path
import sqlite3
import time
from typing import Any
import urllib.request

import numpy as np

_ICT = timezone(timedelta(hours=7))
DEFAULT_INTRADAY_RESEARCH_DB = Path("data/dnse/research_intraday_ohlcv.sqlite")
_CHART_API_BASE = "https://services.entrade.com.vn/chart-api/v2/ohlcs/stock"

INTRADAY_OHLCV_FEATURE_NAMES: tuple[str, ...] = (
    "intraday_late30_vol_ratio",
    "intraday_realized_vol",
    "intraday_vwap_dev",
    "intraday_opening_range_ret",
    "intraday_closing_session_ret",
    "intraday_ohlcv_clv_pressure",
)


def _to_ict_dt(ts_str: str) -> datetime | None:
    if not ts_str or not isinstance(ts_str, str):
        return None
    try:
        dt = datetime.fromisoformat(ts_str.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=_ICT)
    return dt.astimezone(_ICT)


def compute_intraday_ohlcv_features(
    bars: Iterable[Mapping[str, Any]],
    *,
    symbol: str,
    trading_date: str,
    cutoff_ts_ict: str | None = None,
) -> dict[str, Any]:
    """Compute 6 causal intraday OHLCV features for one (symbol, trading_date) up to cutoff."""
    sym = symbol.strip().upper()
    cutoff_dt = _to_ict_dt(cutoff_ts_ict) if cutoff_ts_ict else None

    parsed: list[tuple[datetime, float, float, float, float, float]] = []
    for b in bars:
        if str(b.get("symbol") or "").strip().upper() != sym:
            continue
        if str(b.get("trading_date") or "") != trading_date:
            continue
        dt = _to_ict_dt(str(b.get("event_timestamp") or ""))
        if dt is None:
            continue
        if cutoff_dt is not None and dt > cutoff_dt:
            continue
        # Only valid Vietnam equity trading session bars (09:00..14:50 ICT)
        hhmm = dt.hour * 100 + dt.minute
        if hhmm < 900 or hhmm > 1450:
            continue
        try:
            o = float(b["open"])
            h = float(b["high"])
            l = float(b["low"])
            c = float(b["close"])
            v = float(b.get("volume") or 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        if c <= 0 or o <= 0 or h < l or v < 0:
            continue
        parsed.append((dt, o, h, l, c, v))

    parsed.sort(key=lambda x: x[0])
    if len(parsed) < 2:
        return {
            "symbol": sym,
            "trading_date": trading_date,
            "bar_count": len(parsed),
            "available_at_ict": parsed[-1][0].isoformat(timespec="seconds") if parsed else None,
            **{name: None for name in INTRADAY_OHLCV_FEATURE_NAMES},
        }

    total_vol = sum(x[5] for x in parsed)
    late30_vol = sum(x[5] for x in parsed if (x[0].hour * 100 + x[0].minute) >= 1415)
    late30_vol_ratio = (late30_vol / total_vol) if total_vol > 0 else None

    # Intraday realized volatility over 1-minute returns
    closes = [x[4] for x in parsed]
    rets = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes)) if closes[i - 1] > 0]
    realized_vol = float(sqrt(sum(r * r for r in rets))) if rets else None

    # Intraday VWAP deviation
    vwap_num = sum(((x[2] + x[3] + x[4]) / 3.0) * x[5] for x in parsed)
    vwap = (vwap_num / total_vol) if total_vol > 0 else None
    last_close = closes[-1]
    vwap_dev = ((last_close - vwap) / vwap) if (vwap is not None and vwap > 0) else None

    # Opening range return (09:00 .. <= 09:30 ICT)
    open_bars = [x for x in parsed if (x[0].hour * 100 + x[0].minute) <= 930]
    opening_range_ret = ((open_bars[-1][4] / open_bars[0][1]) - 1.0) if len(open_bars) >= 2 and open_bars[0][1] > 0 else None

    # Closing-session return (from last bar before/at 14:00 to session close)
    pre_close_bars = [x for x in parsed if (x[0].hour * 100 + x[0].minute) <= 1400]
    late_bars = [x for x in parsed if (x[0].hour * 100 + x[0].minute) > 1400]
    closing_session_ret = (
        ((late_bars[-1][4] / pre_close_bars[-1][4]) - 1.0)
        if (pre_close_bars and late_bars and pre_close_bars[-1][4] > 0)
        else None
    )

    # Intraday OHLCV CLV pressure (strictly from OHLCV, never called active_buy_ratio)
    clv_num = 0.0
    clv_den = 0.0
    for _dt, _o, h, l, c, v in parsed:
        if (h - l) > 1e-12 and v > 0:
            clv = ((2.0 * c) - h - l) / (h - l)
            clv_num += clv * v
            clv_den += v
    clv_pressure = (clv_num / clv_den) if clv_den > 0 else None

    return {
        "symbol": sym,
        "trading_date": trading_date,
        "bar_count": len(parsed),
        "available_at_ict": parsed[-1][0].isoformat(timespec="seconds"),
        "intraday_late30_vol_ratio": late30_vol_ratio,
        "intraday_realized_vol": realized_vol,
        "intraday_vwap_dev": vwap_dev,
        "intraday_opening_range_ret": opening_range_ret,
        "intraday_closing_session_ret": closing_session_ret,
        "intraday_ohlcv_clv_pressure": clv_pressure,
    }


def run_intraday_preliminary_audit(
    realtime_db_path: str | Path,
    daily_db_path: str | Path,
    *,
    target_symbols: Sequence[str],
    min_sessions: int = 60,
) -> dict[str, Any]:
    """Read-only preliminary audit & IC check for intraday 1-min OHLCV features."""
    rt_path = Path(realtime_db_path)
    dl_path = Path(daily_db_path)
    targets = tuple(s.strip().upper() for s in target_symbols)

    con_rt = sqlite3.connect(f"file:{rt_path}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in con_rt.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "intraday_ohlcv" in tables:
            rows = con_rt.execute(
                """
                SELECT symbol, trading_date, event_timestamp, open, high, low, close, volume
                FROM intraday_ohlcv
                WHERE resolution = '1'
                ORDER BY symbol ASC, trading_date ASC, event_timestamp ASC
                """
            ).fetchall()
        else:
            rows = con_rt.execute(
                """
                SELECT symbol, trading_date, event_timestamp, open, high, low, close, volume
                FROM realtime_events
                WHERE data_type = 'intraday_ohlcv' AND resolution = '1'
                ORDER BY symbol ASC, trading_date ASC, event_timestamp ASC
                """
            ).fetchall()
    finally:
        con_rt.close()

    by_sym_date: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        sym, tdate = str(r[0]).upper(), str(r[1])
        if sym not in targets:
            continue
        by_sym_date.setdefault((sym, tdate), []).append({
            "symbol": sym, "trading_date": tdate, "event_timestamp": r[2],
            "open": r[3], "high": r[4], "low": r[5], "close": r[6], "volume": r[7],
        })

    feature_rows: list[dict[str, Any]] = []
    sessions_by_sym: dict[str, set[str]] = {s: set() for s in targets}
    for (sym, tdate), bars in sorted(by_sym_date.items()):
        feat = compute_intraday_ohlcv_features(bars, symbol=sym, trading_date=tdate)
        feature_rows.append(feat)
        if feat["bar_count"] >= 2:
            sessions_by_sym[sym].add(tdate)

    common_sessions = sorted(set.intersection(*(sessions_by_sym[s] for s in targets))) if all(sessions_by_sym.values()) else []

    # Load daily closes to align next-session (1d) target strictly from future session t+1
    con_dl = sqlite3.connect(f"file:{dl_path}?mode=ro", uri=True)
    try:
        dl_rows = con_dl.execute(
            "SELECT symbol, trading_date, close FROM daily_ohlcv ORDER BY symbol ASC, trading_date ASC"
        ).fetchall()
    finally:
        con_dl.close()

    next_ret_map: dict[tuple[str, str], float] = {}
    by_dl_sym: dict[str, list[tuple[str, float]]] = {}
    for sym, tdate, c in dl_rows:
        by_dl_sym.setdefault(str(sym).upper(), []).append((str(tdate), float(c)))
    for sym, series in by_dl_sym.items():
        for i in range(len(series) - 1):
            if series[i][1] > 0:
                next_ret_map[(sym, series[i][0])] = series[i + 1][1] / series[i][1] - 1.0

    # Preliminary IC (Pearson correlation with next-session 1d return)
    ic_summary: dict[str, dict[str, Any]] = {}
    missing_rates: dict[str, float | None] = {}
    total_f = len(feature_rows)
    for fname in INTRADAY_OHLCV_FEATURE_NAMES:
        nulls = sum(1 for r in feature_rows if r[fname] is None)
        missing_rates[fname] = round(nulls / total_f, 4) if total_f > 0 else None
        xs, ys = [], []
        for r in feature_rows:
            v = r[fname]
            y = next_ret_map.get((r["symbol"], r["trading_date"]))
            if v is not None and y is not None:
                xs.append(float(v))
                ys.append(float(y))
        if len(xs) >= 10 and np.std(xs) > 1e-12 and np.std(ys) > 1e-12:
            corr = float(np.corrcoef(xs, ys)[0, 1])
            ic_summary[fname] = {"n_obs": len(xs), "pearson_ic_1d": round(corr, 4)}
        else:
            ic_summary[fname] = {"n_obs": len(xs), "pearson_ic_1d": None}

    # Per-ticker IC for top signal & per-session bar coverage
    per_ticker_ic: dict[str, dict[str, Any]] = {}
    for sym in targets:
        sym_rows = [r for r in feature_rows if r["symbol"] == sym]
        sym_ic: dict[str, float | None] = {}
        for fname in INTRADAY_OHLCV_FEATURE_NAMES:
            sxs, sys_ = [], []
            for r in sym_rows:
                v = r[fname]
                y = next_ret_map.get((sym, r["trading_date"]))
                if v is not None and y is not None:
                    sxs.append(float(v))
                    sys_.append(float(y))
            if len(sxs) >= 10 and np.std(sxs) > 1e-12 and np.std(sys_) > 1e-12:
                sym_ic[fname] = round(float(np.corrcoef(sxs, sys_)[0, 1]), 4)
            else:
                sym_ic[fname] = None
        per_ticker_ic[sym] = {"sessions": len(sessions_by_sym[sym]), "ic_1d": sym_ic}

    can_train_candidate = len(common_sessions) >= min_sessions
    return {
        "status": "READY_FOR_CANDIDATE" if can_train_candidate else "PRELIMINARY_ONLY",
        "can_train_candidate": can_train_candidate,
        "min_sessions_required": min_sessions,
        "common_sessions_count": len(common_sessions),
        "common_sessions": common_sessions,
        "feature_rows_count": total_f,
        "missing_rates": missing_rates,
        "preliminary_ic_1d": ic_summary,
        "per_ticker_ic_1d": per_ticker_ic,
        "limitation": (
            "Đủ >= 60 phiên để thử nghiệm Candidate 1d/5d/20d."
            if can_train_candidate
            else f"Chỉ có {len(common_sessions)}/{min_sessions} phiên intraday 1-phút; KHÔNG huấn luyện Candidate hoặc tuyên bố cải thiện Accuracy."
        ),
    }


def _default_fetch_chart_1m(symbol: str, from_epoch: int, to_epoch: int) -> dict[str, Any]:
    url = f"{_CHART_API_BASE}?resolution=1&symbol={symbol}&from={from_epoch}&to={to_epoch}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


class ResearchIntradayOHLCVStore:
    """Isolated research SQLite for 1-minute DNSE intraday OHLCV with deduplication."""

    def __init__(self, db_path: str | Path = DEFAULT_INTRADAY_RESEARCH_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=15.0)
        con.execute("PRAGMA journal_mode=WAL")
        return con

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS intraday_ohlcv (
                    symbol TEXT NOT NULL,
                    event_timestamp TEXT NOT NULL,
                    resolution TEXT NOT NULL DEFAULT '1',
                    trading_date TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    source TEXT NOT NULL,
                    PRIMARY KEY (symbol, event_timestamp, resolution)
                );
                CREATE INDEX IF NOT EXISTS idx_intraday_sym_date
                    ON intraday_ohlcv(symbol, trading_date);
                """
            )

    def insert_bars(self, bars: Sequence[Mapping[str, Any]]) -> tuple[int, int, int]:
        """Insert bars idempotently; returns (inserted, duplicates, rejected_anomalies)."""
        inserted = 0
        duplicates = 0
        rejected = 0
        with self._connect() as con:
            for b in bars:
                try:
                    o = float(b["open"])
                    h = float(b["high"])
                    l = float(b["low"])
                    c = float(b["close"])
                    v = float(b["volume"])
                except (KeyError, TypeError, ValueError):
                    rejected += 1
                    continue
                if o <= 0 or c <= 0 or h < l or v < 0:
                    rejected += 1
                    continue
                cur = con.execute(
                    """
                    INSERT OR IGNORE INTO intraday_ohlcv
                    (symbol, event_timestamp, resolution, trading_date, open, high, low, close, volume, source)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(b["symbol"]).strip().upper(),
                        str(b["event_timestamp"]),
                        str(b.get("resolution") or "1"),
                        str(b["trading_date"]),
                        o, h, l, c, v,
                        str(b.get("source") or "dnse_chart_api"),
                    ),
                )
                if cur.rowcount == 1:
                    inserted += 1
                else:
                    duplicates += 1
            con.commit()
        return inserted, duplicates, rejected

    def seed_from_realtime_db(self, realtime_db_path: str | Path) -> tuple[int, int, int]:
        rt = Path(realtime_db_path)
        if not rt.exists():
            return 0, 0, 0
        con_rt = sqlite3.connect(f"file:{rt}?mode=ro", uri=True)
        try:
            rows = con_rt.execute(
                """
                SELECT symbol, event_timestamp, resolution, trading_date, open, high, low, close, volume, source
                FROM realtime_events
                WHERE data_type = 'intraday_ohlcv' AND resolution = '1'
                """
            ).fetchall()
        finally:
            con_rt.close()
        bars = [
            {
                "symbol": r[0], "event_timestamp": r[1], "resolution": r[2], "trading_date": r[3],
                "open": r[4], "high": r[5], "low": r[6], "close": r[7], "volume": r[8], "source": r[9],
            }
            for r in rows
        ]
        return self.insert_bars(bars)


def backfill_intraday_ohlcv(
    *,
    research_db_path: str | Path = DEFAULT_INTRADAY_RESEARCH_DB,
    realtime_db_path: str | Path = Path("data/dnse/realtime/realtime_market.sqlite"),
    target_symbols: Sequence[str],
    days_back: int = 120,
    chunk_days: int = 30,
    fetch_fn: Callable[[str, int, int], dict[str, Any]] | None = None,
    sleep_seconds: float = 0.25,
) -> dict[str, Any]:
    """Backfill real 1-minute DNSE bars into isolated research SQLite without fabricating candles."""
    store = ResearchIntradayOHLCVStore(research_db_path)
    seed_ins, seed_dup, seed_rej = store.seed_from_realtime_db(realtime_db_path)

    fetcher = fetch_fn or _default_fetch_chart_1m
    now_dt = datetime.now(timezone.utc)
    start_dt = now_dt - timedelta(days=days_back)

    total_ins = seed_ins
    total_dup = seed_dup
    total_rej = seed_rej
    errors: list[str] = []

    for sym in [s.strip().upper() for s in target_symbols]:
        cur_start = start_dt
        while cur_start < now_dt:
            cur_end = min(now_dt, cur_start + timedelta(days=chunk_days))
            try:
                payload = fetcher(sym, int(cur_start.timestamp()), int(cur_end.timestamp()))
                ts_list = payload.get("t") or []
                o_list = payload.get("o") or []
                h_list = payload.get("h") or []
                l_list = payload.get("l") or []
                c_list = payload.get("c") or []
                v_list = payload.get("v") or []
                n = min(len(ts_list), len(o_list), len(h_list), len(l_list), len(c_list), len(v_list))
                bars = []
                for i in range(n):
                    dt_utc = datetime.fromtimestamp(float(ts_list[i]), tz=timezone.utc)
                    dt_ict = dt_utc.astimezone(_ICT)
                    bars.append({
                        "symbol": sym,
                        "event_timestamp": dt_utc.isoformat(timespec="seconds"),
                        "resolution": "1",
                        "trading_date": dt_ict.date().isoformat(),
                        "open": o_list[i],
                        "high": h_list[i],
                        "low": l_list[i],
                        "close": c_list[i],
                        "volume": v_list[i],
                        "source": "dnse_chart_api",
                    })
                ins, dup, rej = store.insert_bars(bars)
                total_ins += ins
                total_dup += dup
                total_rej += rej
            except Exception as exc:
                errors.append(f"{sym} [{cur_start.date()}..{cur_end.date()}]: {type(exc).__name__}: {exc}")
            cur_start = cur_end
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

    with store._connect() as con:
        total_rows, n_syms, n_dates, min_d, max_d = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT symbol), COUNT(DISTINCT trading_date), MIN(trading_date), MAX(trading_date) FROM intraday_ohlcv"
        ).fetchone()
    return {
        "db_path": str(store.db_path),
        "inserted": total_ins,
        "duplicates_ignored": total_dup,
        "rejected_anomalies": total_rej,
        "total_rows": int(total_rows or 0),
        "distinct_symbols": int(n_syms or 0),
        "distinct_sessions": int(n_dates or 0),
        "min_date": min_d,
        "max_date": max_d,
        "errors": errors,
    }


def run_phase7_intraday_candidate(
    *,
    research_db_path: str | Path = DEFAULT_INTRADAY_RESEARCH_DB,
    data_dir: str | Path = Path("data/dnse"),
    config_dir: str | Path = Path("configs"),
    prod_artifacts_dir: str | Path = Path("artifacts/dnse_models"),
    candidate_artifacts_dir: str | Path = Path("artifacts/dnse_models_intraday_candidate_1d"),
    min_sessions: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Phase 7: Purged Walk-Forward evaluation of Intraday OHLCV + Daily vs Production 1d E1."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from asm_ml.features.context import MarketContextConfig
    from asm_ml.features.daily import FeatureConfig
    from asm_ml.forecasting.dnse_real_training import (
        RealDNSEArtifactPredictor,
        _guard_not_processed,
        _read_ohlcv_series,
        build_causal_feature_matrix,
        build_index_context_lookup,
        build_universe_peer_lookup,
        load_market_index_symbols,
        load_target_stock_symbols,
    )
    from asm_ml.forecasting.v1_backtest import _score_artifact_series
    from asm_ml.registry._daily_artifact_codec import decode_pipeline, encode_pipeline

    out_root = _guard_not_processed(Path(candidate_artifacts_dir), "candidate_artifacts_dir")
    if out_root.name in {"dnse_models", "dnse_models_5d", "dnse_models_20d"}:
        raise ValueError(f"Cannot overwrite Production artifacts: {out_root}")

    data_root = _guard_not_processed(Path(data_dir), "data_dir")
    cfg_root = Path(config_dir).resolve()
    stocks_db = data_root / "market_data.sqlite"
    indices_db = data_root / "indices" / "market_data.sqlite"
    targets = load_target_stock_symbols(cfg_root)

    # 1. Load intraday 1-min bars from isolated research SQLite (read-only)
    con_rt = sqlite3.connect(f"file:{Path(research_db_path)}?mode=ro", uri=True)
    try:
        rt_rows = con_rt.execute(
            """
            SELECT symbol, trading_date, event_timestamp, open, high, low, close, volume
            FROM intraday_ohlcv
            WHERE resolution = '1'
            ORDER BY symbol ASC, trading_date ASC, event_timestamp ASC
            """
        ).fetchall()
    finally:
        con_rt.close()

    by_sym_date: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rt_rows:
        sym, tdate = str(r[0]).upper(), str(r[1])
        if sym in targets:
            by_sym_date.setdefault((sym, tdate), []).append({
                "symbol": sym, "trading_date": tdate, "event_timestamp": r[2],
                "open": r[3], "high": r[4], "low": r[5], "close": r[6], "volume": r[7],
            })

    intra_map: dict[tuple[str, str], dict[str, Any]] = {}
    sessions_by_sym: dict[str, set[str]] = {s: set() for s in targets}
    for (sym, tdate), bars in sorted(by_sym_date.items()):
        feat = compute_intraday_ohlcv_features(bars, symbol=sym, trading_date=tdate)
        if feat["bar_count"] >= 2:
            intra_map[(sym, tdate)] = feat
            sessions_by_sym[sym].add(tdate)

    # 2. Load daily features + Production 1d E1 predictions + exact t+1 targets
    all_idx = load_market_index_symbols(cfg_root)
    fc = FeatureConfig(market_context=MarketContextConfig())
    idx_all = build_index_context_lookup(indices_db, all_idx, fc)
    sample_dates = [r["trading_date"] for r in _read_ohlcv_series(stocks_db, targets[0])]
    tr_cut0 = sample_dates[int(len(sample_dates) * 0.70) - 1]
    idx_syms = tuple(
        i for i in all_idx
        if sum(1 for d, p in idx_all.get(i, {}).items() if d <= tr_cut0 and p[0] is not None and p[1] is not None) >= 50
    )
    idx_lk = {i: idx_all[i] for i in idx_syms}
    peer_lk = build_universe_peer_lookup(stocks_db, targets)
    all_daily_rows = {s: _read_ohlcv_series(stocks_db, s) for s in targets}

    prod_pred = RealDNSEArtifactPredictor(prod_artifacts_dir)

    daily_feat_names: tuple[str, ...] = ()
    dataset_rows: list[dict[str, Any]] = []
    resolved_sessions_by_sym: dict[str, set[str]] = {s: set() for s in targets}

    for sym in targets:
        d_rows = all_daily_rows[sym]
        f0_n, dates, x_f0 = build_causal_feature_matrix(d_rows, idx_syms, idx_lk, fc, peer_lookup=peer_lk)
        daily_feat_names = f0_n
        doc_p, _, closes_p, probs_p = _score_artifact_series(
            prod_pred, sym, d_rows, indices_db, stocks_db, targets, idx_syms, idx_lk, peer_lk, all_daily_rows
        )
        prod_th = float(doc_p.get("decision_threshold", 0.5))
        date_to_idx = {d: idx for idx, d in enumerate(dates)}

        for tdate in sorted(sessions_by_sym[sym]):
            idx = date_to_idx.get(tdate)
            if idx is None or idx < 60 or idx + 1 >= len(dates):
                continue
            c0 = float(closes_p[idx])
            c1 = float(closes_p[idx + 1])
            if c0 <= 0:
                continue
            y = 1 if c1 > c0 else 0
            ret1 = c1 / c0 - 1.0
            intra = intra_map[(sym, tdate)]
            x_intra = np.array([float(intra[k]) if intra[k] is not None else np.nan for k in INTRADAY_OHLCV_FEATURE_NAMES], dtype=np.float64)
            resolved_sessions_by_sym[sym].add(tdate)
            dataset_rows.append({
                "symbol": sym,
                "trading_date": tdate,
                "next_date": dates[idx + 1],
                "y": y,
                "ret1": ret1,
                "x_daily": x_f0[idx],
                "x_intra": x_intra,
                "prod_prob": float(probs_p[idx]),
                "prod_pred": 1 if float(probs_p[idx]) >= prod_th else 0,
            })

    common_sessions = sorted(set.intersection(*(resolved_sessions_by_sym[s] for s in targets)))
    if len(common_sessions) < min_sessions:
        raise ValueError(f"Insufficient resolved common sessions: {len(common_sessions)} < {min_sessions}")

    # Filter dataset strictly to common resolved sessions
    common_set = set(common_sessions)
    dataset_rows = [r for r in dataset_rows if r["trading_date"] in common_set]

    # 3. IC stability per session (cross-sectional) and per ticker
    ic_stability: dict[str, Any] = {}
    for j, fname in enumerate(INTRADAY_OHLCV_FEATURE_NAMES):
        session_ics: list[float] = []
        for s_date in common_sessions:
            sub = [r for r in dataset_rows if r["trading_date"] == s_date and np.isfinite(r["x_intra"][j])]
            if len(sub) >= 6:
                vx = np.array([r["x_intra"][j] for r in sub], dtype=np.float64)
                vy = np.array([r["ret1"] for r in sub], dtype=np.float64)
                if np.std(vx) > 1e-12 and np.std(vy) > 1e-12:
                    session_ics.append(float(np.corrcoef(vx, vy)[0, 1]))
        ic_stability[fname] = {
            "n_sessions": len(session_ics),
            "mean_xs_ic": round(float(np.mean(session_ics)), 4) if session_ics else None,
            "std_xs_ic": round(float(np.std(session_ics)), 4) if session_ics else None,
            "neg_session_rate": round(float(np.mean([x < 0 for x in session_ics])), 4) if session_ics else None,
            "pos_session_rate": round(float(np.mean([x > 0 for x in session_ics])), 4) if session_ics else None,
        }

    # 4. 3-fold Purged Expanding Walk-Forward over common_sessions (purge_gap = 1)
    n_sess = len(common_sessions)
    fold_eval_len = max(10, (n_sess - 27) // 3)
    fold_bounds = [
        (0, 27, 28, min(n_sess, 28 + fold_eval_len)),
        (0, 27 + fold_eval_len, 28 + fold_eval_len, min(n_sess, 28 + 2 * fold_eval_len)),
        (0, 27 + 2 * fold_eval_len, 28 + 2 * fold_eval_len, n_sess),
    ]

    def _metrics(y_arr: np.ndarray, p_arr: np.ndarray, pred_arr: np.ndarray | None = None) -> dict[str, Any]:
        pr = pred_arr if pred_arr is not None else (p_arr >= 0.5).astype(int)
        auc = float(roc_auc_score(y_arr, p_arr)) if len(np.unique(y_arr)) == 2 else None
        return {
            "n": int(len(y_arr)),
            "accuracy": round(float(accuracy_score(y_arr, pr)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_arr, pr)), 4),
            "precision": round(float(precision_score(y_arr, pr, zero_division=0)), 4),
            "recall": round(float(recall_score(y_arr, pr, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_arr, pr, zero_division=0)), 4),
            "roc_auc": round(auc, 4) if auc is not None else None,
            "log_loss": round(float(log_loss(y_arr, np.clip(p_arr, 1e-6, 1.0 - 1e-6), labels=[0, 1])), 4),
            "pos_rate": round(float(np.mean(y_arr)), 4),
            "pred_pos_rate": round(float(np.mean(pr)), 4),
        }

    models_to_eval = {
        "prod_1d_e1": None,
        "daily_only_lr": lambda: Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", LogisticRegression(solver="liblinear", C=0.02, max_iter=1000, random_state=seed))]),
        "intraday_only_lr": lambda: Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", LogisticRegression(solver="liblinear", C=0.05, max_iter=1000, random_state=seed))]),
        "daily_plus_intraday_lr": lambda: Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", LogisticRegression(solver="liblinear", C=0.02, max_iter=1000, random_state=seed))]),
        "daily_plus_intraday_hgb": lambda: Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", HistGradientBoostingClassifier(max_iter=60, learning_rate=0.03, max_depth=2, min_samples_leaf=40, l2_regularization=25.0, early_stopping=False, random_state=seed))]),
    }

    oof_preds: dict[str, list[tuple[str, int, float, int]]] = {k: [] for k in models_to_eval}
    fold_results: list[dict[str, Any]] = []

    for fi, (tr_s, tr_e, va_s, va_e) in enumerate(fold_bounds, start=1):
        tr_dates = set(common_sessions[tr_s:tr_e])
        va_dates = set(common_sessions[va_s:va_e])
        # Verify exact 1d temporal purge: max(tr_date) < min(va_date)
        assert max(tr_dates) < min(va_dates), "Purge gap violated"

        tr_rows = [r for r in dataset_rows if r["trading_date"] in tr_dates]
        va_rows = [r for r in dataset_rows if r["trading_date"] in va_dates]
        y_tr = np.array([r["y"] for r in tr_rows], dtype=np.int64)
        y_va = np.array([r["y"] for r in va_rows], dtype=np.int64)

        xd_tr = np.vstack([r["x_daily"] for r in tr_rows])
        xd_va = np.vstack([r["x_daily"] for r in va_rows])
        xi_tr = np.vstack([r["x_intra"] for r in tr_rows])
        xi_va = np.vstack([r["x_intra"] for r in va_rows])
        xb_tr = np.hstack([xd_tr, xi_tr])
        xb_va = np.hstack([xd_va, xi_va])

        # Train-only top-10 daily feature selection by |corr(x, y)| + all 6 intraday features
        corrs = []
        for j in range(xd_tr.shape[1]):
            col = xd_tr[:, j]
            fin = np.isfinite(col)
            if int(np.sum(fin)) > 30 and np.std(col[fin]) > 1e-12:
                corrs.append((abs(float(np.corrcoef(col[fin], y_tr[fin])[0, 1])), j))
            else:
                corrs.append((0.0, j))
        corrs.sort(reverse=True)
        top_daily_idx = [j for _, j in corrs[:10]]

        fold_rec: dict[str, Any] = {
            "fold": fi,
            "train_range": [min(tr_dates), max(tr_dates)],
            "eval_range": [min(va_dates), max(va_dates)],
            "models": {},
        }

        # Prod 1d E1
        p_prod = np.array([r["prod_prob"] for r in va_rows], dtype=np.float64)
        pr_prod = np.array([r["prod_pred"] for r in va_rows], dtype=np.int64)
        fold_rec["models"]["prod_1d_e1"] = _metrics(y_va, p_prod, pr_prod)
        for idx_r, r in enumerate(va_rows):
            oof_preds["prod_1d_e1"].append((r["symbol"], int(y_va[idx_r]), float(p_prod[idx_r]), int(pr_prod[idx_r])))

        for mkey, mk_fn in models_to_eval.items():
            if mk_fn is None:
                continue
            if mkey == "daily_only_lr":
                xtr, xva = xd_tr[:, top_daily_idx], xd_va[:, top_daily_idx]
            elif mkey == "intraday_only_lr":
                xtr, xva = xi_tr, xi_va
            else:
                xtr = np.hstack([xd_tr[:, top_daily_idx], xi_tr])
                xva = np.hstack([xd_va[:, top_daily_idx], xi_va])
            clf = mk_fn()
            clf.fit(xtr, y_tr)
            p_va = clf.predict_proba(xva)[:, 1]
            pr_va = (p_va >= 0.5).astype(int)
            fold_rec["models"][mkey] = _metrics(y_va, p_va, pr_va)
            for idx_r, r in enumerate(va_rows):
                oof_preds[mkey].append((r["symbol"], int(y_va[idx_r]), float(p_va[idx_r]), int(pr_va[idx_r])))

        fold_results.append(fold_rec)

    overall_summary: dict[str, Any] = {}
    per_ticker_comparison: dict[str, dict[str, Any]] = {s: {} for s in targets}
    for mkey, recs in oof_preds.items():
        y_all = np.array([x[1] for x in recs], dtype=np.int64)
        p_all = np.array([x[2] for x in recs], dtype=np.float64)
        pr_all = np.array([x[3] for x in recs], dtype=np.int64)
        overall_summary[mkey] = _metrics(y_all, p_all, pr_all)
        for s in targets:
            sub = [x for x in recs if x[0] == s]
            per_ticker_comparison[s][mkey] = _metrics(
                np.array([x[1] for x in sub], dtype=np.int64),
                np.array([x[2] for x in sub], dtype=np.float64),
                np.array([x[3] for x in sub], dtype=np.int64),
            )

    # Save best candidate pipeline artifact (daily_plus_intraday_lr) into isolated candidate folder
    best_cand_key = max(
        ("intraday_only_lr", "daily_plus_intraday_lr", "daily_plus_intraday_hgb"),
        key=lambda k: (overall_summary[k]["balanced_accuracy"], overall_summary[k]["accuracy"]),
    )
    prod_overall = overall_summary["prod_1d_e1"]
    cand_overall = overall_summary[best_cand_key]
    folds_beaten = sum(
        1 for f in fold_results
        if (
            f["models"][best_cand_key]["accuracy"] > f["models"]["prod_1d_e1"]["accuracy"]
            and f["models"][best_cand_key]["balanced_accuracy"] >= f["models"]["prod_1d_e1"]["balanced_accuracy"]
        )
    )
    is_go = (
        folds_beaten >= 2
        and cand_overall["accuracy"] > prod_overall["accuracy"] + 0.01
        and cand_overall["balanced_accuracy"] > prod_overall["balanced_accuracy"]
    )
    decision = "GO" if is_go else "NO-GO"

    # Fit and serialize candidate pipeline on all 63 sessions for artifact completeness (codec-verified)
    out_root.mkdir(parents=True, exist_ok=True)
    y_full = np.array([r["y"] for r in dataset_rows], dtype=np.int64)
    xi_full = np.vstack([r["x_intra"] for r in dataset_rows])
    final_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", C=0.05, max_iter=1000, random_state=seed)),
    ])
    final_pipe.fit(xi_full, y_full)
    restored_pipe = decode_pipeline(encode_pipeline(final_pipe))
    assert np.allclose(final_pipe.predict_proba(xi_full), restored_pipe.predict_proba(xi_full), atol=1e-6)

    report = {
        "phase": "PHASE_7_INTRADAY_OHLCV_CANDIDATE",
        "decision": decision,
        "folds_beaten_vs_prod": f"{folds_beaten}/{len(fold_results)}",
        "best_candidate_model": best_cand_key,
        "resolved_common_sessions": len(common_sessions),
        "session_range": [common_sessions[0], common_sessions[-1]],
        "oof_eval_samples": prod_overall["n"],
        "overall_comparison": overall_summary,
        "fold_results": fold_results,
        "ic_stability": ic_stability,
        "per_ticker_comparison": per_ticker_comparison,
        "candidate_pipeline_codec_verified": True,
        "candidate_artifact_path": str(out_root / "intraday_candidate_model.json"),
    }
    (out_root / "intraday_candidate_model.json").write_text(
        json.dumps(
            {
                "model_key": "intraday_only_lr",
                "feature_names": list(INTRADAY_OHLCV_FEATURE_NAMES),
                "pipeline": encode_pipeline(restored_pipe),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_root / "phase7_comparison_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report
