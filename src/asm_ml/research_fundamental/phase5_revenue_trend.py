"""Research Phase 5 — Revenue Trend & Financial Acceleration (Strict PIT).

Reuses the 80 verified annual revenue filings in data/dnse/research_fundamental_events.sqlite.
Never interpolates monthly data, never fills missing values with 0, never uses future filings.
"""
from __future__ import annotations

import json
import sqlite3
from bisect import bisect_right
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from asm_ml.research_fundamental.experiments import _walk_forward_folds
from asm_ml.research_fundamental.features import (
    EVENT_FEATURE_NAMES,
    FUNDAMENTAL_FEATURE_NAMES,
    SELECTIVE_FUNDAMENTAL_5D,
    ResearchDatasetBuilder,
)
from asm_ml.research_fundamental.phase3 import _compare_vs_production_scope, _eval_walk_forward
from asm_ml.research_fundamental.phase4_revenue import ANNUAL_REVENUE_FEATURES, build_annual_revenue_features
from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB, count_annual_pit_violations

_ICT = timezone(timedelta(hours=7))

REVENUE_TREND_FEATURES: tuple[str, ...] = (
    "rev_yoy_growth",
    "rev_growth_accel",
    "rev_cagr_2y",
    "rev_trend_3y_slope",
    "rev_vs_hist_baseline",
    "rev_growth_x_pb_rel",
    "rev_growth_per_pe",
)


def build_revenue_trend_features(
    db_path: Path,
    ticker: str,
    trading_dates: list[str],
    pb_rel_series: pd.Series,
    pe_series: pd.Series,
) -> pd.DataFrame:
    """Build strictly causal annual revenue trend & valuation-interaction features."""
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT available_at, annual_revenue
            FROM normalized_annual_revenue
            WHERE ticker = ? AND backtest_eligible = 1 AND available_at IS NOT NULL
            ORDER BY available_at ASC
            """,
            (ticker,),
        ).fetchall()

    parsed: list[tuple[datetime, float | None]] = []
    for r in rows:
        dt = datetime.fromisoformat(str(r["available_at"]))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_ICT)
        rev = float(r["annual_revenue"]) if r["annual_revenue"] is not None else None
        parsed.append((dt, rev))
    ts_list = [x[0] for x in parsed]

    out_rows: list[dict[str, float]] = []
    for i, td in enumerate(trading_dates):
        cutoff = datetime.fromisoformat(f"{td[:10]}T15:00:00").replace(tzinfo=_ICT)
        idx = bisect_right(ts_list, cutoff) - 1
        if idx < 0:
            out_rows.append({c: np.nan for c in REVENUE_TREND_FEATURES})
            continue

        hist_revs = [parsed[k][1] for k in range(idx + 1) if parsed[k][1] is not None]
        rev_cur = parsed[idx][1]
        rev_prev = parsed[idx - 1][1] if idx >= 1 else None
        rev_prev2 = parsed[idx - 2][1] if idx >= 2 else None

        yoy = ((rev_cur - rev_prev) / abs(rev_prev)) if (rev_cur is not None and rev_prev and abs(rev_prev) > 1e-9) else np.nan
        prev_yoy = ((rev_prev - rev_prev2) / abs(rev_prev2)) if (rev_prev is not None and rev_prev2 and abs(rev_prev2) > 1e-9) else np.nan
        accel = (yoy - prev_yoy) if (not np.isnan(yoy) and not np.isnan(prev_yoy)) else np.nan
        cagr_2y = ((rev_cur / rev_prev2) ** 0.5 - 1.0) if (rev_cur is not None and rev_prev2 and rev_cur > 0 and rev_prev2 > 0) else np.nan

        if idx >= 2 and rev_cur is not None and rev_prev is not None and rev_prev2 is not None:
            arr = np.array([rev_prev2, rev_prev, rev_cur], dtype=float)
            mean_v = float(np.mean(arr))
            slope = float(np.polyfit([0.0, 1.0, 2.0], arr, 1)[0] / abs(mean_v)) if abs(mean_v) > 1e-9 else np.nan
        else:
            slope = np.nan

        if rev_cur is not None and len(hist_revs) >= 2:
            med_hist = float(np.median(hist_revs))
            vs_base = (rev_cur / med_hist - 1.0) if abs(med_hist) > 1e-9 else np.nan
        else:
            vs_base = np.nan

        pb_rel = float(pb_rel_series.iloc[i]) if i < len(pb_rel_series) and not pd.isna(pb_rel_series.iloc[i]) else np.nan
        pe_val = float(pe_series.iloc[i]) if i < len(pe_series) and not pd.isna(pe_series.iloc[i]) else np.nan
        g_x_pb = (yoy * pb_rel) if (not np.isnan(yoy) and not np.isnan(pb_rel)) else np.nan
        g_per_pe = (yoy / pe_val) if (not np.isnan(yoy) and not np.isnan(pe_val) and abs(pe_val) > 1e-9) else np.nan

        out_rows.append({
            "rev_yoy_growth": float(yoy) if not np.isnan(yoy) else np.nan,
            "rev_growth_accel": float(accel) if not np.isnan(accel) else np.nan,
            "rev_cagr_2y": float(cagr_2y) if not np.isnan(cagr_2y) else np.nan,
            "rev_trend_3y_slope": float(slope) if not np.isnan(slope) else np.nan,
            "rev_vs_hist_baseline": float(vs_base) if not np.isnan(vs_base) else np.nan,
            "rev_growth_x_pb_rel": float(g_x_pb) if not np.isnan(g_x_pb) else np.nan,
            "rev_growth_per_pe": float(g_per_pe) if not np.isnan(g_per_pe) else np.nan,
        })

    return pd.DataFrame(out_rows, columns=list(REVENUE_TREND_FEATURES))


def run_phase5_revenue_trend(
    *,
    db_path: Path = DEFAULT_RESEARCH_DB,
    output_dir: Path = Path("artifacts/research_fundamental"),
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pit_violations = count_annual_pit_violations(db_path)

    builder = ResearchDatasetBuilder(research_db=db_path)
    fund_set = set(FUNDAMENTAL_FEATURE_NAMES)
    ev_set = set(EVENT_FEATURE_NAMES)
    ann_set = set(ANNUAL_REVENUE_FEATURES)
    trend_set = set(REVENUE_TREND_FEATURES)

    horizons_out: dict[str, Any] = {}
    for hz, step in (("1d", 1), ("5d", 5), ("20d", 20)):
        panel = builder.build_panel(horizon_sessions=step)
        ann_parts: list[pd.DataFrame] = []
        trend_parts: list[pd.DataFrame] = []
        for tk, grp in panel.groupby("ticker", sort=False):
            tds = grp["trading_date"].astype(str).tolist()
            a_df = build_annual_revenue_features(db_path, str(tk), tds)
            a_df.index = grp.index
            ann_parts.append(a_df)
            t_df = build_revenue_trend_features(db_path, str(tk), tds, grp["fund_pb_rel_20d"], grp["fund_pe"])
            t_df.index = grp.index
            trend_parts.append(t_df)
        panel = pd.concat([panel, pd.concat(ann_parts).sort_index(), pd.concat(trend_parts).sort_index()], axis=1)

        mkt_cols = [
            c for c in panel.columns
            if c not in ("ticker", "trading_date", "target")
            and c not in fund_set and c not in ev_set and c not in ann_set and c not in trend_set
        ]
        folds = _walk_forward_folds(sorted(panel["trading_date"].unique().tolist()), n_folds=4, purge_gap=step)

        trend_plus_val = list(REVENUE_TREND_FEATURES) + ["fund_pb", "fund_pe"]
        if hz == "1d":
            tracks = {
                "market_only": mkt_cols,
                "annual_revenue_trend": mkt_cols + trend_plus_val,
            }
        elif hz == "5d":
            tracks = {
                "market_only": mkt_cols,
                "annual_revenue_trend": mkt_cols + trend_plus_val,
            }
        else:
            tracks = {
                "market_only": mkt_cols,
                "annual_revenue_trend": mkt_cols + trend_plus_val,
                "phase3_pb_pe": mkt_cols + ["fund_pb", "fund_pe"],
                "phase4_best_f": mkt_cols + ["fund_pb", "fund_pe"] + list(ANNUAL_REVENUE_FEATURES),
            }

        hz_tracks: dict[str, Any] = {}
        base_m = None
        for tname, cols in tracks.items():
            m = _eval_walk_forward(panel, folds, cols)
            if base_m is None:
                base_m = m
            fa = m["fold_accuracies"]
            m["fold_std"] = round(float(np.std(fa)), 4) if fa else 0.0
            m["folds_beating_market"] = int(sum(1 for a, b in zip(fa, base_m["fold_accuracies"]) if a > b))
            m["tickers_beating_market"] = int(sum(
                1 for tk in m["per_ticker"]
                if m["per_ticker"][tk]["accuracy"] > base_m["per_ticker"][tk]["accuracy"]
            ))
            m["delta_pp_vs_market"] = round((m["accuracy"] - base_m["accuracy"]) * 100.0, 2)
            hz_tracks[tname] = m

        horizons_out[hz] = {"n_rows": int(len(panel)), "n_folds": len(folds), "tracks": hz_tracks}

    report = {
        "phase": "PHASE_5_REVENUE_TREND",
        "pit_violations": pit_violations,
        "production_baseline": {"1d": 0.5559, "5d": 0.5710, "20d": 0.6169},
        "horizons": horizons_out,
        "decision": "NO-GO",
    }
    # Check GO criteria: beats market_only on >=3/4 folds AND >=6/10 tickers AND meaningful positive delta
    go_horizons = []
    for hz in ("1d", "5d", "20d"):
        tr = horizons_out[hz]["tracks"]["annual_revenue_trend"]
        if tr["delta_pp_vs_market"] >= 1.0 and tr["folds_beating_market"] >= 3 and tr["tickers_beating_market"] >= 6:
            go_horizons.append(hz)
    report["go_horizons"] = go_horizons
    report["decision"] = "GO_RESEARCH_CANDIDATE" if go_horizons else "NO-GO"

    (output_dir / "phase5_revenue_trend_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
