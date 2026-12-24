"""Out-of-sample financial backtest engine for AI V1 (Production & E1 Candidate).

Uses strict chronological Test partitions with non-overlapping holding periods,
realistic Vietnamese equity transaction costs (round-trip fee + tax + slippage),
long/cash execution (no retail short-selling assumption), and zero look-ahead.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from math import isfinite, sqrt
from pathlib import Path
from typing import Any

import numpy as np

from asm_ml.core.errors import ContractError
from asm_ml.forecasting._d2_upgrade import D2_GROUP_NAMES, apply_platt, build_d2_extra_features
from asm_ml.forecasting._e3_upgrade import build_fast60_causal_features, build_opt60_causal_features
from asm_ml.forecasting.dnse_real_training import (
    DECISION_THRESHOLD,
    RealDNSEArtifactPredictor,
    _guard_not_processed,
    _positive_probabilities,
    _read_ohlcv_series,
    build_causal_feature_matrix,
    build_index_context_lookup,
    build_universe_peer_lookup,
    load_target_stock_symbols,
)
from asm_ml.features.context import MarketContextConfig
from asm_ml.features.daily import FeatureConfig

_ICT = timezone(timedelta(hours=7))


def compute_equity_metrics(
    period_returns: list[float],
    *,
    horizon_sessions: int,
    trades_executed: int,
    wins: int,
    gross_profits: float,
    gross_losses: float,
) -> dict[str, Any]:
    """Compute portfolio/ticker backtest metrics from non-overlapping period returns."""
    if not period_returns:
        return {
            "periods": 0,
            "trades": 0,
            "total_return": 0.0,
            "win_rate": None,
            "profit_factor": None,
            "max_drawdown": 0.0,
            "sharpe_annualized": 0.0,
        }

    rets = np.asarray(period_returns, dtype=np.float64)
    equity = np.cumprod(1.0 + rets)
    total_ret = float(equity[-1] - 1.0)
    peaks = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    drawdowns = (equity - peaks) / peaks
    max_dd = float(np.min(drawdowns)) if len(drawdowns) else 0.0

    periods_per_year = 252.0 / max(1, int(horizon_sessions))
    std = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = float((np.mean(rets) / std) * sqrt(periods_per_year)) if std > 1e-12 else 0.0

    win_rate = (wins / trades_executed) if trades_executed > 0 else None
    if gross_losses > 1e-12:
        pf = round(float(gross_profits / gross_losses), 4)
    else:
        pf = None

    coverage = (trades_executed / len(period_returns)) if period_returns else 0.0

    return {
        "periods": len(period_returns),
        "trades": int(trades_executed),
        "coverage": round(coverage, 4),
        "total_return": round(total_ret, 4),
        "win_rate": round(float(win_rate), 4) if win_rate is not None else None,
        "profit_factor": pf,
        "max_drawdown": round(max_dd, 4),
        "sharpe_annualized": round(sharpe, 4),
    }


def simulate_non_overlapping_backtest(
    closes: np.ndarray,
    probs_up: np.ndarray,
    *,
    horizon_sessions: int,
    threshold: float,
    selective_lower: float,
    selective_upper: float,
    roundtrip_cost_bps: float = 40.0,
) -> dict[str, Any]:
    """Run non-overlapping long/cash backtest over a chronological Test slice."""
    n = len(closes)
    step = max(1, int(horizon_sessions))
    cost = float(roundtrip_cost_bps) / 10_000.0

    bh_rets: list[float] = []
    ai_rets: list[float] = []
    sel_rets: list[float] = []

    ai_trades, ai_wins, ai_gp, ai_gl = 0, 0, 0.0, 0.0
    sel_trades, sel_wins, sel_gp, sel_gl = 0, 0, 0.0, 0.0
    bh_wins, bh_gp, bh_gl = 0, 0.0, 0.0

    for i in range(0, n - step, step):
        c0 = float(closes[i])
        c1 = float(closes[i + step])
        if c0 <= 0.0 or c1 <= 0.0 or not isfinite(c0) or not isfinite(c1):
            continue
        raw_ret = (c1 / c0) - 1.0
        p = float(probs_up[i])

        # Buy & Hold (single entry/exit across period comparison)
        bh_rets.append(raw_ret)
        if raw_ret > 0:
            bh_wins += 1
            bh_gp += raw_ret
        else:
            bh_gl += abs(raw_ret)

        # AI All-Signal Long/Cash
        if p >= threshold:
            net = raw_ret - cost
            ai_rets.append(net)
            ai_trades += 1
            if net > 0:
                ai_wins += 1
                ai_gp += net
            else:
                ai_gl += abs(net)
        else:
            ai_rets.append(0.0)

        # AI Selective High-Confidence Long/Cash
        if p >= selective_upper:
            net_s = raw_ret - cost
            sel_rets.append(net_s)
            sel_trades += 1
            if net_s > 0:
                sel_wins += 1
                sel_gp += net_s
            else:
                sel_gl += abs(net_s)
        else:
            sel_rets.append(0.0)

    return {
        "period_returns": {
            "buy_and_hold": bh_rets,
            "ai_strategy": ai_rets,
            "ai_selective": sel_rets,
        },
        "buy_and_hold": compute_equity_metrics(
            bh_rets, horizon_sessions=step, trades_executed=len(bh_rets), wins=bh_wins, gross_profits=bh_gp, gross_losses=bh_gl
        ),
        "ai_strategy": compute_equity_metrics(
            ai_rets, horizon_sessions=step, trades_executed=ai_trades, wins=ai_wins, gross_profits=ai_gp, gross_losses=ai_gl
        ),
        "ai_selective": compute_equity_metrics(
            sel_rets, horizon_sessions=step, trades_executed=sel_trades, wins=sel_wins, gross_profits=sel_gp, gross_losses=sel_gl
        ),
    }


def _score_artifact_series(
    predictor: RealDNSEArtifactPredictor,
    sym: str,
    rows: list[dict[str, Any]],
    indices_db: Path,
    stocks_db: Path,
    stock_symbols: tuple[str, ...],
    index_symbols: tuple[str, ...],
    index_lookup: dict[str, dict[str, tuple[float, float]]],
    peer_lookup: dict[str, tuple[float, float]],
    all_stock_rows: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, Any], list[str], np.ndarray, np.ndarray]:
    """Compute causal feature matrix and model probabilities for all rows of `sym`."""
    doc, pipeline = predictor.load_model_pipeline(sym)
    feature_config = FeatureConfig(market_context=MarketContextConfig())
    actual_names, dates, x_mat = build_causal_feature_matrix(
        rows, index_symbols, index_lookup, feature_config, peer_lookup=peer_lookup
    )
    if str(doc.get("feature_version", "")).startswith("daily-d2-v1"):
        _, x_ex, ex_slices = build_d2_extra_features(rows, index_lookup, all_stock_rows, dates)
        parts = [x_mat]
        full_names = list(actual_names)
        for gname in doc.get("accepted_d2_groups", []):
            s_i, e_i = ex_slices[gname]
            parts.append(x_ex[:, s_i:e_i])
            full_names.extend(D2_GROUP_NAMES[gname])
        x_full = np.hstack(parts)
        sel_idx = doc.get("selected_feature_indices") or list(range(len(full_names)))
        x_mat = x_full[:, sel_idx]

    elif str(doc.get("feature_version", "")).startswith("daily-fast60-v1"):
        _, x_xs = build_fast60_causal_features(rows, all_stock_rows, dates)
        x_full = np.hstack([x_mat, x_xs])
        sel_idx = doc.get("selected_feature_indices") or list(range(x_full.shape[1]))
        x_mat = x_full[:, sel_idx]
    elif str(doc.get("feature_version", "")).startswith("daily-opt60-v1"):
        _, x_opt = build_opt60_causal_features(rows, all_stock_rows, dates)
        x_full = np.hstack([x_mat, x_opt])
        sel_idx = doc.get("selected_feature_indices") or list(range(x_full.shape[1]))
        x_mat = x_full[:, sel_idx]
    elif str(doc.get("feature_version", "")).startswith("daily-optnext-v1"):
        from asm_ml.forecasting._optnext_upgrade import build_optnext_causal_features
        _, x_opt = build_optnext_causal_features(rows, all_stock_rows, dates)
        x_full = np.hstack([x_mat, x_opt])
        sel_idx = doc.get("selected_feature_indices") or list(range(x_full.shape[1]))
        x_mat = x_full[:, sel_idx]
    if pipeline is None and doc.get("pipeline", {}).get("artifact_type") == "oof_stacking_meta":
        meta = doc["pipeline"]
        cols = []
        for bname in meta["base_models"]:
            _, bp = predictor.load_model_pipeline(sym, model_name=bname)
            assert bp is not None
            cols.append(_positive_probabilities(bp, x_mat))
        z = np.dot(np.column_stack(cols), np.asarray(meta["meta_coef"], dtype=np.float64)) + float(meta["meta_intercept"])
        probs = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
    else:
        assert pipeline is not None
        probs = _positive_probabilities(pipeline, x_mat)

    if doc.get("platt_calibration"):
        probs = apply_platt(probs, doc["platt_calibration"])

    closes = np.asarray([float(r["close"]) for r in rows], dtype=np.float64)
    return doc, dates, closes, probs


def run_backtest_suite(
    *,
    data_dir: str | Path,
    config_dir: str | Path,
    artifacts_by_label_and_horizon: dict[str, dict[str, str | Path]],
    roundtrip_cost_bps: float = 40.0,
) -> dict[str, Any]:
    """Run out-of-sample non-overlapping backtest on the Test partition for each track & horizon."""
    data_root = _guard_not_processed(Path(data_dir), "data_dir")
    stocks_db = data_root / "market_data.sqlite"
    indices_db = data_root / "indices" / "market_data.sqlite"
    stock_symbols = load_target_stock_symbols(Path(config_dir).resolve())

    all_stock_rows = {sym: _read_ohlcv_series(stocks_db, sym) for sym in stock_symbols}
    peer_lookup = build_universe_peer_lookup(stocks_db, stock_symbols)
    warmup = 60

    results: dict[str, Any] = {
        "generated_at_ict": datetime.now(timezone.utc).astimezone(_ICT).isoformat(timespec="seconds"),
        "roundtrip_cost_bps": roundtrip_cost_bps,
        "execution_policy": "Long/Cash non-overlapping stepped holding (step = horizon_sessions), zero look-ahead",
        "tracks": {},
    }

    for track_label, hz_map in artifacts_by_label_and_horizon.items():
        track_res: dict[str, Any] = {}
        for hz, art_dir in hz_map.items():
            art_p = _guard_not_processed(Path(art_dir), f"{track_label}_{hz}")
            if not (art_p / "registry.json").exists():
                continue
            predictor = RealDNSEArtifactPredictor(art_p)
            reg = predictor.load_registry()
            h_sess = int(reg.get("horizon_sessions") or {"1d": 1, "5d": 5, "20d": 20}[hz])
            index_symbols = tuple(reg["index_symbols"])
            index_lookup = build_index_context_lookup(indices_db, index_symbols, FeatureConfig(market_context=MarketContextConfig()))

            # Align exact chronological 15% Test start date
            common_sets = [set(str(r["trading_date"]) for r in all_stock_rows[s][warmup : len(all_stock_rows[s]) - h_sess]) for s in stock_symbols]
            common_dates = sorted(set.intersection(*common_sets))
            n_c = len(common_dates)
            te_start_i = int(n_c * 0.70) + h_sess + int(n_c * 0.15) + h_sess
            d_te_start = common_dates[te_start_i]

            per_ticker: dict[str, Any] = {}
            period_matrix: dict[str, list[list[float]]] = {"buy_and_hold": [], "ai_strategy": [], "ai_selective": []}
            for sym in stock_symbols:
                rows = all_stock_rows[sym]
                doc, dates, closes, probs = _score_artifact_series(
                    predictor, sym, rows, indices_db, stocks_db,
                    stock_symbols, index_symbols, index_lookup, peer_lookup, all_stock_rows,
                )
                te_idx = [i for i, d in enumerate(dates) if d >= d_te_start]
                sel_pol = doc.get("selective_policy") or {}
                thr = float(doc.get("decision_threshold", DECISION_THRESHOLD))
                sel_hi = float(sel_pol.get("upper_threshold", 0.58))
                sel_lo = float(sel_pol.get("lower_threshold", 0.42))

                bt = simulate_non_overlapping_backtest(
                    closes[te_idx],
                    probs[te_idx],
                    horizon_sessions=h_sess,
                    threshold=thr,
                    selective_lower=sel_lo,
                    selective_upper=sel_hi,
                    roundtrip_cost_bps=roundtrip_cost_bps,
                )
                for sk in ("buy_and_hold", "ai_strategy", "ai_selective"):
                    period_matrix[sk].append(bt["period_returns"][sk])
                per_ticker[sym] = {
                    "model_name": doc["model_name"],
                    "test_start": dates[te_idx[0]],
                    "test_end": dates[te_idx[-1]],
                    "buy_and_hold": bt["buy_and_hold"],
                    "ai_strategy": bt["ai_strategy"],
                    "ai_selective": bt["ai_selective"],
                }

            def _agg(strat_key: str) -> dict[str, Any]:
                rets = [v[strat_key]["total_return"] for v in per_ticker.values()]
                dds = [v[strat_key]["max_drawdown"] for v in per_ticker.values()]
                shs = [v[strat_key]["sharpe_annualized"] for v in per_ticker.values()]
                covs = [v[strat_key]["coverage"] for v in per_ticker.values()]
                wrs = [v[strat_key]["win_rate"] for v in per_ticker.values() if v[strat_key]["win_rate"] is not None]
                trades = sum(v[strat_key]["trades"] for v in per_ticker.values())

                # True equal-weight compounded portfolio return across the 10 tickers
                mat = period_matrix[strat_key]
                min_len = min((len(r) for r in mat), default=0)
                if min_len > 0:
                    ew_period_rets = np.mean(np.asarray([r[:min_len] for r in mat], dtype=np.float64), axis=0)
                    port_eq = np.cumprod(1.0 + ew_period_rets)
                    compounded_port_ret = float(port_eq[-1] - 1.0)
                    port_peaks = np.maximum.accumulate(np.concatenate([[1.0], port_eq]))[1:]
                    port_mdd = float(np.min((port_eq - port_peaks) / port_peaks))
                else:
                    compounded_port_ret = 0.0
                    port_mdd = 0.0

                return {
                    "mean_total_return": round(float(np.mean(rets)), 4),
                    "compounded_portfolio_return": round(compounded_port_ret, 4),
                    "portfolio_max_drawdown": round(port_mdd, 4),
                    "mean_max_drawdown": round(float(np.mean(dds)), 4),
                    "mean_sharpe": round(float(np.mean(shs)), 4),
                    "mean_coverage": round(float(np.mean(covs)), 4),
                    "mean_win_rate": round(float(np.mean(wrs)), 4) if wrs else None,
                    "total_trades": int(trades),
                    "low_trade_count_warning": trades < 30,
                }

            track_res[hz] = {
                "horizon_sessions": h_sess,
                "backtest_window": {
                    "full_history_range": f"{all_stock_rows[stock_symbols[0]][0]['trading_date']}..{all_stock_rows[stock_symbols[0]][-1]['trading_date']}",
                    "full_history_sessions": len(all_stock_rows[stock_symbols[0]]),
                    "out_of_sample_test_start": d_te_start,
                    "out_of_sample_test_end": str(all_stock_rows[stock_symbols[0]][-1]["trading_date"]),
                    "note": "Out-of-sample Test (~8.5 months), NOT a 5-year backtest.",
                },
                "portfolio_summary": {
                    "buy_and_hold": _agg("buy_and_hold"),
                    "ai_strategy": _agg("ai_strategy"),
                    "ai_selective": _agg("ai_selective"),
                },
                "per_ticker": per_ticker,
            }
        results["tracks"][track_label] = track_res
    return results
