"""AI V1 Phase D2 Upgrade: Causal feature groups, upgraded Model Zoo, Walk-Forward selection, and Platt calibration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
import hashlib
import json
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from asm_ml.core.errors import ContractError
from asm_ml.registry._daily_artifact_codec import decode_pipeline, encode_pipeline

_ICT = timezone(timedelta(hours=7))

D2_GROUP_NAMES: dict[str, tuple[str, ...]] = {
    "G_VOL_TREND": ("atr_pct_14", "adx_14", "plus_di_14", "minus_di_14"),
    "G_MOM_FLOW": ("stoch_rsi_14", "obv_roc_10", "mfi_14"),
    "G_LONG_DD": ("rel_sma_50", "rel_ema_100", "rel_sma_200", "drawdown_60", "drawdown_120"),
    "G_REGIME_BREADTH": (
        "mkt_regime_trend_vnindex",
        "mkt_regime_vol_vnindex",
        "universe_breadth_up_5d",
        "universe_breadth_above_sma20",
    ),
}

D2_MODEL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Logistic Regression", "asm_daily_logistic_regression", "logistic_regression"),
    ("Random Forest", "asm_daily_random_forest", "random_forest"),
    ("Extra Trees", "asm_daily_extra_trees", "extra_trees"),
    ("Gradient Boosting", "asm_daily_gradient_boosting", "gradient_boosting"),
    ("HistGradientBoosting", "asm_daily_hist_gradient_boosting", "hist_gradient_boosting"),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _safe_div(a: float, b: float, default: float = np.nan) -> float:
    if not isfinite(a) or not isfinite(b) or abs(b) < 1e-12:
        return default
    return a / b


def build_d2_extra_features(
    rows: list[dict[str, Any]],
    index_lookup: dict[str, dict[str, tuple[float, float]]],
    all_stock_rows: dict[str, list[dict[str, Any]]],
    dates: list[str],
) -> tuple[tuple[str, ...], np.ndarray, dict[str, tuple[int, int]]]:
    """Compute strictly causal D2 feature groups aligned 1-to-1 with `dates`."""
    n = len(rows)
    col_names: list[str] = []
    group_slices: dict[str, tuple[int, int]] = {}
    for gname, gcols in D2_GROUP_NAMES.items():
        start = len(col_names)
        col_names.extend(gcols)
        group_slices[gname] = (start, len(col_names))

    mat = np.full((n, len(col_names)), np.nan, dtype=np.float64)
    if n == 0:
        return tuple(col_names), mat, group_slices

    highs = np.asarray([float(r["high"]) for r in rows], dtype=np.float64)
    lows = np.asarray([float(r["low"]) for r in rows], dtype=np.float64)
    closes = np.asarray([float(r["close"]) for r in rows], dtype=np.float64)
    vols = np.asarray([float(r.get("volume") or 0.0) for r in rows], dtype=np.float64)

    # Precompute causal universe breadth lookup by date (strictly using date <= d)
    breadth_up_5d: dict[str, float] = {}
    breadth_above_sma20: dict[str, float] = {}
    per_sym_date_stats: dict[str, dict[str, tuple[float, float]]] = {}
    for sym, srows in all_stock_rows.items():
        s_closes = [float(r["close"]) for r in srows]
        s_dates = [str(r["trading_date"]) for r in srows]
        s_map: dict[str, tuple[float, float]] = {}
        for i in range(len(srows)):
            r5 = _safe_div(s_closes[i] - s_closes[i - 5], s_closes[i - 5]) if i >= 5 else np.nan
            sma20 = float(np.mean(s_closes[i - 19 : i + 1])) if i >= 19 else np.nan
            ab20 = 1.0 if (isfinite(sma20) and s_closes[i] > sma20) else (0.0 if isfinite(sma20) else np.nan)
            s_map[s_dates[i]] = (r5, ab20)
        per_sym_date_stats[sym] = s_map

    for d_str in dates:
        up_vals = []
        ab_vals = []
        for s_map in per_sym_date_stats.values():
            st = s_map.get(d_str)
            if st is not None:
                if isfinite(st[0]):
                    up_vals.append(1.0 if st[0] > 0 else 0.0)
                if isfinite(st[1]):
                    ab_vals.append(st[1])
        breadth_up_5d[d_str] = float(np.mean(up_vals)) if up_vals else np.nan
        breadth_above_sma20[d_str] = float(np.mean(ab_vals)) if ab_vals else np.nan

    # Causal OBV and EMA100 state
    obv = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        if closes[i] > closes[i - 1]:
            obv[i] = obv[i - 1] + vols[i]
        elif closes[i] < closes[i - 1]:
            obv[i] = obv[i - 1] - vols[i]
        else:
            obv[i] = obv[i - 1]

    alpha_100 = 2.0 / 101.0
    ema100 = np.full(n, np.nan, dtype=np.float64)
    if n >= 100:
        ema100[99] = float(np.mean(closes[:100]))
        for i in range(100, n):
            ema100[i] = alpha_100 * closes[i] + (1.0 - alpha_100) * ema100[i - 1]

    # Causal RSI-14 for StochRSI
    rsi14 = np.full(n, np.nan, dtype=np.float64)
    if n >= 15:
        deltas = np.diff(closes)
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)
        avg_g = float(np.mean(gains[:14]))
        avg_l = float(np.mean(losses[:14]))
        rsi14[14] = 100.0 if avg_l < 1e-12 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
        for i in range(15, n):
            avg_g = (avg_g * 13.0 + gains[i - 1]) / 14.0
            avg_l = (avg_l * 13.0 + losses[i - 1]) / 14.0
            rsi14[i] = 100.0 if avg_l < 1e-12 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)

    vn_map = index_lookup.get("VNINDEX", {})
    vn_hist_ret5: list[float] = []

    for i in range(n):
        c = closes[i]
        # G_VOL_TREND: atr_pct_14, adx_14, plus_di_14, minus_di_14
        if i >= 14:
            trs = []
            pdms = []
            mdms = []
            for j in range(i - 13, i + 1):
                tr = max(highs[j] - lows[j], abs(highs[j] - closes[j - 1]), abs(lows[j] - closes[j - 1]))
                up_m = highs[j] - highs[j - 1]
                dn_m = lows[j - 1] - lows[j]
                pdm = up_m if (up_m > dn_m and up_m > 0) else 0.0
                mdm = dn_m if (dn_m > up_m and dn_m > 0) else 0.0
                trs.append(tr)
                pdms.append(pdm)
                mdms.append(mdm)
            atr = float(np.mean(trs))
            mat[i, 0] = _safe_div(atr, c)
            pdi = 100.0 * _safe_div(float(np.mean(pdms)), atr, 0.0)
            mdi = 100.0 * _safe_div(float(np.mean(mdms)), atr, 0.0)
            dx = 100.0 * _safe_div(abs(pdi - mdi), pdi + mdi, 0.0)
            mat[i, 1] = dx / 100.0
            mat[i, 2] = pdi / 100.0
            mat[i, 3] = mdi / 100.0

        # G_MOM_FLOW: stoch_rsi_14, obv_roc_10, mfi_14
        if i >= 27 and np.isfinite(rsi14[i - 13 : i + 1]).all():
            win = rsi14[i - 13 : i + 1]
            rmin, rmax = float(np.min(win)), float(np.max(win))
            mat[i, 4] = _safe_div(rsi14[i] - rmin, rmax - rmin, 0.5)
        if i >= 10:
            denom = abs(obv[i - 10]) + float(np.mean(vols[i - 9 : i + 1])) + 1.0
            mat[i, 5] = _safe_div(obv[i] - obv[i - 10], denom, 0.0)
        if i >= 14:
            pos_mf = 0.0
            neg_mf = 0.0
            for j in range(i - 13, i + 1):
                tp_cur = (highs[j] + lows[j] + closes[j]) / 3.0
                tp_prv = (highs[j - 1] + lows[j - 1] + closes[j - 1]) / 3.0
                mf = tp_cur * vols[j]
                if tp_cur > tp_prv:
                    pos_mf += mf
                elif tp_cur < tp_prv:
                    neg_mf += mf
            if pos_mf + neg_mf > 0:
                mat[i, 6] = pos_mf / (pos_mf + neg_mf)
            else:
                mat[i, 6] = 0.5

        # G_LONG_DD: rel_sma_50, rel_ema_100, rel_sma_200, drawdown_60, drawdown_120
        if i >= 49:
            s50 = float(np.mean(closes[i - 49 : i + 1]))
            mat[i, 7] = _safe_div(c - s50, s50)
        if i >= 99 and isfinite(ema100[i]):
            mat[i, 8] = _safe_div(c - ema100[i], ema100[i])
        if i >= 199:
            s200 = float(np.mean(closes[i - 199 : i + 1]))
            mat[i, 9] = _safe_div(c - s200, s200)
        if i >= 59:
            pk60 = float(np.max(closes[i - 59 : i + 1]))
            mat[i, 10] = _safe_div(c - pk60, pk60)
        if i >= 119:
            pk120 = float(np.max(closes[i - 119 : i + 1]))
            mat[i, 11] = _safe_div(c - pk120, pk120)

        # G_REGIME_BREADTH: mkt_regime_trend_vnindex, mkt_regime_vol_vnindex, breadth_up_5d, breadth_above_sma20
        vn_pair = vn_map.get(dates[i])
        if vn_pair is not None and len(vn_pair) >= 2:
            r5_vn = vn_pair[1]
            if r5_vn is not None and isfinite(r5_vn):
                vn_hist_ret5.append(float(r5_vn))
                mat[i, 12] = float(r5_vn)
            if len(vn_hist_ret5) >= 20:
                mat[i, 13] = float(np.std(vn_hist_ret5[-20:]))
        mat[i, 14] = breadth_up_5d.get(dates[i], np.nan)
        mat[i, 15] = breadth_above_sma20.get(dates[i], np.nan)

    return tuple(col_names), mat, group_slices


def _build_d2_pipeline(kind: str, params: dict[str, Any], seed: int = 42) -> Pipeline:
    if kind == "logistic_regression":
        est = LogisticRegression(
            solver="liblinear",
            random_state=seed,
            max_iter=int(params.get("max_iter", 400)),
            C=float(params["C"]),
        )
    elif kind == "random_forest":
        est = RandomForestClassifier(
            n_estimators=int(params["estimators"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            random_state=seed,
            n_jobs=1,
        )
    elif kind == "extra_trees":
        est = ExtraTreesClassifier(
            n_estimators=int(params["estimators"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            random_state=seed,
            n_jobs=1,
        )
    elif kind == "gradient_boosting":
        est = GradientBoostingClassifier(
            loss="log_loss",
            n_estimators=int(params["estimators"]),
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            subsample=float(params["subsample"]),
            n_iter_no_change=None,
            random_state=seed,
        )
    elif kind == "hist_gradient_boosting":
        est = HistGradientBoostingClassifier(
            max_iter=int(params["max_iter"]),
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            l2_regularization=float(params["l2_regularization"]),
            early_stopping=False,
            random_state=seed,
        )
    else:
        raise ContractError("UNSUPPORTED_MODEL_KIND", f"Unsupported D2 model kind: {kind}")
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", est)])


def _d2_candidate_grid(kind: str) -> list[dict[str, Any]]:
    if kind == "logistic_regression":
        return [{"max_iter": 400, "C": c} for c in (0.01, 0.05, 0.1, 0.5, 1.0, 5.0)]
    if kind == "random_forest":
        return [
            {"estimators": est, "max_depth": d, "min_samples_leaf": msl}
            for est, d, msl in ((128, 3, 5), (160, 4, 10), (200, 5, 15))
        ]
    if kind == "extra_trees":
        return [
            {"estimators": est, "max_depth": d, "min_samples_leaf": msl}
            for est, d, msl in ((128, 4, 5), (200, 5, 10), (200, 6, 15))
        ]
    if kind == "gradient_boosting":
        return [
            {"estimators": est, "max_depth": d, "learning_rate": lr, "min_samples_leaf": msl, "subsample": sub}
            for est, d, lr, msl, sub in (
                (64, 2, 0.05, 15, 0.75),
                (96, 3, 0.03, 20, 0.80),
                (128, 3, 0.03, 25, 0.85),
            )
        ]
    if kind == "hist_gradient_boosting":
        return [
            {"max_iter": mi, "max_depth": d, "learning_rate": lr, "min_samples_leaf": msl, "l2_regularization": l2}
            for mi, d, lr, msl, l2 in (
                (64, 3, 0.05, 20, 1.0),
                (96, 3, 0.03, 25, 2.0),
                (128, 4, 0.03, 30, 5.0),
            )
        ]
    return []


def select_features_train_only(x_train: np.ndarray, *, corr_threshold: float = 0.92) -> list[int]:
    """Prune near-constant and highly collinear features using ONLY Train data."""
    n_cols = x_train.shape[1]
    imp = SimpleImputer(strategy="median")
    x_imp = imp.fit_transform(x_train)
    stds = np.std(x_imp, axis=0)
    keep = [i for i in range(n_cols) if isfinite(float(stds[i])) and float(stds[i]) > 1e-8]
    if len(keep) <= 5:
        return list(range(n_cols))
    sub = x_imp[:, keep]
    corr = np.corrcoef(sub, rowvar=False)
    selected: list[int] = []
    for idx_pos, orig_idx in enumerate(keep):
        redundant = False
        for sel_orig in selected:
            sel_pos = keep.index(sel_orig)
            c_val = abs(float(corr[idx_pos, sel_pos]))
            if isfinite(c_val) and c_val > corr_threshold:
                redundant = True
                break
        if not redundant:
            selected.append(orig_idx)
    return selected if len(selected) >= 5 else list(range(n_cols))


def fit_platt_if_improved(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Fit Platt Scaling on independent Calibration set; keep only if Brier or LogLoss improves."""
    raw_brier = float(brier_score_loss(cal_y, np.clip(cal_probs, 1e-6, 1 - 1e-6)))
    raw_ll = float(log_loss(cal_y, np.clip(cal_probs, 1e-6, 1 - 1e-6), labels=[0, 1]))
    if len(cal_y) < 30 or len(np.unique(cal_y)) < 2:
        return None, {"method": "none_raw", "cal_brier_raw": round(raw_brier, 4), "cal_logloss_raw": round(raw_ll, 4)}

    clipped = np.clip(cal_probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=200)
    lr.fit(logits, cal_y)
    cal_p = lr.predict_proba(logits)[:, 1]
    cal_brier = float(brier_score_loss(cal_y, np.clip(cal_p, 1e-6, 1 - 1e-6)))
    cal_ll = float(log_loss(cal_y, np.clip(cal_p, 1e-6, 1 - 1e-6), labels=[0, 1]))
    if cal_brier < raw_brier - 1e-4 or cal_ll < raw_ll - 1e-4:
        params = {"method": "platt", "coef": float(lr.coef_[0, 0]), "intercept": float(lr.intercept_[0])}
        info = {
            "method": "platt",
            "cal_brier_raw": round(raw_brier, 4),
            "cal_brier_calibrated": round(cal_brier, 4),
            "cal_logloss_raw": round(raw_ll, 4),
            "cal_logloss_calibrated": round(cal_ll, 4),
        }
        return params, info
    return None, {
        "method": "none_raw",
        "cal_brier_raw": round(raw_brier, 4),
        "cal_brier_platt": round(cal_brier, 4),
        "cal_logloss_raw": round(raw_ll, 4),
        "cal_logloss_platt": round(cal_ll, 4),
    }


def apply_platt(probs: np.ndarray, platt_params: dict[str, Any] | None) -> np.ndarray:
    if not platt_params or platt_params.get("method") != "platt":
        return probs
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    z = np.clip(float(platt_params["coef"]) * logits + float(platt_params["intercept"]), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _wf_composite_score(fold_metrics: list[dict[str, Any]]) -> float:
    if not fold_metrics:
        return -999.0
    bals = [float(m["balanced_accuracy"]) for m in fold_metrics if m.get("balanced_accuracy") is not None]
    aucs = [float(m["roc_auc"]) for m in fold_metrics if m.get("roc_auc") is not None]
    lls = [float(m["log_loss"]) for m in fold_metrics if m.get("log_loss") is not None]
    if not bals:
        return -999.0
    mean_bal = float(np.mean(bals))
    std_bal = float(np.std(bals))
    mean_auc = float(np.mean(aucs)) if aucs else 0.5
    mean_ll = float(np.mean(lls)) if lls else 0.7
    return round(0.50 * mean_bal + 0.30 * mean_auc - 0.15 * mean_ll - 0.25 * std_bal, 6)


def train_d2_candidate_models(
    *,
    data_dir: str | Path,
    config_dir: str | Path,
    artifacts_dir: str | Path,
    horizon_sessions: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Train AI V1 D2 candidate models into an isolated candidate directory."""
    from asm_ml.forecasting.dnse_real_training import (
        DEFAULT_SELECTIVE_MARGIN,
        DECISION_THRESHOLD,
        PROVENANCE_LIMITATIONS,
        SUPPORTED_HORIZONS,
        _evaluate_predictions,
        _evaluate_selective_predictions,
        _fit_nonneg_meta_logistic,
        _guard_not_processed,
        _positive_probabilities,
        _predict_meta_probs,
        _read_ohlcv_series,
        _select_confidence_margin_on_val,
        _select_threshold_on_val,
        build_causal_feature_matrix,
        build_index_context_lookup,
        build_universe_peer_lookup,
        compute_schema_digest,
        load_market_index_symbols,
        load_target_stock_symbols,
    )
    from asm_ml.features.context import MarketContextConfig
    from asm_ml.features.daily import FeatureConfig

    if horizon_sessions not in SUPPORTED_HORIZONS:
        raise ContractError("UNSUPPORTED_HORIZON", f"Unsupported horizon: {horizon_sessions}")
    horizon_code, horizon_label = SUPPORTED_HORIZONS[horizon_sessions]

    data_root = _guard_not_processed(Path(data_dir), "data_dir")
    out_root = _guard_not_processed(Path(artifacts_dir), "artifacts_dir")
    # Fail-closed guard: never overwrite production V1 directories
    if out_root.name in {"dnse_models", "dnse_models_5d", "dnse_models_20d"}:
        raise ContractError(
            "PRODUCTION_ARTIFACT_PROTECTED",
            f"Refusing to write candidate models into protected production directory: {out_root}",
        )

    cfg_root = Path(config_dir).resolve()
    stocks_db = data_root / "market_data.sqlite"
    indices_db = data_root / "indices" / "market_data.sqlite"
    stock_symbols = load_target_stock_symbols(cfg_root)

    feature_config = FeatureConfig(market_context=MarketContextConfig())
    all_idx = load_market_index_symbols(cfg_root)
    index_lookup_all = build_index_context_lookup(indices_db, all_idx, feature_config)

    # Filter indices with >=50 Train observations (same cutoff rule as V1)
    sample_dates = [r["trading_date"] for r in _read_ohlcv_series(stocks_db, stock_symbols[0])]
    train_cutoff = sample_dates[int(len(sample_dates) * 0.70) - 1]
    index_symbols = tuple(
        idx for idx in all_idx
        if sum(1 for d, p in index_lookup_all.get(idx, {}).items() if d <= train_cutoff and p[0] is not None and p[1] is not None) >= 50
    )
    index_lookup = {idx: index_lookup_all[idx] for idx in index_symbols}
    peer_lookup = build_universe_peer_lookup(stocks_db, stock_symbols)

    all_stock_rows = {sym: _read_ohlcv_series(stocks_db, sym) for sym in stock_symbols}
    warmup = 60
    purge_gap = int(horizon_sessions)

    raw_by_ticker: dict[str, dict[str, Any]] = {}
    common_sets: list[set[str]] = []
    f0_names: tuple[str, ...] = ()
    extra_names: tuple[str, ...] = ()
    extra_slices: dict[str, tuple[int, int]] = {}

    for sym in stock_symbols:
        rows = all_stock_rows[sym]
        f0_n, dates, x_f0 = build_causal_feature_matrix(
            rows, index_symbols, index_lookup, feature_config, peer_lookup=peer_lookup
        )
        ex_n, x_ex, ex_sl = build_d2_extra_features(rows, index_lookup, all_stock_rows, dates)
        f0_names, extra_names, extra_slices = f0_n, ex_n, ex_sl
        closes = [float(r["close"]) for r in rows]
        idx_valid = list(range(warmup, len(rows) - horizon_sessions))
        y_lab = np.asarray([1 if closes[i + horizon_sessions] > closes[i] else 0 for i in idx_valid], dtype=np.int64)
        d_lab = [dates[i] for i in idx_valid]
        raw_by_ticker[sym] = {
            "x_f0": x_f0[idx_valid],
            "x_ex": x_ex[idx_valid],
            "y": y_lab,
            "dates": d_lab,
        }
        common_sets.append(set(d_lab))

    common_dates = sorted(set.intersection(*common_sets))
    n_c = len(common_dates)
    tr_end_i = int(n_c * 0.70)
    va_start_i = tr_end_i + purge_gap
    va_end_i = va_start_i + int(n_c * 0.15)
    te_start_i = va_end_i + purge_gap
    # Split Val+Cal chronologically with purge_gap for independent Platt calibration
    mid_vc = va_start_i + (va_end_i - va_start_i) // 2
    cal_start_i = min(va_end_i - 20, mid_vc + purge_gap)

    d_tr_cut = common_dates[tr_end_i - 1]
    d_va_start = common_dates[va_start_i]
    d_va_cut = common_dates[mid_vc - 1]
    d_cal_start = common_dates[cal_start_i]
    d_vc_cut = common_dates[va_end_i - 1]
    d_te_start = common_dates[te_start_i]

    # Step 1: Feature Group Walk-Forward Ablation (pooled Train+Val, NEVER Test)
    def _build_pooled_tv(use_groups: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
        cols_names = list(f0_names)
        for g in use_groups:
            cols_names.extend(D2_GROUP_NAMES[g])
        xs, ys, ds = [], [], []
        for sym in stock_symbols:
            rec = raw_by_ticker[sym]
            mask = [i for i, d in enumerate(rec["dates"]) if d <= d_vc_cut]
            parts = [rec["x_f0"][mask]]
            for g in use_groups:
                s_i, e_i = extra_slices[g]
                parts.append(rec["x_ex"][mask, s_i:e_i])
            xs.append(np.hstack(parts))
            ys.append(rec["y"][mask])
            ds.extend([rec["dates"][i] for i in mask])
        return np.vstack(xs), np.concatenate(ys), np.asarray(ds), tuple(cols_names)

    def _eval_wf_pooled(x_tv: np.ndarray, y_tv: np.ndarray, d_tv: np.ndarray, kind: str, params: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
        u_dates = sorted(set(d_tv.tolist()))
        edges = np.linspace(max(120, len(u_dates) // 2), len(u_dates), 5, dtype=int)
        fold_evs = []
        for fi in range(4):
            vs_i, ve_i = int(edges[fi]), int(edges[fi + 1])
            tr_i = vs_i - purge_gap
            if tr_i < 80 or ve_i <= vs_i:
                continue
            tr_m = d_tv <= u_dates[tr_i - 1]
            va_m = (d_tv >= u_dates[vs_i]) & (d_tv <= u_dates[ve_i - 1])
            if int(np.sum(tr_m)) < 100 or int(np.sum(va_m)) < 30:
                continue
            y_tr_f, y_va_f = y_tv[tr_m], y_tv[va_m]
            if len(np.unique(y_tr_f)) < 2 or len(np.unique(y_va_f)) < 2:
                continue
            pipe = _build_d2_pipeline(kind, params, seed=seed)
            pipe.fit(x_tv[tr_m], y_tr_f)
            probs = pipe.predict_proba(x_tv[va_m])[:, 1]
            maj = 1 if int(np.sum(y_tr_f == 1)) >= int(np.sum(y_tr_f == 0)) else 0
            fold_evs.append(_evaluate_predictions(y_va_f, probs, threshold=DECISION_THRESHOLD, majority_class=maj))
        return _wf_composite_score(fold_evs), fold_evs

    probe_params = {"estimators": 96, "max_depth": 3, "learning_rate": 0.03, "min_samples_leaf": 20, "subsample": 0.80}
    x_base_tv, y_base_tv, d_base_tv, _ = _build_pooled_tv(())
    base_wf_score, _ = _eval_wf_pooled(x_base_tv, y_base_tv, d_base_tv, "gradient_boosting", probe_params)

    accepted_groups: list[str] = []
    ablation_log: dict[str, Any] = {"F0_wf_score": base_wf_score}
    for gname in D2_GROUP_NAMES:
        cand_groups = tuple(accepted_groups + [gname])
        x_g, y_g, d_g, _ = _build_pooled_tv(cand_groups)
        g_score, _ = _eval_wf_pooled(x_g, y_g, d_g, "gradient_boosting", probe_params)
        improved = g_score > base_wf_score + 0.001
        ablation_log[gname] = {"wf_score": g_score, "accepted": improved}
        if improved:
            accepted_groups.append(gname)
            base_wf_score = g_score

    kept_groups = tuple(accepted_groups)
    all_feature_names = list(f0_names)
    for g in kept_groups:
        all_feature_names.extend(D2_GROUP_NAMES[g])
    full_feature_names = tuple(all_feature_names)

    # Assemble per-ticker partitions with accepted feature groups
    prepared: dict[str, dict[str, Any]] = {}
    pool_tr_x, pool_tr_y, pool_tr_d = [], [], []
    pool_tv_x, pool_tv_y, pool_tv_d = [], [], []

    for sym in stock_symbols:
        rec = raw_by_ticker[sym]
        parts = [rec["x_f0"]]
        for g in kept_groups:
            s_i, e_i = extra_slices[g]
            parts.append(rec["x_ex"][:, s_i:e_i])
        x_full = np.hstack(parts)
        dates_s = rec["dates"]
        y_s = rec["y"]

        tr_m = [i for i, d in enumerate(dates_s) if d <= d_tr_cut]
        va_m = [i for i, d in enumerate(dates_s) if d_va_start <= d <= d_va_cut]
        cal_m = [i for i, d in enumerate(dates_s) if d_cal_start <= d <= d_vc_cut]
        vc_m = [i for i, d in enumerate(dates_s) if d_va_start <= d <= d_vc_cut]
        tv_m = [i for i, d in enumerate(dates_s) if d <= d_vc_cut]
        te_m = [i for i, d in enumerate(dates_s) if d >= d_te_start]

        prepared[sym] = {
            "x_tr": x_full[tr_m], "y_tr": y_s[tr_m], "d_tr": [dates_s[i] for i in tr_m],
            "x_va": x_full[va_m], "y_va": y_s[va_m], "d_va": [dates_s[i] for i in va_m],
            "x_cal": x_full[cal_m], "y_cal": y_s[cal_m], "d_cal": [dates_s[i] for i in cal_m],
            "x_vc": x_full[vc_m], "y_vc": y_s[vc_m], "d_vc": [dates_s[i] for i in vc_m],
            "x_tv": x_full[tv_m], "y_tv": y_s[tv_m], "d_tv": np.asarray([dates_s[i] for i in tv_m]),
            "x_te": x_full[te_m], "y_te": y_s[te_m], "d_te": [dates_s[i] for i in te_m],
        }
        pool_tr_x.append(x_full[tr_m])
        pool_tr_y.append(y_s[tr_m])
        pool_tr_d.extend([dates_s[i] for i in tr_m])
        pool_tv_x.append(x_full[tv_m])
        pool_tv_y.append(y_s[tv_m])
        pool_tv_d.extend([dates_s[i] for i in tv_m])

    x_pool_tr = np.vstack(pool_tr_x)
    y_pool_tr = np.concatenate(pool_tr_y)
    d_pool_tr = np.asarray(pool_tr_d)
    x_pool_tv = np.vstack(pool_tv_x)
    y_pool_tv = np.concatenate(pool_tv_y)
    d_pool_tv = np.asarray(pool_tv_d)

    # Step 2: Train-only Feature Selection
    sel_indices = select_features_train_only(x_pool_tr, corr_threshold=0.92)
    selected_feature_names = tuple(full_feature_names[i] for i in sel_indices)
    schema_digest = compute_schema_digest(selected_feature_names)
    feature_version = f"daily-d2-v1+{'+'.join(kept_groups) if kept_groups else 'f0'}+fs{len(sel_indices)}"

    # Step 3: Tune each model family on Pooled Walk-Forward (strictly Train+Val, never Test)
    best_pooled: dict[str, dict[str, Any]] = {}
    for disp_name, m_id, m_kind in D2_MODEL_SPECS:
        best_cfg = None
        best_score = -999.0
        best_folds: list[dict[str, Any]] = []
        for params in _d2_candidate_grid(m_kind):
            sc, f_evs = _eval_wf_pooled(x_pool_tv[:, sel_indices], y_pool_tv, d_pool_tv, m_kind, params)
            if best_cfg is None or sc > best_score:
                best_cfg = params
                best_score = sc
                best_folds = f_evs
        assert best_cfg is not None
        pipe = _build_d2_pipeline(m_kind, best_cfg, seed=seed)
        pipe.fit(x_pool_tr[:, sel_indices], y_pool_tr)
        enc = encode_pipeline(pipe)
        restored = decode_pipeline(enc)
        diff = float(np.max(np.abs(pipe.predict_proba(x_pool_tr[:32, sel_indices]) - restored.predict_proba(x_pool_tr[:32, sel_indices]))))
        if diff > 1e-12:
            raise ContractError("ARTIFACT_ROUNDTRIP_DRIFT", f"Codec drift {diff} for {m_kind}")
        best_pooled[disp_name] = {
            "model_id": m_id,
            "model_kind": m_kind,
            "params": best_cfg,
            "wf_score": best_score,
            "wf_folds": best_folds,
            "pipeline": restored,
            "encoded": enc,
            "max_diff": diff,
        }

    # Global OOF Stacking meta-model on pooled Train
    u_tr_dates = sorted(set(d_pool_tr.tolist()))
    oof_edges = np.linspace(max(100, len(u_tr_dates) // 3), len(u_tr_dates), 6, dtype=int)
    oof_x_parts, oof_y_parts = [], []
    for fi in range(5):
        vs_i, ve_i = int(oof_edges[fi]), int(oof_edges[fi + 1])
        tr_i = vs_i - purge_gap
        if tr_i < 60 or ve_i <= vs_i:
            continue
        tr_m = d_pool_tr <= u_tr_dates[tr_i - 1]
        va_m = (d_pool_tr >= u_tr_dates[vs_i]) & (d_pool_tr <= u_tr_dates[ve_i - 1])
        if int(np.sum(tr_m)) < 80 or int(np.sum(va_m)) < 25:
            continue
        y_tr_g, y_va_g = y_pool_tr[tr_m], y_pool_tr[va_m]
        if len(np.unique(y_tr_g)) < 2:
            continue
        cols = []
        for disp_name, _, m_kind in D2_MODEL_SPECS:
            bp = _build_d2_pipeline(m_kind, best_pooled[disp_name]["params"], seed=seed)
            bp.fit(x_pool_tr[tr_m][:, sel_indices], y_tr_g)
            cols.append(_positive_probabilities(bp, x_pool_tr[va_m][:, sel_indices]))
        oof_x_parts.append(np.column_stack(cols))
        oof_y_parts.append(y_va_g)

    stack_meta: tuple[np.ndarray, float] | None = None
    if oof_x_parts:
        gx = np.vstack(oof_x_parts)
        gy = np.concatenate(oof_y_parts)
        if len(np.unique(gy)) >= 2 and len(gy) >= 60:
            stack_meta = _fit_nonneg_meta_logistic(gx, gy)

    out_root.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(timezone.utc).astimezone(_ICT).isoformat(timespec="seconds")
    registry_tickers: dict[str, Any] = {}
    per_ticker_summary: dict[str, Any] = {}
    total_artifacts = 0

    for sym in stock_symbols:
        p_rec = prepared[sym]
        x_tr_s = p_rec["x_tr"][:, sel_indices]
        x_va_s = p_rec["x_va"][:, sel_indices]
        x_cal_s = p_rec["x_cal"][:, sel_indices]
        x_vc_s = p_rec["x_vc"][:, sel_indices]
        x_tv_s = p_rec["x_tv"][:, sel_indices]
        x_te_s = p_rec["x_te"][:, sel_indices]
        y_tr_s, y_va_s, y_cal_s, y_vc_s, y_tv_s, y_te_s = (
            p_rec["y_tr"], p_rec["y_va"], p_rec["y_cal"], p_rec["y_vc"], p_rec["y_tv"], p_rec["y_te"]
        )
        d_tv_s = p_rec["d_tv"]
        maj_cls = 1 if int(np.sum(y_tr_s == 1)) >= int(np.sum(y_tr_s == 0)) else 0

        ticker_dir = out_root / sym
        ticker_dir.mkdir(parents=True, exist_ok=True)
        artifact_entries: dict[str, Any] = {}
        val_rows, test_rows = [], []
        base_pipes: list[Pipeline] = []

        best_single_name = None
        best_single_score = -999.0

        for disp_name, m_id, m_kind in D2_MODEL_SPECS:
            pool_info = best_pooled[disp_name]
            pool_pipe = pool_info["pipeline"]
            # Evaluate pooled model on ticker's own Walk-Forward folds
            u_d_t = sorted(set(d_tv_s.tolist()))
            edges_t = np.linspace(max(80, len(u_d_t) // 2), len(u_d_t), 5, dtype=int)
            wf_pool_evs = []
            wf_local_evs = []
            for fi in range(4):
                vs_i, ve_i = int(edges_t[fi]), int(edges_t[fi + 1])
                tr_i = vs_i - purge_gap
                if tr_i < 60 or ve_i <= vs_i:
                    continue
                tr_m = d_tv_s <= u_d_t[tr_i - 1]
                va_m = (d_tv_s >= u_d_t[vs_i]) & (d_tv_s <= u_d_t[ve_i - 1])
                if int(np.sum(tr_m)) < 60 or int(np.sum(va_m)) < 20:
                    continue
                if len(np.unique(y_tv_s[tr_m])) < 2 or len(np.unique(y_tv_s[va_m])) < 2:
                    continue
                lp = _build_d2_pipeline(m_kind, pool_info["params"], seed=seed)
                lp.fit(x_tv_s[tr_m], y_tv_s[tr_m])
                wf_local_evs.append(_evaluate_predictions(y_tv_s[va_m], _positive_probabilities(lp, x_tv_s[va_m]), threshold=DECISION_THRESHOLD, majority_class=maj_cls))
                wf_pool_evs.append(_evaluate_predictions(y_tv_s[va_m], _positive_probabilities(pool_pipe, x_tv_s[va_m]), threshold=DECISION_THRESHOLD, majority_class=maj_cls))

            pool_wf_sc = _wf_composite_score(wf_pool_evs)
            local_wf_sc = _wf_composite_score(wf_local_evs)
            use_local = local_wf_sc >= pool_wf_sc + 0.02

            if use_local:
                local_pipe = _build_d2_pipeline(m_kind, pool_info["params"], seed=seed)
                local_pipe.fit(x_tr_s, y_tr_s)
                chosen_pipe = decode_pipeline(encode_pipeline(local_pipe))
                source_mode = "per_ticker"
                wf_sc = local_wf_sc
                wf_evs = wf_local_evs
            else:
                chosen_pipe = pool_pipe
                source_mode = "pooled"
                wf_sc = pool_wf_sc
                wf_evs = wf_pool_evs

            base_pipes.append(chosen_pipe)
            raw_va = _positive_probabilities(chosen_pipe, x_va_s)
            raw_cal = _positive_probabilities(chosen_pipe, x_cal_s)
            raw_vc = _positive_probabilities(chosen_pipe, x_vc_s)
            raw_te = _positive_probabilities(chosen_pipe, x_te_s)

            platt_params, cal_info = fit_platt_if_improved(raw_cal, y_cal_s)
            cal_va = apply_platt(raw_va, platt_params)
            cal_vc = apply_platt(raw_vc, platt_params)
            cal_te = apply_platt(raw_te, platt_params)

            best_thr, val_ev = _select_threshold_on_val(y_va_s, cal_va, majority_class=maj_cls)
            val_ev["wf_composite_score"] = wf_sc
            val_ev["wf_balanced_accuracy"] = round(float(np.mean([e["balanced_accuracy"] for e in wf_evs])), 4) if wf_evs else None
            val_ev["calibration"] = cal_info

            sel_margin, val_sel = _select_confidence_margin_on_val(y_vc_s, cal_vc)
            test_ev = _evaluate_predictions(y_te_s, cal_te, threshold=best_thr, majority_class=maj_cls)
            test_sel = _evaluate_selective_predictions(y_te_s, cal_te, margin=sel_margin)
            test_ev["selective_prediction"] = test_sel
            test_ev["selective_margin"] = sel_margin
            test_ev["selective_accuracy"] = test_sel["accuracy"]
            test_ev["selective_coverage"] = test_sel["coverage"]
            test_ev["calibration"] = cal_info

            if best_single_name is None or wf_sc > best_single_score:
                best_single_name = disp_name
                best_single_score = wf_sc

            enc_pipe = encode_pipeline(chosen_pipe)
            pipe_sha = _sha256_bytes(_canonical_json_bytes(enc_pipe))
            art_doc = {
                "schema_version": "asm-dnse-daily-artifact-v1",
                "evidence_class": "real_dnse",
                "data_source": f"DNSE / Entrade chart SQLite ({len(index_symbols)} covered market indices)",
                "data_readiness_status": "NOT_READY",
                "provider_permission_status": "NEEDS_PROVIDER_CONFIRMATION",
                "runtime_gate_status": "BLOCKED",
                "real_readiness_eligible": False,
                "provenance_limitations": PROVENANCE_LIMITATIONS,
                "ticker": sym,
                "model_id": m_id,
                "model_name": disp_name,
                "model_kind": m_kind,
                "model_role": "D2 Candidate",
                "source_mode": source_mode,
                "model_version": "2.0.0-d2-candidate",
                "trained_at": trained_at,
                "horizon": horizon_code,
                "horizon_sessions": horizon_sessions,
                "horizon_label": horizon_label,
                "decision_threshold": best_thr,
                "platt_calibration": platt_params,
                "selective_policy": {
                    "confidence_margin": round(float(sel_margin), 4),
                    "lower_threshold": round(0.5 - float(sel_margin), 4),
                    "upper_threshold": round(0.5 + float(sel_margin), 4),
                    "selection_basis": "Validation selective accuracy locked before Test",
                },
                "feature_version": feature_version,
                "feature_names": list(selected_feature_names),
                "selected_feature_indices": sel_indices,
                "accepted_d2_groups": list(kept_groups),
                "schema_digest": schema_digest,
                "validation_metrics": {k: v for k, v in val_ev.items() if k != "roc_curve"},
                "test_metrics": {k: v for k, v in test_ev.items() if k != "roc_curve"},
                "pipeline_sha256": pipe_sha,
                "pipeline": enc_pipe,
            }
            art_path = ticker_dir / f"{m_id}.json"
            art_bytes = json.dumps(art_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            art_path.write_bytes(art_bytes)
            total_artifacts += 1
            artifact_entries[disp_name] = {
                "model_id": m_id,
                "model_kind": m_kind,
                "relative_path": f"{sym}/{m_id}.json",
                "file_sha256": _sha256_bytes(art_bytes),
                "pipeline_sha256": pipe_sha,
                "source_mode": source_mode,
                "decision_threshold": best_thr,
                "wf_composite_score": wf_sc,
                "test_accuracy": test_ev["accuracy"],
                "test_balanced_accuracy": test_ev["balanced_accuracy"],
                "test_roc_auc": test_ev["roc_auc"],
            }
            val_rows.append({"model": disp_name, "model_id": m_id, **{k: v for k, v in val_ev.items() if k != "roc_curve"}})
            test_rows.append({"model": disp_name, "model_id": m_id, **{k: v for k, v in test_ev.items() if k != "roc_curve"}})

        # Evaluate OOF Stacking vs Best Single Model fallback
        selected_name = best_single_name
        assert selected_name is not None
        if stack_meta is not None:
            coef, intercept = stack_meta
            va_base = np.column_stack([_positive_probabilities(bp, x_va_s) for bp in base_pipes])
            cal_base = np.column_stack([_positive_probabilities(bp, x_cal_s) for bp in base_pipes])
            vc_base = np.column_stack([_positive_probabilities(bp, x_vc_s) for bp in base_pipes])
            te_base = np.column_stack([_positive_probabilities(bp, x_te_s) for bp in base_pipes])

            st_platt, st_cal_info = fit_platt_if_improved(_predict_meta_probs(cal_base, coef, intercept), y_cal_s)
            st_va_p = apply_platt(_predict_meta_probs(va_base, coef, intercept), st_platt)
            st_vc_p = apply_platt(_predict_meta_probs(vc_base, coef, intercept), st_platt)
            st_te_p = apply_platt(_predict_meta_probs(te_base, coef, intercept), st_platt)

            st_thr, st_val_ev = _select_threshold_on_val(y_va_s, st_va_p, majority_class=maj_cls)
            st_wf_sc = _wf_composite_score([st_val_ev])
            st_margin, _ = _select_confidence_margin_on_val(y_vc_s, st_vc_p)
            st_test_ev = _evaluate_predictions(y_te_s, st_te_p, threshold=st_thr, majority_class=maj_cls)
            st_test_sel = _evaluate_selective_predictions(y_te_s, st_te_p, margin=st_margin)
            st_test_ev["selective_prediction"] = st_test_sel
            st_test_ev["selective_margin"] = st_margin
            st_test_ev["selective_accuracy"] = st_test_sel["accuracy"]
            st_test_ev["selective_coverage"] = st_test_sel["coverage"]
            st_test_ev["calibration"] = st_cal_info

            # Best Single Model fallback: only keep Stacking if it strictly beats best single model on WF score
            if st_wf_sc > best_single_score + 0.005:
                selected_name = "OOF Stacking (Meta-Model)"

            meta_payload = {
                "schema_version": "asm-dnse-oof-meta-v1",
                "artifact_type": "oof_stacking_meta",
                "base_models": [m[0] for m in D2_MODEL_SPECS],
                "meta_coef": [round(float(c), 8) for c in coef.tolist()],
                "meta_intercept": round(float(intercept), 8),
            }
            m_sha = _sha256_bytes(_canonical_json_bytes(meta_payload))
            st_doc = {
                "schema_version": "asm-dnse-daily-artifact-v1",
                "evidence_class": "real_dnse",
                "ticker": sym,
                "model_id": "asm_daily_oof_stacking",
                "model_name": "OOF Stacking (Meta-Model)",
                "model_kind": "oof_stacking_meta",
                "model_version": "2.0.0-d2-candidate",
                "trained_at": trained_at,
                "horizon": horizon_code,
                "horizon_sessions": horizon_sessions,
                "decision_threshold": st_thr,
                "platt_calibration": st_platt,
                "feature_version": feature_version,
                "feature_names": list(selected_feature_names),
                "selected_feature_indices": sel_indices,
                "accepted_d2_groups": list(kept_groups),
                "schema_digest": schema_digest,
                "validation_metrics": {k: v for k, v in st_val_ev.items() if k != "roc_curve"},
                "test_metrics": {k: v for k, v in st_test_ev.items() if k != "roc_curve"},
                "pipeline_sha256": m_sha,
                "pipeline": meta_payload,
            }
            st_path = ticker_dir / "asm_daily_oof_stacking.json"
            st_bytes = json.dumps(st_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            st_path.write_bytes(st_bytes)
            total_artifacts += 1
            artifact_entries["OOF Stacking (Meta-Model)"] = {
                "model_id": "asm_daily_oof_stacking",
                "model_kind": "oof_stacking_meta",
                "relative_path": f"{sym}/asm_daily_oof_stacking.json",
                "file_sha256": _sha256_bytes(st_bytes),
                "pipeline_sha256": m_sha,
                "decision_threshold": st_thr,
                "test_accuracy": st_test_ev["accuracy"],
                "test_balanced_accuracy": st_test_ev["balanced_accuracy"],
                "test_roc_auc": st_test_ev["roc_auc"],
            }
            val_rows.append({"model": "OOF Stacking (Meta-Model)", "model_id": "asm_daily_oof_stacking", **{k: v for k, v in st_val_ev.items() if k != "roc_curve"}})
            test_rows.append({"model": "OOF Stacking (Meta-Model)", "model_id": "asm_daily_oof_stacking", **{k: v for k, v in st_test_ev.items() if k != "roc_curve"}})

        maj_base = round(float(np.mean(y_te_s == maj_cls)), 4)
        ev_doc = {
            "is_mock": False,
            "supported": True,
            "evidence_class": "real_dnse",
            "ticker": sym,
            "horizon": horizon_code,
            "horizon_sessions": horizon_sessions,
            "horizon_label": horizon_label,
            "trained_at": trained_at,
            "selected_model_name": selected_name,
            "sample_count": int(len(y_te_s)),
            "majority_baseline_accuracy": maj_base,
            "validation_models": val_rows,
            "models": test_rows,
        }
        ev_path = ticker_dir / "evaluation.json"
        ev_bytes = json.dumps(ev_doc, ensure_ascii=False, indent=2).encode("utf-8")
        ev_path.write_bytes(ev_bytes)

        registry_tickers[sym] = {
            "selected_model_name": selected_name,
            "evaluation_path": f"{sym}/evaluation.json",
            "evaluation_sha256": _sha256_bytes(ev_bytes),
            "artifacts": artifact_entries,
        }
        sel_te = next(r for r in test_rows if r["model"] == selected_name)
        per_ticker_summary[sym] = {
            "selected_model": selected_name,
            "majority_baseline": maj_base,
            "test_accuracy": sel_te["accuracy"],
            "test_bal_acc": sel_te["balanced_accuracy"],
            "precision": sel_te["precision"],
            "recall": sel_te["recall"],
            "f1": sel_te["f1_score"],
            "roc_auc": sel_te["roc_auc"],
            "log_loss": sel_te["log_loss"],
            "selective_accuracy": sel_te["selective_accuracy"],
            "selective_coverage": sel_te["selective_coverage"],
            "calibration": sel_te.get("calibration"),
        }

    reg_doc = {
        "schema_version": "asm-dnse-registry-v1",
        "evidence_class": "real_dnse",
        "trained_at": trained_at,
        "horizon": horizon_code,
        "horizon_sessions": horizon_sessions,
        "horizon_label": horizon_label,
        "feature_version": feature_version,
        "feature_names": list(selected_feature_names),
        "accepted_d2_groups": list(kept_groups),
        "ablation_log": ablation_log,
        "schema_digest": schema_digest,
        "index_symbols": list(index_symbols),
        "stock_symbols": list(stock_symbols),
        "runtime_versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__},
        "tickers": registry_tickers,
    }
    (out_root / "registry.json").write_text(json.dumps(reg_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "horizon": horizon_code,
        "artifacts_dir": str(out_root),
        "total_artifacts": total_artifacts,
        "accepted_d2_groups": kept_groups,
        "selected_feature_count": len(selected_feature_names),
        "ablation_log": ablation_log,
        "per_ticker": per_ticker_summary,
    }


def _e1_wf_score(fold_metrics: list[dict[str, Any]], fold_pred_rates: list[float]) -> float:
    if not fold_metrics:
        return -999.0
    accs = [float(m["accuracy"]) for m in fold_metrics if m.get("accuracy") is not None]
    bals = [float(m["balanced_accuracy"]) for m in fold_metrics if m.get("balanced_accuracy") is not None]
    lls = [float(m["log_loss"]) for m in fold_metrics if m.get("log_loss") is not None]
    if not bals or not accs:
        return -999.0
    mean_acc = float(np.mean(accs))
    mean_bal = float(np.mean(bals))
    std_bal = float(np.std(bals))
    mean_ll = float(np.mean(lls)) if lls else 0.7
    collapse_penalty = 0.25 if any(r < 0.10 or r > 0.90 for r in fold_pred_rates) else 0.0
    return round(0.35 * mean_acc + 0.40 * mean_bal - 0.15 * mean_ll - 0.30 * std_bal - collapse_penalty, 6)


def _select_e1_threshold_on_val(
    y_val: np.ndarray,
    probs_val: np.ndarray,
    *,
    majority_class: int,
    eval_fn: Any,
) -> tuple[float, dict[str, Any]]:
    """Select decision threshold on Validation favoring Balanced Accuracy with anti-collapse guard."""
    best_thr = 0.50
    best_ev = eval_fn(y_val, probs_val, threshold=0.50, majority_class=majority_class)
    best_key: tuple[int, float, float] | None = None

    candidates = sorted({round(float(x), 3) for x in np.linspace(0.35, 0.65, 31)} | {0.50})
    for thr in candidates:
        preds = (probs_val >= thr).astype(np.int64)
        pred_pos = float(np.mean(preds == 1))
        non_collapsed = 1 if (0.15 <= pred_pos <= 0.85) else 0
        ev = eval_fn(y_val, probs_val, threshold=thr, majority_class=majority_class)
        key = (
            non_collapsed,
            round(float(ev["balanced_accuracy"] or 0.0), 6),
            round(float(ev["accuracy"] or 0.0), 6),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_thr = thr
            best_ev = ev
    return best_thr, best_ev


def train_e1_candidate_models(
    *,
    data_dir: str | Path,
    config_dir: str | Path,
    artifacts_dir: str | Path,
    horizon_sessions: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """E1 Walk-Forward Model Selection Upgrade into isolated candidate directory."""
    from asm_ml.forecasting.dnse_real_training import (
        DECISION_THRESHOLD,
        PROVENANCE_LIMITATIONS,
        SUPPORTED_HORIZONS,
        _evaluate_predictions,
        _evaluate_selective_predictions,
        _fit_nonneg_meta_logistic,
        _guard_not_processed,
        _positive_probabilities,
        _predict_meta_probs,
        _read_ohlcv_series,
        _select_confidence_margin_on_val,
        build_causal_feature_matrix,
        build_index_context_lookup,
        build_universe_peer_lookup,
        compute_schema_digest,
        load_market_index_symbols,
        load_target_stock_symbols,
    )
    from asm_ml.features.context import MarketContextConfig
    from asm_ml.features.daily import FeatureConfig

    if horizon_sessions not in SUPPORTED_HORIZONS:
        raise ContractError("UNSUPPORTED_HORIZON", f"Unsupported horizon: {horizon_sessions}")
    horizon_code, horizon_label = SUPPORTED_HORIZONS[horizon_sessions]

    data_root = _guard_not_processed(Path(data_dir), "data_dir")
    out_root = _guard_not_processed(Path(artifacts_dir), "artifacts_dir")
    if out_root.name in {"dnse_models", "dnse_models_5d", "dnse_models_20d"}:
        raise ContractError(
            "PRODUCTION_ARTIFACT_PROTECTED",
            f"Refusing to write E1 candidate models into protected production directory: {out_root}",
        )

    cfg_root = Path(config_dir).resolve()
    stocks_db = data_root / "market_data.sqlite"
    indices_db = data_root / "indices" / "market_data.sqlite"
    stock_symbols = load_target_stock_symbols(cfg_root)

    feature_config = FeatureConfig(market_context=MarketContextConfig())
    all_idx = load_market_index_symbols(cfg_root)
    index_lookup_all = build_index_context_lookup(indices_db, all_idx, feature_config)

    sample_dates = [r["trading_date"] for r in _read_ohlcv_series(stocks_db, stock_symbols[0])]
    train_cutoff = sample_dates[int(len(sample_dates) * 0.70) - 1]
    index_symbols = tuple(
        idx for idx in all_idx
        if sum(1 for d, p in index_lookup_all.get(idx, {}).items() if d <= train_cutoff and p[0] is not None and p[1] is not None) >= 50
    )
    index_lookup = {idx: index_lookup_all[idx] for idx in index_symbols}
    peer_lookup = build_universe_peer_lookup(stocks_db, stock_symbols)
    all_stock_rows = {sym: _read_ohlcv_series(stocks_db, sym) for sym in stock_symbols}

    warmup = 60
    purge_gap = int(horizon_sessions)
    raw_by_ticker: dict[str, dict[str, Any]] = {}
    common_sets: list[set[str]] = []
    f0_names: tuple[str, ...] = ()
    extra_slices: dict[str, tuple[int, int]] = {}

    for sym in stock_symbols:
        rows = all_stock_rows[sym]
        f0_n, dates, x_f0 = build_causal_feature_matrix(
            rows, index_symbols, index_lookup, feature_config, peer_lookup=peer_lookup
        )
        _, x_ex, ex_sl = build_d2_extra_features(rows, index_lookup, all_stock_rows, dates)
        f0_names, extra_slices = f0_n, ex_sl
        closes = [float(r["close"]) for r in rows]
        idx_valid = list(range(warmup, len(rows) - horizon_sessions))
        y_lab = np.asarray([1 if closes[i + horizon_sessions] > closes[i] else 0 for i in idx_valid], dtype=np.int64)
        d_lab = [dates[i] for i in idx_valid]
        raw_by_ticker[sym] = {"x_f0": x_f0[idx_valid], "x_ex": x_ex[idx_valid], "y": y_lab, "dates": d_lab}
        common_sets.append(set(d_lab))

    common_dates = sorted(set.intersection(*common_sets))
    n_c = len(common_dates)
    tr_end_i = int(n_c * 0.70)
    va_start_i = tr_end_i + purge_gap
    va_end_i = va_start_i + int(n_c * 0.15)
    te_start_i = va_end_i + purge_gap
    mid_vc = va_start_i + (va_end_i - va_start_i) // 2
    cal_start_i = min(va_end_i - 20, mid_vc + purge_gap)

    d_tr_cut = common_dates[tr_end_i - 1]
    d_va_start = common_dates[va_start_i]
    d_va_cut = common_dates[mid_vc - 1]
    d_cal_start = common_dates[cal_start_i]
    d_vc_cut = common_dates[va_end_i - 1]
    d_te_start = common_dates[te_start_i]

    # Horizon-specific feature policy: 1d & 5d stay on clean F0 (avoids extra-feature overfit on 5d), 20d tests G_VOL_TREND
    kept_groups: tuple[str, ...] = ("G_VOL_TREND",) if horizon_sessions == 20 else ()
    all_feature_names = list(f0_names)
    for g in kept_groups:
        all_feature_names.extend(D2_GROUP_NAMES[g])
    full_feature_names = tuple(all_feature_names)

    prepared: dict[str, dict[str, Any]] = {}
    pool_tr_x, pool_tr_y, pool_tr_d = [], [], []
    pool_tv_x, pool_tv_y, pool_tv_d = [], [], []

    for sym in stock_symbols:
        rec = raw_by_ticker[sym]
        parts = [rec["x_f0"]]
        for g in kept_groups:
            s_i, e_i = extra_slices[g]
            parts.append(rec["x_ex"][:, s_i:e_i])
        x_full = np.hstack(parts)
        dates_s = rec["dates"]
        y_s = rec["y"]

        tr_m = [i for i, d in enumerate(dates_s) if d <= d_tr_cut]
        va_m = [i for i, d in enumerate(dates_s) if d_va_start <= d <= d_va_cut]
        cal_m = [i for i, d in enumerate(dates_s) if d_cal_start <= d <= d_vc_cut]
        vc_m = [i for i, d in enumerate(dates_s) if d_va_start <= d <= d_vc_cut]
        tv_m = [i for i, d in enumerate(dates_s) if d <= d_vc_cut]
        te_m = [i for i, d in enumerate(dates_s) if d >= d_te_start]

        prepared[sym] = {
            "x_tr": x_full[tr_m], "y_tr": y_s[tr_m],
            "x_va": x_full[va_m], "y_va": y_s[va_m],
            "x_cal": x_full[cal_m], "y_cal": y_s[cal_m],
            "x_vc": x_full[vc_m], "y_vc": y_s[vc_m],
            "x_tv": x_full[tv_m], "y_tv": y_s[tv_m], "d_tv": np.asarray([dates_s[i] for i in tv_m]),
            "x_te": x_full[te_m], "y_te": y_s[te_m],
        }
        pool_tr_x.append(x_full[tr_m])
        pool_tr_y.append(y_s[tr_m])
        pool_tr_d.extend([dates_s[i] for i in tr_m])
        pool_tv_x.append(x_full[tv_m])
        pool_tv_y.append(y_s[tv_m])
        pool_tv_d.extend([dates_s[i] for i in tv_m])

    x_pool_tr = np.vstack(pool_tr_x)
    y_pool_tr = np.concatenate(pool_tr_y)
    d_pool_tr = np.asarray(pool_tr_d)
    x_pool_tv = np.vstack(pool_tv_x)
    y_pool_tv = np.concatenate(pool_tv_y)
    d_pool_tv = np.asarray(pool_tv_d)

    # Train-only feature selection (never touches Val, Cal, or Test)
    sel_indices = select_features_train_only(x_pool_tr, corr_threshold=0.92)
    selected_feature_names = tuple(full_feature_names[i] for i in sel_indices)
    schema_digest = compute_schema_digest(selected_feature_names)
    feature_version = f"daily-d2-v1+{'+'.join(kept_groups) if kept_groups else 'f0'}+e1fs{len(sel_indices)}"

    def _eval_e1_wf_pooled(kind: str, params: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
        u_dates = sorted(set(d_pool_tv.tolist()))
        edges = np.linspace(max(120, len(u_dates) // 2), len(u_dates), 5, dtype=int)
        fold_evs, pred_rates = [], []
        for fi in range(4):
            vs_i, ve_i = int(edges[fi]), int(edges[fi + 1])
            tr_i = vs_i - purge_gap
            if tr_i < 80 or ve_i <= vs_i:
                continue
            tr_m = d_pool_tv <= u_dates[tr_i - 1]
            va_m = (d_pool_tv >= u_dates[vs_i]) & (d_pool_tv <= u_dates[ve_i - 1])
            if int(np.sum(tr_m)) < 100 or int(np.sum(va_m)) < 30:
                continue
            y_tr_f, y_va_f = y_pool_tv[tr_m], y_pool_tv[va_m]
            if len(np.unique(y_tr_f)) < 2 or len(np.unique(y_va_f)) < 2:
                continue
            pipe = _build_d2_pipeline(kind, params, seed=seed)
            pipe.fit(x_pool_tv[tr_m][:, sel_indices], y_tr_f)
            probs = pipe.predict_proba(x_pool_tv[va_m][:, sel_indices])[:, 1]
            maj = 1 if int(np.sum(y_tr_f == 1)) >= int(np.sum(y_tr_f == 0)) else 0
            fold_evs.append(_evaluate_predictions(y_va_f, probs, threshold=DECISION_THRESHOLD, majority_class=maj))
            pred_rates.append(float(np.mean(probs >= DECISION_THRESHOLD)))
        return _e1_wf_score(fold_evs, pred_rates), fold_evs

    best_pooled: dict[str, dict[str, Any]] = {}
    for disp_name, m_id, m_kind in D2_MODEL_SPECS:
        best_cfg, best_score, best_folds = None, -999.0, []
        for params in _d2_candidate_grid(m_kind):
            sc, f_evs = _eval_e1_wf_pooled(m_kind, params)
            if best_cfg is None or sc > best_score:
                best_cfg, best_score, best_folds = params, sc, f_evs
        assert best_cfg is not None
        pipe = _build_d2_pipeline(m_kind, best_cfg, seed=seed)
        pipe.fit(x_pool_tr[:, sel_indices], y_pool_tr)
        enc = encode_pipeline(pipe)
        restored = decode_pipeline(enc)
        diff = float(np.max(np.abs(pipe.predict_proba(x_pool_tr[:32, sel_indices]) - restored.predict_proba(x_pool_tr[:32, sel_indices]))))
        if diff > 1e-12:
            raise ContractError("ARTIFACT_ROUNDTRIP_DRIFT", f"Codec drift {diff} for {m_kind}")
        best_pooled[disp_name] = {
            "model_id": m_id, "model_kind": m_kind, "params": best_cfg,
            "wf_score": best_score, "wf_folds": best_folds, "pipeline": restored,
        }

    # Global purged expanding-window OOF Stacking on Train
    u_tr_dates = sorted(set(d_pool_tr.tolist()))
    oof_edges = np.linspace(max(100, len(u_tr_dates) // 3), len(u_tr_dates), 6, dtype=int)
    oof_x_parts, oof_y_parts = [], []
    for fi in range(5):
        vs_i, ve_i = int(oof_edges[fi]), int(oof_edges[fi + 1])
        tr_i = vs_i - purge_gap
        if tr_i < 60 or ve_i <= vs_i:
            continue
        tr_m = d_pool_tr <= u_tr_dates[tr_i - 1]
        va_m = (d_pool_tr >= u_tr_dates[vs_i]) & (d_pool_tr <= u_tr_dates[ve_i - 1])
        if int(np.sum(tr_m)) < 80 or int(np.sum(va_m)) < 25:
            continue
        y_tr_g, y_va_g = y_pool_tr[tr_m], y_pool_tr[va_m]
        if len(np.unique(y_tr_g)) < 2:
            continue
        cols = []
        for disp_name, _, m_kind in D2_MODEL_SPECS:
            bp = _build_d2_pipeline(m_kind, best_pooled[disp_name]["params"], seed=seed)
            bp.fit(x_pool_tr[tr_m][:, sel_indices], y_tr_g)
            cols.append(_positive_probabilities(bp, x_pool_tr[va_m][:, sel_indices]))
        oof_x_parts.append(np.column_stack(cols))
        oof_y_parts.append(y_va_g)

    stack_meta: tuple[np.ndarray, float] | None = None
    if oof_x_parts:
        gx, gy = np.vstack(oof_x_parts), np.concatenate(oof_y_parts)
        if len(np.unique(gy)) >= 2 and len(gy) >= 60:
            stack_meta = _fit_nonneg_meta_logistic(gx, gy)

    out_root.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(timezone.utc).astimezone(_ICT).isoformat(timespec="seconds")
    registry_tickers: dict[str, Any] = {}
    per_ticker_summary: dict[str, Any] = {}
    total_artifacts = 0

    for sym in stock_symbols:
        p_rec = prepared[sym]
        x_tr_s = p_rec["x_tr"][:, sel_indices]
        x_va_s = p_rec["x_va"][:, sel_indices]
        x_cal_s = p_rec["x_cal"][:, sel_indices]
        x_vc_s = p_rec["x_vc"][:, sel_indices]
        x_tv_s = p_rec["x_tv"][:, sel_indices]
        x_te_s = p_rec["x_te"][:, sel_indices]
        y_tr_s, y_va_s, y_cal_s, y_vc_s, y_tv_s, y_te_s = (
            p_rec["y_tr"], p_rec["y_va"], p_rec["y_cal"], p_rec["y_vc"], p_rec["y_tv"], p_rec["y_te"]
        )
        d_tv_s = p_rec["d_tv"]
        maj_cls = 1 if int(np.sum(y_tr_s == 1)) >= int(np.sum(y_tr_s == 0)) else 0

        ticker_dir = out_root / sym
        ticker_dir.mkdir(parents=True, exist_ok=True)
        artifact_entries: dict[str, Any] = {}
        val_rows, test_rows = [], []
        base_pipes: list[Pipeline] = []

        best_single_name, best_single_score = None, -999.0

        for disp_name, m_id, m_kind in D2_MODEL_SPECS:
            pool_info = best_pooled[disp_name]
            pool_pipe = pool_info["pipeline"]
            u_d_t = sorted(set(d_tv_s.tolist()))
            edges_t = np.linspace(max(80, len(u_d_t) // 2), len(u_d_t), 5, dtype=int)
            wf_pool_evs, wf_pool_rates = [], []
            wf_local_evs, wf_local_rates = [], []
            for fi in range(4):
                vs_i, ve_i = int(edges_t[fi]), int(edges_t[fi + 1])
                tr_i = vs_i - purge_gap
                if tr_i < 60 or ve_i <= vs_i:
                    continue
                tr_m = d_tv_s <= u_d_t[tr_i - 1]
                va_m = (d_tv_s >= u_d_t[vs_i]) & (d_tv_s <= u_d_t[ve_i - 1])
                if int(np.sum(tr_m)) < 60 or int(np.sum(va_m)) < 20:
                    continue
                if len(np.unique(y_tv_s[tr_m])) < 2 or len(np.unique(y_tv_s[va_m])) < 2:
                    continue
                lp = _build_d2_pipeline(m_kind, pool_info["params"], seed=seed)
                lp.fit(x_tv_s[tr_m], y_tv_s[tr_m])
                lp_p = _positive_probabilities(lp, x_tv_s[va_m])
                pp_p = _positive_probabilities(pool_pipe, x_tv_s[va_m])
                wf_local_evs.append(_evaluate_predictions(y_tv_s[va_m], lp_p, threshold=DECISION_THRESHOLD, majority_class=maj_cls))
                wf_local_rates.append(float(np.mean(lp_p >= DECISION_THRESHOLD)))
                wf_pool_evs.append(_evaluate_predictions(y_tv_s[va_m], pp_p, threshold=DECISION_THRESHOLD, majority_class=maj_cls))
                wf_pool_rates.append(float(np.mean(pp_p >= DECISION_THRESHOLD)))

            pool_wf_sc = _e1_wf_score(wf_pool_evs, wf_pool_rates)
            local_wf_sc = _e1_wf_score(wf_local_evs, wf_local_rates)
            use_local = local_wf_sc >= pool_wf_sc + 0.02

            if use_local:
                local_pipe = _build_d2_pipeline(m_kind, pool_info["params"], seed=seed)
                local_pipe.fit(x_tr_s, y_tr_s)
                chosen_pipe = decode_pipeline(encode_pipeline(local_pipe))
                source_mode, wf_sc, wf_evs = "per_ticker", local_wf_sc, wf_local_evs
            else:
                chosen_pipe = pool_pipe
                source_mode, wf_sc, wf_evs = "pooled", pool_wf_sc, wf_pool_evs

            base_pipes.append(chosen_pipe)
            raw_va = _positive_probabilities(chosen_pipe, x_va_s)
            raw_cal = _positive_probabilities(chosen_pipe, x_cal_s)
            raw_vc = _positive_probabilities(chosen_pipe, x_vc_s)
            raw_te = _positive_probabilities(chosen_pipe, x_te_s)

            # In E1, only keep Platt if it improves Cal LogLoss/Brier AND preserves non-zero spread
            platt_params, cal_info = fit_platt_if_improved(raw_cal, y_cal_s)
            if platt_params is not None:
                test_spread = float(np.std(apply_platt(raw_vc, platt_params)))
                if test_spread < 0.02:
                    platt_params = None
                    cal_info = {"method": "none_raw_spread_guard"}

            cal_va = apply_platt(raw_va, platt_params)
            cal_vc = apply_platt(raw_vc, platt_params)
            cal_te = apply_platt(raw_te, platt_params)

            best_thr, val_ev = _select_e1_threshold_on_val(y_va_s, cal_va, majority_class=maj_cls, eval_fn=_evaluate_predictions)
            val_ev["wf_composite_score"] = wf_sc
            val_ev["wf_accuracy"] = round(float(np.mean([e["accuracy"] for e in wf_evs])), 4) if wf_evs else None
            val_ev["wf_balanced_accuracy"] = round(float(np.mean([e["balanced_accuracy"] for e in wf_evs])), 4) if wf_evs else None
            val_ev["wf_std_bal_acc"] = round(float(np.std([e["balanced_accuracy"] for e in wf_evs])), 4) if wf_evs else None
            val_ev["calibration"] = cal_info

            sel_margin, _ = _select_confidence_margin_on_val(y_vc_s, cal_vc)
            test_ev = _evaluate_predictions(y_te_s, cal_te, threshold=best_thr, majority_class=maj_cls)
            test_sel = _evaluate_selective_predictions(y_te_s, cal_te, margin=sel_margin)
            test_ev["selective_prediction"] = test_sel
            test_ev["selective_margin"] = sel_margin
            test_ev["selective_accuracy"] = test_sel["accuracy"]
            test_ev["selective_coverage"] = test_sel["coverage"]
            test_ev["calibration"] = cal_info

            if best_single_name is None or wf_sc > best_single_score:
                best_single_name, best_single_score = disp_name, wf_sc

            enc_pipe = encode_pipeline(chosen_pipe)
            pipe_sha = _sha256_bytes(_canonical_json_bytes(enc_pipe))
            art_doc = {
                "schema_version": "asm-dnse-daily-artifact-v1",
                "evidence_class": "real_dnse",
                "data_source": f"DNSE / Entrade chart SQLite ({len(index_symbols)} covered market indices)",
                "data_readiness_status": "NOT_READY",
                "provider_permission_status": "NEEDS_PROVIDER_CONFIRMATION",
                "runtime_gate_status": "BLOCKED",
                "real_readiness_eligible": False,
                "provenance_limitations": PROVENANCE_LIMITATIONS,
                "ticker": sym,
                "model_id": m_id,
                "model_name": disp_name,
                "model_kind": m_kind,
                "model_role": "E1 Walk-Forward Candidate",
                "source_mode": source_mode,
                "model_version": "2.1.0-e1-candidate",
                "trained_at": trained_at,
                "horizon": horizon_code,
                "horizon_sessions": horizon_sessions,
                "horizon_label": horizon_label,
                "decision_threshold": best_thr,
                "platt_calibration": platt_params,
                "selective_policy": {
                    "confidence_margin": round(float(sel_margin), 4),
                    "lower_threshold": round(0.5 - float(sel_margin), 4),
                    "upper_threshold": round(0.5 + float(sel_margin), 4),
                    "selection_basis": "E1 Validation locked before Test",
                },
                "feature_version": feature_version,
                "feature_names": list(selected_feature_names),
                "selected_feature_indices": sel_indices,
                "accepted_d2_groups": list(kept_groups),
                "schema_digest": schema_digest,
                "validation_metrics": {k: v for k, v in val_ev.items() if k != "roc_curve"},
                "test_metrics": {k: v for k, v in test_ev.items() if k != "roc_curve"},
                "pipeline_sha256": pipe_sha,
                "pipeline": enc_pipe,
            }
            art_path = ticker_dir / f"{m_id}.json"
            art_bytes = json.dumps(art_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            art_path.write_bytes(art_bytes)
            total_artifacts += 1
            artifact_entries[disp_name] = {
                "model_id": m_id,
                "model_kind": m_kind,
                "relative_path": f"{sym}/{m_id}.json",
                "file_sha256": _sha256_bytes(art_bytes),
                "pipeline_sha256": pipe_sha,
                "source_mode": source_mode,
                "decision_threshold": best_thr,
                "wf_composite_score": wf_sc,
                "test_accuracy": test_ev["accuracy"],
                "test_balanced_accuracy": test_ev["balanced_accuracy"],
                "test_roc_auc": test_ev["roc_auc"],
            }
            val_rows.append({"model": disp_name, "model_id": m_id, **{k: v for k, v in val_ev.items() if k != "roc_curve"}})
            test_rows.append({"model": disp_name, "model_id": m_id, **{k: v for k, v in test_ev.items() if k != "roc_curve"}})

        # Evaluate OOF Stacking with Best Single Model fallback
        selected_name = best_single_name
        assert selected_name is not None
        if stack_meta is not None:
            coef, intercept = stack_meta
            va_base = np.column_stack([_positive_probabilities(bp, x_va_s) for bp in base_pipes])
            cal_base = np.column_stack([_positive_probabilities(bp, x_cal_s) for bp in base_pipes])
            vc_base = np.column_stack([_positive_probabilities(bp, x_vc_s) for bp in base_pipes])
            te_base = np.column_stack([_positive_probabilities(bp, x_te_s) for bp in base_pipes])

            st_platt, st_cal_info = fit_platt_if_improved(_predict_meta_probs(cal_base, coef, intercept), y_cal_s)
            if st_platt is not None and float(np.std(apply_platt(_predict_meta_probs(vc_base, coef, intercept), st_platt))) < 0.02:
                st_platt = None
                st_cal_info = {"method": "none_raw_spread_guard"}

            st_va_p = apply_platt(_predict_meta_probs(va_base, coef, intercept), st_platt)
            st_vc_p = apply_platt(_predict_meta_probs(vc_base, coef, intercept), st_platt)
            st_te_p = apply_platt(_predict_meta_probs(te_base, coef, intercept), st_platt)

            st_thr, st_val_ev = _select_e1_threshold_on_val(y_va_s, st_va_p, majority_class=maj_cls, eval_fn=_evaluate_predictions)
            st_rate = float(np.mean(st_va_p >= st_thr))
            st_wf_sc = _e1_wf_score([st_val_ev], [st_rate])
            st_margin, _ = _select_confidence_margin_on_val(y_vc_s, st_vc_p)
            st_test_ev = _evaluate_predictions(y_te_s, st_te_p, threshold=st_thr, majority_class=maj_cls)
            st_test_sel = _evaluate_selective_predictions(y_te_s, st_te_p, margin=st_margin)
            st_test_ev["selective_prediction"] = st_test_sel
            st_test_ev["selective_margin"] = st_margin
            st_test_ev["selective_accuracy"] = st_test_sel["accuracy"]
            st_test_ev["selective_coverage"] = st_test_sel["coverage"]
            st_test_ev["calibration"] = st_cal_info

            # Best Single Model fallback unless Stacking strictly outperforms
            if st_wf_sc > best_single_score + 0.01:
                selected_name = "OOF Stacking (Meta-Model)"

            meta_payload = {
                "schema_version": "asm-dnse-oof-meta-v1",
                "artifact_type": "oof_stacking_meta",
                "base_models": [m[0] for m in D2_MODEL_SPECS],
                "meta_coef": [round(float(c), 8) for c in coef.tolist()],
                "meta_intercept": round(float(intercept), 8),
            }
            m_sha = _sha256_bytes(_canonical_json_bytes(meta_payload))
            st_doc = {
                "schema_version": "asm-dnse-daily-artifact-v1",
                "evidence_class": "real_dnse",
                "ticker": sym,
                "model_id": "asm_daily_oof_stacking",
                "model_name": "OOF Stacking (Meta-Model)",
                "model_kind": "oof_stacking_meta",
                "model_role": "E1 Walk-Forward Candidate",
                "model_version": "2.1.0-e1-candidate",
                "trained_at": trained_at,
                "horizon": horizon_code,
                "horizon_sessions": horizon_sessions,
                "decision_threshold": st_thr,
                "platt_calibration": st_platt,
                "feature_version": feature_version,
                "feature_names": list(selected_feature_names),
                "selected_feature_indices": sel_indices,
                "accepted_d2_groups": list(kept_groups),
                "schema_digest": schema_digest,
                "validation_metrics": {k: v for k, v in st_val_ev.items() if k != "roc_curve"},
                "test_metrics": {k: v for k, v in st_test_ev.items() if k != "roc_curve"},
                "pipeline_sha256": m_sha,
                "pipeline": meta_payload,
            }
            st_path = ticker_dir / "asm_daily_oof_stacking.json"
            st_bytes = json.dumps(st_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            st_path.write_bytes(st_bytes)
            total_artifacts += 1
            artifact_entries["OOF Stacking (Meta-Model)"] = {
                "model_id": "asm_daily_oof_stacking",
                "model_kind": "oof_stacking_meta",
                "relative_path": f"{sym}/asm_daily_oof_stacking.json",
                "file_sha256": _sha256_bytes(st_bytes),
                "pipeline_sha256": m_sha,
                "decision_threshold": st_thr,
                "test_accuracy": st_test_ev["accuracy"],
                "test_balanced_accuracy": st_test_ev["balanced_accuracy"],
                "test_roc_auc": st_test_ev["roc_auc"],
            }
            val_rows.append({"model": "OOF Stacking (Meta-Model)", "model_id": "asm_daily_oof_stacking", **{k: v for k, v in st_val_ev.items() if k != "roc_curve"}})
            test_rows.append({"model": "OOF Stacking (Meta-Model)", "model_id": "asm_daily_oof_stacking", **{k: v for k, v in st_test_ev.items() if k != "roc_curve"}})

        maj_base = round(float(np.mean(y_te_s == maj_cls)), 4)
        ev_doc = {
            "is_mock": False,
            "supported": True,
            "evidence_class": "real_dnse",
            "ticker": sym,
            "horizon": horizon_code,
            "horizon_sessions": horizon_sessions,
            "horizon_label": horizon_label,
            "trained_at": trained_at,
            "selected_model_name": selected_name,
            "sample_count": int(len(y_te_s)),
            "majority_baseline_accuracy": maj_base,
            "validation_models": val_rows,
            "models": test_rows,
        }
        ev_path = ticker_dir / "evaluation.json"
        ev_bytes = json.dumps(ev_doc, ensure_ascii=False, indent=2).encode("utf-8")
        ev_path.write_bytes(ev_bytes)
        registry_tickers[sym] = {
            "selected_model_name": selected_name,
            "evaluation_path": f"{sym}/evaluation.json",
            "evaluation_sha256": _sha256_bytes(ev_bytes),
            "artifacts": artifact_entries,
        }
        sel_te = next(r for r in test_rows if r["model"] == selected_name)
        per_ticker_summary[sym] = {
            "selected_model": selected_name,
            "majority_baseline": maj_base,
            "test_accuracy": sel_te["accuracy"],
            "test_bal_acc": sel_te["balanced_accuracy"],
            "precision": sel_te["precision"],
            "recall": sel_te["recall"],
            "f1": sel_te["f1_score"],
            "roc_auc": sel_te["roc_auc"],
            "log_loss": sel_te["log_loss"],
            "selective_accuracy": sel_te["selective_accuracy"],
            "selective_coverage": sel_te["selective_coverage"],
        }

    reg_doc = {
        "schema_version": "asm-dnse-registry-v1",
        "evidence_class": "real_dnse",
        "trained_at": trained_at,
        "horizon": horizon_code,
        "horizon_sessions": horizon_sessions,
        "horizon_label": horizon_label,
        "feature_version": feature_version,
        "feature_names": list(selected_feature_names),
        "accepted_d2_groups": list(kept_groups),
        "schema_digest": schema_digest,
        "index_symbols": list(index_symbols),
        "stock_symbols": list(stock_symbols),
        "runtime_versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__},
        "tickers": registry_tickers,
    }
    (out_root / "registry.json").write_text(json.dumps(reg_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "horizon": horizon_code,
        "artifacts_dir": str(out_root),
        "total_artifacts": total_artifacts,
        "accepted_d2_groups": kept_groups,
        "selected_feature_count": len(selected_feature_names),
        "per_ticker": per_ticker_summary,
    }
