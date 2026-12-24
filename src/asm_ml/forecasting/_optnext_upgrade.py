"""OptNext Candidate Upgrade for AI V1 (1d and 5d) — strictly causal, WF-selected, Production-safe."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from math import cos, isfinite, pi, sin
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from asm_ml.forecasting.dnse_real_training import (
    DECISION_THRESHOLD,
    PROVENANCE_LIMITATIONS,
    SUPPORTED_HORIZONS,
    ContractError,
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
from asm_ml.registry._daily_artifact_codec import decode_pipeline, encode_pipeline

_ICT = timezone(timedelta(hours=7))

OPTNEXT_FEATURE_NAMES: tuple[str, ...] = (
    "ret1_over_atr14",
    "ret3_over_atr14",
    "ret5_over_atr14",
    "ret10_over_atr14",
    "ret20_over_atr14",
    "dist_sma20_over_atr14",
    "dist_sma50_over_atr14",
    "dd_from_high20",
    "dd_from_high60",
    "atr_pct_14",
    "vol_regime_5_20",
    "adx_14",
    "stoch_rsi_14",
    "mfi_14",
    "obv_z_20",
    "signed_vol_pressure",
    "intraday_oc_ret",
    "bank_basket_ret1",
    "bank_basket_ret5",
    "mkt_breadth_up1",
    "mkt_breadth_up5",
    "xs_ret1_z",
    "xs_ret5_z",
    "xs_ret20_z",
    "mkt_disp_1",
    "mkt_disp_5",
    "weekday_sin",
    "weekday_cos",
)

OPTNEXT_MODEL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Logistic Regression", "logistic_regression", "logistic_regression"),
    ("Random Forest", "random_forest", "random_forest"),
    ("Extra Trees", "extra_trees", "extra_trees"),
    ("Gradient Boosting", "gradient_boosting", "gradient_boosting"),
    ("HistGradientBoosting", "hist_gradient_boosting", "hist_gradient_boosting"),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def build_optnext_causal_features(
    rows: list[dict[str, Any]],
    all_stock_rows: dict[str, list[dict[str, Any]]],
    dates: list[str],
) -> tuple[tuple[str, ...], np.ndarray]:
    """Strictly causal OptNext features: ATR-norm returns, regime, money flow, and cross-sectional stats."""
    n = len(rows)
    mat = np.full((n, len(OPTNEXT_FEATURE_NAMES)), np.nan, dtype=np.float64)
    if n == 0:
        return OPTNEXT_FEATURE_NAMES, mat

    banks = {"VCB", "BID", "CTG", "TCB", "VPB", "MBB"}
    uni_rets: dict[str, dict[str, tuple[float, float, float]]] = {}
    for sym, srows in all_stock_rows.items():
        sc = [float(r["close"]) for r in srows]
        sd = [str(r["trading_date"]) for r in srows]
        for i in range(20, len(srows)):
            r1 = (sc[i] / sc[i - 1] - 1.0) if sc[i - 1] > 0 else np.nan
            r5 = (sc[i] / sc[i - 5] - 1.0) if sc[i - 5] > 0 else np.nan
            r20 = (sc[i] / sc[i - 20] - 1.0) if sc[i - 20] > 0 else np.nan
            uni_rets.setdefault(sd[i], {})[sym] = (r1, r5, r20)

    opens = np.asarray([float(r["open"]) for r in rows], dtype=np.float64)
    highs = np.asarray([float(r["high"]) for r in rows], dtype=np.float64)
    lows = np.asarray([float(r["low"]) for r in rows], dtype=np.float64)
    closes = np.asarray([float(r["close"]) for r in rows], dtype=np.float64)
    vols = np.asarray([float(r.get("volume", 0.0) or 0.0) for r in rows], dtype=np.float64)

    # Precompute causal OBV, RSI14, and True Range / DM
    obv = np.zeros(n, dtype=np.float64)
    tr = np.zeros(n, dtype=np.float64)
    plus_dm = np.zeros(n, dtype=np.float64)
    minus_dm = np.zeros(n, dtype=np.float64)
    rsi14 = np.full(n, np.nan, dtype=np.float64)
    gains = np.zeros(n, dtype=np.float64)
    losses = np.zeros(n, dtype=np.float64)

    for i in range(1, n):
        if closes[i] > closes[i - 1]:
            obv[i] = obv[i - 1] + vols[i]
            gains[i] = closes[i] - closes[i - 1]
        elif closes[i] < closes[i - 1]:
            obv[i] = obv[i - 1] - vols[i]
            losses[i] = closes[i - 1] - closes[i]
        else:
            obv[i] = obv[i - 1]

        tr[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        up_move = highs[i] - highs[i - 1]
        dn_move = lows[i - 1] - lows[i]
        plus_dm[i] = up_move if (up_move > dn_move and up_move > 0) else 0.0
        minus_dm[i] = dn_move if (dn_move > up_move and dn_move > 0) else 0.0

        if i >= 14:
            ag = float(np.mean(gains[i - 13 : i + 1]))
            al = float(np.mean(losses[i - 13 : i + 1]))
            if al > 1e-12:
                rs = ag / al
                rsi14[i] = 100.0 - (100.0 / (1.0 + rs))
            elif ag > 0:
                rsi14[i] = 100.0
            else:
                rsi14[i] = 50.0

    # Daily log/pct returns for volatility regime
    rets1 = np.full(n, np.nan, dtype=np.float64)
    for i in range(1, n):
        if closes[i - 1] > 0:
            rets1[i] = closes[i] / closes[i - 1] - 1.0

    for i in range(n):
        c = closes[i]
        o = opens[i]
        if o > 0:
            mat[i, 16] = (c - o) / o  # intraday_oc_ret

        # Cyclical weekday encoding
        try:
            wd = datetime.strptime(dates[i][:10], "%Y-%m-%d").weekday()
            mat[i, 26] = sin(2.0 * pi * wd / 5.0)
            mat[i, 27] = cos(2.0 * pi * wd / 5.0)
        except ValueError:
            pass

        if i >= 20 and c > 0:
            atr_val = float(np.mean(tr[i - 13 : i + 1]))
            atr_pct = atr_val / c
            mat[i, 9] = atr_pct
            if atr_pct > 1e-6:
                r1 = (c / closes[i - 1] - 1.0) if closes[i - 1] > 0 else 0.0
                r3 = (c / closes[i - 3] - 1.0) if closes[i - 3] > 0 else 0.0
                r5 = (c / closes[i - 5] - 1.0) if closes[i - 5] > 0 else 0.0
                r10 = (c / closes[i - 10] - 1.0) if closes[i - 10] > 0 else 0.0
                r20 = (c / closes[i - 20] - 1.0) if closes[i - 20] > 0 else 0.0
                sma20 = float(np.mean(closes[i - 19 : i + 1]))
                mat[i, 0] = r1 / atr_pct
                mat[i, 1] = r3 / atr_pct
                mat[i, 2] = r5 / atr_pct
                mat[i, 3] = r10 / atr_pct
                mat[i, 4] = r20 / atr_pct
                mat[i, 5] = ((c - sma20) / c) / atr_pct
                if i >= 49:
                    sma50 = float(np.mean(closes[i - 49 : i + 1]))
                    mat[i, 6] = ((c - sma50) / c) / atr_pct

            # Drawdown from 20d / 60d highs
            hi20 = float(np.max(highs[i - 19 : i + 1]))
            if hi20 > 0:
                mat[i, 7] = c / hi20 - 1.0
            if i >= 59:
                hi60 = float(np.max(highs[i - 59 : i + 1]))
                if hi60 > 0:
                    mat[i, 8] = c / hi60 - 1.0

            # Volatility regime 5d / 20d
            v5 = float(np.std(rets1[i - 4 : i + 1])) if np.all(np.isfinite(rets1[i - 4 : i + 1])) else np.nan
            v20 = float(np.std(rets1[i - 19 : i + 1])) if np.all(np.isfinite(rets1[i - 19 : i + 1])) else np.nan
            if isfinite(v5) and isfinite(v20) and v20 > 1e-8:
                mat[i, 10] = v5 / v20

            # ADX-14 approximation
            tr14 = float(np.sum(tr[i - 13 : i + 1]))
            if tr14 > 1e-12:
                pdi = 100.0 * float(np.sum(plus_dm[i - 13 : i + 1])) / tr14
                mdi = 100.0 * float(np.sum(minus_dm[i - 13 : i + 1])) / tr14
                if (pdi + mdi) > 1e-12:
                    mat[i, 11] = abs(pdi - mdi) / (pdi + mdi)

            # StochRSI-14
            if i >= 27:
                r_win = rsi14[i - 13 : i + 1]
                if np.all(np.isfinite(r_win)):
                    rmin, rmax = float(np.min(r_win)), float(np.max(r_win))
                    mat[i, 12] = (rsi14[i] - rmin) / (rmax - rmin) if (rmax - rmin) > 1e-8 else 0.5

            # MFI-14
            tp = (highs[i - 14 : i + 1] + lows[i - 14 : i + 1] + closes[i - 14 : i + 1]) / 3.0
            mf = tp[1:] * vols[i - 13 : i + 1]
            pos_mf = float(np.sum(mf[tp[1:] > tp[:-1]]))
            neg_mf = float(np.sum(mf[tp[1:] < tp[:-1]]))
            if (pos_mf + neg_mf) > 1e-12:
                mat[i, 13] = pos_mf / (pos_mf + neg_mf)
            else:
                mat[i, 13] = 0.5

            # OBV z-score over 20d
            obv_win = obv[i - 19 : i + 1]
            obv_std = float(np.std(obv_win))
            if obv_std > 1e-8:
                mat[i, 14] = (obv[i] - float(np.mean(obv_win))) / obv_std

            # Signed volume pressure
            vol_ma20 = float(np.mean(vols[i - 19 : i + 1]))
            if vol_ma20 > 1e-8 and isfinite(mat[i, 16]):
                mat[i, 15] = mat[i, 16] * (vols[i] / vol_ma20)

        u = uni_rets.get(dates[i], {})
        if u:
            b1 = [v[0] for s, v in u.items() if s in banks and isfinite(v[0])]
            b5 = [v[1] for s, v in u.items() if s in banks and isfinite(v[1])]
            u1 = [v[0] for v in u.values() if isfinite(v[0])]
            u5 = [v[1] for v in u.values() if isfinite(v[1])]
            u20 = [v[2] for v in u.values() if isfinite(v[2])]
            if b1:
                mat[i, 17] = float(np.mean(b1))
            if b5:
                mat[i, 18] = float(np.mean(b5))
            if u1:
                mat[i, 19] = float(np.mean([1.0 if x > 0 else 0.0 for x in u1]))
                std1 = float(np.std(u1))
                mat[i, 24] = std1
                if i >= 1 and closes[i - 1] > 0 and std1 > 1e-8:
                    mat[i, 21] = ((c / closes[i - 1] - 1.0) - float(np.mean(u1))) / std1
            if u5:
                mat[i, 20] = float(np.mean([1.0 if x > 0 else 0.0 for x in u5]))
                std5 = float(np.std(u5))
                mat[i, 25] = std5
                if i >= 5 and closes[i - 5] > 0 and std5 > 1e-8:
                    mat[i, 22] = ((c / closes[i - 5] - 1.0) - float(np.mean(u5))) / std5
            if u20 and i >= 20 and closes[i - 20] > 0:
                std20 = float(np.std(u20))
                if std20 > 1e-8:
                    mat[i, 23] = ((c / closes[i - 20] - 1.0) - float(np.mean(u20))) / std20
    return OPTNEXT_FEATURE_NAMES, mat


def _build_optnext_pipeline(kind: str, params: dict[str, Any], *, seed: int) -> Pipeline:
    if kind == "logistic_regression":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(solver="liblinear", C=float(params.get("C", 0.01)), max_iter=1000, random_state=seed)),
        ])
    if kind == "random_forest":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(
                n_estimators=int(params.get("n_estimators", 200)),
                max_depth=int(params.get("max_depth", 4)),
                min_samples_leaf=int(params.get("min_samples_leaf", 150)),
                random_state=seed,
                n_jobs=1,
            )),
        ])
    if kind == "extra_trees":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", ExtraTreesClassifier(
                n_estimators=int(params.get("n_estimators", 200)),
                max_depth=int(params.get("max_depth", 4)),
                min_samples_leaf=int(params.get("min_samples_leaf", 150)),
                random_state=seed,
                n_jobs=1,
            )),
        ])
    if kind == "gradient_boosting":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", GradientBoostingClassifier(
                n_estimators=int(params.get("n_estimators", 100)),
                learning_rate=float(params.get("learning_rate", 0.03)),
                max_depth=int(params.get("max_depth", 2)),
                min_samples_leaf=int(params.get("min_samples_leaf", 150)),
                subsample=float(params.get("subsample", 0.7)),
                random_state=seed,
            )),
        ])
    if kind == "hist_gradient_boosting":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", HistGradientBoostingClassifier(
                max_iter=int(params.get("max_iter", 100)),
                learning_rate=float(params.get("learning_rate", 0.03)),
                max_depth=int(params.get("max_depth", 2)),
                min_samples_leaf=int(params.get("min_samples_leaf", 300)),
                l2_regularization=float(params.get("l2_regularization", 50.0)),
                early_stopping=False,
                random_state=seed,
            )),
        ])
    raise ValueError(f"Unsupported OptNext model kind: {kind}")


def _optnext_candidate_grid(kind: str) -> list[dict[str, Any]]:
    if kind == "logistic_regression":
        return [{"C": 0.003}, {"C": 0.01}, {"C": 0.03}]
    if kind == "random_forest":
        return [
            {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 150},
            {"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 250},
        ]
    if kind == "extra_trees":
        return [
            {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 150},
            {"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 250},
        ]
    if kind == "gradient_boosting":
        return [
            {"n_estimators": 90, "learning_rate": 0.03, "max_depth": 2, "min_samples_leaf": 150, "subsample": 0.7},
            {"n_estimators": 120, "learning_rate": 0.02, "max_depth": 2, "min_samples_leaf": 250, "subsample": 0.65},
        ]
    if kind == "hist_gradient_boosting":
        return [
            {"max_iter": 80, "learning_rate": 0.03, "max_depth": 2, "min_samples_leaf": 300, "l2_regularization": 50.0},
            {"max_iter": 110, "learning_rate": 0.025, "max_depth": 2, "min_samples_leaf": 450, "l2_regularization": 80.0},
            {"max_iter": 100, "learning_rate": 0.03, "max_depth": 3, "min_samples_leaf": 350, "l2_regularization": 60.0},
        ]
    return [{}]


def select_wf_stable_features_train_only(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    d_tr: np.ndarray,
    *,
    purge_gap: int,
    corr_threshold: float = 0.88,
    top_k: int = 22,
) -> tuple[int, ...]:
    """Strictly Train-only collinearity filter + 4-fold WF AUC stability ranking."""
    from sklearn.metrics import roc_auc_score

    n_feats = x_tr.shape[1]
    # 1. Remove zero-variance or collinear features on Train only
    stds = np.nanstd(x_tr, axis=0)
    valid = [j for j in range(n_feats) if isfinite(stds[j]) and stds[j] > 1e-9]
    if not valid:
        return tuple(range(n_feats))

    # Order by variance stability and prune |corr| > corr_threshold
    kept_uncorr: list[int] = []
    med = np.nanmedian(x_tr[:, valid], axis=0)
    x_clean = np.where(np.isfinite(x_tr[:, valid]), x_tr[:, valid], med)
    corr = np.corrcoef(x_clean, rowvar=False)
    for pos_i, j in enumerate(valid):
        too_close = False
        for prev_pos, prev_j in enumerate(kept_uncorr):
            idx_prev = valid.index(prev_j)
            if isfinite(corr[pos_i, idx_prev]) and abs(corr[pos_i, idx_prev]) > corr_threshold:
                too_close = True
                break
        if not too_close:
            kept_uncorr.append(j)

    # 2. Rank kept_uncorr on Train-only 4-fold expanding Walk-Forward
    u_dates = sorted(set(d_tr.tolist()))
    if len(u_dates) < 120:
        return tuple(kept_uncorr[:top_k])
    edges = np.linspace(max(60, len(u_dates) // 3), len(u_dates), 5, dtype=int)
    scored: list[tuple[float, int]] = []
    for j in kept_uncorr:
        diffs = []
        for fi in range(4):
            vs_i, ve_i = int(edges[fi]), int(edges[fi + 1])
            tr_i = vs_i - purge_gap
            if tr_i < 40 or ve_i <= vs_i:
                continue
            va_m = (d_tr >= u_dates[vs_i]) & (d_tr <= u_dates[ve_i - 1])
            if int(np.sum(va_m)) < 30 or len(np.unique(y_tr[va_m])) < 2:
                continue
            col = x_tr[va_m, j]
            fin = np.isfinite(col)
            if int(np.sum(fin)) < 25 or len(np.unique(y_tr[va_m][fin])) < 2:
                continue
            diffs.append(float(roc_auc_score(y_tr[va_m][fin], col[fin])) - 0.5)
        if not diffs:
            scored.append((0.0, j))
            continue
        signs = [1 if d > 0 else -1 for d in diffs]
        consistency = abs(sum(signs)) / len(diffs)
        score = abs(float(np.mean(diffs))) * (0.5 + 0.5 * consistency) - 0.30 * float(np.std(diffs))
        scored.append((score, j))
    scored.sort(key=lambda t: t[0], reverse=True)
    chosen = sorted(j for _, j in scored[: min(top_k, len(scored))])
    return tuple(chosen) if chosen else tuple(kept_uncorr[:top_k])


def _optnext_wf_score(fold_evs: list[dict[str, Any]], pred_rates: list[float]) -> float:
    if not fold_evs:
        return -999.0
    accs = [float(e.get("accuracy", 0.5)) for e in fold_evs]
    bals = [float(e.get("balanced_accuracy", 0.5)) for e in fold_evs]
    aucs = [float(e.get("roc_auc", 0.5)) for e in fold_evs]
    lls = [float(e.get("log_loss", 0.693)) for e in fold_evs]
    # Penalize one-class collapse and high variance across folds
    collapse_penalty = 0.15 * sum(1 for r in pred_rates if r < 0.08 or r > 0.92) / max(1, len(pred_rates))
    return (
        0.40 * float(np.mean(accs))
        + 0.35 * float(np.mean(bals))
        + 0.25 * float(np.mean(aucs))
        - 0.15 * float(np.mean(lls))
        - 0.25 * float(np.std(bals))
        - collapse_penalty
    )


def train_optnext_candidate_models(
    *,
    data_dir: str | Path,
    config_dir: str | Path,
    artifacts_dir: str | Path,
    horizon_sessions: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Train OptNext candidate for 1d or 5d with strict Train-only WF selection & zero Test leakage."""
    if horizon_sessions not in (1, 5):
        raise ContractError("UNSUPPORTED_HORIZON", "OptNext targets 1d and 5d only.")
    horizon_code, horizon_label = SUPPORTED_HORIZONS[horizon_sessions]

    data_root = _guard_not_processed(Path(data_dir), "data_dir")
    out_root = _guard_not_processed(Path(artifacts_dir), "artifacts_dir")
    if out_root.name in {"dnse_models", "dnse_models_5d", "dnse_models_20d"}:
        raise ContractError("PRODUCTION_ARTIFACT_PROTECTED", f"Cannot overwrite production: {out_root}")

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
    full_feature_names: tuple[str, ...] = ()

    for sym in stock_symbols:
        rows = all_stock_rows[sym]
        f0_n, dates, x_f0 = build_causal_feature_matrix(rows, index_symbols, index_lookup, feature_config, peer_lookup=peer_lookup)
        opt_n, x_opt = build_optnext_causal_features(rows, all_stock_rows, dates)
        full_feature_names = f0_n + opt_n
        x_all = np.hstack([x_f0, x_opt])
        closes = [float(r["close"]) for r in rows]
        idx_valid = list(range(warmup, len(rows) - horizon_sessions))
        y_lab = np.asarray([1 if closes[i + horizon_sessions] > closes[i] else 0 for i in idx_valid], dtype=np.int64)
        d_lab = [dates[i] for i in idx_valid]
        raw_by_ticker[sym] = {"x": x_all[idx_valid], "y": y_lab, "dates": d_lab}
        common_sets.append(set(d_lab))

    common_dates = sorted(set.intersection(*common_sets))
    n_c = len(common_dates)
    tr_end_i = int(n_c * 0.70)
    va_start_i = tr_end_i + purge_gap
    va_end_i = va_start_i + int(n_c * 0.15)
    te_start_i = va_end_i + purge_gap
    mid_vc = va_start_i + (va_end_i - va_start_i) // 2
    cal_start_i = min(va_end_i - 20, mid_vc + purge_gap)

    d_tr_cut, d_va_start, d_va_cut = common_dates[tr_end_i - 1], common_dates[va_start_i], common_dates[mid_vc - 1]
    d_cal_start, d_vc_cut, d_te_start = common_dates[cal_start_i], common_dates[va_end_i - 1], common_dates[te_start_i]

    prepared: dict[str, dict[str, Any]] = {}
    pool_tr_x, pool_tr_y, pool_tr_d = [], [], []
    pool_tv_x, pool_tv_y, pool_tv_d = [], [], []

    for sym in stock_symbols:
        rec = raw_by_ticker[sym]
        x_full, dates_s, y_s = rec["x"], rec["dates"], rec["y"]
        tr_m = [i for i, d in enumerate(dates_s) if d <= d_tr_cut]
        va_m = [i for i, d in enumerate(dates_s) if d_va_start <= d <= d_va_cut]
        cal_m = [i for i, d in enumerate(dates_s) if d_cal_start <= d <= d_vc_cut]
        vc_m = [i for i, d in enumerate(dates_s) if d_va_start <= d <= d_vc_cut]
        tv_m = [i for i, d in enumerate(dates_s) if d <= d_vc_cut]
        te_m = [i for i, d in enumerate(dates_s) if d >= d_te_start]
        prepared[sym] = {
            "x_tr": x_full[tr_m], "y_tr": y_s[tr_m], "d_tr": np.asarray([dates_s[i] for i in tr_m]),
            "x_va": x_full[va_m], "y_va": y_s[va_m],
            "x_cal": x_full[cal_m], "y_cal": y_s[cal_m], "x_vc": x_full[vc_m], "y_vc": y_s[vc_m],
            "x_tv": x_full[tv_m], "y_tv": y_s[tv_m], "d_tv": np.asarray([dates_s[i] for i in tv_m]),
            "x_te": x_full[te_m], "y_te": y_s[te_m],
        }
        pool_tr_x.append(x_full[tr_m])
        pool_tr_y.append(y_s[tr_m])
        pool_tr_d.extend([dates_s[i] for i in tr_m])
        pool_tv_x.append(x_full[tv_m])
        pool_tv_y.append(y_s[tv_m])
        pool_tv_d.extend([dates_s[i] for i in tv_m])

    x_pool_tr, y_pool_tr, d_pool_tr = np.vstack(pool_tr_x), np.concatenate(pool_tr_y), np.asarray(pool_tr_d)
    x_pool_tv, y_pool_tv, d_pool_tv = np.vstack(pool_tv_x), np.concatenate(pool_tv_y), np.asarray(pool_tv_d)

    top_k = 18 if horizon_sessions == 1 else 20
    sel_indices = select_wf_stable_features_train_only(
        x_pool_tr, y_pool_tr, d_pool_tr, purge_gap=purge_gap, corr_threshold=0.88, top_k=top_k
    )
    selected_feature_names = tuple(full_feature_names[i] for i in sel_indices)
    schema_digest = compute_schema_digest(selected_feature_names)
    feature_version = f"daily-optnext-v1+fs{len(sel_indices)}"

    def _eval_wf(kind: str, params: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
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
            pipe = _build_optnext_pipeline(kind, params, seed=seed)
            pipe.fit(x_pool_tv[tr_m][:, sel_indices], y_tr_f)
            probs = _positive_probabilities(pipe, x_pool_tv[va_m][:, sel_indices])
            maj = 1 if int(np.sum(y_tr_f == 1)) >= int(np.sum(y_tr_f == 0)) else 0
            ev = _evaluate_predictions(y_va_f, probs, threshold=DECISION_THRESHOLD, majority_class=maj)
            ev["fold"] = fi + 1
            fold_evs.append({k: v for k, v in ev.items() if k != "roc_curve"})
            pred_rates.append(float(np.mean(probs >= DECISION_THRESHOLD)))
        return _optnext_wf_score(fold_evs, pred_rates), fold_evs

    best_pooled: dict[str, dict[str, Any]] = {}
    for disp_name, m_id, m_kind in OPTNEXT_MODEL_SPECS:
        best_cfg, best_score, best_folds = None, -999.0, []
        for params in _optnext_candidate_grid(m_kind):
            sc, f_evs = _eval_wf(m_kind, params)
            if best_cfg is None or sc > best_score:
                best_cfg, best_score, best_folds = params, sc, f_evs
        assert best_cfg is not None
        pipe = _build_optnext_pipeline(m_kind, best_cfg, seed=seed)
        pipe.fit(x_pool_tr[:, sel_indices], y_pool_tr)
        restored = decode_pipeline(encode_pipeline(pipe))
        best_pooled[disp_name] = {
            "model_id": m_id, "model_kind": m_kind, "params": best_cfg,
            "wf_score": best_score, "wf_folds": best_folds, "pipeline": restored,
        }

    # Strictly purged OOF meta-model on Train dates only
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
        for disp_name, _, m_kind in OPTNEXT_MODEL_SPECS:
            bp = _build_optnext_pipeline(m_kind, best_pooled[disp_name]["params"], seed=seed)
            bp.fit(x_pool_tr[tr_m][:, sel_indices], y_tr_g)
            cols.append(_positive_probabilities(bp, x_pool_tr[va_m][:, sel_indices]))
        oof_x_parts.append(np.column_stack(cols))
        oof_y_parts.append(y_va_g)
    stack_meta = _fit_nonneg_meta_logistic(np.vstack(oof_x_parts), np.concatenate(oof_y_parts)) if oof_x_parts else None

    out_root.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(timezone.utc).astimezone(_ICT).isoformat(timespec="seconds")
    registry_tickers: dict[str, Any] = {}
    per_ticker_summary: dict[str, Any] = {}

    for sym in stock_symbols:
        p_rec = prepared[sym]
        x_tr_s, x_va_s, x_cal_s, x_vc_s, x_te_s = (
            p_rec["x_tr"][:, sel_indices], p_rec["x_va"][:, sel_indices], p_rec["x_cal"][:, sel_indices],
            p_rec["x_vc"][:, sel_indices], p_rec["x_te"][:, sel_indices],
        )
        y_tr_s, y_va_s, y_cal_s, y_vc_s, y_te_s = (
            p_rec["y_tr"], p_rec["y_va"], p_rec["y_cal"], p_rec["y_vc"], p_rec["y_te"]
        )
        maj_cls = 1 if int(np.sum(y_tr_s == 1)) >= int(np.sum(y_tr_s == 0)) else 0

        ticker_dir = out_root / sym
        ticker_dir.mkdir(parents=True, exist_ok=True)
        artifact_entries: dict[str, Any] = {}
        val_rows, test_rows, base_pipes = [], [], []
        best_single_name, best_single_score = None, -999.0

        for disp_name, m_id, m_kind in OPTNEXT_MODEL_SPECS:
            pool_info = best_pooled[disp_name]
            pool_pipe = pool_info["pipeline"]
            base_pipes.append(pool_pipe)
            raw_va, raw_cal, raw_vc, raw_te = (
                _positive_probabilities(pool_pipe, x_va_s),
                _positive_probabilities(pool_pipe, x_cal_s),
                _positive_probabilities(pool_pipe, x_vc_s),
                _positive_probabilities(pool_pipe, x_te_s),
            )
            # Optional Platt calibration fit strictly on Cal (second half of Val)
            cal_method, platt_coef, platt_int = "none", 1.0, 0.0
            cal_vc, cal_te = raw_vc, raw_te
            if len(np.unique(y_cal_s)) == 2 and len(y_cal_s) >= 20:
                eps = 1e-6
                logits_cal = np.log(np.clip(raw_cal, eps, 1.0 - eps) / np.clip(1.0 - raw_cal, eps, 1.0 - eps)).reshape(-1, 1)
                platt = LogisticRegression(C=0.5, max_iter=500, random_state=seed)
                platt.fit(logits_cal, y_cal_s)
                logits_vc = np.log(np.clip(raw_vc, eps, 1.0 - eps) / np.clip(1.0 - raw_vc, eps, 1.0 - eps)).reshape(-1, 1)
                logits_te = np.log(np.clip(raw_te, eps, 1.0 - eps) / np.clip(1.0 - raw_te, eps, 1.0 - eps)).reshape(-1, 1)
                cand_vc = platt.predict_proba(logits_vc)[:, 1]
                cand_te = platt.predict_proba(logits_te)[:, 1]
                ev_raw_cal = _evaluate_predictions(y_cal_s, raw_cal, threshold=DECISION_THRESHOLD, majority_class=maj_cls)
                ev_pl_cal = _evaluate_predictions(y_cal_s, platt.predict_proba(logits_cal)[:, 1], threshold=DECISION_THRESHOLD, majority_class=maj_cls)
                if ev_pl_cal["log_loss"] + 0.002 < ev_raw_cal["log_loss"] and ev_pl_cal["brier_score"] < ev_raw_cal["brier_score"]:
                    cal_method = "platt"
                    platt_coef = float(platt.coef_[0][0])
                    platt_int = float(platt.intercept_[0])
                    cal_vc, cal_te = cand_vc, cand_te

            # Evaluate strictly out-of-sample on Val/Cal (never Train!) for ticker model selection
            ev_vc = _evaluate_predictions(y_vc_s, cal_vc, threshold=DECISION_THRESHOLD, majority_class=maj_cls)
            ev_te = _evaluate_predictions(y_te_s, cal_te, threshold=DECISION_THRESHOLD, majority_class=maj_cls)
            sel_margin, _ = _select_confidence_margin_on_val(y_vc_s, cal_vc, min_coverage=0.30)
            sel_te = _evaluate_selective_predictions(y_te_s, cal_te, margin=sel_margin)

            # Combine pooled WF score (out-of-sample across all 4 folds) + ticker Val/Cal score
            ticker_vc_score = (
                0.45 * ev_vc["accuracy"] + 0.35 * ev_vc["balanced_accuracy"] + 0.20 * ev_vc["roc_auc"] - 0.15 * ev_vc["log_loss"]
            )
            combined_score = 0.65 * pool_info["wf_score"] + 0.35 * ticker_vc_score
            if combined_score > best_single_score:
                best_single_score, best_single_name = combined_score, disp_name

            val_rows.append({"model": disp_name, "model_id": m_id, **{k: v for k, v in ev_vc.items() if k != "roc_curve"}})
            test_rows.append({
                "model": disp_name, "model_id": m_id,
                **{k: v for k, v in ev_te.items() if k != "roc_curve"},
                "selective_margin": round(sel_margin, 4),
                "selective_accuracy": sel_te.get("accuracy"),
                "selective_coverage": sel_te.get("coverage"),
                "calibration": {"method": cal_method},
            })

            pipe_obj = encode_pipeline(pool_pipe)
            art_payload = {
                "schema_version": "asm-ml-dnse-daily-artifact-v1",
                "evidence_class": "OPTNEXT_CANDIDATE",
                "ticker": sym, "horizon": horizon_code, "horizon_sessions": horizon_sessions,
                "horizon_label": horizon_label, "model_name": disp_name, "model_id": m_id,
                "model_version": f"{horizon_code}-{m_id}-optnext",
                "trained_at": trained_at, "feature_version": feature_version,
                "feature_names": list(selected_feature_names), "selected_feature_indices": list(sel_indices), "schema_digest": schema_digest,
                "decision_threshold": DECISION_THRESHOLD, "selective_margin": round(sel_margin, 4),
                "platt_calibration": {"coef": platt_coef, "intercept": platt_int} if cal_method == "platt" else None,
                "pipeline": pipe_obj,
                "pipeline_sha256": _sha256_bytes(_canonical_json_bytes(pipe_obj)),
            }
            art_bytes = _canonical_json_bytes(art_payload)
            art_path = ticker_dir / f"{m_id}.json"
            art_path.write_bytes(art_bytes)
            artifact_entries[disp_name] = {
                "model_id": m_id, "model_version": art_payload["model_version"],
                "relative_path": str(art_path.relative_to(out_root)), "file_sha256": _sha256_bytes(art_bytes),
                "wf_score": round(float(combined_score), 4),
            }

        selected_name = best_single_name
        if stack_meta is not None:
            vc_base = np.column_stack([_positive_probabilities(p, x_vc_s) for p in base_pipes])
            te_base = np.column_stack([_positive_probabilities(p, x_te_s) for p in base_pipes])
            vc_st = _predict_meta_probs(vc_base, stack_meta[0], stack_meta[1])
            te_st = _predict_meta_probs(te_base, stack_meta[0], stack_meta[1])
            ev_vc_st = _evaluate_predictions(y_vc_s, vc_st, threshold=DECISION_THRESHOLD, majority_class=maj_cls)
            ev_te_st = _evaluate_predictions(y_te_s, te_st, threshold=DECISION_THRESHOLD, majority_class=maj_cls)
            st_margin, _ = _select_confidence_margin_on_val(y_vc_s, vc_st, min_coverage=0.30)
            st_sel_te = _evaluate_selective_predictions(y_te_s, te_st, margin=st_margin)
            st_score = 0.45 * ev_vc_st["accuracy"] + 0.35 * ev_vc_st["balanced_accuracy"] + 0.20 * ev_vc_st["roc_auc"] - 0.15 * ev_vc_st["log_loss"]

            val_rows.append({"model": "OOF Stacking (Meta-Model)", "model_id": "oof_stacking", **{k: v for k, v in ev_vc_st.items() if k != "roc_curve"}})
            test_rows.append({
                "model": "OOF Stacking (Meta-Model)", "model_id": "oof_stacking",
                **{k: v for k, v in ev_te_st.items() if k != "roc_curve"},
                "selective_margin": round(st_margin, 4),
                "selective_accuracy": st_sel_te.get("accuracy"),
                "selective_coverage": st_sel_te.get("coverage"),
                "calibration": {"method": "none"},
            })
            st_pipe_obj = {
                "artifact_type": "oof_stacking_meta",
                "base_models": [n for n, _, _ in OPTNEXT_MODEL_SPECS],
                "meta_coef": stack_meta[0].tolist(),
                "meta_intercept": float(stack_meta[1]),
            }
            st_payload = {
                "schema_version": "asm-ml-dnse-daily-artifact-v1", "evidence_class": "OPTNEXT_CANDIDATE",
                "ticker": sym, "horizon": horizon_code, "horizon_sessions": horizon_sessions,
                "horizon_label": horizon_label, "model_name": "OOF Stacking (Meta-Model)",
                "model_id": "oof_stacking", "model_version": f"{horizon_code}-oof_stacking-optnext",
                "trained_at": trained_at, "feature_version": feature_version,
                "feature_names": list(selected_feature_names), "selected_feature_indices": list(sel_indices), "schema_digest": schema_digest,
                "decision_threshold": DECISION_THRESHOLD, "selective_margin": round(st_margin, 4),
                "platt_calibration": None,
                "pipeline": st_pipe_obj,
                "pipeline_sha256": _sha256_bytes(_canonical_json_bytes(st_pipe_obj)),
            }
            st_bytes = _canonical_json_bytes(st_payload)
            st_path = ticker_dir / "oof_stacking.json"
            st_path.write_bytes(st_bytes)
            artifact_entries["OOF Stacking (Meta-Model)"] = {
                "model_id": "oof_stacking", "model_version": st_payload["model_version"],
                "relative_path": str(st_path.relative_to(out_root)), "file_sha256": _sha256_bytes(st_bytes),
                "wf_score": round(float(st_score), 4),
            }
            best_single_vc = next(r for r in val_rows if r["model"] == best_single_name)
            best_single_vc_score = (
                0.45 * best_single_vc["accuracy"] + 0.35 * best_single_vc["balanced_accuracy"]
                + 0.20 * best_single_vc["roc_auc"] - 0.15 * best_single_vc["log_loss"]
            )
            if st_score > best_single_vc_score + 0.005:
                selected_name = "OOF Stacking (Meta-Model)"

        eval_payload = {
            "is_mock": False, "supported": True, "evidence_class": "OPTNEXT_CANDIDATE",
            "ticker": sym, "horizon": horizon_code, "horizon_sessions": horizon_sessions,
            "horizon_label": horizon_label, "trained_at": trained_at,
            "selected_model_name": selected_name, "sample_count": int(len(y_te_s)),
            "validation_models": val_rows, "models": test_rows,
            "data_source": "DNSE OpenAPI SQLite", "holdout_status": "CONSUMED_PRIOR_ITERATIONS",
            "purge_gap_sessions": purge_gap,
        }
        eval_bytes = _canonical_json_bytes(eval_payload)
        eval_path = ticker_dir / "evaluation.json"
        eval_path.write_bytes(eval_bytes)
        registry_tickers[sym] = {
            "selected_model_name": selected_name,
            "evaluation_path": str(eval_path.relative_to(out_root)),
            "evaluation_sha256": _sha256_bytes(eval_bytes),
            "artifacts": artifact_entries,
        }
        sel_row = next(r for r in test_rows if r["model"] == selected_name)
        per_ticker_summary[sym] = {
            "selected_model": selected_name,
            "accuracy": sel_row["accuracy"], "balanced_accuracy": sel_row["balanced_accuracy"],
            "precision": sel_row["precision"], "recall": sel_row["recall"],
            "f1_score": sel_row["f1_score"], "roc_auc": sel_row["roc_auc"],
            "log_loss": sel_row["log_loss"], "brier_score": sel_row["brier_score"],
            "selective_accuracy": sel_row["selective_accuracy"], "selective_coverage": sel_row["selective_coverage"],
            "sample_count": sel_row["sample_count"], "confusion_matrix": sel_row["confusion_matrix"],
        }

    reg_payload = {
        "schema_version": "asm-ml-dnse-daily-registry-v1", "evidence_class": "OPTNEXT_CANDIDATE",
        "trained_at": trained_at, "horizon": horizon_code, "horizon_sessions": horizon_sessions,
        "horizon_label": horizon_label, "feature_version": feature_version,
        "feature_names": list(selected_feature_names),
        "walk_forward_folds_pooled": {k: v["wf_folds"] for k, v in best_pooled.items()},
        "schema_digest": schema_digest, "index_symbols": list(index_symbols),
        "stock_symbols": list(stock_symbols), "tickers": registry_tickers,
        "holdout_status": "CONSUMED_PRIOR_ITERATIONS", "purge_gap_sessions": purge_gap,
        "provenance_limitations": list(PROVENANCE_LIMITATIONS),
    }
    (out_root / "registry.json").write_bytes(_canonical_json_bytes(reg_payload))
    return {
        "horizon": horizon_code, "feature_version": feature_version,
        "selected_features": list(selected_feature_names),
        "per_ticker": per_ticker_summary,
        "wf_folds_pooled": {k: v["wf_folds"] for k, v in best_pooled.items()},
    }
