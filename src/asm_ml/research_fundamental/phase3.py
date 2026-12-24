"""Phase 3: Targeted Feature Optimization & Fair Production Comparison.

Strictly isolated in Research/Candidate space; never modifies Production artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from asm_ml.research_fundamental.experiments import _walk_forward_folds
from asm_ml.research_fundamental.features import (
    EVENT_FEATURE_NAMES,
    FUNDAMENTAL_FEATURE_NAMES,
    SELECTIVE_FUNDAMENTAL_5D,
    PointInTimeFeatureBuilder,
    ResearchDatasetBuilder,
)
from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB, RESEARCH_TICKERS

_PROD_DIRS: dict[str, Path] = {
    "1d": Path("artifacts/dnse_models"),
    "5d": Path("artifacts/dnse_models_5d"),
    "20d": Path("artifacts/dnse_models_20d"),
}

_1D_SUBGROUPS: dict[str, tuple[str, ...]] = {
    "ev_tone": ("ev_pos_7d", "ev_neg_7d", "ev_net_tone_7d", "ev_recency_decay_7d", "ev_macro_pos_7d", "ev_macro_neg_7d"),
    "ev_cat": ("ev_earnings_30d", "ev_dividend_30d", "ev_contract_30d", "ev_days_since_last"),
    "fund_val_rel": ("fund_pe_rel_20d", "fund_pb_rel_20d", "fund_days_since_filing"),
    "fund_growth": ("fund_revenue_growth_yoy", "fund_profit_growth_yoy", "fund_eps_growth_qoq", "fund_rev_growth_accel"),
}

_5D_SUBGROUPS: dict[str, tuple[str, ...]] = {
    "ev_v2_sel_fund": tuple(EVENT_FEATURE_NAMES) + tuple(SELECTIVE_FUNDAMENTAL_5D),
    "ev_tone_growth": ("ev_net_tone_7d", "ev_recency_decay_7d", "ev_macro_7d", "fund_rev_growth_accel", "fund_eps_growth_qoq", "fund_pb_rel_20d"),
    "ev_macro_val": ("ev_macro_7d", "ev_macro_30d", "ev_macro_pos_7d", "ev_macro_neg_7d", "fund_pe_rel_20d", "fund_pb_rel_20d"),
}

_20D_SUBGROUPS: dict[str, tuple[str, ...]] = {
    "rev_growth": ("fund_revenue_growth_yoy", "fund_revenue_growth_qoq", "fund_rev_growth_accel"),
    "prof_growth": ("fund_profit_growth_yoy", "fund_profit_growth_qoq", "fund_prof_growth_accel"),
    "eps": ("fund_eps_ttm", "fund_eps_growth_qoq"),
    "roe": ("fund_roe", "fund_roe_delta"),
    "pb_rel": ("fund_pb_rel_20d", "fund_pe_rel_20d"),
    "pb_raw": ("fund_pb", "fund_pe"),
    "debt": ("fund_debt_to_equity", "fund_financial_leverage"),
}


def _fit_predict_fold(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    *,
    tune_threshold_on_val: bool = False,
) -> tuple[np.ndarray, float]:
    valid_col_idx = [i for i in range(x_tr.shape[1]) if not np.all(np.isnan(x_tr[:, i]))]
    x_tr_v = x_tr[:, valid_col_idx]
    x_te_v = x_te[:, valid_col_idx]

    clf_params = dict(
        max_iter=150,
        max_depth=4,
        learning_rate=0.04,
        min_samples_leaf=30,
        l2_regularization=1.0,
        random_state=42,
    )
    thresh = 0.50
    if tune_threshold_on_val and len(y_tr) >= 300:
        split = int(len(y_tr) * 0.80)
        val_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", HistGradientBoostingClassifier(**clf_params))])
        val_pipe.fit(x_tr_v[:split], y_tr[:split])
        val_probs = val_pipe.predict_proba(x_tr_v[split:])[:, 1]
        y_val = y_tr[split:]
        best_acc = -1.0
        for cand_t in np.linspace(0.42, 0.58, 17):
            vp = (val_probs >= cand_t).astype(int)
            # Guard against class collapse on validation
            if 0.25 <= float(vp.mean()) <= 0.75:
                acc = float(accuracy_score(y_val, vp))
                bal = float(balanced_accuracy_score(y_val, vp))
                if bal >= 0.505 and acc > best_acc:
                    best_acc = acc
                    thresh = float(cand_t)

    pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", HistGradientBoostingClassifier(**clf_params))])
    pipe.fit(x_tr_v, y_tr)
    probs = pipe.predict_proba(x_te_v)[:, 1]
    preds = (probs >= thresh).astype(int)
    return preds, thresh


def _eval_walk_forward(
    panel: pd.DataFrame,
    folds: list[tuple[str, str, str]],
    cols: list[str],
    *,
    tune_threshold: bool = False,
) -> dict[str, Any]:
    y_all: list[int] = []
    p_all: list[int] = []
    tk_all: list[str] = []
    fold_accs: list[float] = []
    fold_bals: list[float] = []
    thresholds: list[float] = []

    for tr_end, te_start, te_end in folds:
        tr_mask = panel["trading_date"] <= tr_end
        te_mask = (panel["trading_date"] >= te_start) & (panel["trading_date"] <= te_end)
        x_tr = panel.loc[tr_mask, cols].to_numpy(dtype=float)
        y_tr = panel.loc[tr_mask, "target"].to_numpy(dtype=int)
        x_te = panel.loc[te_mask, cols].to_numpy(dtype=float)
        y_te = panel.loc[te_mask, "target"].to_numpy(dtype=int)
        tk_te = panel.loc[te_mask, "ticker"].astype(str).tolist()
        if len(y_tr) < 50 or len(y_te) == 0:
            continue
        preds, th = _fit_predict_fold(x_tr, y_tr, x_te, tune_threshold_on_val=tune_threshold)
        y_all.extend(y_te.tolist())
        p_all.extend(preds.tolist())
        tk_all.extend(tk_te)
        fold_accs.append(float(accuracy_score(y_te, preds)))
        fold_bals.append(float(balanced_accuracy_score(y_te, preds)))
        thresholds.append(round(th, 3))

    y_np = np.array(y_all)
    p_np = np.array(p_all)
    tk_np = np.array(tk_all)
    per_ticker = {
        tk: {
            "samples": int((tk_np == tk).sum()),
            "accuracy": round(float(accuracy_score(y_np[tk_np == tk], p_np[tk_np == tk])), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_np[tk_np == tk], p_np[tk_np == tk])), 4),
        }
        for tk in sorted(set(tk_all))
    }
    return {
        "samples": int(len(y_np)),
        "accuracy": round(float(accuracy_score(y_np, p_np)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_np, p_np)), 4),
        "precision": round(float(precision_score(y_np, p_np, zero_division=0)), 4),
        "recall": round(float(recall_score(y_np, p_np, zero_division=0)), 4),
        "f1": round(float(f1_score(y_np, p_np, zero_division=0)), 4),
        "coverage": 1.0,
        "positive_pred_rate": round(float(p_np.mean()), 4),
        "thresholds": thresholds,
        "fold_accuracies": [round(a, 4) for a in fold_accs],
        "fold_balanced_accuracies": [round(b, 4) for b in fold_bals],
        "per_ticker": per_ticker,
    }


def _compare_vs_production_scope(
    horizon: str,
    step: int,
    extra_cols: list[str],
    research_db: Path,
) -> dict[str, Any]:
    """Compare Production exact test accuracy vs Candidate (Market + extra_cols) on identical test dates."""
    prod_dir = _PROD_DIRS[horizon]
    reg = json.loads((prod_dir / "registry.json").read_text(encoding="utf-8"))
    from asm_ml.forecasting.dnse_real_training import (
        _read_ohlcv_series,
        build_causal_feature_matrix,
        build_index_context_lookup,
        build_universe_peer_lookup,
    )

    market_db = Path("data/dnse/market_data.sqlite")
    indices_db = Path("data/dnse/indices/market_data.sqlite")
    index_symbols = tuple(reg.get("index_symbols", ["VNINDEX", "VN30", "HNXINDEX", "HNX30"]))
    index_lookup = build_index_context_lookup(indices_db, index_symbols)
    peer_lookup = build_universe_peer_lookup(market_db, RESEARCH_TICKERS)
    pit_builder = PointInTimeFeatureBuilder(research_db)

    prod_accs: list[float] = []
    prod_bals: list[float] = []
    cand_mkt_accs: list[float] = []
    cand_mkt_bals: list[float] = []
    cand_aug_accs: list[float] = []
    cand_aug_bals: list[float] = []
    per_ticker: dict[str, dict[str, Any]] = {}

    for tk in RESEARCH_TICKERS:
        info = reg["tickers"][tk]
        ev = json.loads((prod_dir / info["evaluation_path"]).read_text(encoding="utf-8"))
        sel_name = info["selected_model_name"]
        row_m = next(m for m in ev["models"] if m["model"] == sel_name)
        prod_accs.append(float(row_m["accuracy"]))
        prod_bals.append(float(row_m["balanced_accuracy"]))
        n_test = int(row_m["sample_count"])

        raw = _read_ohlcv_series(market_db, tk)
        f_names, dates, x_mkt = build_causal_feature_matrix(raw, index_symbols, index_lookup, peer_lookup=peer_lookup)
        closes = np.array([float(r["close"]) for r in raw], dtype=float)
        date_to_idx = {str(r["trading_date"])[:10]: i for i, r in enumerate(raw)}
        valid_rows, valid_dates, targets = [], [], []
        for ri, d in enumerate(dates):
            si = date_to_idx.get(d[:10])
            if si is None or si + step >= len(closes):
                continue
            valid_rows.append(ri)
            valid_dates.append(d[:10])
            targets.append(1 if closes[si + step] > closes[si] else 0)

        x_m = x_mkt[valid_rows]
        y_all = np.array(targets, dtype=int)
        df_pit = pit_builder.build_for_dates(tk, valid_dates)
        x_extra = df_pit[extra_cols].to_numpy(dtype=float) if extra_cols else np.empty((len(valid_dates), 0))

        # Match exact Production test window size (tail n_test) with purge gap = step
        split_te = len(y_all) - n_test
        split_tr = max(60, split_te - step)
        p_mkt, _ = _fit_predict_fold(x_m[:split_tr], y_all[:split_tr], x_m[split_te:])
        x_aug = np.hstack([x_m, x_extra])
        p_aug, _ = _fit_predict_fold(x_aug[:split_tr], y_all[:split_tr], x_aug[split_te:])
        y_te = y_all[split_te:]

        a_m, b_m = float(accuracy_score(y_te, p_mkt)), float(balanced_accuracy_score(y_te, p_mkt))
        a_a, b_a = float(accuracy_score(y_te, p_aug)), float(balanced_accuracy_score(y_te, p_aug))
        cand_mkt_accs.append(a_m)
        cand_mkt_bals.append(b_m)
        cand_aug_accs.append(a_a)
        cand_aug_bals.append(b_a)
        per_ticker[tk] = {
            "test_samples": n_test,
            "prod_accuracy": round(float(row_m["accuracy"]), 4),
            "cand_market_accuracy": round(a_m, 4),
            "cand_augmented_accuracy": round(a_a, 4),
        }

    return {
        "production_mean_accuracy": round(float(np.mean(prod_accs)), 4),
        "production_mean_bal_acc": round(float(np.mean(prod_bals)), 4),
        "cand_market_only_mean_accuracy": round(float(np.mean(cand_mkt_accs)), 4),
        "cand_market_only_mean_bal_acc": round(float(np.mean(cand_mkt_bals)), 4),
        "cand_augmented_mean_accuracy": round(float(np.mean(cand_aug_accs)), 4),
        "cand_augmented_mean_bal_acc": round(float(np.mean(cand_aug_bals)), 4),
        "extra_features_used": extra_cols,
        "per_ticker": per_ticker,
    }


def run_phase3_targeted_optimization(
    *,
    research_db: Path = DEFAULT_RESEARCH_DB,
    output_dir: Path = Path("artifacts/research_fundamental"),
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    builder = ResearchDatasetBuilder(research_db=research_db)
    fund_set = set(FUNDAMENTAL_FEATURE_NAMES)
    ev_set = set(EVENT_FEATURE_NAMES)
    out: dict[str, Any] = {"phase": "PHASE_3_TARGETED_OPTIMIZATION", "horizons": {}}

    # 1D Targeted Ablation
    p1 = builder.build_panel(horizon_sessions=1)
    mkt_1 = [c for c in p1.columns if c not in ("ticker", "trading_date", "target") and c not in fund_set and c not in ev_set]
    f1 = _walk_forward_folds(sorted(p1["trading_date"].unique().tolist()), n_folds=4, purge_gap=1)
    t1 = {
        "market_only": _eval_walk_forward(p1, f1, mkt_1),
        "market_plus_ev_tone": _eval_walk_forward(p1, f1, mkt_1 + list(_1D_SUBGROUPS["ev_tone"])),
        "market_plus_ev_cat": _eval_walk_forward(p1, f1, mkt_1 + list(_1D_SUBGROUPS["ev_cat"])),
        "market_plus_fund_val_rel": _eval_walk_forward(p1, f1, mkt_1 + list(_1D_SUBGROUPS["fund_val_rel"])),
        "market_plus_fund_growth": _eval_walk_forward(p1, f1, mkt_1 + list(_1D_SUBGROUPS["fund_growth"])),
        "market_plus_targeted_1d": _eval_walk_forward(p1, f1, mkt_1 + list(_1D_SUBGROUPS["ev_tone"]) + list(_1D_SUBGROUPS["fund_val_rel"])),
        "market_plus_fund_event_v2": _eval_walk_forward(p1, f1, mkt_1 + list(FUNDAMENTAL_FEATURE_NAMES) + list(EVENT_FEATURE_NAMES)),
    }
    best_1d_cols = list(_1D_SUBGROUPS["ev_tone"]) + list(_1D_SUBGROUPS["fund_val_rel"])
    out["horizons"]["1d"] = {
        "walk_forward": t1,
        "production_scope_comparison": _compare_vs_production_scope("1d", 1, best_1d_cols, research_db),
    }

    # 5D Targeted Ablation + Train/Val threshold check
    p5 = builder.build_panel(horizon_sessions=5)
    mkt_5 = [c for c in p5.columns if c not in ("ticker", "trading_date", "target") and c not in fund_set and c not in ev_set]
    f5 = _walk_forward_folds(sorted(p5["trading_date"].unique().tolist()), n_folds=4, purge_gap=5)
    t5 = {
        "market_only": _eval_walk_forward(p5, f5, mkt_5),
        "market_plus_ev_v2_sel_fund": _eval_walk_forward(p5, f5, mkt_5 + list(_5D_SUBGROUPS["ev_v2_sel_fund"])),
        "market_plus_ev_tone_growth": _eval_walk_forward(p5, f5, mkt_5 + list(_5D_SUBGROUPS["ev_tone_growth"])),
        "market_plus_ev_macro_val": _eval_walk_forward(p5, f5, mkt_5 + list(_5D_SUBGROUPS["ev_macro_val"])),
        "market_plus_ev_tone_growth_val_thresh": _eval_walk_forward(p5, f5, mkt_5 + list(_5D_SUBGROUPS["ev_tone_growth"]), tune_threshold=True),
    }
    best_5d_cols = list(_5D_SUBGROUPS["ev_tone_growth"])
    out["horizons"]["5d"] = {
        "walk_forward": t5,
        "production_scope_comparison": _compare_vs_production_scope("5d", 5, best_5d_cols, research_db),
    }

    # 20D Small Fundamental Subgroups (no Event)
    p20 = builder.build_panel(horizon_sessions=20)
    mkt_20 = [c for c in p20.columns if c not in ("ticker", "trading_date", "target") and c not in fund_set and c not in ev_set]
    f20 = _walk_forward_folds(sorted(p20["trading_date"].unique().tolist()), n_folds=4, purge_gap=20)
    t20 = {
        "market_only": _eval_walk_forward(p20, f20, mkt_20),
        "market_plus_rev_growth": _eval_walk_forward(p20, f20, mkt_20 + list(_20D_SUBGROUPS["rev_growth"])),
        "market_plus_prof_growth": _eval_walk_forward(p20, f20, mkt_20 + list(_20D_SUBGROUPS["prof_growth"])),
        "market_plus_eps": _eval_walk_forward(p20, f20, mkt_20 + list(_20D_SUBGROUPS["eps"])),
        "market_plus_roe": _eval_walk_forward(p20, f20, mkt_20 + list(_20D_SUBGROUPS["roe"])),
        "market_plus_pb_rel": _eval_walk_forward(p20, f20, mkt_20 + list(_20D_SUBGROUPS["pb_rel"])),
        "market_plus_pb_raw": _eval_walk_forward(p20, f20, mkt_20 + list(_20D_SUBGROUPS["pb_raw"])),
        "market_plus_debt": _eval_walk_forward(p20, f20, mkt_20 + list(_20D_SUBGROUPS["debt"])),
        "market_plus_pb_rel_eps_roe_delta": _eval_walk_forward(p20, f20, mkt_20 + ["fund_pb_rel_20d", "fund_eps_growth_qoq", "fund_roe_delta"]),
    }
    best_20d_cols = ["fund_pb_rel_20d", "fund_eps_growth_qoq", "fund_roe_delta"]
    out["horizons"]["20d"] = {
        "walk_forward": t20,
        "production_scope_comparison": _compare_vs_production_scope("20d", 20, best_20d_cols, research_db),
    }

    (output_dir / "phase3_optimization_report.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out
