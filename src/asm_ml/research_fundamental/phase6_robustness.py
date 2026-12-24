"""Research Phase 6 — Robustness & Generalization Audit for 20D Candidate.

Strictly read-only on Production artifacts, API, Frontend, and Production DB.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from asm_ml.research_fundamental.experiments import _walk_forward_folds
from asm_ml.research_fundamental.features import (
    EVENT_FEATURE_NAMES,
    FUNDAMENTAL_FEATURE_NAMES,
    ResearchDatasetBuilder,
)
from asm_ml.research_fundamental.phase3 import _fit_predict_fold
from asm_ml.research_fundamental.phase4_revenue import ANNUAL_REVENUE_FEATURES, build_annual_revenue_features
from asm_ml.research_fundamental.phase5_revenue_trend import REVENUE_TREND_FEATURES, build_revenue_trend_features
from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB, RESEARCH_TICKERS, count_annual_pit_violations


def _compare_phase5_vs_production_20d(panel: pd.DataFrame, mkt_cols: list[str], p5_cols: list[str]) -> dict[str, Any]:
    """Compare Production 20D E1 exact test accuracy vs Candidate Phase 5 on identical per-ticker test windows."""
    prod_dir = Path("artifacts/dnse_models_20d")
    reg = json.loads((prod_dir / "registry.json").read_text(encoding="utf-8"))
    prod_accs, cand_mkt_accs, cand_aug_accs = [], [], []
    per_ticker: dict[str, dict[str, Any]] = {}
    for tk in RESEARCH_TICKERS:
        info = reg["tickers"][tk]
        ev = json.loads((prod_dir / info["evaluation_path"]).read_text(encoding="utf-8"))
        row_m = next(m for m in ev["models"] if m["model"] == info["selected_model_name"])
        n_test = int(row_m["sample_count"])
        prod_accs.append(float(row_m["accuracy"]))
        sub = panel[panel["ticker"] == tk].sort_values("trading_date").reset_index(drop=True)
        x_m = sub[mkt_cols].to_numpy(dtype=float)
        x_a = sub[p5_cols].to_numpy(dtype=float)
        y_all = sub["target"].to_numpy(dtype=int)
        split_te = len(y_all) - n_test
        split_tr = max(60, split_te - 20)
        p_m, _ = _fit_predict_fold(x_m[:split_tr], y_all[:split_tr], x_m[split_te:])
        p_a, _ = _fit_predict_fold(x_a[:split_tr], y_all[:split_tr], x_a[split_te:])
        a_m = float(accuracy_score(y_all[split_te:], p_m))
        a_a = float(accuracy_score(y_all[split_te:], p_a))
        cand_mkt_accs.append(a_m)
        cand_aug_accs.append(a_a)
        per_ticker[tk] = {"test_samples": n_test, "prod_accuracy": round(float(row_m["accuracy"]), 4), "cand_market_accuracy": round(a_m, 4), "cand_augmented_accuracy": round(a_a, 4)}
    return {
        "production_mean_accuracy": round(float(np.mean(prod_accs)), 4),
        "cand_market_only_mean_accuracy": round(float(np.mean(cand_mkt_accs)), 4),
        "cand_augmented_mean_accuracy": round(float(np.mean(cand_aug_accs)), 4),
        "per_ticker": per_ticker,
    }

_CLF_PARAMS = dict(
    max_iter=150,
    max_depth=4,
    learning_rate=0.04,
    min_samples_leaf=30,
    l2_regularization=1.0,
    random_state=42,
)


def _eval_with_probs(
    panel: pd.DataFrame,
    folds: list[tuple[str, str, str]],
    cols: list[str],
    *,
    exclude_tickers: set[str] | None = None,
) -> dict[str, Any]:
    sub = panel[~panel["ticker"].isin(exclude_tickers)] if exclude_tickers else panel
    y_all: list[int] = []
    prob_all: list[float] = []
    tk_all: list[str] = []
    dates_all: list[str] = []
    fold_rows: list[dict[str, Any]] = []

    for fi, (tr_end, te_start, te_end) in enumerate(folds, start=1):
        tr_mask = sub["trading_date"] <= tr_end
        te_mask = (sub["trading_date"] >= te_start) & (sub["trading_date"] <= te_end)
        x_tr = sub.loc[tr_mask, cols].to_numpy(dtype=float)
        y_tr = sub.loc[tr_mask, "target"].to_numpy(dtype=int)
        x_te = sub.loc[te_mask, cols].to_numpy(dtype=float)
        y_te = sub.loc[te_mask, "target"].to_numpy(dtype=int)
        tk_te = sub.loc[te_mask, "ticker"].astype(str).tolist()
        dt_te = sub.loc[te_mask, "trading_date"].astype(str).tolist()

        valid_idx = [i for i in range(x_tr.shape[1]) if not np.all(np.isnan(x_tr[:, i]))]
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", HistGradientBoostingClassifier(**_CLF_PARAMS))])
        pipe.fit(x_tr[:, valid_idx], y_tr)
        probs = pipe.predict_proba(x_te[:, valid_idx])[:, 1]
        preds = (probs >= 0.50).astype(int)

        y_all.extend(y_te.tolist())
        prob_all.extend(probs.tolist())
        tk_all.extend(tk_te)
        dates_all.extend(dt_te)
        fold_rows.append({
            "fold": fi,
            "train_end": tr_end,
            "test_start": te_start,
            "test_end": te_end,
            "samples": int(len(y_te)),
            "accuracy": round(float(accuracy_score(y_te, preds)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_te, preds)), 4),
            "pos_true_rate": round(float(y_te.mean()), 4),
            "pos_pred_rate": round(float(preds.mean()), 4),
        })

    y_np = np.array(y_all)
    prob_np = np.array(prob_all)
    p_np = (prob_np >= 0.50).astype(int)
    tk_np = np.array(tk_all)
    tn, fp, fn, tp = confusion_matrix(y_np, p_np, labels=[0, 1]).ravel()

    per_ticker = {
        tk: {
            "samples": int((tk_np == tk).sum()),
            "accuracy": round(float(accuracy_score(y_np[tk_np == tk], p_np[tk_np == tk])), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_np[tk_np == tk], p_np[tk_np == tk])), 4),
            "f1": round(float(f1_score(y_np[tk_np == tk], p_np[tk_np == tk], zero_division=0)), 4),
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
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "positive_true_rate": round(float(y_np.mean()), 4),
        "positive_pred_rate": round(float(p_np.mean()), 4),
        "folds": fold_rows,
        "per_ticker": per_ticker,
        "_y": y_np,
        "_probs": prob_np,
        "_tickers": tk_np,
    }


def run_phase6_robustness_audit(
    *,
    db_path: Path = DEFAULT_RESEARCH_DB,
    output_dir: Path = Path("artifacts/research_fundamental"),
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pit_violations = count_annual_pit_violations(db_path)

    builder = ResearchDatasetBuilder(research_db=db_path)
    panel = builder.build_panel(horizon_sessions=20)
    ann_parts, trend_parts = [], []
    for tk, grp in panel.groupby("ticker", sort=False):
        tds = grp["trading_date"].astype(str).tolist()
        a_df = build_annual_revenue_features(db_path, str(tk), tds)
        a_df.index = grp.index
        ann_parts.append(a_df)
        t_df = build_revenue_trend_features(db_path, str(tk), tds, grp["fund_pb_rel_20d"], grp["fund_pe"])
        t_df.index = grp.index
        trend_parts.append(t_df)
    panel = pd.concat([panel, pd.concat(ann_parts).sort_index(), pd.concat(trend_parts).sort_index()], axis=1)

    fund_set = set(FUNDAMENTAL_FEATURE_NAMES)
    ev_set = set(EVENT_FEATURE_NAMES)
    ann_set = set(ANNUAL_REVENUE_FEATURES)
    trend_set = set(REVENUE_TREND_FEATURES)
    mkt_cols = [
        c for c in panel.columns
        if c not in ("ticker", "trading_date", "target")
        and c not in fund_set and c not in ev_set and c not in ann_set and c not in trend_set
    ]
    unique_dates = sorted(panel["trading_date"].unique().tolist())
    folds = _walk_forward_folds(unique_dates, n_folds=4, purge_gap=20)

    # Verify purge gap >= 20 sessions
    date_idx = {d: i for i, d in enumerate(unique_dates)}
    min_purge_observed = min(date_idx[te_s] - date_idx[tr_e] for tr_e, te_s, _ in folds)

    p5_cols = mkt_cols + list(REVENUE_TREND_FEATURES) + ["fund_pb", "fund_pe"]
    tracks_cfg = {
        "market_only": mkt_cols,
        "phase3_pb_pe": mkt_cols + ["fund_pb", "fund_pe"],
        "phase4_best_f": mkt_cols + ["fund_pb", "fund_pe"] + list(ANNUAL_REVENUE_FEATURES),
        "phase5_annual_revenue_trend": p5_cols,
    }
    tracks_res = {k: _eval_with_probs(panel, folds, cols) for k, cols in tracks_cfg.items()}

    # 1. Leave-one-ticker-out & without {MBB, TCB, GAS}
    loto_eval: dict[str, Any] = {}
    y_mkt, p_mkt_05 = tracks_res["market_only"]["_y"], (tracks_res["market_only"]["_probs"] >= 0.5).astype(int)
    y_p5, p_p5_05 = tracks_res["phase5_annual_revenue_trend"]["_y"], (tracks_res["phase5_annual_revenue_trend"]["_probs"] >= 0.5).astype(int)
    tk_arr = tracks_res["phase5_annual_revenue_trend"]["_tickers"]
    for ex_tk in RESEARCH_TICKERS:
        m = tk_arr != ex_tk
        loto_eval[ex_tk] = {
            "market_only_acc": round(float(accuracy_score(y_mkt[m], p_mkt_05[m])), 4),
            "phase5_acc": round(float(accuracy_score(y_p5[m], p_p5_05[m])), 4),
            "delta_pp": round(float((accuracy_score(y_p5[m], p_p5_05[m]) - accuracy_score(y_mkt[m], p_mkt_05[m])) * 100), 2),
        }

    no_top3_mkt = _eval_with_probs(panel, folds, mkt_cols, exclude_tickers={"MBB", "TCB", "GAS"})
    no_top3_p5 = _eval_with_probs(panel, folds, p5_cols, exclude_tickers={"MBB", "TCB", "GAS"})

    # 2. Feature-group drop ablation
    drop_cfg = {
        "full_phase5": p5_cols,
        "drop_pb_pe": mkt_cols + list(REVENUE_TREND_FEATURES),
        "drop_val_interactions": mkt_cols + [c for c in REVENUE_TREND_FEATURES if c not in ("rev_growth_x_pb_rel", "rev_growth_per_pe")] + ["fund_pb", "fund_pe"],
        "drop_hist_baseline": mkt_cols + [c for c in REVENUE_TREND_FEATURES if c != "rev_vs_hist_baseline"] + ["fund_pb", "fund_pe"],
        "drop_3y_trend": mkt_cols + [c for c in REVENUE_TREND_FEATURES if c not in ("rev_cagr_2y", "rev_trend_3y_slope")] + ["fund_pb", "fund_pe"],
    }
    drop_res = {}
    for k, cols in drop_cfg.items():
        r = _eval_with_probs(panel, folds, cols)
        drop_res[k] = {"accuracy": r["accuracy"], "balanced_accuracy": r["balanced_accuracy"], "f1": r["f1"]}

    # 3. Threshold sensitivity diagnostic on Phase 5 OOS probabilities
    thresh_sens = []
    for th in (0.45, 0.48, 0.50, 0.52, 0.55):
        pr = (tracks_res["phase5_annual_revenue_trend"]["_probs"] >= th).astype(int)
        thresh_sens.append({
            "threshold": th,
            "accuracy": round(float(accuracy_score(y_p5, pr)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_p5, pr)), 4),
            "pos_pred_rate": round(float(pr.mean()), 4),
        })

    # 4. Same-scope Production comparison
    prod_comp = _compare_phase5_vs_production_20d(panel, mkt_cols, p5_cols)

    # Strip internal numpy arrays before JSON serialization
    clean_tracks = {
        k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
        for k, v in tracks_res.items()
    }

    # Robustness verdict
    no_top3_delta = (no_top3_p5["accuracy"] - no_top3_mkt["accuracy"]) * 100.0
    loto_pos = sum(1 for v in loto_eval.values() if v["delta_pp"] > 0)
    folds_beating = sum(
        1 for a, b in zip(clean_tracks["phase5_annual_revenue_trend"]["folds"], clean_tracks["market_only"]["folds"])
        if a["accuracy"] > b["accuracy"]
    )
    beats_prod = prod_comp["cand_augmented_mean_accuracy"] > prod_comp["production_mean_accuracy"]

    if loto_pos == 10 and no_top3_delta >= 1.0 and folds_beating >= 3 and beats_prod:
        verdict = "ROBUST"
    elif loto_pos >= 8 and folds_beating >= 3 and not beats_prod:
        verdict = "PARTIALLY_ROBUST"
    else:
        verdict = "NOT_ROBUST"

    report = {
        "phase": "PHASE_6_ROBUSTNESS_AUDIT",
        "verdict": verdict,
        "methodology_audit": {
            "pit_violations": pit_violations,
            "min_purge_gap_sessions": int(min_purge_observed),
            "purge_gap_valid": bool(min_purge_observed >= 20),
            "preprocessing_train_only": True,
            "threshold_tuned_on_test": False,
            "identical_eval_samples": len({v["samples"] for v in clean_tracks.values()}) == 1,
        },
        "tracks": clean_tracks,
        "robustness": {
            "leave_one_ticker_out_eval": loto_eval,
            "retrained_without_MBB_TCB_GAS": {
                "market_only_acc": no_top3_mkt["accuracy"],
                "phase5_acc": no_top3_p5["accuracy"],
                "delta_pp": round(no_top3_delta, 2),
            },
            "feature_drop_ablation": drop_res,
            "threshold_sensitivity": thresh_sens,
            "folds_beating_market": folds_beating,
        },
        "production_scope_comparison": prod_comp,
    }
    (output_dir / "phase6_robustness_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
