"""Phase 8 — E1 Model Optimization Research (20D, Candidate Only).

Strictly isolated in artifacts/dnse_models_20d_phase8_candidate/.
Never modifies Production artifacts, API, Frontend, DNSE realtime, or Ledger.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from asm_ml.research_fundamental.e1_integration import (
    _SELECTED_REVENUE_COLS,
    _VAL_COLS,
    _build_per_ticker_e1_dataset,
    snapshot_production_sha256,
)
from asm_ml.research_fundamental.experiments import _walk_forward_folds
from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB, RESEARCH_TICKERS, count_annual_pit_violations

_ICT = timezone(timedelta(hours=7))


def _make_model(kind: str, *, max_depth: int = 3, l2: float = 1.0) -> Pipeline:
    if kind == "logistic_regression":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.25, max_iter=500, random_state=42))])
    if kind == "random_forest":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", RandomForestClassifier(n_estimators=120, max_depth=6, min_samples_leaf=15, random_state=42))])
    if kind == "extra_trees":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", ExtraTreesClassifier(n_estimators=120, max_depth=6, min_samples_leaf=15, random_state=42))])
    if kind == "gradient_boosting":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", GradientBoostingClassifier(n_estimators=90, max_depth=2, learning_rate=0.04, min_samples_leaf=20, random_state=42))])
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", HistGradientBoostingClassifier(max_iter=100, max_depth=max_depth, learning_rate=0.04, min_samples_leaf=20, l2_regularization=l2, random_state=42))])


def _fit_predict_track(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    *,
    kind: str = "hist_gradient_boosting",
    fs_k: int | None = None,
    nested_tune: bool = False,
    calibrate_val: bool = False,
    ensemble_kinds: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    valid_idx = [i for i in range(x_tr.shape[1]) if not np.all(np.isnan(x_tr[:, i]))]
    x_tr_v, x_te_v = x_tr[:, valid_idx], x_te[:, valid_idx]

    if fs_k is not None and x_tr_v.shape[1] > fs_k:
        x_fs = SimpleImputer(strategy="median").fit_transform(x_tr_v)
        f_vals, _ = f_classif(x_fs, y_tr)
        f_vals = np.nan_to_num(f_vals, nan=0.0)
        top_idx = sorted(np.argsort(f_vals)[-fs_k:].tolist())
        x_tr_v, x_te_v = x_tr_v[:, top_idx], x_te_v[:, top_idx]

    best_depth, best_l2 = 3, 1.0
    if nested_tune and len(y_tr) >= 240:
        sp = int(len(y_tr) * 0.80)
        if len(np.unique(y_tr[:sp])) == 2 and len(np.unique(y_tr[sp:])) == 2:
            best_bal = -1.0
            for md in (2, 3, 4):
                for l2 in (0.5, 2.0, 5.0):
                    m = _make_model("hist_gradient_boosting", max_depth=md, l2=l2)
                    m.fit(x_tr_v[:sp], y_tr[:sp])
                    vp = m.predict(x_tr_v[sp:])
                    bal = float(balanced_accuracy_score(y_tr[sp:], vp))
                    if bal > best_bal:
                        best_bal, best_depth, best_l2 = bal, md, l2

    def _predict_probs(x_fit: np.ndarray, y_fit: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
        if ensemble_kinds:
            ps = []
            for ek in ensemble_kinds:
                m = _make_model(ek, max_depth=best_depth, l2=best_l2)
                m.fit(x_fit, y_fit)
                ps.append(m.predict_proba(x_pred)[:, 1])
            return np.mean(ps, axis=0)
        m = _make_model(kind, max_depth=best_depth, l2=best_l2)
        m.fit(x_fit, y_fit)
        return m.predict_proba(x_pred)[:, 1]

    platt = None
    if calibrate_val and len(y_tr) >= 240:
        sp = int(len(y_tr) * 0.80)
        if len(np.unique(y_tr[:sp])) == 2 and len(np.unique(y_tr[sp:])) == 2:
            vp = _predict_probs(x_tr_v[:sp], y_tr[:sp], x_tr_v[sp:])
            platt = LogisticRegression(C=1.0, max_iter=200, random_state=42)
            platt.fit(vp.reshape(-1, 1), y_tr[sp:])

    raw_p = _predict_probs(x_tr_v, y_tr, x_te_v)
    final_p = platt.predict_proba(raw_p.reshape(-1, 1))[:, 1] if platt is not None else raw_p
    return (final_p >= 0.50).astype(int), final_p


def run_phase8_optimization(
    *,
    research_db: Path = DEFAULT_RESEARCH_DB,
    output_dir: Path = Path("artifacts/dnse_models_20d_phase8_candidate"),
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sha_before = snapshot_production_sha256()

    pit_violations = count_annual_pit_violations(research_db)

    per_tk, e1_cols, prod_meta = _build_per_ticker_e1_dataset(research_db)
    common_dates = sorted(set.intersection(*(set(df["trading_date"].tolist()) for df in per_tk.values())))
    folds = _walk_forward_folds(common_dates, n_folds=4, purge_gap=20)
    aug_cols = e1_cols + list(_VAL_COLS) + list(_SELECTED_REVENUE_COLS)

    # Pre-optimization investigation stats (label balance, missingness)
    all_targets = np.concatenate([df["target"].to_numpy(dtype=int) for df in per_tk.values()])
    missing_rates = {
        c: round(float(np.mean([df[c].isna().mean() for df in per_tk.values()])), 4)
        for c in list(_VAL_COLS) + list(_SELECTED_REVENUE_COLS)
    }

    tracks_cfg: dict[str, dict[str, Any]] = {
        "A_E1_baseline": {"cols": e1_cols, "kind": "hist_gradient_boosting"},
        "B_E1_train_fs": {"cols": e1_cols, "kind": "hist_gradient_boosting", "fs_k": 25},
        "C_E1_pb_pe_rev": {"cols": aug_cols, "kind": "hist_gradient_boosting"},
        "D_nested_val_tuned": {"cols": aug_cols, "kind": "hist_gradient_boosting", "nested_tune": True},
        "F_val_calibrated": {"cols": aug_cols, "kind": "hist_gradient_boosting", "nested_tune": True, "calibrate_val": True},
        "G_ensemble_top3": {"cols": aug_cols, "ensemble_kinds": ("logistic_regression", "extra_trees", "hist_gradient_boosting"), "nested_tune": True},
    }

    # Track E: Algorithm comparison on C_E1_pb_pe_rev
    algo_names = ("logistic_regression", "random_forest", "extra_trees", "gradient_boosting", "hist_gradient_boosting")
    for alg in algo_names:
        tracks_cfg[f"E_algo_{alg}"] = {"cols": aug_cols, "kind": alg}

    fold_rows, ticker_rows, model_comp_rows = [], [], []
    summary: dict[str, Any] = {}
    prod_tail_summary: dict[str, Any] = {}

    for tname, cfg in tracks_cfg.items():
        cols = cfg["cols"]
        y_all, p_all, pr_all, tk_all, fold_accs = [], [], [], [], []
        for fi, (tr_end, te_start, te_end) in enumerate(folds, start=1):
            fy, fp, fpr = [], [], []
            for tk in RESEARCH_TICKERS:
                df = per_tk[tk]
                tr_m = df["trading_date"] <= tr_end
                te_m = (df["trading_date"] >= te_start) & (df["trading_date"] <= te_end)
                preds, probs = _fit_predict_track(
                    df.loc[tr_m, cols].to_numpy(dtype=float),
                    df.loc[tr_m, "target"].to_numpy(dtype=int),
                    df.loc[te_m, cols].to_numpy(dtype=float),
                    kind=cfg.get("kind", "hist_gradient_boosting"),
                    fs_k=cfg.get("fs_k"),
                    nested_tune=cfg.get("nested_tune", False),
                    calibrate_val=cfg.get("calibrate_val", False),
                    ensemble_kinds=cfg.get("ensemble_kinds"),
                )
                yt = df.loc[te_m, "target"].to_numpy(dtype=int)
                fy.extend(yt.tolist())
                fp.extend(preds.tolist())
                fpr.extend(probs.tolist())
                tk_all.extend([tk] * len(yt))
            fa = float(accuracy_score(fy, fp))
            fb = float(balanced_accuracy_score(fy, fp))
            fold_accs.append(round(fa, 4))
            fold_rows.append({"track": tname, "fold": fi, "samples": len(fy), "accuracy": round(fa, 4), "balanced_accuracy": round(fb, 4)})
            y_all.extend(fy)
            p_all.extend(fp)
            pr_all.extend(fpr)

        y_np, p_np, pr_np, tk_np = np.array(y_all), np.array(p_all), np.array(pr_all), np.array(tk_all)
        no3 = ~np.isin(tk_np, ["MBB", "TCB", "GAS"])
        for tk in RESEARCH_TICKERS:
            m = tk_np == tk
            ticker_rows.append({"track": tname, "ticker": tk, "samples": int(m.sum()), "accuracy": round(float(accuracy_score(y_np[m], p_np[m])), 4), "balanced_accuracy": round(float(balanced_accuracy_score(y_np[m], p_np[m])), 4)})

        rec = {
            "samples": int(len(y_np)),
            "accuracy": round(float(accuracy_score(y_np, p_np)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_np, p_np)), 4),
            "precision": round(float(precision_score(y_np, p_np, zero_division=0)), 4),
            "recall": round(float(recall_score(y_np, p_np, zero_division=0)), 4),
            "f1": round(float(f1_score(y_np, p_np, zero_division=0)), 4),
            "brier": round(float(brier_score_loss(y_np, pr_np)), 4),
            "logloss": round(float(log_loss(y_np, np.clip(pr_np, 1e-6, 1 - 1e-6))), 4),
            "coverage": 1.0,
            "no_mbb_tcb_gas_acc": round(float(accuracy_score(y_np[no3], p_np[no3])), 4),
            "fold_accuracies": fold_accs,
        }
        summary[tname] = rec
        if tname.startswith("E_algo_") or tname in ("A_E1_baseline", "G_ensemble_top3"):
            model_comp_rows.append({"model_track": tname, **{k: v for k, v in rec.items() if k != "fold_accuracies"}})

        # Tail 136-session comparison vs Production 20D E1
        ps_accs, ps_no3 = [], []
        for tk in RESEARCH_TICKERS:
            df = per_tk[tk]
            sp_te = len(df) - prod_meta[tk]["n_test"]
            sp_tr = max(60, sp_te - 20)
            preds, _ = _fit_predict_track(
                df.iloc[:sp_tr][cols].to_numpy(dtype=float),
                df.iloc[:sp_tr]["target"].to_numpy(dtype=int),
                df.iloc[sp_te:][cols].to_numpy(dtype=float),
                kind=cfg.get("kind", "hist_gradient_boosting"),
                fs_k=cfg.get("fs_k"),
                nested_tune=cfg.get("nested_tune", False),
                calibrate_val=cfg.get("calibrate_val", False),
                ensemble_kinds=cfg.get("ensemble_kinds"),
            )
            acc_tk = float(accuracy_score(df.iloc[sp_te:]["target"].to_numpy(dtype=int), preds))
            ps_accs.append(acc_tk)
            if tk not in ("MBB", "TCB", "GAS"):
                ps_no3.append(acc_tk)
        prod_tail_summary[tname] = {"mean_accuracy": round(float(np.mean(ps_accs)), 4), "no_mbb_tcb_gas_acc": round(float(np.mean(ps_no3)), 4)}

    prod_exact = round(float(np.mean([v["prod_acc"] for v in prod_meta.values()])), 4)
    prod_bal = round(float(np.mean([v["prod_bal"] for v in prod_meta.values()])), 4)
    base_a = summary["A_E1_baseline"]
    go_tracks = [
        t for t, m in summary.items()
        if t != "A_E1_baseline"
        and m["accuracy"] > base_a["accuracy"]
        and m["no_mbb_tcb_gas_acc"] > base_a["no_mbb_tcb_gas_acc"]
        and sum(1 for a, b in zip(m["fold_accuracies"], base_a["fold_accuracies"]) if a >= b) >= 3
        and prod_tail_summary[t]["mean_accuracy"] > prod_exact
        and pit_violations == 0
    ]

    sha_after = snapshot_production_sha256()
    sha_mismatches = sum(1 for k, v in sha_before.items() if sha_after.get(k) != v)

    for fname, rows in (("metrics_by_fold.csv", fold_rows), ("metrics_by_ticker.csv", ticker_rows), ("model_comparison.csv", model_comp_rows)):
        with (output_dir / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    manifest = {
        "generated_at_ict": datetime.now(_ICT).isoformat(timespec="seconds"),
        "production_sha256_count": len(sha_before),
        "production_sha256_mismatches": sha_mismatches,
        "pit_violations": pit_violations,
        "purge_gap_sessions": 20,
        "random_state": 42,
    }
    (output_dir / "reproducibility_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    report = {
        "phase": "PHASE_8_E1_MODEL_OPTIMIZATION",
        "decision": "GO_CANDIDATE_FOR_APPROVAL" if go_tracks else "NO-GO",
        "go_tracks": go_tracks,
        "investigation": {
            "overall_pos_label_rate": round(float(all_targets.mean()), 4),
            "extra_feature_missing_rates": missing_rates,
            "production_20d_e1_exact_acc": prod_exact,
            "production_20d_e1_exact_bal_acc": prod_bal,
        },
        "walk_forward_ablation": summary,
        "production_tail_comparison": prod_tail_summary,
        "manifest": manifest,
    }
    (output_dir / "phase8_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
