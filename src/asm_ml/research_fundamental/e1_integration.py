"""E1 Integration Upgrade — Research Candidate Only (20D).

Evaluates A-F ablation tracks using per-ticker E1 (daily-d2-v1+G_VOL_TREND)
combined selectively with PIT Fundamental (P/B, P/E) and Revenue Trend features.
Strictly isolated in artifacts/dnse_models_20d_e1_integration_candidate/.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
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

from asm_ml.research_fundamental.experiments import _walk_forward_folds
from asm_ml.research_fundamental.features import PointInTimeFeatureBuilder
from asm_ml.research_fundamental.phase5_revenue_trend import build_revenue_trend_features
from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB, RESEARCH_TICKERS, count_annual_pit_violations

_ICT = timezone(timedelta(hours=7))
_PROD_DIRS = (
    Path("artifacts/dnse_models"),
    Path("artifacts/dnse_models_5d"),
    Path("artifacts/dnse_models_20d"),
)
_SELECTED_REVENUE_COLS: tuple[str, ...] = ("rev_yoy_growth", "rev_growth_accel", "rev_vs_hist_baseline")
_VAL_COLS: tuple[str, ...] = ("fund_pb", "fund_pe")


def snapshot_production_sha256() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for root in _PROD_DIRS:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file():
                hashes[str(p).replace("\\", "/")] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def _build_per_ticker_e1_dataset(
    research_db: Path,
) -> tuple[dict[str, pd.DataFrame], list[str], dict[str, Any]]:
    from asm_ml.forecasting._d2_upgrade import D2_GROUP_NAMES, build_d2_extra_features
    from asm_ml.forecasting.dnse_real_training import (
        _read_ohlcv_series,
        build_causal_feature_matrix,
        build_index_context_lookup,
        build_universe_peer_lookup,
    )

    prod_20d = Path("artifacts/dnse_models_20d")
    reg = json.loads((prod_20d / "registry.json").read_text(encoding="utf-8"))
    e1_names = list(reg["feature_names"])
    market_db = Path("data/dnse/market_data.sqlite")
    indices_db = Path("data/dnse/indices/market_data.sqlite")
    index_symbols = tuple(reg.get("index_symbols", ["VNINDEX", "VN30", "HNXINDEX", "HNX30"]))
    index_lookup = build_index_context_lookup(indices_db, index_symbols)
    peer_lookup = build_universe_peer_lookup(market_db, RESEARCH_TICKERS)
    all_rows = {s: _read_ohlcv_series(market_db, s) for s in RESEARCH_TICKERS}
    pit_builder = PointInTimeFeatureBuilder(research_db)

    per_tk: dict[str, pd.DataFrame] = {}
    prod_eval_meta: dict[str, Any] = {}
    for tk in RESEARCH_TICKERS:
        info = reg["tickers"][tk]
        ev = json.loads((prod_20d / info["evaluation_path"]).read_text(encoding="utf-8"))
        row_m = next(m for m in ev["models"] if m["model"] == info["selected_model_name"])
        prod_eval_meta[tk] = {"selected_model": info["selected_model_name"], "n_test": int(row_m["sample_count"]), "prod_acc": float(row_m["accuracy"]), "prod_bal": float(row_m["balanced_accuracy"])}

        raw = all_rows[tk]
        base_names, dates, x_base = build_causal_feature_matrix(raw, index_symbols, index_lookup, peer_lookup=peer_lookup)
        _, x_ex, ex_slices = build_d2_extra_features(raw, index_lookup, all_rows, dates)
        s_i, e_i = ex_slices["G_VOL_TREND"]
        full_names = list(base_names) + list(D2_GROUP_NAMES["G_VOL_TREND"])
        x_full = np.hstack([x_base, x_ex[:, s_i:e_i]])
        name_to_idx = {n: i for i, n in enumerate(full_names)}
        e1_idx = [name_to_idx[n] for n in e1_names if n in name_to_idx]
        x_e1 = x_full[:, e1_idx]
        kept_e1_names = [full_names[i] for i in e1_idx]

        closes = np.array([float(r["close"]) for r in raw], dtype=float)
        d_map = {str(r["trading_date"])[:10]: i for i, r in enumerate(raw)}
        v_rows, v_dates, targets = [], [], []
        for ri, d in enumerate(dates):
            si = d_map.get(d[:10])
            if si is None or si + 20 >= len(closes):
                continue
            v_rows.append(ri)
            v_dates.append(d[:10])
            targets.append(1 if closes[si + 20] > closes[si] else 0)

        df_e1 = pd.DataFrame(x_e1[v_rows], columns=kept_e1_names)
        df_pit = pit_builder.build_for_dates(tk, v_dates)
        df_rev = build_revenue_trend_features(research_db, tk, v_dates, df_pit["fund_pb_rel_20d"], df_pit["fund_pe"])
        df_tk = pd.concat([df_e1, df_pit[list(_VAL_COLS)], df_rev[list(_SELECTED_REVENUE_COLS)]], axis=1)
        df_tk.insert(0, "ticker", tk)
        df_tk.insert(1, "trading_date", v_dates)
        df_tk["target"] = targets
        per_tk[tk] = df_tk

    return per_tk, kept_e1_names, prod_eval_meta


def _fit_predict_per_ticker(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    col_names: list[str],
    *,
    train_fs_k: int | None = None,
    calibrate_val: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    valid_idx = [i for i in range(x_tr.shape[1]) if not np.all(np.isnan(x_tr[:, i]))]
    x_tr_v = x_tr[:, valid_idx]
    x_te_v = x_te[:, valid_idx]
    kept_names = [col_names[i] for i in valid_idx]

    # Train-only feature selection (ANOVA F-score)
    if train_fs_k is not None and len(kept_names) > train_fs_k:
        imp_fs = SimpleImputer(strategy="median")
        x_fs = imp_fs.fit_transform(x_tr_v)
        f_vals, _ = f_classif(x_fs, y_tr)
        f_vals = np.nan_to_num(f_vals, nan=0.0)
        top_idx = sorted(np.argsort(f_vals)[-train_fs_k:].tolist())
        x_tr_v = x_tr_v[:, top_idx]
        x_te_v = x_te_v[:, top_idx]
        kept_names = [kept_names[i] for i in top_idx]

    def _make_blend_probs(x_fit: np.ndarray, y_fit: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
        lr = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.25, max_iter=500, random_state=42))])
        et = Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", ExtraTreesClassifier(n_estimators=120, max_depth=6, min_samples_leaf=15, random_state=42))])
        hgb = Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.04, min_samples_leaf=20, l2_regularization=1.0, random_state=42))])
        lr.fit(x_fit, y_fit)
        et.fit(x_fit, y_fit)
        hgb.fit(x_fit, y_fit)
        return (lr.predict_proba(x_pred)[:, 1] + et.predict_proba(x_pred)[:, 1] + hgb.predict_proba(x_pred)[:, 1]) / 3.0

    thresh = 0.50
    platt_model = None
    if calibrate_val and len(y_tr) >= 240:
        sp = int(len(y_tr) * 0.80)
        if len(np.unique(y_tr[:sp])) == 2 and len(np.unique(y_tr[sp:])) == 2:
            val_raw_p = _make_blend_probs(x_tr_v[:sp], y_tr[:sp], x_tr_v[sp:])
            platt_model = LogisticRegression(C=1.0, max_iter=200, random_state=42)
            platt_model.fit(val_raw_p.reshape(-1, 1), y_tr[sp:])
            val_cal_p = platt_model.predict_proba(val_raw_p.reshape(-1, 1))[:, 1]
            best_bal = -1.0
            for ct in np.linspace(0.45, 0.55, 11):
                vp = (val_cal_p >= ct).astype(int)
                if 0.25 <= float(vp.mean()) <= 0.75:
                    bal = float(balanced_accuracy_score(y_tr[sp:], vp))
                    if bal > best_bal:
                        best_bal = bal
                        thresh = float(ct)

    raw_te_p = _make_blend_probs(x_tr_v, y_tr, x_te_v)
    if platt_model is not None:
        final_p = platt_model.predict_proba(raw_te_p.reshape(-1, 1))[:, 1]
    else:
        final_p = raw_te_p
    preds = (final_p >= thresh).astype(int)
    return preds, final_p, kept_names


def run_20d_e1_integration(
    *,
    research_db: Path = DEFAULT_RESEARCH_DB,
    output_dir: Path = Path("artifacts/dnse_models_20d_e1_integration_candidate"),
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sha_before = snapshot_production_sha256()

    pit_violations = count_annual_pit_violations(research_db)

    per_tk, e1_cols, prod_meta = _build_per_ticker_e1_dataset(research_db)
    common_dates = sorted(set.intersection(*(set(df["trading_date"].tolist()) for df in per_tk.values())))
    folds = _walk_forward_folds(common_dates, n_folds=4, purge_gap=20)

    tracks_cfg: dict[str, dict[str, Any]] = {
        "A_E1_baseline": {"cols": e1_cols, "fs_k": None, "cal": False},
        "B_E1_plus_pb_pe": {"cols": e1_cols + list(_VAL_COLS), "fs_k": None, "cal": False},
        "C_E1_plus_rev": {"cols": e1_cols + list(_SELECTED_REVENUE_COLS), "fs_k": None, "cal": False},
        "D_E1_plus_pb_pe_rev": {"cols": e1_cols + list(_VAL_COLS) + list(_SELECTED_REVENUE_COLS), "fs_k": None, "cal": False},
        "E_E1_train_fs": {"cols": e1_cols + list(_VAL_COLS) + list(_SELECTED_REVENUE_COLS), "fs_k": 35, "cal": False},
        "F_E1_calibrated": {"cols": e1_cols + list(_VAL_COLS) + list(_SELECTED_REVENUE_COLS), "fs_k": 35, "cal": True},
    }

    fold_csv_rows: list[dict[str, Any]] = []
    ticker_csv_rows: list[dict[str, Any]] = []
    fs_report: dict[str, Any] = {}
    wf_summary: dict[str, Any] = {}
    prod_scope_summary: dict[str, Any] = {}

    for tname, cfg in tracks_cfg.items():
        cols = cfg["cols"]
        y_all, p_all, pr_all, tk_all = [], [], [], []
        fold_accs = []
        selected_counts: dict[str, int] = {}

        for fi, (tr_end, te_start, te_end) in enumerate(folds, start=1):
            fy, fp, fpr = [], [], []
            for tk in RESEARCH_TICKERS:
                df = per_tk[tk]
                tr_m = df["trading_date"] <= tr_end
                te_m = (df["trading_date"] >= te_start) & (df["trading_date"] <= te_end)
                preds, probs, kept = _fit_predict_per_ticker(
                    df.loc[tr_m, cols].to_numpy(dtype=float),
                    df.loc[tr_m, "target"].to_numpy(dtype=int),
                    df.loc[te_m, cols].to_numpy(dtype=float),
                    cols,
                    train_fs_k=cfg["fs_k"],
                    calibrate_val=cfg["cal"],
                )
                for fn in kept:
                    selected_counts[fn] = selected_counts.get(fn, 0) + 1
                yt = df.loc[te_m, "target"].to_numpy(dtype=int)
                fy.extend(yt.tolist())
                fp.extend(preds.tolist())
                fpr.extend(probs.tolist())
                tk_all.extend([tk] * len(yt))
            f_acc = float(accuracy_score(fy, fp))
            f_bal = float(balanced_accuracy_score(fy, fp))
            fold_accs.append(round(f_acc, 4))
            fold_csv_rows.append({"track": tname, "fold": fi, "train_end": tr_end, "test_start": te_start, "test_end": te_end, "samples": len(fy), "accuracy": round(f_acc, 4), "balanced_accuracy": round(f_bal, 4)})
            y_all.extend(fy)
            p_all.extend(fp)
            pr_all.extend(fpr)

        y_np, p_np, pr_np, tk_np = np.array(y_all), np.array(p_all), np.array(pr_all), np.array(tk_all)
        no3_m = ~np.isin(tk_np, ["MBB", "TCB", "GAS"])
        for tk in RESEARCH_TICKERS:
            m = tk_np == tk
            ticker_csv_rows.append({"track": tname, "ticker": tk, "samples": int(m.sum()), "accuracy": round(float(accuracy_score(y_np[m], p_np[m])), 4), "balanced_accuracy": round(float(balanced_accuracy_score(y_np[m], p_np[m])), 4)})

        wf_summary[tname] = {
            "samples": int(len(y_np)),
            "accuracy": round(float(accuracy_score(y_np, p_np)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_np, p_np)), 4),
            "precision": round(float(precision_score(y_np, p_np, zero_division=0)), 4),
            "recall": round(float(recall_score(y_np, p_np, zero_division=0)), 4),
            "f1": round(float(f1_score(y_np, p_np, zero_division=0)), 4),
            "brier": round(float(brier_score_loss(y_np, pr_np)), 4),
            "logloss": round(float(log_loss(y_np, np.clip(pr_np, 1e-6, 1 - 1e-6))), 4),
            "coverage": 1.0,
            "no_mbb_tcb_gas_acc": round(float(accuracy_score(y_np[no3_m], p_np[no3_m])), 4),
            "fold_accuracies": fold_accs,
        }
        fs_report[tname] = sorted(selected_counts.items(), key=lambda z: z[1], reverse=True)[:15]

        # Exact Production tail test-window comparison per ticker
        ps_accs, ps_no3 = [], []
        for tk in RESEARCH_TICKERS:
            df = per_tk[tk]
            n_te = prod_meta[tk]["n_test"]
            sp_te = len(df) - n_te
            sp_tr = max(60, sp_te - 20)
            preds, _, _ = _fit_predict_per_ticker(
                df.iloc[:sp_tr][cols].to_numpy(dtype=float),
                df.iloc[:sp_tr]["target"].to_numpy(dtype=int),
                df.iloc[sp_te:][cols].to_numpy(dtype=float),
                cols,
                train_fs_k=cfg["fs_k"],
                calibrate_val=cfg["cal"],
            )
            acc_tk = float(accuracy_score(df.iloc[sp_te:]["target"].to_numpy(dtype=int), preds))
            ps_accs.append(acc_tk)
            if tk not in ("MBB", "TCB", "GAS"):
                ps_no3.append(acc_tk)
        prod_scope_summary[tname] = {
            "mean_accuracy": round(float(np.mean(ps_accs)), 4),
            "no_mbb_tcb_gas_mean_acc": round(float(np.mean(ps_no3)), 4),
        }

    # Check selection criteria
    prod_exact = round(float(np.mean([v["prod_acc"] for v in prod_meta.values()])), 4)
    base_wf = wf_summary["A_E1_baseline"]
    go_tracks = []
    for tname, m in wf_summary.items():
        if tname == "A_E1_baseline":
            continue
        beats_a = m["accuracy"] > base_wf["accuracy"]
        beats_no3 = m["no_mbb_tcb_gas_acc"] > base_wf["no_mbb_tcb_gas_acc"]
        folds_ok = sum(1 for a, b in zip(m["fold_accuracies"], base_wf["fold_accuracies"]) if a >= b) >= 3
        beats_prod = prod_scope_summary[tname]["mean_accuracy"] > prod_exact
        if beats_a and beats_no3 and folds_ok and beats_prod and pit_violations == 0:
            go_tracks.append(tname)

    sha_after = snapshot_production_sha256()
    sha_mismatches = sum(1 for k, v in sha_before.items() if sha_after.get(k) != v)

    # Save required outputs
    with (output_dir / "candidate_metrics_by_fold.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fold_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(fold_csv_rows)
    with (output_dir / "candidate_metrics_by_ticker.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ticker_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(ticker_csv_rows)
    (output_dir / "feature_selection_report.json").write_text(json.dumps(fs_report, indent=2, ensure_ascii=False), encoding="utf-8")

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
        "decision": "GO_CANDIDATE_FOR_APPROVAL" if go_tracks else "NO-GO",
        "go_tracks": go_tracks,
        "production_20d_e1_exact_acc": prod_exact,
        "walk_forward_ablation": wf_summary,
        "production_scope_comparison": prod_scope_summary,
        "manifest": manifest,
    }
    (output_dir / "integration_ablation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
