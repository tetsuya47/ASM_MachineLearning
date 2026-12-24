"""Phase 2 Controlled Walk-Forward Ablation & Feature Importance Analysis.

Strictly isolated in Research/Candidate space; never touches Production artifacts.
All feature importance and imputation are fit strictly on Train folds only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from asm_ml.research_fundamental.features import (
    EVENT_FEATURE_NAMES,
    FUNDAMENTAL_FEATURE_NAMES,
    SELECTIVE_FUNDAMENTAL_5D,
    ResearchDatasetBuilder,
)
from asm_ml.research_fundamental.store import DEFAULT_RESEARCH_DB, RESEARCH_TICKERS


def _walk_forward_folds(unique_dates: list[str], n_folds: int = 4, purge_gap: int = 1) -> list[tuple[str, str, str]]:
    """Return (train_end_date, test_start_date, test_end_date) chronological purged splits."""
    n = len(unique_dates)
    test_len = max(40, int(n * 0.12))
    first_train_end_idx = n - n_folds * test_len - n_folds * purge_gap
    if first_train_end_idx < 120:
        first_train_end_idx = max(120, int(n * 0.5))
        test_len = max(30, (n - first_train_end_idx - n_folds * purge_gap) // n_folds)
    folds: list[tuple[str, str, str]] = []
    for k in range(n_folds):
        tr_end = first_train_end_idx + k * (test_len + purge_gap)
        te_start = tr_end + purge_gap
        te_end = min(n - 1, te_start + test_len - 1)
        if te_start >= n or te_end <= te_start:
            break
        folds.append((unique_dates[tr_end], unique_dates[te_start], unique_dates[te_end]))
    return folds


def _train_group_importance(
    panel: pd.DataFrame,
    tr_end: str,
    cols: list[str],
    mkt_cols: set[str],
    fund_cols: set[str],
    ev_cols: set[str],
) -> dict[str, Any]:
    """Compute Train-only ExtraTrees feature importance by feature and by group."""
    tr_mask = panel["trading_date"] <= tr_end
    x_tr = panel.loc[tr_mask, cols].to_numpy(dtype=float)
    y_tr = panel.loc[tr_mask, "target"].to_numpy(dtype=int)
    imp = SimpleImputer(strategy="median")
    x_imp = imp.fit_transform(x_tr)
    # SimpleImputer drops all-NaN columns; track kept columns
    kept_cols = [cols[i] for i in range(len(cols)) if not np.all(np.isnan(x_tr[:, i]))]
    et = ExtraTreesClassifier(n_estimators=120, max_depth=8, min_samples_leaf=20, random_state=42, n_jobs=-1)
    et.fit(x_imp, y_tr)
    importances = et.feature_importances_
    pairs = sorted(zip(kept_cols, importances), key=lambda z: z[1], reverse=True)
    grp = {"market": 0.0, "fundamental": 0.0, "event": 0.0}
    for name, val in pairs:
        if name in fund_cols:
            grp["fundamental"] += float(val)
        elif name in ev_cols:
            grp["event"] += float(val)
        else:
            grp["market"] += float(val)
    return {
        "group_share": {k: round(v, 4) for k, v in grp.items()},
        "top_15_features": [{"feature": k, "importance": round(float(v), 5)} for k, v in pairs[:15]],
        "top_fundamental_event": [
            {"feature": k, "importance": round(float(v), 5)}
            for k, v in pairs
            if (k in fund_cols or k in ev_cols)
        ][:12],
    }


def _eval_track(
    panel: pd.DataFrame,
    folds: list[tuple[str, str, str]],
    cols: list[str],
    *,
    balanced: bool = False,
) -> dict[str, Any]:
    y_all: list[int] = []
    p_all: list[int] = []
    tk_all: list[str] = []
    fold_accs: list[float] = []
    fold_bals: list[float] = []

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

        # Drop columns that are all-NaN in this Train fold to avoid warnings/mismatch
        valid_col_idx = [i for i in range(x_tr.shape[1]) if not np.all(np.isnan(x_tr[:, i]))]
        x_tr_v = x_tr[:, valid_col_idx]
        x_te_v = x_te[:, valid_col_idx]

        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=4,
                learning_rate=0.04,
                min_samples_leaf=30,
                l2_regularization=1.0,
                random_state=42,
            )),
        ])
        fit_kwargs = {}
        if balanced:
            fit_kwargs["clf__sample_weight"] = compute_sample_weight("balanced", y_tr)
        pipe.fit(x_tr_v, y_tr, **fit_kwargs)
        preds = pipe.predict(x_te_v)
        y_all.extend(y_te.tolist())
        p_all.extend(preds.tolist())
        tk_all.extend(tk_te)
        fold_accs.append(float(accuracy_score(y_te, preds)))
        fold_bals.append(float(balanced_accuracy_score(y_te, preds)))

    y_np = np.array(y_all)
    p_np = np.array(p_all)
    tk_np = np.array(tk_all)
    per_ticker: dict[str, dict[str, Any]] = {}
    for tk in sorted(set(tk_all)):
        m = tk_np == tk
        per_ticker[tk] = {
            "samples": int(m.sum()),
            "accuracy": round(float(accuracy_score(y_np[m], p_np[m])), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_np[m], p_np[m])), 4),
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
        "positive_true_rate": round(float(y_np.mean()), 4),
        "fold_accuracies": [round(a, 4) for a in fold_accs],
        "fold_balanced_accuracies": [round(b, 4) for b in fold_bals],
        "per_ticker": per_ticker,
    }


def run_phase2_optimization(
    *,
    research_db: Path = DEFAULT_RESEARCH_DB,
    output_dir: Path = Path("artifacts/research_fundamental"),
    tickers: tuple[str, ...] = RESEARCH_TICKERS,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    builder = ResearchDatasetBuilder(research_db=research_db)
    results: dict[str, Any] = {"phase": "PHASE_2_OPTIMIZATION", "horizons": {}}

    fund_set = set(FUNDAMENTAL_FEATURE_NAMES)
    ev_set = set(EVENT_FEATURE_NAMES)

    for hz, step in (("1d", 1), ("5d", 5), ("20d", 20)):
        panel = builder.build_panel(tickers=tickers, horizon_sessions=step)
        if panel.empty:
            continue
        all_cols = [c for c in panel.columns if c not in ("ticker", "trading_date", "target")]
        mkt_cols = [c for c in all_cols if c not in fund_set and c not in ev_set]
        mkt_set = set(mkt_cols)

        unique_dates = sorted(panel["trading_date"].unique().tolist())
        folds = _walk_forward_folds(unique_dates, n_folds=4, purge_gap=step)
        if not folds:
            continue

        # Train-only feature importance on last fold's train end
        imp_info = _train_group_importance(
            panel,
            folds[-1][0],
            mkt_cols + list(FUNDAMENTAL_FEATURE_NAMES) + list(EVENT_FEATURE_NAMES),
            mkt_set,
            fund_set,
            ev_set,
        )

        if hz == "1d":
            tracks_cfg = [
                ("market_only", mkt_cols, False),
                ("market_plus_fund_event_v2", mkt_cols + list(FUNDAMENTAL_FEATURE_NAMES) + list(EVENT_FEATURE_NAMES), False),
                ("market_plus_fund_event_v2_balanced", mkt_cols + list(FUNDAMENTAL_FEATURE_NAMES) + list(EVENT_FEATURE_NAMES), True),
            ]
        elif hz == "5d":
            tracks_cfg = [
                ("market_only", mkt_cols, False),
                ("market_plus_event_v2_sel_fund", mkt_cols + list(EVENT_FEATURE_NAMES) + list(SELECTIVE_FUNDAMENTAL_5D), False),
                ("market_plus_event_v2_sel_fund_balanced", mkt_cols + list(EVENT_FEATURE_NAMES) + list(SELECTIVE_FUNDAMENTAL_5D), True),
            ]
        else:
            tracks_cfg = [
                ("market_only", mkt_cols, False),
                ("market_plus_fund_v2_no_event", mkt_cols + list(FUNDAMENTAL_FEATURE_NAMES), False),
                ("market_plus_fund_v2_no_event_balanced", mkt_cols + list(FUNDAMENTAL_FEATURE_NAMES), True),
                ("market_plus_fund_event_v2", mkt_cols + list(FUNDAMENTAL_FEATURE_NAMES) + list(EVENT_FEATURE_NAMES), False),
            ]

        hz_out: dict[str, Any] = {
            "n_rows": int(len(panel)),
            "n_folds": len(folds),
            "folds": [{"train_end": a, "test_start": b, "test_end": c} for a, b, c in folds],
            "train_feature_importance": imp_info,
            "tracks": {},
        }
        for track_name, cols, bal in tracks_cfg:
            hz_out["tracks"][track_name] = _eval_track(panel, folds, cols, balanced=bal)
        results["horizons"][hz] = hz_out

    (output_dir / "phase2_optimization_report.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return results
