"""Leakage-safe real-data training, evaluation, and JSON artifact inference for DNSE OHLCV.

Implements the exact models and conventions documented in:
- ``docs/ASM_REQUIREMENTS.md`` (binary next-session target, 10 target stocks, 6 indices,
  4 required ASM Base Models: Logistic Regression, KNN, Decision Tree, Random Forest)
- ``docs/PHASE_3_REPORT.md`` (causal technical features, supplemental Gradient Boosting,
  chronological split with purge gap, Train-only median imputation and scaling)
- ``docs/PHASE_4_REPORT.md`` (safe fixed-type JSON pipeline codec via
  ``asm_ml.registry._daily_artifact_codec`` with SHA-256 verification; zero pickle/joblib)

Reads ONLY from ``data/dnse/`` SQLite stores and NEVER touches ``data/processed/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from math import isfinite
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
from scipy.optimize import minimize
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from asm_ml.core.errors import ContractError
from asm_ml.data.realtime.universe import (
    load_market_index_symbols,
    load_target_stock_symbols,
)
from asm_ml.features.daily import FeatureConfig, _base_names, _series
from asm_ml.forecasting.evaluation import evaluate_binary
from asm_ml.forecasting.training import (
    GradientBoostingConfig,
    ModelKind,
    SupplementalModelKind,
    TrainingConfig,
)
from asm_ml.registry._daily_artifact_codec import (
    decode_pipeline,
    encode_pipeline,
    validate_pipeline,
)


_ICT = timezone(timedelta(hours=7))
FEATURE_VERSION = "daily-stationary-v4+market-context-v1"
ARTIFACT_SCHEMA_VERSION = "1.0.0"
MODEL_VERSION = "4.4.0"
DECISION_THRESHOLD = 0.50
SUPPORTED_HORIZONS: dict[int, tuple[str, str]] = {
    1: ("1d", "Phiên giao dịch kế tiếp (Chuẩn ASM)"),
    5: ("5d", "1 tuần · 5 phiên giao dịch (Mở rộng nghiên cứu)"),
    20: ("20d", "1 tháng · 20 phiên giao dịch (Mở rộng nghiên cứu)"),
}
THRESHOLD_CANDIDATES: tuple[float, ...] = (0.42, 0.45, 0.48, 0.50, 0.52, 0.55)
SELECTIVE_MARGIN_CANDIDATES: tuple[float, ...] = (0.04, 0.06, 0.08, 0.10, 0.12)
CONSENSUS_AGREEMENT_CANDIDATES: tuple[int, ...] = (0, 4, 5)
DEFAULT_SELECTIVE_MARGIN = 0.08
SELECTION_CRITERION_ID = "walk_forward_and_validation_balanced_accuracy_roc_auc_macro_f1"
SELECTION_CRITERION_LABEL = (
    "Kết hợp Walk-Forward (4 cửa sổ mở rộng) & Validation Balanced Accuracy "
    "(tie-break ROC-AUC, Macro-F1) — tuyệt đối không dùng tập Test để chọn mô hình, tham số hoặc threshold"
)
PROVENANCE_LIMITATIONS = (
    "Local SQLite data/dnse/ được thu thập qua route Entrade chart API "
    "(không phải DNSE OpenAPI GET /price/ohlc); trạng thái Data Readiness = NOT_READY, "
    "Provider Permission = NEEDS_PROVIDER_CONFIRMATION, Runtime Gate = BLOCKED, "
    "real_readiness_eligible = False. Checksum artifact chỉ xác thực tính toàn vẹn tệp, "
    "không cấu thành giấy phép dữ liệu hay phê duyệt production."
)

_STATIONARY_STOCK_FEATURES: tuple[str, ...] = (
    "return_1",
    "return_2",
    "return_3",
    "return_5",
    "return_10",
    "return_20",
    "return_lag_1",
    "return_lag_2",
    "rel_sma_5",
    "rel_sma_20",
    "sma_5_20_cross",
    "rel_ema_12_26",
    "rsi_14_norm",
    "macd_rel",
    "macd_hist_rel",
    "bb_pos_20",
    "bb_width_20",
    "volatility_5",
    "volatility_20",
    "z_return_1",
    "z_return_5",
    "volume_ratio_20",
    "volume_change_1",
    "candle_body",
    "candle_gap",
    "candle_range",
    "candle_close_pos",
    "price_pos_60",
    "weekday_norm",
    "rel_strength_vnindex_1",
    "rel_strength_vnindex_5",
    "rel_strength_universe_1",
    "rel_strength_universe_5",
)

OOF_STACKING_NAME = "OOF Stacking (Meta-Model)"
OOF_STACKING_ID = "asm_daily_oof_stacking"

# Exact 5 models from docs/ASM_REQUIREMENTS.md, PHASE_3_REPORT.md, PHASE_4_REPORT.md
MODEL_SPECS: tuple[tuple[str, str, ModelKind | SupplementalModelKind, str], ...] = (
    ("Logistic Regression", "asm_daily_logistic_regression", ModelKind.LOGISTIC_REGRESSION, "ASM Core"),
    ("K-Nearest Neighbors (KNN)", "asm_daily_knn", ModelKind.KNN, "ASM Core"),
    ("Decision Tree", "asm_daily_decision_tree", ModelKind.DECISION_TREE, "ASM Core"),
    ("Random Forest", "asm_daily_random_forest", ModelKind.RANDOM_FOREST, "ASM Core"),
    ("Gradient Boosting", "asm_daily_gradient_boosting", SupplementalModelKind.GRADIENT_BOOSTING, "Phase 3/4 Supplemental"),
)

DISPLAY_BY_ID: dict[str, str] = {model_id: label for label, model_id, _, _ in MODEL_SPECS}
SPEC_BY_LABEL: dict[str, tuple[str, str, ModelKind | SupplementalModelKind, str]] = {
    spec[0]: spec for spec in MODEL_SPECS
}


def _guard_not_processed(path: Path, field_name: str) -> Path:
    resolved = path.resolve()
    parts = [p.lower() for p in resolved.parts]
    for i in range(len(parts) - 1):
        if parts[i] == "data" and parts[i + 1] == "processed":
            raise ContractError(
                "TEST_FIREWALL_VIOLATION",
                "Real DNSE training and artifacts must never access data/processed/.",
                field=field_name,
            )
    return resolved


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def feature_schema_names(
    index_symbols: tuple[str, ...],
    feature_config: FeatureConfig = FeatureConfig(),
) -> tuple[str, ...]:
    _ = feature_config
    context: list[str] = []
    for idx in index_symbols:
        prefix = f"ctx_{idx.lower()}"
        context.append(f"{prefix}_return_1")
        context.append(f"{prefix}_return_5")
        context.append(f"{prefix}_volatility_20")
    return _STATIONARY_STOCK_FEATURES + tuple(context)


def compute_schema_digest(feature_names: tuple[str, ...]) -> str:
    return _sha256_bytes(
        _canonical_json_bytes(
            {
                "feature_version": FEATURE_VERSION,
                "feature_names": list(feature_names),
            }
        )
    )


def _read_ohlcv_series(db_path: Path, symbol: str) -> list[dict[str, Any]]:
    if not db_path.exists():
        raise ContractError("DNSE_STORE_MISSING", f"Missing DNSE SQLite store: {db_path}")
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        rows = conn.execute(
            """
            SELECT trading_date, open, high, low, close, volume
            FROM daily_ohlcv
            WHERE symbol = ?
            ORDER BY trading_date ASC
            """,
            (symbol,),
        ).fetchall()
    return [
        {
            "trading_date": str(r[0]),
            "open": float(r[1]),
            "high": float(r[2]),
            "low": float(r[3]),
            "close": float(r[4]),
            "volume": float(r[5]),
        }
        for r in rows
    ]


def build_index_context_lookup(
    indices_db: Path,
    index_symbols: tuple[str, ...],
    feature_config: FeatureConfig = FeatureConfig(),
) -> dict[str, dict[str, tuple[float | None, float | None, float | None]]]:
    """Build strictly causal per-index (return_1, return_5, volatility_20) keyed by trading_date."""
    lookup: dict[str, dict[str, tuple[float | None, float | None, float | None]]] = {}
    for idx in index_symbols:
        rows = _read_ohlcv_series(indices_db, idx)
        if not rows:
            lookup[idx] = {}
            continue
        closes = [r["close"] for r in rows]
        volumes = [r["volume"] for r in rows]
        cols = _series(closes, volumes, feature_config)
        ret1 = cols["return_1"]
        vol20 = cols[f"volatility_{feature_config.volatility_window}"]
        lookup[idx] = {
            row["trading_date"]: (
                ret1[i],
                (closes[i] / closes[i - 5] - 1.0) if (i >= 5 and closes[i - 5] > 0) else None,
                vol20[i],
            )
            for i, row in enumerate(rows)
        }
    return lookup


def build_universe_peer_lookup(
    stocks_db: Path,
    stock_symbols: tuple[str, ...],
) -> dict[str, tuple[float, float]]:
    """Build strictly causal same-day equal-weight universe (ret1, ret5) lookup."""
    ret1_by_date: dict[str, list[float]] = {}
    ret5_by_date: dict[str, list[float]] = {}
    for sym in stock_symbols:
        rows = _read_ohlcv_series(stocks_db, sym)
        closes = [r["close"] for r in rows]
        for i, r in enumerate(rows):
            d_str = r["trading_date"]
            if i >= 1 and closes[i - 1] > 0:
                ret1_by_date.setdefault(d_str, []).append(closes[i] / closes[i - 1] - 1.0)
            if i >= 5 and closes[i - 5] > 0:
                ret5_by_date.setdefault(d_str, []).append(closes[i] / closes[i - 5] - 1.0)
    all_dates = set(ret1_by_date) | set(ret5_by_date)
    return {
        d_str: (
            float(np.mean(ret1_by_date[d_str])) if d_str in ret1_by_date else 0.0,
            float(np.mean(ret5_by_date[d_str])) if d_str in ret5_by_date else 0.0,
        )
        for d_str in all_dates
    }


def build_causal_feature_matrix(
    stock_rows: list[dict[str, Any]],
    index_symbols: tuple[str, ...],
    index_lookup: dict[str, dict[str, tuple[float | None, float | None, float | None]]],
    feature_config: FeatureConfig = FeatureConfig(),
    peer_lookup: dict[str, tuple[float, float]] | None = None,
) -> tuple[tuple[str, ...], list[str], np.ndarray]:
    """Compute strictly causal, scale-invariant feature rows (zero future lookahead)."""
    opens = [float(r["open"]) for r in stock_rows]
    highs = [float(r["high"]) for r in stock_rows]
    lows = [float(r["low"]) for r in stock_rows]
    closes = [float(r["close"]) for r in stock_rows]
    volumes = [float(r["volume"]) for r in stock_rows]
    dates = [str(r["trading_date"]) for r in stock_rows]
    base_cols = _series(closes, volumes, feature_config)
    all_names = feature_schema_names(index_symbols, feature_config)

    n = len(stock_rows)
    n_stock = len(_STATIONARY_STOCK_FEATURES)
    matrix = np.full((n, len(all_names)), np.nan, dtype=np.float64)
    vn_map = index_lookup.get("VNINDEX", {})

    for i in range(n):
        c = closes[i]
        o = opens[i]
        h = highs[i]
        lo = lows[i]
        sma5 = base_cols["sma_5"][i]
        sma20 = base_cols["sma_20"][i]
        ema12 = base_cols["ema_12"][i]
        ema26 = base_cols["ema_26"][i]
        bu = base_cols["bollinger_upper_20"][i]
        bl = base_cols["bollinger_lower_20"][i]
        bm = base_cols["bollinger_middle_20"][i]

        r1 = base_cols["return_1"][i]
        r2 = (c / closes[i - 2] - 1.0) if (i >= 2 and closes[i - 2] > 0) else None
        r3 = (c / closes[i - 3] - 1.0) if (i >= 3 and closes[i - 3] > 0) else None
        r5 = (c / closes[i - 5] - 1.0) if (i >= 5 and closes[i - 5] > 0) else None
        r10 = (c / closes[i - 10] - 1.0) if (i >= 10 and closes[i - 10] > 0) else None
        r20 = (c / closes[i - 20] - 1.0) if (i >= 20 and closes[i - 20] > 0) else None
        rlag1 = base_cols["return_lag_1"][i]
        rlag2 = (closes[i - 2] / closes[i - 3] - 1.0) if (i >= 3 and closes[i - 3] > 0) else None
        rsma5 = (c / sma5 - 1.0) if (sma5 is not None and sma5 > 0) else None
        rsma20 = (c / sma20 - 1.0) if (sma20 is not None and sma20 > 0) else None
        sma_cross = (sma5 / sma20 - 1.0) if (sma5 is not None and sma20 is not None and sma20 > 0) else None
        rema = (ema12 / ema26 - 1.0) if (ema12 is not None and ema26 is not None and ema26 > 0) else None
        rsi = (base_cols["rsi_14"][i] / 100.0) if base_cols["rsi_14"][i] is not None else None
        macd_val = base_cols["macd_12_26"][i]
        macdh_val = base_cols["macd_histogram_12_26_9"][i]
        macd_rel = (macd_val / c) if (macd_val is not None and c > 0) else None
        macdh_rel = (macdh_val / c) if (macdh_val is not None and c > 0) else None
        bb_pos = ((c - bl) / (bu - bl)) if (bu is not None and bl is not None and bu > bl) else None
        bb_wid = ((bu - bl) / bm) if (bu is not None and bl is not None and bm is not None and bm > 0) else None
        vol5 = (
            float(np.std([closes[j] / closes[j - 1] - 1.0 for j in range(i - 4, i + 1)]))
            if i >= 5
            else None
        )
        vol20 = base_cols["volatility_20"][i]
        z_ret1 = (r1 / vol20) if (r1 is not None and vol20 is not None and vol20 > 0) else None
        z_ret5 = (r5 / (vol20 * np.sqrt(5.0))) if (r5 is not None and vol20 is not None and vol20 > 0) else None
        v_mean20 = float(np.mean(volumes[i - 19 : i + 1])) if i >= 19 else None
        v_ratio = (volumes[i] / v_mean20) if (v_mean20 is not None and v_mean20 > 0) else None
        v_chg = base_cols["volume_change_1"][i]
        body = ((c - o) / o) if o > 0 else None
        gap = ((o - closes[i - 1]) / closes[i - 1]) if (i >= 1 and closes[i - 1] > 0) else None
        hl_rng = ((h - lo) / c) if c > 0 else None
        cl_pos = ((c - lo) / (h - lo)) if h > lo else 0.5
        if i >= 59:
            hi60 = float(max(highs[i - 59 : i + 1]))
            lo60 = float(min(lows[i - 59 : i + 1]))
            pos60 = ((c - lo60) / (hi60 - lo60)) if hi60 > lo60 else 0.5
        else:
            pos60 = None
        wd = date.fromisoformat(dates[i]).weekday() / 4.0
        vn_tuple = vn_map.get(dates[i])
        rel_vn1 = (r1 - vn_tuple[0]) if (r1 is not None and vn_tuple is not None and vn_tuple[0] is not None) else None
        rel_vn5 = (r5 - vn_tuple[1]) if (r5 is not None and vn_tuple is not None and vn_tuple[1] is not None) else None
        p_tuple = peer_lookup.get(dates[i]) if peer_lookup is not None else None
        rel_u1 = (r1 - p_tuple[0]) if (r1 is not None and p_tuple is not None) else None
        rel_u5 = (r5 - p_tuple[1]) if (r5 is not None and p_tuple is not None) else None

        stock_vals = (
            r1, r2, r3, r5, r10, r20, rlag1, rlag2,
            rsma5, rsma20, sma_cross, rema, rsi, macd_rel, macdh_rel,
            bb_pos, bb_wid, vol5, vol20, z_ret1, z_ret5, v_ratio, v_chg,
            body, gap, hl_rng, cl_pos, pos60, wd, rel_vn1, rel_vn5,
            rel_u1, rel_u5,
        )
        for col_idx, val in enumerate(stock_vals):
            if val is not None and isfinite(val):
                matrix[i, col_idx] = float(val)

        for idx_pos, idx_sym in enumerate(index_symbols):
            pair = index_lookup.get(idx_sym, {}).get(dates[i])
            if pair is not None:
                c_base = n_stock + idx_pos * 3
                for sub_i, val in enumerate(pair):
                    if val is not None and isfinite(val):
                        matrix[i, c_base + sub_i] = float(val)
    return all_names, dates, matrix


def _build_estimator_pipeline(
    model_kind: ModelKind | SupplementalModelKind,
    training_config: TrainingConfig,
    gb_config: GradientBoostingConfig,
) -> Pipeline:
    if model_kind is ModelKind.LOGISTIC_REGRESSION:
        est = LogisticRegression(
            solver="liblinear",
            random_state=training_config.seed,
            max_iter=training_config.logistic_max_iter,
        )
    elif model_kind is ModelKind.KNN:
        est = KNeighborsClassifier(n_neighbors=training_config.knn_neighbors, n_jobs=1)
    elif model_kind is ModelKind.DECISION_TREE:
        est = DecisionTreeClassifier(
            max_depth=training_config.tree_max_depth,
            random_state=training_config.seed,
        )
    elif model_kind is ModelKind.RANDOM_FOREST:
        est = RandomForestClassifier(
            n_estimators=training_config.forest_estimators,
            max_depth=training_config.tree_max_depth,
            random_state=training_config.seed,
            n_jobs=1,
        )
    elif model_kind is SupplementalModelKind.GRADIENT_BOOSTING:
        est = GradientBoostingClassifier(
            loss="log_loss",
            n_estimators=gb_config.n_estimators,
            max_depth=gb_config.max_depth,
            learning_rate=gb_config.learning_rate,
            min_samples_leaf=gb_config.min_samples_leaf,
            random_state=gb_config.seed,
            n_iter_no_change=None,
            subsample=1.0,
        )
    else:
        raise ContractError("UNSUPPORTED_MODEL_KIND", f"Unsupported model kind: {model_kind}")
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", est),
        ]
    )


def _positive_probabilities(pipeline: Pipeline, x_mat: np.ndarray) -> np.ndarray:
    probs = pipeline.predict_proba(x_mat)
    classes = [int(c) for c in pipeline.classes_]
    if 1 not in classes:
        return np.zeros(len(x_mat), dtype=np.float64)
    pos_idx = classes.index(1)
    return np.clip(probs[:, pos_idx].astype(np.float64), 0.0, 1.0)


def _evaluate_predictions(
    y_true: np.ndarray,
    prob_up: np.ndarray,
    *,
    threshold: float = DECISION_THRESHOLD,
    majority_class: int | None = None,
) -> dict[str, Any]:
    y_list = [int(v) for v in y_true]
    p_arr = np.clip(np.asarray(prob_up, dtype=np.float64), 0.0, 1.0)
    p_list = [float(v) for v in p_arr]
    bm = evaluate_binary(y_list, p_list, threshold=float(threshold))

    tn, fp = bm.confusion_matrix[0]
    fn, tp = bm.confusion_matrix[1]
    n_total = bm.sample_count
    support_0 = tn + fp
    support_1 = fn + tp

    prec_0 = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec_0 = tn / support_0 if support_0 > 0 else 0.0
    f1_0 = (2.0 * prec_0 * rec_0 / (prec_0 + rec_0)) if (prec_0 + rec_0) > 0 else 0.0

    prec_1 = float(bm.precision or 0.0)
    rec_1 = float(bm.recall or 0.0)
    f1_1 = float(bm.f1 or 0.0)

    has_both = support_0 > 0 and support_1 > 0
    macro_f1 = 0.5 * (f1_0 + f1_1) if has_both else (f1_1 if support_1 > 0 else f1_0)

    eps = 1e-15
    p_clip = np.clip(p_arr, eps, 1.0 - eps)
    y_arr = np.asarray(y_list, dtype=np.float64)
    log_loss_val = float(-np.mean(y_arr * np.log(p_clip) + (1.0 - y_arr) * np.log(1.0 - p_clip)))

    maj_acc: float | None = None
    if majority_class is not None and n_total > 0:
        maj_acc = round(float((support_1 if majority_class == 1 else support_0) / n_total), 4)

    roc_data: dict[str, Any] | None = None
    auc_val = round(float(bm.roc_auc), 4) if bm.roc_auc is not None else None
    if has_both:
        fpr, tpr, _ = roc_curve(y_true, p_arr)
        step = max(1, len(fpr) // 60)
        indices = sorted(set(list(range(0, len(fpr), step)) + [len(fpr) - 1]))
        roc_data = {
            "fpr": [round(float(fpr[i]), 4) for i in indices],
            "tpr": [round(float(tpr[i]), 4) for i in indices],
            "auc": auc_val,
            "roc_auc": auc_val,
        }

    return {
        "sample_count": n_total,
        "coverage": 1.0,
        "threshold": round(float(threshold), 4),
        "class_distribution": {
            "0": support_0,
            "1": support_1,
            "positive_rate": round(float(support_1 / n_total), 4) if n_total else 0.0,
        },
        "majority_class_from_train": majority_class,
        "majority_baseline_accuracy": maj_acc,
        "accuracy": round(float(bm.accuracy), 4),
        "balanced_accuracy": round(float(bm.balanced_accuracy), 4) if bm.balanced_accuracy is not None else None,
        "macro_f1": round(float(macro_f1), 4),
        "precision": round(prec_1, 4),
        "recall": round(rec_1, 4),
        "f1_score": round(f1_1, 4),
        "class_0_metrics": {
            "precision": round(prec_0, 4),
            "recall": round(rec_0, 4),
            "f1_score": round(f1_0, 4),
            "support": support_0,
        },
        "class_1_metrics": {
            "precision": round(prec_1, 4),
            "recall": round(rec_1, 4),
            "f1_score": round(f1_1, 4),
            "support": support_1,
        },
        "roc_auc": auc_val,
        "pr_auc": round(float(bm.pr_auc), 4) if bm.pr_auc is not None else None,
        "log_loss": round(log_loss_val, 4),
        "brier_score": round(float(bm.brier_score), 4),
        "expected_calibration_error": round(float(bm.expected_calibration_error), 4)
        if bm.expected_calibration_error is not None
        else None,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "roc_curve": roc_data,
    }


def _selection_score_key(metrics: dict[str, Any]) -> tuple[float, float, float]:
    """Unified selection criterion used across tuning, model selection, and reporting."""
    val_bal = float(metrics.get("balanced_accuracy") or 0.0)
    val_auc = float(metrics.get("roc_auc") or 0.0)
    val_mf1 = float(metrics.get("macro_f1") or 0.0)
    wf_bal = metrics.get("wf_balanced_accuracy")
    wf_auc = metrics.get("wf_roc_auc")
    comb_bal = 0.5 * float(wf_bal) + 0.5 * val_bal if wf_bal is not None else val_bal
    comb_auc = 0.5 * float(wf_auc) + 0.5 * val_auc if wf_auc is not None else val_auc
    return (round(comb_bal, 6), round(comb_auc, 6), round(val_mf1, 6))


def _select_threshold_on_val(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    *,
    majority_class: int | None = None,
) -> tuple[float, dict[str, Any]]:
    """Select decision threshold strictly on Validation without collapsing either class."""
    best_thr = DECISION_THRESHOLD
    best_ev = _evaluate_predictions(y_val, val_probs, threshold=DECISION_THRESHOLD, majority_class=majority_class)
    best_key = _selection_score_key(best_ev)
    for thr in THRESHOLD_CANDIDATES:
        ev = _evaluate_predictions(y_val, val_probs, threshold=thr, majority_class=majority_class)
        rec0 = float(ev["class_0_metrics"]["recall"])
        rec1 = float(ev["class_1_metrics"]["recall"])
        if rec0 < 0.10 or rec1 < 0.10:
            continue
        key = _selection_score_key(ev)
        if key > best_key:
            best_key = key
            best_thr = thr
            best_ev = ev
    return best_thr, best_ev


def _fit_nonneg_meta_logistic(
    oof_x: np.ndarray,
    oof_y: np.ndarray,
    *,
    l2_reg: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Fit non-negative L2-regularized meta-logistic weights (w_i >= 0) on OOF probabilities.

    Prevents collinearity sign-flipping and uses OOF ROC-AUC-informed positive priors
    so weak base models (OOF AUC <= 0.50) are shrunk toward zero and the intercept stays
    well-calibrated to the OOF base rate (no all-0 / all-1 threshold collapse).
    """
    x = np.clip(np.asarray(oof_x, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    y = np.asarray(oof_y, dtype=np.float64)
    n_samples, n_features = x.shape

    # Compute OOF ROC-AUC per base model to inform non-negative prior
    aucs = np.full(n_features, 0.5, dtype=np.float64)
    if len(np.unique(y)) >= 2:
        for j in range(n_features):
            try:
                a = float(roc_auc_score(y, x[:, j]))
                if np.isfinite(a):
                    aucs[j] = a
            except Exception:
                pass
    excess = np.maximum(0.0, aucs - 0.495)
    if float(np.sum(excess)) <= 1e-6:
        excess = np.ones(n_features, dtype=np.float64)
    prior_w = (excess / float(np.sum(excess))) * 4.0

    y_bar = float(np.clip(np.mean(y), 0.05, 0.95))
    logit_y = float(np.log(y_bar / (1.0 - y_bar)))
    x_mean = np.mean(x, axis=0)
    b0 = float(np.clip(logit_y - float(np.dot(x_mean, prior_w)), -5.5, 5.5))
    x0 = np.concatenate([prior_w, np.array([b0], dtype=np.float64)])
    bounds = [(0.0, 6.0)] * n_features + [(-6.0, 6.0)]

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:n_features]
        b = params[n_features]
        z = np.clip(x @ w + b, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-12
        nll = -float(np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)))
        pen = 0.5 * (l2_reg / max(n_samples, 1)) * float(np.sum((w - prior_w) ** 2))
        diff = (p - y) / max(n_samples, 1)
        grad_w = x.T @ diff + (l2_reg / max(n_samples, 1)) * (w - prior_w)
        grad_b = float(np.sum(diff))
        return nll + pen, np.concatenate([grad_w, np.array([grad_b], dtype=np.float64)])

    res = minimize(_loss_and_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds)
    params = res.x if np.all(np.isfinite(res.x)) else x0
    w = np.maximum(0.0, params[:n_features])
    if float(np.sum(w)) <= 1e-6:
        w = prior_w.copy()
        b = b0
    else:
        b = float(params[n_features])
    return w, b


def _predict_meta_probs(base_probs: np.ndarray, coef: np.ndarray, intercept: float) -> np.ndarray:
    z = np.clip(np.asarray(base_probs, dtype=np.float64) @ np.asarray(coef, dtype=np.float64) + float(intercept), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _evaluate_selective_predictions(
    y_true: np.ndarray,
    prob_up: np.ndarray,
    *,
    margin: float = DEFAULT_SELECTIVE_MARGIN,
    base_probs_matrix: np.ndarray | None = None,
    min_base_agreement: int = 0,
) -> dict[str, Any]:
    """Evaluate selective high-confidence signals (|p_up - 0.5| >= margin & optional consensus); abstain otherwise."""
    p_arr = np.clip(np.asarray(prob_up, dtype=np.float64), 0.0, 1.0)
    y_arr = np.asarray(y_true, dtype=np.int64)
    total = int(len(y_arr))
    upper = round(0.5 + float(margin), 4)
    lower = round(0.5 - float(margin), 4)
    mask = (p_arr >= upper) | (p_arr <= lower)
    if base_probs_matrix is not None and min_base_agreement > 0:
        bp = np.asarray(base_probs_matrix, dtype=np.float64)
        n_base = bp.shape[1]
        votes_up = np.sum(bp >= 0.5, axis=1)
        votes_down = n_base - votes_up
        pred_up = p_arr >= 0.5
        agree = np.where(pred_up, votes_up, votes_down)
        mask = mask & (agree >= int(min_base_agreement))
    covered = int(np.sum(mask))
    cov = round(float(covered / total), 4) if total > 0 else 0.0
    if covered == 0:
        return {
            "confidence_margin": round(float(margin), 4),
            "lower_threshold": lower,
            "upper_threshold": upper,
            "min_base_agreement": int(min_base_agreement),
            "covered_count": 0,
            "total_count": total,
            "coverage": 0.0,
            "accuracy": None,
            "balanced_accuracy": None,
            "predicted_up_rate": None,
        }
    y_cov = y_arr[mask]
    p_cov = p_arr[mask]
    y_pred = (p_cov >= 0.5).astype(np.int64)
    acc = round(float(np.mean(y_pred == y_cov)), 4)
    pred_up_rate = round(float(np.mean(y_pred == 1)), 4)
    pos_mask = y_cov == 1
    neg_mask = y_cov == 0
    bal_acc: float | None = None
    if int(np.sum(pos_mask)) > 0 and int(np.sum(neg_mask)) > 0:
        r1 = float(np.mean(y_pred[pos_mask] == 1))
        r0 = float(np.mean(y_pred[neg_mask] == 0))
        bal_acc = round(0.5 * (r0 + r1), 4)
    return {
        "confidence_margin": round(float(margin), 4),
        "lower_threshold": lower,
        "upper_threshold": upper,
        "min_base_agreement": int(min_base_agreement),
        "covered_count": covered,
        "total_count": total,
        "coverage": cov,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "predicted_up_rate": pred_up_rate,
    }


def _select_confidence_margin_on_val(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    *,
    min_coverage: float = 0.10,
    min_samples: int = 10,
) -> tuple[float, dict[str, Any]]:
    """Select selective-prediction confidence margin STRICTLY on Validation (never Test)."""
    best_margin = DEFAULT_SELECTIVE_MARGIN
    best_eval = _evaluate_selective_predictions(y_val, val_probs, margin=DEFAULT_SELECTIVE_MARGIN)
    best_key: tuple[float, float] = (-1.0, -1.0)
    for m in SELECTIVE_MARGIN_CANDIDATES:
        ev = _evaluate_selective_predictions(y_val, val_probs, margin=m)
        if ev["covered_count"] < min_samples or ev["coverage"] < min_coverage or ev["accuracy"] is None:
            continue
        key = (float(ev["accuracy"]), float(ev["coverage"]))
        if key > best_key:
            best_key = key
            best_margin = m
            best_eval = ev
    return best_margin, best_eval


def _select_consensus_selective_on_val(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    val_base_probs: np.ndarray,
    *,
    min_coverage: float = 0.10,
    min_samples: int = 10,
) -> tuple[float, int, dict[str, Any]]:
    """Select (confidence_margin, min_base_agreement) STRICTLY on Validation (never Test)."""
    best_margin = DEFAULT_SELECTIVE_MARGIN
    best_agree = 0
    best_eval = _evaluate_selective_predictions(
        y_val, val_probs, margin=DEFAULT_SELECTIVE_MARGIN, base_probs_matrix=val_base_probs, min_base_agreement=0
    )
    best_key: tuple[float, float] = (-1.0, -1.0)
    n_base = int(val_base_probs.shape[1]) if val_base_probs.ndim == 2 else 0
    agree_opts = tuple(a for a in CONSENSUS_AGREEMENT_CANDIDATES if a <= n_base)
    for min_ag in agree_opts:
        for m in SELECTIVE_MARGIN_CANDIDATES:
            ev = _evaluate_selective_predictions(
                y_val, val_probs, margin=m, base_probs_matrix=val_base_probs, min_base_agreement=min_ag
            )
            if ev["covered_count"] < min_samples or ev["coverage"] < min_coverage or ev["accuracy"] is None:
                continue
            key = (float(ev["accuracy"]), float(ev["coverage"]))
            if key > best_key:
                best_key = key
                best_margin = m
                best_agree = min_ag
                best_eval = ev
    return best_margin, best_agree, best_eval


def _candidate_configs_for_kind(
    model_kind: ModelKind | SupplementalModelKind,
    base_training: TrainingConfig,
    base_gb: GradientBoostingConfig,
) -> list[tuple[TrainingConfig, GradientBoostingConfig]]:
    if model_kind is ModelKind.LOGISTIC_REGRESSION:
        return [(base_training, base_gb)]
    if model_kind is ModelKind.KNN:
        return [
            (TrainingConfig(seed=base_training.seed, knn_neighbors=k), base_gb)
            for k in (15, 21, 31)
        ]
    if model_kind is ModelKind.DECISION_TREE:
        return [
            (TrainingConfig(seed=base_training.seed, tree_max_depth=d), base_gb)
            for d in (2, 3, 4, 5)
        ]
    if model_kind is ModelKind.RANDOM_FOREST:
        return [
            (TrainingConfig(seed=base_training.seed, forest_estimators=est, tree_max_depth=d), base_gb)
            for est, d in ((128, 3), (128, 4), (200, 5), (200, 6))
        ]
    if model_kind is SupplementalModelKind.GRADIENT_BOOSTING:
        return [
            (
                base_training,
                GradientBoostingConfig(
                    seed=base_gb.seed,
                    n_estimators=est,
                    max_depth=d,
                    learning_rate=lr,
                    min_samples_leaf=msl,
                ),
            )
            for est, d, lr, msl in (
                (64, 2, 0.05, 15),
                (64, 3, 0.05, 15),
                (96, 3, 0.03, 15),
                (128, 3, 0.03, 20),
            )
        ]
    return [(base_training, base_gb)]


@dataclass(frozen=True, slots=True)
class RealTrainingSummary:
    trained_at: str
    artifacts_dir: str
    tickers_trained: tuple[str, ...]
    model_count: int
    total_artifacts: int
    per_ticker_best: dict[str, dict[str, Any]]


def train_and_save_dnse_models(
    *,
    data_dir: str | Path,
    config_dir: str | Path,
    artifacts_dir: str | Path,
    training_config: TrainingConfig = TrainingConfig(),
    gb_config: GradientBoostingConfig = GradientBoostingConfig(),
    feature_config: FeatureConfig = FeatureConfig(),
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    horizon_sessions: int = 1,
) -> RealTrainingSummary:
    """Train ASM models on DNSE data with strict common-date temporal splits and exact purge gap."""
    if horizon_sessions not in SUPPORTED_HORIZONS:
        raise ContractError(
            "UNSUPPORTED_HORIZON",
            f"Horizon {horizon_sessions} is unsupported; choose one of {sorted(SUPPORTED_HORIZONS)}.",
        )
    horizon_code, horizon_label = SUPPORTED_HORIZONS[horizon_sessions]
    purge_gap = int(horizon_sessions)
    data_root = _guard_not_processed(Path(data_dir), "data_dir")
    out_root = _guard_not_processed(Path(artifacts_dir), "artifacts_dir")
    cfg_root = Path(config_dir).resolve()

    stocks_db = data_root / "market_data.sqlite"
    indices_db = data_root / "indices" / "market_data.sqlite"
    stock_symbols = load_target_stock_symbols(cfg_root)
    all_index_symbols = load_market_index_symbols(cfg_root)

    index_lookup_all = build_index_context_lookup(indices_db, all_index_symbols, feature_config)
    # Determine chronological train cutoff from stock history to check index coverage
    # strictly within the Train window (never peeking into Validation/Test).
    sample_stock_rows = _read_ohlcv_series(stocks_db, stock_symbols[0])
    warmup_rows = 60
    train_cutoff_date = sample_stock_rows[warmup_rows + int((len(sample_stock_rows) - warmup_rows - 1) * train_ratio) - 1]["trading_date"]
    index_symbols_list: list[str] = []
    excluded_indices: dict[str, str] = {}
    for idx_sym in all_index_symbols:
        idx_map = index_lookup_all.get(idx_sym, {})
        in_train_obs = sum(
            1 for d_str, pair in idx_map.items()
            if d_str <= train_cutoff_date and pair[0] is not None and pair[1] is not None
        )
        if in_train_obs >= 50:
            index_symbols_list.append(idx_sym)
        else:
            earliest = min(idx_map.keys()) if idx_map else "N/A"
            excluded_indices[idx_sym] = (
                f"Chỉ có {in_train_obs} phiên hợp lệ trong giai đoạn Train (<= {train_cutoff_date}; "
                f"dữ liệu DNSE bắt đầu từ {earliest})."
            )
    index_symbols = tuple(index_symbols_list)
    index_lookup = {idx: index_lookup_all[idx] for idx in index_symbols}

    feature_names = feature_schema_names(index_symbols, feature_config)
    schema_digest = compute_schema_digest(feature_names)

    trained_at = datetime.now(timezone.utc).astimezone(_ICT).isoformat(timespec="seconds")
    out_root.mkdir(parents=True, exist_ok=True)

    registry_tickers: dict[str, Any] = {}
    per_ticker_best: dict[str, dict[str, Any]] = {}
    total_artifacts = 0

    # Prepare all per-ticker labeled series first, then align on COMMON trading dates
    peer_lookup = build_universe_peer_lookup(stocks_db, stock_symbols)
    raw_labeled: dict[str, tuple[np.ndarray, np.ndarray, list[str], list[str]]] = {}
    common_date_sets: list[set[str]] = []

    for ticker in stock_symbols:
        rows = _read_ohlcv_series(stocks_db, ticker)
        if len(rows) < warmup_rows + 120:
            raise ContractError(
                "INSUFFICIENT_REAL_HISTORY",
                f"Ticker {ticker} has only {len(rows)} sessions; cannot perform chronological split.",
            )

        _, dates, x_all = build_causal_feature_matrix(
            rows,
            index_symbols,
            index_lookup,
            feature_config,
            peer_lookup=peer_lookup,
        )
        closes = [r["close"] for r in rows]

        labeled_indices = list(range(warmup_rows, len(rows) - horizon_sessions))
        y_labeled = np.asarray(
            [1 if closes[i + horizon_sessions] > closes[i] else 0 for i in labeled_indices],
            dtype=np.int64,
        )
        x_labeled = x_all[labeled_indices]
        d_labeled = [dates[i] for i in labeled_indices]
        next_d_labeled = [dates[i + horizon_sessions] for i in labeled_indices]
        raw_labeled[ticker] = (x_labeled, y_labeled, d_labeled, next_d_labeled)
        common_date_sets.append(set(d_labeled))

    common_dates = sorted(set.intersection(*common_date_sets))
    if len(common_dates) < 120:
        raise ContractError(
            "INSUFFICIENT_COMMON_HISTORY",
            f"Only {len(common_dates)} common trading dates across {len(stock_symbols)} tickers.",
        )

    n_common = len(common_dates)
    common_train_end_idx = int(n_common * train_ratio)
    common_val_start_idx = common_train_end_idx + purge_gap
    common_val_end_idx = common_val_start_idx + int(n_common * val_ratio)
    common_test_start_idx = common_val_end_idx + purge_gap
    if common_train_end_idx < 60 or (common_val_end_idx - common_val_start_idx) < 20 or (n_common - common_test_start_idx) < 25:
        raise ContractError(
            "INSUFFICIENT_SPLIT_SAMPLES",
            f"Common-date chronological partitions too small (n_common={n_common}).",
        )

    common_train_cutoff = common_dates[common_train_end_idx - 1]
    common_val_start_date = common_dates[common_val_start_idx]
    common_val_cutoff = common_dates[common_val_end_idx - 1]
    common_test_start_date = common_dates[common_test_start_idx]

    prepared: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[str], list[str], int]] = {}
    pooled_x_parts: list[np.ndarray] = []
    pooled_y_parts: list[np.ndarray] = []
    pooled_d_parts: list[str] = []
    pooled_xv_parts: list[np.ndarray] = []
    pooled_yv_parts: list[np.ndarray] = []

    for ticker in stock_symbols:
        x_labeled, y_labeled, d_labeled, next_d_labeled = raw_labeled[ticker]
        tr_mask = [i for i, d in enumerate(d_labeled) if d <= common_train_cutoff]
        va_mask = [i for i, d in enumerate(d_labeled) if common_val_start_date <= d <= common_val_cutoff]
        te_mask = [i for i, d in enumerate(d_labeled) if d >= common_test_start_date]

        if len(tr_mask) < 60 or len(va_mask) < 20 or len(te_mask) < 25:
            raise ContractError(
                "INSUFFICIENT_SPLIT_SAMPLES",
                f"Common-date partitions too small for {ticker} (tr={len(tr_mask)}, va={len(va_mask)}, te={len(te_mask)}).",
            )
        assert next_d_labeled[tr_mask[-1]] <= d_labeled[va_mask[0]], "Train-Val temporal purge violated"
        assert next_d_labeled[va_mask[-1]] <= d_labeled[te_mask[0]], "Val-Test temporal purge violated"

        x_train, y_train = x_labeled[tr_mask], y_labeled[tr_mask]
        x_val, y_val = x_labeled[va_mask], y_labeled[va_mask]
        x_test, y_test = x_labeled[te_mask], y_labeled[te_mask]
        d_train = [d_labeled[i] for i in tr_mask]
        d_val = [d_labeled[i] for i in va_mask]
        d_test = [d_labeled[i] for i in te_mask]
        maj_cls = 1 if int(np.sum(y_train == 1)) >= int(np.sum(y_train == 0)) else 0
        prepared[ticker] = (x_train, y_train, x_val, y_val, x_test, y_test, d_train, d_val, d_test, maj_cls)
        pooled_x_parts.append(x_train)
        pooled_y_parts.append(y_train)
        pooled_d_parts.extend(d_train)
        pooled_xv_parts.append(x_val)
        pooled_yv_parts.append(y_val)

    pooled_x_train = np.vstack(pooled_x_parts)
    pooled_y_train = np.concatenate(pooled_y_parts)
    pooled_d_train = np.asarray(pooled_d_parts)
    pooled_x_val = np.vstack(pooled_xv_parts)
    pooled_y_val = np.concatenate(pooled_yv_parts)
    pooled_maj_cls = 1 if int(np.sum(pooled_y_train == 1)) >= int(np.sum(pooled_y_train == 0)) else 0

    # Pre-fit pooled multi-stock candidates strictly on Train partitions and select best pooled config
    # across the FULL pooled Validation set (reduces per-ticker 150-row Val selection variance).
    pooled_candidates: dict[str, list[tuple[Pipeline, TrainingConfig, GradientBoostingConfig]]] = {}
    best_pooled_by_model: dict[str, tuple[Pipeline, TrainingConfig, GradientBoostingConfig, float, dict[str, Any]]] = {}
    for display_name, model_id, model_kind, _ in MODEL_SPECS:
        fitted_list: list[tuple[Pipeline, TrainingConfig, GradientBoostingConfig]] = []
        best_pool_entry: tuple[tuple[float, float, float], Pipeline, TrainingConfig, GradientBoostingConfig, float, dict[str, Any]] | None = None
        for tr_cfg, gb_cfg in _candidate_configs_for_kind(model_kind, training_config, gb_config):
            cfg = gb_cfg if model_kind is SupplementalModelKind.GRADIENT_BOOSTING else tr_cfg
            pipe = _build_estimator_pipeline(model_kind, tr_cfg, gb_cfg)
            pipe.fit(pooled_x_train, pooled_y_train)
            validate_pipeline(pipe, model_kind, len(feature_names), cfg)
            restored_pool = decode_pipeline(encode_pipeline(pipe))
            fitted_list.append((restored_pool, tr_cfg, gb_cfg))
            p_val_probs = _positive_probabilities(restored_pool, pooled_x_val)
            p_thr, p_ev = _select_threshold_on_val(pooled_y_val, p_val_probs, majority_class=pooled_maj_cls)
            p_key = _selection_score_key(p_ev)
            if best_pool_entry is None or p_key > best_pool_entry[0]:
                best_pool_entry = (p_key, restored_pool, tr_cfg, gb_cfg, p_thr, p_ev)
        pooled_candidates[model_id] = fitted_list
        assert best_pool_entry is not None
        best_pooled_by_model[model_id] = best_pool_entry[1:]

    # Pre-fit global pooled expanding-window OOF Stacking meta-model (~5,000 OOF rows when 10 tickers)
    # strictly respecting common-date boundaries and exact purge_gap = horizon_sessions.
    pooled_stack_bundle: tuple[np.ndarray, float, dict[str, Any], float, float, int, int] | None = None
    if len(stock_symbols) > 1:
        common_tr_dates = sorted(set(pooled_d_train.tolist()))
        n_oof_folds = 5
        oof_min_init = min(max(100, len(common_tr_dates) // 3), max(60, len(common_tr_dates) - n_oof_folds * 12))
        oof_edges = np.linspace(oof_min_init, len(common_tr_dates), n_oof_folds + 1, dtype=int)
        g_oof_x_parts: list[np.ndarray] = []
        g_oof_y_parts: list[np.ndarray] = []
        for f_idx in range(n_oof_folds):
            vs_i = int(oof_edges[f_idx])
            ve_i = int(oof_edges[f_idx + 1])
            te_i = vs_i - purge_gap
            if te_i < 60 or ve_i <= vs_i:
                continue
            f_tr_cut = common_tr_dates[te_i - 1]
            f_va_start = common_tr_dates[vs_i]
            f_va_end = common_tr_dates[ve_i - 1]
            tr_m = pooled_d_train <= f_tr_cut
            va_m = (pooled_d_train >= f_va_start) & (pooled_d_train <= f_va_end)
            if int(np.sum(tr_m)) < 100 or int(np.sum(va_m)) < 30:
                continue
            y_tr_g, y_va_g = pooled_y_train[tr_m], pooled_y_train[va_m]
            if len(np.unique(y_tr_g)) < 2:
                continue
            x_tr_g, x_va_g = pooled_x_train[tr_m], pooled_x_train[va_m]
            f_cols: list[np.ndarray] = []
            for _, m_id, m_kind, _ in MODEL_SPECS:
                _, b_tr_c, b_gb_c, _, _ = best_pooled_by_model[m_id]
                bp = _build_estimator_pipeline(m_kind, b_tr_c, b_gb_c)
                bp.fit(x_tr_g, y_tr_g)
                f_cols.append(_positive_probabilities(bp, x_va_g))
            g_oof_x_parts.append(np.column_stack(f_cols))
            g_oof_y_parts.append(y_va_g)
        if g_oof_x_parts:
            g_oof_x = np.vstack(g_oof_x_parts)
            g_oof_y = np.concatenate(g_oof_y_parts)
            if len(np.unique(g_oof_y)) >= 2 and len(g_oof_y) >= 80:
                g_coef, g_intercept = _fit_nonneg_meta_logistic(g_oof_x, g_oof_y)
                g_oof_ev = _evaluate_predictions(
                    g_oof_y,
                    _predict_meta_probs(g_oof_x, g_coef, g_intercept),
                    threshold=DECISION_THRESHOLD,
                    majority_class=pooled_maj_cls,
                )
                g_val_base = np.column_stack(
                    [_positive_probabilities(best_pooled_by_model[m_id][0], pooled_x_val) for _, m_id, _, _ in MODEL_SPECS]
                )
                g_val_probs = _predict_meta_probs(g_val_base, g_coef, g_intercept)
                g_stack_thr, _ = _select_threshold_on_val(pooled_y_val, g_val_probs, majority_class=pooled_maj_cls)
                g_min_samp = min(20, max(10, len(pooled_y_val) // 12))
                g_margin, g_min_agree, _ = _select_consensus_selective_on_val(
                    pooled_y_val, g_val_probs, g_val_base, min_coverage=0.10, min_samples=g_min_samp
                )
                pooled_stack_bundle = (g_coef, g_intercept, g_oof_ev, g_stack_thr, g_margin, g_min_agree, int(len(g_oof_y)))

    # Walk-forward expanding validation across 4 chronological windows BEFORE final holdout (all 5 model families)
    wf_dates = [d for d in common_dates if d <= common_val_cutoff]
    n_wf_folds = 4
    wf_min_init = min(max(60, len(wf_dates) // 2), max(60, len(wf_dates) - n_wf_folds * 12))
    wf_edges = np.linspace(wf_min_init, len(wf_dates), n_wf_folds + 1, dtype=int)
    wf_by_ticker: dict[str, list[dict[str, Any]]] = {t: [] for t in stock_symbols}
    wf_tr_c = TrainingConfig(seed=training_config.seed, knn_neighbors=21, tree_max_depth=3, forest_estimators=128)
    wf_gb_c = GradientBoostingConfig(seed=gb_config.seed, n_estimators=64, max_depth=2, learning_rate=0.05, min_samples_leaf=15)
    for wf_idx in range(n_wf_folds):
        v_start_i = int(wf_edges[wf_idx])
        v_end_i = int(wf_edges[wf_idx + 1])
        tr_end_i = v_start_i - purge_gap
        if tr_end_i < 60 or v_end_i <= v_start_i:
            continue
        wf_tr_cutoff = wf_dates[tr_end_i - 1]
        wf_va_start = wf_dates[v_start_i]
        wf_va_end = wf_dates[v_end_i - 1]

        # Pre-fit pooled fold models once per fold across all stocks <= wf_tr_cutoff
        wf_pool_x_parts, wf_pool_y_parts = [], []
        for t_s in stock_symbols:
            x_l, y_l, d_l, _ = raw_labeled[t_s]
            m_tr = [i for i, d in enumerate(d_l) if d <= wf_tr_cutoff]
            if m_tr:
                wf_pool_x_parts.append(x_l[m_tr])
                wf_pool_y_parts.append(y_l[m_tr])
        wf_pooled_pipes: dict[str, Pipeline] = {}
        if wf_pool_x_parts:
            wf_px = np.vstack(wf_pool_x_parts)
            wf_py = np.concatenate(wf_pool_y_parts)
            if len(np.unique(wf_py)) >= 2:
                for m_label, _, m_kind, _ in MODEL_SPECS:
                    if m_kind in (ModelKind.LOGISTIC_REGRESSION, ModelKind.RANDOM_FOREST, SupplementalModelKind.GRADIENT_BOOSTING):
                        p_wf = _build_estimator_pipeline(m_kind, wf_tr_c, wf_gb_c)
                        p_wf.fit(wf_px, wf_py)
                        wf_pooled_pipes[m_label] = p_wf

        for ticker in stock_symbols:
            x_lbl, y_lbl, d_lbl, _ = raw_labeled[ticker]
            tr_idx = [i for i, d in enumerate(d_lbl) if d <= wf_tr_cutoff]
            va_idx = [i for i, d in enumerate(d_lbl) if wf_va_start <= d <= wf_va_end]
            if len(tr_idx) < 60 or len(va_idx) < 10:
                continue
            y_tr_wf = y_lbl[tr_idx]
            y_va_wf = y_lbl[va_idx]
            if len(np.unique(y_tr_wf)) < 2:
                continue
            maj_wf = 1 if int(np.sum(y_tr_wf == 1)) >= int(np.sum(y_tr_wf == 0)) else 0
            fold_models: dict[str, dict[str, Any]] = {}
            for m_label, _, m_kind, _ in MODEL_SPECS:
                if m_label in wf_pooled_pipes:
                    probs_wf = _positive_probabilities(wf_pooled_pipes[m_label], x_lbl[va_idx])
                else:
                    pipe_wf = _build_estimator_pipeline(m_kind, wf_tr_c, wf_gb_c)
                    pipe_wf.fit(x_lbl[tr_idx], y_tr_wf)
                    probs_wf = _positive_probabilities(pipe_wf, x_lbl[va_idx])
                ev_wf = _evaluate_predictions(y_va_wf, probs_wf, threshold=DECISION_THRESHOLD, majority_class=maj_wf)
                fold_models[m_label] = {
                    "accuracy": ev_wf["accuracy"],
                    "balanced_accuracy": ev_wf["balanced_accuracy"],
                    "macro_f1": ev_wf["macro_f1"],
                    "roc_auc": ev_wf["roc_auc"],
                    "majority_baseline_accuracy": ev_wf["majority_baseline_accuracy"],
                }
            wf_by_ticker[ticker].append(
                {
                    "fold": wf_idx + 1,
                    "train_end": wf_tr_cutoff,
                    "val_start": wf_va_start,
                    "val_end": wf_va_end,
                    "val_samples": int(len(y_va_wf)),
                    "models": fold_models,
                }
            )

    for ticker in stock_symbols:
        x_train, y_train, x_val, y_val, x_test, y_test, d_train, d_val, d_test, maj_cls = prepared[ticker]

        ticker_dir = out_root / ticker
        ticker_dir.mkdir(parents=True, exist_ok=True)

        val_metrics_rows: list[dict[str, Any]] = []
        test_metrics_rows: list[dict[str, Any]] = []
        roc_curves_test: dict[str, Any] = {}
        recent_20_by_model: dict[str, list[dict[str, Any]]] = {}
        artifact_entries: dict[str, dict[str, Any]] = {}
        core_base_models: list[tuple[str, ModelKind | SupplementalModelKind, TrainingConfig, GradientBoostingConfig, Pipeline, str]] = []
        ticker_wf_folds = wf_by_ticker[ticker]

        for display_name, model_id, model_kind, role in MODEL_SPECS:
            # Tune hyperparameters + per-ticker vs cross-ticker pooled champion strictly on Validation (never Test).
            # When multi-ticker pooled validation is available, a per-ticker model must beat the pooled champion
            # by a statistical margin (+0.025 Bal. Acc and +0.020 ROC-AUC) to avoid 150-row Val noise overfitting.
            restored_pool_champ, pool_tr_cfg, pool_gb_cfg, pool_thr_global, _ = best_pooled_by_model[model_id]
            val_probs_pool = _positive_probabilities(restored_pool_champ, x_val)
            pool_val_ev = _evaluate_predictions(y_val, val_probs_pool, threshold=pool_thr_global, majority_class=maj_cls)
            pool_score_key = _selection_score_key(pool_val_ev)
            best_trial: tuple[tuple[float, float, float], Pipeline, TrainingConfig, GradientBoostingConfig, dict[str, Any], float, float, str] = (
                pool_score_key,
                restored_pool_champ,
                pool_tr_cfg,
                pool_gb_cfg,
                pool_val_ev,
                0.0,
                pool_thr_global,
                "pooled" if len(stock_symbols) > 1 else "per_ticker",
            )

            best_single_trial: tuple[tuple[float, float, float], Pipeline, TrainingConfig, GradientBoostingConfig, dict[str, Any], float, float, str] | None = None
            for tr_cfg, gb_cfg in _candidate_configs_for_kind(model_kind, training_config, gb_config):
                cfg = gb_cfg if model_kind is SupplementalModelKind.GRADIENT_BOOSTING else tr_cfg
                pipe = _build_estimator_pipeline(model_kind, tr_cfg, gb_cfg)
                pipe.fit(x_train, y_train)
                validate_pipeline(pipe, model_kind, len(feature_names), cfg)
                encoded_trial = encode_pipeline(pipe)
                restored_trial = decode_pipeline(encoded_trial)
                val_probs_orig = _positive_probabilities(pipe, x_val)
                val_probs_restored = _positive_probabilities(restored_trial, x_val)
                max_diff = float(np.max(np.abs(val_probs_orig - val_probs_restored)))
                if max_diff > 1e-12:
                    raise ContractError(
                        "ARTIFACT_ROUNDTRIP_DRIFT",
                        f"Codec round-trip drift {max_diff} exceeded 1e-12 for {ticker}/{model_id}.",
                    )
                chosen_thr, val_ev = _select_threshold_on_val(y_val, val_probs_restored, majority_class=maj_cls)
                score_key = _selection_score_key(val_ev)
                if best_single_trial is None or score_key > best_single_trial[0]:
                    best_single_trial = (score_key, restored_trial, tr_cfg, gb_cfg, val_ev, max_diff, chosen_thr, "per_ticker")

            if best_single_trial is not None:
                if len(stock_symbols) <= 1:
                    best_trial = best_single_trial
                else:
                    s_ev = best_single_trial[4]
                    s_bal = float(s_ev["balanced_accuracy"] or 0.0)
                    p_bal = float(pool_val_ev["balanced_accuracy"] or 0.0)
                    s_auc = float(s_ev["roc_auc"] or 0.0)
                    p_auc = float(pool_val_ev["roc_auc"] or 0.0)
                    if (s_bal >= p_bal + 0.025) and (s_auc >= p_auc + 0.020):
                        best_trial = best_single_trial

            _, restored_pipeline, best_tr_cfg, best_gb_cfg, val_eval, max_prob_diff, best_thr, source_mode = best_trial
            core_base_models.append((display_name, model_kind, best_tr_cfg, best_gb_cfg, restored_pipeline, source_mode))
            wf_m_rows = [f["models"][display_name] for f in ticker_wf_folds if display_name in f["models"]]
            if wf_m_rows:
                val_eval["wf_accuracy"] = round(float(np.mean([r["accuracy"] for r in wf_m_rows])), 4)
                val_eval["wf_balanced_accuracy"] = round(float(np.mean([r["balanced_accuracy"] for r in wf_m_rows if r["balanced_accuracy"] is not None])), 4)
                wf_aucs = [r["roc_auc"] for r in wf_m_rows if r["roc_auc"] is not None]
                val_eval["wf_roc_auc"] = round(float(np.mean(wf_aucs)), 4) if wf_aucs else None
            encoded_pipeline = encode_pipeline(restored_pipeline)
            val_probs_final = _positive_probabilities(restored_pipeline, x_val)
            sel_margin, val_selective = _select_confidence_margin_on_val(y_val, val_probs_final)
            val_eval["selective_prediction"] = val_selective
            val_eval["selective_margin"] = sel_margin
            val_eval["selective_accuracy"] = val_selective["accuracy"]
            val_eval["selective_coverage"] = val_selective["coverage"]

            test_probs = _positive_probabilities(restored_pipeline, x_test)
            test_eval = _evaluate_predictions(y_test, test_probs, threshold=best_thr, majority_class=maj_cls)
            test_selective = _evaluate_selective_predictions(y_test, test_probs, margin=sel_margin)
            test_eval["selective_prediction"] = test_selective
            test_eval["selective_margin"] = sel_margin
            test_eval["selective_accuracy"] = test_selective["accuracy"]
            test_eval["selective_coverage"] = test_selective["coverage"]
            selective_policy = {
                "confidence_margin": round(float(sel_margin), 4),
                "lower_threshold": round(0.5 - float(sel_margin), 4),
                "upper_threshold": round(0.5 + float(sel_margin), 4),
                "selection_basis": "Validation selective accuracy (min_coverage=0.10, min_samples=10)",
            }

            # Persist safe JSON artifact with SHA-256 checksum
            pipeline_sha256 = _sha256_bytes(_canonical_json_bytes(encoded_pipeline))
            artifact_doc = {
                "schema_version": ARTIFACT_SCHEMA_VERSION,
                "evidence_class": "real_dnse",
                "data_source": f"DNSE / Entrade chart SQLite ({len(index_symbols)} covered market indices)",
                "data_readiness_status": "NOT_READY",
                "provider_permission_status": "NEEDS_PROVIDER_CONFIRMATION",
                "runtime_gate_status": "BLOCKED",
                "real_readiness_eligible": False,
                "provenance_limitations": PROVENANCE_LIMITATIONS,
                "ticker": ticker,
                "model_id": model_id,
                "model_name": display_name,
                "model_kind": model_kind.value,
                "model_role": role,
                "source_mode": source_mode,
                "model_version": MODEL_VERSION,
                "trained_at": trained_at,
                "horizon": horizon_code,
                "horizon_sessions": horizon_sessions,
                "horizon_label": horizon_label,
                "decision_threshold": best_thr,
                "selective_policy": selective_policy,
                "selection_criterion_id": SELECTION_CRITERION_ID,
                "selection_criterion": SELECTION_CRITERION_LABEL,
                "feature_version": FEATURE_VERSION,
                "feature_names": list(feature_names),
                "schema_digest": schema_digest,
                "runtime_versions": {
                    "numpy": np.__version__,
                    "scikit-learn": sklearn.__version__,
                },
                "split_summary": {
                    "train_start": d_train[0],
                    "train_end": d_train[-1],
                    "train_samples": int(len(y_train)),
                    "train_class_counts": {
                        "0": int(np.sum(y_train == 0)),
                        "1": int(np.sum(y_train == 1)),
                    },
                    "val_start": d_val[0],
                    "val_end": d_val[-1],
                    "val_samples": int(len(y_val)),
                    "test_start": d_test[0],
                    "test_end": d_test[-1],
                    "test_samples": int(len(y_test)),
                    "purge_gap_sessions": purge_gap,
                },
                "validation_metrics": {k: v for k, v in val_eval.items() if k != "roc_curve"},
                "test_metrics": {k: v for k, v in test_eval.items() if k != "roc_curve"},
                "roundtrip_max_abs_prob_diff": max_prob_diff,
                "pipeline_sha256": pipeline_sha256,
                "pipeline": encoded_pipeline,
            }
            artifact_path = ticker_dir / f"{model_id}.json"
            artifact_bytes = json.dumps(artifact_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            artifact_path.write_bytes(artifact_bytes)
            artifact_file_sha = _sha256_bytes(artifact_bytes)
            total_artifacts += 1

            artifact_entries[display_name] = {
                "model_id": model_id,
                "model_kind": model_kind.value,
                "model_role": role,
                "model_version": MODEL_VERSION,
                "relative_path": f"{ticker}/{model_id}.json",
                "file_sha256": artifact_file_sha,
                "pipeline_sha256": pipeline_sha256,
                "source_mode": source_mode,
                "decision_threshold": best_thr,
                "validation_balanced_accuracy": val_eval["balanced_accuracy"],
                "validation_macro_f1": val_eval["macro_f1"],
                "validation_f1": val_eval["f1_score"],
                "validation_roc_auc": val_eval["roc_auc"],
                "test_accuracy": test_eval["accuracy"],
                "test_balanced_accuracy": test_eval["balanced_accuracy"],
                "test_macro_f1": test_eval["macro_f1"],
                "test_f1": test_eval["f1_score"],
                "test_roc_auc": test_eval["roc_auc"],
            }

            val_metrics_rows.append(
                {
                    "model": display_name,
                    "model_id": model_id,
                    "role": role,
                    **{k: v for k, v in val_eval.items() if k != "roc_curve"},
                }
            )
            test_metrics_rows.append(
                {
                    "model": display_name,
                    "model_id": model_id,
                    "role": role,
                    **{k: v for k, v in test_eval.items() if k != "roc_curve"},
                }
            )
            if test_eval["roc_curve"] is not None:
                roc_curves_test[display_name] = test_eval["roc_curve"]

            # 20 most recent held-out Test sessions for transparent verification
            tail_n = min(20, len(d_test))
            start_idx = len(d_test) - tail_n
            sessions_20: list[dict[str, Any]] = []
            for offset_i, idx_t in enumerate(range(start_idx, len(d_test)), start=1):
                p_up = round(float(test_probs[idx_t]), 4)
                pred_lbl = 1 if p_up >= best_thr else 0
                actual_lbl = int(y_test[idx_t])
                sessions_20.append(
                    {
                        "session_no": offset_i,
                        "trading_date": d_test[idx_t],
                        "ticker": ticker,
                        "model": display_name,
                        "probability_up": p_up,
                        "probability_down": round(1.0 - p_up, 4),
                        "predicted_label": pred_lbl,
                        "actual_label": actual_lbl,
                    }
                )
            recent_20_by_model[display_name] = sessions_20

        # Train Phase 3/6 Walk-Forward Expanding OOF Stacking Meta-Model over all 5 base models (LR, KNN, DT, RF, GB)
        # Uses pooled expanding-window OOF (~5,000 rows) + consensus selective gating when all base models are pooled;
        # otherwise falls back cleanly to ticker-aligned expanding OOF + consensus gating.
        oof_status = "not_run"
        oof_eligible = False
        if len(core_base_models) == len(MODEL_SPECS):
            all_base_pooled = all(b_mode == "pooled" for _, _, _, _, _, b_mode in core_base_models)
            n_folds = 5
            meta_coef_arr: np.ndarray | None = None
            meta_intercept_val = 0.0
            oof_meta_ev: dict[str, Any] | None = None
            oof_sample_count = 0
            preset_thr: float | None = None
            preset_margin: float | None = None
            preset_min_agree: int | None = None

            if all_base_pooled and pooled_stack_bundle is not None:
                meta_coef_arr, meta_intercept_val, oof_meta_ev, preset_thr, preset_margin, preset_min_agree, oof_sample_count = pooled_stack_bundle
                oof_status = "valid_pooled_nonneg_oof_consensus"
                oof_eligible = True
            else:
                n_tr = len(y_train)
                min_init = max(120, n_tr // 3)
                fold_edges = np.linspace(min_init, n_tr, n_folds + 1, dtype=int)
                oof_x_parts: list[np.ndarray] = []
                oof_y_parts: list[np.ndarray] = []
                for f_idx in range(n_folds):
                    v_start = int(fold_edges[f_idx])
                    v_end = int(fold_edges[f_idx + 1])
                    tr_end = v_start - purge_gap
                    if tr_end < 60 or v_end <= v_start:
                        continue
                    x_tr_f, y_tr_f = x_train[:tr_end], y_train[:tr_end]
                    x_va_f, y_va_f = x_train[v_start:v_end], y_train[v_start:v_end]
                    fold_tr_cutoff = d_train[tr_end - 1]
                    pool_mask = pooled_d_train <= fold_tr_cutoff
                    if len(np.unique(y_tr_f)) < 2 or int(np.sum(pool_mask)) < 60:
                        continue
                    x_pool_f, y_pool_f = pooled_x_train[pool_mask], pooled_y_train[pool_mask]
                    if len(np.unique(y_pool_f)) < 2:
                        continue
                    fold_cols: list[np.ndarray] = []
                    for _, b_kind, b_tr_cfg, b_gb_cfg, _, b_mode in core_base_models:
                        b_pipe = _build_estimator_pipeline(b_kind, b_tr_cfg, b_gb_cfg)
                        if b_mode == "pooled":
                            b_pipe.fit(x_pool_f, y_pool_f)
                        else:
                            b_pipe.fit(x_tr_f, y_tr_f)
                        fold_cols.append(_positive_probabilities(b_pipe, x_va_f))
                    oof_x_parts.append(np.column_stack(fold_cols))
                    oof_y_parts.append(y_va_f)

                if oof_x_parts:
                    oof_x = np.vstack(oof_x_parts)
                    oof_y = np.concatenate(oof_y_parts)
                    if len(np.unique(oof_y)) < 2 or len(oof_y) < 40:
                        oof_status = "insufficient_oof_classes_or_samples"
                    else:
                        oof_status = "valid_mode_aligned_nonneg_oof"
                        oof_eligible = True
                        meta_coef_arr, meta_intercept_val = _fit_nonneg_meta_logistic(oof_x, oof_y)
                        oof_meta_ev = _evaluate_predictions(
                            oof_y,
                            _predict_meta_probs(oof_x, meta_coef_arr, meta_intercept_val),
                            threshold=DECISION_THRESHOLD,
                            majority_class=maj_cls,
                        )
                        oof_sample_count = int(len(oof_y))

            if oof_eligible and meta_coef_arr is not None and oof_meta_ev is not None:
                val_stack_x = np.column_stack(
                    [_positive_probabilities(b_pipe, x_val) for _, _, _, _, b_pipe, _ in core_base_models]
                )
                test_stack_x = np.column_stack(
                    [_positive_probabilities(b_pipe, x_test) for _, _, _, _, b_pipe, _ in core_base_models]
                )
                stack_val_probs = _predict_meta_probs(val_stack_x, meta_coef_arr, meta_intercept_val)
                stack_test_probs = _predict_meta_probs(test_stack_x, meta_coef_arr, meta_intercept_val)
                if preset_thr is not None:
                    stack_thr = preset_thr
                    stack_val_eval = _evaluate_predictions(
                        y_val, stack_val_probs, threshold=stack_thr, majority_class=maj_cls
                    )
                else:
                    stack_thr, stack_val_eval = _select_threshold_on_val(
                        y_val, stack_val_probs, majority_class=maj_cls
                    )
                stack_val_eval["wf_accuracy"] = oof_meta_ev["accuracy"]
                stack_val_eval["wf_balanced_accuracy"] = oof_meta_ev["balanced_accuracy"]
                stack_val_eval["wf_roc_auc"] = oof_meta_ev["roc_auc"]
                if preset_margin is not None and preset_min_agree is not None:
                    stack_margin = preset_margin
                    stack_min_agree = preset_min_agree
                    stack_val_sel = _evaluate_selective_predictions(
                        y_val,
                        stack_val_probs,
                        margin=stack_margin,
                        base_probs_matrix=val_stack_x,
                        min_base_agreement=stack_min_agree,
                    )
                else:
                    stack_margin, stack_min_agree, stack_val_sel = _select_consensus_selective_on_val(
                        y_val, stack_val_probs, val_stack_x
                    )
                stack_val_eval["selective_prediction"] = stack_val_sel
                stack_val_eval["selective_margin"] = stack_margin
                stack_val_eval["selective_min_base_agreement"] = stack_min_agree
                stack_val_eval["selective_accuracy"] = stack_val_sel["accuracy"]
                stack_val_eval["selective_coverage"] = stack_val_sel["coverage"]

                stack_test_eval = _evaluate_predictions(
                    y_test, stack_test_probs, threshold=stack_thr, majority_class=maj_cls
                )
                stack_test_sel = _evaluate_selective_predictions(
                    y_test,
                    stack_test_probs,
                    margin=stack_margin,
                    base_probs_matrix=test_stack_x,
                    min_base_agreement=stack_min_agree,
                )
                stack_test_eval["selective_prediction"] = stack_test_sel
                stack_test_eval["selective_margin"] = stack_margin
                stack_test_eval["selective_min_base_agreement"] = stack_min_agree
                stack_test_eval["selective_accuracy"] = stack_test_sel["accuracy"]
                stack_test_eval["selective_coverage"] = stack_test_sel["coverage"]
                stack_selective_policy = {
                    "confidence_margin": round(float(stack_margin), 4),
                    "lower_threshold": round(0.5 - float(stack_margin), 4),
                    "upper_threshold": round(0.5 + float(stack_margin), 4),
                    "min_base_agreement": int(stack_min_agree),
                    "selection_basis": "Validation consensus + selective accuracy (min_coverage=0.10, pooled Val when available)",
                }

                stack_payload = {
                    "artifact_type": "oof_stacking_meta",
                    "base_models": [b_name for b_name, _, _, _, _, _ in core_base_models],
                    "base_source_modes": {b_name: b_mode for b_name, _, _, _, _, b_mode in core_base_models},
                    "meta_coef": [float(c) for c in meta_coef_arr],
                    "meta_intercept": float(meta_intercept_val),
                }
                stack_sha256 = _sha256_bytes(_canonical_json_bytes(stack_payload))
                stack_doc = {
                    "schema_version": ARTIFACT_SCHEMA_VERSION,
                    "evidence_class": "real_dnse",
                    "data_source": f"DNSE / Entrade chart SQLite ({len(index_symbols)} covered market indices)",
                    "data_readiness_status": "NOT_READY",
                    "provider_permission_status": "NEEDS_PROVIDER_CONFIRMATION",
                    "runtime_gate_status": "BLOCKED",
                    "real_readiness_eligible": False,
                    "provenance_limitations": PROVENANCE_LIMITATIONS,
                    "ticker": ticker,
                    "model_id": OOF_STACKING_ID,
                    "model_name": OOF_STACKING_NAME,
                    "model_kind": "oof_stacking_meta",
                    "model_role": "Phase 3/6 OOF Meta-Model",
                    "model_version": MODEL_VERSION,
                    "trained_at": trained_at,
                    "horizon": horizon_code,
                    "horizon_sessions": horizon_sessions,
                    "horizon_label": horizon_label,
                    "decision_threshold": stack_thr,
                    "selective_policy": stack_selective_policy,
                    "selection_criterion_id": SELECTION_CRITERION_ID,
                    "selection_criterion": SELECTION_CRITERION_LABEL,
                    "feature_version": FEATURE_VERSION,
                    "feature_names": list(feature_names),
                    "schema_digest": schema_digest,
                    "runtime_versions": {
                        "numpy": np.__version__,
                        "scikit-learn": sklearn.__version__,
                    },
                    "split_summary": {
                        "train_start": d_train[0],
                        "train_end": d_train[-1],
                        "train_samples": int(len(y_train)),
                        "train_class_counts": {
                            "0": int(np.sum(y_train == 0)),
                            "1": int(np.sum(y_train == 1)),
                        },
                        "val_start": d_val[0],
                        "val_end": d_val[-1],
                        "val_samples": int(len(y_val)),
                        "test_start": d_test[0],
                        "test_end": d_test[-1],
                        "test_samples": int(len(y_test)),
                        "purge_gap_sessions": purge_gap,
                        "oof_folds": n_folds,
                        "oof_samples": oof_sample_count,
                        "oof_status": oof_status,
                    },
                    "validation_metrics": {k: v for k, v in stack_val_eval.items() if k != "roc_curve"},
                    "test_metrics": {k: v for k, v in stack_test_eval.items() if k != "roc_curve"},
                    "roundtrip_max_abs_prob_diff": 0.0,
                    "pipeline_sha256": stack_sha256,
                    "pipeline": stack_payload,
                }
                stack_path = ticker_dir / f"{OOF_STACKING_ID}.json"
                stack_bytes = json.dumps(stack_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                stack_path.write_bytes(stack_bytes)
                stack_file_sha = _sha256_bytes(stack_bytes)
                total_artifacts += 1

                artifact_entries[OOF_STACKING_NAME] = {
                    "model_id": OOF_STACKING_ID,
                    "model_kind": "oof_stacking_meta",
                    "model_role": "Phase 3/6 OOF Meta-Model",
                    "model_version": MODEL_VERSION,
                    "relative_path": f"{ticker}/{OOF_STACKING_ID}.json",
                    "file_sha256": stack_file_sha,
                    "pipeline_sha256": stack_sha256,
                    "decision_threshold": stack_thr,
                    "validation_balanced_accuracy": stack_val_eval["balanced_accuracy"],
                    "validation_macro_f1": stack_val_eval["macro_f1"],
                    "validation_f1": stack_val_eval["f1_score"],
                    "validation_roc_auc": stack_val_eval["roc_auc"],
                    "test_accuracy": stack_test_eval["accuracy"],
                    "test_balanced_accuracy": stack_test_eval["balanced_accuracy"],
                    "test_macro_f1": stack_test_eval["macro_f1"],
                    "test_f1": stack_test_eval["f1_score"],
                    "test_roc_auc": stack_test_eval["roc_auc"],
                }
                val_metrics_rows.append(
                    {
                        "model": OOF_STACKING_NAME,
                        "model_id": OOF_STACKING_ID,
                        "role": "Phase 3/6 OOF Meta-Model",
                        **{k: v for k, v in stack_val_eval.items() if k != "roc_curve"},
                    }
                )
                test_metrics_rows.append(
                    {
                        "model": OOF_STACKING_NAME,
                        "model_id": OOF_STACKING_ID,
                        "role": "Phase 3/6 OOF Meta-Model",
                        **{k: v for k, v in stack_test_eval.items() if k != "roc_curve"},
                    }
                )
                if stack_test_eval["roc_curve"] is not None:
                    roc_curves_test[OOF_STACKING_NAME] = stack_test_eval["roc_curve"]

                tail_n = min(20, len(d_test))
                start_idx = len(d_test) - tail_n
                stack_sessions_20: list[dict[str, Any]] = []
                for offset_i, idx_t in enumerate(range(start_idx, len(d_test)), start=1):
                    p_up = round(float(stack_test_probs[idx_t]), 4)
                    pred_lbl = 1 if p_up >= stack_thr else 0
                    actual_lbl = int(y_test[idx_t])
                    stack_sessions_20.append(
                        {
                            "session_no": offset_i,
                            "trading_date": d_test[idx_t],
                            "ticker": ticker,
                            "model": OOF_STACKING_NAME,
                            "probability_up": p_up,
                            "probability_down": round(1.0 - p_up, 4),
                            "predicted_label": pred_lbl,
                            "actual_label": actual_lbl,
                        }
                    )
                recent_20_by_model[OOF_STACKING_NAME] = stack_sessions_20

        # Select primary serving model STRICTLY on Walk-Forward + Validation (never Test!) using unified criterion
        eligible_roles = (
            {"ASM Core", "Phase 3/4 Supplemental", "Phase 3/6 OOF Meta-Model"}
            if oof_eligible
            else {"ASM Core", "Phase 3/4 Supplemental"}
        )
        core_val_rows = [r for r in val_metrics_rows if r["role"] in eligible_roles]
        selected_val = max(core_val_rows, key=_selection_score_key)
        selected_name = str(selected_val["model"])
        selected_test = next(r for r in test_metrics_rows if r["model"] == selected_name)

        recent_20_dates = d_test[-min(20, len(d_test)) :]
        evaluation_doc = {
            "is_mock": False,
            "supported": True,
            "evidence_class": "real_dnse",
            "data_source": f"DNSE / Entrade chart SQLite ({len(index_symbols)} covered market indices)",
            "data_readiness_status": "NOT_READY",
            "provider_permission_status": "NEEDS_PROVIDER_CONFIRMATION",
            "runtime_gate_status": "BLOCKED",
            "real_readiness_eligible": False,
            "provenance_limitations": PROVENANCE_LIMITATIONS,
            "holdout_status": "CONSUMED_PRIOR_ITERATIONS",
            "ticker": ticker,
            "horizon": horizon_code,
            "horizon_sessions": horizon_sessions,
            "horizon_label": horizon_label,
            "purge_gap_sessions": purge_gap,
            "ticker_scope": f"{ticker} · Kỳ hạn {horizon_code} ({horizon_label}) · Held-out Test",
            "trained_at": trained_at,
            "selected_model_name": selected_name,
            "selection_criterion_id": SELECTION_CRITERION_ID,
            "selected_model_selection_basis": SELECTION_CRITERION_LABEL,
            "oof_stacking_status": oof_status,
            "evaluation_set": f"Held-out Test (common-date chronological 15%, horizon={horizon_code}, purge gap={purge_gap} phiên) · Train {d_train[0]}–{d_train[-1]} ({len(y_train)} phiên) · Val {d_val[0]}–{d_val[-1]} ({len(y_val)} phiên)",
            "evaluation_period": f"{d_test[0]} – {d_test[-1]}",
            "evaluation_period_start": d_test[0],
            "evaluation_period_end": d_test[-1],
            "sample_count": int(len(y_test)),
            "threshold": float(selected_test["threshold"]),
            "coverage": 1.0,
            "majority_class_from_train": maj_cls,
            "majority_baseline_accuracy": selected_test["majority_baseline_accuracy"],
            "averaging": "binary (lớp dương = 1: Tăng) + macro",
            "walk_forward_folds": wf_by_ticker[ticker],
            "recent_20_start": recent_20_dates[0],
            "recent_20_end": recent_20_dates[-1],
            "recent_20_period": f"{recent_20_dates[0]} – {recent_20_dates[-1]}",
            "validation_models": val_metrics_rows,
            "models": test_metrics_rows,
            "roc_curves": roc_curves_test,
            "recent_20_sessions": recent_20_by_model[selected_name],
            "recent_20_by_model": recent_20_by_model,
        }
        eval_path = ticker_dir / "evaluation.json"
        eval_bytes = json.dumps(evaluation_doc, ensure_ascii=False, indent=2).encode("utf-8")
        eval_path.write_bytes(eval_bytes)

        registry_tickers[ticker] = {
            "selected_model_name": selected_name,
            "selected_model_id": str(selected_val["model_id"]),
            "evaluation_path": f"{ticker}/evaluation.json",
            "evaluation_sha256": _sha256_bytes(eval_bytes),
            "train_range": [d_train[0], d_train[-1], int(len(y_train))],
            "val_range": [d_val[0], d_val[-1], int(len(y_val))],
            "test_range": [d_test[0], d_test[-1], int(len(y_test))],
            "artifacts": artifact_entries,
        }
        per_ticker_best[ticker] = {
            "selected_model": selected_name,
            "threshold": selected_test["threshold"],
            "val_bal_acc": selected_val["balanced_accuracy"],
            "val_macro_f1": selected_val["macro_f1"],
            "val_f1": selected_val["f1_score"],
            "val_roc_auc": selected_val["roc_auc"],
            "test_accuracy": selected_test["accuracy"],
            "test_majority_baseline": selected_test["majority_baseline_accuracy"],
            "test_bal_acc": selected_test["balanced_accuracy"],
            "test_macro_f1": selected_test["macro_f1"],
            "test_f1": selected_test["f1_score"],
            "test_roc_auc": selected_test["roc_auc"],
            "test_pr_auc": selected_test["pr_auc"],
            "test_log_loss": selected_test["log_loss"],
            "test_brier": selected_test["brier_score"],
            "selective_margin": selected_test.get("selective_margin"),
            "selective_accuracy": selected_test.get("selective_accuracy"),
            "selective_coverage": selected_test.get("selective_coverage"),
        }

    registry_doc = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "evidence_class": "real_dnse",
        "trained_at": trained_at,
        "horizon": horizon_code,
        "horizon_sessions": horizon_sessions,
        "horizon_label": horizon_label,
        "purge_gap_sessions": purge_gap,
        "data_source": f"DNSE / Entrade chart SQLite ({len(index_symbols)} covered market indices)",
        "data_readiness_status": "NOT_READY",
        "provider_permission_status": "NEEDS_PROVIDER_CONFIRMATION",
        "runtime_gate_status": "BLOCKED",
        "real_readiness_eligible": False,
        "holdout_status": "CONSUMED_PRIOR_ITERATIONS",
        "provenance_limitations": PROVENANCE_LIMITATIONS,
        "selection_criterion_id": SELECTION_CRITERION_ID,
        "selection_criterion": SELECTION_CRITERION_LABEL,
        "feature_version": FEATURE_VERSION,
        "feature_names": list(feature_names),
        "schema_digest": schema_digest,
        "index_symbols": list(index_symbols),
        "excluded_index_symbols": excluded_indices,
        "stock_symbols": list(stock_symbols),
        "models": [
            {
                "name": display_name,
                "model_id": model_id,
                "model_kind": kind.value,
                "role": role,
                "version": MODEL_VERSION,
            }
            for display_name, model_id, kind, role in MODEL_SPECS
        ] + [
            {
                "name": OOF_STACKING_NAME,
                "model_id": OOF_STACKING_ID,
                "model_kind": "oof_stacking_meta",
                "role": "Phase 3/6 OOF Meta-Model",
                "version": MODEL_VERSION,
            }
        ],
        "runtime_versions": {
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "tickers": registry_tickers,
    }
    (out_root / "registry.json").write_text(
        json.dumps(registry_doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Human-readable Markdown report
    md_lines = [
        "# DNSE Real-Data Model Training & Evaluation Report",
        "",
        f"- **Trained at (ICT):** `{trained_at}`",
        f"- **Data source:** `DNSE / Entrade chart SQLite` (5-year daily OHLCV + {len(index_symbols)} covered market context indices: {', '.join(index_symbols)})",
        "- **Provenance & Readiness:** `Data Readiness = NOT_READY`, `Provider Permission = NEEDS_PROVIDER_CONFIRMATION`, `Runtime Gate = BLOCKED`, `real_readiness_eligible = False`",
        f"- **Holdout Status:** `CONSUMED_PRIOR_ITERATIONS` (tập Test 15% cuối đã được quan sát ở các vòng trước, không phải holdout độc lập mới)",
        *(
            [f"- **Excluded context indices (insufficient Train coverage):** {', '.join(f'{k} ({v})' for k, v in excluded_indices.items())}"]
            if excluded_indices
            else []
        ),
        f"- **Feature contract:** `{FEATURE_VERSION}` ({len(feature_names)} causal features, digest `{schema_digest[:16]}...`)",
        f"- **Artifact codec:** `asm_ml.registry._daily_artifact_codec` (JSON only, zero pickle/joblib, SHA-256 verified)",
        f"- **Selection criterion:** {SELECTION_CRITERION_LABEL}",
        f"- **Horizon & Split policy:** Horizon `{horizon_code}` ({horizon_label}); common-date chronological 70% Train / 15% Validation / 15% Held-out Test with `{purge_gap}`-session purge gap; coverage = `1.0`.",
        "",
        "## Per-Ticker Selected Model (Validation-Selected -> Held-out Test Results)",
        "",
        "| Ticker | Selected Model (Val) | Thr | Val BalAcc | Val MacroF1 | Test Acc | Maj Base | Test BalAcc | Test MacroF1 | Test AUC | Sel Acc | Sel Cov |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def _fmt4(val: Any) -> str:
        return f"{float(val):.4f}" if val is not None else "N/A"

    for ticker in stock_symbols:
        b = per_ticker_best[ticker]
        md_lines.append(
            f"| {ticker} | {b['selected_model']} | {b['threshold']:.2f} | "
            f"{_fmt4(b['val_bal_acc'])} | {_fmt4(b['val_macro_f1'])} | "
            f"{_fmt4(b['test_accuracy'])} | {_fmt4(b['test_majority_baseline'])} | "
            f"{_fmt4(b['test_bal_acc'])} | {_fmt4(b['test_macro_f1'])} | "
            f"{_fmt4(b['test_roc_auc'])} | "
            f"{_fmt4(b['selective_accuracy'])} | {_fmt4(b['selective_coverage'])} |"
        )
    (out_root / "training_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return RealTrainingSummary(
        trained_at=trained_at,
        artifacts_dir=str(out_root),
        tickers_trained=tuple(stock_symbols),
        model_count=len(MODEL_SPECS) + 1,
        total_artifacts=total_artifacts,
        per_ticker_best=per_ticker_best,
    )


class RealDNSEArtifactPredictor:
    """Verified JSON artifact loader & causal inference runner for real DNSE models."""

    def __init__(self, artifacts_dir: str | Path) -> None:
        self.artifacts_dir = _guard_not_processed(Path(artifacts_dir), "artifacts_dir")
        self._registry_path = self.artifacts_dir / "registry.json"
        self._registry_cache: dict[str, Any] | None = None
        self._eval_cache: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
        self._pipeline_cache: dict[tuple[str, str], tuple[dict[str, Any], Pipeline | None]] = {}
        self._index_lookup_cache: dict[tuple[str, tuple[str, ...]], tuple[tuple[int, int, int, int], dict[str, dict[str, tuple[float, float]]]]] = {}
        self._peer_lookup_cache: dict[tuple[str, tuple[str, ...]], tuple[tuple[int, int, int, int], dict[str, tuple[float, float]]]] = {}

    @staticmethod
    def _sqlite_sig(path: Path) -> tuple[int, int, int, int]:
        try:
            st = path.stat()
            m1, s1 = st.st_mtime_ns, st.st_size
        except OSError:
            m1, s1 = 0, 0
        wal = Path(f"{path}-wal")
        try:
            wst = wal.stat()
            m2, s2 = wst.st_mtime_ns, wst.st_size
        except OSError:
            m2, s2 = 0, 0
        return (m1, s1, m2, s2)

    @property
    def is_available(self) -> bool:
        return self._registry_path.exists()

    def load_registry(self) -> dict[str, Any]:
        if not self._registry_path.exists():
            raise ContractError(
                "MODEL_ARTIFACT_UNAVAILABLE",
                "Chưa có registry mô hình huấn luyện thực tế (artifacts/dnse_models/registry.json).",
            )
        if self._registry_cache is None:
            self._registry_cache = json.loads(self._registry_path.read_text(encoding="utf-8"))
        return self._registry_cache

    def load_evaluation(self, ticker: str) -> dict[str, Any]:
        code = ticker.strip().upper()
        reg = self.load_registry()
        entry = (reg.get("tickers") or {}).get(code)
        if not entry:
            raise ContractError("MODEL_ARTIFACT_UNAVAILABLE", f"Chưa có kết quả đánh giá mô hình cho mã {code}.")
        eval_path = self.artifacts_dir / entry["evaluation_path"]
        if not eval_path.exists():
            raise ContractError("MODEL_ARTIFACT_UNAVAILABLE", f"Thiếu file đánh giá mô hình cho mã {code}.")
        st = eval_path.stat()
        sig = (st.st_mtime_ns, st.st_size)
        cached_eval = self._eval_cache.get(code)
        if cached_eval is not None and cached_eval[0] == sig:
            return cached_eval[1]
        raw = eval_path.read_bytes()
        if _sha256_bytes(raw) != entry["evaluation_sha256"]:
            raise ContractError("ARTIFACT_CHECKSUM_MISMATCH", f"Checksum file đánh giá của {code} không khớp.")
        parsed = json.loads(raw.decode("utf-8"))
        self._eval_cache[code] = (sig, parsed)
        return parsed

    def load_model_pipeline(
        self,
        ticker: str,
        model_name: str | None = None,
    ) -> tuple[dict[str, Any], Pipeline | None]:
        code = ticker.strip().upper()
        reg = self.load_registry()
        t_entry = (reg.get("tickers") or {}).get(code)
        if not t_entry:
            raise ContractError("MODEL_ARTIFACT_UNAVAILABLE", f"Chưa có mô hình huấn luyện cho mã {code}.")
        chosen_name = model_name or t_entry["selected_model_name"]
        cache_key = (code, chosen_name)
        if cache_key in self._pipeline_cache:
            return self._pipeline_cache[cache_key]

        art_meta = (t_entry.get("artifacts") or {}).get(chosen_name)
        if not art_meta:
            raise ContractError("MODEL_ARTIFACT_UNAVAILABLE", f"Không tìm thấy artifact '{chosen_name}' cho mã {code}.")
        art_path = self.artifacts_dir / art_meta["relative_path"]
        if not art_path.exists():
            raise ContractError("MODEL_ARTIFACT_UNAVAILABLE", f"Thiếu file artifact '{art_meta['relative_path']}'.")
        raw = art_path.read_bytes()
        if _sha256_bytes(raw) != art_meta["file_sha256"]:
            raise ContractError("ARTIFACT_CHECKSUM_MISMATCH", f"Checksum artifact {code}/{chosen_name} không khớp.")

        doc = json.loads(raw.decode("utf-8"))
        if doc.get("schema_digest") != reg.get("schema_digest"):
            raise ContractError("MODEL_FEATURE_VERSION_MISMATCH", "Schema đặc trưng của artifact không khớp registry.")
        if _sha256_bytes(_canonical_json_bytes(doc["pipeline"])) != doc["pipeline_sha256"]:
            raise ContractError("ARTIFACT_CHECKSUM_MISMATCH", "Checksum nội dung pipeline JSON không khớp.")

        if isinstance(doc.get("pipeline"), dict) and doc["pipeline"].get("artifact_type") == "oof_stacking_meta":
            self._pipeline_cache[cache_key] = (doc, None)
            return doc, None

        pipeline = decode_pipeline(doc["pipeline"])
        self._pipeline_cache[cache_key] = (doc, pipeline)
        return doc, pipeline

    def predict_latest_session(
        self,
        ticker: str,
        stock_rows_raw: list[dict[str, Any]],
        indices_db: Path,
        *,
        stocks_db: Path | None = None,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Run real model inference on the latest observed DNSE session (no future lookahead)."""
        code = ticker.strip().upper()
        reg = self.load_registry()
        doc, pipeline = self.load_model_pipeline(code, model_name=model_name)

        expected_names = tuple(doc["feature_names"])
        index_symbols = tuple(reg["index_symbols"])
        if len(stock_rows_raw) < 60:
            raise ContractError(
                "INSUFFICIENT_INFERENCE_HISTORY",
                f"Cần ít nhất 60 phiên lịch sử để tính đặc trưng cho {code} (hiện có {len(stock_rows_raw)}).",
            )

        resolved_stocks_db = stocks_db if stocks_db is not None else (indices_db.parent.parent / "market_data.sqlite")
        stock_syms = tuple(reg["stock_symbols"])
        peer_lookup = None
        if resolved_stocks_db.exists():
            p_key = (str(resolved_stocks_db), stock_syms)
            p_sig = self._sqlite_sig(resolved_stocks_db)
            cached_peer = self._peer_lookup_cache.get(p_key)
            if cached_peer is not None and cached_peer[0] == p_sig:
                peer_lookup = cached_peer[1]
            else:
                peer_lookup = build_universe_peer_lookup(resolved_stocks_db, stock_syms)
                self._peer_lookup_cache[p_key] = (p_sig, peer_lookup)

        i_key = (str(indices_db), index_symbols)
        i_sig = self._sqlite_sig(indices_db)
        cached_idx = self._index_lookup_cache.get(i_key)
        if cached_idx is not None and cached_idx[0] == i_sig:
            index_lookup = cached_idx[1]
        else:
            index_lookup = build_index_context_lookup(indices_db, index_symbols)
            self._index_lookup_cache[i_key] = (i_sig, index_lookup)
        actual_names, dates, x_mat = build_causal_feature_matrix(
            stock_rows_raw, index_symbols, index_lookup, peer_lookup=peer_lookup
        )
        if str(doc.get("feature_version", "")).startswith("daily-d2-v1"):
            from asm_ml.forecasting._d2_upgrade import D2_GROUP_NAMES, apply_platt, build_d2_extra_features
            all_rows = {s: _read_ohlcv_series(resolved_stocks_db, s) for s in stock_syms} if resolved_stocks_db.exists() else {code: stock_rows_raw}
            all_rows[code] = stock_rows_raw
            _, x_ex, ex_slices = build_d2_extra_features(stock_rows_raw, index_lookup, all_rows, dates)
            parts = [x_mat]
            full_names = list(actual_names)
            for gname in doc.get("accepted_d2_groups", []):
                s_i, e_i = ex_slices[gname]
                parts.append(x_ex[:, s_i:e_i])
                full_names.extend(D2_GROUP_NAMES[gname])
            x_full = np.hstack(parts)
            sel_idx = doc.get("selected_feature_indices") or list(range(len(full_names)))
            actual_names = tuple(full_names[i] for i in sel_idx)
            x_mat = x_full[:, sel_idx]
        elif str(doc.get("feature_version", "")).startswith("daily-opt60-v1"):
            from asm_ml.forecasting._e3_upgrade import build_opt60_causal_features
            all_rows = {s: _read_ohlcv_series(resolved_stocks_db, s) for s in stock_syms} if resolved_stocks_db.exists() else {code: stock_rows_raw}
            all_rows[code] = stock_rows_raw
            opt_n, x_opt = build_opt60_causal_features(stock_rows_raw, all_rows, dates)
            full_names = list(actual_names) + list(opt_n)
            x_full = np.hstack([x_mat, x_opt])
            sel_idx = doc.get("selected_feature_indices") or list(range(len(full_names)))
            actual_names = tuple(full_names[i] for i in sel_idx)
            x_mat = x_full[:, sel_idx]
        elif str(doc.get("feature_version", "")).startswith("daily-optnext-v1"):
            from asm_ml.forecasting._optnext_upgrade import build_optnext_causal_features
            all_rows = {s: _read_ohlcv_series(resolved_stocks_db, s) for s in stock_syms} if resolved_stocks_db.exists() else {code: stock_rows_raw}
            all_rows[code] = stock_rows_raw
            opt_n, x_opt = build_optnext_causal_features(stock_rows_raw, all_rows, dates)
            full_names = list(actual_names) + list(opt_n)
            x_full = np.hstack([x_mat, x_opt])
            sel_idx = doc.get("selected_feature_indices") or list(range(len(full_names)))
            actual_names = tuple(full_names[i] for i in sel_idx)
            x_mat = x_full[:, sel_idx]
        if actual_names != expected_names or compute_schema_digest(actual_names) != doc["schema_digest"]:
            raise ContractError("MODEL_FEATURE_VERSION_MISMATCH", "Thứ tự hoặc phiên bản đặc trưng không khớp lúc huấn luyện.")

        x_latest = x_mat[-1:, :]
        # Stationary stock features (except optional VNINDEX/universe relative strength) must be finite
        is_custom_fv = str(doc.get("feature_version", "")).startswith(("daily-d2-v1", "daily-opt60-v1", "daily-optnext-v1"))
        if not is_custom_fv and not np.isfinite(x_latest[0, :29]).all():
            raise ContractError(
                "MISSING_REQUIRED_FEATURES",
                f"Thiếu đặc trưng kỹ thuật hợp lệ ở phiên gần nhất ({dates[-1]}) của mã {code}.",
            )

        base_probs_used: list[float] | None = None
        if pipeline is None and doc.get("pipeline", {}).get("artifact_type") == "oof_stacking_meta":
            meta_payload = doc["pipeline"]
            base_probs = []
            for base_name in meta_payload["base_models"]:
                _, base_pipe = self.load_model_pipeline(code, model_name=base_name)
                assert base_pipe is not None
                base_probs.append(float(_positive_probabilities(base_pipe, x_latest)[0]))
            base_probs_used = base_probs
            z = float(
                np.dot(
                    np.asarray(base_probs, dtype=np.float64),
                    np.asarray(meta_payload["meta_coef"], dtype=np.float64),
                )
                + float(meta_payload["meta_intercept"])
            )
            prob_up = float(1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0))))
        else:
            assert pipeline is not None
            prob_up = float(_positive_probabilities(pipeline, x_latest)[0])
        if doc.get("platt_calibration"):
            from asm_ml.forecasting._d2_upgrade import apply_platt
            prob_up = float(apply_platt(np.asarray([prob_up]), doc["platt_calibration"])[0])
        threshold = float(doc.get("decision_threshold", DECISION_THRESHOLD))
        sel_pol = doc.get("selective_policy") or {}
        sel_margin = float(sel_pol.get("confidence_margin", DEFAULT_SELECTIVE_MARGIN))
        sel_upper = round(float(sel_pol.get("upper_threshold", 0.5 + sel_margin)), 4)
        sel_lower = round(float(sel_pol.get("lower_threshold", 0.5 - sel_margin)), 4)
        min_base_agree = int(sel_pol.get("min_base_agreement", 0))
        base_agree_count: int | None = None
        base_model_count: int | None = None
        consensus_ok = True
        if base_probs_used:
            base_model_count = len(base_probs_used)
            up_votes = sum(1 for p in base_probs_used if p >= 0.5)
            base_agree_count = up_votes if prob_up >= 0.5 else (base_model_count - up_votes)
            if min_base_agree > 0:
                consensus_ok = base_agree_count >= min_base_agree
        agree_suffix = (
            f" · {base_agree_count}/{base_model_count} mô hình đồng thuận"
            if base_agree_count is not None and base_model_count is not None and min_base_agree > 0
            else ""
        )
        if prob_up >= sel_upper and consensus_ok:
            signal_band = "high_confidence_up"
            signal_label = f"Tăng (tin cậy cao{agree_suffix})"
            is_high_conf = True
        elif prob_up <= sel_lower and consensus_ok:
            signal_band = "high_confidence_down"
            signal_label = f"Giảm/đứng giá (tin cậy cao{agree_suffix})"
            is_high_conf = True
        else:
            signal_band = "neutral_abstain"
            signal_label = "Trung lập (chưa đủ tin cậy)"
            is_high_conf = False
        prob_up_r = round(prob_up, 4)
        prob_down_r = round(1.0 - prob_up_r, 4)
        predicted_label = 1 if prob_up >= threshold else 0
        predicted_at = datetime.now(timezone.utc).astimezone(_ICT).isoformat(timespec="seconds")

        return {
            "is_mock": False,
            "ticker": code,
            "horizon": str(doc.get("horizon") or "1d"),
            "horizon_sessions": int(doc.get("horizon_sessions") or 1),
            "horizon_label": str(doc.get("horizon_label") or "Phiên giao dịch kế tiếp (Chuẩn ASM)"),
            "input_session": dates[-1],
            "predicted_label": predicted_label,
            "probability_up": prob_up_r,
            "probability_down": prob_down_r,
            "decision_threshold": threshold,
            "confidence_margin": round(sel_margin, 4),
            "selective_lower_threshold": sel_lower,
            "selective_upper_threshold": sel_upper,
            "min_base_agreement": min_base_agree,
            "base_agreement_count": base_agree_count,
            "base_model_count": base_model_count,
            "signal_band": signal_band,
            "signal_label": signal_label,
            "is_high_confidence": is_high_conf,
            "model_name": doc["model_name"],
            "model_id": doc["model_id"],
            "model_version": f"v{doc.get('model_version', '2.0.0-d2-candidate')} ({doc['trained_at'][:10]})",
            "model_role": doc.get("model_role", "D2 Candidate"),
            "artifact_sha256": doc["pipeline_sha256"][:16],
            "feature_version": doc["feature_version"],
            "predicted_at": predicted_at,
            "actual_label": None,
            "data_source": "DNSE OpenAPI + Real Trained Model Artifact",
            "data_quality_status": "Đã xác thực đặc trưng & checksum artifact (JSON codec)",
        }


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "DECISION_THRESHOLD",
    "FEATURE_VERSION",
    "MODEL_SPECS",
    "RealDNSEArtifactPredictor",
    "RealTrainingSummary",
    "build_causal_feature_matrix",
    "compute_schema_digest",
    "feature_schema_names",
    "train_and_save_dnse_models",
]
