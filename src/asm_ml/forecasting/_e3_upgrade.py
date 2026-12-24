"""E3 Fast Track: Horizon-specific feature pruning, balanced weighting, and Walk-Forward optimization.

Saves candidate artifacts strictly to isolated ``artifacts/dnse_models_e3_candidate*``
directories; never modifies AI V1 Production artifacts, APIs, or SQLite stores.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from asm_ml.core.errors import ContractError
from asm_ml.forecasting._d2_upgrade import (
    D2_GROUP_NAMES,
    D2_MODEL_SPECS,
    _build_d2_pipeline,
    _d2_candidate_grid,
    _e1_wf_score,
    _select_e1_threshold_on_val,
    apply_platt,
    build_d2_extra_features,
    fit_platt_if_improved,
    select_features_train_only,
)
from asm_ml.registry._daily_artifact_codec import decode_pipeline, encode_pipeline

_ICT = timezone(timedelta(hours=7))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def select_e3_features_train_only(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    corr_threshold: float = 0.88,
    top_k: int = 24,
    seed: int = 42,
) -> list[int]:
    """Prune collinear features and rank top-K by Mutual Information strictly on Train."""
    base_kept = select_features_train_only(x_train, corr_threshold=corr_threshold)
    if len(base_kept) <= top_k or len(np.unique(y_train)) < 2:
        return base_kept

    imp = SimpleImputer(strategy="median")
    x_sub = imp.fit_transform(x_train[:, base_kept])
    mi = mutual_info_classif(x_sub, y_train, random_state=seed)
    ranked_pos = np.argsort(mi)[::-1][:top_k]
    return sorted(base_kept[int(p)] for p in ranked_pos)


def _fit_with_balanced_weights(pipe: Pipeline, x_tr: np.ndarray, y_tr: np.ndarray) -> Pipeline:
    sw = compute_sample_weight(class_weight="balanced", y=y_tr)
    pipe.fit(x_tr, y_tr, model__sample_weight=sw)
    return pipe


def _e3_horizon_config(horizon_sessions: int) -> dict[str, Any]:
    """Horizon-specific feature groups & top-K regularization."""
    if horizon_sessions == 1:
        return {
            "groups": ("G_REGIME_BREADTH",),
            "top_k": 20,
            "corr_threshold": 0.88,
            "use_balanced_weights": True,
        }
    if horizon_sessions == 5:
        return {
            "groups": ("G_MOM_FLOW", "G_REGIME_BREADTH"),
            "top_k": 22,
            "corr_threshold": 0.88,
            "use_balanced_weights": True,
        }
    return {
        "groups": ("G_VOL_TREND", "G_LONG_DD", "G_REGIME_BREADTH"),
        "top_k": 26,
        "corr_threshold": 0.88,
        "use_balanced_weights": True,
    }


def train_e3_candidate_models(
    *,
    data_dir: str | Path,
    config_dir: str | Path,
    artifacts_dir: str | Path,
    horizon_sessions: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Train E3 horizon-optimized candidate models into isolated candidate directory."""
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
            f"Refusing to write E3 candidate models into protected production directory: {out_root}",
        )

    h_cfg = _e3_horizon_config(horizon_sessions)
    kept_groups: tuple[str, ...] = h_cfg["groups"]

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
    sel_indices = select_e3_features_train_only(
        x_pool_tr, y_pool_tr, corr_threshold=h_cfg["corr_threshold"], top_k=h_cfg["top_k"], seed=seed
    )
    selected_feature_names = tuple(full_feature_names[i] for i in sel_indices)
    schema_digest = compute_schema_digest(selected_feature_names)
    feature_version = f"daily-d2-v1+{'+'.join(kept_groups)}+e3fs{len(sel_indices)}"

    def _eval_e3_wf_pooled(kind: str, params: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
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
            pipe = _fit_with_balanced_weights(_build_d2_pipeline(kind, params, seed=seed), x_pool_tv[tr_m][:, sel_indices], y_tr_f)
            probs = pipe.predict_proba(x_pool_tv[va_m][:, sel_indices])[:, 1]
            maj = 1 if int(np.sum(y_tr_f == 1)) >= int(np.sum(y_tr_f == 0)) else 0
            ev = _evaluate_predictions(y_va_f, probs, threshold=DECISION_THRESHOLD, majority_class=maj)
            ev["fold"] = fi + 1
            ev["val_start"] = u_dates[vs_i]
            ev["val_end"] = u_dates[ve_i - 1]
            fold_evs.append({k: v for k, v in ev.items() if k != "roc_curve"})
            pred_rates.append(float(np.mean(probs >= DECISION_THRESHOLD)))
        return _e1_wf_score(fold_evs, pred_rates), fold_evs

    best_pooled: dict[str, dict[str, Any]] = {}
    for disp_name, m_id, m_kind in D2_MODEL_SPECS:
        best_cfg, best_score, best_folds = None, -999.0, []
        for params in _d2_candidate_grid(m_kind):
            sc, f_evs = _eval_e3_wf_pooled(m_kind, params)
            if best_cfg is None or sc > best_score:
                best_cfg, best_score, best_folds = params, sc, f_evs
        assert best_cfg is not None
        pipe = _fit_with_balanced_weights(_build_d2_pipeline(m_kind, best_cfg, seed=seed), x_pool_tr[:, sel_indices], y_pool_tr)
        enc = encode_pipeline(pipe)
        restored = decode_pipeline(enc)
        diff = float(np.max(np.abs(pipe.predict_proba(x_pool_tr[:32, sel_indices]) - restored.predict_proba(x_pool_tr[:32, sel_indices]))))
        if diff > 1e-12:
            raise ContractError("ARTIFACT_ROUNDTRIP_DRIFT", f"Codec drift {diff} for {m_kind}")
        best_pooled[disp_name] = {
            "model_id": m_id, "model_kind": m_kind, "params": best_cfg,
            "wf_score": best_score, "wf_folds": best_folds, "pipeline": restored,
        }

    # Global purged expanding-window OOF Stacking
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
            bp = _fit_with_balanced_weights(_build_d2_pipeline(m_kind, best_pooled[disp_name]["params"], seed=seed), x_pool_tr[tr_m][:, sel_indices], y_tr_g)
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
                lp = _fit_with_balanced_weights(_build_d2_pipeline(m_kind, pool_info["params"], seed=seed), x_tv_s[tr_m], y_tv_s[tr_m])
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
                local_pipe = _fit_with_balanced_weights(_build_d2_pipeline(m_kind, pool_info["params"], seed=seed), x_tr_s, y_tr_s)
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

            platt_params, cal_info = fit_platt_if_improved(raw_cal, y_cal_s)
            if platt_params is not None and float(np.std(apply_platt(raw_vc, platt_params))) < 0.02:
                platt_params = None
                cal_info = {"method": "none_raw_spread_guard"}

            cal_va = apply_platt(raw_va, platt_params)
            cal_vc = apply_platt(raw_vc, platt_params)
            cal_te = apply_platt(raw_te, platt_params)

            best_thr, val_ev = _select_e1_threshold_on_val(y_va_s, cal_va, majority_class=maj_cls, eval_fn=_evaluate_predictions)
            val_ev["wf_composite_score"] = wf_sc
            val_ev["wf_accuracy"] = round(float(np.mean([e["accuracy"] for e in wf_evs])), 4) if wf_evs else None
            val_ev["wf_balanced_accuracy"] = round(float(np.mean([e["balanced_accuracy"] for e in wf_evs])), 4) if wf_evs else None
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
                "model_role": "E3 Fast Track Candidate",
                "source_mode": source_mode,
                "model_version": "2.2.0-e3-candidate",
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
                    "selection_basis": "E3 Validation locked before Test",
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
            st_wf_sc = _e1_wf_score([st_val_ev], [float(np.mean(st_va_p >= st_thr))])
            st_margin, _ = _select_confidence_margin_on_val(y_vc_s, st_vc_p)
            st_test_ev = _evaluate_predictions(y_te_s, st_te_p, threshold=st_thr, majority_class=maj_cls)
            st_test_sel = _evaluate_selective_predictions(y_te_s, st_te_p, margin=st_margin)
            st_test_ev["selective_prediction"] = st_test_sel
            st_test_ev["selective_margin"] = st_margin
            st_test_ev["selective_accuracy"] = st_test_sel["accuracy"]
            st_test_ev["selective_coverage"] = st_test_sel["coverage"]
            st_test_ev["calibration"] = st_cal_info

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
                "model_role": "E3 Fast Track Candidate",
                "model_version": "2.2.0-e3-candidate",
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
        "walk_forward_folds_pooled": {k: v["wf_folds"] for k, v in best_pooled.items()},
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
        "walk_forward_folds_pooled": reg_doc["walk_forward_folds_pooled"],
        "per_ticker": per_ticker_summary,
    }


def build_fast60_causal_features(
    rows: list[dict[str, Any]],
    all_stock_rows: dict[str, list[dict[str, Any]]],
    dates: list[str],
) -> tuple[tuple[str, ...], np.ndarray]:
    """Strictly causal cross-sectional mean-reversion & candlestick features for 1d/5d."""
    names = (
        "xs_ret1_z",
        "xs_ret3_z",
        "xs_ret5_z",
        "intraday_oc_ret",
        "upper_wick_ratio",
        "lower_wick_ratio",
        "dist_high_20",
        "dist_low_20",
        "vol_price_div_5",
    )
    n = len(rows)
    mat = np.full((n, len(names)), np.nan, dtype=np.float64)
    if n == 0:
        return names, mat

    # Precompute causal universe returns per date
    uni_rets: dict[str, dict[str, tuple[float, float, float]]] = {}
    for sym, srows in all_stock_rows.items():
        sc = [float(r["close"]) for r in srows]
        sd = [str(r["trading_date"]) for r in srows]
        for i in range(5, len(srows)):
            r1 = (sc[i] / sc[i - 1] - 1.0) if sc[i - 1] > 0 else np.nan
            r3 = (sc[i] / sc[i - 3] - 1.0) if sc[i - 3] > 0 else np.nan
            r5 = (sc[i] / sc[i - 5] - 1.0) if sc[i - 5] > 0 else np.nan
            uni_rets.setdefault(sd[i], {})[sym] = (r1, r3, r5)

    opens = np.asarray([float(r["open"]) for r in rows], dtype=np.float64)
    highs = np.asarray([float(r["high"]) for r in rows], dtype=np.float64)
    lows = np.asarray([float(r["low"]) for r in rows], dtype=np.float64)
    closes = np.asarray([float(r["close"]) for r in rows], dtype=np.float64)
    vols = np.asarray([float(r.get("volume") or 0.0) for r in rows], dtype=np.float64)

    for i in range(n):
        d = dates[i]
        u = uni_rets.get(d, {})
        if i >= 5 and len(u) >= 3:
            r1s = [v[0] for v in u.values() if isfinite(v[0])]
            r3s = [v[1] for v in u.values() if isfinite(v[1])]
            r5s = [v[2] for v in u.values() if isfinite(v[2])]
            c_r1 = (closes[i] / closes[i - 1] - 1.0) if closes[i - 1] > 0 else np.nan
            c_r3 = (closes[i] / closes[i - 3] - 1.0) if closes[i - 3] > 0 else np.nan
            c_r5 = (closes[i] / closes[i - 5] - 1.0) if closes[i - 5] > 0 else np.nan
            if r1s and isfinite(c_r1) and np.std(r1s) > 1e-8:
                mat[i, 0] = (c_r1 - float(np.mean(r1s))) / float(np.std(r1s))
            if r3s and isfinite(c_r3) and np.std(r3s) > 1e-8:
                mat[i, 1] = (c_r3 - float(np.mean(r3s))) / float(np.std(r3s))
            if r5s and isfinite(c_r5) and np.std(r5s) > 1e-8:
                mat[i, 2] = (c_r5 - float(np.mean(r5s))) / float(np.std(r5s))

        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        rng = max(h - l, 1e-9)
        if o > 0:
            mat[i, 3] = (c - o) / o
        mat[i, 4] = (h - max(o, c)) / rng
        mat[i, 5] = (min(o, c) - l) / rng
        if i >= 19:
            h20 = float(np.max(highs[i - 19 : i + 1]))
            l20 = float(np.min(lows[i - 19 : i + 1]))
            if h20 > 0:
                mat[i, 6] = (c - h20) / h20
            if l20 > 0:
                mat[i, 7] = (c - l20) / l20
            v20 = float(np.mean(vols[i - 19 : i + 1]))
            if i >= 5 and v20 > 0 and closes[i - 5] > 0:
                r5_self = (c / closes[i - 5]) - 1.0
                mat[i, 8] = r5_self * ((vols[i] / v20) - 1.0)
    return names, mat


def train_fast60_candidate_models(
    *,
    data_dir: str | Path,
    config_dir: str | Path,
    artifacts_dir: str | Path,
    horizon_sessions: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Train 1d or 5d Fast60 candidate models using cross-sectional + Walk-Forward selection."""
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

    if horizon_sessions not in (1, 5):
        raise ContractError("UNSUPPORTED_HORIZON", "Fast60 is restricted to 1d and 5d only.")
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
        xs_n, x_xs = build_fast60_causal_features(rows, all_stock_rows, dates)
        full_feature_names = f0_n + xs_n
        x_all = np.hstack([x_f0, x_xs])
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
            "x_tr": x_full[tr_m], "y_tr": y_s[tr_m], "x_va": x_full[va_m], "y_va": y_s[va_m],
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

    sel_indices = select_features_train_only(x_pool_tr, corr_threshold=0.90)
    selected_feature_names = tuple(full_feature_names[i] for i in sel_indices)
    schema_digest = compute_schema_digest(selected_feature_names)
    feature_version = f"daily-fast60-v1+xs{len(sel_indices)}"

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
            pipe = _build_d2_pipeline(kind, params, seed=seed)
            pipe.fit(x_pool_tv[tr_m][:, sel_indices], y_tr_f)
            probs = pipe.predict_proba(x_pool_tv[va_m][:, sel_indices])[:, 1]
            maj = 1 if int(np.sum(y_tr_f == 1)) >= int(np.sum(y_tr_f == 0)) else 0
            ev = _evaluate_predictions(y_va_f, probs, threshold=DECISION_THRESHOLD, majority_class=maj)
            ev["fold"] = fi + 1
            fold_evs.append({k: v for k, v in ev.items() if k != "roc_curve"})
            pred_rates.append(float(np.mean(probs >= DECISION_THRESHOLD)))
        return _e1_wf_score(fold_evs, pred_rates), fold_evs

    best_pooled: dict[str, dict[str, Any]] = {}
    for disp_name, m_id, m_kind in D2_MODEL_SPECS:
        best_cfg, best_score, best_folds = None, -999.0, []
        for params in _d2_candidate_grid(m_kind):
            sc, f_evs = _eval_wf(m_kind, params)
            if best_cfg is None or sc > best_score:
                best_cfg, best_score, best_folds = params, sc, f_evs
        assert best_cfg is not None
        pipe = _build_d2_pipeline(m_kind, best_cfg, seed=seed)
        pipe.fit(x_pool_tr[:, sel_indices], y_pool_tr)
        restored = decode_pipeline(encode_pipeline(pipe))
        best_pooled[disp_name] = {
            "model_id": m_id, "model_kind": m_kind, "params": best_cfg,
            "wf_score": best_score, "wf_folds": best_folds, "pipeline": restored,
        }

    # Global OOF Stacking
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
    stack_meta = _fit_nonneg_meta_logistic(np.vstack(oof_x_parts), np.concatenate(oof_y_parts)) if oof_x_parts else None

    out_root.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(timezone.utc).astimezone(_ICT).isoformat(timespec="seconds")
    registry_tickers: dict[str, Any] = {}
    per_ticker_summary: dict[str, Any] = {}

    for sym in stock_symbols:
        p_rec = prepared[sym]
        x_tr_s, x_va_s, x_cal_s, x_vc_s, x_tv_s, x_te_s = (
            p_rec["x_tr"][:, sel_indices], p_rec["x_va"][:, sel_indices], p_rec["x_cal"][:, sel_indices],
            p_rec["x_vc"][:, sel_indices], p_rec["x_tv"][:, sel_indices], p_rec["x_te"][:, sel_indices],
        )
        y_tr_s, y_va_s, y_cal_s, y_vc_s, y_tv_s, y_te_s = (
            p_rec["y_tr"], p_rec["y_va"], p_rec["y_cal"], p_rec["y_vc"], p_rec["y_tv"], p_rec["y_te"]
        )
        d_tv_s = p_rec["d_tv"]
        maj_cls = 1 if int(np.sum(y_tr_s == 1)) >= int(np.sum(y_tr_s == 0)) else 0

        ticker_dir = out_root / sym
        ticker_dir.mkdir(parents=True, exist_ok=True)
        artifact_entries: dict[str, Any] = {}
        val_rows, test_rows, base_pipes = [], [], []
        best_single_name, best_single_score = None, -999.0

        for disp_name, m_id, m_kind in D2_MODEL_SPECS:
            pool_info = best_pooled[disp_name]
            pool_pipe = pool_info["pipeline"]
            u_d_t = sorted(set(d_tv_s.tolist()))
            edges_t = np.linspace(max(80, len(u_d_t) // 2), len(u_d_t), 5, dtype=int)
            wf_pool_evs, wf_pool_rates = [], []
            for fi in range(4):
                vs_i, ve_i = int(edges_t[fi]), int(edges_t[fi + 1])
                if vs_i - purge_gap < 60 or ve_i <= vs_i:
                    continue
                va_m = (d_tv_s >= u_d_t[vs_i]) & (d_tv_s <= u_d_t[ve_i - 1])
                if int(np.sum(va_m)) < 20 or len(np.unique(y_tv_s[va_m])) < 2:
                    continue
                pp_p = _positive_probabilities(pool_pipe, x_tv_s[va_m])
                wf_pool_evs.append(_evaluate_predictions(y_tv_s[va_m], pp_p, threshold=DECISION_THRESHOLD, majority_class=maj_cls))
                wf_pool_rates.append(float(np.mean(pp_p >= DECISION_THRESHOLD)))

            wf_sc = _e1_wf_score(wf_pool_evs, wf_pool_rates)
            base_pipes.append(pool_pipe)

            raw_va, raw_cal, raw_vc, raw_te = (
                _positive_probabilities(pool_pipe, x_va_s),
                _positive_probabilities(pool_pipe, x_cal_s),
                _positive_probabilities(pool_pipe, x_vc_s),
                _positive_probabilities(pool_pipe, x_te_s),
            )
            platt_params, cal_info = fit_platt_if_improved(raw_cal, y_cal_s)
            if platt_params is not None and float(np.std(apply_platt(raw_vc, platt_params))) < 0.02:
                platt_params = None
                cal_info = {"method": "none_raw_spread_guard"}

            cal_va = apply_platt(raw_va, platt_params)
            cal_vc = apply_platt(raw_vc, platt_params)
            cal_te = apply_platt(raw_te, platt_params)

            best_thr, val_ev = _select_e1_threshold_on_val(y_va_s, cal_va, majority_class=maj_cls, eval_fn=_evaluate_predictions)
            val_ev["wf_composite_score"] = wf_sc
            val_ev["calibration"] = cal_info
            sel_margin, _ = _select_confidence_margin_on_val(y_vc_s, cal_vc)
            test_ev = _evaluate_predictions(y_te_s, cal_te, threshold=best_thr, majority_class=maj_cls)
            test_sel = _evaluate_selective_predictions(y_te_s, cal_te, margin=sel_margin)
            test_ev["selective_prediction"] = test_sel
            test_ev["selective_accuracy"] = test_sel["accuracy"]
            test_ev["selective_coverage"] = test_sel["coverage"]

            if best_single_name is None or wf_sc > best_single_score:
                best_single_name, best_single_score = disp_name, wf_sc

            enc_pipe = encode_pipeline(pool_pipe)
            pipe_sha = _sha256_bytes(_canonical_json_bytes(enc_pipe))
            art_doc = {
                "schema_version": "asm-dnse-daily-artifact-v1",
                "evidence_class": "real_dnse",
                "ticker": sym, "model_id": m_id, "model_name": disp_name, "model_kind": m_kind,
                "model_role": "Fast60 Candidate", "model_version": "2.3.0-fast60", "trained_at": trained_at,
                "horizon": horizon_code, "horizon_sessions": horizon_sessions, "horizon_label": horizon_label,
                "decision_threshold": best_thr, "platt_calibration": platt_params,
                "selective_policy": {"confidence_margin": round(float(sel_margin), 4), "lower_threshold": round(0.5 - float(sel_margin), 4), "upper_threshold": round(0.5 + float(sel_margin), 4)},
                "feature_version": feature_version, "feature_names": list(selected_feature_names),
                "selected_feature_indices": sel_indices, "schema_digest": schema_digest,
                "validation_metrics": {k: v for k, v in val_ev.items() if k != "roc_curve"},
                "test_metrics": {k: v for k, v in test_ev.items() if k != "roc_curve"},
                "pipeline_sha256": pipe_sha, "pipeline": enc_pipe,
            }
            art_path = ticker_dir / f"{m_id}.json"
            art_bytes = json.dumps(art_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            art_path.write_bytes(art_bytes)
            artifact_entries[disp_name] = {
                "model_id": m_id, "model_kind": m_kind, "relative_path": f"{sym}/{m_id}.json",
                "file_sha256": _sha256_bytes(art_bytes), "pipeline_sha256": pipe_sha,
            }
            val_rows.append({"model": disp_name, "model_id": m_id, **{k: v for k, v in val_ev.items() if k != "roc_curve"}})
            test_rows.append({"model": disp_name, "model_id": m_id, **{k: v for k, v in test_ev.items() if k != "roc_curve"}})

        selected_name = best_single_name
        assert selected_name is not None
        if stack_meta is not None:
            coef, intercept = stack_meta
            va_base = np.column_stack([_positive_probabilities(bp, x_va_s) for bp in base_pipes])
            cal_base = np.column_stack([_positive_probabilities(bp, x_cal_s) for bp in base_pipes])
            vc_base = np.column_stack([_positive_probabilities(bp, x_vc_s) for bp in base_pipes])
            te_base = np.column_stack([_positive_probabilities(bp, x_te_s) for bp in base_pipes])
            st_platt, _ = fit_platt_if_improved(_predict_meta_probs(cal_base, coef, intercept), y_cal_s)
            if st_platt is not None and float(np.std(apply_platt(_predict_meta_probs(vc_base, coef, intercept), st_platt))) < 0.02:
                st_platt = None
            st_va_p = apply_platt(_predict_meta_probs(va_base, coef, intercept), st_platt)
            st_vc_p = apply_platt(_predict_meta_probs(vc_base, coef, intercept), st_platt)
            st_te_p = apply_platt(_predict_meta_probs(te_base, coef, intercept), st_platt)
            st_thr, st_val_ev = _select_e1_threshold_on_val(y_va_s, st_va_p, majority_class=maj_cls, eval_fn=_evaluate_predictions)
            st_wf_sc = _e1_wf_score([st_val_ev], [float(np.mean(st_va_p >= st_thr))])
            st_margin, _ = _select_confidence_margin_on_val(y_vc_s, st_vc_p)
            st_test_ev = _evaluate_predictions(y_te_s, st_te_p, threshold=st_thr, majority_class=maj_cls)
            st_test_sel = _evaluate_selective_predictions(y_te_s, st_te_p, margin=st_margin)
            st_test_ev["selective_prediction"] = st_test_sel
            st_test_ev["selective_accuracy"] = st_test_sel["accuracy"]
            st_test_ev["selective_coverage"] = st_test_sel["coverage"]
            if st_wf_sc > best_single_score + 0.01:
                selected_name = "OOF Stacking (Meta-Model)"
            meta_payload = {"schema_version": "asm-dnse-oof-meta-v1", "artifact_type": "oof_stacking_meta", "base_models": [m[0] for m in D2_MODEL_SPECS], "meta_coef": [round(float(c), 8) for c in coef.tolist()], "meta_intercept": round(float(intercept), 8)}
            m_sha = _sha256_bytes(_canonical_json_bytes(meta_payload))
            st_doc = {
                "schema_version": "asm-dnse-daily-artifact-v1", "evidence_class": "real_dnse", "ticker": sym,
                "model_id": "asm_daily_oof_stacking", "model_name": "OOF Stacking (Meta-Model)", "model_kind": "oof_stacking_meta",
                "model_role": "Fast60 Candidate", "model_version": "2.3.0-fast60", "trained_at": trained_at,
                "horizon": horizon_code, "horizon_sessions": horizon_sessions, "decision_threshold": st_thr, "platt_calibration": st_platt,
                "feature_version": feature_version, "feature_names": list(selected_feature_names), "selected_feature_indices": sel_indices, "schema_digest": schema_digest,
                "validation_metrics": {k: v for k, v in st_val_ev.items() if k != "roc_curve"},
                "test_metrics": {k: v for k, v in st_test_ev.items() if k != "roc_curve"},
                "pipeline_sha256": m_sha, "pipeline": meta_payload,
            }
            st_path = ticker_dir / "asm_daily_oof_stacking.json"
            st_bytes = json.dumps(st_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            st_path.write_bytes(st_bytes)
            artifact_entries["OOF Stacking (Meta-Model)"] = {"model_id": "asm_daily_oof_stacking", "model_kind": "oof_stacking_meta", "relative_path": f"{sym}/asm_daily_oof_stacking.json", "file_sha256": _sha256_bytes(st_bytes), "pipeline_sha256": m_sha}
            val_rows.append({"model": "OOF Stacking (Meta-Model)", "model_id": "asm_daily_oof_stacking", **{k: v for k, v in st_val_ev.items() if k != "roc_curve"}})
            test_rows.append({"model": "OOF Stacking (Meta-Model)", "model_id": "asm_daily_oof_stacking", **{k: v for k, v in st_test_ev.items() if k != "roc_curve"}})

        maj_base = round(float(np.mean(y_te_s == maj_cls)), 4)
        ev_doc = {"is_mock": False, "supported": True, "evidence_class": "real_dnse", "ticker": sym, "horizon": horizon_code, "horizon_sessions": horizon_sessions, "horizon_label": horizon_label, "trained_at": trained_at, "selected_model_name": selected_name, "sample_count": int(len(y_te_s)), "majority_baseline_accuracy": maj_base, "validation_models": val_rows, "models": test_rows}
        ev_path = ticker_dir / "evaluation.json"
        ev_bytes = json.dumps(ev_doc, ensure_ascii=False, indent=2).encode("utf-8")
        ev_path.write_bytes(ev_bytes)
        registry_tickers[sym] = {"selected_model_name": selected_name, "evaluation_path": f"{sym}/evaluation.json", "evaluation_sha256": _sha256_bytes(ev_bytes), "artifacts": artifact_entries}
        sel_te = next(r for r in test_rows if r["model"] == selected_name)
        per_ticker_summary[sym] = {"selected_model": selected_name, "test_accuracy": sel_te["accuracy"], "test_bal_acc": sel_te["balanced_accuracy"], "roc_auc": sel_te["roc_auc"], "log_loss": sel_te["log_loss"], "selective_accuracy": sel_te["selective_accuracy"], "selective_coverage": sel_te["selective_coverage"]}

    reg_doc = {
        "schema_version": "asm-dnse-registry-v1", "evidence_class": "real_dnse", "trained_at": trained_at,
        "horizon": horizon_code, "horizon_sessions": horizon_sessions, "horizon_label": horizon_label,
        "feature_version": feature_version, "feature_names": list(selected_feature_names),
        "walk_forward_folds_pooled": {k: v["wf_folds"] for k, v in best_pooled.items()},
        "schema_digest": schema_digest, "index_symbols": list(index_symbols), "stock_symbols": list(stock_symbols),
        "runtime_versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__}, "tickers": registry_tickers,
    }
    (out_root / "registry.json").write_text(json.dumps(reg_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"horizon": horizon_code, "artifacts_dir": str(out_root), "selected_feature_count": len(selected_feature_names), "walk_forward_folds_pooled": reg_doc["walk_forward_folds_pooled"], "per_ticker": per_ticker_summary}


def build_opt60_causal_features(
    rows: list[dict[str, Any]],
    all_stock_rows: dict[str, list[dict[str, Any]]],
    dates: list[str],
) -> tuple[tuple[str, ...], np.ndarray]:
    """Strictly causal ATR-normalized momentum, bank-sector basket, and breadth features."""
    names = (
        "ret1_over_atr14",
        "ret5_over_atr14",
        "dist_sma20_over_atr14",
        "bank_basket_ret1",
        "bank_basket_ret5",
        "mkt_breadth_up1",
        "mkt_breadth_up5",
        "xs_ret1_z",
        "intraday_oc_ret",
    )
    n = len(rows)
    mat = np.full((n, len(names)), np.nan, dtype=np.float64)
    if n == 0:
        return names, mat

    banks = {"VCB", "BID", "CTG", "TCB", "VPB", "MBB"}
    uni_rets: dict[str, dict[str, tuple[float, float]]] = {}
    for sym, srows in all_stock_rows.items():
        sc = [float(r["close"]) for r in srows]
        sd = [str(r["trading_date"]) for r in srows]
        for i in range(5, len(srows)):
            r1 = (sc[i] / sc[i - 1] - 1.0) if sc[i - 1] > 0 else np.nan
            r5 = (sc[i] / sc[i - 5] - 1.0) if sc[i - 5] > 0 else np.nan
            uni_rets.setdefault(sd[i], {})[sym] = (r1, r5)

    opens = np.asarray([float(r["open"]) for r in rows], dtype=np.float64)
    highs = np.asarray([float(r["high"]) for r in rows], dtype=np.float64)
    lows = np.asarray([float(r["low"]) for r in rows], dtype=np.float64)
    closes = np.asarray([float(r["close"]) for r in rows], dtype=np.float64)

    for i in range(n):
        c = closes[i]
        o = opens[i]
        if o > 0:
            mat[i, 8] = (c - o) / o
        if i >= 19 and c > 0:
            trs = [
                max(highs[j] - lows[j], abs(highs[j] - closes[j - 1]), abs(lows[j] - closes[j - 1]))
                for j in range(i - 13, i + 1)
            ]
            atr_pct = float(np.mean(trs)) / c
            if atr_pct > 1e-6:
                r1 = (c / closes[i - 1] - 1.0) if closes[i - 1] > 0 else 0.0
                r5 = (c / closes[i - 5] - 1.0) if closes[i - 5] > 0 else 0.0
                sma20 = float(np.mean(closes[i - 19 : i + 1]))
                mat[i, 0] = r1 / atr_pct
                mat[i, 1] = r5 / atr_pct
                mat[i, 2] = ((c - sma20) / c) / atr_pct

        u = uni_rets.get(dates[i], {})
        if u:
            b1 = [v[0] for s, v in u.items() if s in banks and isfinite(v[0])]
            b5 = [v[1] for s, v in u.items() if s in banks and isfinite(v[1])]
            u1 = [v[0] for v in u.values() if isfinite(v[0])]
            u5 = [v[1] for v in u.values() if isfinite(v[1])]
            if b1:
                mat[i, 3] = float(np.mean(b1))
            if b5:
                mat[i, 4] = float(np.mean(b5))
            if u1:
                mat[i, 5] = float(np.mean([1.0 if x > 0 else 0.0 for x in u1]))
                if i >= 1 and closes[i - 1] > 0 and np.std(u1) > 1e-8:
                    mat[i, 7] = ((c / closes[i - 1] - 1.0) - float(np.mean(u1))) / float(np.std(u1))
            if u5:
                mat[i, 6] = float(np.mean([1.0 if x > 0 else 0.0 for x in u5]))
    return names, mat


def _time_decay_weights(dates_arr: np.ndarray, *, half_life_sessions: float = 500.0) -> np.ndarray:
    """Strictly causal recency weights computed on Train dates only."""
    u_dates = sorted(set(dates_arr.tolist()))
    pos_map = {d: idx for idx, d in enumerate(u_dates)}
    max_pos = max(1, len(u_dates) - 1)
    ages = np.asarray([max_pos - pos_map[d] for d in dates_arr.tolist()], dtype=np.float64)
    return np.exp(-np.log(2.0) * ages / half_life_sessions)


def train_opt60_candidate_models(
    *,
    data_dir: str | Path,
    config_dir: str | Path,
    artifacts_dir: str | Path,
    horizon_sessions: int = 1,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Opt60 candidate for 1d or 5d with ATR-normalized, sector-basket, and recency-weighted WF."""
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

    if horizon_sessions not in (1, 5):
        raise ContractError("UNSUPPORTED_HORIZON", "Opt60 targets 1d and 5d only.")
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
        opt_n, x_opt = build_opt60_causal_features(rows, all_stock_rows, dates)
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

    sel_indices = select_features_train_only(x_pool_tr, corr_threshold=0.90)
    selected_feature_names = tuple(full_feature_names[i] for i in sel_indices)
    schema_digest = compute_schema_digest(selected_feature_names)
    feature_version = f"daily-opt60-v1+fs{len(sel_indices)}"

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
            sw = _time_decay_weights(d_pool_tv[tr_m], half_life_sessions=500.0)
            pipe = _build_d2_pipeline(kind, params, seed=seed)
            pipe.fit(x_pool_tv[tr_m][:, sel_indices], y_tr_f, model__sample_weight=sw)
            probs = pipe.predict_proba(x_pool_tv[va_m][:, sel_indices])[:, 1]
            maj = 1 if int(np.sum(y_tr_f == 1)) >= int(np.sum(y_tr_f == 0)) else 0
            ev = _evaluate_predictions(y_va_f, probs, threshold=DECISION_THRESHOLD, majority_class=maj)
            ev["fold"] = fi + 1
            fold_evs.append({k: v for k, v in ev.items() if k != "roc_curve"})
            pred_rates.append(float(np.mean(probs >= DECISION_THRESHOLD)))
        return _e1_wf_score(fold_evs, pred_rates), fold_evs

    best_pooled: dict[str, dict[str, Any]] = {}
    for disp_name, m_id, m_kind in D2_MODEL_SPECS:
        best_cfg, best_score, best_folds = None, -999.0, []
        for params in _d2_candidate_grid(m_kind):
            sc, f_evs = _eval_wf(m_kind, params)
            if best_cfg is None or sc > best_score:
                best_cfg, best_score, best_folds = params, sc, f_evs
        assert best_cfg is not None
        sw_tr = _time_decay_weights(d_pool_tr, half_life_sessions=500.0)
        pipe = _build_d2_pipeline(m_kind, best_cfg, seed=seed)
        pipe.fit(x_pool_tr[:, sel_indices], y_pool_tr, model__sample_weight=sw_tr)
        restored = decode_pipeline(encode_pipeline(pipe))
        best_pooled[disp_name] = {
            "model_id": m_id, "model_kind": m_kind, "params": best_cfg,
            "wf_score": best_score, "wf_folds": best_folds, "pipeline": restored,
        }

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
        sw_g = _time_decay_weights(d_pool_tr[tr_m], half_life_sessions=500.0)
        cols = []
        for disp_name, _, m_kind in D2_MODEL_SPECS:
            bp = _build_d2_pipeline(m_kind, best_pooled[disp_name]["params"], seed=seed)
            bp.fit(x_pool_tr[tr_m][:, sel_indices], y_tr_g, model__sample_weight=sw_g)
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
        x_tr_s, x_va_s, x_cal_s, x_vc_s, x_tv_s, x_te_s = (
            p_rec["x_tr"][:, sel_indices], p_rec["x_va"][:, sel_indices], p_rec["x_cal"][:, sel_indices],
            p_rec["x_vc"][:, sel_indices], p_rec["x_tv"][:, sel_indices], p_rec["x_te"][:, sel_indices],
        )
        y_tr_s, y_va_s, y_cal_s, y_vc_s, y_tv_s, y_te_s = (
            p_rec["y_tr"], p_rec["y_va"], p_rec["y_cal"], p_rec["y_vc"], p_rec["y_tv"], p_rec["y_te"]
        )
        d_tv_s = p_rec["d_tv"]
        maj_cls = 1 if int(np.sum(y_tr_s == 1)) >= int(np.sum(y_tr_s == 0)) else 0

        ticker_dir = out_root / sym
        ticker_dir.mkdir(parents=True, exist_ok=True)
        artifact_entries: dict[str, Any] = {}
        val_rows, test_rows, base_pipes = [], [], []
        best_single_name, best_single_score = None, -999.0

        for disp_name, m_id, m_kind in D2_MODEL_SPECS:
            pool_info = best_pooled[disp_name]
            pool_pipe = pool_info["pipeline"]
            u_d_t = sorted(set(d_tv_s.tolist()))
            edges_t = np.linspace(max(80, len(u_d_t) // 2), len(u_d_t), 5, dtype=int)
            wf_pool_evs, wf_pool_rates = [], []
            for fi in range(4):
                vs_i, ve_i = int(edges_t[fi]), int(edges_t[fi + 1])
                if vs_i - purge_gap < 60 or ve_i <= vs_i:
                    continue
                va_m = (d_tv_s >= u_d_t[vs_i]) & (d_tv_s <= u_d_t[ve_i - 1])
                if int(np.sum(va_m)) < 20 or len(np.unique(y_tv_s[va_m])) < 2:
                    continue
                pp_p = _positive_probabilities(pool_pipe, x_tv_s[va_m])
                wf_pool_evs.append(_evaluate_predictions(y_tv_s[va_m], pp_p, threshold=DECISION_THRESHOLD, majority_class=maj_cls))
                wf_pool_rates.append(float(np.mean(pp_p >= DECISION_THRESHOLD)))

            wf_sc = _e1_wf_score(wf_pool_evs, wf_pool_rates)
            base_pipes.append(pool_pipe)
            raw_va, raw_cal, raw_vc, raw_te = (
                _positive_probabilities(pool_pipe, x_va_s),
                _positive_probabilities(pool_pipe, x_cal_s),
                _positive_probabilities(pool_pipe, x_vc_s),
                _positive_probabilities(pool_pipe, x_te_s),
            )
            platt_params, cal_info = fit_platt_if_improved(raw_cal, y_cal_s)
            if platt_params is not None and float(np.std(apply_platt(raw_vc, platt_params))) < 0.02:
                platt_params = None
                cal_info = {"method": "none_raw_spread_guard"}
            cal_va = apply_platt(raw_va, platt_params)
            cal_vc = apply_platt(raw_vc, platt_params)
            cal_te = apply_platt(raw_te, platt_params)

            best_thr, val_ev = _select_e1_threshold_on_val(y_va_s, cal_va, majority_class=maj_cls, eval_fn=_evaluate_predictions)
            val_ev["wf_composite_score"] = wf_sc
            val_ev["calibration"] = cal_info
            sel_margin, _ = _select_confidence_margin_on_val(y_vc_s, cal_vc)
            test_ev = _evaluate_predictions(y_te_s, cal_te, threshold=best_thr, majority_class=maj_cls)
            test_sel = _evaluate_selective_predictions(y_te_s, cal_te, margin=sel_margin)
            test_ev["selective_prediction"] = test_sel
            test_ev["selective_accuracy"] = test_sel["accuracy"]
            test_ev["selective_coverage"] = test_sel["coverage"]

            if best_single_name is None or wf_sc > best_single_score:
                best_single_name, best_single_score = disp_name, wf_sc

            enc_pipe = encode_pipeline(pool_pipe)
            pipe_sha = _sha256_bytes(_canonical_json_bytes(enc_pipe))
            art_doc = {
                "schema_version": "asm-dnse-daily-artifact-v1", "evidence_class": "real_dnse", "ticker": sym,
                "model_id": m_id, "model_name": disp_name, "model_kind": m_kind, "model_role": "Opt60 Candidate",
                "model_version": "2.4.0-opt60", "trained_at": trained_at, "horizon": horizon_code,
                "horizon_sessions": horizon_sessions, "horizon_label": horizon_label,
                "decision_threshold": best_thr, "platt_calibration": platt_params,
                "selective_policy": {"confidence_margin": round(float(sel_margin), 4), "lower_threshold": round(0.5 - float(sel_margin), 4), "upper_threshold": round(0.5 + float(sel_margin), 4)},
                "feature_version": feature_version, "feature_names": list(selected_feature_names),
                "selected_feature_indices": sel_indices, "schema_digest": schema_digest,
                "validation_metrics": {k: v for k, v in val_ev.items() if k != "roc_curve"},
                "test_metrics": {k: v for k, v in test_ev.items() if k != "roc_curve"},
                "pipeline_sha256": pipe_sha, "pipeline": enc_pipe,
            }
            art_path = ticker_dir / f"{m_id}.json"
            art_bytes = json.dumps(art_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            art_path.write_bytes(art_bytes)
            artifact_entries[disp_name] = {"model_id": m_id, "model_kind": m_kind, "relative_path": f"{sym}/{m_id}.json", "file_sha256": _sha256_bytes(art_bytes), "pipeline_sha256": pipe_sha}
            val_rows.append({"model": disp_name, "model_id": m_id, **{k: v for k, v in val_ev.items() if k != "roc_curve"}})
            test_rows.append({"model": disp_name, "model_id": m_id, **{k: v for k, v in test_ev.items() if k != "roc_curve"}})

        selected_name = best_single_name
        assert selected_name is not None
        if stack_meta is not None:
            coef, intercept = stack_meta
            va_base = np.column_stack([_positive_probabilities(bp, x_va_s) for bp in base_pipes])
            cal_base = np.column_stack([_positive_probabilities(bp, x_cal_s) for bp in base_pipes])
            vc_base = np.column_stack([_positive_probabilities(bp, x_vc_s) for bp in base_pipes])
            te_base = np.column_stack([_positive_probabilities(bp, x_te_s) for bp in base_pipes])
            st_platt, _ = fit_platt_if_improved(_predict_meta_probs(cal_base, coef, intercept), y_cal_s)
            if st_platt is not None and float(np.std(apply_platt(_predict_meta_probs(vc_base, coef, intercept), st_platt))) < 0.02:
                st_platt = None
            st_va_p = apply_platt(_predict_meta_probs(va_base, coef, intercept), st_platt)
            st_vc_p = apply_platt(_predict_meta_probs(vc_base, coef, intercept), st_platt)
            st_te_p = apply_platt(_predict_meta_probs(te_base, coef, intercept), st_platt)
            st_thr, st_val_ev = _select_e1_threshold_on_val(y_va_s, st_va_p, majority_class=maj_cls, eval_fn=_evaluate_predictions)
            st_wf_sc = _e1_wf_score([st_val_ev], [float(np.mean(st_va_p >= st_thr))])
            st_margin, _ = _select_confidence_margin_on_val(y_vc_s, st_vc_p)
            st_test_ev = _evaluate_predictions(y_te_s, st_te_p, threshold=st_thr, majority_class=maj_cls)
            st_test_sel = _evaluate_selective_predictions(y_te_s, st_te_p, margin=st_margin)
            st_test_ev["selective_prediction"] = st_test_sel
            st_test_ev["selective_accuracy"] = st_test_sel["accuracy"]
            st_test_ev["selective_coverage"] = st_test_sel["coverage"]
            if st_wf_sc > best_single_score + 0.01:
                selected_name = "OOF Stacking (Meta-Model)"
            meta_payload = {"schema_version": "asm-dnse-oof-meta-v1", "artifact_type": "oof_stacking_meta", "base_models": [m[0] for m in D2_MODEL_SPECS], "meta_coef": [round(float(c), 8) for c in coef.tolist()], "meta_intercept": round(float(intercept), 8)}
            m_sha = _sha256_bytes(_canonical_json_bytes(meta_payload))
            st_doc = {
                "schema_version": "asm-dnse-daily-artifact-v1", "evidence_class": "real_dnse", "ticker": sym,
                "model_id": "asm_daily_oof_stacking", "model_name": "OOF Stacking (Meta-Model)", "model_kind": "oof_stacking_meta",
                "model_role": "Opt60 Candidate", "model_version": "2.4.0-opt60", "trained_at": trained_at,
                "horizon": horizon_code, "horizon_sessions": horizon_sessions, "decision_threshold": st_thr, "platt_calibration": st_platt,
                "feature_version": feature_version, "feature_names": list(selected_feature_names), "selected_feature_indices": sel_indices, "schema_digest": schema_digest,
                "validation_metrics": {k: v for k, v in st_val_ev.items() if k != "roc_curve"},
                "test_metrics": {k: v for k, v in st_test_ev.items() if k != "roc_curve"},
                "pipeline_sha256": m_sha, "pipeline": meta_payload,
            }
            st_path = ticker_dir / "asm_daily_oof_stacking.json"
            st_bytes = json.dumps(st_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            st_path.write_bytes(st_bytes)
            artifact_entries["OOF Stacking (Meta-Model)"] = {"model_id": "asm_daily_oof_stacking", "model_kind": "oof_stacking_meta", "relative_path": f"{sym}/asm_daily_oof_stacking.json", "file_sha256": _sha256_bytes(st_bytes), "pipeline_sha256": m_sha}
            val_rows.append({"model": "OOF Stacking (Meta-Model)", "model_id": "asm_daily_oof_stacking", **{k: v for k, v in st_val_ev.items() if k != "roc_curve"}})
            test_rows.append({"model": "OOF Stacking (Meta-Model)", "model_id": "asm_daily_oof_stacking", **{k: v for k, v in st_test_ev.items() if k != "roc_curve"}})

        maj_base = round(float(np.mean(y_te_s == maj_cls)), 4)
        ev_doc = {"is_mock": False, "supported": True, "evidence_class": "real_dnse", "ticker": sym, "horizon": horizon_code, "horizon_sessions": horizon_sessions, "horizon_label": horizon_label, "trained_at": trained_at, "selected_model_name": selected_name, "sample_count": int(len(y_te_s)), "majority_baseline_accuracy": maj_base, "validation_models": val_rows, "models": test_rows}
        ev_path = ticker_dir / "evaluation.json"
        ev_bytes = json.dumps(ev_doc, ensure_ascii=False, indent=2).encode("utf-8")
        ev_path.write_bytes(ev_bytes)
        registry_tickers[sym] = {"selected_model_name": selected_name, "evaluation_path": f"{sym}/evaluation.json", "evaluation_sha256": _sha256_bytes(ev_bytes), "artifacts": artifact_entries}
        sel_te = next(r for r in test_rows if r["model"] == selected_name)
        per_ticker_summary[sym] = {"selected_model": selected_name, "test_accuracy": sel_te["accuracy"], "test_bal_acc": sel_te["balanced_accuracy"], "roc_auc": sel_te["roc_auc"], "log_loss": sel_te["log_loss"], "selective_accuracy": sel_te["selective_accuracy"], "selective_coverage": sel_te["selective_coverage"]}

    reg_doc = {
        "schema_version": "asm-dnse-registry-v1", "evidence_class": "real_dnse", "trained_at": trained_at,
        "horizon": horizon_code, "horizon_sessions": horizon_sessions, "horizon_label": horizon_label,
        "feature_version": feature_version, "feature_names": list(selected_feature_names),
        "walk_forward_folds_pooled": {k: v["wf_folds"] for k, v in best_pooled.items()},
        "schema_digest": schema_digest, "index_symbols": list(index_symbols), "stock_symbols": list(stock_symbols),
        "runtime_versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__}, "tickers": registry_tickers,
    }
    (out_root / "registry.json").write_text(json.dumps(reg_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"horizon": horizon_code, "artifacts_dir": str(out_root), "selected_feature_count": len(selected_feature_names), "per_ticker": per_ticker_summary}
