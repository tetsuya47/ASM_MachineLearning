"""Independent append-only Prospective Evaluation Ledger for AI V1.

Stores predictions in standalone ``artifacts/v1_prospective/v1_prospective_ledger.sqlite``
with separate tracks (``v1_production`` vs ``v1_d2_candidate``), strict immutability
triggers on both predictions and outcomes, and zero edits to Production artifacts,
APIs, or existing SQLite schemas.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from math import isfinite
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from asm_ml.core.errors import ContractError
from asm_ml.forecasting.dnse_real_training import (
    RealDNSEArtifactPredictor,
    _guard_not_processed,
    _read_ohlcv_series,
    load_target_stock_symbols,
)

_ICT = timezone(timedelta(hours=7))
HORIZON_SESSIONS: dict[str, int] = {"1d": 1, "5d": 5, "20d": 20}
VALID_TRACKS: tuple[str, ...] = ("v1_production", "v1_d2_candidate")


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_artifact_fingerprint(
    predictor: RealDNSEArtifactPredictor,
    symbol: str,
    model_name: str,
    pred_fallback: dict[str, Any] | None = None,
) -> str:
    """Compute full 64-char SHA-256 fingerprint covering artifact file, config, calibration, and stacking bases."""
    if not hasattr(predictor, "load_registry") or not hasattr(predictor, "load_model_pipeline"):
        return _canonical_sha256(
            {
                "symbol": symbol.strip().upper(),
                "model_name": model_name,
                "fallback_pred": pred_fallback or {},
            }
        )
    reg = predictor.load_registry()
    code = symbol.strip().upper()
    t_entry = (reg.get("tickers") or {}).get(code) or {}
    art_meta = (t_entry.get("artifacts") or {}).get(model_name) or {}
    doc, _ = predictor.load_model_pipeline(code, model_name=model_name)

    rel_path = art_meta.get("relative_path")
    file_sha = art_meta.get("file_sha256")
    if not file_sha and rel_path:
        p = predictor.artifacts_dir / rel_path
        if p.exists():
            file_sha = hashlib.sha256(p.read_bytes()).hexdigest()

    base_fingerprints: dict[str, dict[str, Any]] = {}
    if isinstance(doc.get("pipeline"), dict) and doc["pipeline"].get("artifact_type") == "oof_stacking_meta":
        all_arts = t_entry.get("artifacts") or {}
        for bname in doc["pipeline"].get("base_models", []):
            bmeta = all_arts.get(bname) or {}
            base_fingerprints[bname] = {
                "file_sha256": bmeta.get("file_sha256"),
                "pipeline_sha256": bmeta.get("pipeline_sha256"),
            }

    fingerprint_doc = {
        "symbol": code,
        "model_name": model_name,
        "model_id": doc.get("model_id"),
        "model_kind": doc.get("model_kind"),
        "file_sha256": file_sha,
        "pipeline_sha256": doc.get("pipeline_sha256"),
        "feature_version": doc.get("feature_version"),
        "schema_digest": doc.get("schema_digest"),
        "decision_threshold": doc.get("decision_threshold"),
        "platt_calibration": doc.get("platt_calibration"),
        "selected_feature_indices": doc.get("selected_feature_indices"),
        "accepted_d2_groups": doc.get("accepted_d2_groups"),
        "selective_policy": doc.get("selective_policy"),
        "stacking_base_models": base_fingerprints,
    }
    return _canonical_sha256(fingerprint_doc)


def make_prediction_id(
    track: str,
    symbol: str,
    prediction_session: str,
    horizon: str,
    model_artifact_hash: str,
) -> str:
    """Deterministic unique ID: sha256(track|symbol|prediction_session|horizon|model_artifact_hash)."""
    payload = f"{track}|{symbol}|{prediction_session}|{horizon}|{model_artifact_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class ProspectiveLedgerV1:
    """Append-only SQLite ledger for independent prospective evaluation of AI V1."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = _guard_not_processed(Path(db_path), "db_path")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA foreign_keys=ON;

                CREATE TABLE IF NOT EXISTS v1_predictions (
                    prediction_id TEXT PRIMARY KEY,
                    track TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    prediction_created_at TEXT NOT NULL,
                    prediction_session TEXT NOT NULL,
                    horizon TEXT NOT NULL,
                    horizon_sessions INTEGER NOT NULL,
                    base_close REAL NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    model_artifact_hash TEXT NOT NULL,
                    probability_up REAL NOT NULL,
                    predicted_class INTEGER NOT NULL,
                    is_high_confidence INTEGER NOT NULL,
                    decision_threshold REAL NOT NULL,
                    data_source TEXT NOT NULL,
                    record_sha256 TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS v1_outcomes (
                    prediction_id TEXT PRIMARY KEY
                        REFERENCES v1_predictions(prediction_id)
                        ON DELETE RESTRICT ON UPDATE RESTRICT,
                    actual_session TEXT NOT NULL,
                    actual_close REAL NOT NULL,
                    actual_class INTEGER NOT NULL,
                    evaluation_status TEXT NOT NULL DEFAULT 'RESOLVED',
                    evaluated_at TEXT NOT NULL,
                    outcome_source TEXT NOT NULL,
                    outcome_sha256 TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_v1_pred_track_h_sym
                    ON v1_predictions(track, horizon, symbol, prediction_session);

                CREATE TRIGGER IF NOT EXISTS trg_v1_predictions_no_update
                BEFORE UPDATE ON v1_predictions
                BEGIN
                    SELECT RAISE(ABORT, 'v1_predictions is append-only; UPDATE forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_v1_predictions_no_delete
                BEFORE DELETE ON v1_predictions
                BEGIN
                    SELECT RAISE(ABORT, 'v1_predictions is append-only; DELETE forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_v1_outcomes_no_update
                BEFORE UPDATE ON v1_outcomes
                BEGIN
                    SELECT RAISE(ABORT, 'v1_outcomes is immutable; UPDATE forbidden');
                END;

                CREATE TRIGGER IF NOT EXISTS trg_v1_outcomes_no_delete
                BEFORE DELETE ON v1_outcomes
                BEGIN
                    SELECT RAISE(ABORT, 'v1_outcomes is immutable; DELETE forbidden');
                END;
                """
            )

    def record_prediction(
        self,
        *,
        track: str,
        symbol: str,
        prediction_created_at: str,
        prediction_session: str,
        horizon: str,
        base_close: float,
        model_name: str,
        model_version: str,
        model_artifact_hash: str,
        probability_up: float,
        predicted_class: int,
        is_high_confidence: bool,
        decision_threshold: float,
        data_source: str,
    ) -> dict[str, Any]:
        """Idempotently insert one prediction record; never overwrites an existing record."""
        if track not in VALID_TRACKS:
            raise ContractError("INVALID_TRACK", f"Unsupported track: {track}")
        if horizon not in HORIZON_SESSIONS:
            raise ContractError("UNSUPPORTED_HORIZON", f"Unsupported horizon: {horizon}")
        if not isfinite(base_close) or base_close <= 0.0:
            raise ContractError("INVALID_BASE_CLOSE", "base_close must be positive finite.")
        if not isfinite(probability_up) or not (0.0 <= probability_up <= 1.0):
            raise ContractError("INVALID_PROBABILITY", "probability_up must be in [0, 1].")
        if predicted_class not in (0, 1):
            raise ContractError("INVALID_PREDICTED_CLASS", "predicted_class must be 0 or 1.")

        h_sess = HORIZON_SESSIONS[horizon]
        pid = make_prediction_id(track, symbol, prediction_session, horizon, model_artifact_hash)
        doc = {
            "prediction_id": pid,
            "track": track,
            "symbol": symbol,
            "prediction_created_at": prediction_created_at,
            "prediction_session": prediction_session,
            "horizon": horizon,
            "horizon_sessions": h_sess,
            "base_close": round(float(base_close), 6),
            "model_name": model_name,
            "model_version": model_version,
            "model_artifact_hash": model_artifact_hash,
            "probability_up": round(float(probability_up), 6),
            "predicted_class": int(predicted_class),
            "is_high_confidence": 1 if is_high_confidence else 0,
            "decision_threshold": round(float(decision_threshold), 4),
            "data_source": data_source,
        }
        rec_sha = _canonical_sha256(doc)

        try:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO v1_predictions (
                        prediction_id, track, symbol, prediction_created_at, prediction_session,
                        horizon, horizon_sessions, base_close, model_name, model_version,
                        model_artifact_hash, probability_up, predicted_class, is_high_confidence,
                        decision_threshold, data_source, record_sha256
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pid,
                        track,
                        symbol,
                        prediction_created_at,
                        prediction_session,
                        horizon,
                        h_sess,
                        doc["base_close"],
                        model_name,
                        model_version,
                        model_artifact_hash,
                        doc["probability_up"],
                        doc["predicted_class"],
                        doc["is_high_confidence"],
                        doc["decision_threshold"],
                        data_source,
                        rec_sha,
                    ),
                )
                if cur.rowcount == 0:
                    existing = conn.execute(
                        "SELECT prediction_id, record_sha256 FROM v1_predictions WHERE prediction_id = ?",
                        (pid,),
                    ).fetchone()
                    return {
                        "created": False,
                        "prediction_id": existing["prediction_id"],
                        "record_sha256": existing["record_sha256"],
                    }
        except sqlite3.IntegrityError:
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT prediction_id, record_sha256 FROM v1_predictions WHERE prediction_id = ?",
                    (pid,),
                ).fetchone()
                if existing is not None:
                    return {
                        "created": False,
                        "prediction_id": existing["prediction_id"],
                        "record_sha256": existing["record_sha256"],
                    }
            raise
        return {"created": True, "prediction_id": pid, "record_sha256": rec_sha}

    def list_records(
        self,
        *,
        track: str | None = None,
        horizon: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = """
            SELECT p.*, o.actual_session, o.actual_close, o.actual_class,
                   COALESCE(o.evaluation_status, 'PENDING') AS evaluation_status,
                   o.evaluated_at, o.outcome_source, o.outcome_sha256
            FROM v1_predictions p
            LEFT JOIN v1_outcomes o ON p.prediction_id = o.prediction_id
            WHERE 1=1
        """
        params: list[Any] = []
        if track is not None:
            sql += " AND p.track = ?"
            params.append(track)
        if horizon is not None:
            sql += " AND p.horizon = ?"
            params.append(horizon)
        if status == "PENDING":
            sql += " AND o.prediction_id IS NULL"
        elif status == "RESOLVED":
            sql += " AND o.prediction_id IS NOT NULL"
        sql += " ORDER BY p.prediction_session ASC, p.track ASC, p.horizon_sessions ASC, p.symbol ASC"

        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def resolve_pending_outcomes(
        self,
        stocks_db: str | Path,
        *,
        outcome_source: str = "DNSE / Entrade market_data.sqlite (completed sessions)",
    ) -> dict[str, int]:
        """Resolve PENDING predictions ONLY when >= horizon_sessions completed future trading sessions exist."""
        db_p = _guard_not_processed(Path(stocks_db), "stocks_db")
        if not db_p.exists():
            return {"checked": 0, "resolved": 0, "still_pending": 0}

        pending = self.list_records(status="PENDING")
        series_cache: dict[str, list[dict[str, Any]]] = {}
        resolved_cnt = 0
        still_pending = 0
        now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

        with self._connect() as conn:
            for rec in pending:
                sym = rec["symbol"]
                if sym not in series_cache:
                    series_cache[sym] = _read_ohlcv_series(db_p, sym)
                rows = series_cache[sym]
                # Strictly future completed trading sessions (> prediction_session), never calendar days
                future_rows = [
                    r for r in rows
                    if str(r["trading_date"]) > str(rec["prediction_session"])
                    and isfinite(float(r["close"]))
                    and float(r["close"]) > 0.0
                ]
                offset = int(rec["horizon_sessions"])
                if len(future_rows) < offset:
                    still_pending += 1
                    continue

                target = future_rows[offset - 1]
                out_session = str(target["trading_date"])
                if out_session <= str(rec["prediction_session"]):
                    still_pending += 1
                    continue

                out_close = float(target["close"])
                base_close = float(rec["base_close"])
                actual_cls = 1 if out_close > base_close else 0
                out_doc = {
                    "prediction_id": rec["prediction_id"],
                    "actual_session": out_session,
                    "actual_close": round(out_close, 6),
                    "actual_class": actual_cls,
                    "evaluation_status": "RESOLVED",
                    "evaluated_at": now_utc,
                    "outcome_source": outcome_source,
                }
                out_sha = _canonical_sha256(out_doc)
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO v1_outcomes (
                        prediction_id, actual_session, actual_close, actual_class,
                        evaluation_status, evaluated_at, outcome_source, outcome_sha256
                    ) VALUES (?, ?, ?, ?, 'RESOLVED', ?, ?, ?)
                    """,
                    (
                        rec["prediction_id"],
                        out_session,
                        out_doc["actual_close"],
                        actual_cls,
                        now_utc,
                        outcome_source,
                        out_sha,
                    ),
                )
                if cur.rowcount > 0:
                    resolved_cnt += 1

        return {"checked": len(pending), "resolved": resolved_cnt, "still_pending": still_pending}


def _metrics_from_rows(rows: list[dict[str, Any]], *, min_samples_conclude: int = 30) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n_samples": 0,
            "status": "CHƯA ĐỦ MẪU KẾT LUẬN",
            "accuracy": None,
            "balanced_accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "roc_auc": None,
            "log_loss": None,
            "confusion_matrix": None,
            "true_pos_rate": None,
            "pred_pos_rate": None,
            "selective_accuracy": None,
            "coverage": None,
        }

    y_true = np.asarray([int(r["actual_class"]) for r in rows], dtype=np.int64)
    y_pred = np.asarray([int(r["predicted_class"]) for r in rows], dtype=np.int64)
    probs = np.clip(np.asarray([float(r["probability_up"]) for r in rows], dtype=np.float64), 1e-6, 1.0 - 1e-6)
    hc_mask = np.asarray([int(r["is_high_confidence"]) == 1 for r in rows], dtype=bool)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel().tolist()
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred)) if len(np.unique(y_true)) == 2 else acc
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else None
    ll = float(log_loss(y_true, probs, labels=[0, 1]))

    cov = float(np.mean(hc_mask))
    sel_acc = float(accuracy_score(y_true[hc_mask], y_pred[hc_mask])) if int(np.sum(hc_mask)) > 0 else None

    if n < min_samples_conclude:
        status = "CHƯA ĐỦ MẪU KẾT LUẬN"
    elif acc >= 0.70:
        status = "ĐẠT NGƯỠNG >= 70% (ĐỘC LẬP)"
    else:
        status = "CHƯA ĐẠT 70%"

    return {
        "n_samples": n,
        "status": status,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "log_loss": round(ll, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "true_pos_rate": round(float(np.mean(y_true == 1)), 4),
        "pred_pos_rate": round(float(np.mean(y_pred == 1)), 4),
        "selective_accuracy": round(sel_acc, 4) if sel_acc is not None else None,
        "coverage": round(cov, 4),
    }


def evaluate_track_prospective(
    ledger: ProspectiveLedgerV1,
    *,
    track: str,
    min_samples_per_ticker: int = 30,
) -> dict[str, Any]:
    """Evaluate one isolated track (v1_production or v1_d2_candidate) across 1d, 5d, 20d."""
    if track not in VALID_TRACKS:
        raise ContractError("INVALID_TRACK", f"Unsupported track: {track}")
    all_recs = ledger.list_records(track=track)
    report: dict[str, Any] = {"track": track, "horizons": {}}

    for h in ("1d", "5d", "20d"):
        h_rows = [r for r in all_recs if r["horizon"] == h]
        resolved = [r for r in h_rows if r["evaluation_status"] == "RESOLVED"]
        pending_cnt = len(h_rows) - len(resolved)

        by_sym: dict[str, list[dict[str, Any]]] = {}
        for r in resolved:
            by_sym.setdefault(r["symbol"], []).append(r)

        per_symbol = {
            sym: _metrics_from_rows(s_rows, min_samples_conclude=min_samples_per_ticker)
            for sym, s_rows in sorted(by_sym.items())
        }
        overall = _metrics_from_rows(resolved, min_samples_conclude=min_samples_per_ticker * 10)
        # Macro average across symbols that have resolved rows (explicitly reporting min/max to prevent masking weak symbols)
        sym_accs = [m["accuracy"] for m in per_symbol.values() if m["accuracy"] is not None]
        report["horizons"][h] = {
            "total_predictions": len(h_rows),
            "pending_count": pending_cnt,
            "resolved_count": len(resolved),
            "overall": overall,
            "macro_avg_accuracy": round(float(np.mean(sym_accs)), 4) if sym_accs else None,
            "min_symbol_accuracy": round(float(min(sym_accs)), 4) if sym_accs else None,
            "max_symbol_accuracy": round(float(max(sym_accs)), 4) if sym_accs else None,
            "per_symbol": per_symbol,
        }
    return report


def detect_missed_sessions(
    ledger: ProspectiveLedgerV1,
    *,
    track: str,
    stocks_db: str | Path,
    exclude_unclosed_today: bool = True,
    now_ict: datetime | None = None,
) -> dict[str, Any]:
    """Read-only check for completed trading sessions missed between first recorded session and latest."""
    if track not in VALID_TRACKS:
        raise ContractError("INVALID_TRACK", f"Unsupported track: {track}")
    db_p = _guard_not_processed(Path(stocks_db), "stocks_db")
    if not db_p.exists():
        return {"track": track, "total_missed": 0, "missed_by_symbol_horizon": {}}

    ref_now = now_ict or datetime.now(timezone.utc).astimezone(_ICT)
    today_ict = ref_now.date().isoformat()
    market_still_open = ref_now.hour < 15

    recs = ledger.list_records(track=track)
    recorded_map: dict[tuple[str, str], set[str]] = {}
    for r in recs:
        recorded_map.setdefault((r["symbol"], r["horizon"]), set()).add(str(r["prediction_session"]))

    series_cache: dict[str, list[str]] = {}
    missed_detail: dict[str, list[str]] = {}
    total_missed = 0

    for (sym, hz), seen_sessions in sorted(recorded_map.items()):
        if not seen_sessions:
            continue
        if sym not in series_cache:
            rows = _read_ohlcv_series(db_p, sym)
            dates = [str(row["trading_date"]) for row in rows if isfinite(float(row["close"])) and float(row["close"]) > 0.0]
            if exclude_unclosed_today and market_still_open:
                dates = [d for d in dates if d < today_ict]
            series_cache[sym] = dates
        all_dates = series_cache[sym]
        if not all_dates:
            continue
        first_seen = min(seen_sessions)
        latest_completed = all_dates[-1]
        expected = [d for d in all_dates if first_seen <= d <= latest_completed]
        missed = [d for d in expected if d not in seen_sessions]
        if missed:
            missed_detail[f"{sym}:{hz}"] = missed
            total_missed += len(missed)

    return {
        "track": track,
        "total_missed": total_missed,
        "missed_by_symbol_horizon": missed_detail,
    }


def issue_track_forecasts(
    *,
    ledger: ProspectiveLedgerV1,
    track: str,
    artifacts_by_horizon: dict[str, str | Path],
    data_dir: str | Path,
    config_dir: str | Path,
    exclude_unclosed_today: bool = True,
    now_ict: datetime | None = None,
) -> dict[str, Any]:
    """Record forecasts for completed daily sessions only (never from running intraday bars)."""
    if track not in VALID_TRACKS:
        raise ContractError("INVALID_TRACK", f"Unsupported track: {track}")

    data_root = _guard_not_processed(Path(data_dir), "data_dir")
    stocks_db = data_root / "market_data.sqlite"
    indices_db = data_root / "indices" / "market_data.sqlite"
    if not stocks_db.exists() or not indices_db.exists():
        raise ContractError("DNSE_DATA_UNAVAILABLE", "Thiếu dữ liệu market_data.sqlite để ghi nhận dự báo.")

    symbols = load_target_stock_symbols(Path(config_dir).resolve())
    ref_now = now_ict or datetime.now(timezone.utc).astimezone(_ICT)
    today_ict = ref_now.date().isoformat()
    market_still_open = ref_now.hour < 15

    created = 0
    already_existed = 0
    skipped = 0

    existing_sessions: set[tuple[str, str, str]] = {
        (r["symbol"], r["horizon"], str(r["prediction_session"]))
        for r in ledger.list_records(track=track)
    }

    for hz, art_dir in artifacts_by_horizon.items():
        art_p = _guard_not_processed(Path(art_dir), f"artifacts_{hz}")
        if not (art_p / "registry.json").exists():
            continue
        predictor = RealDNSEArtifactPredictor(art_p)
        for sym in symbols:
            raw_series = _read_ohlcv_series(stocks_db, sym)
            if exclude_unclosed_today and market_still_open:
                raw_series = [r for r in raw_series if str(r["trading_date"]) < today_ict]
            if len(raw_series) < 60:
                skipped += 1
                continue
            latest_bar = raw_series[-1]
            latest_session = str(latest_bar["trading_date"])
            if (sym, hz, latest_session) in existing_sessions:
                already_existed += 1
                continue
            pred = predictor.predict_latest_session(sym, raw_series, indices_db, stocks_db=stocks_db)
            if str(pred["input_session"]) != latest_session:
                skipped += 1
                continue
            fingerprint = compute_artifact_fingerprint(predictor, sym, str(pred["model_name"]), pred_fallback=pred)
            res = ledger.record_prediction(
                track=track,
                symbol=sym,
                prediction_created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                prediction_session=str(pred["input_session"]),
                horizon=hz,
                base_close=float(latest_bar["close"]),
                model_name=str(pred["model_name"]),
                model_version=str(pred["model_version"]),
                model_artifact_hash=fingerprint,
                probability_up=float(pred["probability_up"]),
                predicted_class=int(pred["predicted_label"]),
                is_high_confidence=bool(pred["is_high_confidence"]),
                decision_threshold=float(pred["decision_threshold"]),
                data_source="DNSE / Entrade market_data.sqlite (completed session)",
            )
            if res["created"]:
                created += 1
                existing_sessions.add((sym, hz, latest_session))
            else:
                already_existed += 1

    return {"track": track, "created": created, "already_existed": already_existed, "skipped": skipped}
