"""Deterministic mock service for ASM Stock Insight UI demonstration."""

from __future__ import annotations

import hashlib
import math
from datetime import date, timedelta
from typing import Any

import numpy as np

from frontend.services.base import (
    MARKET_INDICES,
    MODEL_NAMES,
    TARGET_TICKERS,
    MarketServiceBase,
)
from frontend.utils.metrics import compute_binary_metrics

_STOCK_BASE_PRICES: dict[str, tuple[float, float]] = {
    "VIC": (42_500.0, 2_450_000),
    "VHM": (40_800.0, 4_120_000),
    "VCB": (91_200.0, 1_650_000),
    "BID": (48_600.0, 2_210_000),
    "CTG": (35_400.0, 5_840_000),
    "TCB": (24_150.0, 11_300_000),
    "VPB": (19_300.0, 14_800_000),
    "MBB": (25_400.0, 12_600_000),
    "HPG": (27_100.0, 19_400_000),
    "GAS": (70_500.0, 980_000),
}

_INDEX_BASE_VALUES: dict[str, float] = {
    "VNINDEX": 1_268.45,
    "VN30": 1_328.90,
    "VN100": 1_214.30,
    "HNXINDEX": 229.60,
    "HNX30": 489.15,
    "HNXUPCOMINDEX": 92.84,
}

_REFERENCE_DATE = date(2026, 12, 3)
_SESSION_COUNT = 260
_LAST_UPDATED_LABEL = "2026-12-03 15:05 (Phiên daily minh họa)"


def _seed_for(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _trading_dates(end_date: date, count: int) -> list[str]:
    dates: list[str] = []
    cursor = end_date
    while len(dates) < count:
        if cursor.weekday() < 5:
            dates.append(cursor.isoformat())
        cursor -= timedelta(days=1)
    dates.reverse()
    return dates


def _round_vn_price(value: float) -> float:
    return float(round(max(1_000.0, value) / 50.0) * 50.0)


def _generate_ohlcv(symbol: str, base_price: float, base_vol: float, is_index: bool) -> list[dict[str, Any]]:
    rng = np.random.default_rng(_seed_for(f"ohlcv:{symbol}"))
    dates = _trading_dates(_REFERENCE_DATE, _SESSION_COUNT)
    returns = rng.normal(loc=0.0004, scale=0.014 if not is_index else 0.0085, size=_SESSION_COUNT)

    closes: list[float] = []
    price = base_price
    for ret in returns:
        price = price * (1.0 + float(ret))
        closes.append(round(price, 2) if is_index else _round_vn_price(price))

    # Ensure deterministic flat example on latest session for GAS
    if symbol == "GAS" and len(closes) >= 2:
        closes[-1] = closes[-2]

    rows: list[dict[str, Any]] = []
    prev_close = closes[0]
    for i, trading_date in enumerate(dates):
        close = closes[i]
        gap = float(rng.normal(0.0, 0.004))
        open_p = round(close * (1.0 + gap), 2) if is_index else _round_vn_price(close * (1.0 + gap))
        spread_hi = abs(float(rng.normal(0.008, 0.004)))
        spread_lo = abs(float(rng.normal(0.008, 0.004)))
        high_p = max(open_p, close) * (1.0 + spread_hi)
        low_p = min(open_p, close) * (1.0 - spread_lo)
        if not is_index:
            high_p = max(_round_vn_price(high_p), open_p, close)
            low_p = min(_round_vn_price(low_p), open_p, close)
        else:
            high_p = round(max(high_p, open_p, close), 2)
            low_p = round(min(low_p, open_p, close), 2)

        vol_mult = float(np.clip(rng.lognormal(mean=0.0, sigma=0.35), 0.4, 2.8))
        volume = int(max(0, round(base_vol * vol_mult)))
        change = round(close - prev_close, 2)
        change_pct = round((change / prev_close) * 100.0, 2) if prev_close else 0.0
        rows.append(
            {
                "trading_date": trading_date,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close,
                "volume": volume,
                "change": change,
                "change_pct": change_pct,
            }
        )
        prev_close = close
    return rows


class MockMarketService(MarketServiceBase):
    """In-memory deterministic mock service. Never used for ML training."""

    is_mock: bool = True

    def __init__(self) -> None:
        self._stock_series: dict[str, list[dict[str, Any]]] = {
            item["ticker"]: _generate_ohlcv(
                item["ticker"],
                _STOCK_BASE_PRICES.get(item["ticker"], (30_000.0, 2_000_000))[0],
                _STOCK_BASE_PRICES.get(item["ticker"], (30_000.0, 2_000_000))[1],
                is_index=False,
            )
            for item in TARGET_TICKERS
        }
        self._index_series: dict[str, list[dict[str, Any]]] = {
            idx: _generate_ohlcv(idx, _INDEX_BASE_VALUES.get(idx, 500.0), 450_000_000, is_index=True)
            for idx in MARKET_INDICES
        }

    def get_stocks(self) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for meta in TARGET_TICKERS:
            ticker = meta["ticker"]
            latest = self._stock_series[ticker][-1]
            items.append(
                {
                    "ticker": ticker,
                    "name": meta["name"],
                    "sector": meta["sector"],
                    "trading_date": latest["trading_date"],
                    "open": latest["open"],
                    "high": latest["high"],
                    "low": latest["low"],
                    "close": latest["close"],
                    "change": latest["change"],
                    "change_pct": latest["change_pct"],
                    "volume": latest["volume"],
                }
            )
        return {
            "is_mock": True,
            "data_source": "Dữ liệu minh họa (Mock Daily)",
            "session_date": _REFERENCE_DATE.isoformat(),
            "updated_at": _LAST_UPDATED_LABEL,
            "items": items,
        }

    def get_stock_detail(self, ticker: str) -> dict[str, Any]:
        code = ticker.upper()
        meta = next((m for m in TARGET_TICKERS if m["ticker"] == code), None)
        if meta is None:
            return {
                "is_mock": True,
                "data_source": "Dữ liệu minh họa (Mock Daily)",
                "data_status": "Thiếu dữ liệu — mã không nằm trong danh mục mục tiêu",
                "ticker": code,
                "name": code,
                "sector": "—",
                "session_date": "—",
                "updated_at": _LAST_UPDATED_LABEL,
                "history": [],
            }
        history = self._stock_series[code]
        return {
            "is_mock": True,
            "data_source": "Dữ liệu minh họa (Mock Daily)",
            "data_status": "Dữ liệu minh họa — chưa kết nối nguồn thị trường thực",
            "ticker": code,
            "name": meta["name"],
            "sector": meta["sector"],
            "session_date": history[-1]["trading_date"],
            "updated_at": _LAST_UPDATED_LABEL,
            "history": [dict(row) for row in history],
        }

    def get_market_latest(self) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for idx in MARKET_INDICES:
            latest = self._index_series[idx][-1]
            items.append(
                {
                    "index_code": idx,
                    "trading_date": latest["trading_date"],
                    "close": latest["close"],
                    "change": latest["change"],
                    "change_pct": latest["change_pct"],
                }
            )
        return {
            "is_mock": True,
            "data_source": "Dữ liệu minh họa (Mock Daily)",
            "session_date": _REFERENCE_DATE.isoformat(),
            "updated_at": _LAST_UPDATED_LABEL,
            "items": items,
        }

    def predict_next_session(self, ticker: str) -> dict[str, Any]:
        code = ticker.upper()
        series = self._stock_series.get(code, [])
        if not series:
            return {
                "is_mock": True,
                "ticker": code,
                "horizon": "1d",
                "input_session": None,
                "predicted_at": _LAST_UPDATED_LABEL,
                "model_name": "—",
                "model_version": "—",
                "data_quality_status": "Thiếu dữ liệu đầu vào",
                "predicted_label": None,
                "probability_up": None,
                "probability_down": None,
                "actual_label": None,
                "note": "Không đủ dữ liệu để tạo dự báo.",
            }
        latest = series[-1]
        rng = np.random.default_rng(_seed_for(f"predict:{code}:{latest['trading_date']}"))
        p_up = round(float(rng.uniform(0.36, 0.71)), 4)
        p_down = round(1.0 - p_up, 4)
        predicted_label = 1 if p_up >= 0.5 else 0
        return {
            "is_mock": True,
            "ticker": code,
            "horizon": "1d",
            "horizon_label": "Phiên giao dịch kế tiếp (chưa gán ngày lịch)",
            "input_session": latest["trading_date"],
            "predicted_at": _LAST_UPDATED_LABEL,
            "model_name": "Random Forest (Demo)",
            "model_version": "mock-v0.1",
            "data_quality_status": "Hợp lệ (Dữ liệu minh họa)",
            "predicted_label": predicted_label,
            "probability_up": p_up,
            "probability_down": p_down,
            "actual_label": None,
            "note": "Kết quả minh họa — chưa chạy mô hình thực",
        }

    def get_prediction_history(self) -> dict[str, Any]:
        dates = _trading_dates(_REFERENCE_DATE, 8)
        sample_tickers = ["HPG", "VCB", "TCB", "MBB", "VIC"]
        records: list[dict[str, Any]] = []
        for i, ticker in enumerate(sample_tickers):
            session = dates[-(i + 2)]
            next_session = dates[-(i + 1)]
            series_map = {r["trading_date"]: r for r in self._stock_series[ticker]}
            cur_close = series_map[session]["close"]
            nxt_close = series_map[next_session]["close"]
            actual_label = 1 if nxt_close > cur_close else 0
            rng = np.random.default_rng(_seed_for(f"hist:{ticker}:{session}"))
            p_up = round(float(rng.uniform(0.40, 0.72)), 4)
            p_down = round(1.0 - p_up, 4)
            records.append(
                {
                    "is_mock": True,
                    "ticker": ticker,
                    "horizon": "1d",
                    "input_session": session,
                    "predicted_at": f"{session} 15:10",
                    "model_name": "Random Forest (Demo)",
                    "model_version": "mock-v0.1",
                    "predicted_label": 1 if p_up >= 0.5 else 0,
                    "probability_up": p_up,
                    "probability_down": p_down,
                    "actual_label": actual_label,
                }
            )
        return {"is_mock": True, "items": records}

    def get_models(self) -> dict[str, Any]:
        return {
            "is_mock": True,
            "models": [
                {"name": "Logistic Regression", "role": "Baseline tuyến tính", "status": "Chưa huấn luyện (Demo)"},
                {"name": "K-Nearest Neighbors (KNN)", "role": "Đối chiếu láng giềng gần nhất", "status": "Chưa huấn luyện (Demo)"},
                {"name": "Decision Tree", "role": "Đối chiếu cây quyết định", "status": "Chưa huấn luyện (Demo)"},
                {"name": "Random Forest", "role": "Đối chiếu ensemble cây", "status": "Chưa huấn luyện (Demo)"},
            ],
        }

    def get_metrics(self, ticker: str = "HPG") -> dict[str, Any]:
        code = (ticker or "HPG").upper()
        if code != "HPG":
            return {
                "is_mock": True,
                "supported": False,
                "ticker": code,
                "ticker_scope": f"{code} — Chưa có kết quả đánh giá",
                "available_note": "Bộ đánh giá minh họa hiện có: HPG.",
                "evaluation_set": None,
                "evaluation_period": None,
                "sample_count": 0,
                "threshold": 0.50,
                "averaging": "binary (lớp dương = 1: Tăng)",
                "recent_20_period": None,
                "models": [],
                "roc_curves": {},
                "recent_20_sessions": [],
                "recent_20_by_model": {},
            }

        eval_dates = _trading_dates(_REFERENCE_DATE, 180)
        rng_y = np.random.default_rng(_seed_for("eval:y_true:HPG:180"))
        y_true = [int(v) for v in rng_y.integers(0, 2, size=180)]
        threshold = 0.50

        model_skills = {
            "Logistic Regression": 0.62,
            "K-Nearest Neighbors (KNN)": 0.58,
            "Decision Tree": 0.56,
            "Random Forest": 0.68,
        }

        models_metrics: list[dict[str, Any]] = []
        roc_curves: dict[str, dict[str, Any]] = {}
        per_model_probs: dict[str, list[float]] = {}

        for model_name in MODEL_NAMES:
            skill = model_skills.get(model_name, 0.58)
            rng_m = np.random.default_rng(_seed_for(f"eval:prob:{model_name}:HPG:180"))
            y_prob: list[float] = []
            for yt in y_true:
                base = float(rng_m.beta(2.4, 1.8)) if yt == 1 else float(rng_m.beta(1.8, 2.4))
                prob = 0.5 + (base - 0.5) * (0.45 + skill * 0.55)
                y_prob.append(round(float(np.clip(prob, 0.02, 0.98)), 4))

            per_model_probs[model_name] = y_prob
            computed = compute_binary_metrics(y_true, y_prob, threshold=threshold)
            models_metrics.append(
                {
                    "model": model_name,
                    "sample_count": computed["sample_count"],
                    "accuracy": computed["accuracy"],
                    "precision": computed["precision"],
                    "recall": computed["recall"],
                    "f1_score": computed["f1_score"],
                    "roc_auc": computed["roc_auc"],
                    "confusion_matrix": computed["confusion_matrix"],
                }
            )
            if computed["roc_curve"] is not None:
                roc_curves[model_name] = computed["roc_curve"]

        recent_20_by_model: dict[str, list[dict[str, Any]]] = {}
        for model_name, probs in per_model_probs.items():
            rows_20: list[dict[str, Any]] = []
            for idx in range(160, 180):
                prob_up = probs[idx]
                pred_label = 1 if prob_up >= threshold else 0
                actual_label = y_true[idx]
                rows_20.append(
                    {
                        "session_no": idx - 159,
                        "trading_date": eval_dates[idx],
                        "ticker": "HPG",
                        "model": model_name,
                        "probability_up": prob_up,
                        "predicted_label": pred_label,
                        "actual_label": actual_label,
                        "is_correct": pred_label == actual_label,
                    }
                )
            recent_20_by_model[model_name] = rows_20

        ref_model = "Random Forest"
        return {
            "is_mock": True,
            "supported": True,
            "ticker": "HPG",
            "ticker_scope": "HPG (cùng điều kiện đánh giá cho 4 mô hình)",
            "evaluation_set": "Tập kiểm thử giả lập (180 phiên daily, horizon 1d)",
            "evaluation_period_start": eval_dates[0],
            "evaluation_period_end": eval_dates[-1],
            "sample_count": len(y_true),
            "threshold": threshold,
            "averaging": "binary (lớp dương = 1: Tăng)",
            "recent_20_start": eval_dates[160],
            "recent_20_end": eval_dates[-1],
            "models": models_metrics,
            "roc_curves": roc_curves,
            "recent_20_sessions": recent_20_by_model[ref_model],
            "recent_20_by_model": recent_20_by_model,
        }

    def get_health(self) -> dict[str, Any]:
        return {
            "is_mock": True,
            "status": "demo_mode",
            "message": "Đang chạy chế độ Dữ liệu minh họa (USE_MOCK=true). Backend FastAPI và model huấn luyện chưa triển khai.",
            "backend_connected": False,
        }
