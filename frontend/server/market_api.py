"""Production FastAPI REST & WebSocket endpoints backed by real DNSE market data.

Exposes verified DNSE historical 5-year OHLCV, live realtime snapshots, health,
and WebSocket streaming under ``/api/v1/``. Never returns mock data in production
and never fabricates ML predictions when no trained model artifact is available.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import os
from typing import Any

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from frontend.services import get_market_service
from frontend.services.base import ServiceError, TARGET_TICKERS


market_router = APIRouter(prefix="/api/v1", tags=["market"])

_VALID_TICKERS = frozenset(item["ticker"] for item in TARGET_TICKERS)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        {
            "error": {
                "code": code,
                "message": message,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        },
        status_code=status,
    )


def _get_real_service():
    service, config = get_market_service()
    allow_mock_test = os.getenv("ALLOW_MOCK_API_FOR_TESTS", "").strip().lower() == "true"
    if (config.use_mock or getattr(service, "is_mock", False)) and not allow_mock_test:
        raise ServiceError("Chế độ dữ liệu giả lập (mock) bị chặn ở API production. Hãy cấu hình DATA_SOURCE=dnse.")
    return service, config


@market_router.get("/health")
def market_health() -> Any:
    try:
        service, _ = _get_real_service()
        payload = service.get_health()
        payload["checked_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return payload
    except ServiceError as exc:
        return _error(503, "realtime_data_unavailable", str(exc))


@market_router.get("/stocks")
def market_stocks() -> Any:
    try:
        service, _ = _get_real_service()
        return service.get_stocks()
    except ServiceError as exc:
        return _error(503, "market_data_unavailable", str(exc))


@market_router.get("/stocks/{ticker}")
def market_stock_detail(ticker: str) -> Any:
    code = ticker.strip().upper()
    if code not in _VALID_TICKERS:
        return _error(404, "ticker_not_in_universe", f"Mã {code} không thuộc danh mục cấu hình (configs/universe.yaml).")
    try:
        service, _ = _get_real_service()
        return service.get_stock_detail(code)
    except ServiceError as exc:
        return _error(503, "market_data_unavailable", str(exc))


@market_router.get("/stocks/{ticker}/history")
def market_stock_history(
    ticker: str,
    limit: int | None = Query(None, ge=1, le=5000),
) -> Any:
    code = ticker.strip().upper()
    if code not in _VALID_TICKERS:
        return _error(404, "ticker_not_in_universe", f"Mã {code} không thuộc danh mục cấu hình (configs/universe.yaml).")
    try:
        service, _ = _get_real_service()
        detail = service.get_stock_detail(code)
        history = detail.get("history") or []
        if limit is not None:
            history = history[-limit:]
        return {
            "is_mock": False,
            "data_source": detail.get("data_source", "DNSE OpenAPI"),
            "ticker": code,
            "name": detail.get("name"),
            "sector": detail.get("sector"),
            "session_date": detail.get("session_date"),
            "updated_at": detail.get("updated_at"),
            "count": len(history),
            "history": history,
        }
    except ServiceError as exc:
        return _error(503, "historical_data_unavailable", str(exc))


@market_router.get("/stocks/{ticker}/intraday")
def market_stock_intraday(ticker: str) -> Any:
    code = ticker.strip().upper()
    if code not in _VALID_TICKERS:
        return _error(404, "ticker_not_in_universe", f"Mã {code} không thuộc danh mục cấu hình (configs/universe.yaml).")
    try:
        service, _ = _get_real_service()
        if hasattr(service, "get_intraday_series"):
            return service.get_intraday_series(code)
        return _error(503, "intraday_data_unavailable", "Chưa hỗ trợ dữ liệu intraday 1 phút.")
    except ServiceError as exc:
        return _error(503, "intraday_data_unavailable", str(exc))


@market_router.get("/market/latest")
def market_indices_latest() -> Any:
    try:
        service, _ = _get_real_service()
        return service.get_market_latest()
    except ServiceError as exc:
        return _error(503, "market_indices_unavailable", str(exc))


@market_router.get("/realtime/latest")
def market_realtime_latest() -> Any:
    try:
        service, _ = _get_real_service()
        if hasattr(service, "get_realtime_latest"):
            return service.get_realtime_latest()
        return service.get_stocks()
    except ServiceError as exc:
        return _error(503, "realtime_data_unavailable", str(exc))


@market_router.get("/price-board")
def market_price_board() -> Any:
    try:
        service, _ = _get_real_service()
        if hasattr(service, "get_price_board"):
            return service.get_price_board()
        return _error(503, "price_board_unavailable", "Dịch vụ bảng giá DNSE chưa khả dụng.")
    except ServiceError as exc:
        return _error(503, "price_board_unavailable", str(exc))


@market_router.get("/models")
def market_models() -> Any:
    try:
        service, _ = _get_real_service()
        return service.get_models()
    except ServiceError as exc:
        return _error(503, "models_unavailable", str(exc))


@market_router.get("/metrics")
def market_metrics(
    ticker: str = Query("HPG", max_length=16),
    horizon: str = Query("1d", pattern="^(1d|5d|20d)$"),
) -> Any:
    code = ticker.strip().upper()
    if code not in _VALID_TICKERS:
        return _error(404, "ticker_not_in_universe", f"Mã {code} không thuộc danh mục cấu hình.")
    try:
        service, _ = _get_real_service()
        try:
            return service.get_metrics(ticker=code, horizon=horizon)
        except TypeError:
            return service.get_metrics(ticker=code)
    except ServiceError as exc:
        return _error(503, "metrics_unavailable", str(exc))


@market_router.get("/predictions/history")
def market_predictions_history() -> Any:
    try:
        service, _ = _get_real_service()
        return service.get_prediction_history()
    except ServiceError as exc:
        return _error(503, "predictions_unavailable", str(exc))


@market_router.post("/predictions")
def market_predict(payload: dict[str, Any] | None = None) -> Any:
    body = payload or {}
    ticker = str(body.get("ticker") or "HPG").strip().upper()
    model_name = body.get("model_name")
    horizon = str(body.get("horizon") or "1d").strip().lower()
    if ticker not in _VALID_TICKERS:
        return _error(404, "ticker_not_in_universe", f"Mã {ticker} không thuộc danh mục cấu hình.")
    if horizon not in {"1d", "5d", "20d"}:
        return _error(422, "invalid_horizon", f"Kỳ hạn '{horizon}' không hợp lệ (chọn 1d, 5d hoặc 20d).")
    try:
        service, _ = _get_real_service()
        try:
            return service.predict_next_session(
                ticker,
                model_name=str(model_name) if model_name else None,
                horizon=horizon,
            )
        except TypeError:
            return service.predict_next_session(ticker)
    except ServiceError as exc:
        return _error(503, "model_artifact_unavailable", str(exc))


@market_router.websocket("/ws/realtime")
async def websocket_realtime(websocket: WebSocket) -> None:
    """Push live DNSE market snapshots to connected UI clients without page reload."""
    await websocket.accept()
    last_signature: tuple[Any, ...] | None = None
    try:
        while True:
            try:
                service, _ = _get_real_service()
                stocks = service.get_stocks()
                indices = service.get_market_latest()
                signature = (
                    stocks.get("last_realtime_timestamp"),
                    stocks.get("realtime_status"),
                    stocks.get("market_session_state"),
                    tuple((i["ticker"], i["close"], i["volume"]) for i in stocks.get("items", [])),
                )
                event_type = "snapshot" if last_signature is None else ("update" if signature != last_signature else "heartbeat")
                last_signature = signature
                is_open = bool(stocks.get("is_market_open"))
                payload: dict[str, Any] = {
                    "type": event_type,
                    "is_mock": False,
                    "data_source": stocks.get("data_source", "DNSE OpenAPI"),
                    "sent_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "updated_at": stocks.get("updated_at"),
                    "last_realtime_timestamp": stocks.get("last_realtime_timestamp"),
                    "realtime_status": stocks.get("realtime_status"),
                    "realtime_connected": stocks.get("realtime_connected"),
                    "market_session_state": stocks.get("market_session_state"),
                    "market_session_label": stocks.get("market_session_label"),
                    "is_market_open": is_open,
                    "is_stale": stocks.get("is_stale"),
                    "stale_reason": stocks.get("stale_reason"),
                }
                if event_type in {"snapshot", "update"}:
                    payload["stocks"] = stocks.get("items", [])
                    payload["indices"] = indices.get("items", [])
                await websocket.send_json(payload)
            except ServiceError as exc:
                is_open = False
                await websocket.send_json(
                    {
                        "type": "unavailable",
                        "is_mock": False,
                        "sent_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "error": str(exc),
                    }
                )

            try:
                # Poll every 2s during active trading hours; sleep 60s when market is closed
                wait_seconds = 2.0 if is_open else 60.0
                await asyncio.wait_for(websocket.receive_text(), timeout=wait_seconds)
            except asyncio.TimeoutError:
                continue
    except (WebSocketDisconnect, ConnectionResetError, RuntimeError, OSError):
        return


__all__ = ["market_router"]
