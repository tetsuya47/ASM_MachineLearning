"""Integration and contract tests for real DNSE market service, REST API, and WebSocket."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
from fastapi.testclient import TestClient

FRONTEND = Path(__file__).absolute().parents[1]
REPO_ROOT = FRONTEND.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.server.app import create_app
from frontend.server.settings import AuthSettings
from frontend.services import get_market_service
from frontend.services.base import ServiceError, get_service_config
from frontend.services.dnse_service import DNSEMarketService


ORIGIN = "http://127.0.0.1:8765"
HEADERS = {"Origin": ORIGIN, "X-ASM-Request": "1"}


@pytest.fixture
def market_client(tmp_path, monkeypatch):
    monkeypatch.delenv("USE_MOCK", raising=False)
    monkeypatch.delenv("DATA_SOURCE", raising=False)
    monkeypatch.setenv("DNSE_WEB_LIVE_STREAM", "false")
    get_market_service.cache_clear()
    settings = AuthSettings(tmp_path / "accounts.sqlite3", origin=ORIGIN, session_seconds=300)
    app = create_app(settings, dashboard=False)
    with TestClient(app, base_url=ORIGIN, raise_server_exceptions=False) as client:
        yield client
    get_market_service.cache_clear()


def test_default_config_never_uses_mock(monkeypatch):
    monkeypatch.delenv("USE_MOCK", raising=False)
    monkeypatch.delenv("DATA_SOURCE", raising=False)
    cfg = get_service_config()
    assert cfg.use_mock is False
    assert cfg.data_source == "dnse"


def test_missing_dnse_store_raises_instead_of_mock_fallback(tmp_path):
    svc = DNSEMarketService(data_dir=tmp_path / "missing_dnse", enable_live_stream=False)
    with pytest.raises(ServiceError):
        svc.get_stocks()
    with pytest.raises(ServiceError):
        svc.get_market_latest()
    health = svc.get_health()
    assert health["is_mock"] is False
    assert health["backend_connected"] is False
    assert health["status"] == "dnse_data_unavailable"


def test_rest_endpoints_return_real_dnse_data_not_mock(market_client):
    health = market_client.get("/api/v1/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["is_mock"] is False
    assert h_json["data_source"] == "DNSE OpenAPI"
    assert h_json["historical_stock_records"] > 0
    assert h_json["trained_model_available"] is True
    assert "market_session_state" in h_json

    stocks = market_client.get("/api/v1/stocks")
    assert stocks.status_code == 200
    s_json = stocks.json()
    assert s_json["is_mock"] is False
    assert len(s_json["items"]) == 10
    assert all(item["close"] > 0 and item["data_source"] == "DNSE OpenAPI" for item in s_json["items"])

    detail = market_client.get("/api/v1/stocks/HPG")
    assert detail.status_code == 200
    d_json = detail.json()
    assert d_json["is_mock"] is False
    assert d_json["ticker"] == "HPG"
    assert len(d_json["history"]) >= 1000

    history = market_client.get("/api/v1/stocks/HPG/history?limit=10")
    assert history.status_code == 200
    assert history.json()["count"] == 10

    unknown = market_client.get("/api/v1/stocks/FAKE999")
    assert unknown.status_code == 404

    indices = market_client.get("/api/v1/market/latest")
    assert indices.status_code == 200
    idx_json = indices.json()
    assert idx_json["is_mock"] is False
    assert len(idx_json["items"]) == 6

    rt = market_client.get("/api/v1/realtime/latest")
    assert rt.status_code == 200
    rt_json = rt.json()
    assert rt_json["is_mock"] is False
    assert rt_json["count"] == 10


def test_predictions_and_metrics_use_real_trained_artifacts(market_client, tmp_path):
    metrics = market_client.get("/api/v1/metrics?ticker=HPG")
    assert metrics.status_code == 200
    m_json = metrics.json()
    assert m_json["is_mock"] is False
    assert m_json["supported"] is True
    assert len(m_json["models"]) == 6
    assert len(m_json["recent_20_sessions"]) == 20
    assert m_json["roc_curves"]

    models = market_client.get("/api/v1/models")
    assert models.status_code == 200
    assert models.json()["artifact_available"] is True
    assert len(models.json()["models"]) == 6

    pred_oof = market_client.post(
        "/api/v1/predictions",
        headers=HEADERS,
        json={"ticker": "HPG", "model_name": "OOF Stacking (Meta-Model)"},
    )
    assert pred_oof.status_code == 200
    assert pred_oof.json()["is_mock"] is False
    assert pred_oof.json()["model_name"] == "OOF Stacking (Meta-Model)"

    pred = market_client.post("/api/v1/predictions", headers=HEADERS, json={"ticker": "HPG"})
    assert pred.status_code == 200
    p_json = pred.json()
    assert p_json["is_mock"] is False
    assert p_json["ticker"] == "HPG"
    assert p_json["predicted_label"] in (0, 1)
    assert abs((p_json["probability_up"] + p_json["probability_down"]) - 1.0) < 1e-3
    assert p_json["artifact_sha256"]

    # Missing artifact store must still fail closed (never fabricate predictions or metrics)
    missing_svc = DNSEMarketService(artifacts_dir=tmp_path / "missing_artifacts", enable_live_stream=False)
    with pytest.raises(ServiceError):
        missing_svc.predict_next_session("HPG")
    missing_metrics = missing_svc.get_metrics("HPG")
    assert missing_metrics["supported"] is False
    assert missing_metrics["models"] == []


def test_production_api_blocks_mock_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_MOCK", "true")
    monkeypatch.delenv("ALLOW_MOCK_API_FOR_TESTS", raising=False)
    get_market_service.cache_clear()
    settings = AuthSettings(tmp_path / "accounts.sqlite3", origin=ORIGIN, session_seconds=300)
    app = create_app(settings, dashboard=False)
    with TestClient(app, base_url=ORIGIN, raise_server_exceptions=False) as client:
        resp = client.get("/api/v1/stocks")
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "market_data_unavailable"
    get_market_service.cache_clear()


def test_websocket_realtime_streams_snapshot(market_client):
    with market_client.websocket_connect("/api/v1/ws/realtime") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "snapshot"
        assert msg["is_mock"] is False
        assert len(msg["stocks"]) == 10
        assert len(msg["indices"]) == 6
        assert "market_session_state" in msg
        assert "realtime_status" in msg


def test_prediction_auto_reconciliation():
    svc = DNSEMarketService(enable_live_stream=False)
    completed = svc._query_db(
        svc.stocks_db,
        "SELECT trading_date, close FROM daily_ohlcv WHERE symbol = 'HPG' ORDER BY trading_date DESC LIMIT 2",
    )
    last_completed_date, last_completed_close = str(completed[0][0]), float(completed[0][1])
    prev_completed_date, prev_completed_close = str(completed[1][0]), float(completed[1][1])
    expected_label = 1 if last_completed_close > prev_completed_close else 0

    reconciled = svc.reconcile_prediction(
        {"ticker": "HPG", "input_session": prev_completed_date, "predicted_label": expected_label, "actual_label": None}
    )
    assert reconciled["actual_label"] == expected_label
    assert reconciled["actual_session"] == last_completed_date
    assert reconciled["actual_match"] is True

    # Latest completed session has no completed t+1 daily close yet -> stays unreconciled (None)
    pending = svc.reconcile_prediction(
        {"ticker": "HPG", "input_session": last_completed_date, "predicted_label": 1, "actual_label": None}
    )
    assert pending["actual_label"] is None


def test_price_board_endpoint_returns_real_dnse_board(market_client):
    resp = market_client.get("/api/v1/price-board")
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_mock"] is False
    assert len(data["indices"]) == 6
    assert len(data["stocks"]) == 10
    for s in data["stocks"]:
        assert s["ceiling"] > s["ref_price"] > s["floor"] > 0
        assert s["match_price"] > 0
    for idx in data["indices"]:
        assert len(idx["sparkline_closes"]) >= 10
