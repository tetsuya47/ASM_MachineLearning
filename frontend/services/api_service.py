"""HTTP API client & response adapter for ASM Stock Insight."""

from __future__ import annotations

from typing import Any

import requests

from frontend.services.base import MarketServiceBase, ServiceError


def adapt_prediction_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Map proposed API prediction contract to UI display schema.

    Proposed contract (not yet implemented in backend):
    POST /api/v1/predictions -> {ticker, horizon, predicted_label, probability_up, probability_down, ...}
    """
    adapted = dict(raw)
    adapted.setdefault("is_mock", False)
    adapted.setdefault("horizon", "1d")
    adapted.setdefault("horizon_label", "Phiên giao dịch kế tiếp (chưa gán ngày lịch)")
    adapted.setdefault("actual_label", None)
    adapted.setdefault("data_quality_status", "Đã xác thực từ API")
    return adapted


class ApiMarketService(MarketServiceBase):
    """Connects to central FastAPI backend. Never silently falls back to mock."""

    is_mock: bool = False

    def __init__(self, base_url: str, timeout: float = 8.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()

    def _request(self, method: str, path: str, json_body: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            resp = self._session.request(method, url, json=json_body, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
        except requests.exceptions.Timeout as exc:
            raise ServiceError(f"Hết thời gian chờ phản hồi từ backend ({url}).") from exc
        except requests.exceptions.ConnectionError as exc:
            raise ServiceError(f"Không thể kết nối tới backend tại {self.base_url}.") from exc
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "N/A"
            raise ServiceError(f"Backend trả về lỗi HTTP {status} tại {path}.") from exc
        except ValueError as exc:
            raise ServiceError(f"Phản hồi từ {path} không phải JSON hợp lệ.") from exc

        if not isinstance(payload, dict):
            raise ServiceError(f"Định dạng phản hồi từ {path} không đúng cấu trúc.")
        payload.setdefault("is_mock", False)
        return payload

    def get_stocks(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/stocks")

    def get_stock_detail(self, ticker: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/stocks/{ticker.upper()}")

    def get_market_latest(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/market/latest")

    def predict_next_session(self, ticker: str) -> dict[str, Any]:
        raw = self._request("POST", "/api/v1/predictions", json_body={"ticker": ticker.upper(), "horizon": "1d"})
        return adapt_prediction_payload(raw)

    def get_prediction_history(self) -> dict[str, Any]:
        data = self._request("GET", "/api/v1/predictions/history")
        data["items"] = [adapt_prediction_payload(item) for item in data.get("items", [])]
        return data

    def get_models(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/models")

    def get_metrics(self, ticker: str = "HPG") -> dict[str, Any]:
        return self._request("GET", f"/api/v1/metrics?ticker={ticker.upper()}")

    def get_health(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/health")
