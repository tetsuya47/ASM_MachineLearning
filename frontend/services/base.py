"""Service interface, universe loader, and configuration for ASM Stock Insight."""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_REPO_ROOT = _PROJECT_ROOT.parent
_CANONICAL_UNIVERSE_PATH = _REPO_ROOT / "configs" / "universe.yaml"

_STOCK_METADATA: dict[str, tuple[str, str]] = {
    "VIC": ("Tập đoàn Vingroup", "Bất động sản"),
    "VHM": ("Vinhomes", "Bất động sản"),
    "VCB": ("Vietcombank", "Ngân hàng"),
    "BID": ("BIDV", "Ngân hàng"),
    "CTG": ("VietinBank", "Ngân hàng"),
    "TCB": ("Techcombank", "Ngân hàng"),
    "VPB": ("VPBank", "Ngân hàng"),
    "MBB": ("MBBank", "Ngân hàng"),
    "HPG": ("Hòa Phát", "Thép"),
    "GAS": ("PV Gas", "Dầu khí"),
}

MODEL_NAMES: list[str] = [
    "Logistic Regression",
    "K-Nearest Neighbors (KNN)",
    "Decision Tree",
    "Random Forest",
    "Gradient Boosting",
    "OOF Stacking (Meta-Model)",
]

HORIZON_OPTIONS: list[dict[str, str]] = [
    {"label": "1 phiên kế tiếp (Chuẩn ASM)", "value": "1d"},
    {"label": "1 tuần · 5 phiên (Mở rộng)", "value": "5d"},
    {"label": "1 tháng · 20 phiên (Mở rộng)", "value": "20d"},
]


def load_universe() -> tuple[list[dict[str, str]], list[str]]:
    """Load 10 target stocks and 6 market indices from canonical configs/universe.yaml."""
    with _CANONICAL_UNIVERSE_PATH.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    stocks: list[dict[str, str]] = []
    indices: list[str] = []
    for item in data.get("instruments", []):
        ticker = str(item["ticker"]).upper()
        role = item.get("role")
        if role == "prediction_target":
            name, sector = _STOCK_METADATA.get(ticker, (ticker, "Khác"))
            stocks.append({"ticker": ticker, "name": name, "sector": sector})
        elif role == "market_context":
            indices.append(ticker)
    return stocks, indices


TARGET_TICKERS, MARKET_INDICES = load_universe()


class ServiceError(RuntimeError):
    """Raised when backend API communication fails or returns invalid data."""


@dataclass(frozen=True)
class ServiceConfig:
    """Runtime configuration read from environment variables."""

    use_mock: bool
    api_base_url: str
    data_source: str = "dnse"


def get_service_config() -> ServiceConfig:
    """Load DATA_SOURCE, USE_MOCK and API_BASE_URL from environment without secrets.

    Production always defaults to real DNSE data ('dnse') and NEVER silently falls
    back to mock data when DNSE stores or credentials are unavailable. Mock mode
    is enabled ONLY when explicitly requested (e.g. isolated automated tests).
    """
    raw_source = os.getenv("DATA_SOURCE", "").strip().lower()
    raw_mock = os.getenv("USE_MOCK")
    api_base_url = os.getenv("API_BASE_URL", "http://127.0.0.1:8050").strip().rstrip("/")

    if raw_source in {"dnse", "api", "mock"}:
        return ServiceConfig(
            use_mock=(raw_source == "mock"),
            api_base_url=api_base_url,
            data_source=raw_source,
        )
    if raw_mock is not None:
        use_mock = raw_mock.strip().lower() in {"1", "true", "yes", "on"}
        source = "mock" if use_mock else "dnse"
        return ServiceConfig(use_mock=use_mock, api_base_url=api_base_url, data_source=source)
    return ServiceConfig(use_mock=False, api_base_url=api_base_url, data_source="dnse")


class MarketServiceBase(ABC):
    """Common contract for MockMarketService and ApiMarketService."""

    is_mock: bool = True

    @abstractmethod
    def get_stocks(self) -> dict[str, Any]:
        """Return latest daily summary for target stocks."""

    @abstractmethod
    def get_stock_detail(self, ticker: str) -> dict[str, Any]:
        """Return stock metadata and daily OHLCV history."""

    @abstractmethod
    def get_market_latest(self) -> dict[str, Any]:
        """Return latest summary for market context indices."""

    @abstractmethod
    def predict_next_session(self, ticker: str) -> dict[str, Any]:
        """Request next-trading-session direction classification (horizon='1d')."""

    @abstractmethod
    def get_prediction_history(self) -> dict[str, Any]:
        """Return historical prediction records."""

    @abstractmethod
    def get_models(self) -> dict[str, Any]:
        """Return available models metadata."""

    @abstractmethod
    def get_metrics(self, ticker: str = "HPG") -> dict[str, Any]:
        """Return evaluation metrics, confusion matrices, ROC data, and 20-session check for ticker."""

    @abstractmethod
    def get_health(self) -> dict[str, Any]:
        """Return backend/data health status."""
