"""Service factory for ASM Stock Insight (Dash)."""

from __future__ import annotations

from functools import lru_cache

from frontend.services.api_service import ApiMarketService
from frontend.services.base import MarketServiceBase, ServiceConfig, get_service_config
from frontend.services.mock_service import MockMarketService


@lru_cache(maxsize=1)
def get_market_service() -> tuple[MarketServiceBase, ServiceConfig]:
    """Return configured service instance without silent fallback from API to mock."""
    config = get_service_config()
    if config.use_mock:
        return MockMarketService(), config
    return ApiMarketService(base_url=config.api_base_url), config
