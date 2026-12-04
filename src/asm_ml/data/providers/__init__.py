"""Backward-compatible provider facade over contracts and gated adapters."""

from asm_ml.data.providers.contracts import (
    DailyMarketRequest,
    DailyRequestScope,
    DailySourcePage,
    MarketDataProvider,
    ProviderBatch,
    ProviderStatus,
    RetrievalLimits,
)

__all__ = ["ProviderStatus", "DailyMarketRequest", "DailyRequestScope", "RetrievalLimits",
           "DailySourcePage", "ProviderBatch", "MarketDataProvider"]

# Concrete application providers are obtained through the authorization gate.
from asm_ml.data.providers.vn_market_data_adapter import (
    ControlledDailyProvider,
    ControlledFetchResult,
    TransportCapabilityReport,
    create_controlled_daily_provider,
    create_vn_market_data_provider,
    inspect_controlled_transport_capabilities,
)

__all__.extend([
    "create_vn_market_data_provider", "create_controlled_daily_provider",
    "ControlledDailyProvider", "ControlledFetchResult",
    "TransportCapabilityReport", "inspect_controlled_transport_capabilities",
])
