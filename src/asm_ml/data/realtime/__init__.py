"""DNSE real-time market data ingestion package (WebSocket streaming + HTTP intraday polling)."""

from asm_ml.data.realtime.dnse_poller import (
    SUPPORTED_INTRADAY_RESOLUTIONS,
    DNSEHttpPoller,
    DNSEPollingConfig,
    PollingMetrics,
)
from asm_ml.data.realtime.dnse_stream import (
    DEFAULT_WS_CHANNELS,
    DNSE_WS_URL,
    SUPPORTED_WS_CHANNEL_TEMPLATES,
    DNSEStreamConfig,
    DNSEWebSocketClient,
    StreamMetrics,
    build_ws_auth_payload,
    resolve_channel_names,
)
from asm_ml.data.realtime.manager import DNSERealtimeManager
from asm_ml.data.realtime.market_state import (
    MARKET_TZ,
    MarketSessionState,
    classify_market_state,
    is_market_active,
    latest_trading_session_date,
)
from asm_ml.data.realtime.models import (
    REALTIME_CSV_COLUMNS,
    RealtimeDataType,
    RealtimeMarketEvent,
    RealtimeSessionReport,
    RealtimeSymbolReport,
)
from asm_ml.data.realtime.normalizer import (
    normalize_rest_intraday_ohlcv,
    normalize_ws_message,
)
from asm_ml.data.realtime.storage import (
    DNSERealtimeStore,
    RealtimeSymbolStats,
    RealtimeWriteResult,
)

__all__ = [
    "DEFAULT_WS_CHANNELS",
    "DNSE_WS_URL",
    "DNSEHttpPoller",
    "DNSEPollingConfig",
    "DNSERealtimeManager",
    "DNSERealtimeStore",
    "DNSEStreamConfig",
    "DNSEWebSocketClient",
    "MARKET_TZ",
    "MarketSessionState",
    "PollingMetrics",
    "REALTIME_CSV_COLUMNS",
    "RealtimeDataType",
    "RealtimeMarketEvent",
    "RealtimeSessionReport",
    "RealtimeSymbolReport",
    "RealtimeSymbolStats",
    "RealtimeWriteResult",
    "SUPPORTED_INTRADAY_RESOLUTIONS",
    "SUPPORTED_WS_CHANNEL_TEMPLATES",
    "StreamMetrics",
    "build_ws_auth_payload",
    "classify_market_state",
    "is_market_active",
    "latest_trading_session_date",
    "normalize_rest_intraday_ohlcv",
    "normalize_ws_message",
    "resolve_channel_names",
]
