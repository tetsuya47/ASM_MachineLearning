"""Typed contracts for real-time DNSE market data ingestion and reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
import re
from typing import Any

from asm_ml.core.errors import ContractError
ALLOWED_REAL_SOURCES = frozenset({"dnse"})
FORBIDDEN_SYNTHETIC_MARKERS = frozenset({
    "synthetic",
    "mock",
    "fake",
    "dummy",
    "generated",
    "simulated",
    "test",
})
from asm_ml.data.realtime.market_state import MarketSessionState


class RealtimeDataType(str, Enum):
    TICK = "tick"
    MARKET_QUOTE = "market_quote"
    ORDER_BOOK = "order_book"
    INTRADAY_OHLCV = "intraday_ohlcv"
    SECURITY_STATUS = "security_status"


REALTIME_CSV_COLUMNS = (
    "event_id",
    "symbol",
    "data_type",
    "resolution",
    "timestamp",
    "trading_date",
    "last_price",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "matched_volume",
    "bid_price",
    "ask_price",
    "bid_volume",
    "ask_volume",
    "change",
    "change_percent",
    "security_status",
    "market_state",
    "source",
    "received_at",
    "latency_ms",
)


def _utc(value: datetime, field_name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ContractError(
            "INVALID_TIMESTAMP",
            f"{field_name} must be a timezone-aware datetime.",
            field=field_name,
        )
    return value.astimezone(timezone.utc)


def _dec_str(value: Decimal | None) -> str:
    return "" if value is None else str(value)


@dataclass(frozen=True, slots=True)
class RealtimeMarketEvent:
    """Normalized real-time market observation retaining only API-provided fields.

    Missing fields remain None; bid/ask, prices, or volumes are never inferred.
    """

    event_id: str
    symbol: str
    data_type: RealtimeDataType
    event_timestamp: datetime
    trading_date: date
    received_at: datetime
    source: str
    channel_or_endpoint: str
    market_state: MarketSessionState
    resolution: str | None = None
    last_price: Decimal | None = None
    open: Decimal | None = None
    high: Decimal | None = None
    low: Decimal | None = None
    close: Decimal | None = None
    volume: Decimal | None = None
    matched_volume: Decimal | None = None
    bid_price: Decimal | None = None
    ask_price: Decimal | None = None
    bid_volume: Decimal | None = None
    ask_volume: Decimal | None = None
    change: Decimal | None = None
    change_percent: Decimal | None = None
    security_status: str | None = None
    latency_ms: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise ContractError("INVALID_EVENT_ID", "event_id is required.", field="event_id")
        if not isinstance(self.symbol, str) or re.fullmatch(r"[A-Z][A-Z0-9]{0,19}", self.symbol) is None:
            raise ContractError("INVALID_SYMBOL", "symbol must be a canonical uppercase ticker.", field="symbol")
        if not isinstance(self.data_type, RealtimeDataType):
            raise ContractError("INVALID_DATA_TYPE", "data_type must be a RealtimeDataType.", field="data_type")
        if type(self.trading_date) is not date:
            raise ContractError("INVALID_DATE", "trading_date must be a calendar date.", field="trading_date")
        if not isinstance(self.market_state, MarketSessionState):
            raise ContractError("INVALID_MARKET_STATE", "market_state must be a MarketSessionState.", field="market_state")
        if not isinstance(self.source, str) or self.source not in ALLOWED_REAL_SOURCES:
            raise ContractError("UNAPPROVED_DATA_SOURCE", "Only real DNSE data is allowed.", field="source")
        if any(m in self.event_id.lower() or m in self.channel_or_endpoint.lower() for m in FORBIDDEN_SYNTHETIC_MARKERS):
            raise ContractError("SYNTHETIC_DATA_FORBIDDEN", "Synthetic/mock markers are forbidden.", field="event_id")

        object.__setattr__(self, "event_timestamp", _utc(self.event_timestamp, "event_timestamp"))
        object.__setattr__(self, "received_at", _utc(self.received_at, "received_at"))

        for price_name in ("last_price", "open", "high", "low", "close", "bid_price", "ask_price"):
            val = getattr(self, price_name)
            if val is not None:
                if not isinstance(val, Decimal) or not val.is_finite() or val <= 0:
                    raise ContractError("INVALID_PRICE", f"{price_name} must be a positive finite Decimal.", field=price_name)
        for vol_name in ("volume", "matched_volume", "bid_volume", "ask_volume"):
            val = getattr(self, vol_name)
            if val is not None:
                if not isinstance(val, Decimal) or not val.is_finite() or val < 0:
                    raise ContractError("INVALID_VOLUME", f"{vol_name} must be a non-negative finite Decimal.", field=vol_name)
        for delta_name in ("change", "change_percent"):
            val = getattr(self, delta_name)
            if val is not None:
                if not isinstance(val, Decimal) or not val.is_finite():
                    raise ContractError("INVALID_DELTA", f"{delta_name} must be a finite Decimal.", field=delta_name)
        if all(getattr(self, f) is not None for f in ("open", "high", "low", "close")):
            assert self.low is not None and self.open is not None and self.high is not None and self.close is not None
            if not (self.low <= self.open <= self.high and self.low <= self.close <= self.high):
                raise ContractError("INVALID_OHLC", "OHLC values violate low <= open/close <= high.")

    def to_csv_row(self) -> dict[str, str]:
        return {
            "event_id": self.event_id,
            "symbol": self.symbol,
            "data_type": self.data_type.value,
            "resolution": self.resolution or "",
            "timestamp": self.event_timestamp.isoformat(),
            "trading_date": self.trading_date.isoformat(),
            "last_price": _dec_str(self.last_price),
            "open": _dec_str(self.open),
            "high": _dec_str(self.high),
            "low": _dec_str(self.low),
            "close": _dec_str(self.close),
            "volume": _dec_str(self.volume),
            "matched_volume": _dec_str(self.matched_volume),
            "bid_price": _dec_str(self.bid_price),
            "ask_price": _dec_str(self.ask_price),
            "bid_volume": _dec_str(self.bid_volume),
            "ask_volume": _dec_str(self.ask_volume),
            "change": _dec_str(self.change),
            "change_percent": _dec_str(self.change_percent),
            "security_status": self.security_status or "",
            "market_state": self.market_state.value,
            "source": self.source,
            "received_at": self.received_at.isoformat(),
            "latency_ms": "" if self.latency_ms is None else f"{self.latency_ms:.2f}",
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "symbol": self.symbol,
            "data_type": self.data_type.value,
            "resolution": self.resolution,
            "timestamp": self.event_timestamp.isoformat(),
            "trading_date": self.trading_date.isoformat(),
            "last_price": str(self.last_price) if self.last_price is not None else None,
            "open": str(self.open) if self.open is not None else None,
            "high": str(self.high) if self.high is not None else None,
            "low": str(self.low) if self.low is not None else None,
            "close": str(self.close) if self.close is not None else None,
            "volume": str(self.volume) if self.volume is not None else None,
            "matched_volume": str(self.matched_volume) if self.matched_volume is not None else None,
            "bid_price": str(self.bid_price) if self.bid_price is not None else None,
            "ask_price": str(self.ask_price) if self.ask_price is not None else None,
            "bid_volume": str(self.bid_volume) if self.bid_volume is not None else None,
            "ask_volume": str(self.ask_volume) if self.ask_volume is not None else None,
            "change": str(self.change) if self.change is not None else None,
            "change_percent": str(self.change_percent) if self.change_percent is not None else None,
            "security_status": self.security_status,
            "market_state": self.market_state.value,
            "source": self.source,
            "channel_or_endpoint": self.channel_or_endpoint,
            "received_at": self.received_at.isoformat(),
            "latency_ms": self.latency_ms,
        }


@dataclass(frozen=True, slots=True)
class RealtimeSymbolReport:
    symbol: str
    data_types: tuple[str, ...]
    latest_timestamp: datetime | None
    records_received: int
    records_inserted: int
    records_duplicate: int
    stored_records: int
    status: str
    error_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "data_types": list(self.data_types),
            "latest_timestamp": self.latest_timestamp.astimezone(timezone.utc).isoformat() if self.latest_timestamp else None,
            "records_received": self.records_received,
            "records_inserted": self.records_inserted,
            "records_duplicate": self.records_duplicate,
            "stored_records": self.stored_records,
            "status": self.status,
            "error_code": self.error_code,
        }


@dataclass(frozen=True, slots=True)
class RealtimeSessionReport:
    session_id: str
    connection_method: str
    endpoint: str
    source: str
    market_state: MarketSessionState
    started_at: datetime
    finished_at: datetime
    symbols: tuple[RealtimeSymbolReport, ...]
    requests_succeeded: int
    requests_failed: int
    total_records_received: int
    total_records_inserted: int
    total_records_duplicate: int
    total_records_invalid: int
    latest_received_at: datetime | None
    avg_transport_latency_ms: float | None
    max_transport_latency_ms: float | None
    reconnect_count: int
    rate_limit_errors: int
    unsupported_symbols: tuple[str, ...]
    subscribed_channels: tuple[str, ...] = field(default_factory=tuple)
    storage_dir: str = ""
    limitations: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "connection_method": self.connection_method,
            "endpoint": self.endpoint,
            "source": self.source,
            "market_state": self.market_state.value,
            "started_at": self.started_at.astimezone(timezone.utc).isoformat(),
            "finished_at": self.finished_at.astimezone(timezone.utc).isoformat(),
            "requests_succeeded": self.requests_succeeded,
            "requests_failed": self.requests_failed,
            "total_records_received": self.total_records_received,
            "total_records_inserted": self.total_records_inserted,
            "total_records_duplicate": self.total_records_duplicate,
            "total_records_invalid": self.total_records_invalid,
            "latest_received_at": self.latest_received_at.astimezone(timezone.utc).isoformat() if self.latest_received_at else None,
            "avg_transport_latency_ms": self.avg_transport_latency_ms,
            "max_transport_latency_ms": self.max_transport_latency_ms,
            "reconnect_count": self.reconnect_count,
            "rate_limit_errors": self.rate_limit_errors,
            "unsupported_symbols": list(self.unsupported_symbols),
            "subscribed_channels": list(self.subscribed_channels),
            "storage_dir": self.storage_dir,
            "limitations": list(self.limitations),
            "symbols": [item.to_dict() for item in self.symbols],
        }

    def to_markdown(self) -> str:
        lines = [
            "# DNSE Real-Time Market Data Ingestion Report",
            "",
            f"- **Session ID:** `{self.session_id}`",
            f"- **Connection Method:** `{self.connection_method}`",
            f"- **API Endpoint:** `{self.endpoint}`",
            f"- **Market State (Asia/Ho_Chi_Minh):** `{self.market_state.value}`",
            f"- **Started / Finished (UTC):** `{self.started_at.astimezone(timezone.utc).isoformat()}` -> `{self.finished_at.astimezone(timezone.utc).isoformat()}`",
            "",
            "| Symbol | Data Type | Latest Timestamp | Records | Status |",
            "|---|---|---|---:|---|",
        ]
        for item in self.symbols:
            dt_label = ", ".join(item.data_types) if item.data_types else "none"
            ts_label = item.latest_timestamp.astimezone(timezone.utc).isoformat() if item.latest_timestamp else "N/A"
            lines.append(
                f"| {item.symbol} | {dt_label} | {ts_label} | {item.stored_records} | {item.status} |"
            )

        avg_lat = f"{self.avg_transport_latency_ms:.2f} ms" if self.avg_transport_latency_ms is not None else "N/A"
        max_lat = f"{self.max_transport_latency_ms:.2f} ms" if self.max_transport_latency_ms is not None else "N/A"
        lines.extend([
            "",
            "## Summary",
            "",
            f"- **Connection method:** `{self.connection_method}`",
            f"- **Actual API endpoint:** `{self.endpoint}`",
            f"- **Subscribed channels:** {', '.join(self.subscribed_channels) if self.subscribed_channels else 'N/A'}",
            f"- **Requests succeeded / failed:** {self.requests_succeeded} / {self.requests_failed}",
            f"- **Records received (this session):** {self.total_records_received}",
            f"- **New records inserted / duplicates / invalid:** {self.total_records_inserted} / {self.total_records_duplicate} / {self.total_records_invalid}",
            f"- **Latest received timestamp (UTC):** `{self.latest_received_at.astimezone(timezone.utc).isoformat() if self.latest_received_at else 'N/A'}`",
            f"- **Measured transport latency (avg / max):** {avg_lat} / {max_lat}",
            f"- **Reconnect count:** {self.reconnect_count}",
            f"- **Rate limit errors (HTTP 429):** {self.rate_limit_errors}",
            f"- **Unsupported symbols:** {', '.join(self.unsupported_symbols) if self.unsupported_symbols else 'None'}",
        ])
        if self.limitations:
            lines.extend(["", "## Limitations & Notes", ""])
            for note in self.limitations:
                lines.append(f"- {note}")
        return "\n".join(lines) + "\n"


__all__ = [
    "RealtimeDataType",
    "REALTIME_CSV_COLUMNS",
    "RealtimeMarketEvent",
    "RealtimeSymbolReport",
    "RealtimeSessionReport",
]
