"""Normalizers for DNSE WebSocket messages and REST intraday OHLCV responses.

Strictly maps only fields present in DNSE payloads; never invents bid/ask,
volume, or trade prices when absent.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from typing import Any

from asm_ml.core.errors import ContractError
from asm_ml.data.realtime.market_state import MARKET_TZ, MarketSessionState, classify_market_state
from asm_ml.data.realtime.models import RealtimeDataType, RealtimeMarketEvent


def _to_decimal(value: object, *, allow_zero: bool = True, allow_negative: bool = False) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    if not isinstance(value, (int, float, str, Decimal)):
        return None
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, ValueError, OverflowError):
        return None
    if not dec.is_finite():
        return None
    if not allow_negative and dec < 0:
        return None
    if not allow_zero and not allow_negative and dec <= 0:
        return None
    return dec


def _parse_timestamp(value: object) -> datetime | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            return None
        return value.astimezone(timezone.utc)
    if isinstance(value, (int, float, Decimal)):
        try:
            num = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if num <= 0:
            return None
        # Distinguish seconds vs milliseconds vs nanoseconds
        if num >= 1e17:
            num /= 1e9
        elif num >= 1e14:
            num /= 1e6
        elif num >= 1e11:
            num /= 1e3
        try:
            return datetime.fromtimestamp(num, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.isdigit():
            return _parse_timestamp(int(text))
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed.astimezone(timezone.utc)
    return None


def _first_present(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _extract_top_level(levels: object) -> tuple[Decimal | None, Decimal | None]:
    if not isinstance(levels, (list, tuple)) or not levels:
        return None, None
    first = levels[0]
    if not isinstance(first, Mapping):
        return None, None
    price = _to_decimal(_first_present(first, ("price", "p", "bidPrice", "askPrice")), allow_zero=False)
    volume = _to_decimal(_first_present(first, ("qtty", "quantity", "volume", "vol", "v")), allow_zero=True)
    return price, volume


def _channel_data_type(channel: str) -> tuple[RealtimeDataType | None, str | None]:
    lowered = channel.strip().lower()
    if lowered.startswith("tick.") or lowered.startswith("tick_extra."):
        return RealtimeDataType.TICK, None
    if lowered.startswith("top_price."):
        return RealtimeDataType.ORDER_BOOK, None
    if lowered.startswith("stock_info."):
        return RealtimeDataType.MARKET_QUOTE, None
    if lowered.startswith("security_definition."):
        return RealtimeDataType.SECURITY_STATUS, None
    if lowered.startswith("ohlc.") or lowered.startswith("ohlc_closed."):
        parts = channel.split(".")
        resolution = parts[1] if len(parts) >= 2 else None
        return RealtimeDataType.INTRADAY_OHLCV, resolution
    return None, None


def _stable_digest(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def normalize_rest_intraday_ohlcv(
    payload: object,
    *,
    symbol: str,
    resolution: str,
    received_at: datetime,
    endpoint: str,
    market_state: MarketSessionState | None = None,
    transport_latency_ms: float | None = None,
) -> tuple[tuple[RealtimeMarketEvent, ...], int]:
    """Normalize a DNSE REST /price/ohlc intraday payload into RealtimeMarketEvent items.

    Returns ``(events, invalid_count)``. Never fabricates missing OHLCV fields.
    """
    if not isinstance(payload, Mapping):
        return (), 1
    required = ("t", "o", "h", "l", "c", "v")
    cols = {k: payload.get(k) for k in required}
    if any(not isinstance(col, list) for col in cols.values()):
        return (), 1
    lengths = {len(col) for col in cols.values()}
    if len(lengths) != 1:
        return (), 1

    canonical_symbol = symbol.strip().upper()
    recv_utc = received_at.astimezone(timezone.utc)
    state = market_state or classify_market_state(recv_utc)
    events: list[RealtimeMarketEvent] = []
    invalid_count = 0

    for idx in range(len(cols["t"])):
        ts_dt = _parse_timestamp(cols["t"][idx])
        o = _to_decimal(cols["o"][idx], allow_zero=False)
        h = _to_decimal(cols["h"][idx], allow_zero=False)
        l = _to_decimal(cols["l"][idx], allow_zero=False)
        c = _to_decimal(cols["c"][idx], allow_zero=False)
        v = _to_decimal(cols["v"][idx], allow_zero=True)
        if ts_dt is None or o is None or h is None or l is None or c is None or v is None:
            invalid_count += 1
            continue
        if not (l <= o <= h and l <= c <= h):
            invalid_count += 1
            continue

        trading_day = ts_dt.astimezone(MARKET_TZ).date()
        epoch_sec = int(ts_dt.timestamp())
        event_id = f"dnse:rest:ohlc:{resolution}:{canonical_symbol}:{epoch_sec}"
        try:
            events.append(
                RealtimeMarketEvent(
                    event_id=event_id,
                    symbol=canonical_symbol,
                    data_type=RealtimeDataType.INTRADAY_OHLCV,
                    resolution=resolution,
                    event_timestamp=ts_dt,
                    trading_date=trading_day,
                    received_at=recv_utc,
                    source="dnse",
                    channel_or_endpoint=endpoint,
                    market_state=state,
                    last_price=c,
                    open=o,
                    high=h,
                    low=l,
                    close=c,
                    volume=v,
                    latency_ms=transport_latency_ms,
                )
            )
        except ContractError:
            invalid_count += 1

    events.sort(key=lambda item: item.event_timestamp)
    return tuple(events), invalid_count


def normalize_ws_message(
    message: Mapping[str, Any],
    *,
    received_at: datetime,
    allowed_symbols: frozenset[str] | None = None,
) -> RealtimeMarketEvent | None:
    """Normalize a DNSE WebSocket market data frame into RealtimeMarketEvent.

    Returns None for control messages (welcome/auth_success/subscribed/ping/pong)
    or unrecognized/unmapped frames. Raises ContractError on malformed real data.
    """
    if not isinstance(message, Mapping):
        return None
    action = message.get("action")
    if action in {"welcome", "auth_success", "subscribed", "unsubscribed", "ping", "pong", "error", "connection_expired"}:
        return None

    channel = str(message.get("channel") or message.get("topic") or "")
    data = message.get("data") if isinstance(message.get("data"), Mapping) else message
    if not isinstance(data, Mapping):
        return None

    data_type, resolution = _channel_data_type(channel)
    if data_type is None:
        return None

    raw_symbol = _first_present(data, ("symbol", "ticker", "code"))
    if not isinstance(raw_symbol, str) or not raw_symbol.strip():
        return None
    symbol = raw_symbol.strip().upper()
    if allowed_symbols is not None and symbol not in allowed_symbols:
        return None

    recv_utc = received_at.astimezone(timezone.utc)
    raw_ts = _first_present(data, ("timestamp", "time", "sendingTime", "matchTime", "t", "updatedAt"))
    event_ts = _parse_timestamp(raw_ts) or _parse_timestamp(message.get("timestamp"))
    if event_ts is None:
        raise ContractError("MISSING_EVENT_TIMESTAMP", "WebSocket market data frame lacked a valid timestamp.")

    trading_day = event_ts.astimezone(MARKET_TZ).date()
    security_status_raw = _first_present(data, ("securityStatus", "tradingStatus", "status"))
    security_status = str(security_status_raw).strip() if isinstance(security_status_raw, str) and security_status_raw.strip() else None
    market_state = classify_market_state(recv_utc, symbol_status=security_status)
    latency_ms = max(0.0, (recv_utc - event_ts).total_seconds() * 1000.0)

    last_price = _to_decimal(_first_present(data, ("matchPrice", "lastPrice", "close", "c")), allow_zero=False)
    open_v = _to_decimal(_first_present(data, ("openPrice", "open", "o")), allow_zero=False)
    high_v = _to_decimal(_first_present(data, ("highestPrice", "high", "h")), allow_zero=False)
    low_v = _to_decimal(_first_present(data, ("lowestPrice", "low", "l")), allow_zero=False)
    close_v = _to_decimal(_first_present(data, ("closePrice", "close", "c")), allow_zero=False)
    volume = _to_decimal(_first_present(data, ("totalVolumeTraded", "totalVolume", "volume", "v")), allow_zero=True)
    matched_volume = _to_decimal(_first_present(data, ("matchQtty", "lastVolume", "matchedVolume")), allow_zero=True)
    change = _to_decimal(_first_present(data, ("changedValue", "change")), allow_zero=True, allow_negative=True)
    change_pct = _to_decimal(_first_present(data, ("changedRatio", "changePercent", "ratioChange")), allow_zero=True, allow_negative=True)

    bid_price, bid_volume = _extract_top_level(data.get("bid"))
    ask_price, ask_volume = _extract_top_level(_first_present(data, ("offer", "ask")))
    if bid_price is None:
        bid_price = _to_decimal(_first_present(data, ("bestBidPrice", "bidPrice")), allow_zero=False)
    if bid_volume is None:
        bid_volume = _to_decimal(_first_present(data, ("bestBidQtty", "bidVolume")), allow_zero=True)
    if ask_price is None:
        ask_price = _to_decimal(_first_present(data, ("bestOfferPrice", "askPrice")), allow_zero=False)
    if ask_volume is None:
        ask_volume = _to_decimal(_first_present(data, ("bestOfferQtty", "askVolume")), allow_zero=True)

    digest = _stable_digest(dict(data))
    event_id = f"dnse:ws:{data_type.value}:{symbol}:{int(event_ts.timestamp() * 1000)}:{digest}"

    return RealtimeMarketEvent(
        event_id=event_id,
        symbol=symbol,
        data_type=data_type,
        resolution=resolution,
        event_timestamp=event_ts,
        trading_date=trading_day,
        received_at=recv_utc,
        source="dnse",
        channel_or_endpoint=channel,
        market_state=market_state,
        last_price=last_price,
        open=open_v,
        high=high_v,
        low=low_v,
        close=close_v,
        volume=volume,
        matched_volume=matched_volume,
        bid_price=bid_price,
        ask_price=ask_price,
        bid_volume=bid_volume,
        ask_volume=ask_volume,
        change=change,
        change_percent=change_pct,
        security_status=security_status,
        latency_ms=latency_ms,
    )


__all__ = ["normalize_rest_intraday_ohlcv", "normalize_ws_message"]
