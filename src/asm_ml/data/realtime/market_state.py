"""Vietnam equity market session state classifier (Asia/Ho_Chi_Minh).

Handles pre-market, continuous morning trading, lunch break, afternoon trading,
market closed, trading holiday, and per-symbol trading halt states.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from enum import Enum

from asm_ml.data.providers.vn_market_data.market_hours import (
    EXCHANGE_HOLIDAYS,
    calendar_covers,
    is_trading_day,
)


MARKET_TZ = timezone(timedelta(hours=7), name="Asia/Ho_Chi_Minh")

_PRE_MARKET_START = time(8, 45)
_MORNING_START = time(9, 0)
_LUNCH_START = time(11, 30)
_AFTERNOON_START = time(13, 0)
_MARKET_CLOSE = time(15, 0)


class MarketSessionState(str, Enum):
    PRE_MARKET = "pre_market"
    CONTINUOUS_TRADING = "continuous_trading"
    LUNCH_BREAK = "lunch_break"
    AFTERNOON_TRADING = "afternoon_trading"
    MARKET_CLOSED = "market_closed"
    TRADING_HALT = "trading_halt"
    TRADING_HOLIDAY = "trading_holiday"


_ACTIVE_TRADING_STATES = frozenset({
    MarketSessionState.PRE_MARKET,
    MarketSessionState.CONTINUOUS_TRADING,
    MarketSessionState.AFTERNOON_TRADING,
})


def classify_market_state(
    now: datetime | None = None,
    *,
    symbol_status: str | None = None,
) -> MarketSessionState:
    """Return the current Vietnam cash-equity session state in Asia/Ho_Chi_Minh."""
    if symbol_status is not None and symbol_status.strip().upper() in {"HALT", "HALTED", "SUSPENDED"}:
        return MarketSessionState.TRADING_HALT

    instant = (now or datetime.now(timezone.utc)).astimezone(MARKET_TZ)
    current_day = instant.date()

    if calendar_covers(current_day) and current_day in EXCHANGE_HOLIDAYS:
        return MarketSessionState.TRADING_HOLIDAY
    if current_day.weekday() >= 5:
        return MarketSessionState.MARKET_CLOSED

    clock = instant.time()
    if clock < _PRE_MARKET_START or clock >= _MARKET_CLOSE:
        return MarketSessionState.MARKET_CLOSED
    if _PRE_MARKET_START <= clock < _MORNING_START:
        return MarketSessionState.PRE_MARKET
    if _MORNING_START <= clock < _LUNCH_START:
        return MarketSessionState.CONTINUOUS_TRADING
    if _LUNCH_START <= clock < _AFTERNOON_START:
        return MarketSessionState.LUNCH_BREAK
    return MarketSessionState.AFTERNOON_TRADING


def is_market_active(state: MarketSessionState) -> bool:
    """Whether the exchange can emit live in-session price updates."""
    return state in _ACTIVE_TRADING_STATES


def latest_trading_session_date(now: datetime | None = None) -> date:
    """Return today's date if a trading session has started, else the latest trading day."""
    instant = (now or datetime.now(timezone.utc)).astimezone(MARKET_TZ)
    day = instant.date()
    if is_trading_day(day) and instant.time() >= _MORNING_START:
        return day
    for back in range(1, 20):
        candidate = day - timedelta(days=back)
        if is_trading_day(candidate):
            return candidate
    return day


__all__ = [
    "MARKET_TZ",
    "MarketSessionState",
    "classify_market_state",
    "is_market_active",
    "latest_trading_session_date",
]
