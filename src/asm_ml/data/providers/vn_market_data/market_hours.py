"""VN cash-equity session clock — reference utility vendored from vn-market-data.

Vendored verbatim from ``ternlabs/vn-market-data`` v0.4.1 ``market_hours.py``
(commit ``89c8d55054613509b1fd9db7226bcea0b7817c03``), MIT License,
Copyright (c) 2026 Mino.

ASM_MachineLearning note:
This module is a measured reference calendar utility only. It is never treated
as an independently verified authoritative exchange calendar (B10) and must not
bypass ASM's explicit ``calendar_verified`` / ``calendar_evidence`` requirements.
"""

from datetime import date, datetime, time, timedelta, timezone

ICT = timezone(timedelta(hours=7))

OPEN = time(8, 45)
CLOSE = time(15, 15)

EXCHANGE_HOLIDAYS: frozenset[date] = frozenset(date.fromisoformat(d) for d in (
    # 2018
    "2018-09-03", "2018-12-31",
    # 2019
    "2019-01-01", "2019-02-04", "2019-02-05", "2019-02-06", "2019-02-07", "2019-02-08",
    "2019-04-15", "2019-04-29", "2019-04-30", "2019-05-01", "2019-09-02",
    # 2020
    "2020-01-01", "2020-01-23", "2020-01-24", "2020-01-27", "2020-01-28", "2020-01-29",
    "2020-04-02", "2020-04-30", "2020-05-01", "2020-09-02",
    # 2021
    "2021-01-01", "2021-02-10", "2021-02-11", "2021-02-12", "2021-02-15", "2021-02-16",
    "2021-04-21", "2021-04-30", "2021-05-03", "2021-09-02", "2021-09-03",
    # 2022
    "2022-01-03", "2022-01-31", "2022-02-01", "2022-02-02", "2022-02-03", "2022-02-04",
    "2022-04-11", "2022-05-02", "2022-05-03", "2022-09-01", "2022-09-02",
    # 2023
    "2023-01-02", "2023-01-20", "2023-01-23", "2023-01-24", "2023-01-25", "2023-01-26",
    "2023-05-01", "2023-05-02", "2023-05-03", "2023-09-01", "2023-09-04",
    # 2024
    "2024-01-01", "2024-02-08", "2024-02-09", "2024-02-12", "2024-02-13", "2024-02-14",
    "2024-04-18", "2024-04-29", "2024-04-30", "2024-05-01", "2024-09-02", "2024-09-03",
    # 2025
    "2025-01-01", "2025-01-27", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
    "2025-04-07", "2025-04-30", "2025-05-01", "2025-05-02", "2025-09-01", "2025-09-02",
    # 2026
    "2026-01-01", "2026-01-02", "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19",
    "2026-02-20", "2026-04-27", "2026-04-30", "2026-05-01", "2026-08-31", "2026-09-01",
    "2026-09-02",
))

CALENDAR_FROM = date(2018, 6, 1)
CALENDAR_THROUGH = date(2026, 12, 31)
MAX_CLOSED_RUN_DAYS = 9


def calendar_covers(d: date) -> bool:
    """Whether the closure table can answer for `d`, rather than guessing at it."""
    return CALENDAR_FROM <= d <= CALENDAR_THROUGH


def is_trading_day(d: date) -> bool:
    """Whether the exchanges opened (or will open) on `d`."""
    if d.weekday() >= 5:
        return False
    return not (calendar_covers(d) and d in EXCHANGE_HOLIDAYS)


def sessions_between(start: date, end: date) -> int:
    """Trading days strictly after `start`, up to and including `end`."""
    n, d = 0, start
    while d < end:
        d += timedelta(days=1)
        if is_trading_day(d):
            n += 1
    return n


def session_live(now: datetime | None = None) -> bool:
    """True while the exchanges can still print a new price."""
    t = (now or datetime.now(timezone.utc)).astimezone(ICT)
    return is_trading_day(t.date()) and OPEN <= t.time() < CLOSE


def last_session_close(now: datetime | None = None) -> datetime:
    """The most recent session close that has already passed (tz-aware, ICT)."""
    t = (now or datetime.now(timezone.utc)).astimezone(ICT)
    for back in range(MAX_CLOSED_RUN_DAYS + 7):
        d = t.date() - timedelta(days=back)
        if is_trading_day(d) and (back > 0 or t.time() >= CLOSE):
            return datetime.combine(d, CLOSE, tzinfo=ICT)
    raise AssertionError(
        "no trading day within {} days of {} — the closure calendar claims a "
        "shutdown longer than any on record".format(MAX_CLOSED_RUN_DAYS + 7, t.date())
    )


def session_date(now: datetime | None = None) -> str:
    """The trading session a *live* read belongs to, as an ISO date."""
    now = now or datetime.now(timezone.utc)
    if session_live(now):
        return now.astimezone(ICT).date().isoformat()
    return last_session_close(now).date().isoformat()


def board_session(now: datetime | None = None) -> str | None:
    """The session a live *board* snapshot may be banked under, or None."""
    now = now or datetime.now(timezone.utc)
    t = now.astimezone(ICT)
    if is_trading_day(t.date()) and t.time() < OPEN:
        return None
    return session_date(now)


def fetch_due(last_ok: datetime | None, now: datetime | None = None) -> bool:
    """Whether a price-bearing fetch is worth making."""
    now = now or datetime.now(timezone.utc)
    if session_live(now):
        return True
    if last_ok is None:
        return True
    return last_ok.astimezone(ICT) < last_session_close(now)
