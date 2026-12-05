"""Explicit synthetic trading segments; no production schedule or discovery.

All facts, identifiers and evidence references come from the caller. A digest
binds these declarations; it does not verify an exchange or approve a calendar.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from types import MappingProxyType
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from asm_ml.core.errors import ContractError
from .contracts import CandleInterval


_TIMEZONE = "Asia/Ho_Chi_Minh"
_MAX_SEGMENTS = 64
_MAX_GRID = 10_000
_MAX_SESSIONS = 4096


def _invalid(message="Explicit, ordered synthetic session facts are required."):
    raise ContractError("INVALID_INTRADAY_CALENDAR", message)


def _utc(value):
    try:
        if type(value) is not datetime or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError
        return value.astimezone(timezone.utc)
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
        _invalid("Calendar boundaries must be explicit timezone-aware instants.")


def _text(value, limit=128):
    return (type(value) is str and 0 < len(value) <= limit and value == value.strip()
            and not any(ord(char) < 32 for char in value))


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class TradingSegment:
    start: datetime
    end: datetime

    def __post_init__(self):
        start, end = _utc(self.start), _utc(self.end)
        if not start < end or end - start > timedelta(days=1):
            _invalid("A trading segment must have a positive duration of at most one day.")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)


@dataclass(frozen=True, slots=True)
class TradingSession:
    session_id: str
    session_date: date
    segments: tuple[TradingSegment, ...]
    timezone_name: str
    calendar_id: str
    calendar_version: str
    evidence_ref: str
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (not _text(self.session_id) or type(self.session_date) is not date
                or type(self.timezone_name) is not str or self.timezone_name != _TIMEZONE or not _text(self.calendar_id)
                or not _text(self.calendar_version) or not _text(self.evidence_ref, 512)
                or type(self.segments) not in (tuple, list)
                or not 1 <= len(self.segments) <= _MAX_SEGMENTS):
            _invalid()
        try:
            zone = ZoneInfo(_TIMEZONE)
            if any(type(item) is not TradingSegment for item in self.segments):
                _invalid()
            segments = tuple(replace(item) for item in self.segments)
            if (any(item.start.astimezone(zone).date() != self.session_date
                    or item.end.astimezone(zone).date() != self.session_date for item in segments)
                    or any(left.end > right.start for left, right in zip(segments, segments[1:]))
                    or segments[-1].end - segments[0].start > timedelta(days=1)):
                _invalid("Segments must be ordered, disjoint and on the explicit Vietnam session date.")
        except (AttributeError, TypeError, ValueError, OverflowError, RecursionError, ZoneInfoNotFoundError):
            _invalid()
        object.__setattr__(self, "segments", segments)
        object.__setattr__(self, "content_digest", _digest({
            "schema_version": "intraday-session-v1", "session_id": self.session_id,
            "session_date": self.session_date.isoformat(), "timezone_name": self.timezone_name,
            "calendar_id": self.calendar_id, "calendar_version": self.calendar_version,
            "evidence_ref": self.evidence_ref,
            "segments": [[item.start.isoformat(), item.end.isoformat()] for item in segments],
        }))

    @property
    def start(self) -> datetime:
        return self.segments[0].start

    @property
    def end(self) -> datetime:
        return self.segments[-1].end

    @property
    def breaks(self) -> tuple[TradingSegment, ...]:
        return tuple(TradingSegment(left.end, right.start)
                     for left, right in zip(self.segments, self.segments[1:])
                     if left.end < right.start)

    @property
    def active_duration(self) -> timedelta:
        return sum((item.end - item.start for item in self.segments), timedelta(0))

    def expected_starts(self, interval: CandleInterval, *, start: datetime | None = None,
                        end: datetime | None = None, cutoff: datetime | None = None) -> tuple[datetime, ...]:
        """Return the exact closed grid within an explicit optional subwindow.

        Segment lengths and active subwindow boundaries must align exactly;
        incomplete trailing bars are errors, never silently discarded.
        """
        session = checked_session(self)
        duration = _grid_duration(session, interval)
        lower = session.start if start is None else _utc(start)
        upper = session.end if end is None else _utc(end)
        decision = None if cutoff is None else _utc(cutoff)
        if not session.start <= lower < upper <= session.end:
            _invalid("The requested grid window must be contained in its declared session.")
        for boundary in (lower, upper):
            for segment in session.segments:
                if segment.start <= boundary <= segment.end and (boundary - segment.start) % duration:
                    _invalid("Active grid window boundaries must align to the declared segment.")
        result = []
        for segment in session.segments:
            instant = segment.start
            while instant < segment.end:
                bar_end = instant + duration
                if lower <= instant and bar_end <= upper and (decision is None or bar_end <= decision):
                    result.append(instant)
                instant = bar_end
        return tuple(result)

    def segment_for(self, start: datetime, end: datetime, interval: CandleInterval) -> TradingSegment:
        session = checked_session(self)
        duration = _grid_duration(session, interval)
        start, end = _utc(start), _utc(end)
        if end - start != duration:
            _invalid("Candle duration must match the explicit requested interval.")
        for segment in session.segments:
            if segment.start <= start < end <= segment.end:
                if (start - segment.start) % duration:
                    _invalid("Candle start must align to its explicit trading segment.")
                return segment
        _invalid("Candle lies outside an active segment or spans a supplied break.")

    def progress_at(self, instant: datetime) -> float:
        """Active elapsed fraction; breaks are excluded and endpoints clipped."""
        session, instant = checked_session(self), _utc(instant)
        elapsed = sum((min(max(instant - item.start, timedelta(0)), item.end - item.start)
                       for item in session.segments), timedelta(0))
        return elapsed / session.active_duration


def checked_session(value: TradingSession) -> TradingSession:
    """Revalidate a stored session and its nested segments without discovery."""
    if type(value) is not TradingSession:
        _invalid("A typed explicitly supplied trading session is required.")
    try:
        checked = replace(value)
        if checked.content_digest != value.content_digest:
            _invalid("The stored session no longer matches its recorded facts.")
        return checked
    except ContractError:
        raise
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
        _invalid()


def _grid_duration(session, interval):
    if type(interval) is not CandleInterval:
        _invalid("An explicit supported 1m or 5m interval is required.")
    duration = interval.duration
    count = 0
    for segment in session.segments:
        length = segment.end - segment.start
        if length % duration:
            _invalid("A supplied segment has a partial trailing candle for this interval.")
        count += length // duration
    if not 1 <= count <= _MAX_GRID:
        _invalid("The declared session exceeds the bounded interval grid.")
    return duration


class SessionCalendar(ABC):
    """An explicit lookup port; no calendar discovery or production defaults."""

    @abstractmethod
    def get_session(self, session_id: str) -> TradingSession:
        """Return the explicitly identified supplied session or a typed error."""


@dataclass(frozen=True, slots=True)
class SuppliedSessionCalendar(SessionCalendar):
    sessions: tuple[TradingSession, ...]
    _by_id: Mapping[str, TradingSession] = field(init=False, repr=False, compare=False)
    content_digest: str = field(init=False)

    def __post_init__(self):
        if type(self.sessions) not in (tuple, list) or not 1 <= len(self.sessions) <= _MAX_SESSIONS:
            _invalid("A bounded explicit nonempty collection of synthetic sessions is required.")
        sessions = tuple(checked_session(item) for item in self.sessions)
        by_id = {item.session_id: item for item in sessions}
        if len(by_id) != len(sessions):
            _invalid("Supplied calendar session identities must be unique.")
        object.__setattr__(self, "sessions", sessions)
        object.__setattr__(self, "_by_id", MappingProxyType(by_id))
        object.__setattr__(self, "content_digest", _digest({
            "schema_version": "supplied-intraday-calendar-v1",
            "sessions": [item.content_digest for item in sessions],
        }))

    def get_session(self, session_id: str) -> TradingSession:
        if not _text(session_id):
            _invalid("An explicit bounded session identity is required.")
        result = self._by_id.get(session_id)
        if result is None:
            raise ContractError("INTRADAY_SESSION_NOT_SUPPLIED", "The requested session was not supplied to this calendar.")
        return checked_session(result)


__all__ = ["TradingSegment", "TradingSession", "SessionCalendar", "SuppliedSessionCalendar"]
