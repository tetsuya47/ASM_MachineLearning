"""Immutable 1m/5m contracts; no collector, calendar discovery or ML runtime.

Candle/session/cutoff instants normalize to UTC; source provenance is retained.
Caller-supplied session bounds and expected starts are assertions, not verified
exchange calendars. Expected starts may omit an explicit market break; missing
expected bars cannot be bridged. Closed bars alone can enter a snapshot.
Session scopes within a snapshot must be identical or disjoint; overlapping
scopes cannot silently change the interval grid or session boundaries.

Decimal coefficients have at most 38 digits, precision at most 12 fractional
places, and values at most 1E30. These are software representation limits, not
claims about provider units or economic price ranges. Prices are positive;
genuine zero volume remains zero. Unknown availability stays unknown on a
candle and blocks snapshot construction. Retrieval never fills availability.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from re import fullmatch

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import InstrumentType, _ISO_4217_CURRENCIES
from asm_ml.data.provenance import ProviderProvenance


class CandleInterval(str, Enum):
    ONE_MINUTE = "1m"
    FIVE_MINUTES = "5m"

    @property
    def duration(self) -> timedelta:
        return timedelta(minutes=1 if self is CandleInterval.ONE_MINUTE else 5)


def _utc(value: object, name: str) -> datetime:
    try:
        if isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() is not None:
            return value.astimezone(timezone.utc)
    except (ValueError, TypeError, OverflowError):
        pass
    raise ContractError("INVALID_INTRADAY_TIMESTAMP", "An explicit timezone-aware instant is required.", field=name)


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError("INVALID_INTRADAY_IDENTITY", "Explicit nonempty instrument metadata is required.", field=name)


@dataclass(frozen=True, slots=True)
class IntradayHorizon:
    """Forward bars are a separate target definition, never a Daily horizon."""

    interval: CandleInterval
    forward_bars: int
    feature_version: str = "intraday-features-v1"
    schema_version: str = "intraday-horizon-v1"

    def __post_init__(self) -> None:
        if not isinstance(self.interval, CandleInterval):
            raise ContractError("INVALID_INTRADAY_INTERVAL", "Only explicit 1m or 5m candle intervals are supported.")
        if type(self.forward_bars) is not int or not 1 <= self.forward_bars <= 10000:
            raise ContractError("INVALID_INTRADAY_HORIZON", "Forward bars must be a plain integer from one to 10000.")
        if self.feature_version != "intraday-features-v1" or self.schema_version != "intraday-horizon-v1":
            raise ContractError("INTRADAY_VERSION_MISMATCH", "A compatible namespaced Intraday horizon/feature version is required.")

    @property
    def horizon(self) -> str:
        return f"intraday:{self.interval.value}:{self.forward_bars}bars"


@dataclass(frozen=True, slots=True)
class IntradayCandle:
    symbol: str
    instrument_type: InstrumentType
    exchange: str
    exchange_evidence: str
    currency: str | None
    adjustment_policy: str
    interval: CandleInterval
    start: datetime
    end: datetime
    session_start: datetime
    session_end: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    provenance: ProviderProvenance
    closed: bool
    schema_version: str = "intraday-candle-v1"

    def __post_init__(self) -> None:
        if self.schema_version != "intraday-candle-v1":
            raise ContractError("INTRADAY_VERSION_MISMATCH", "A compatible namespaced Intraday candle version is required.")
        if not isinstance(self.symbol, str) or fullmatch(r"[A-Z][A-Z0-9]{0,19}", self.symbol) is None:
            raise ContractError("INVALID_INTRADAY_IDENTITY", "A canonical uppercase symbol is required.", field="symbol")
        if not isinstance(self.instrument_type, InstrumentType):
            raise ContractError("INVALID_INTRADAY_IDENTITY", "An explicit STOCK or INDEX role is required.", field="instrument_type")
        for name in ("exchange", "exchange_evidence", "adjustment_policy"):
            _text(getattr(self, name), name)
        if ((self.instrument_type is InstrumentType.STOCK
             and (not isinstance(self.currency, str) or self.currency not in _ISO_4217_CURRENCIES))
                or (self.instrument_type is InstrumentType.INDEX and self.currency is not None)):
            raise ContractError("INVALID_INTRADAY_IDENTITY", "Stock currency must be known; index currency must remain unset.", field="currency")
        if not isinstance(self.interval, CandleInterval):
            raise ContractError("INVALID_INTRADAY_INTERVAL", "Only explicit 1m or 5m candle intervals are supported.")
        if type(self.closed) is not bool:
            raise ContractError("INVALID_INTRADAY_CLOSED_STATE", "An explicit boolean closed state is required.")
        if not self.closed:
            raise ContractError("INTRADAY_OPEN_CANDLE", "An unfinished candle cannot be represented as a closed observation.")
        for name in ("start", "end", "session_start", "session_end"):
            object.__setattr__(self, name, _utc(getattr(self, name), name))
        if self.end - self.start != self.interval.duration:
            raise ContractError("INVALID_INTRADAY_INTERVAL", "Candle duration must match its explicit interval.")
        if not self.session_start <= self.start < self.end <= self.session_end:
            raise ContractError("INTRADAY_OUTSIDE_SESSION", "Candle must lie completely within explicit supplied session bounds.")
        if (self.start - self.session_start) % self.interval.duration != timedelta(0):
            raise ContractError("INTRADAY_UNALIGNED_CANDLE", "Candle start must align to the supplied session anchor and interval.")
        if not isinstance(self.provenance, ProviderProvenance):
            raise ContractError("INVALID_INTRADAY_PROVENANCE", "Typed provider provenance is required.")
        if self.provenance.retrieved_at < self.end:
            raise ContractError("INTRADAY_PREMATURE_RETRIEVAL", "A closed candle cannot be retrieved before its end.")
        if self.available_at is not None and self.available_at < self.end:
            raise ContractError("INTRADAY_PREMATURE_AVAILABILITY", "A closed candle cannot be available before its end.")
        for name in ("open", "high", "low", "close", "volume"):
            value = getattr(self, name)
            if (not isinstance(value, Decimal) or not value.is_finite()
                    or len(value.as_tuple().digits) > 38 or value.as_tuple().exponent < -12
                    or value > Decimal("1E30") or value < 0 or (name != "volume" and value == 0)):
                raise ContractError("INVALID_INTRADAY_NUMBER", "Bounded finite Decimal prices and nonnegative volume are required.", field=name)
        if not (self.low <= self.open <= self.high and self.low <= self.close <= self.high):
            raise ContractError("INVALID_INTRADAY_OHLC", "Prices violate OHLC relationships.")

    @property
    def available_at(self) -> datetime | None:
        return self.provenance.available_at

    @property
    def retrieved_at(self) -> datetime:
        return self.provenance.retrieved_at

    @property
    def series_identity(self) -> tuple[object, ...]:
        return (self.symbol, self.instrument_type, self.exchange, self.currency,
                self.adjustment_policy, self.interval, self.provenance.provider_id)


@dataclass(frozen=True, slots=True)
class IntradaySnapshot:
    """A fresh ordered single-series scope, not permission or data acceptance."""

    candles: tuple[IntradayCandle, ...]
    expected_starts: tuple[datetime, ...]
    horizon: IntradayHorizon
    as_of: datetime
    max_age: timedelta
    schema_version: str = "intraday-snapshot-v1"

    def __post_init__(self) -> None:
        if self.schema_version != "intraday-snapshot-v1" or not isinstance(self.horizon, IntradayHorizon):
            raise ContractError("INTRADAY_VERSION_MISMATCH", "An explicit compatible Intraday snapshot/horizon is required.")
        if (not isinstance(self.candles, (tuple, list)) or not self.candles
                or any(not isinstance(candle, IntradayCandle) for candle in self.candles)):
            raise ContractError("INVALID_INTRADAY_SNAPSHOT", "An explicit nonempty sequence of closed Intraday candles is required.")
        if (not isinstance(self.expected_starts, (tuple, list)) or not self.expected_starts):
            raise ContractError("INVALID_INTRADAY_EXPECTED_SCOPE", "Explicit expected candle starts are required; no calendar is inferred.")
        if type(self.max_age) is not timedelta or self.max_age <= timedelta(0):
            raise ContractError("INVALID_INTRADAY_FRESHNESS", "An explicit positive freshness duration is required.")
        candles = tuple(self.candles)
        starts = tuple(_utc(value, "expected_starts") for value in self.expected_starts)
        as_of = _utc(self.as_of, "as_of")
        if (any(candle.interval is not self.horizon.interval for candle in candles)
                or any(candle.series_identity != candles[0].series_identity for candle in candles)):
            raise ContractError("INTRADAY_SERIES_MISMATCH", "A snapshot must preserve one instrument/provider/interval series and horizon.")
        if any(right - left < self.horizon.interval.duration for left, right in zip(starts, starts[1:])):
            raise ContractError("INVALID_INTRADAY_EXPECTED_SCOPE", "Expected candle starts must be ordered, unique and non-overlapping.")
        if any(right.start < left.end for left, right in zip(candles, candles[1:])):
            raise ContractError("INVALID_INTRADAY_ORDER", "Observed candles must be ordered, unique and non-overlapping.")
        session_bounds = tuple(sorted({(candle.session_start, candle.session_end) for candle in candles}))
        if any(right[0] < left[1] for left, right in zip(session_bounds, session_bounds[1:])):
            raise ContractError("INTRADAY_SESSION_SCOPE_CONFLICT", "Overlapping session scopes must preserve exactly the same supplied start and end.")
        if tuple(candle.start for candle in candles) != starts:
            raise ContractError("INTRADAY_SNAPSHOT_GAP", "Observed candles must match the complete explicitly expected start scope.")
        for candle in candles:
            if candle.available_at is None:
                raise ContractError("INTRADAY_AVAILABILITY_UNKNOWN", "Unknown candle availability blocks a snapshot.")
            if candle.end > as_of or candle.available_at > as_of or candle.retrieved_at > as_of:
                raise ContractError("INTRADAY_AFTER_CUTOFF", "Only closed, available and retrieved observations at the supplied cutoff are eligible.")
        if as_of - candles[-1].end > self.max_age:
            raise ContractError("STALE_INTRADAY_SNAPSHOT", "The newest candle is older than the supplied freshness policy.")
        object.__setattr__(self, "candles", candles)
        object.__setattr__(self, "expected_starts", starts)
        object.__setattr__(self, "as_of", as_of)

    @property
    def freshness(self) -> timedelta:
        return self.as_of - self.candles[-1].end

    @property
    def real_readiness_eligible(self) -> bool:
        return False


def build_intraday_snapshot(candles: Sequence[IntradayCandle], *, expected_starts: Sequence[datetime],
                            horizon: IntradayHorizon, as_of: datetime, max_age: timedelta) -> IntradaySnapshot:
    """Validate the caller's exact scope without filling, sorting or fetching."""
    return IntradaySnapshot(candles, expected_starts, horizon, as_of, max_age)


__all__ = ["CandleInterval", "IntradayHorizon", "IntradayCandle", "IntradaySnapshot", "build_intraday_snapshot"]
