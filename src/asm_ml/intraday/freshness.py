"""Availability and event freshness over supplied closed Intraday observations.

Recent retrieval never refreshes an old event or old availability clock. These
offline facts and digests do not grant provider permission or data acceptance.
"""

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from hashlib import sha256
import json

from asm_ml.core.errors import ContractError
from asm_ml.data.provenance import ProviderProvenance
from .contracts import IntradayCandle


_MAX_AGE = timedelta(days=31)
_FUTURE_CODES = ("FUTURE_EVENT_TIME", "FUTURE_EVENT_END", "FUTURE_RETRIEVAL", "FUTURE_AVAILABILITY")
_STALE_CODES = ("STALE_EVENT", "STALE_AVAILABILITY")


def _invalid(message="Explicit valid Intraday freshness inputs are required."):
    raise ContractError("INVALID_INTRADAY_FRESHNESS", message)


def _utc(value):
    try:
        if type(value) is not datetime or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError
        return value.astimezone(timezone.utc)
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
        _invalid("Freshness clocks must be explicit timezone-aware instants.")


def _microseconds(value):
    return None if value is None else (value.days * 86_400 + value.seconds) * 1_000_000 + value.microseconds


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode("utf-8")).hexdigest()


class FreshnessStatus(str, Enum):
    FRESH = "FRESH"
    STALE = "STALE"
    UNKNOWN = "UNKNOWN"
    FUTURE = "FUTURE"


@dataclass(frozen=True, slots=True)
class FreshnessPolicy:
    max_availability_age: timedelta
    max_event_age: timedelta

    def __post_init__(self):
        if any(type(value) is not timedelta or not timedelta(0) < value <= _MAX_AGE
               for value in (self.max_availability_age, self.max_event_age)):
            _invalid("Both freshness limits must be explicit positive durations of at most 31 days.")

    @property
    def content_digest(self):
        checked = replace(self)
        return _digest({"schema_version": "intraday-freshness-policy-v1",
                        "max_availability_age_us": _microseconds(checked.max_availability_age),
                        "max_event_age_us": _microseconds(checked.max_event_age)})


def _future_codes(event_time, event_end, retrieved_at, available_at, cutoff):
    return tuple(code for code, instant in zip(
        _FUTURE_CODES, (event_time, event_end, retrieved_at, available_at))
        if instant is not None and instant > cutoff)


@dataclass(frozen=True, slots=True)
class IntradayFreshness:
    status: FreshnessStatus
    reason_codes: tuple[str, ...]
    event_time: datetime
    event_end: datetime
    retrieved_at: datetime
    available_at: datetime | None
    cutoff: datetime
    event_age: timedelta
    availability_age: timedelta | None
    retrieval_age: timedelta
    content_digest: str = field(init=False)

    def __post_init__(self):
        if type(self.status) is not FreshnessStatus or type(self.reason_codes) not in (tuple, list):
            _invalid()
        codes = tuple(self.reason_codes)
        if any(type(code) is not str for code in codes) or len(set(codes)) != len(codes):
            _invalid()
        for name in ("event_time", "event_end", "retrieved_at", "cutoff"):
            object.__setattr__(self, name, _utc(getattr(self, name)))
        if self.available_at is not None:
            object.__setattr__(self, "available_at", _utc(self.available_at))
        if (not self.event_time < self.event_end or self.retrieved_at < self.event_end
                or self.available_at is not None and self.available_at < self.event_end
                or type(self.event_age) is not timedelta or type(self.retrieval_age) is not timedelta
                or self.event_age != self.cutoff - self.event_end
                or self.retrieval_age != self.cutoff - self.retrieved_at
                or (self.available_at is None) != (self.availability_age is None)
                or self.available_at is not None and (type(self.availability_age) is not timedelta
                    or self.availability_age != self.cutoff - self.available_at)):
            _invalid("Freshness ages must retain their exact separate clock differences.")
        future = _future_codes(self.event_time, self.event_end, self.retrieved_at, self.available_at, self.cutoff)
        if future:
            valid = self.status is FreshnessStatus.FUTURE and codes == future
        elif self.available_at is None:
            valid = self.status is FreshnessStatus.UNKNOWN and codes == ("AVAILABILITY_UNKNOWN",)
        elif self.status is FreshnessStatus.FRESH:
            valid = not codes
        else:
            valid = (self.status is FreshnessStatus.STALE and bool(codes)
                     and codes == tuple(code for code in _STALE_CODES if code in codes))
        if not valid:
            _invalid("Freshness status and reason codes must agree with supplied clocks.")
        object.__setattr__(self, "reason_codes", codes)
        object.__setattr__(self, "content_digest", _digest({
            "schema_version": "intraday-freshness-v1", "status": self.status.value,
            "reason_codes": codes, "event_time": self.event_time.isoformat(),
            "event_end": self.event_end.isoformat(), "retrieved_at": self.retrieved_at.isoformat(),
            "available_at": None if self.available_at is None else self.available_at.isoformat(),
            "cutoff": self.cutoff.isoformat(), "event_age_us": _microseconds(self.event_age),
            "availability_age_us": _microseconds(self.availability_age),
            "retrieval_age_us": _microseconds(self.retrieval_age),
        }))

    @property
    def real_readiness_eligible(self):
        return False


def _checked_candle(candle):
    try:
        if type(candle) is not IntradayCandle or type(candle.provenance) is not ProviderProvenance:
            _invalid("A supported closed candle and exact provider provenance contract are required.")
        if any(type(getattr(candle, name)) is not Decimal for name in ("open", "high", "low", "close", "volume")):
            _invalid()
        return replace(candle, provenance=replace(candle.provenance))
    except ContractError:
        raise ContractError("INVALID_INTRADAY_FRESHNESS", "The retained candle or provenance no longer satisfies its contract.") from None
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
        _invalid("The retained candle or provenance is malformed.")


def evaluate_freshness(candle: IntradayCandle, *, cutoff: datetime, policy: FreshnessPolicy) -> IntradayFreshness:
    """Evaluate caller policy without reading clocks, data files or providers."""
    if type(policy) is not FreshnessPolicy:
        _invalid("An explicit supported freshness policy is required.")
    try:
        policy = replace(policy)
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
        _invalid("The retained freshness policy is malformed.")
    candle, cutoff = _checked_candle(candle), _utc(cutoff)
    event_time, event_end = candle.start, candle.end
    retrieved_at = _utc(candle.retrieved_at)
    available_at = None if candle.available_at is None else _utc(candle.available_at)
    event_age, retrieval_age = cutoff - event_end, cutoff - retrieved_at
    availability_age = None if available_at is None else cutoff - available_at
    reasons = _future_codes(event_time, event_end, retrieved_at, available_at, cutoff)
    if reasons:
        status = FreshnessStatus.FUTURE
    elif available_at is None:
        status, reasons = FreshnessStatus.UNKNOWN, ("AVAILABILITY_UNKNOWN",)
    else:
        reasons = tuple(code for code, age, limit in (
            ("STALE_EVENT", event_age, policy.max_event_age),
            ("STALE_AVAILABILITY", availability_age, policy.max_availability_age)) if age > limit)
        status = FreshnessStatus.STALE if reasons else FreshnessStatus.FRESH
    return IntradayFreshness(status, reasons, event_time, event_end, retrieved_at, available_at,
                             cutoff, event_age, availability_age, retrieval_age)


__all__ = ["FreshnessPolicy", "FreshnessStatus", "IntradayFreshness", "evaluate_freshness"]
