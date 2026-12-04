"""Exact-date, as-of market context over caller-supplied synthetic calendars.

No calendar is discovered and no absent index is filled from an earlier date.
Non-READY dependencies retain evidence but contribute None, never numeric zero.
"""

from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from asm_ml.core.errors import ContractError
from asm_ml.data.lineage import RecordLineage
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.validation.strict_daily import _APPROVED_INDICES


class ContextStatus(str, Enum):
    READY = "READY"
    UNKNOWN_CALENDAR = "UNKNOWN_CALENDAR"
    NOT_SCHEDULED = "NOT_SCHEDULED"
    MISSING = "MISSING"
    UNKNOWN_AVAILABILITY = "UNKNOWN_AVAILABILITY"
    LATE_AVAILABILITY = "LATE_AVAILABILITY"
    LATE_RETRIEVAL = "LATE_RETRIEVAL"
    UNDEFINED_FEATURE = "UNDEFINED_FEATURE"


@dataclass(frozen=True, slots=True)
class MarketContextConfig:
    feature_names: tuple[str, ...] = ("return_1",)
    missing_policy: str = "retain"
    schema_version: str = "market-context-v1"

    def __post_init__(self):
        if (self.schema_version != "market-context-v1" or self.missing_policy not in ("retain", "error")
                or not isinstance(self.feature_names, (tuple, list)) or not self.feature_names
                or len(self.feature_names) > 128
                or any(not isinstance(name, str) or not name or len(name) > 128 for name in self.feature_names)
                or len(set(self.feature_names)) != len(self.feature_names)):
            raise ContractError("INVALID_CONTEXT_CONFIG", "Explicit unique context feature names and retain/error policy are required.")
        object.__setattr__(self, "feature_names", tuple(self.feature_names))


def utc_cutoff(value, session):
    try:
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError
        cutoff = value.astimezone(timezone.utc)
        if cutoff.astimezone(ZoneInfo("Asia/Ho_Chi_Minh")).date() != session:
            raise ValueError
    except (ValueError, TypeError, OverflowError, ZoneInfoNotFoundError):
        raise ContractError("INVALID_CONTEXT_CUTOFF", "An aware cutoff on the stock's explicit Vietnam trading date is required.") from None
    return cutoff


@dataclass(frozen=True, slots=True)
class ContextDependency:
    symbol: str
    trading_date: date
    status: ContextStatus
    feature_names: tuple[str, ...]
    values: tuple[float | None, ...]
    source_sessions: tuple[date, ...] = ()
    source_record_ids: tuple[str, ...] = ()
    source_provenance: tuple[ProviderProvenance, ...] = ()
    source_lineages: tuple[RecordLineage | None, ...] = ()

    def __post_init__(self):
        from math import isfinite

        if (self.symbol not in _APPROVED_INDICES or type(self.trading_date) is not date
                or not isinstance(self.status, ContextStatus)
                or not isinstance(self.feature_names, (tuple, list)) or not self.feature_names
                or len(self.feature_names) > 128
                or any(not isinstance(name, str) or not name or len(name) > 128 for name in self.feature_names)
                or len(set(self.feature_names)) != len(self.feature_names)
                or not isinstance(self.values, (tuple, list)) or len(self.values) != len(self.feature_names)
                or any(value is not None and (type(value) is not float or not isfinite(value)) for value in self.values)):
            raise ContractError("INVALID_CONTEXT_DEPENDENCY", "A typed index status and aligned finite context values are required.")
        for name in ("feature_names", "values", "source_sessions", "source_record_ids", "source_provenance", "source_lineages"):
            value = getattr(self, name)
            if not isinstance(value, (tuple, list)):
                raise ContractError("INVALID_CONTEXT_DEPENDENCY", "Context lineage sequences must be explicit.")
            object.__setattr__(self, name, tuple(value))
        count = len(self.source_sessions)
        if (any(type(day) is not date for day in self.source_sessions)
                or any(left >= right for left, right in zip(self.source_sessions, self.source_sessions[1:]))
                or count and self.source_sessions[-1] != self.trading_date
                or any(len(getattr(self, name)) != count for name in ("source_record_ids", "source_provenance", "source_lineages"))
                or any(not isinstance(item, ProviderProvenance) for item in self.source_provenance)
                or len({item.provider_id for item in self.source_provenance}) > 1
                or self.source_record_ids != tuple(item.source_record_id for item in self.source_provenance)
                or any(item is not None and not isinstance(item, RecordLineage) for item in self.source_lineages)):
            raise ContractError("INVALID_CONTEXT_LINEAGE", "An exact-date ordered source prefix and matching provenance are required.")
        for lineage, day, source in zip(self.source_lineages, self.source_sessions, self.source_provenance):
            if lineage is not None and (lineage.identity.symbol != self.symbol
                    or lineage.trading_date != day or lineage.provenance != source):
                raise ContractError("INVALID_CONTEXT_LINEAGE", "Index lineage must match its exact source key and provenance.")
        if self.status is ContextStatus.READY:
            if not count or any(value is None for value in self.values) or self.available_at is None:
                raise ContractError("INVALID_CONTEXT_DEPENDENCY", "READY context requires known clocks and observed finite values.")
        elif any(value is not None for value in self.values):
            raise ContractError("INVALID_CONTEXT_DEPENDENCY", "Unavailable context must retain explicit None values.")

    @property
    def available_at(self):
        return (max(item.available_at for item in self.source_provenance).astimezone(timezone.utc)
                if self.source_provenance and all(item.available_at is not None for item in self.source_provenance) else None)

    @property
    def latest_retrieved_at(self):
        instant = max((item.retrieved_at for item in self.source_provenance), default=None)
        return instant.astimezone(timezone.utc) if instant is not None else None


def context_dependencies(panel, feature_rows, config, cutoff, session):
    """Select all six same-date index prefixes without temporal fallback."""
    dependencies = []
    for symbol in _APPROVED_INDICES:
        row = feature_rows.get((symbol, session))
        if symbol not in panel.sessions:
            status = ContextStatus.UNKNOWN_CALENDAR
        elif session not in panel.sessions[symbol]:
            status = ContextStatus.NOT_SCHEDULED
        elif row is None:
            status = ContextStatus.MISSING
        elif row.available_at is None:
            status = ContextStatus.UNKNOWN_AVAILABILITY
        elif row.available_at > cutoff:
            status = ContextStatus.LATE_AVAILABILITY
        elif row.latest_retrieved_at > cutoff:
            status = ContextStatus.LATE_RETRIEVAL
        else:
            status = ContextStatus.READY
        values = tuple(row.values[index] for index in config["positions"]) if status is ContextStatus.READY else ()
        if status is ContextStatus.READY and any(value is None for value in values):
            status = ContextStatus.UNDEFINED_FEATURE
        if status is not ContextStatus.READY:
            values = (None,) * len(config["names"])
            if config["policy"] == "error":
                raise ContractError("MARKET_CONTEXT_UNAVAILABLE", "An index dependency is unavailable under the explicit context policy.", field=symbol)
        dependencies.append(ContextDependency(
            symbol, session, status, config["names"], values,
            row.source_sessions if row else (), row.source_record_ids if row else (),
            row.source_provenance if row else (), row.source_lineages if row else (),
        ))
    return tuple(dependencies)


__all__ = ["MarketContextConfig", "ContextStatus", "ContextDependency"]
