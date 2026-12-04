"""Daily provider contracts, independent of concrete adapters."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from math import isfinite

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import RawMarketRecord, SCHEMA_VERSION
from asm_ml.data.provenance import ProviderProvenance


def _finite_number(value: object) -> bool:
    """Accept plain int/float values without leaking conversion failures.

    math.isfinite converts integers to floats internally, so an otherwise valid
    Python integer may overflow that conversion. Keep accepted values unchanged;
    this predicate neither rounds nor coerces the public contract fields.
    """
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except (OverflowError, ValueError, TypeError):
        return False


class ProviderStatus(str, Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    UNVERIFIED = "unverified"
    BLOCKED = "blocked"


@dataclass(frozen=True, slots=True)
class DailyMarketRequest:
    """Explicit finite date range, universe subset and maximum output size."""

    tickers: tuple[str, ...]
    start_date: date
    end_date: date
    max_records: int = 10_000

    def __post_init__(self) -> None:
        if not isinstance(self.tickers, (tuple, list)) or not self.tickers:
            raise ContractError("INVALID_REQUEST", "An explicit ticker subset is required.", field="tickers")
        tickers = tuple(self.tickers)
        if len(tickers) > 100 or any(not isinstance(ticker, str) or not ticker.strip() for ticker in tickers):
            raise ContractError("INVALID_REQUEST", "Ticker request exceeds bounds or has invalid entries.", field="tickers")
        if len(set(tickers)) != len(tickers):
            raise ContractError("INVALID_REQUEST", "Requested tickers must be unique.", field="tickers")
        for name in ("start_date", "end_date"):
            value = getattr(self, name)
            if not isinstance(value, date) or isinstance(value, datetime):
                raise ContractError("INVALID_REQUEST", "Explicit daily dates are required.", field=name)
        if self.start_date > self.end_date:
            raise ContractError("INVALID_REQUEST", "Start date must not follow end date.")
        if type(self.max_records) is not int or not 1 <= self.max_records <= 100_000:
            raise ContractError("INVALID_REQUEST", "Maximum records must be between 1 and 100000.", field="max_records")
        object.__setattr__(self, "tickers", tickers)


@dataclass(frozen=True, slots=True, kw_only=True)
class RetrievalLimits:
    """Explicit operation policy; none of these values is a provider default.

    A source must enforce the supplied per-call timeout/byte boundary itself.
    The controlled workflow detects violations but cannot cancel arbitrary code.
    """

    request_timeout_seconds: float
    total_duration_seconds: float
    max_response_bytes: int
    max_records: int
    max_pages: int
    max_requests: int
    max_retries: int
    retry_delay_seconds: float
    max_retry_delay_seconds: float
    minimum_interval_seconds: float

    def __post_init__(self) -> None:
        for name in ("max_response_bytes", "max_records", "max_pages", "max_requests", "max_retries"):
            value = getattr(self, name)
            minimum = 0 if name == "max_retries" else 1
            if type(value) is not int or not _finite_number(value) or value < minimum:
                raise ContractError("INVALID_RETRIEVAL_LIMIT", "An explicit integer retrieval limit is required.", field=name)
        for name in ("request_timeout_seconds", "total_duration_seconds", "retry_delay_seconds",
                     "max_retry_delay_seconds", "minimum_interval_seconds"):
            value = getattr(self, name)
            if not _finite_number(value) or value < 0:
                raise ContractError("INVALID_RETRIEVAL_LIMIT", "A finite non-negative retrieval duration is required.", field=name)
            if name in {"request_timeout_seconds", "total_duration_seconds"} and value == 0:
                raise ContractError("INVALID_RETRIEVAL_LIMIT", "A positive retrieval duration is required.", field=name)
        if self.retry_delay_seconds > self.max_retry_delay_seconds:
            raise ContractError(
                "INVALID_RETRIEVAL_LIMIT",
                "Retry delay exceeds the explicit retry-delay budget.",
                field="retry_delay_seconds",
            )


@dataclass(frozen=True, slots=True)
class DailyRequestScope:
    """Caller-supplied finite scope, separate from actual provider permission."""

    tickers: tuple[str, ...]
    start_date: date
    end_date: date

    def __post_init__(self) -> None:
        request = DailyMarketRequest(self.tickers, self.start_date, self.end_date, 1)
        if any(symbol != symbol.strip() or symbol != symbol.upper() for symbol in request.tickers):
            raise ContractError("INVALID_REQUEST_SCOPE", "Scope symbols must be canonical uppercase values.")
        object.__setattr__(self, "tickers", request.tickers)


@dataclass(frozen=True, slots=True)
class DailySourcePage:
    """Typed page from a controlled source, not proof of upstream completeness.

    Non-success statuses may carry retry metadata but never successful rows.
    Completion and cursor consistency are checked by the workflow.
    """

    records: tuple[RawMarketRecord, ...]
    response_bytes: int
    next_cursor: date | None
    complete: bool
    partial: bool
    status_code: int
    retry_after_seconds: float | None

    def __post_init__(self) -> None:
        records = tuple(self.records)
        if any(not isinstance(record, RawMarketRecord) for record in records):
            raise ContractError("INVALID_SOURCE_PAGE", "Controlled source pages require typed raw records.")
        if (type(self.response_bytes) is not int
                or not _finite_number(self.response_bytes) or self.response_bytes < 0):
            raise ContractError("INVALID_SOURCE_PAGE", "Page byte count must be a non-negative integer.", field="response_bytes")
        if self.next_cursor is not None and type(self.next_cursor) is not date:
            raise ContractError("INVALID_SOURCE_PAGE", "Page cursor must be an explicit date or null.")
        if type(self.complete) is not bool or type(self.partial) is not bool:
            raise ContractError("INVALID_SOURCE_PAGE", "Page completion and partial status must be explicit.")
        if type(self.status_code) is not int or not 100 <= self.status_code <= 599:
            raise ContractError("INVALID_SOURCE_PAGE", "Page status must be an explicit response status.")
        delay = self.retry_after_seconds
        if delay is not None and (not _finite_number(delay) or delay < 0):
            raise ContractError("INVALID_SOURCE_PAGE", "Retry delay must be finite and non-negative.", field="retry_after_seconds")
        if not 200 <= self.status_code < 300 and records:
            raise ContractError("INVALID_SOURCE_PAGE", "Unsuccessful pages cannot carry successful records.")
        object.__setattr__(self, "records", records)


@dataclass(frozen=True, slots=True)
class ProviderBatch:
    """Explicit status plus records carrying individual provenance.

    AVAILABLE with zero rows is distinct from UNAVAILABLE/BLOCKED/UNVERIFIED.
    A future adapter must honor request bounds before constructing a batch.
    """

    provider_id: str
    status: ProviderStatus
    records: tuple[RawMarketRecord, ...] = ()
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.provider_id, str) or not self.provider_id.strip():
            raise ContractError("INVALID_PROVENANCE", "Provider identifier is required.")
        if not isinstance(self.status, ProviderStatus):
            raise ContractError("INVALID_PROVIDER_STATUS", "An explicit provider status is required.")
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError("UNSUPPORTED_SCHEMA_VERSION", "Unsupported provider batch schema version.")
        records = tuple(self.records)
        if not all(isinstance(record, RawMarketRecord) for record in records):
            raise ContractError("INVALID_PROVIDER_RECORD", "Provider must return typed raw records.")
        if self.status is not ProviderStatus.AVAILABLE and records:
            raise ContractError("INVALID_PROVIDER_BATCH", "Unavailable provider statuses cannot carry successful records.")
        if any(record.provenance.provider_id != self.provider_id for record in records):
            raise ContractError("PROVIDER_MISMATCH", "Record provenance must match its provider batch.")
        object.__setattr__(self, "records", records)

    @property
    def provenance(self) -> tuple[ProviderProvenance, ...]:
        return tuple(record.provenance for record in self.records)


class MarketDataProvider(ABC):
    """Contract for future permission-checked daily adapters, never a crawler.

    fetch_daily must honor DailyMarketRequest bounds and return ProviderBatch
    or raise an explicit ProviderError. This foundation supplies no adapter.
    """

    @property
    @abstractmethod
    def provider_id(self) -> str:
        """Stable identity matching each returned record's provenance."""

    @property
    @abstractmethod
    def status(self) -> ProviderStatus:
        """Declared availability; not evidence that market data is fresh."""

    @abstractmethod
    def fetch_daily(self, request: DailyMarketRequest) -> ProviderBatch:
        """Return bounded daily records or raise an explicit provider error."""


__all__ = ["ProviderStatus", "DailyMarketRequest", "DailyRequestScope", "RetrievalLimits",
           "DailySourcePage", "ProviderBatch", "MarketDataProvider"]

# Preserve the established public type identity used by canonical evidence and
# old import references. Definitions live in this dependency leaf; the facade
# still exports these exact objects, without a reverse import from this module.
for _name in __all__:
    globals()[_name].__module__ = "asm_ml.data.providers"
