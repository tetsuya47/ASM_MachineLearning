"""Daily provider interfaces and provider-specific adapters."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import RawMarketRecord, SCHEMA_VERSION
from asm_ml.data.provenance import ProviderProvenance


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


__all__ = ["ProviderStatus", "DailyMarketRequest", "ProviderBatch", "MarketDataProvider"]

# Concrete application providers are obtained through the authorization gate.
from asm_ml.data.providers.vn_market_data_adapter import create_vn_market_data_provider

__all__.append("create_vn_market_data_provider")
