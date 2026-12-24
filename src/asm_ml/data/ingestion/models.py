"""Data contracts for real DNSE daily OHLCV ingestion and reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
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
CANONICAL_CSV_COLUMNS = (
    "symbol",
    "trading_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "source",
    "fetched_at",
)


def _ensure_utc(value: datetime, field_name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ContractError(
            "INVALID_TIMESTAMP",
            f"{field_name} must be a timezone-aware datetime.",
            field=field_name,
        )
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class IngestedOHLCVRecord:
    """Normalized daily OHLCV record with only API-verified fields and provenance."""

    symbol: str
    trading_date: date
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    source: str
    fetched_at: datetime
    source_record_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or re.fullmatch(r"[A-Z][A-Z0-9]{0,19}", self.symbol) is None:
            raise ContractError("INVALID_SYMBOL", "symbol must be a canonical uppercase ticker.", field="symbol")
        if type(self.trading_date) is not date:
            raise ContractError("INVALID_DATE", "trading_date must be a calendar date.", field="trading_date")
        for name in ("open", "high", "low", "close", "volume"):
            value = getattr(self, name)
            if not isinstance(value, Decimal) or not value.is_finite():
                raise ContractError("INVALID_NUMBER", f"{name} must be a finite Decimal.", field=name)
            if name == "volume":
                if value < 0:
                    raise ContractError("NEGATIVE_VOLUME", "volume must be non-negative.", field=name)
            elif value <= 0:
                raise ContractError("NON_POSITIVE_PRICE", f"{name} must be strictly positive.", field=name)
        if not (self.low <= self.open <= self.high and self.low <= self.close <= self.high):
            raise ContractError("INVALID_OHLC", "OHLC prices violate low <= open/close <= high.")
        if not isinstance(self.source, str) or self.source not in ALLOWED_REAL_SOURCES:
            raise ContractError(
                "UNAPPROVED_DATA_SOURCE",
                "Only verified real market data sources are permitted in ingestion.",
                field="source",
            )
        if not isinstance(self.source_record_id, str) or not self.source_record_id.strip():
            raise ContractError("INVALID_SOURCE_RECORD_ID", "source_record_id is required.", field="source_record_id")
        if any(marker in self.source_record_id.lower() for marker in FORBIDDEN_SYNTHETIC_MARKERS):
            raise ContractError(
                "SYNTHETIC_DATA_FORBIDDEN",
                "Synthetic or mock records cannot be accepted as real market data.",
                field="source_record_id",
            )
        object.__setattr__(self, "fetched_at", _ensure_utc(self.fetched_at, "fetched_at"))

    def to_csv_row(self) -> dict[str, str]:
        return {
            "symbol": self.symbol,
            "trading_date": self.trading_date.isoformat(),
            "open": str(self.open),
            "high": str(self.high),
            "low": str(self.low),
            "close": str(self.close),
            "volume": str(self.volume),
            "source": self.source,
            "fetched_at": self.fetched_at.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class QuarantinedIngestionRecord:
    """An invalid or duplicate raw record retained without mutation or fabrication."""

    record_id: str | None
    symbol: str | None
    trading_date: str | None
    reason_codes: tuple[str, ...]
    raw_fields: dict[str, Any]
    source: str | None = None
    fetched_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "symbol": self.symbol,
            "trading_date": self.trading_date,
            "reason_codes": list(self.reason_codes),
            "source": self.source,
            "fetched_at": self.fetched_at,
            "raw_fields": self.raw_fields,
        }


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    """Output of normalizing a batch of raw records."""

    valid_records: tuple[IngestedOHLCVRecord, ...]
    quarantined_records: tuple[QuarantinedIngestionRecord, ...]
    duplicate_count: int
    invalid_count: int


@dataclass(frozen=True, slots=True)
class SymbolIngestionSummary:
    """Per-symbol operational and stored-data outcome."""

    symbol: str
    status: str
    fetched_records: int
    valid_records: int
    inserted_records: int
    duplicate_records: int
    invalid_records: int
    stored_records: int
    first_date: date | None
    last_date: date | None
    requested_start: date | None
    requested_end: date | None
    requests_succeeded: int
    requests_failed: int
    error_code: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "status": self.status,
            "fetched_records": self.fetched_records,
            "valid_records": self.valid_records,
            "inserted_records": self.inserted_records,
            "duplicate_records": self.duplicate_records,
            "invalid_records": self.invalid_records,
            "stored_records": self.stored_records,
            "first_date": self.first_date.isoformat() if self.first_date else None,
            "last_date": self.last_date.isoformat() if self.last_date else None,
            "requested_start": self.requested_start.isoformat() if self.requested_start else None,
            "requested_end": self.requested_end.isoformat() if self.requested_end else None,
            "requests_succeeded": self.requests_succeeded,
            "requests_failed": self.requests_failed,
            "error_code": self.error_code,
            "error_message": self.error_message,
        }


@dataclass(frozen=True, slots=True)
class IngestionReport:
    """Complete verifiable report for a DNSE ingestion run."""

    run_id: str
    mode: str
    source: str
    started_at: datetime
    finished_at: datetime
    target_start_date: date
    target_end_date: date
    symbols: tuple[SymbolIngestionSummary, ...]
    total_stored_records: int
    total_fetched_records: int
    total_inserted_records: int
    total_duplicate_records: int
    total_invalid_records: int
    requests_succeeded: int
    requests_failed: int
    failed_symbols: tuple[str, ...]
    missing_symbols: tuple[str, ...]
    overall_first_date: date | None
    overall_last_date: date | None
    storage_dir: str
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "mode": self.mode,
            "source": self.source,
            "started_at": self.started_at.astimezone(timezone.utc).isoformat(),
            "finished_at": self.finished_at.astimezone(timezone.utc).isoformat(),
            "target_start_date": self.target_start_date.isoformat(),
            "target_end_date": self.target_end_date.isoformat(),
            "total_stored_records": self.total_stored_records,
            "total_fetched_records": self.total_fetched_records,
            "total_inserted_records": self.total_inserted_records,
            "total_duplicate_records": self.total_duplicate_records,
            "total_invalid_records": self.total_invalid_records,
            "requests_succeeded": self.requests_succeeded,
            "requests_failed": self.requests_failed,
            "failed_symbols": list(self.failed_symbols),
            "missing_symbols": list(self.missing_symbols),
            "overall_first_date": self.overall_first_date.isoformat() if self.overall_first_date else None,
            "overall_last_date": self.overall_last_date.isoformat() if self.overall_last_date else None,
            "storage_dir": self.storage_dir,
            "notes": list(self.notes),
            "symbols": [item.to_dict() for item in self.symbols],
        }

    def to_markdown(self) -> str:
        lines = [
            "# DNSE Real Stock Market Data Ingestion Report",
            "",
            f"- **Run ID:** `{self.run_id}`",
            f"- **Source:** `{self.source}`",
            f"- **Mode:** `{self.mode}`",
            f"- **Target Window:** `{self.target_start_date.isoformat()}` -> `{self.target_end_date.isoformat()}`",
            f"- **Last Updated (UTC):** `{self.finished_at.astimezone(timezone.utc).isoformat()}`",
            "",
            "| Symbol | Records | First Date | Last Date | Status |",
            "|---|---:|---|---|---|",
        ]
        for item in self.symbols:
            first_text = item.first_date.isoformat() if item.first_date else "N/A"
            last_text = item.last_date.isoformat() if item.last_date else "N/A"
            lines.append(
                f"| {item.symbol} | {item.stored_records} | {first_text} | {last_text} | {item.status} |"
            )

        span = (
            f"{self.overall_first_date.isoformat()} -> {self.overall_last_date.isoformat()}"
            if self.overall_first_date and self.overall_last_date
            else "N/A"
        )
        lines.extend([
            "",
            "## Summary",
            "",
            f"- **Total actual stored records:** {self.total_stored_records}",
            f"- **Records fetched in this run:** {self.total_fetched_records}",
            f"- **New records inserted in this run:** {self.total_inserted_records}",
            f"- **Data date range:** {span}",
            f"- **Duplicate records detected:** {self.total_duplicate_records}",
            f"- **Invalid records quarantined:** {self.total_invalid_records}",
            f"- **HTTP requests succeeded / failed:** {self.requests_succeeded} / {self.requests_failed}",
            f"- **Data source:** `{self.source}`",
            f"- **Latest update timestamp (UTC):** `{self.finished_at.astimezone(timezone.utc).isoformat()}`",
            f"- **Symbols missing data:** {', '.join(self.missing_symbols) if self.missing_symbols else 'None'}",
            f"- **Failed symbols:** {', '.join(self.failed_symbols) if self.failed_symbols else 'None'}",
        ])
        if self.notes:
            lines.extend(["", "## Notes", ""])
            for note in self.notes:
                lines.append(f"- {note}")
        return "\n".join(lines) + "\n"


__all__ = [
    "ALLOWED_REAL_SOURCES",
    "FORBIDDEN_SYNTHETIC_MARKERS",
    "CANONICAL_CSV_COLUMNS",
    "IngestedOHLCVRecord",
    "QuarantinedIngestionRecord",
    "NormalizationResult",
    "SymbolIngestionSummary",
    "IngestionReport",
]
