"""Normalization and validation for DNSE daily OHLCV records.

Never fabricates missing values, never imputes prices or volumes, and rejects
synthetic or unapproved sources. Invalid and duplicate rows are quarantined
with explicit reason codes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
import re
from typing import Any

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.ingestion.models import (
    ALLOWED_REAL_SOURCES,
    FORBIDDEN_SYNTHETIC_MARKERS,
    IngestedOHLCVRecord,
    NormalizationResult,
    QuarantinedIngestionRecord,
)


_PRICE_FIELDS = ("open", "high", "low", "close")
_SYMBOL_PATTERN = re.compile(r"^[A-Z][A-Z0-9]{0,19}$")


def _json_safe(value: object) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if type(value) is date:
        return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _normalize_symbol(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().upper()
    if not cleaned or _SYMBOL_PATTERN.fullmatch(cleaned) is None:
        return None
    return cleaned


def _normalize_date(value: object) -> date | None:
    if type(value) is date:
        return value
    if isinstance(value, datetime):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = date.fromisoformat(text)
        except ValueError:
            return None
        return parsed if parsed.isoformat() == text else None
    return None


def _normalize_decimal(value: object) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    if not isinstance(value, (int, float, str, Decimal)):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError, OverflowError):
        return None
    return number if number.is_finite() else None


def _normalize_fetched_at(value: object) -> datetime | None:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            return None
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed.astimezone(timezone.utc)
    return None


def _is_synthetic_marker(value: str | None) -> bool:
    if not value:
        return False
    lowered = value.strip().lower()
    return any(marker in lowered for marker in FORBIDDEN_SYNTHETIC_MARKERS)


def normalize_records(
    raw_records: Iterable[RawMarketRecord],
    *,
    allowed_symbols: frozenset[str] | None = None,
    existing_keys: frozenset[tuple[str, date]] = frozenset(),
    as_of_market_date: date | None = None,
) -> NormalizationResult:
    """Validate and normalize RawMarketRecord objects into IngestedOHLCVRecord.

    - Preserves API-provided OHLCV decimals without scaling or fabrication.
    - Quarantines rows with NULL/missing fields, non-positive prices, invalid
      OHLC relationships, negative volume, unapproved/synthetic sources, or
      duplicate (symbol, trading_date) keys.
    - Sorts valid records canonically by (symbol, trading_date).
    """
    valid: list[IngestedOHLCVRecord] = []
    quarantined: list[QuarantinedIngestionRecord] = []
    seen_keys: set[tuple[str, date]] = set(existing_keys)
    duplicate_count = 0
    invalid_count = 0

    for record in raw_records:
        if not isinstance(record, RawMarketRecord):
            raise TypeError("normalize_records expects RawMarketRecord instances")

        fields = record.fields
        provenance = record.provenance
        reasons: list[str] = []

        source = provenance.provider_id.strip().lower() if isinstance(provenance.provider_id, str) else None
        if source not in ALLOWED_REAL_SOURCES:
            reasons.append("UNAPPROVED_SOURCE")
        if (
            _is_synthetic_marker(source)
            or _is_synthetic_marker(provenance.provider_name)
            or _is_synthetic_marker(provenance.source_record_id)
            or _is_synthetic_marker(record.record_id)
            or fields.get("is_synthetic") is True
            or str(fields.get("data_origin", "")).strip().lower() in FORBIDDEN_SYNTHETIC_MARKERS
        ):
            reasons.append("SYNTHETIC_DATA_REJECTED")

        raw_symbol = fields.get("symbol", fields.get("ticker"))
        symbol = _normalize_symbol(raw_symbol)
        if symbol is None:
            reasons.append("MISSING_OR_INVALID_SYMBOL")
        elif allowed_symbols is not None and symbol not in allowed_symbols:
            reasons.append("SYMBOL_NOT_ALLOWED")

        raw_date = fields.get("trading_date")
        trading_date = _normalize_date(raw_date)
        if trading_date is None:
            reasons.append("MISSING_OR_INVALID_TRADING_DATE")
        elif as_of_market_date is not None and trading_date > as_of_market_date:
            reasons.append("FUTURE_TRADING_DATE")

        fetched_at = _normalize_fetched_at(provenance.retrieved_at)
        if fetched_at is None:
            reasons.append("INVALID_FETCHED_AT")

        parsed_numbers: dict[str, Decimal] = {}
        for name in (*_PRICE_FIELDS, "volume"):
            raw_val = fields.get(name)
            if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
                reasons.append(f"NULL_OR_MISSING_{name.upper()}")
                continue
            parsed_val = _normalize_decimal(raw_val)
            if parsed_val is None:
                reasons.append(f"INVALID_NUMERIC_{name.upper()}")
                continue
            if name == "volume":
                if parsed_val < 0:
                    reasons.append("NEGATIVE_VOLUME")
                    continue
            elif parsed_val <= 0:
                reasons.append(f"NON_POSITIVE_{name.upper()}")
                continue
            parsed_numbers[name] = parsed_val

        if all(name in parsed_numbers for name in _PRICE_FIELDS):
            o, h, l, c = (
                parsed_numbers["open"],
                parsed_numbers["high"],
                parsed_numbers["low"],
                parsed_numbers["close"],
            )
            if not (l <= o <= h and l <= c <= h and l <= h):
                reasons.append("INVALID_OHLC_RELATIONSHIP")

        if reasons:
            invalid_count += 1
            quarantined.append(
                QuarantinedIngestionRecord(
                    record_id=record.record_id,
                    symbol=symbol or (str(raw_symbol) if raw_symbol is not None else None),
                    trading_date=trading_date.isoformat() if trading_date else (
                        str(raw_date) if raw_date is not None else None
                    ),
                    reason_codes=tuple(dict.fromkeys(reasons)),
                    raw_fields=_json_safe(fields),
                    source=source,
                    fetched_at=fetched_at.isoformat() if fetched_at else None,
                )
            )
            continue

        assert symbol is not None
        assert trading_date is not None
        assert fetched_at is not None
        assert source is not None

        key = (symbol, trading_date)
        if key in seen_keys:
            duplicate_count += 1
            quarantined.append(
                QuarantinedIngestionRecord(
                    record_id=record.record_id,
                    symbol=symbol,
                    trading_date=trading_date.isoformat(),
                    reason_codes=("DUPLICATE_SYMBOL_TRADING_DATE",),
                    raw_fields=_json_safe(fields),
                    source=source,
                    fetched_at=fetched_at.isoformat(),
                )
            )
            continue

        try:
            normalized = IngestedOHLCVRecord(
                symbol=symbol,
                trading_date=trading_date,
                open=parsed_numbers["open"],
                high=parsed_numbers["high"],
                low=parsed_numbers["low"],
                close=parsed_numbers["close"],
                volume=parsed_numbers["volume"],
                source=source,
                fetched_at=fetched_at,
                source_record_id=provenance.source_record_id,
            )
        except ContractError as exc:
            invalid_count += 1
            quarantined.append(
                QuarantinedIngestionRecord(
                    record_id=record.record_id,
                    symbol=symbol,
                    trading_date=trading_date.isoformat(),
                    reason_codes=(exc.code,),
                    raw_fields=_json_safe(fields),
                    source=source,
                    fetched_at=fetched_at.isoformat(),
                )
            )
            continue

        seen_keys.add(key)
        valid.append(normalized)

    valid.sort(key=lambda item: (item.symbol, item.trading_date))
    return NormalizationResult(
        valid_records=tuple(valid),
        quarantined_records=tuple(quarantined),
        duplicate_count=duplicate_count,
        invalid_count=invalid_count,
    )


__all__ = ["normalize_records"]
