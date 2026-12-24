"""Explicit raw-to-closed-candle normalization without repair or imputation.

Symbols may be trimmed/uppercased; interval aliases are only case/whitespace
variants of ``1m`` and ``5m``. Numeric primitive conversion uses Decimal(str)
without quantization. Aware source timestamps retain their instants in UTC;
the separately declared source timezone and Vietnam session date are checked.
"""

from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import InstrumentType
from asm_ml.data.readiness.evidence import canonical_digest
from .calendar import checked_session
from .contracts import CandleInterval, IntradayCandle
from .schema import (
    IntradayRequest, NormalizedIntradayRecord, checked_raw_record,
    _fail, _symbol, _utc,
)


REQUIRED_FIELDS = ("symbol", "interval", "event_time", "end_time", "timezone", "session_id",
                   "closed", "open", "high", "low", "close", "volume")
_NUMBERS = ("open", "high", "low", "close", "volume")
_UNKNOWN = {"unknown", "unverified", "pending", "none", "null", "missing", "not_supplied"}
_UTC_ZONE = ZoneInfo("UTC")
_MARKET_ZONE = ZoneInfo("Asia/Ho_Chi_Minh")


def _timestamp(value, name):
    if type(value) is str and 1 <= len(value) <= 128:
        try:
            value = datetime.fromisoformat(value)
        except (ValueError, TypeError, OverflowError):
            _fail("INVALID_INTRADAY_TIMESTAMP", "Source timestamps must be explicit aware ISO instants.", name)
    return _utc(value, name)


def _original_timestamp(value, name):
    if type(value) is str and 1 <= len(value) <= 128:
        try:
            value = datetime.fromisoformat(value)
        except (TypeError, ValueError, OverflowError):
            _fail("INVALID_INTRADAY_TIMESTAMP", "Source timestamps must be explicit aware ISO instants.", name)
    _utc(value, name)
    return value


def _decimal(value, name):
    if type(value) not in (str, int, float, Decimal) or type(value) is str and len(value) > 256:
        _fail("INVALID_INTRADAY_NUMBER", "Numeric fields require supported finite primitives.", name)
    try:
        number = Decimal(str(value))
        if (not number.is_finite() or len(number.as_tuple().digits) > 38
                or number.as_tuple().exponent < -12 or number > Decimal("1E30")
                or number < 0 or name != "volume" and number == 0):
            _fail("INVALID_INTRADAY_NUMBER", "Prices and volume exceed the explicit finite Decimal contract.", name)
        return number
    except (InvalidOperation, ValueError, TypeError, OverflowError):
        _fail("INVALID_INTRADAY_NUMBER", "Numeric fields require supported finite primitives.", name)


def _interval(value):
    if type(value) is CandleInterval:
        return value
    if type(value) is str and len(value) <= 32:
        text = value.strip().lower()
        if text in ("1m", "5m"):
            return CandleInterval(text)
    _fail("UNSUPPORTED_INTRADAY_INTERVAL", "Only declared 1m or 5m interval labels are supported.", "interval")


def _known(value):
    return type(value) is str and bool(value.strip()) and value.strip().lower() not in _UNKNOWN


def _normalization_changes(fields, source_timezone):
    changed = []
    if fields["symbol"] != fields["symbol"].strip().upper():
        changed.append("symbol")
    if type(fields["interval"]) is str and fields["interval"] != _interval(fields["interval"]).value:
        changed.append("interval")
    for name in ("event_time", "end_time"):
        original = _original_timestamp(fields[name], name)
        if type(fields[name]) is str or original.utcoffset() != timezone.utc.utcoffset(original):
            changed.append(name)
    if source_timezone not in ("UTC", "Etc/UTC"):
        changed.append("timezone")
    changed.extend(name for name in _NUMBERS if type(fields[name]) is not Decimal)
    return tuple(changed)


def normalize_record(record, *, session, request):
    """Normalize one retained raw input or raise a safe typed quality failure."""
    if type(request) is not IntradayRequest:
        _fail("INVALID_INTRADAY_REQUEST", "A typed explicit Intraday request is required.")
    request_checked = replace(request)
    if request_checked.content_digest != request.content_digest:
        _fail("INTRADAY_REQUEST_CHANGED", "The request no longer matches its recorded scope.")
    request, session, record = request_checked, checked_session(session), checked_raw_record(record)
    fields, provenance = record.fields, record.provenance
    missing = tuple(name for name in REQUIRED_FIELDS if name not in fields)
    if missing:
        _fail("MISSING_INTRADAY_FIELD", "A required Intraday raw field is missing.", missing[0])
    unknown = tuple(name for name in fields if name not in (*REQUIRED_FIELDS, "provider_id"))
    if unknown:
        _fail("UNEXPECTED_INTRADAY_FIELD", "The raw record contains an undeclared Intraday field.", "fields")
    raw_symbol = fields["symbol"]
    if type(raw_symbol) is not str or len(raw_symbol) > 128 or not _symbol(raw_symbol.strip().upper()):
        _fail("INVALID_INTRADAY_SYMBOL", "An explicit valid instrument symbol is required.", "symbol")
    symbol, interval = raw_symbol.strip().upper(), _interval(fields["interval"])
    if symbol not in request.symbols:
        _fail("INTRADAY_SCOPE_MISMATCH", "The observation is outside the explicitly requested symbol scope.", "symbol")
    if interval is not request.interval:
        _fail("INTRADAY_INTERVAL_MISMATCH", "The observation interval does not match its request.", "interval")
    if (fields["session_id"] != session.session_id or provenance.session_id != session.session_id
            or request.session_id != session.session_id):
        _fail("INTRADAY_SESSION_MISMATCH", "Raw, source and request session identities must match the supplied calendar.", "session_id")
    if type(fields["timezone"]) is not str or fields["timezone"] != provenance.source_timezone:
        _fail("INTRADAY_TIMEZONE_CONFLICT", "The raw timezone must preserve the declared original source timezone.", "timezone")
    try:
        source_zone = _UTC_ZONE if provenance.source_timezone == "UTC" else ZoneInfo(provenance.source_timezone)
        market_zone = _MARKET_ZONE
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        _fail("INVALID_INTRADAY_TIMEZONE", "The declared source timezone must be an available explicit IANA timezone.", "timezone")
    original_start = _original_timestamp(fields["event_time"], "event_time")
    original_end = _original_timestamp(fields["end_time"], "end_time")
    for name, instant in (("event_time", original_start), ("end_time", original_end)):
        if instant.utcoffset() != instant.astimezone(source_zone).utcoffset():
            _fail("INTRADAY_TIMEZONE_CONFLICT", "A timestamp offset conflicts with its declared source timezone.", name)
    start, end = _utc(original_start, "event_time"), _utc(original_end, "end_time")
    if start.astimezone(market_zone).date() != session.session_date or end.astimezone(market_zone).date() != session.session_date:
        _fail("INTRADAY_SESSION_DATE_MISMATCH", "The observation must belong to the supplied Vietnam session date.")
    if not request.start <= start < end <= request.end:
        _fail("INTRADAY_SCOPE_MISMATCH", "The observation is outside the explicit requested time window.")
    if type(fields["closed"]) is not bool:
        _fail("INVALID_INTRADAY_CLOSED_STATE", "Candle completion must be an explicit boolean.", "closed")
    if not fields["closed"]:
        _fail("INTRADAY_OPEN_CANDLE", "An unfinished raw candle cannot become a closed observation.", "closed")
    source, identity, lineage = provenance.source, provenance.identity, provenance.lineage
    if (record.raw.provenance != source or source.provider_id != request.provider_id
            or identity.provider_id != request.provider_id
            or fields.get("provider_id", request.provider_id) != request.provider_id
            or identity.symbol != symbol or identity.interval != interval.value):
        _fail("INTRADAY_PROVENANCE_CONFLICT", "Raw and lineage source identities must match the requested series.")
    if identity.source_resolution != interval.value:
        _fail("INTRADAY_SOURCE_RESOLUTION_MISMATCH", "Native Intraday observations require explicit matching source resolution; no resampling is implemented.")
    if (lineage.raw_record_id is not None and lineage.raw_record_id != record.record_id
            or lineage.raw_record_digest is not None and lineage.raw_record_digest != canonical_digest(record.raw)
            or lineage.event_time is not None and lineage.event_time != start
            or lineage.trading_date is not None and lineage.trading_date != session.session_date
            or lineage.finalized_at is not None and (lineage.finalized_at < end
                or source.available_at is not None and lineage.finalized_at > source.available_at)):
        _fail("INTRADAY_PROVENANCE_CONFLICT", "Retained raw IDs, clocks and source lineage must bind this exact observation.")
    if (not _known(identity.exchange) or not _known(identity.adjustment_policy)
            or identity.instrument_type not in ("STOCK", "INDEX")):
        _fail("INTRADAY_PROVENANCE_INCOMPLETE", "Explicit instrument role, exchange and adjustment source facts are required.")
    numbers = {name: _decimal(fields[name], name) for name in _NUMBERS}
    segment = session.segment_for(start, end, interval)
    candle = IntradayCandle(
        symbol=symbol, instrument_type=InstrumentType(identity.instrument_type), exchange=identity.exchange,
        exchange_evidence=provenance.exchange_evidence, currency=identity.currency,
        adjustment_policy=identity.adjustment_policy, interval=interval, start=start, end=end,
        session_start=segment.start, session_end=segment.end, provenance=source, closed=True, **numbers,
    )
    return NormalizedIntradayRecord(candle, provenance, record, _normalization_changes(fields, provenance.source_timezone))


__all__ = ["normalize_record"]
