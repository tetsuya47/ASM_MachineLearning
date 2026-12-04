"""Validate explicit in-memory inputs without fetching, repairing or merging data.

Calendar coverage is only assessed against sessions explicitly supplied by the
caller. Absence of a calendar is reported; weekdays are never treated as proof
of a trading session. The returned raw records retain input order and identity.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import (
    DataQualityIssue,
    DataStatus,
    NormalizedDailyMarketRecord,
    QuarantineMetadata,
    RawMarketRecord,
    Severity,
)
from asm_ml.data.providers import ProviderStatus
from asm_ml.data.provenance import ProviderProvenance

_PRICES = ("open", "high", "low", "close")
_REQUIRED = (
    "trading_date", "ticker", *_PRICES, "volume", "adjustment_policy",
    "currency", "data_status",
)


def _aware(value: object) -> bool:
    return isinstance(value, datetime) and value.utcoffset() is not None


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class ValidationPolicy:
    """Policy supplied by config integration; no project universe is hard-coded."""

    allowed_tickers: frozenset[str]
    allowed_provider_ids: frozenset[str]
    required_currency: str = "VND"
    as_of: datetime | None = None
    as_of_market_date: date | None = None

    def __post_init__(self) -> None:
        for field in ("allowed_tickers", "allowed_provider_ids"):
            values = getattr(self, field)
            if isinstance(values, (str, bytes)):
                raise ValueError(f"{field} must be a nonempty collection of identifiers")
            values = frozenset(values)
            if not values or any(not _nonempty(x) or x != x.strip() for x in values):
                raise ValueError(f"{field} must contain nonempty canonical identifiers")
            object.__setattr__(self, field, values)
        if not _nonempty(self.required_currency):
            raise ValueError("required_currency must be a nonempty identifier")
        if self.as_of is not None and not _aware(self.as_of):
            raise ValueError("as_of must be timezone-aware when supplied")
        if self.as_of is None and self.as_of_market_date is not None:
            raise ValueError("as_of_market_date requires an explicit as_of cutoff")
        if self.as_of is not None and type(self.as_of_market_date) is not date:
            raise ValueError(
                "as_of_market_date must be supplied in the configured market timezone"
            )


@dataclass(frozen=True)
class ValidationResult:
    """Every raw input is retained; only error-free rows are normalized.

    Warnings preserve uncertainty rather than imply verified availability or
    adjustment semantics. Batch errors can make is_valid false even when some
    individual rows were structurally accepted.
    """

    records: tuple[RawMarketRecord, ...]
    accepted: tuple[NormalizedDailyMarketRecord, ...]
    issues: tuple[DataQualityIssue, ...]
    quarantine: tuple[QuarantineMetadata, ...]
    provider_status: ProviderStatus

    @property
    def is_valid(self) -> bool:
        return not any(issue.severity == Severity.ERROR for issue in self.issues)


def _parse_date(value: object) -> date | None:
    if type(value) is date:
        return value
    if isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
        except ValueError:
            return None
        return parsed if value == parsed.isoformat() else None
    return None


def _parse_number(value: object) -> Decimal | None:
    # Decimal conversion is explicit normalization, never imputation. Booleans
    # are excluded even though Python treats bool as a numeric subtype.
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError, OverflowError):
        return None
    return number if number.is_finite() else None


def _calendar(
    expected: Mapping[str, Sequence[date]] | None, policy: ValidationPolicy,
) -> dict[str, tuple[date, ...]] | None:
    if expected is None:
        return None
    if not isinstance(expected, Mapping):
        raise ValueError("expected_sessions must be an explicit mapping")
    result = {}
    for ticker, supplied in expected.items():
        if ticker not in policy.allowed_tickers:
            raise ValueError("expected_sessions contains an unknown ticker")
        if isinstance(supplied, (str, bytes)):
            raise ValueError("expected_sessions must contain explicit date sequences")
        sessions = tuple(supplied)
        if any(type(session) is not date for session in sessions):
            raise ValueError("expected_sessions must contain date values, not datetimes")
        if any(a >= b for a, b in zip(sessions, sessions[1:])):
            raise ValueError("expected_sessions must be unique and strictly increasing")
        result[ticker] = sessions
    return result


def validate_records(
    records: Sequence[RawMarketRecord],
    *,
    policy: ValidationPolicy,
    provider_status: ProviderStatus = ProviderStatus.AVAILABLE,
    expected_sessions: Mapping[str, Sequence[date]] | None = None,
) -> ValidationResult:
    """Validate daily records without IO or mutation.

    All rows sharing a ticker/date are quarantined. Across providers the issue
    is MULTIPLE_SOURCES, so competing observations remain separate and retain
    their provenance. No source precedence or adjustment equivalence is assumed.
    Sequence order is checked independently for each (provider, ticker).
    Optional as_of is a caller-supplied timestamp cutoff, never a clock read.
    Date-only trading sessions are compared to as_of_market_date, which must
    be derived by the caller in the configured exchange timezone.
    """
    if not isinstance(policy, ValidationPolicy):
        raise TypeError("policy must be a ValidationPolicy")
    if not isinstance(provider_status, ProviderStatus):
        raise TypeError("provider_status must be a ProviderStatus")
    originals = tuple(records)
    if any(not isinstance(record, RawMarketRecord) for record in originals):
        raise TypeError("records must contain RawMarketRecord values")
    calendar = _calendar(expected_sessions, policy)
    issues: list[DataQualityIssue] = []
    row_issues: list[list[DataQualityIssue]] = [[] for _ in originals]
    parsed_dates: dict[int, date] = {}
    parsed_tickers: dict[int, str] = {}
    numbers: dict[int, dict[str, Decimal]] = {}
    keys: dict[tuple[str, date], list[int]] = defaultdict(list)
    observed: dict[str, set[date]] = defaultdict(set)
    latest: dict[tuple[str, str], date] = {}

    def add(
        index: int | None, code: str, message: str,
        *, severity: Severity = Severity.ERROR, field: str | None = None,
        ticker: str | None = None, trading_date: date | None = None,
    ) -> None:
        issue = DataQualityIssue(
            record_index=index,
            record_id=originals[index].record_id if index is not None else None,
            code=code, severity=severity, message=message, field=field,
            ticker=ticker if ticker is not None else parsed_tickers.get(index),
            trading_date=trading_date if trading_date is not None else parsed_dates.get(index),
        )
        issues.append(issue)
        if index is not None:
            row_issues[index].append(issue)

    if provider_status != ProviderStatus.AVAILABLE:
        code = f"PROVIDER_{provider_status.value.upper()}"
        add(None, code, "The supplied provider status does not permit acceptance.")
        for index in range(len(originals)):
            add(index, code, "Record retained while its provider is not available.")

    for index, record in enumerate(originals):
        fields = record.fields
        evidence = fields.get("_raw_evidence")
        if isinstance(evidence, Mapping) and evidence.get("parse_issues"):
            add(index, "SOURCE_PARSE_REJECTED", "The retained source payload has parser rejection evidence.", field="_raw_evidence.parse_issues")
        if fields.get("raw_issues"):
            add(index, "SOURCE_SCOPE_REJECTED", "The retained source row is outside its explicit request scope.", field="raw_issues")
        for name in _REQUIRED:
            if name not in fields:
                add(index, "MISSING_REQUIRED_FIELD", "A required field is absent.", field=name)
        ticker = fields.get("ticker")
        if isinstance(ticker, str) and ticker in policy.allowed_tickers:
            parsed_tickers[index] = ticker
        else:
            add(index, "INVALID_TICKER", "Ticker is not in the configured universe.", field="ticker")
        trading_date = _parse_date(fields.get("trading_date"))
        if trading_date is None:
            add(index, "INVALID_DATE", "Expected an ISO trading date or date object.", field="trading_date")
        else:
            parsed_dates[index] = trading_date
            if (
                policy.as_of_market_date is not None
                and trading_date > policy.as_of_market_date
            ):
                add(index, "FUTURE_TRADING_DATE", "Trading date is later than the explicit cutoff.", field="trading_date")

        provenance = record.provenance
        if not isinstance(provenance, ProviderProvenance):
            add(index, "INVALID_PROVENANCE", "A provider provenance contract is required.", field="provenance")
            provider_id = None
        else:
            provider_id = provenance.provider_id
            if provider_id not in policy.allowed_provider_ids:
                add(index, "INVALID_PROVENANCE", "Provider is not in the configured allowlist.", field="provenance.provider_id")
            if not _aware(provenance.retrieved_at):
                add(index, "INVALID_PROVENANCE", "Retrieval time must be timezone-aware.", field="provenance.retrieved_at")
            elif policy.as_of is not None and provenance.retrieved_at > policy.as_of:
                add(index, "RETRIEVAL_AFTER_CUTOFF", "Retrieval occurred after the explicit cutoff.", field="provenance.retrieved_at")
            if "source" in fields and fields["source"] != provider_id:
                add(index, "SOURCE_PROVENANCE_MISMATCH", "Raw source differs from the provenance provider.", field="source")
            for timestamp in ("retrieved_at", "available_at"):
                if timestamp in fields and fields[timestamp] != getattr(provenance, timestamp):
                    add(index, "TIMESTAMP_PROVENANCE_MISMATCH", "Raw timestamp differs from the canonical provenance timestamp.", field=timestamp)
            if provenance.available_at is None:
                add(index, "AVAILABILITY_UNKNOWN", "Availability is unknown and was not inferred from retrieval.", severity=Severity.WARNING, field="provenance.available_at")
            elif not _aware(provenance.available_at):
                add(index, "INVALID_PROVENANCE", "Availability time must be timezone-aware.", field="provenance.available_at")
            elif policy.as_of is not None and provenance.available_at > policy.as_of:
                add(index, "AVAILABILITY_AFTER_CUTOFF", "Availability occurred after the explicit cutoff.", field="provenance.available_at")

        if index in parsed_tickers and trading_date is not None:
            keys[(ticker, trading_date)].append(index)
            observed[ticker].add(trading_date)
            if provider_id is not None:
                series = (provider_id, ticker)
                if series in latest and trading_date < latest[series]:
                    add(index, "OUT_OF_ORDER", "Record is earlier than a preceding observation from this provider.", field="trading_date")
                latest[series] = max(latest.get(series, trading_date), trading_date)

        row_numbers = {}
        for name in (*_PRICES, "volume"):
            value = fields.get(name)
            if value is None or (isinstance(value, str) and value == ""):
                add(index, "MISSING_OHLC" if name in _PRICES else "MISSING_VOLUME", "A required market value is missing.", field=name)
                continue
            parsed = _parse_number(value)
            if parsed is None:
                add(index, "NON_NUMERIC_PRICE" if name in _PRICES else "NON_NUMERIC_VOLUME", "Expected a finite number; booleans are not valid numbers.", field=name)
                continue
            row_numbers[name] = parsed
            if name in _PRICES and parsed <= 0:
                add(index, "NON_POSITIVE_PRICE", "Market prices must be strictly positive.", field=name)
            elif name == "volume" and parsed < 0:
                add(index, "NEGATIVE_VOLUME", "Volume must be non-negative.", field=name)
        numbers[index] = row_numbers
        if all(name in row_numbers for name in _PRICES):
            if not (
                row_numbers["low"] <= row_numbers["open"] <= row_numbers["high"]
                and row_numbers["low"] <= row_numbers["close"] <= row_numbers["high"]
            ):
                add(index, "INVALID_OHLC_RELATIONSHIP", "Expected low <= open/close <= high.")

        adjustment = fields.get("adjustment_policy")
        if not _nonempty(adjustment):
            add(index, "INVALID_ADJUSTMENT_POLICY", "Adjustment policy must be explicit text.", field="adjustment_policy")
        elif adjustment.strip().lower() == "unknown":
            add(index, "ADJUSTMENT_UNKNOWN", "Adjustment semantics remain unverified.", severity=Severity.WARNING, field="adjustment_policy")
        if fields.get("currency") != policy.required_currency:
            add(index, "INVALID_CURRENCY", "Currency differs from the configured requirement.", field="currency")
        status = fields.get("data_status")
        if status not in (DataStatus.UNVALIDATED, DataStatus.VALID):
            add(index, "INVALID_DATA_STATUS", "Only unvalidated or valid observations may be accepted.", field="data_status")

    for indices in keys.values():
        if len(indices) < 2:
            continue
        sources = {originals[index].provenance.provider_id for index in indices}
        cross_source = len(sources) > 1
        for index in indices:
            add(index, "MULTIPLE_SOURCES" if cross_source else "DUPLICATE_TICKER_DATE", "Competing ticker/date records are retained separately and quarantined; no merge was performed.")

    if calendar is None:
        add(None, "CALENDAR_NOT_SUPPLIED", "Missing sessions were not assessed without an authoritative session list.", severity=Severity.WARNING)
    else:
        for ticker in sorted(observed.keys() - calendar.keys()):
            add(None, "CALENDAR_NOT_SUPPLIED", "Missing sessions were not assessed for this ticker.", severity=Severity.WARNING, ticker=ticker)
        for ticker, sessions in calendar.items():
            for session in sessions:
                if session not in observed[ticker]:
                    add(None, "MISSING_TRADING_SESSION", "An explicitly expected session has no observation; no row was fabricated.", ticker=ticker, trading_date=session)

    accepted = []
    quarantine = []
    for index, record in enumerate(originals):
        if not any(issue.severity == Severity.ERROR for issue in row_issues[index]):
            try:
                normalized = NormalizedDailyMarketRecord(
                    trading_date=parsed_dates[index], ticker=parsed_tickers[index],
                    **numbers[index], provenance=record.provenance,
                    adjustment_policy=record.fields["adjustment_policy"],
                    currency=record.fields["currency"], data_status=DataStatus.VALID,
                )
            except ContractError:
                add(index, "NORMALIZATION_CONTRACT_INVALID", "Normalized record did not satisfy the daily contract.")
            else:
                accepted.append(normalized)
        if any(issue.severity == Severity.ERROR for issue in row_issues[index]):
            quarantine.append(QuarantineMetadata(
                raw_record=record, issues=tuple(row_issues[index]),
                reason_codes=tuple(dict.fromkeys(
                    issue.code for issue in row_issues[index]
                    if issue.severity == Severity.ERROR
                )),
            ))
    return ValidationResult(
        records=originals, accepted=tuple(accepted), issues=tuple(issues),
        quarantine=tuple(quarantine), provider_status=provider_status,
    )
