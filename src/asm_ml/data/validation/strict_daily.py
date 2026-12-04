"""Explicit, in-memory security validation; never source or dataset approval.

Owner/source facts are mandatory caller arguments. Evidence strings and verified
flags are assertions supplied by the caller, not verification of their truth.
This additive path leaves the legacy daily validator and its v1 output intact.
"""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields as dataclass_fields, replace
from datetime import date, datetime, timezone, tzinfo
from decimal import (
    MAX_EMAX, MIN_EMIN, ROUND_HALF_EVEN, Decimal, DecimalException, Inexact,
    InvalidOperation, Overflow, Rounded, localcontext,
)
from enum import Enum
from types import MappingProxyType

from asm_ml.config.loader import UniverseConfig
from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import (
    DataQualityIssue, DataStatus, InstrumentType, NormalizedDailySecurityRecord,
    QuarantineMetadata, RawMarketRecord, Severity,
)
from asm_ml.data.providers import ProviderStatus
from asm_ml.data.lineage import (
    SERIES_IDENTITY_FIELDS, RecordLineage, SourceSeriesIdentity, lineage_digest,
)
from .daily import _parse_date, _parse_number


_PRICES = ("open", "high", "low", "close")
_UNKNOWN = frozenset({
    "unknown", "unverified", "pending", "owner_decision_required", "not_verifiable",
    "not_available", "not_supplied", "unavailable", "missing", "none", "null",
    "na", "n/a", "n.a.", "tbd", "todo", "placeholder", "?", "??", "-", "--",
})
# Fixed Owner-approved roles, independent of caller-supplied configuration.
_APPROVED_STOCKS = ("VIC", "VHM", "VCB", "BID", "CTG", "TCB", "VPB", "MBB", "HPG", "GAS")
_APPROVED_INDICES = ("VNINDEX", "VN30", "VN100", "HNXINDEX", "HNX30", "HNXUPCOMINDEX")


def _known(value: object) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    text = value.strip().casefold()
    token = text.replace("-", "_").replace(" ", "_")
    return (token not in _UNKNOWN and text not in _UNKNOWN
            and token.split("_", 1)[0] not in {"todo", "tbd", "placeholder"}
            and not text.startswith(("todo:", "tbd:", "placeholder:"))
            and not (text.startswith(("<", "${", "{{", "["))
                     and text.endswith((">", "}", "]"))))


class VolumeState(str, Enum):
    """Explicit upstream fidelity assertions; numeric zero proves none of them."""

    OBSERVED = "observed"
    MISSING = "missing"
    UPSTREAM_IMPUTED_ZERO = "upstream_imputed_zero"
    UNKNOWN = "unknown"


def _aware(value: object) -> bool:
    try:
        return isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() is not None
    except (TypeError, ValueError):
        return False


def _same(left: object, right: object) -> bool:
    try:
        return bool(left == right)
    except (InvalidOperation, TypeError, ValueError):
        return False


def _safe_identity(item: "SecurityRecordMetadata") -> bool:
    return all(value is None or isinstance(value, str)
               or (isinstance(value, Decimal) and value.is_finite())
               for value in item.series_identity)


def market_date_at(
    instant: datetime, *, market_timezone: str,
    timezone_resolver: Callable[[str], tzinfo],
) -> date:
    """Convert an explicit instant with an injected resolver; never guess tzdata."""
    if not _aware(instant):
        raise ContractError("INVALID_TIMESTAMP", "A timezone-aware instant is required.")
    if market_timezone != "Asia/Ho_Chi_Minh":
        raise ContractError("INVALID_TIMEZONE", "The configured ASM market timezone is required.")
    try:
        zone = timezone_resolver(market_timezone)
        if not isinstance(zone, tzinfo):
            raise TypeError
        return instant.astimezone(zone).date()
    except Exception:
        raise ContractError("TIMEZONE_UNRESOLVED", "The market timezone could not be resolved.") from None


@dataclass(frozen=True, slots=True)
class SecurityRecordMetadata:
    """Caller enrichment describing source values, never converted values.

    Noncanonical price units/scales require an explicitly scoped conversion
    policy. Currency, volume and adjustment semantics are never converted.
    """

    symbol: str | None
    source_symbol: str | None
    instrument_type: InstrumentType | None
    provider_id: str | None
    service_id: str | None
    exchange: str | None
    exchange_evidence: str | None
    mapping_version: str | None
    mapping_evidence: str | None
    normalization_version: str | None
    currency: str | None
    price_unit: str | None
    price_scale: Decimal | None
    volume_unit: str | None
    unit_evidence: str | None
    adjustment_policy: str | None
    adjustment_version: str | None
    adjustment_evidence: str | None
    ohlc_adjustment_bases: tuple[str, ...] | None
    corporate_action_evidence: str | None
    vintage_id: str | None
    vintage_evidence: str | None
    finalized_at: datetime | None
    finality_evidence: str | None
    facts_verified: bool
    # Additive fields preserve constructor compatibility. Absent facts block
    # strict acceptance; no real source defaults or resolution mappings exist.
    interval: str | None = None
    source_resolution: str | None = None
    resolution_evidence: str | None = None
    volume_state: VolumeState | None = None
    volume_evidence: str | None = None

    def __post_init__(self) -> None:
        if self.ohlc_adjustment_bases is not None:
            object.__setattr__(self, "ohlc_adjustment_bases", tuple(self.ohlc_adjustment_bases))

    @property
    def series_identity(self) -> tuple[object, ...]:
        return (
            self.provider_id, self.service_id, self.symbol, self.source_symbol,
            self.instrument_type, self.exchange, self.currency, self.price_unit,
            self.price_scale, self.volume_unit, self.adjustment_policy,
            self.adjustment_version, self.mapping_version,
            self.normalization_version, self.vintage_id,
            self.interval, self.source_resolution,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PriceScaleConversionPolicy:
    """Caller-declared evidence for one multiplicative OHLC unit conversion.

    source_series_identity is the exact SecurityRecordMetadata.series_identity,
    including its units, scale, mapping, vintage and Daily resolution. A legacy
    15-part policy remains constructible but cannot bind a 17-part strict series.
    References/approval flags
    are declarations; this pure contract cannot verify evidence contents.
    Only a positive source-scale multiplier into canonical scale 1 is supported;
    FX, adjustment factors and volume conversions are outside this contract.
    """

    policy_id: str
    version: str
    source_series_identity: tuple[object, ...]
    source_unit_evidence: str
    target_currency: str | None
    target_price_unit: str
    target_price_scale: Decimal
    multiplier: Decimal
    conversion_evidence: str
    owner_decision_ref: str
    evidence_reviewed: bool
    owner_approved: bool

    def __post_init__(self):
        for name in ("policy_id", "version", "source_unit_evidence", "target_price_unit",
                     "conversion_evidence", "owner_decision_ref"):
            if not _known(getattr(self, name)):
                raise ContractError("INVALID_CONVERSION_POLICY", "Explicit conversion identity and evidence are required.", field=name)
        if (not isinstance(self.source_series_identity, (tuple, list))
                or len(self.source_series_identity) not in (15, 17)
                or any(not isinstance(value, (str, Decimal, type(None))) for value in self.source_series_identity)):
            raise ContractError("INVALID_CONVERSION_POLICY", "An explicit immutable source series identity is required.", field="source_series_identity")
        object.__setattr__(self, "source_series_identity", tuple(self.source_series_identity))
        scale = self.source_series_identity[8]
        if (not isinstance(scale, Decimal) or not scale.is_finite() or scale <= 0
                or any(not _known(self.source_series_identity[index]) for index in (*range(6), 7, *range(9, 15)))):
            raise ContractError("INVALID_CONVERSION_POLICY", "The source identity must have explicit units, scale and versions.", field="source_series_identity")
        if len(self.source_series_identity) == 17 and (
                self.source_series_identity[15] != "1d"
                or self.source_series_identity[16] not in ("1d", "1D")):
            raise ContractError("INVALID_CONVERSION_POLICY", "An explicit Daily source resolution is required.", field="source_series_identity")
        for name in ("target_price_scale", "multiplier"):
            value = getattr(self, name)
            if not isinstance(value, Decimal) or not value.is_finite() or value <= 0:
                raise ContractError("INVALID_CONVERSION_POLICY", "A positive finite Decimal conversion factor is required.", field=name)
        if type(self.evidence_reviewed) is not bool or type(self.owner_approved) is not bool:
            raise ContractError("INVALID_CONVERSION_POLICY", "Explicit conversion review assertions are required.")
        if self.target_currency is not None and not _known(self.target_currency):
            raise ContractError("INVALID_CONVERSION_POLICY", "Target currency must be explicit text or null.")


@dataclass(frozen=True, slots=True)
class PriceScaleConversionTrace:
    """Lineage for an accepted derived record; raw/source metadata stay intact."""

    raw_index: int
    record_id: str
    source_record_id: str
    policy: PriceScaleConversionPolicy

    def __post_init__(self):
        if (type(self.raw_index) is not int or self.raw_index < 0
                or not _known(self.record_id) or not _known(self.source_record_id)
                or not isinstance(self.policy, PriceScaleConversionPolicy)):
            raise ContractError("INVALID_CONVERSION_TRACE", "Typed conversion policy and raw identity are required.")


def _conversion_for(item, policies):
    matches = [rule for rule in policies if _same(rule.source_series_identity, item.series_identity)]
    if len(matches) > 1:
        return None, "BLOCKED_AMBIGUOUS_CONVERSION"
    if not matches:
        return None, None
    rule, = matches
    if not rule.owner_approved or not rule.evidence_reviewed:
        return None, "BLOCKED_UNVERIFIED_CONVERSION"
    canonical_unit = "index_points" if item.instrument_type is InstrumentType.INDEX else item.currency
    if (rule.source_unit_evidence != item.unit_evidence
            or rule.target_currency != item.currency or rule.target_price_unit != canonical_unit
            or rule.target_price_scale != Decimal("1")):
        return None, "CONVERSION_SCOPE_MISMATCH"
    if not _same(rule.multiplier, item.price_scale):
        return None, "CONVERSION_FACTOR_MISMATCH"
    return rule, None


def _multiply_prices(numbers, multiplier):
    """Exact multiplication independent of ambient precision/traps/exponents."""
    converted = dict(numbers)
    with localcontext() as context:
        context.Emax, context.Emin, context.clamp = MAX_EMAX, MIN_EMIN, 0
        context.rounding = ROUND_HALF_EVEN
        context.clear_flags()
        for signal in context.traps:
            context.traps[signal] = signal in (InvalidOperation, Overflow, Inexact, Rounded)
        for field in _PRICES:
            number = numbers[field]
            context.prec = max(1, len(number.as_tuple().digits) + len(multiplier.as_tuple().digits))
            converted[field] = number * multiplier
            if not converted[field].is_finite() or converted[field] <= 0:
                raise InvalidOperation
    return converted


@dataclass(frozen=True, slots=True)
class SecurityValidationPolicy:
    """Required facts, without production calendar, cutoff, or grace defaults."""

    universe: UniverseConfig
    allowed_provider_ids: frozenset[str]
    expected_sessions: Mapping[str, Sequence[date]] | None
    calendar_evidence: Mapping[str, str] | None
    calendar_verified: Mapping[str, bool] | None
    as_of: datetime | None
    as_of_market_date: date | None
    market_timezone: str
    timezone_resolver: Callable[[str], tzinfo]
    latest_completed_sessions: Mapping[str, date] | None
    completed_session_grace: int | None
    freshness_rule_evidence: str | None
    finality_rule_evidence: str | None
    price_scale_conversions: tuple[PriceScaleConversionPolicy, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.universe, UniverseConfig):
            raise TypeError("universe must be an explicit UniverseConfig")
        if isinstance(self.allowed_provider_ids, (str, bytes)):
            raise TypeError("allowed_provider_ids must be a collection")
        object.__setattr__(self, "allowed_provider_ids", frozenset(self.allowed_provider_ids))
        if (not isinstance(self.price_scale_conversions, (tuple, list))
                or any(not isinstance(rule, PriceScaleConversionPolicy) for rule in self.price_scale_conversions)):
            raise TypeError("price_scale_conversions must contain explicit PriceScaleConversionPolicy values")
        object.__setattr__(self, "price_scale_conversions", tuple(self.price_scale_conversions))
        for name in ("calendar_evidence", "calendar_verified", "latest_completed_sessions"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, Mapping):
                    raise TypeError(f"{name} must be a mapping or None")
                object.__setattr__(self, name, MappingProxyType(dict(value)))
        if self.expected_sessions is not None:
            if not isinstance(self.expected_sessions, Mapping):
                raise TypeError("expected_sessions must be a mapping or None")
            object.__setattr__(self, "expected_sessions", MappingProxyType({
                key: tuple(value) for key, value in self.expected_sessions.items()
            }))


@dataclass(frozen=True, slots=True)
class SecurityValidationResult:
    records: tuple[RawMarketRecord, ...]
    metadata: tuple[SecurityRecordMetadata | None, ...]
    accepted: tuple[NormalizedDailySecurityRecord, ...]
    accepted_raw_indices: tuple[int, ...]
    issues: tuple[DataQualityIssue, ...]
    quarantine: tuple[QuarantineMetadata, ...]
    provider_status: ProviderStatus
    conversions: tuple[PriceScaleConversionTrace, ...] = ()

    @property
    def is_valid(self) -> bool:
        """Software checks only; never a permission or dataset acceptance signal."""
        return not any(issue.severity is Severity.ERROR for issue in self.issues)

    @property
    def real_readiness_eligible(self) -> bool:
        return False


def _record_lineage(raw, item, session, policy, rule):
    """Carry supplied source facts into normalized output without inference."""
    identity = SourceSeriesIdentity(**{name: getattr(item, name) for name in SERIES_IDENTITY_FIELDS})
    evidence = {field.name: getattr(item, field.name) for field in dataclass_fields(item)
                if field.name not in SERIES_IDENTITY_FIELDS}
    evidence["validation_policy"] = {
        "as_of": policy.as_of, "as_of_market_date": policy.as_of_market_date,
        "market_timezone": policy.market_timezone,
        "expected_sessions": (policy.expected_sessions or {}).get(item.symbol),
        "calendar_evidence": (policy.calendar_evidence or {}).get(item.symbol),
        "calendar_verified": (policy.calendar_verified or {}).get(item.symbol),
        "latest_completed_session": (policy.latest_completed_sessions or {}).get(item.symbol),
        "completed_session_grace": policy.completed_session_grace,
        "freshness_rule_evidence": policy.freshness_rule_evidence,
        "finality_rule_evidence": policy.finality_rule_evidence,
    }
    conversion = ({field.name: getattr(rule, field.name) for field in dataclass_fields(rule)}
                  if rule is not None else None)
    return RecordLineage(
        identity=identity, raw_record_id=raw.record_id,
        raw_record_digest=lineage_digest({"record_id": raw.record_id, "fields": raw.fields,
                                          "provenance": raw.provenance, "schema_version": raw.schema_version}),
        provenance=raw.provenance, trading_date=session,
        validation_version="asm.strict_daily/1.0.0", event_time=raw.fields.get("event_time"),
        finalized_at=item.finalized_at, evidence=evidence,
        transformation={
            "normalized_schema_version": "2.0.0",
            "normalization_version": item.normalization_version,
            "price_scale_conversion": conversion,
            "output_price_unit": rule.target_price_unit if rule is not None else item.price_unit,
            "output_price_scale": rule.target_price_scale if rule is not None else item.price_scale,
            "output_currency": item.currency, "output_volume_unit": item.volume_unit,
        },
    )


def validate_security_records(
    records: Sequence[RawMarketRecord], *,
    metadata: Sequence[SecurityRecordMetadata | None],
    policy: SecurityValidationPolicy, provider_status: ProviderStatus,
) -> SecurityValidationResult:
    """Check supplied facts and normalize v2 without IO, repair, or approval.

    Batch errors may coexist with individually normalized rows, as in v1. Every
    caller must inspect is_valid; accepted rows do not imply full-universe,
    calendar, historical coverage, or real Data Readiness acceptance.
    """
    if not isinstance(policy, SecurityValidationPolicy):
        raise TypeError("policy must be a SecurityValidationPolicy")
    if not isinstance(provider_status, ProviderStatus):
        raise TypeError("provider_status must be a ProviderStatus")
    originals, supplied = tuple(records), tuple(metadata)
    if any(not isinstance(row, RawMarketRecord) for row in originals):
        raise TypeError("records must contain RawMarketRecord values")
    if any(item is not None and not isinstance(item, SecurityRecordMetadata) for item in supplied):
        raise TypeError("metadata must contain SecurityRecordMetadata or None")
    issues: list[DataQualityIssue] = []
    per_row: list[list[DataQualityIssue]] = [[] for _ in originals]
    parsed: dict[int, tuple[str, date, dict[str, Decimal]]] = {}
    observed: dict[str, set[date]] = defaultdict(set)
    row_keys: dict[tuple[str, date], list[int]] = defaultdict(list)
    series_rows: dict[str, list[int]] = defaultdict(list)
    latest: dict[tuple[str, str], date] = {}
    conversion_rules: dict[int, PriceScaleConversionPolicy] = {}

    def add(index: int | None, code: str, field: str | None = None, *,
            symbol: str | None = None, session: date | None = None) -> None:
        issue = DataQualityIssue(
            index, originals[index].record_id if index is not None else None,
            code, Severity.ERROR, "Explicit daily security validation failed.",
            field=field, ticker=symbol, trading_date=session,
        )
        issues.append(issue)
        if index is not None:
            per_row[index].append(issue)

    stocks, indices = tuple(policy.universe.stock_tickers), tuple(policy.universe.market_indices)
    if (len(stocks) != 10 or len(indices) != 6
            or any(not _known(symbol) for symbol in stocks + indices)
            or len(set(stocks + indices)) != 16):
        add(None, "INVALID_UNIVERSE", "universe")
    elif set(stocks) != set(_APPROVED_STOCKS) or set(indices) != set(_APPROVED_INDICES):
        add(None, "INVALID_UNIVERSE", "universe")
    symbols = _APPROVED_STOCKS + _APPROVED_INDICES
    roles = {symbol: InstrumentType.STOCK for symbol in _APPROVED_STOCKS}
    roles.update({symbol: InstrumentType.INDEX for symbol in _APPROVED_INDICES})
    if not policy.allowed_provider_ids or any(not _known(value) for value in policy.allowed_provider_ids):
        add(None, "OWNER_DECISION_REQUIRED", "allowed_provider_ids")
    if len(supplied) != len(originals):
        add(None, "METADATA_COUNT_MISMATCH", "metadata")
    if not originals:
        add(None, "EMPTY_BATCH")
    if provider_status is not ProviderStatus.AVAILABLE:
        add(None, "PROVIDER_" + provider_status.value.upper())

    cutoff_valid = _aware(policy.as_of)
    if not cutoff_valid:
        add(None, "OWNER_DECISION_REQUIRED" if policy.as_of is None else "INVALID_TIMESTAMP", "as_of")
    if type(policy.as_of_market_date) is not date:
        add(None, "OWNER_DECISION_REQUIRED", "as_of_market_date")
    elif cutoff_valid:
        try:
            converted = market_date_at(policy.as_of, market_timezone=policy.market_timezone,
                                       timezone_resolver=policy.timezone_resolver)
        except ContractError as exc:
            add(None, exc.code, "market_timezone")
        else:
            if converted != policy.as_of_market_date:
                add(None, "MARKET_DATE_MISMATCH", "as_of_market_date")
    grace_valid = type(policy.completed_session_grace) is int and policy.completed_session_grace >= 0
    if not grace_valid:
        add(None, "OWNER_DECISION_REQUIRED", "completed_session_grace")
    for field in ("freshness_rule_evidence", "finality_rule_evidence"):
        if not _known(getattr(policy, field)):
            add(None, "OWNER_DECISION_REQUIRED", field)

    calendar: dict[str, tuple[date, ...]] = {}
    if policy.expected_sessions is None:
        add(None, "CALENDAR_NOT_SUPPLIED", "expected_sessions")
    else:
        if set(policy.expected_sessions) != set(symbols):
            add(None, "CALENDAR_SCOPE_MISMATCH", "expected_sessions")
        for symbol in symbols:
            sessions = policy.expected_sessions.get(symbol, ())
            if (not sessions or any(type(item) is not date for item in sessions)
                    or any(a >= b for a, b in zip(sessions, sessions[1:]))):
                add(None, "INVALID_EXPECTED_SESSIONS", "expected_sessions", symbol=symbol)
                continue
            calendar[symbol] = tuple(sessions)
            if (policy.calendar_verified is None or policy.calendar_verified.get(symbol) is not True
                    or policy.calendar_evidence is None or not _known(policy.calendar_evidence.get(symbol))):
                add(None, "CALENDAR_UNVERIFIED", "calendar_evidence", symbol=symbol)
            expected_latest = (policy.latest_completed_sessions or {}).get(symbol)
            if type(expected_latest) is not date:
                add(None, "OWNER_DECISION_REQUIRED", "latest_completed_sessions", symbol=symbol)
            elif expected_latest != sessions[-1]:
                add(None, "LATEST_SESSION_MISMATCH", "latest_completed_sessions", symbol=symbol)
            if type(policy.as_of_market_date) is date and sessions[-1] > policy.as_of_market_date:
                add(None, "FUTURE_EXPECTED_SESSION", "expected_sessions", symbol=symbol)

    required_metadata = (
        "symbol", "source_symbol", "provider_id", "service_id", "exchange", "exchange_evidence",
        "mapping_version", "mapping_evidence", "normalization_version", "price_unit", "volume_unit",
        "unit_evidence", "adjustment_policy", "adjustment_version", "adjustment_evidence",
        "corporate_action_evidence", "vintage_id", "vintage_evidence", "finality_evidence",
        "interval", "source_resolution", "resolution_evidence",
    )
    for index, raw in enumerate(originals):
        fields = raw.fields
        evidence = fields.get("_raw_evidence")
        if isinstance(evidence, Mapping) and evidence.get("parse_issues"):
            add(index, "SOURCE_PARSE_REJECTED", "_raw_evidence.parse_issues")
        if fields.get("raw_issues"):
            add(index, "SOURCE_SCOPE_REJECTED", "raw_issues")
        item = supplied[index] if index < len(supplied) else None
        if provider_status is not ProviderStatus.AVAILABLE:
            add(index, "PROVIDER_" + provider_status.value.upper())
        if item is None:
            add(index, "METADATA_REQUIRED", "metadata")
            continue
        for field in required_metadata:
            if not _known(getattr(item, field)):
                add(index, "OWNER_DECISION_REQUIRED", "metadata." + field)
        if item.facts_verified is not True:
            add(index, "METADATA_UNVERIFIED", "metadata.facts_verified")
        symbol = item.symbol if _known(item.symbol) else None
        if symbol not in roles:
            add(index, "UNEXPECTED_INSTRUMENT", "metadata.symbol")
        elif item.instrument_type is not roles[symbol]:
            add(index, "INSTRUMENT_ROLE_MISMATCH", "metadata.instrument_type", symbol=symbol)
        if _known(item.interval) and item.interval != "1d":
            add(index, "INTERVAL_MISMATCH", "metadata.interval", symbol=symbol)
        # This boundary supports only explicit daily labels. Any provider-specific
        # alias needs a separately reviewed mapping; none is inferred here.
        if _known(item.source_resolution) and item.source_resolution not in ("1d", "1D"):
            add(index, "SOURCE_RESOLUTION_MISMATCH", "metadata.source_resolution", symbol=symbol)
        for field in ("interval", "source_resolution"):
            if field in fields and not _same(fields[field], getattr(item, field)):
                add(index, "SERIES_METADATA_MISMATCH", field, symbol=symbol)
        source_symbol = fields.get("source_symbol", fields.get("symbol", fields.get("ticker")))
        if not _same(source_symbol, item.source_symbol):
            add(index, "SYMBOL_MAPPING_MISMATCH", "source_symbol", symbol=symbol)
        for field in ("symbol", "ticker", "canonical_symbol"):
            if field in fields and not _same(fields[field], symbol):
                add(index, "CANONICAL_SYMBOL_MISMATCH", field, symbol=symbol)
        if "instrument_type" in fields and fields["instrument_type"] != item.instrument_type:
            add(index, "INSTRUMENT_TYPE_MISMATCH", "instrument_type", symbol=symbol)
        if (raw.provenance.provider_id != item.provider_id
                or raw.provenance.provider_id not in policy.allowed_provider_ids):
            add(index, "INVALID_PROVENANCE", "provenance.provider_id", symbol=symbol)
        for field in ("exchange", "currency", "adjustment_policy", "price_unit", "price_scale", "volume_unit", "vintage_id"):
            value = fields.get(field)
            if (value is not None and not _same(value, "unknown")
                    and not _same(value, getattr(item, field))):
                add(index, "SERIES_METADATA_MISMATCH", field, symbol=symbol)
        if "source" in fields and fields["source"] != raw.provenance.provider_id:
            add(index, "SOURCE_PROVENANCE_MISMATCH", "source", symbol=symbol)
        for field in ("retrieved_at", "available_at"):
            if field in fields and fields[field] != getattr(raw.provenance, field):
                add(index, "TIMESTAMP_PROVENANCE_MISMATCH", field, symbol=symbol)
        conversion, conversion_error = _conversion_for(item, policy.price_scale_conversions)
        if conversion_error:
            add(index, conversion_error, "price_scale_conversions", symbol=symbol)
        if conversion is not None:
            conversion_rules[index] = conversion
        if (not isinstance(item.price_scale, Decimal) or not item.price_scale.is_finite()
                or item.price_scale <= 0):
            add(index, "INVALID_PRICE_SCALE", "metadata.price_scale", symbol=symbol)
        elif item.price_scale != Decimal("1") and conversion is None:
            add(index, "BLOCKED_UNSUPPORTED_CONVERSION", "metadata.price_scale", symbol=symbol)
        if (item.currency is not None and not isinstance(item.currency, str)
                or item.instrument_type is InstrumentType.INDEX and item.currency is not None):
            add(index, "INVALID_CURRENCY", "metadata.currency", symbol=symbol)
        if item.instrument_type is InstrumentType.STOCK and not _known(item.currency):
            add(index, "OWNER_DECISION_REQUIRED", "metadata.currency", symbol=symbol)
        if conversion is None and (item.instrument_type is InstrumentType.INDEX and not _same(item.price_unit, "index_points")
                or item.instrument_type is InstrumentType.STOCK and (
                    not _known(item.currency) or not _same(item.price_unit, item.currency)
                )):
            add(index, "INVALID_PRICE_UNIT", "metadata.price_unit", symbol=symbol)
        if not _same(item.ohlc_adjustment_bases, (item.adjustment_policy,) * 4):
            add(index, "MIXED_OHLC_BASIS", "metadata.ohlc_adjustment_bases", symbol=symbol)
        if fields.get("data_status") not in (DataStatus.UNVALIDATED, DataStatus.VALID):
            add(index, "INVALID_DATA_STATUS", "data_status", symbol=symbol)
        session = _parse_date(fields.get("trading_date"))
        if session is None:
            add(index, "INVALID_DATE", "trading_date", symbol=symbol)
        elif symbol in roles:
            observed[symbol].add(session)
            row_keys[(symbol, session)].append(index)
            series_rows[symbol].append(index)
            key = (raw.provenance.provider_id, symbol)
            if key in latest and session < latest[key]:
                add(index, "OUT_OF_ORDER", "trading_date", symbol=symbol, session=session)
            latest[key] = max(latest.get(key, session), session)
            if symbol in calendar and session not in calendar[symbol]:
                add(index, "EXTRA_TRADING_SESSION", "trading_date", symbol=symbol, session=session)
            if type(policy.as_of_market_date) is date and session > policy.as_of_market_date:
                add(index, "FUTURE_TRADING_DATE", "trading_date", symbol=symbol, session=session)
        numbers = {}
        for field in (*_PRICES, "volume"):
            value = fields.get(field)
            number = _parse_number(value)
            if number is None:
                missing = value is None or (isinstance(value, str) and value == "")
                code = (("MISSING_OHLC" if field in _PRICES else "MISSING_VOLUME") if missing
                        else ("NON_NUMERIC_PRICE" if field in _PRICES else "NON_NUMERIC_VOLUME"))
                add(index, code, field, symbol=symbol)
            elif (field == "volume" and number < 0) or (field in _PRICES and number <= 0):
                add(index, "NEGATIVE_VOLUME" if field == "volume" else "NON_POSITIVE_PRICE", field, symbol=symbol)
            else:
                numbers[field] = number
        if all(field in numbers for field in _PRICES) and not (
            numbers["low"] <= numbers["open"] <= numbers["high"]
            and numbers["low"] <= numbers["close"] <= numbers["high"]
        ):
            add(index, "INVALID_OHLC_RELATIONSHIP", symbol=symbol)
        if item.volume_state is None or item.volume_state is VolumeState.UNKNOWN:
            add(index, "VOLUME_FIDELITY_UNKNOWN", "metadata.volume_state", symbol=symbol)
        elif not isinstance(item.volume_state, VolumeState):
            add(index, "INVALID_VOLUME_STATE", "metadata.volume_state", symbol=symbol)
        elif item.volume_state is VolumeState.OBSERVED:
            if not _known(item.volume_evidence):
                add(index, "VOLUME_FIDELITY_UNKNOWN", "metadata.volume_evidence", symbol=symbol)
        elif item.volume_state is VolumeState.MISSING:
            add(index, "MISSING_VOLUME_OBSERVATION", "metadata.volume_state", symbol=symbol)
            if "volume" in numbers:
                add(index, "VOLUME_STATE_MISMATCH", "volume", symbol=symbol)
        elif item.volume_state is VolumeState.UPSTREAM_IMPUTED_ZERO:
            add(index, "UPSTREAM_IMPUTED_VOLUME", "metadata.volume_state", symbol=symbol)
            if "volume" in numbers and numbers["volume"] != 0:
                add(index, "VOLUME_STATE_MISMATCH", "volume", symbol=symbol)
        for field in ("volume_state", "volume_evidence"):
            if field in fields and not _same(fields[field], getattr(item, field)):
                add(index, "VOLUME_STATE_MISMATCH", field, symbol=symbol)
        provenance = raw.provenance
        if provenance.available_at is None:
            add(index, "AVAILABILITY_UNKNOWN", "provenance.available_at", symbol=symbol)
        else:
            for field in ("availability_basis", "availability_evidence"):
                if not _known(getattr(provenance, field)):
                    add(index, "AVAILABILITY_EVIDENCE_UNKNOWN", "provenance." + field, symbol=symbol)
        if not _aware(item.finalized_at):
            add(index, "FINALITY_UNKNOWN", "metadata.finalized_at", symbol=symbol)
        elif cutoff_valid and item.finalized_at > policy.as_of:
            add(index, "INCOMPLETE_CANDLE", "metadata.finalized_at", symbol=symbol)
        if _aware(item.finalized_at) and session is not None:
            try:
                final_date = market_date_at(item.finalized_at, market_timezone=policy.market_timezone,
                                            timezone_resolver=policy.timezone_resolver)
            except ContractError as exc:
                add(index, exc.code, "metadata.finalized_at", symbol=symbol)
            else:
                if final_date < session:
                    add(index, "FINALITY_BEFORE_SESSION", "metadata.finalized_at", symbol=symbol)
        if cutoff_valid:
            if provenance.retrieved_at > policy.as_of:
                add(index, "RETRIEVAL_AFTER_CUTOFF", "provenance.retrieved_at", symbol=symbol)
            if provenance.available_at is not None and provenance.available_at > policy.as_of:
                add(index, "AVAILABILITY_AFTER_CUTOFF", "provenance.available_at", symbol=symbol)
        if (_aware(item.finalized_at) and provenance.available_at is not None
                and provenance.available_at < item.finalized_at):
            add(index, "AVAILABILITY_BEFORE_FINALITY", "provenance.available_at", symbol=symbol)
        if session is not None and symbol in roles:
            parsed[index] = (symbol, session, numbers)

    for indices_for_key in row_keys.values():
        if len(indices_for_key) > 1:
            mixed = len({originals[index].provenance.provider_id for index in indices_for_key}) > 1
            for index in indices_for_key:
                add(index, "MULTIPLE_SOURCES" if mixed else "DUPLICATE_SYMBOL_DATE")
    for indices_for_symbol in series_rows.values():
        identities = [supplied[index].series_identity for index in indices_for_symbol
                      if _safe_identity(supplied[index])]
        if identities and any(not _same(identity, identities[0]) for identity in identities[1:]):
            for index in indices_for_symbol:
                add(index, "SERIES_INCONSISTENT", "metadata.series_identity")
    for symbol in symbols:
        if not observed[symbol]:
            add(None, "MISSING_INSTRUMENT", symbol=symbol)
        for session in calendar.get(symbol, ()):
            if session not in observed[symbol]:
                add(None, "MISSING_TRADING_SESSION", symbol=symbol, session=session)

    accepted, accepted_indices, quarantine, conversions = [], [], [], []
    for index, raw in enumerate(originals):
        if not per_row[index] and index in parsed:
            item = supplied[index]
            symbol, session, numbers = parsed[index]
            provenance = replace(
                raw.provenance, retrieved_at=raw.provenance.retrieved_at.astimezone(timezone.utc),
                available_at=raw.provenance.available_at.astimezone(timezone.utc),
            )
            try:
                rule = conversion_rules.get(index)
                if rule is not None:
                    numbers = _multiply_prices(numbers, rule.multiplier)
                normalized = NormalizedDailySecurityRecord(
                    session, symbol, item.instrument_type, item.exchange, item.exchange_evidence,
                    **numbers, currency=item.currency, provenance=provenance,
                    adjustment_policy=item.adjustment_policy,
                    lineage=_record_lineage(raw, item, session, policy, rule),
                )
            except ContractError:
                add(index, "NORMALIZATION_CONTRACT_INVALID")
            except DecimalException:
                add(index, "CONVERSION_ARITHMETIC_FAILED", "price_scale_conversions")
            else:
                accepted.append(normalized)
                accepted_indices.append(index)
                if rule is not None:
                    conversions.append(PriceScaleConversionTrace(
                        index, raw.record_id, raw.provenance.source_record_id, rule,
                    ))
        if per_row[index]:
            quarantine.append(QuarantineMetadata(
                raw, tuple(per_row[index]), tuple(dict.fromkeys(issue.code for issue in per_row[index])),
            ))
    accepted_dates: dict[str, set[date]] = defaultdict(set)
    for row in accepted:
        accepted_dates[row.symbol].add(row.trading_date)
    for symbol, sessions in calendar.items():
        for session in sessions:
            if session in observed[symbol] and session not in accepted_dates[symbol]:
                add(None, "MISSING_ACCEPTED_SESSION", symbol=symbol, session=session)
        if grace_valid:
            newest = max(accepted_dates[symbol], default=None)
            lag = sum(newest is None or session > newest for session in sessions)
            if lag > policy.completed_session_grace:
                add(None, "STALE_SERIES", "completed_session_grace", symbol=symbol)
    return SecurityValidationResult(
        originals, supplied, tuple(accepted), tuple(accepted_indices), tuple(issues),
        tuple(quarantine), provider_status, tuple(conversions),
    )


__all__ = [
    "VolumeState",
    "SecurityRecordMetadata", "SecurityValidationPolicy", "SecurityValidationResult",
    "PriceScaleConversionPolicy", "PriceScaleConversionTrace",
    "market_date_at", "validate_security_records",
]
