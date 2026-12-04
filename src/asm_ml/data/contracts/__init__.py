"""Versioned daily data contracts. These objects perform no I/O."""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from re import fullmatch
from types import MappingProxyType

from asm_ml.core.errors import ContractError
from asm_ml.data.lineage import RecordLineage
from asm_ml.data.provenance import ProviderProvenance

SCHEMA_VERSION = "1.0.0"
NORMALIZED_SECURITY_SCHEMA_VERSION = "2.0.0"


class DataStatus(str, Enum):
    UNVALIDATED = "unvalidated"
    VALID = "valid"
    MISSING = "missing"
    INVALID = "invalid"
    UNAVAILABLE = "unavailable"
    QUARANTINED = "quarantined"


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class InstrumentType(str, Enum):
    STOCK = "STOCK"
    INDEX = "INDEX"


_ISO_4217_CURRENCIES = frozenset(
    "AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF BMD BND BOB BOV BRL BSD BTN BWP BYN BZD CAD CDF CHE CHF CHW CLF CLP CNY COP COU CRC CUP CVE CZK DJF DKK DOP DZD EGP ERN ETB EUR FJD FKP GBP GEL GHS GIP GMD GNF GTQ GYD HKD HNL HTG HUF IDR ILS INR IQD IRR ISK JMD JOD JPY KES KGS KHR KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD LSL LYD MAD MDL MGA MKD MMK MNT MOP MRU MUR MVR MWK MXN MXV MYR MZN NAD NGN NIO NOK NPR NZD OMR PAB PEN PGK PHP PKR PLN PYG QAR RON RSD RUB RWF SAR SBD SCR SDG SEK SGD SHP SLE SLL SOS SRD SSP STN SVC SYP SZL THB TJS TMT TND TOP TRY TTD TWD TZS UAH UGX USD USN UYI UYU UYW UZS VED VES VND VUV WST XAF XAG XAU XBA XBB XBC XBD XCD XCG XDR XOF XPD XPF XPT XSU XTS XUA XXX YER ZAR ZMW ZWL".split()
)


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError("INVALID_FIELD", "A non-empty text value is required.", field=name)


def _version(value: object) -> None:
    if value != SCHEMA_VERSION:
        raise ContractError(
            "UNSUPPORTED_SCHEMA_VERSION", "Unsupported daily data schema version.",
            field="schema_version",
        )


def _freeze(value: object) -> object:
    """Defensively freeze JSON-like raw containers without repairing values."""
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ContractError("INVALID_RAW_FIELD", "Raw field names must be strings.")
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool, Decimal, date, datetime)):
        return value
    raise ContractError("UNSUPPORTED_RAW_VALUE", "Raw values must use supported data primitives.")


@dataclass(frozen=True, slots=True)
class RawMarketRecord:
    """Preserve even missing/malformed fields for the explicit validator.

    Standard keys are trading_date, ticker, open, high, low, close, volume,
    adjustment_policy, currency and data_status. Container values are copied
    into immutable containers; malformed primitive values remain uncorrected.
    """

    record_id: str
    fields: Mapping[str, object]
    provenance: ProviderProvenance
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _text(self.record_id, "record_id")
        _version(self.schema_version)
        if not isinstance(self.fields, Mapping):
            raise ContractError("INVALID_RAW_FIELDS", "Raw fields must be a mapping.", field="fields")
        if not isinstance(self.provenance, ProviderProvenance):
            raise ContractError("INVALID_PROVENANCE", "Typed provider provenance is required.")
        object.__setattr__(self, "fields", _freeze(self.fields))


@dataclass(frozen=True, slots=True)
class NormalizedDailyMarketRecord:
    """A valid daily observation; no missing price is filled or fabricated.

    Ticker membership and source permission are supplied by configuration at
    validation time, not hard-coded here. Unknown adjustment remains explicit.
    """

    trading_date: date
    ticker: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    provenance: ProviderProvenance
    adjustment_policy: str = "unknown"
    currency: str = "VND"
    data_status: DataStatus = DataStatus.VALID
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _version(self.schema_version)
        if not isinstance(self.trading_date, date) or isinstance(self.trading_date, datetime):
            raise ContractError("INVALID_DATE", "A trading date is required.", field="trading_date")
        if not isinstance(self.ticker, str) or fullmatch(r"[A-Z][A-Z0-9]{0,19}", self.ticker) is None:
            raise ContractError("INVALID_TICKER", "Ticker must be a canonical symbol.", field="ticker")
        if not isinstance(self.provenance, ProviderProvenance):
            raise ContractError("INVALID_PROVENANCE", "Typed provider provenance is required.")
        for name in ("open", "high", "low", "close", "volume"):
            value = getattr(self, name)
            if not isinstance(value, Decimal) or not value.is_finite():
                raise ContractError("INVALID_NUMBER", "Finite Decimal values are required.", field=name)
            if (name == "volume" and value < 0) or (name != "volume" and value <= 0):
                raise ContractError("INVALID_NUMBER", "Price or volume is outside its valid range.", field=name)
        if not (self.low <= self.open <= self.high and self.low <= self.close <= self.high):
            raise ContractError("INVALID_OHLC", "Prices violate daily OHLC relationships.")
        _text(self.adjustment_policy, "adjustment_policy")
        if not isinstance(self.currency, str) or fullmatch(r"[A-Z]{3}", self.currency) is None:
            raise ContractError("INVALID_CURRENCY", "Currency must be a three-letter code.", field="currency")
        if self.data_status is not DataStatus.VALID:
            raise ContractError("INVALID_DATA_STATUS", "Only valid records may be normalized.", field="data_status")

    @property
    def source(self) -> str:
        return self.provenance.provider_id

    @property
    def retrieved_at(self) -> datetime:
        return self.provenance.retrieved_at

    @property
    def available_at(self) -> datetime | None:
        return self.provenance.available_at


@dataclass(frozen=True, slots=True)
class NormalizedDailySecurityRecord:
    """Provider-neutral daily security record, schema 2.0.0.

    This version is additive: schema 1.0.0 remains available unchanged.
    Exchange provenance is an explicit evidence reference. Stock currency must
    be a known ISO 4217 alpha-3 code; indices carry no currency unless a later
    contract explicitly models sourced index units.
    """

    trading_date: date
    symbol: str
    instrument_type: InstrumentType
    exchange: str
    exchange_evidence: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    currency: str | None
    provenance: ProviderProvenance
    adjustment_policy: str
    schema_version: str = NORMALIZED_SECURITY_SCHEMA_VERSION
    lineage: RecordLineage | None = None

    def __post_init__(self) -> None:
        if self.schema_version != NORMALIZED_SECURITY_SCHEMA_VERSION:
            raise ContractError(
                "UNSUPPORTED_SCHEMA_VERSION", "Unsupported normalized security schema version.",
                field="schema_version",
            )
        if not isinstance(self.trading_date, date) or isinstance(self.trading_date, datetime):
            raise ContractError("INVALID_DATE", "A trading date is required.", field="trading_date")
        if not isinstance(self.symbol, str) or fullmatch(r"[A-Z][A-Z0-9]{0,19}", self.symbol) is None:
            raise ContractError("INVALID_SYMBOL", "Symbol must be a canonical uppercase value.", field="symbol")
        if not isinstance(self.instrument_type, InstrumentType):
            raise ContractError("INVALID_INSTRUMENT_TYPE", "STOCK or INDEX is required.", field="instrument_type")
        _text(self.exchange, "exchange")
        _text(self.exchange_evidence, "exchange_evidence")
        if not isinstance(self.provenance, ProviderProvenance):
            raise ContractError("INVALID_PROVENANCE", "Typed provider provenance is required.")
        for name in ("open", "high", "low", "close", "volume"):
            value = getattr(self, name)
            if not isinstance(value, Decimal) or not value.is_finite():
                raise ContractError("INVALID_NUMBER", "Finite Decimal values are required.", field=name)
            if (name == "volume" and value < 0) or (name != "volume" and value <= 0):
                raise ContractError("INVALID_NUMBER", "Price or volume is outside its valid range.", field=name)
        if not (self.low <= self.open <= self.high and self.low <= self.close <= self.high):
            raise ContractError("INVALID_OHLC", "Prices violate daily OHLC relationships.")
        if self.instrument_type is InstrumentType.STOCK:
            if not isinstance(self.currency, str) or self.currency not in _ISO_4217_CURRENCIES:
                raise ContractError("INVALID_CURRENCY", "Stock currency must be an ISO 4217 alpha-3 code.", field="currency")
        elif self.currency is not None:
            raise ContractError("INVALID_CURRENCY", "Index currency must remain unset unless a separate unit contract is approved.", field="currency")
        _text(self.adjustment_policy, "adjustment_policy")
        if self.lineage is not None:
            if not isinstance(self.lineage, RecordLineage):
                raise ContractError("INVALID_RECORD_LINEAGE", "Record lineage must be typed or explicitly absent.")
            identity = self.lineage.identity
            expected = {"provider_id": self.source, "symbol": self.symbol,
                        "instrument_type": self.instrument_type.value, "exchange": self.exchange,
                        "currency": self.currency, "adjustment_policy": self.adjustment_policy}
            if any(getattr(identity, name) is not None and getattr(identity, name) != value
                   for name, value in expected.items()):
                raise ContractError("INVALID_RECORD_LINEAGE", "Normalized record conflicts with its source identity.")
            if (self.lineage.trading_date is not None and self.lineage.trading_date != self.trading_date
                    or self.lineage.provenance is not None and self.lineage.provenance != self.provenance):
                raise ContractError("INVALID_RECORD_LINEAGE", "Normalized record conflicts with its retained provenance/session.")

    @property
    def source(self) -> str:
        return self.provenance.provider_id

    @property
    def retrieved_at(self) -> datetime:
        return self.provenance.retrieved_at

    @property
    def available_at(self) -> datetime | None:
        return self.provenance.available_at

    @property
    def lineage_status(self) -> str:
        return "UNKNOWN" if self.lineage is None else self.lineage.completeness

    @property
    def lineage_digest(self) -> str | None:
        return None if self.lineage is None else self.lineage.content_digest


@dataclass(frozen=True, slots=True)
class DataQualityIssue:
    record_index: int | None
    record_id: str | None
    code: str
    severity: Severity
    message: str
    field: str | None = None
    ticker: str | None = None
    trading_date: date | None = None
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _version(self.schema_version)
        if self.record_index is not None and (
            type(self.record_index) is not int or self.record_index < 0
        ):
            raise ContractError("INVALID_RECORD_INDEX", "Record index must be non-negative.")
        for name in ("code", "message"):
            _text(getattr(self, name), name)
        for name in ("record_id", "field", "ticker"):
            if getattr(self, name) is not None:
                _text(getattr(self, name), name)
        if not isinstance(self.severity, Severity):
            raise ContractError("INVALID_SEVERITY", "An explicit severity is required.")
        if self.trading_date is not None and (
            not isinstance(self.trading_date, date) or isinstance(self.trading_date, datetime)
        ):
            raise ContractError("INVALID_DATE", "Issue trading date must be a date when known.")


@dataclass(frozen=True, slots=True)
class QuarantineMetadata:
    """In-memory reference and reasons only; does not write a quarantine file."""

    raw_record: RawMarketRecord
    issues: tuple[DataQualityIssue, ...]
    reason_codes: tuple[str, ...]
    data_status: DataStatus = DataStatus.QUARANTINED
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _version(self.schema_version)
        if not isinstance(self.raw_record, RawMarketRecord):
            raise ContractError("INVALID_RAW_RECORD", "Quarantine must retain the raw record reference.")
        issues = tuple(self.issues)
        reasons = tuple(self.reason_codes)
        if not issues or not all(isinstance(issue, DataQualityIssue) for issue in issues):
            raise ContractError("MISSING_QUARANTINE_ISSUES", "Quarantine requires structured issues.")
        if not reasons or not all(isinstance(code, str) and code for code in reasons):
            raise ContractError("MISSING_QUARANTINE_REASON", "Quarantine requires reason codes.")
        if not set(reasons).issubset({issue.code for issue in issues}):
            raise ContractError("INVALID_QUARANTINE_REASON", "Every reason must reference a recorded issue.")
        if self.data_status is not DataStatus.QUARANTINED:
            raise ContractError("INVALID_DATA_STATUS", "Quarantine must have quarantined status.")
        object.__setattr__(self, "issues", issues)
        object.__setattr__(self, "reason_codes", reasons)


__all__ = [
    "SCHEMA_VERSION", "NORMALIZED_SECURITY_SCHEMA_VERSION", "InstrumentType",
    "DataStatus", "Severity", "RawMarketRecord", "NormalizedDailyMarketRecord",
    "NormalizedDailySecurityRecord", "DataQualityIssue", "QuarantineMetadata",
]
