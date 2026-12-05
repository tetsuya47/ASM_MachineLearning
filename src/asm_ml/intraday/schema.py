"""Additive synthetic Intraday boundaries; existing candle contracts are reused.

Raw wrappers intentionally retain malformed fields and conflicting declarations
so the quality validator can reject/quarantine them with their source evidence.
Nothing here discovers data, calendars, providers or production permission.
"""

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from re import fullmatch

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import RawMarketRecord, Severity
from asm_ml.data.lineage import RecordLineage, SourceSeriesIdentity
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.readiness.evidence import canonical_digest
from .contracts import CandleInterval, IntradayCandle


SCHEMA_VERSION = "intraday-market-data-v1"


def _fail(code, message, field_name=None):
    raise ContractError(code, message, field=field_name)


def _identifier(value):
    return type(value) is str and fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", value) is not None


def _symbol(value):
    return type(value) is str and fullmatch(r"[A-Z][A-Z0-9]{0,19}", value) is not None


def _digest(value):
    return type(value) is str and fullmatch(r"[0-9a-f]{64}", value) is not None


def _utc(value, name):
    try:
        if type(value) is datetime and value.tzinfo is not None and value.utcoffset() is not None:
            return value.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        pass
    _fail("INVALID_INTRADAY_TIMESTAMP", "An explicit timezone-aware instant is required.", name)


def _checked_lineage(value):
    if type(value) is not RecordLineage or type(value.identity) is not SourceSeriesIdentity:
        _fail("INVALID_INTRADAY_PROVENANCE", "An exact source lineage and identity are required.")
    identity = replace(value.identity)
    if identity.content_digest != value.identity.content_digest or type(value.provenance) is not ProviderProvenance:
        _fail("INVALID_INTRADAY_PROVENANCE", "Source lineage must retain typed original provider evidence.")
    checked = replace(value, identity=identity, provenance=replace(value.provenance))
    if checked.content_digest != value.content_digest:
        _fail("INTRADAY_PROVENANCE_CHANGED", "Source lineage no longer matches its recorded binding.")
    return checked


class IntradayProviderStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"
    BLOCKED = "BLOCKED"
    UNVERIFIED = "UNVERIFIED"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"


class RecordDisposition(str, Enum):
    VALID = "VALID"
    WARNING = "WARNING"
    QUARANTINED = "QUARANTINED"
    REJECTED = "REJECTED"


@dataclass(frozen=True, slots=True)
class IntradayRequest:
    request_id: str
    provider_id: str
    symbols: tuple[str, ...]
    interval: CandleInterval
    session_id: str
    start: datetime
    end: datetime
    cutoff: datetime
    max_records: int = 10_000
    evidence_class: EvidenceClass = EvidenceClass.SYNTHETIC
    schema_version: str = SCHEMA_VERSION
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (self.schema_version != SCHEMA_VERSION
                or any(not _identifier(getattr(self, name)) for name in ("request_id", "provider_id", "session_id"))
                or type(self.interval) is not CandleInterval
                or not isinstance(self.symbols, (tuple, list)) or not 1 <= len(self.symbols) <= 100
                or any(not _symbol(symbol) for symbol in self.symbols)
                or len(set(self.symbols)) != len(self.symbols)
                or type(self.max_records) is not int or not 1 <= self.max_records <= 100_000
                or self.evidence_class is not EvidenceClass.SYNTHETIC):
            _fail("INVALID_INTRADAY_REQUEST", "A bounded explicit synthetic Intraday request is required.")
        object.__setattr__(self, "symbols", tuple(self.symbols))
        for name in ("start", "end", "cutoff"):
            object.__setattr__(self, name, _utc(getattr(self, name), name))
        if not self.start < self.end or self.cutoff < self.start:
            _fail("INVALID_INTRADAY_REQUEST", "Request bounds and cutoff must define a nonempty observable scope.")
        object.__setattr__(self, "content_digest", canonical_digest({
            name: getattr(self, name) for name in self.__dataclass_fields__ if name != "content_digest"
        }))


@dataclass(frozen=True, slots=True)
class IntradayProvenance:
    lineage: RecordLineage
    session_id: str
    source_timezone: str
    exchange_evidence: str
    schema_version: str = SCHEMA_VERSION
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (self.schema_version != SCHEMA_VERSION or not _identifier(self.session_id)
                or type(self.source_timezone) is not str or not 1 <= len(self.source_timezone) <= 128
                or self.source_timezone != self.source_timezone.strip()
                or type(self.exchange_evidence) is not str or not 1 <= len(self.exchange_evidence) <= 1024
                or not self.exchange_evidence.strip()):
            _fail("INVALID_INTRADAY_PROVENANCE", "Explicit session, source timezone and exchange evidence are required.")
        object.__setattr__(self, "lineage", _checked_lineage(self.lineage))
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "lineage": self.lineage,
            "session_id": self.session_id, "source_timezone": self.source_timezone,
            "exchange_evidence": self.exchange_evidence,
        }))

    @property
    def source(self):
        return self.lineage.provenance

    @property
    def identity(self):
        return self.lineage.identity


@dataclass(frozen=True, slots=True)
class IntradayRawRecord:
    raw: RawMarketRecord
    provenance: IntradayProvenance
    schema_version: str = SCHEMA_VERSION
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (self.schema_version != SCHEMA_VERSION or type(self.raw) is not RawMarketRecord
                or type(self.provenance) is not IntradayProvenance
                or type(self.raw.record_id) is not str or not 1 <= len(self.raw.record_id) <= 256):
            _fail("INVALID_INTRADAY_RAW_RECORD", "An immutable raw record and Intraday source sidecar are required.")
        object.__setattr__(self, "raw", replace(self.raw, provenance=replace(self.raw.provenance)))
        object.__setattr__(self, "provenance", replace(self.provenance))
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "raw": self.raw,
            "provenance": self.provenance.content_digest,
        }))

    @property
    def fields(self):
        return self.raw.fields

    @property
    def record_id(self):
        return self.raw.record_id


def checked_raw_record(value):
    if type(value) is not IntradayRawRecord:
        _fail("INVALID_INTRADAY_RAW_RECORD", "A typed Intraday raw record is required.")
    checked = replace(value)
    if checked.content_digest != value.content_digest or checked.provenance.content_digest != value.provenance.content_digest:
        _fail("INTRADAY_RAW_BINDING_CHANGED", "The retained raw source no longer matches its recorded binding.")
    return checked


@dataclass(frozen=True, slots=True)
class NormalizedIntradayRecord:
    candle: IntradayCandle
    provenance: IntradayProvenance
    raw_record: IntradayRawRecord
    normalized_fields: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (self.schema_version != SCHEMA_VERSION or type(self.candle) is not IntradayCandle
                or type(self.provenance) is not IntradayProvenance
                or not isinstance(self.normalized_fields, (tuple, list))
                or any(type(name) is not str or not name or len(name) > 128 for name in self.normalized_fields)
                or len(set(self.normalized_fields)) != len(self.normalized_fields)):
            _fail("INVALID_INTRADAY_NORMALIZED_RECORD", "A closed candle with its original raw source is required.")
        raw = checked_raw_record(self.raw_record)
        provenance = replace(self.provenance)
        candle = replace(self.candle, provenance=replace(self.candle.provenance))
        if provenance != raw.provenance or candle.provenance != provenance.source:
            _fail("INTRADAY_PROVENANCE_CONFLICT", "Normalized observations must retain their exact original provider source.")
        identity, lineage = provenance.identity, provenance.lineage
        if (identity.symbol != candle.symbol or identity.interval != candle.interval.value
                or identity.source_resolution != candle.interval.value
                or identity.provider_id != candle.provenance.provider_id
                or identity.instrument_type != candle.instrument_type.value
                or identity.exchange != candle.exchange or identity.currency != candle.currency
                or identity.adjustment_policy != candle.adjustment_policy
                or lineage.event_time is not None and lineage.event_time != candle.start):
            _fail("INTRADAY_PROVENANCE_CONFLICT", "Source identity must match the exact normalized Intraday series.")
        from .normalization import _decimal, _interval, _timestamp, _normalization_changes, REQUIRED_FIELDS
        fields = raw.fields
        if (any(name not in fields for name in REQUIRED_FIELDS)
                or any(name not in (*REQUIRED_FIELDS, "provider_id") for name in fields)
                or type(fields["symbol"]) is not str or fields["symbol"].strip().upper() != candle.symbol
                or _interval(fields["interval"]) is not candle.interval
                or _timestamp(fields["event_time"], "event_time") != candle.start
                or _timestamp(fields["end_time"], "end_time") != candle.end
                or fields["closed"] is not True or fields["session_id"] != provenance.session_id
                or fields["timezone"] != provenance.source_timezone
                or any(_decimal(fields[name], name) != getattr(candle, name)
                       for name in ("open", "high", "low", "close", "volume"))
                or tuple(self.normalized_fields) != _normalization_changes(fields, provenance.source_timezone)
                or lineage.raw_record_id is not None and lineage.raw_record_id != raw.record_id
                or lineage.raw_record_digest is not None and lineage.raw_record_digest != canonical_digest(raw.raw)):
            _fail("INTRADAY_RAW_BINDING_CHANGED", "Normalized values and transformation evidence must bind the retained original raw input.")
        object.__setattr__(self, "raw_record", raw)
        object.__setattr__(self, "provenance", provenance)
        object.__setattr__(self, "candle", candle)
        object.__setattr__(self, "normalized_fields", tuple(self.normalized_fields))
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "candle": candle,
            "provenance": provenance.content_digest, "raw": raw.content_digest,
            "normalized_fields": self.normalized_fields,
        }))

    @property
    def key(self):
        return self.candle.symbol, self.candle.interval, self.candle.start

    @property
    def session_id(self):
        return self.provenance.session_id

    @property
    def event_time(self):
        return self.candle.start

    @property
    def source_lineage(self):
        return self.provenance.lineage


@dataclass(frozen=True, slots=True)
class IntradayBatch:
    provider_id: str
    status: IntradayProviderStatus
    records: tuple[IntradayRawRecord, ...]
    request_id: str
    evidence_class: EvidenceClass = EvidenceClass.SYNTHETIC
    schema_version: str = SCHEMA_VERSION
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (self.schema_version != SCHEMA_VERSION or not _identifier(self.provider_id)
                or not _identifier(self.request_id) or type(self.status) is not IntradayProviderStatus
                or not isinstance(self.records, (tuple, list)) or len(self.records) > 100_000
                or self.evidence_class is not EvidenceClass.SYNTHETIC
                or self.status is not IntradayProviderStatus.AVAILABLE and self.records):
            _fail("INVALID_INTRADAY_BATCH", "A bounded explicit synthetic Intraday provider batch is required.")
        records = tuple(checked_raw_record(record) for record in self.records)
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "provider_id": self.provider_id,
            "status": self.status, "request_id": self.request_id,
            "records": tuple(record.content_digest for record in records), "evidence_class": self.evidence_class,
        }))


@dataclass(frozen=True, slots=True)
class IntradayIssue:
    code: str
    severity: Severity
    message: str
    record_index: int | None = None
    record_id: str | None = None
    field: str | None = None
    symbol: str | None = None
    event_time: datetime | None = None

    def __post_init__(self):
        if (not _identifier(self.code) or type(self.severity) is not Severity
                or type(self.message) is not str or not self.message.strip() or len(self.message) > 1024
                or self.record_index is not None and (type(self.record_index) is not int or self.record_index < 0)
                or any(value is not None and (type(value) is not str or not value or len(value) > 256)
                       for value in (self.record_id, self.field, self.symbol))):
            _fail("INVALID_INTRADAY_ISSUE", "Structured bounded quality findings are required.")
        if self.event_time is not None:
            object.__setattr__(self, "event_time", _utc(self.event_time, "event_time"))


@dataclass(frozen=True, slots=True)
class IntradayRecordOutcome:
    raw_record: IntradayRawRecord
    disposition: RecordDisposition
    normalized: NormalizedIntradayRecord | None
    issues: tuple[IntradayIssue, ...]

    def __post_init__(self):
        raw = checked_raw_record(self.raw_record)
        if (type(self.disposition) is not RecordDisposition or not isinstance(self.issues, (tuple, list))
                or any(type(issue) is not IntradayIssue for issue in self.issues)):
            _fail("INVALID_INTRADAY_OUTCOME", "A typed raw outcome and explicit quality findings are required.")
        issues = tuple(replace(issue) for issue in self.issues)
        admitted = self.disposition in (RecordDisposition.VALID, RecordDisposition.WARNING)
        if (admitted and type(self.normalized) is not NormalizedIntradayRecord
                or not admitted and (self.normalized is not None or not issues)
                or admitted and any(issue.severity is Severity.ERROR for issue in issues)
                or self.disposition is RecordDisposition.WARNING and not any(issue.severity is Severity.WARNING for issue in issues)
                or self.disposition is RecordDisposition.VALID and any(issue.severity is Severity.WARNING for issue in issues)):
            _fail("INVALID_INTRADAY_OUTCOME", "Outcome status must agree with admitted data and issue severity.")
        normalized = None if self.normalized is None else replace(self.normalized)
        if normalized is not None and (normalized.raw_record.content_digest != raw.content_digest
                                       or normalized.content_digest != self.normalized.content_digest):
            _fail("INVALID_INTRADAY_OUTCOME", "Admitted observations must bind their original raw input.")
        object.__setattr__(self, "raw_record", raw)
        object.__setattr__(self, "normalized", normalized)
        object.__setattr__(self, "issues", issues)


@dataclass(frozen=True, slots=True)
class IntradayQualityReport:
    request: IntradayRequest
    outcomes: tuple[IntradayRecordOutcome, ...]
    issues: tuple[IntradayIssue, ...]
    batch_digest: str
    calendar_digest: str
    expected_count: int
    missing: tuple[tuple[str, datetime], ...]
    freshness: tuple[tuple[str, object], ...]
    schema_version: str = SCHEMA_VERSION
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (self.schema_version != SCHEMA_VERSION or type(self.request) is not IntradayRequest
                or not _digest(self.batch_digest) or not _digest(self.calendar_digest)
                or type(self.expected_count) is not int or not 0 <= self.expected_count <= 10_000_000
                or not isinstance(self.outcomes, (tuple, list)) or len(self.outcomes) > self.request.max_records
                or any(type(outcome) is not IntradayRecordOutcome for outcome in self.outcomes)
                or not isinstance(self.issues, (tuple, list)) or any(type(issue) is not IntradayIssue for issue in self.issues)
                or not isinstance(self.missing, (tuple, list)) or not isinstance(self.freshness, (tuple, list))):
            _fail("INVALID_INTRADAY_QUALITY_REPORT", "An explicitly scoped synthetic quality report is required.")
        request = replace(self.request)
        if request.content_digest != self.request.content_digest:
            _fail("INVALID_INTRADAY_QUALITY_REPORT", "The retained request no longer matches its recorded scope.")
        outcomes, issues = tuple(replace(outcome) for outcome in self.outcomes), tuple(replace(issue) for issue in self.issues)
        issue_set = set(issues)
        if any(issue not in issue_set for outcome in outcomes for issue in outcome.issues):
            _fail("INVALID_INTRADAY_QUALITY_REPORT", "The report must retain every individual outcome finding.")
        missing = []
        for item in self.missing:
            if not isinstance(item, (tuple, list)) or len(item) != 2 or item[0] not in request.symbols:
                _fail("INVALID_INTRADAY_QUALITY_REPORT", "Missing intervals must identify requested symbols and instants.")
            missing.append((item[0], _utc(item[1], "missing")))
        if tuple(missing) != tuple(sorted(set(missing))):
            _fail("INVALID_INTRADAY_QUALITY_REPORT", "Missing interval identities must be unique and canonical.")
        if len(missing) > self.expected_count:
            _fail("INVALID_INTRADAY_QUALITY_REPORT", "Missing intervals cannot exceed the declared expected scope.")
        from .freshness import IntradayFreshness
        freshness = []
        for item in self.freshness:
            if (not isinstance(item, (tuple, list)) or len(item) != 2 or item[0] not in request.symbols
                    or type(item[1]) is not IntradayFreshness):
                _fail("INVALID_INTRADAY_QUALITY_REPORT", "Latest-source freshness must use its supported typed assessment.")
            assessment = replace(item[1])
            if assessment.content_digest != item[1].content_digest:
                _fail("INVALID_INTRADAY_QUALITY_REPORT", "Retained freshness no longer matches its original source clocks.")
            freshness.append((item[0], assessment))
        if len({symbol for symbol, _ in freshness}) != len(freshness):
            _fail("INVALID_INTRADAY_QUALITY_REPORT", "A requested symbol can have only one latest freshness assessment.")
        for name, value in (("request", request), ("outcomes", outcomes), ("issues", issues),
                            ("missing", tuple(missing)), ("freshness", tuple(freshness))):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "request": request.content_digest,
            "outcomes": outcomes, "issues": issues, "batch_digest": self.batch_digest,
            "calendar_digest": self.calendar_digest, "expected_count": self.expected_count,
            "missing": tuple(missing), "freshness": tuple((symbol, item.content_digest) for symbol, item in freshness),
        }))

    @property
    def status(self):
        if any(outcome.disposition is RecordDisposition.REJECTED for outcome in self.outcomes):
            return RecordDisposition.REJECTED
        if (any(outcome.disposition is RecordDisposition.QUARANTINED for outcome in self.outcomes)
                or any(issue.severity is Severity.ERROR for issue in self.issues)):
            return RecordDisposition.QUARANTINED
        return RecordDisposition.WARNING if any(issue.severity is Severity.WARNING for issue in self.issues) else RecordDisposition.VALID

    @property
    def accepted(self):
        return tuple(outcome.normalized for outcome in self.outcomes if outcome.normalized is not None)

    @property
    def quarantined(self):
        return tuple(outcome for outcome in self.outcomes if outcome.disposition is RecordDisposition.QUARANTINED)

    @property
    def rejected(self):
        return tuple(outcome for outcome in self.outcomes if outcome.disposition is RecordDisposition.REJECTED)

    @property
    def real_readiness_eligible(self):
        return False


__all__ = ["IntradayProviderStatus", "IntradayRequest", "IntradayProvenance", "IntradayRawRecord",
           "NormalizedIntradayRecord", "IntradayBatch", "RecordDisposition", "IntradayIssue",
           "IntradayRecordOutcome", "IntradayQualityReport"]
