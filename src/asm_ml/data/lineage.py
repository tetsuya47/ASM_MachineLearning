"""Immutable in-memory source lineage; no provider, validation or readiness I/O.

Digests bind supplied values and references, never authenticate them. COMPLETE
means the declared bindings are present, not permission or dataset acceptance.
Missing facts remain None; a date never manufactures an event timestamp.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from hashlib import sha256
import json
from re import fullmatch
from types import MappingProxyType

from asm_ml.core.errors import ContractError
from asm_ml.data.provenance import ProviderProvenance


LINEAGE_SCHEMA_VERSION = "1.0.0"
SERIES_IDENTITY_FIELDS = (
    "provider_id", "service_id", "symbol", "source_symbol", "instrument_type",
    "exchange", "currency", "price_unit", "price_scale", "volume_unit",
    "adjustment_policy", "adjustment_version", "mapping_version",
    "normalization_version", "vintage_id", "interval", "source_resolution",
)
_UNKNOWN = frozenset({
    "unknown", "unverified", "pending", "owner_decision_required", "not_verifiable",
    "not_available", "not_supplied", "unavailable", "missing", "none", "null",
    "na", "n/a", "n.a.", "tbd", "todo", "placeholder", "?", "??", "-", "--",
})


def _invalid(message, name=None):
    raise ContractError("INVALID_RECORD_LINEAGE", message, field=name)


def _known(value):
    if not isinstance(value, str) or not value.strip():
        return False
    text = value.strip().casefold()
    token = text.replace("-", "_").replace(" ", "_")
    return (token not in _UNKNOWN and text not in _UNKNOWN
            and token.split("_", 1)[0] not in {"todo", "tbd", "placeholder"}
            and not text.startswith(("todo:", "tbd:", "placeholder:"))
            and not (text.startswith(("<", "${", "{{", "["))
                     and text.endswith((">", "}", "]"))))


def _utc(value, name):
    if value is None:
        return None
    try:
        if not isinstance(value, datetime) or value.utcoffset() is None:
            _invalid("Lineage timestamps must be explicit timezone-aware instants.", name)
        return value.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        _invalid("Lineage timestamps must be explicit timezone-aware instants.", name)


def _snapshot(value):
    if isinstance(value, Enum):
        return _snapshot(value.value)
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            _invalid("Lineage metadata requires string keys.")
        return MappingProxyType({key: _snapshot(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_snapshot(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_snapshot(item) for item in value)
    if isinstance(value, datetime):
        return _utc(value, "metadata")
    if value is None or type(value) in (str, bool, int, float, date) or isinstance(value, Decimal):
        return value
    _invalid("Lineage metadata contains an unsupported value.")


def _canonical(value):
    """Typed numeric/time representation without fixed-point expansion."""
    if isinstance(value, Enum):
        return _canonical(value.value)
    if value is None:
        return ["null"]
    if type(value) is bool:
        return ["bool", value]
    if type(value) is int:
        try:
            return ["int", str(value)]
        except ValueError:
            _invalid("Lineage integer exceeds representation limits.")
    if type(value) is float:
        return ["float", value.hex()]
    if isinstance(value, Decimal):
        parts = value.as_tuple()
        return ["decimal", parts.sign, "".join(map(str, parts.digits)), parts.exponent]
    if isinstance(value, datetime):
        return ["datetime", _utc(value, "metadata").isoformat(timespec="microseconds")]
    if type(value) is date:
        return ["date", value.isoformat()]
    if type(value) is str:
        return ["str", value]
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            _invalid("Lineage digest mappings require string keys.")
        return ["map", [[key, _canonical(value[key])] for key in sorted(value)]]
    if isinstance(value, (tuple, list)):
        return ["sequence", [_canonical(item) for item in value]]
    if isinstance(value, (set, frozenset)):
        children = [_canonical(item) for item in value]
        return ["set", sorted(children, key=lambda item: json.dumps(item, sort_keys=True))]
    if isinstance(value, ProviderProvenance):
        return _canonical({item.name: getattr(value, item.name) for item in fields(value)})
    _invalid("Unsupported value in lineage digest.")


def lineage_digest(value):
    """Hash only explicit supported in-memory values; never a path/reference."""
    try:
        encoded = json.dumps(_canonical(value), ensure_ascii=False, allow_nan=False,
                             sort_keys=True, separators=(",", ":")).encode("utf-8")
        return sha256(encoded).hexdigest()
    except (RecursionError, OverflowError, ValueError):
        _invalid("Lineage value cannot be represented safely.")


def _display(value):
    if isinstance(value, Enum):
        return _display(value.value)
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime):
        return _utc(value, "metadata").isoformat(timespec="microseconds").replace("+00:00", "Z")
    if type(value) is date:
        return value.isoformat()
    if isinstance(value, Mapping):
        return {key: _display(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_display(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_display(item) for item in sorted(value, key=lineage_digest)]
    if isinstance(value, ProviderProvenance):
        return _display({item.name: getattr(value, item.name) for item in fields(value)})
    if type(value) is float:
        return _canonical(value)
    return value


@dataclass(frozen=True, slots=True)
class SourceSeriesIdentity:
    """The exact named 17-field source identity, including original units."""

    provider_id: str | None = None
    service_id: str | None = None
    symbol: str | None = None
    source_symbol: str | None = None
    instrument_type: str | None = None
    exchange: str | None = None
    currency: str | None = None
    price_unit: str | None = None
    price_scale: Decimal | None = None
    volume_unit: str | None = None
    adjustment_policy: str | None = None
    adjustment_version: str | None = None
    mapping_version: str | None = None
    normalization_version: str | None = None
    vintage_id: str | None = None
    interval: str | None = None
    source_resolution: str | None = None
    schema_version: str = LINEAGE_SCHEMA_VERSION
    content_digest: str = field(init=False)

    def __post_init__(self):
        if self.schema_version != LINEAGE_SCHEMA_VERSION:
            _invalid("Unsupported source identity schema.", "schema_version")
        for name in SERIES_IDENTITY_FIELDS:
            value = getattr(self, name)
            if isinstance(value, Enum):
                value = value.value
                object.__setattr__(self, name, value)
            if name == "price_scale":
                if value is not None and (not isinstance(value, Decimal) or not value.is_finite() or value <= 0):
                    _invalid("Source price scale must be a positive finite Decimal or unknown.", name)
            elif value is not None and (type(value) is not str or not value.strip()):
                _invalid("Source identity fields must be explicit text or unknown.", name)
        if self.instrument_type not in (None, "STOCK", "INDEX"):
            _invalid("Source identity instrument type must be STOCK, INDEX or unknown.", "instrument_type")
        object.__setattr__(self, "content_digest", lineage_digest(self._payload()))

    def _payload(self):
        return {"schema_version": self.schema_version,
                **{name: getattr(self, name) for name in SERIES_IDENTITY_FIELDS}}

    @property
    def series_identity(self):
        return tuple(getattr(self, name) for name in SERIES_IDENTITY_FIELDS)

    @property
    def completeness(self):
        for name in SERIES_IDENTITY_FIELDS:
            value = getattr(self, name)
            if name == "currency" and self.instrument_type == "INDEX" and value is None:
                continue
            if value is None or name != "price_scale" and not _known(value):
                return "PARTIAL"
        return "COMPLETE"

    def to_dict(self):
        return {**_display(self._payload()), "content_digest": self.content_digest,
                "completeness": self.completeness}


@dataclass(frozen=True, slots=True)
class RecordLineage:
    """Record identity, original provenance and declared transformation evidence."""

    identity: SourceSeriesIdentity
    raw_record_id: str | None = None
    raw_record_digest: str | None = None
    provenance: ProviderProvenance | None = None
    trading_date: date | None = None
    validation_version: str | None = None
    event_time: datetime | None = None
    finalized_at: datetime | None = None
    evidence: Mapping[str, object] = field(default_factory=dict)
    transformation: Mapping[str, object] = field(default_factory=dict)
    schema_version: str = LINEAGE_SCHEMA_VERSION
    content_digest: str = field(init=False)

    def __post_init__(self):
        if self.schema_version != LINEAGE_SCHEMA_VERSION or not isinstance(self.identity, SourceSeriesIdentity):
            _invalid("A supported typed source identity is required.")
        for name in ("raw_record_id", "validation_version"):
            value = getattr(self, name)
            if value is not None and (type(value) is not str or not value.strip()):
                _invalid("Lineage identifiers must be explicit text or unknown.", name)
        if self.raw_record_digest is not None and (
                type(self.raw_record_digest) is not str or fullmatch(r"[a-f0-9]{64}", self.raw_record_digest) is None):
            _invalid("Raw record binding must be a SHA-256 digest or unknown.", "raw_record_digest")
        if self.trading_date is not None and type(self.trading_date) is not date:
            _invalid("Lineage session must be a date or unknown.", "trading_date")
        for name in ("event_time", "finalized_at"):
            object.__setattr__(self, name, _utc(getattr(self, name), name))
        if self.provenance is not None:
            if not isinstance(self.provenance, ProviderProvenance):
                _invalid("Lineage provenance must be typed or unknown.", "provenance")
            if self.identity.provider_id is not None and self.identity.provider_id != self.provenance.provider_id:
                _invalid("Lineage provider must match its provenance.", "provenance")
            object.__setattr__(self, "provenance", replace(
                self.provenance, retrieved_at=_utc(self.provenance.retrieved_at, "retrieved_at"),
                available_at=_utc(self.provenance.available_at, "available_at"),
            ))
        for name in ("evidence", "transformation"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                _invalid("Lineage evidence and transformations must be mappings.", name)
            try:
                snapshot = _snapshot(value)
            except (RecursionError, TypeError, OverflowError):
                _invalid("Lineage metadata cannot be represented safely.", name)
            object.__setattr__(self, name, snapshot)
        object.__setattr__(self, "content_digest", lineage_digest(self._payload()))

    def _payload(self):
        return {"identity": self.identity._payload(), **{
            item.name: getattr(self, item.name) for item in fields(self)
            if item.name not in {"identity", "content_digest"}
        }}

    @property
    def completeness(self):
        return "COMPLETE" if (
            self.identity.completeness == "COMPLETE" and _known(self.raw_record_id)
            and self.raw_record_digest is not None and self.provenance is not None
            and self.provenance.available_at is not None
            and _known(self.provenance.availability_basis)
            and _known(self.provenance.availability_evidence)
            and self.trading_date is not None and _known(self.validation_version)
            and self.finalized_at is not None and bool(self.evidence) and bool(self.transformation)
        ) else "PARTIAL"

    def to_dict(self):
        return {**_display(self._payload()), "content_digest": self.content_digest,
                "completeness": self.completeness}


@dataclass(frozen=True, slots=True)
class SourceLineageCatalog:
    """Full dependency closure, retaining explicit None for legacy records."""

    entries: Mapping[tuple[str, date], RecordLineage | None]
    schema_version: str = LINEAGE_SCHEMA_VERSION
    content_digest: str = field(init=False)

    def __post_init__(self):
        if self.schema_version != LINEAGE_SCHEMA_VERSION or not isinstance(self.entries, Mapping):
            _invalid("A supported explicit lineage catalog mapping is required.")
        copied = {}
        for key, value in self.entries.items():
            if (not isinstance(key, tuple) or len(key) != 2 or type(key[0]) is not str
                    or not key[0].strip() or type(key[1]) is not date
                    or value is not None and not isinstance(value, RecordLineage)):
                _invalid("Catalog keys must identify a symbol/session and values typed lineage or None.")
            if value is not None and (
                value.identity.symbol is not None and value.identity.symbol != key[0]
                or value.trading_date is not None and value.trading_date != key[1]
            ):
                _invalid("Catalog key conflicts with retained record lineage.")
            copied[key] = value
        object.__setattr__(self, "entries", MappingProxyType(dict(sorted(copied.items()))))
        object.__setattr__(self, "content_digest", lineage_digest({
            "schema_version": self.schema_version,
            "entries": tuple((symbol, session, value._payload() if value is not None else None)
                             for (symbol, session), value in self.entries.items()),
        }))

    @property
    def completeness(self):
        present = tuple(item for item in self.entries.values() if item is not None)
        if not present:
            return "UNKNOWN"
        return "COMPLETE" if len(present) == len(self.entries) and all(
            item.completeness == "COMPLETE" for item in present
        ) else "PARTIAL"

    @property
    def source_catalog(self):
        return MappingProxyType(dict(sorted({item.identity.content_digest: item.identity
                                            for item in self.entries.values() if item is not None}.items())))

    def summary(self):
        sources = self.source_catalog
        return {"schema_version": self.schema_version, "content_digest": self.content_digest,
                "completeness": self.completeness, "record_count": len(self.entries),
                "missing_record_count": sum(item is None for item in self.entries.values()),
                "source_count": len(sources), "source_catalog_digest": lineage_digest({
                    key: item._payload() for key, item in sources.items()
                })}

    def to_dict(self):
        return {**self.summary(), "entries": [
            {"symbol": symbol, "trading_date": session.isoformat(),
             "lineage": item.to_dict() if item is not None else None}
            for (symbol, session), item in self.entries.items()
        ], "source_catalog": {key: item.to_dict() for key, item in self.source_catalog.items()}}


def checked_source_lineage(value):
    """Revalidate every retained boundary, including nested stored digests.

    Rehashing a catalog alone does not validate a child's schema or recorded
    digest. Rebuild leaves first so a newly hashed parent cannot hide a changed
    identity, provenance or record. Unknown legacy facts remain unknown.
    """
    if type(value) is not SourceLineageCatalog:
        _invalid("A typed source lineage catalog is required.")
    try:
        if value.schema_version != LINEAGE_SCHEMA_VERSION or not isinstance(value.entries, Mapping):
            _invalid("Unsupported or malformed lineage catalog.")
        entries = {}
        for key, record in value.entries.items():
            if record is None:
                entries[key] = None
                continue
            if type(record) is not RecordLineage or type(record.identity) is not SourceSeriesIdentity:
                _invalid("Every lineage dependency requires an exact record and source identity.")
            identity = replace(record.identity)
            if identity.content_digest != record.identity.content_digest:
                _invalid("Nested source identity no longer matches its recorded digest.")
            provenance = record.provenance
            if provenance is not None:
                if type(provenance) is not ProviderProvenance:
                    _invalid("Every retained provenance must have the supported type.")
                provenance = replace(provenance)
            checked = replace(record, identity=identity, provenance=provenance)
            if checked.content_digest != record.content_digest:
                _invalid("Nested source record no longer matches its recorded digest.")
            entries[key] = checked
        checked = SourceLineageCatalog(entries, schema_version=value.schema_version)
        if checked.content_digest != value.content_digest:
            _invalid("Source catalog no longer matches its recorded digest.")
        return checked
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
        _invalid("Source lineage contains malformed nested metadata.")


__all__ = ["LINEAGE_SCHEMA_VERSION", "SERIES_IDENTITY_FIELDS", "SourceSeriesIdentity",
           "RecordLineage", "SourceLineageCatalog", "lineage_digest", "checked_source_lineage"]
