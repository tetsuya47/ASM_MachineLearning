"""Versioned source-lineage tests over independent synthetic fixtures only."""

from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.lineage import (
    SERIES_IDENTITY_FIELDS, RecordLineage, SourceLineageCatalog, SourceSeriesIdentity, lineage_digest,
)
from asm_ml.data.panel import DailyPanel, EvidenceClass
from unit.test_price_scale_conversion import _check as check_conversion, _fixture as conversion_fixture
from unit.test_strict_daily import _U, _bundle, _check, _policy


def _accepted():
    return _check().accepted


def _panel(rows):
    return DailyPanel(tuple(rows), _U,
                      {symbol: tuple(sorted({row.trading_date for row in rows if row.symbol == symbol}))
                       for symbol in {row.symbol for row in rows}},
                      EvidenceClass.SYNTHETIC, "synthetic-lineage-panel")


def test_strict_normalization_carries_exact_named_source_identity_and_raw_binding():
    rows, metadata = _bundle()
    result = _check(rows, metadata)
    normalized = result.accepted[0]
    lineage = normalized.lineage
    assert tuple(name for name in SERIES_IDENTITY_FIELDS) == (
        "provider_id", "service_id", "symbol", "source_symbol", "instrument_type", "exchange",
        "currency", "price_unit", "price_scale", "volume_unit", "adjustment_policy",
        "adjustment_version", "mapping_version", "normalization_version", "vintage_id",
        "interval", "source_resolution",
    )
    assert lineage.identity.series_identity == metadata[0].series_identity
    assert lineage.raw_record_id == rows[0].record_id
    assert lineage.raw_record_digest == lineage_digest({
        "record_id": rows[0].record_id, "fields": rows[0].fields,
        "provenance": rows[0].provenance, "schema_version": rows[0].schema_version,
    })
    assert lineage.provenance == rows[0].provenance
    assert lineage.evidence["mapping_evidence"] == metadata[0].mapping_evidence
    assert lineage.evidence["validation_policy"]["calendar_evidence"] == _policy().calendar_evidence["VIC"]
    assert lineage.validation_version == "asm.strict_daily/1.0.0"
    assert normalized.lineage_status == "COMPLETE"
    assert normalized.lineage_digest == lineage.content_digest
    assert result.real_readiness_eligible is False
    json.dumps(lineage.to_dict(), allow_nan=False)


@pytest.mark.parametrize("name,value", [
    ("provider_id", "other-provider"), ("service_id", "other-service"),
    ("symbol", "VHM"), ("source_symbol", "other-alias"), ("instrument_type", "INDEX"),
    ("exchange", "OTHER_EXCHANGE"), ("currency", "USD"), ("price_unit", "other-units"),
    ("price_scale", Decimal("1000")), ("volume_unit", "other-volume"),
    ("adjustment_policy", "other-basis"), ("adjustment_version", "other-adjustment-v2"),
    ("mapping_version", "other-mapping-v2"), ("normalization_version", "other-normalization-v2"),
    ("vintage_id", "other-vintage-v2"), ("interval", "5m"), ("source_resolution", "1d"),
])
def test_all_seventeen_source_fields_bind_record_and_catalog_digests(name, value):
    original = _accepted()[0].lineage
    changed_identity = replace(original.identity, **{name: value})
    # Partial caller lineage isolates the identity change without forging a
    # conflicting normalized row or provenance association.
    first = RecordLineage(identity=original.identity)
    second = RecordLineage(identity=changed_identity)
    assert original.identity.content_digest != changed_identity.content_digest
    assert first.content_digest != second.content_digest
    key_a = (first.identity.symbol, date(2026, 12, 1))
    key_b = (second.identity.symbol, date(2026, 12, 1))
    assert SourceLineageCatalog({key_a: first}).content_digest != SourceLineageCatalog({key_b: second}).content_digest


def test_lineage_snapshots_caller_mappings_and_serialization_is_detached():
    evidence = {"reference": "synthetic:ref", "nested": {"tags": ["original"]}}
    lineage = RecordLineage(SourceSeriesIdentity(service_id="synthetic-service"), evidence=evidence)
    digest = lineage.content_digest
    evidence["nested"]["tags"].append("caller-change")
    assert lineage.evidence["nested"]["tags"] == ("original",)
    with pytest.raises(TypeError):
        lineage.evidence["reference"] = "changed"
    with pytest.raises(FrozenInstanceError):
        lineage.validation_version = "changed"
    view = lineage.to_dict()
    view["evidence"]["nested"]["tags"].append("view-change")
    assert lineage.content_digest == digest
    assert lineage.completeness == "PARTIAL"


def test_conversion_retains_original_units_scale_policy_and_output_units():
    raw, metadata, policy, rule = conversion_fixture()
    accepted = check_conversion(raw, metadata, policy).accepted[0]
    lineage = accepted.lineage
    assert accepted.close == Decimal("1500")
    assert lineage.identity.series_identity == metadata.series_identity
    assert lineage.identity.price_scale == Decimal("1000")
    assert lineage.identity.price_unit == "synthetic_thousand_VND"
    assert lineage.transformation["output_price_scale"] == Decimal("1")
    assert lineage.transformation["output_price_unit"] == "VND"
    assert lineage.transformation["price_scale_conversion"]["source_series_identity"] == metadata.series_identity
    assert lineage.transformation["price_scale_conversion"]["owner_decision_ref"] == rule.owner_decision_ref
    assert raw.fields["price_scale"] == Decimal("1000")


def test_actual_times_are_utc_and_trading_date_does_not_fabricate_event_time():
    raw, metadata, policy, _ = conversion_fixture()
    local = timezone(timedelta(hours=7))
    provenance = replace(raw.provenance,
                         retrieved_at=raw.provenance.retrieved_at.astimezone(local),
                         available_at=raw.provenance.available_at.astimezone(local))
    raw = replace(raw, provenance=provenance)
    metadata = replace(metadata, finalized_at=metadata.finalized_at.astimezone(local))
    first = check_conversion(raw, metadata, policy).accepted[0].lineage
    assert first.event_time is None
    assert first.provenance.retrieved_at.utcoffset() == timedelta(0)
    assert first.provenance.available_at.utcoffset() == timedelta(0)
    assert first.finalized_at.utcoffset() == timedelta(0)
    event = datetime(2026, 12, 1, 14, 55, tzinfo=local)
    raw = RawMarketRecord(raw.record_id, {**raw.fields, "event_time": event}, raw.provenance)
    second = check_conversion(raw, metadata, policy).accepted[0].lineage
    assert second.event_time == event and second.event_time.utcoffset() == timedelta(0)
    assert second.content_digest != first.content_digest
    with pytest.raises(ContractError) as error:
        replace(second, event_time=datetime(2026, 12, 1))
    assert error.value.code == "INVALID_RECORD_LINEAGE"


def test_legacy_rows_remain_constructible_and_missing_lineage_is_explicit():
    known = _accepted()[0]
    legacy = replace(known, lineage=None)
    assert legacy.lineage is None and legacy.lineage_status == "UNKNOWN" and legacy.lineage_digest is None
    panel = _panel((legacy,))
    assert panel.lineage_status == "UNKNOWN"
    assert panel.lineage.entries[(legacy.symbol, legacy.trading_date)] is None
    assert panel.lineage.summary()["missing_record_count"] == 1
    assert panel.content_digest != _panel((known,)).content_digest


def test_catalog_is_canonical_immutable_and_preserves_explicit_missing_keys():
    rows = _accepted()[:2]
    entries = {(row.symbol, row.trading_date): row.lineage for row in rows}
    first = SourceLineageCatalog(entries)
    second = SourceLineageCatalog(dict(reversed(tuple(entries.items()))))
    assert first.content_digest == second.content_digest
    assert first.completeness == "COMPLETE"
    entries[(rows[0].symbol, rows[0].trading_date)] = None
    partial = SourceLineageCatalog(entries)
    assert partial.completeness == "PARTIAL"
    assert partial.content_digest != first.content_digest
    assert len(first.source_catalog) == 1
    assert first.summary()["record_count"] == 2
    with pytest.raises(TypeError):
        first.entries[(rows[0].symbol, rows[0].trading_date)] = None
    with pytest.raises(ContractError):
        SourceLineageCatalog({("VHM", rows[0].trading_date): rows[0].lineage})
    json.dumps(first.to_dict(), allow_nan=False)


def test_panel_rejects_mixed_lineage_or_changed_full_source_identity():
    rows = _accepted()[:2]
    changed = replace(rows[1], lineage=replace(rows[1].lineage,
                                             identity=replace(rows[1].lineage.identity, service_id="other-service")))
    for second in (replace(rows[1], lineage=None), changed):
        with pytest.raises(ContractError) as error:
            _panel((rows[0], second))
        assert error.value.code == "PANEL_SERIES_MISMATCH"


def test_numeric_equality_does_not_erase_sidecar_identity_or_evidence_changes():
    rows, metadata = _bundle()
    first = _check(rows, metadata).accepted[0]
    changed_metadata = [replace(item, mapping_version="synthetic-mapping-v2", mapping_evidence="synthetic:new-ref")
                        if item.symbol == "VIC" else item for item in metadata]
    second = _check(rows, changed_metadata).accepted[0]
    assert (first.open, first.high, first.low, first.close, first.volume) == (
        second.open, second.high, second.low, second.close, second.volume)
    assert first.lineage_digest != second.lineage_digest
    assert _panel((first,)).content_digest != _panel((second,)).content_digest


@pytest.mark.parametrize("changes", [
    {"schema_version": "99.0.0"}, {"raw_record_digest": "not-a-digest"},
    {"trading_date": datetime(2026, 12, 1)}, {"evidence": {"bad": object()}},
])
def test_malformed_lineage_raises_stable_contract_errors(changes):
    with pytest.raises(ContractError) as error:
        RecordLineage(SourceSeriesIdentity(), **changes)
    assert error.value.code == "INVALID_RECORD_LINEAGE"


def test_partial_identity_never_invents_absent_fields_or_source_approval():
    identity = SourceSeriesIdentity(provider_id="synthetic-only")
    assert identity.source_symbol is None and identity.normalization_version is None
    assert identity.completeness == "PARTIAL"
    lineage = RecordLineage(identity)
    assert lineage.provenance is None and lineage.event_time is None and lineage.finalized_at is None
    assert lineage.to_dict()["evidence"] == {}
    assert SourceLineageCatalog({}).completeness == "UNKNOWN"


@pytest.mark.parametrize("placeholder", [
    "not_available", "not-supplied", "owner decision required", "not_verifiable",
    "TODO:source", "TBD_source", "placeholder-v2", "<source>", "${source}", "??",
])
def test_placeholder_identity_retains_declared_value_without_claiming_complete(placeholder):
    original = _accepted()[0].lineage
    identity = replace(original.identity, service_id=placeholder)
    assert identity.service_id == placeholder
    assert identity.completeness == "PARTIAL"
    assert replace(original, identity=identity).completeness == "PARTIAL"


@pytest.mark.parametrize("name,value", [
    ("available_at", None),
    ("availability_basis", "unknown"),
    ("availability_evidence", "TODO:provider-evidence"),
])
def test_incomplete_availability_never_becomes_complete_lineage(name, value):
    original = _accepted()[0].lineage
    changes = {name: value}
    if name == "available_at":
        changes.update(availability_basis=None, availability_evidence=None)
    lineage = replace(original, provenance=replace(original.provenance, **changes))
    assert lineage.completeness == "PARTIAL"
    assert lineage.provenance.available_at == changes.get("available_at", original.provenance.available_at)
    assert SourceLineageCatalog({(lineage.identity.symbol, lineage.trading_date): lineage}).completeness == "PARTIAL"


@pytest.mark.parametrize("name", ["evidence", "transformation"])
def test_cyclic_metadata_has_a_stable_contract_error(name):
    cyclic = {}
    cyclic["self"] = cyclic
    with pytest.raises(ContractError) as error:
        RecordLineage(SourceSeriesIdentity(), **{name: cyclic})
    assert error.value.code == "INVALID_RECORD_LINEAGE"


@pytest.mark.parametrize("name,value", [
    ("provider_id", "other-provider"), ("symbol", "VHM"),
    ("instrument_type", "INDEX"), ("exchange", "OTHER_EXCHANGE"),
    ("currency", "USD"), ("adjustment_policy", "other-basis"),
])
def test_normalized_record_rejects_conflicting_retained_identity(name, value):
    row = _accepted()[0]
    with pytest.raises(ContractError) as error:
        changed = replace(row.lineage, identity=replace(row.lineage.identity, **{name: value}))
        replace(row, lineage=changed)
    assert error.value.code == "INVALID_RECORD_LINEAGE"


def test_normalized_record_rejects_conflicting_retained_session_and_provenance():
    row = _accepted()[0]
    changes = (
        {"trading_date": row.trading_date + timedelta(days=1)},
        {"provenance": replace(row.provenance, source_record_id="other-raw-record")},
    )
    for change in changes:
        with pytest.raises(ContractError) as error:
            replace(row, lineage=replace(row.lineage, **change))
        assert error.value.code == "INVALID_RECORD_LINEAGE"
