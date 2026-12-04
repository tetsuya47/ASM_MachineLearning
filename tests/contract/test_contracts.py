"""Synthetic contract examples only; never historical market observations."""

from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import (
    DataQualityIssue,
    DataStatus,
    InstrumentType,
    NormalizedDailyMarketRecord,
    NormalizedDailySecurityRecord,
    QuarantineMetadata,
    RawMarketRecord,
    Severity,
)
from asm_ml.data.provenance import ProviderProvenance


def synthetic_provenance():
    return ProviderProvenance(
        provider_id="synthetic", provider_name="Synthetic test provider",
        source_record_id="synthetic-observation-1",
        retrieved_at=datetime(2025, 1, 6, 9, tzinfo=timezone.utc),
    )


def synthetic_normalized(**changes):
    values = dict(
        trading_date=date(2025, 1, 6), ticker="SYN",
        open=Decimal("10"), high=Decimal("12"), low=Decimal("9"),
        close=Decimal("11"), volume=Decimal("0"), provenance=synthetic_provenance(),
    )
    values.update(changes)
    return NormalizedDailyMarketRecord(**values)


def synthetic_security_normalized(**changes):
    values = dict(
        trading_date=date(2025, 1, 6), symbol="SYN", instrument_type=InstrumentType.STOCK,
        exchange="SYNTHETIC_EXCHANGE", exchange_evidence="synthetic metadata reference",
        open=Decimal("10"), high=Decimal("12"), low=Decimal("9"),
        close=Decimal("11"), volume=Decimal("0"), currency="VND",
        provenance=synthetic_provenance(), adjustment_policy="unknown",
    )
    values.update(changes)
    return NormalizedDailySecurityRecord(**values)


def test_raw_keeps_malformed_values_and_freezes_input_containers():
    original = {"close": "not-a-number", "volume": -5, "nested": {"tags": ["synthetic"]}}
    raw = RawMarketRecord("synthetic-1", original, synthetic_provenance())
    original["close"] = "changed"
    original["nested"]["tags"].append("changed")
    assert raw.fields["close"] == "not-a-number"
    assert raw.fields["volume"] == -5
    assert raw.fields["nested"]["tags"] == ("synthetic",)
    with pytest.raises(TypeError):
        raw.fields["close"] = "10"
    with pytest.raises(FrozenInstanceError):
        raw.record_id = "changed"


def test_raw_missing_fields_are_preserved_for_validator():
    assert dict(RawMarketRecord("synthetic-empty", {}, synthetic_provenance()).fields) == {}


def test_normalized_retains_explicit_unknown_adjustment_and_absent_availability():
    record = synthetic_normalized()
    assert record.adjustment_policy == "unknown"
    assert record.source == "synthetic"
    assert record.retrieved_at == synthetic_provenance().retrieved_at
    assert record.available_at is None
    assert record.data_status is DataStatus.VALID


@pytest.mark.parametrize("field,value", [
    ("open", Decimal("NaN")), ("high", Decimal("Infinity")),
    ("low", Decimal("0")), ("close", Decimal("-1")),
    ("close", 11.0), ("close", True), ("volume", Decimal("-1")),
    ("trading_date", datetime(2025, 1, 6, tzinfo=timezone.utc)),
    ("ticker", "syn"), ("currency", "unknown"),
    ("data_status", DataStatus.MISSING),
])
def test_normalized_rejects_invalid_typed_values(field, value):
    with pytest.raises(ContractError):
        synthetic_normalized(**{field: value})


def test_normalized_rejects_inconsistent_ohlc():
    with pytest.raises(ContractError, match="OHLC"):
        synthetic_normalized(high=Decimal("10"))


def test_contract_version_requires_explicit_supported_schema():
    with pytest.raises(ContractError) as error:
        replace(synthetic_normalized(), schema_version="2.0.0")
    assert error.value.code == "UNSUPPORTED_SCHEMA_VERSION"


def test_security_contract_v2_is_additive_and_keeps_v1_behavior():
    stock = synthetic_security_normalized()
    legacy = synthetic_normalized()
    assert stock.schema_version == "2.0.0"
    assert stock.source == "synthetic"
    assert stock.instrument_type is InstrumentType.STOCK
    assert legacy.schema_version == "1.0.0"
    assert legacy.ticker == "SYN"


def test_security_contract_v2_index_does_not_inherit_stock_currency():
    record = synthetic_security_normalized(
        symbol="SYNINDEX", instrument_type=InstrumentType.INDEX, currency=None,
    )
    assert record.currency is None
    with pytest.raises(ContractError, match="Index currency"):
        synthetic_security_normalized(
            symbol="SYNINDEX", instrument_type=InstrumentType.INDEX, currency="VND",
        )


@pytest.mark.parametrize("changes", [
    {"exchange": ""},
    {"exchange_evidence": ""},
    {"currency": "ZZZ"},
    {"instrument_type": "STOCK"},
    {"schema_version": "1.0.0"},
])
def test_security_contract_v2_rejects_unverified_or_invalid_metadata(changes):
    with pytest.raises(ContractError):
        synthetic_security_normalized(**changes)


@pytest.mark.parametrize("currency", [None, [], {}, set(), ("VND",), True, 123])
def test_security_contract_v2_rejects_wrong_currency_types_with_stable_error(currency):
    with pytest.raises(ContractError) as error:
        synthetic_security_normalized(currency=currency)
    assert error.value.code == "INVALID_CURRENCY"
    assert error.value.field == "currency"


def test_quarantine_retains_raw_reference_and_structured_reasons():
    raw = RawMarketRecord("synthetic-bad", {"close": None}, synthetic_provenance())
    issue = DataQualityIssue(
        record_index=0, record_id=raw.record_id, code="MISSING_OHLC",
        severity=Severity.ERROR, message="Synthetic close is missing.", field="close",
    )
    quarantine = QuarantineMetadata(raw, (issue,), (issue.code,))
    assert quarantine.raw_record is raw
    assert quarantine.issues == (issue,)
    assert quarantine.reason_codes == ("MISSING_OHLC",)
    assert quarantine.data_status is DataStatus.QUARANTINED
    with pytest.raises(ContractError):
        QuarantineMetadata(raw, (issue,), ("UNRECORDED_REASON",))


def test_data_statuses_keep_missing_invalid_unavailable_and_quarantine_distinct():
    assert len({DataStatus.MISSING, DataStatus.INVALID, DataStatus.UNAVAILABLE, DataStatus.QUARANTINED}) == 4


def test_batch_issue_can_identify_provider_failure_without_fake_record():
    issue = DataQualityIssue(None, None, "PROVIDER_UNAVAILABLE", Severity.ERROR, "Synthetic provider unavailable.")
    assert issue.record_index is None
    assert issue.record_id is None
