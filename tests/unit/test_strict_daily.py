"""I1-I4 only: explicit synthetic facts, no source, clock, filesystem or API."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from asm_ml.config.loader import UniverseConfig
from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import InstrumentType, RawMarketRecord
from asm_ml.data.providers import ProviderStatus
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.validation import (
    SecurityRecordMetadata, SecurityValidationPolicy, ValidationPolicy,
    VolumeState, market_date_at, validate_records, validate_security_records,
)


# The universe is supplied as configuration; these literals are fixture inputs,
# not a production source of instrument authority or real market observations.
_U = UniverseConfig(
    ("VIC", "VHM", "VCB", "BID", "CTG", "TCB", "VPB", "MBB", "HPG", "GAS"),
    ("VNINDEX", "VN30", "VN100", "HNXINDEX", "HNX30", "HNXUPCOMINDEX"),
    "pending_lecturer_confirmation",
)
_T = (date(2026, 11, 27), date(2026, 11, 30), date(2026, 12, 1))
_AT = datetime(2026, 12, 1, 9, tzinfo=timezone.utc)
_PROVIDER = "synthetic_source"


def _zone(name):
    assert name == "Asia/Ho_Chi_Minh"
    return timezone(timedelta(hours=7), "SYNTHETIC_MARKET_ZONE")


def _policy(**changes):
    symbols = _U.stock_tickers + _U.market_indices
    values = dict(
        universe=_U, allowed_provider_ids=frozenset({_PROVIDER}),
        expected_sessions={symbol: _T for symbol in symbols},
        calendar_evidence={symbol: "synthetic-calendar-only" for symbol in symbols},
        calendar_verified={symbol: True for symbol in symbols},
        as_of=_AT, as_of_market_date=_T[-1], market_timezone="Asia/Ho_Chi_Minh",
        timezone_resolver=_zone, latest_completed_sessions={symbol: _T[-1] for symbol in symbols},
        completed_session_grace=0, freshness_rule_evidence="synthetic-zero-session-grace",
        finality_rule_evidence="synthetic-finality-rule",
    )
    values.update(changes)
    return SecurityValidationPolicy(**values)


def _bundle():
    rows, metadata = [], []
    for symbol in _U.stock_tickers + _U.market_indices:
        kind = InstrumentType.STOCK if symbol in _U.stock_tickers else InstrumentType.INDEX
        for session in _T:
            provenance = ProviderProvenance(
                _PROVIDER, "Synthetic fixture source", f"synthetic:{symbol}:{session}",
                _AT - timedelta(minutes=5), _AT - timedelta(minutes=10),
                "synthetic availability basis", "synthetic availability evidence",
            )
            rows.append(RawMarketRecord(provenance.source_record_id, {
                "ticker": symbol, "instrument_type": kind.value, "trading_date": session,
                "open": 100, "high": 110, "low": 90, "close": 105, "volume": 10,
                "currency": "VND" if kind is InstrumentType.STOCK else None,
                "adjustment_policy": "unadjusted", "data_status": "unvalidated",
            }, provenance))
            metadata.append(SecurityRecordMetadata(
                symbol=symbol, source_symbol=symbol, instrument_type=kind,
                provider_id=_PROVIDER, service_id="synthetic-direct-service",
                exchange="SYNTH_VENUE_A", exchange_evidence="synthetic-exchange-evidence",
                mapping_version="synthetic-mapping-v1", mapping_evidence="synthetic-alias-evidence",
                normalization_version="synthetic-normalizer-v1",
                currency="VND" if kind is InstrumentType.STOCK else None,
                price_unit="VND" if kind is InstrumentType.STOCK else "index_points",
                price_scale=Decimal("1"), volume_unit="synthetic-volume-unit",
                unit_evidence="synthetic-unit-evidence", adjustment_policy="unadjusted",
                adjustment_version="synthetic-basis-v1", adjustment_evidence="synthetic-adjustment-evidence",
                ohlc_adjustment_bases=("unadjusted",) * 4,
                corporate_action_evidence="synthetic-action-methodology",
                vintage_id="synthetic-original-v1", vintage_evidence="synthetic-vintage-evidence",
                finalized_at=_AT - timedelta(minutes=15), finality_evidence="synthetic-finality-evidence",
                facts_verified=True,
                interval="1d", source_resolution="1D", resolution_evidence="synthetic:daily-resolution",
                volume_state=VolumeState.OBSERVED, volume_evidence="synthetic:observed-volume",
            ))
    return rows, metadata


def _raw_with(row, **fields):
    return RawMarketRecord(row.record_id, {**row.fields, **fields}, row.provenance)


def _check(rows=None, metadata=None, policy=None, status=ProviderStatus.AVAILABLE):
    if rows is None:
        rows, generated = _bundle()
        metadata = generated if metadata is None else metadata
    return validate_security_records(rows, metadata=metadata, policy=policy or _policy(), provider_status=status)


def _codes(result):
    return {issue.code for issue in result.issues}


def test_i1_01_explicit_stock_metadata_normalizes_v2_without_approving_real_data():
    rows, metadata = _bundle()
    result = _check(rows, metadata)
    assert result.is_valid and len(result.accepted) == 48
    assert result.accepted[0].schema_version == "2.0.0"
    assert result.accepted[0].symbol == "VIC"
    assert result.accepted[0].open == Decimal("100")
    assert result.records[0] is rows[0] and result.metadata[0] is metadata[0]
    assert result.accepted_raw_indices == tuple(range(48))
    assert result.accepted[0].retrieved_at.utcoffset() == timedelta(0)
    assert result.real_readiness_eligible is False


def test_i1_02_index_currency_is_unset_and_never_inherits_vnd():
    rows, metadata = _bundle()
    valid = _check(rows, metadata)
    assert all(row.currency is None for row in valid.accepted if row.instrument_type is InstrumentType.INDEX)
    metadata[30] = replace(metadata[30], currency="VND")
    result = _check(rows, metadata)
    assert "INVALID_CURRENCY" in _codes(result)
    assert 30 not in result.accepted_raw_indices


@pytest.mark.parametrize("index,unit", [(0, "index_points"), (30, "VND")])
def test_i1_units_cannot_relabel_stock_currency_or_index_points(index, unit):
    rows, metadata = _bundle()
    metadata[index] = replace(metadata[index], price_unit=unit)
    result = _check(rows, metadata)
    assert "INVALID_PRICE_UNIT" in _codes(result) and index not in result.accepted_raw_indices


def test_i1_nonunit_scale_requires_an_explicit_future_conversion_design():
    rows, metadata = _bundle()
    metadata[0] = replace(metadata[0], price_scale=Decimal("1000"))
    result = _check(rows, metadata)
    assert "BLOCKED_UNSUPPORTED_CONVERSION" in _codes(result)
    assert rows[0].fields["close"] == 105 and 0 not in result.accepted_raw_indices


@pytest.mark.parametrize("field", ["ticker", "symbol"])
def test_i1_conflicting_canonical_identity_is_not_hidden_by_source_symbol(field):
    rows, metadata = _bundle()
    rows[0] = _raw_with(rows[0], source_symbol="EXPLICIT_ALIAS", **{field: "OTHER"})
    metadata[0] = replace(metadata[0], source_symbol="EXPLICIT_ALIAS")
    result = _check(rows, metadata)
    assert "CANONICAL_SYMBOL_MISMATCH" in _codes(result)
    assert 0 not in result.accepted_raw_indices


def test_i1_explicit_source_alias_preserves_canonical_identity_and_raw_lineage():
    rows, metadata = _bundle()
    for index in (39, 40, 41):  # HNXINDEX in the supplied fixture configuration.
        assert metadata[index].symbol == "HNXINDEX"
        rows[index] = _raw_with(rows[index], source_symbol="SYNTHETIC_HNX_ALIAS")
        metadata[index] = replace(metadata[index], source_symbol="SYNTHETIC_HNX_ALIAS")
    result = _check(rows, metadata)
    assert result.is_valid
    assert result.accepted[39].symbol == "HNXINDEX"
    assert result.records[39].fields["source_symbol"] == "SYNTHETIC_HNX_ALIAS"
    assert result.records[39] is rows[39]


def test_i1_unknown_raw_metadata_only_enriches_from_explicit_verified_sidecar():
    rows, metadata = _bundle()
    rows[0] = _raw_with(rows[0], currency=None, exchange=None, adjustment_policy="unknown")
    result = _check(rows, metadata)
    assert result.is_valid and result.accepted[0].currency == "VND"
    assert result.accepted[0].exchange == "SYNTH_VENUE_A"
    assert rows[0].fields["currency"] is None and rows[0].fields["adjustment_policy"] == "unknown"


@pytest.mark.parametrize("changes,code", [
    ({"symbol": ["VIC"]}, "OWNER_DECISION_REQUIRED"),
    ({"price_scale": Decimal("sNaN")}, "INVALID_PRICE_SCALE"),
    ({"price_scale": Decimal("NaN")}, "INVALID_PRICE_SCALE"),
    ({"price_scale": []}, "INVALID_PRICE_SCALE"),
    ({"currency": []}, "INVALID_CURRENCY"),
])
def test_i1_malformed_metadata_fails_closed_without_identity_comparison_crash(changes, code):
    rows, metadata = _bundle()
    metadata[0] = replace(metadata[0], **changes)
    result = _check(rows, metadata)
    assert code in _codes(result) and not result.is_valid
    assert result.quarantine[0].raw_record is rows[0]


@pytest.mark.parametrize("field", ["exchange", "exchange_evidence", "mapping_evidence", "source_symbol"])
def test_i1_03_missing_required_mapping_fact_blocks_without_guessing(field):
    rows, metadata = _bundle()
    metadata[0] = replace(metadata[0], **{field: None})
    result = _check(rows, metadata)
    assert "OWNER_DECISION_REQUIRED" in _codes(result) and not result.is_valid
    assert result.quarantine[0].raw_record is rows[0]


def test_i1_04_v1_compatibility_and_explicit_v2_schema_rejection():
    rows, metadata = _bundle()
    legacy = validate_records([rows[0]], policy=ValidationPolicy(frozenset({"VIC"}), frozenset({_PROVIDER})))
    assert legacy.accepted[0].schema_version == "1.0.0"
    assert legacy.accepted[0].ticker == "VIC" and legacy.records[0] is rows[0]
    v2 = _check(rows, metadata).accepted[0]
    with pytest.raises(ContractError) as error:
        replace(v2, schema_version="99.0.0")
    assert error.value.code == "UNSUPPORTED_SCHEMA_VERSION"
    with pytest.raises(ContractError):
        replace(v2, currency="ZZZ")


def test_i1_05_mapping_role_conflict_and_unverified_alias_are_not_repaired():
    rows, metadata = _bundle()
    metadata[0] = replace(metadata[0], instrument_type=InstrumentType.INDEX)
    metadata[-1] = replace(metadata[-1], source_symbol="UNVERIFIED_ALIAS", facts_verified=False)
    result = _check(rows, metadata)
    assert {"INSTRUMENT_ROLE_MISMATCH", "INSTRUMENT_TYPE_MISMATCH", "SYMBOL_MAPPING_MISMATCH", "METADATA_UNVERIFIED"} <= _codes(result)
    assert rows[-1].fields["ticker"] == "HNXUPCOMINDEX"


def test_i1_06_invalid_values_and_nested_raw_containers_remain_unchanged():
    rows, metadata = _bundle()
    original = {**rows[0].fields, "close": "bad", "volume": None, "nested": {"tags": ["original"]}}
    rows[0] = RawMarketRecord("synthetic-invalid", original, rows[0].provenance)
    original["nested"]["tags"].append("changed")
    result = _check(rows, metadata)
    assert {"NON_NUMERIC_PRICE", "MISSING_VOLUME"} <= _codes(result)
    assert result.quarantine[0].raw_record is rows[0]
    assert rows[0].fields["close"] == "bad" and rows[0].fields["volume"] is None
    assert rows[0].fields["nested"]["tags"] == ("original",)


@pytest.mark.parametrize("field,value,code", [
    ("close", None, "MISSING_OHLC"), ("close", True, "NON_NUMERIC_PRICE"),
    ("close", Decimal("NaN"), "NON_NUMERIC_PRICE"),
    ("close", Decimal("sNaN"), "NON_NUMERIC_PRICE"),
    ("close", float("inf"), "NON_NUMERIC_PRICE"),
    ("volume", None, "MISSING_VOLUME"), ("volume", False, "NON_NUMERIC_VOLUME"),
    ("volume", -1, "NEGATIVE_VOLUME"), ("close", 0, "NON_POSITIVE_PRICE"),
])
def test_i1_numeric_failures_preserve_missing_nonfinite_and_domain_reasons(field, value, code):
    rows, metadata = _bundle()
    rows[0] = _raw_with(rows[0], **{field: value})
    result = _check(rows, metadata)
    assert code in _codes(result) and 0 not in result.accepted_raw_indices
    assert result.quarantine[0].raw_record is rows[0]


@pytest.mark.parametrize("variant", ["missing", "extra", "duplicate", "wrong_symbol", "wrong_role"])
def test_i2_01_exact_configured_universe_and_roles_are_required(variant):
    rows, metadata = _bundle()
    stocks, indices = _U.stock_tickers, _U.market_indices
    if variant == "missing":
        stocks = stocks[:-1]
    elif variant == "extra":
        stocks += ("OTHER",)
    elif variant == "duplicate":
        stocks = stocks[:-1] + (stocks[0],)
    elif variant == "wrong_symbol":
        stocks = stocks[:-1] + ("OTHER",)
    else:
        stocks, indices = stocks[:-1] + (indices[0],), (stocks[-1],) + indices[1:]
    result = _check(rows, metadata, _policy(universe=UniverseConfig(stocks, indices, _U.cross_sector_status)))
    assert not result.is_valid
    assert _codes(result) & {"INVALID_UNIVERSE", "UNEXPECTED_INSTRUMENT", "INSTRUMENT_ROLE_MISMATCH"}


@pytest.mark.parametrize("changes,code", [
    ({"expected_sessions": None}, "CALENDAR_NOT_SUPPLIED"),
    ({"expected_sessions": {}}, "CALENDAR_SCOPE_MISMATCH"),
    ({"calendar_evidence": {}}, "CALENDAR_UNVERIFIED"),
    ({"calendar_verified": {}}, "CALENDAR_UNVERIFIED"),
])
def test_i2_02_missing_empty_or_unverified_calendar_fails_closed(changes, code):
    result = _check(policy=_policy(**changes))
    assert code in _codes(result) and not result.is_valid
    assert result.real_readiness_eligible is False


def test_i2_03_missing_middle_session_and_entire_index_are_identified():
    rows, metadata = _bundle()
    keep = [index for index, row in enumerate(rows) if index != 1 and row.fields["ticker"] != "HNXUPCOMINDEX"]
    result = _check([rows[index] for index in keep], [metadata[index] for index in keep])
    missing = {(issue.ticker, issue.trading_date) for issue in result.issues if issue.code == "MISSING_TRADING_SESSION"}
    assert ("VIC", _T[1]) in missing
    assert all(("HNXUPCOMINDEX", session) in missing for session in _T)
    assert "MISSING_INSTRUMENT" in _codes(result) and not result.is_valid


def test_i2_04_extra_session_is_checked_without_filling_or_sorting():
    rows, metadata = _bundle()
    rows.append(_raw_with(rows[0], trading_date=date(2026, 11, 26)))
    metadata.append(metadata[0])
    result = _check(rows, metadata)
    assert "EXTRA_TRADING_SESSION" in _codes(result)
    assert result.records[-1] is rows[-1]


def test_i2_05_empty_available_and_fifteen_instruments_cannot_pass():
    empty = _check([], [])
    assert {"EMPTY_BATCH", "MISSING_INSTRUMENT", "MISSING_TRADING_SESSION"} <= _codes(empty)
    assert empty.provider_status is ProviderStatus.AVAILABLE and not empty.is_valid
    rows, metadata = _bundle()
    partial = _check(rows[:-3], metadata[:-3])
    assert "MISSING_INSTRUMENT" in _codes(partial) and not partial.is_valid


def test_i2_06_duplicates_quarantine_all_copies_and_order_is_not_repaired():
    rows, metadata = _bundle()
    duplicate = _check(rows + [rows[0]], metadata + [metadata[0]])
    quarantined = {id(item.raw_record) for item in duplicate.quarantine}
    assert "DUPLICATE_SYMBOL_DATE" in _codes(duplicate) and id(rows[0]) in quarantined
    assert 0 not in duplicate.accepted_raw_indices and 48 not in duplicate.accepted_raw_indices
    rows[0], rows[1] = rows[1], rows[0]
    metadata[0], metadata[1] = metadata[1], metadata[0]
    ordered = _check(rows, metadata)
    assert "OUT_OF_ORDER" in _codes(ordered) and ordered.records[0] is rows[0]


@pytest.mark.parametrize("changes", [
    {"adjustment_policy": "unknown"}, {"adjustment_evidence": None},
    {"adjustment_version": None}, {"vintage_id": None},
])
def test_i3_01_unknown_adjustment_or_basis_evidence_blocks_strict_path(changes):
    rows, metadata = _bundle()
    metadata[0] = replace(metadata[0], **changes)
    result = _check(rows, metadata)
    assert "OWNER_DECISION_REQUIRED" in _codes(result) and not result.is_valid


@pytest.mark.parametrize("changes", [
    {"currency": "USD"}, {"price_scale": Decimal("1000")},
    {"adjustment_policy": "adjusted", "ohlc_adjustment_bases": ("adjusted",) * 4},
    {"adjustment_version": "synthetic-v2"}, {"vintage_id": "synthetic-revised-v2"},
])
def test_i3_02_mixed_series_identity_never_merges_or_rescales(changes):
    rows, metadata = _bundle()
    metadata[1] = replace(metadata[1], **changes)
    result = _check(rows, metadata)
    assert "SERIES_INCONSISTENT" in _codes(result) and not result.is_valid
    assert rows[1].fields["close"] == 105


def test_i3_02_provider_mix_and_raw_ohlc_adjusted_close_are_blocked():
    rows, metadata = _bundle()
    rows[1] = RawMarketRecord(rows[1].record_id, rows[1].fields, replace(rows[1].provenance, provider_id="synthetic-other"))
    metadata[1] = replace(metadata[1], provider_id="synthetic-other")
    metadata[2] = replace(metadata[2], ohlc_adjustment_bases=("unadjusted",) * 3 + ("adjusted",))
    result = _check(rows, metadata, _policy(allowed_provider_ids=frozenset({_PROVIDER, "synthetic-other"})))
    assert {"SERIES_INCONSISTENT", "MIXED_OHLC_BASIS"} <= _codes(result)


def test_i3_03_price_jump_does_not_manufacture_action_factor_or_permission():
    rows, metadata = _bundle()
    rows[1] = _raw_with(rows[1], open=200, high=210, low=190, close=205)
    metadata[1] = replace(metadata[1], corporate_action_evidence=None)
    result = _check(rows, metadata)
    assert "OWNER_DECISION_REQUIRED" in _codes(result)
    assert rows[1].fields["close"] == 205 and "adjustment_factor" not in rows[1].fields


def test_i3_04_original_and_revised_vintages_remain_separate_and_traceable():
    rows, metadata = _bundle()
    revised = _raw_with(rows[0], close=106)
    result = _check(rows + [revised], metadata + [replace(metadata[0], vintage_id="synthetic-revised-v2")])
    assert {"DUPLICATE_SYMBOL_DATE", "SERIES_INCONSISTENT"} <= _codes(result)
    assert result.records[0] is rows[0] and result.records[-1] is revised
    assert rows[0].fields["close"] == 105 and revised.fields["close"] == 106


@pytest.mark.parametrize("field", ["retrieved_at", "available_at"])
def test_i4_01_naive_provenance_timestamps_are_rejected(field):
    rows, _ = _bundle()
    with pytest.raises(ContractError) as error:
        replace(rows[0].provenance, **{field: datetime(2026, 12, 1, 8)})
    assert error.value.code == "INVALID_TIMESTAMP"


def test_i4_01_naive_cutoff_and_unresolved_timezone_fail_closed():
    assert "INVALID_TIMESTAMP" in _codes(_check(policy=_policy(as_of=datetime(2026, 12, 1, 9))))
    def unavailable_zone(name):
        raise LookupError("synthetic absence of timezone data")
    result = _check(policy=_policy(timezone_resolver=unavailable_zone))
    assert "TIMEZONE_UNRESOLVED" in _codes(result) and not result.is_valid
    with pytest.raises(ValueError):
        datetime.fromisoformat("2026-12-01T09:00:00+25:00")


def test_i4_02_utc_boundary_uses_injected_market_timezone_and_preserves_instants():
    instant = datetime(2026, 11, 30, 17, 30, tzinfo=timezone.utc)
    assert market_date_at(instant, market_timezone="Asia/Ho_Chi_Minh", timezone_resolver=_zone) == date(2026, 12, 1)
    assert instant.date() == date(2026, 11, 30)
    assert "MARKET_DATE_MISMATCH" in _codes(_check(policy=_policy(as_of_market_date=date(2026, 11, 30))))
    rows, metadata = _bundle()
    local = rows[0].provenance.retrieved_at.astimezone(_zone("Asia/Ho_Chi_Minh"))
    rows[0] = RawMarketRecord(rows[0].record_id, rows[0].fields, replace(rows[0].provenance, retrieved_at=local))
    result = _check(rows, metadata)
    assert result.accepted[0].retrieved_at == local
    assert result.accepted[0].retrieved_at.utcoffset() == timedelta(0)
    assert rows[0].provenance.retrieved_at.utcoffset() == timedelta(hours=7)


def test_i4_03_unknown_availability_is_not_copied_from_retrieval():
    rows, metadata = _bundle()
    provenance = replace(rows[0].provenance, available_at=None, availability_basis=None, availability_evidence=None)
    rows[0] = RawMarketRecord(rows[0].record_id, rows[0].fields, provenance)
    result = _check(rows, metadata)
    assert "AVAILABILITY_UNKNOWN" in _codes(result) and rows[0].provenance.available_at is None
    with pytest.raises(ContractError) as error:
        replace(provenance, available_at=_AT)
    assert error.value.code == "AVAILABILITY_EVIDENCE_REQUIRED"


def test_i4_04_availability_equality_future_and_late_retrieval_are_independent():
    rows, metadata = _bundle()
    rows[0] = RawMarketRecord(rows[0].record_id, rows[0].fields, replace(rows[0].provenance, available_at=_AT))
    assert _check(rows, metadata).is_valid
    rows[0] = RawMarketRecord(rows[0].record_id, rows[0].fields, replace(rows[0].provenance, available_at=_AT + timedelta(microseconds=1)))
    assert "AVAILABILITY_AFTER_CUTOFF" in _codes(_check(rows, metadata))
    rows[0] = RawMarketRecord(rows[0].record_id, rows[0].fields, replace(rows[0].provenance, available_at=_AT, retrieved_at=_AT + timedelta(microseconds=1)))
    assert "RETRIEVAL_AFTER_CUTOFF" in _codes(_check(rows, metadata))


def test_i4_05_supplied_last_session_finality_and_explicit_grace_control_freshness():
    rows, metadata = _bundle()
    keep = [index for index in range(len(rows)) if index != 2]
    missing = _check([rows[index] for index in keep], [metadata[index] for index in keep])
    assert {"STALE_SERIES", "MISSING_TRADING_SESSION"} <= _codes(missing)
    grace = _check([rows[index] for index in keep], [metadata[index] for index in keep], _policy(completed_session_grace=1))
    assert "MISSING_TRADING_SESSION" in _codes(grace) and not grace.is_valid
    assert not any(issue.code == "STALE_SERIES" and issue.ticker == "VIC" for issue in grace.issues)
    metadata[2] = replace(metadata[2], finalized_at=_AT + timedelta(seconds=1))
    finality = _check(rows, metadata)
    assert {"INCOMPLETE_CANDLE", "MISSING_ACCEPTED_SESSION", "STALE_SERIES"} <= _codes(finality)
    assert not _check(policy=_policy(completed_session_grace=None)).is_valid
    assert _check().is_valid


def test_i4_06_date_only_does_not_manufacture_finality_or_publication_time():
    rows, metadata = _bundle()
    metadata[0] = replace(metadata[0], finalized_at=None, finality_evidence=None)
    result = _check(rows, metadata)
    assert {"FINALITY_UNKNOWN", "OWNER_DECISION_REQUIRED"} <= _codes(result)
    assert metadata[0].finalized_at is None and "published_at" not in rows[0].fields


def test_i4_finality_cannot_precede_the_actual_local_session_date():
    rows, metadata = _bundle()
    metadata[2] = replace(metadata[2], finalized_at=datetime(2026, 11, 30, 1, tzinfo=timezone.utc))
    result = _check(rows, metadata)
    assert "FINALITY_BEFORE_SESSION" in _codes(result) and 2 not in result.accepted_raw_indices


def test_policy_freezes_caller_calendar_and_metadata_arity_fails_closed():
    calendar = {symbol: list(_T) for symbol in _U.stock_tickers + _U.market_indices}
    policy = _policy(expected_sessions=calendar)
    calendar["VIC"].clear()
    assert policy.expected_sessions["VIC"] == _T
    rows, metadata = _bundle()
    result = _check(rows, metadata[:-1], policy)
    assert {"METADATA_COUNT_MISMATCH", "METADATA_REQUIRED"} <= _codes(result)
    assert result.records[-1] is rows[-1] and not result.is_valid
