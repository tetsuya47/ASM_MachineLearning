"""I1 conversion and D1-D3 composition, using explicit synthetic facts only."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, Subnormal, localcontext

import pytest

from asm_ml.config.loader import UniverseConfig
from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import InstrumentType, RawMarketRecord
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.providers import ProviderStatus
from asm_ml.data.readiness import (
    CoverageWindow, RetrievalChunk, RetrievalScopeEvidence,
    build_coverage_report, build_evidence_package, build_quality_report,
)
from asm_ml.data.validation import (
    PriceScaleConversionPolicy, SecurityRecordMetadata, SecurityValidationPolicy,
    ValidationPolicy, VolumeState, validate_records, validate_security_records,
)


_U = UniverseConfig(
    ("VIC", "VHM", "VCB", "BID", "CTG", "TCB", "VPB", "MBB", "HPG", "GAS"),
    ("VNINDEX", "VN30", "VN100", "HNXINDEX", "HNX30", "HNXUPCOMINDEX"),
    "pending_lecturer_confirmation",
)
_DAY = date(2026, 12, 1)
_AT = datetime(2026, 12, 1, 9, tzinfo=timezone.utc)
_PROVIDER = "synthetic_conversion_source"


def _zone(name):
    assert name == "Asia/Ho_Chi_Minh"
    return timezone(timedelta(hours=7), "SYNTHETIC_ZONE")


def _fixture(*, kind=InstrumentType.STOCK, factor=Decimal("1000"), source_unit=None):
    symbol = "HPG" if kind is InstrumentType.STOCK else "VN30"
    currency = "VND" if kind is InstrumentType.STOCK else None
    source_unit = source_unit or ("synthetic_thousand_VND" if currency else "synthetic_scaled_points")
    provenance = ProviderProvenance(
        _PROVIDER, "Synthetic fixture source", "synthetic:source-record", _AT,
        _AT - timedelta(minutes=1), "synthetic availability basis", "synthetic:availability",
    )
    row = RawMarketRecord("synthetic:raw-record", {
        "ticker": symbol, "instrument_type": kind, "trading_date": _DAY,
        "open": "1.123456789123456789", "high": "2", "low": "1", "close": "1.5", "volume": 10,
        "currency": currency, "price_unit": source_unit, "price_scale": factor,
        "adjustment_policy": "unadjusted", "data_status": "unvalidated",
    }, provenance)
    metadata = SecurityRecordMetadata(
        symbol=symbol, source_symbol=symbol, instrument_type=kind, provider_id=_PROVIDER,
        service_id="synthetic-service", exchange="SYNTHETIC_VENUE", exchange_evidence="synthetic:exchange",
        mapping_version="synthetic-mapping-v1", mapping_evidence="synthetic:mapping",
        normalization_version="synthetic-normalizer-v2", currency=currency, price_unit=source_unit,
        price_scale=factor, volume_unit="synthetic-shares-or-index-volume", unit_evidence="synthetic:units",
        adjustment_policy="unadjusted", adjustment_version="synthetic-adjustment-v1",
        adjustment_evidence="synthetic:adjustment", ohlc_adjustment_bases=("unadjusted",) * 4,
        corporate_action_evidence="synthetic:actions", vintage_id="synthetic-vintage-v1",
        vintage_evidence="synthetic:vintage", finalized_at=_AT - timedelta(minutes=2),
        finality_evidence="synthetic:finality", facts_verified=True,
        interval="1d", source_resolution="1D", resolution_evidence="synthetic:daily-resolution",
        volume_state=VolumeState.OBSERVED, volume_evidence="synthetic:observed-volume",
    )
    policy = SecurityValidationPolicy(
        universe=_U, allowed_provider_ids=frozenset({_PROVIDER}),
        expected_sessions={symbol: (_DAY,) for symbol in _U.all_tickers},
        calendar_evidence={symbol: "synthetic:calendar" for symbol in _U.all_tickers},
        calendar_verified={symbol: True for symbol in _U.all_tickers},
        as_of=_AT, as_of_market_date=_DAY, market_timezone="Asia/Ho_Chi_Minh", timezone_resolver=_zone,
        latest_completed_sessions={symbol: _DAY for symbol in _U.all_tickers},
        completed_session_grace=0, freshness_rule_evidence="synthetic:freshness",
        finality_rule_evidence="synthetic:finality",
    )
    rule = PriceScaleConversionPolicy(
        policy_id="synthetic-price-conversion", version="synthetic-v1",
        source_series_identity=metadata.series_identity, source_unit_evidence=metadata.unit_evidence,
        target_currency=currency, target_price_unit=currency or "index_points", target_price_scale=Decimal("1"),
        multiplier=factor, conversion_evidence="synthetic:conversion", owner_decision_ref="synthetic:decision",
        evidence_reviewed=True, owner_approved=True,
    )
    return row, metadata, replace(policy, price_scale_conversions=(rule,)), rule


def _check(row, metadata, policy):
    return validate_security_records((row,), metadata=(metadata,), policy=policy, provider_status=ProviderStatus.AVAILABLE)


def _codes(result):
    return {issue.code for issue in result.issues}


def test_b2_legacy_conversion_identity_is_constructible_but_cannot_omit_resolution_binding():
    row, metadata, policy, rule = _fixture()
    legacy = replace(rule, source_series_identity=rule.source_series_identity[:15])
    result = _check(row, metadata, replace(policy, price_scale_conversions=(legacy,)))
    assert "BLOCKED_UNSUPPORTED_CONVERSION" in _codes(result)
    assert not result.accepted and not result.conversions


@pytest.mark.parametrize("kind", [InstrumentType.STOCK, InstrumentType.INDEX])
@pytest.mark.parametrize("factor", [Decimal("1000"), Decimal("0.01")])
def test_explicit_stock_and_index_scale_conversion_preserves_raw_and_volume(kind, factor):
    row, metadata, policy, rule = _fixture(kind=kind, factor=factor)
    result = _check(row, metadata, policy)
    assert result.accepted_raw_indices == (0,)
    accepted, = result.accepted
    assert accepted.close == Decimal("1.5") * factor
    assert accepted.volume == Decimal("10")
    assert accepted.currency == metadata.currency
    assert result.records[0] is row and result.metadata[0] is metadata
    assert row.fields["close"] == "1.5" and row.fields["price_scale"] == factor
    assert accepted.provenance == row.provenance
    trace, = result.conversions
    assert (trace.raw_index, trace.record_id, trace.source_record_id) == (0, row.record_id, row.provenance.source_record_id)
    assert trace.policy is rule and trace.policy.target_price_scale == Decimal("1")
    assert result.real_readiness_eligible is False


def test_exact_multiplication_is_independent_of_decimal_precision_and_clamping():
    row, metadata, policy, _ = _fixture(factor=Decimal("0.123456789123456789"))
    with localcontext() as context:
        context.prec, context.Emax, context.Emin, context.clamp = 2, 2, -2, 1
        result = _check(row, metadata, policy)
    assert result.accepted[0].open == Decimal("0.138698367904130467515622620750190521")


def test_exact_subnormal_conversion_does_not_inherit_callers_trap_policy():
    row, metadata, policy, _ = _fixture(factor=Decimal("0.1"))
    row = replace(row, fields={
        **row.fields, **{field: Decimal("1E-999999999999999999") for field in ("open", "high", "low", "close")},
    })
    with localcontext() as context:
        context.traps[Subnormal] = False
        first = _check(row, metadata, policy)
    with localcontext() as context:
        context.traps[Subnormal] = True
        second = _check(row, metadata, policy)
    assert first.accepted == second.accepted and first.issues == second.issues
    assert first.accepted[0].close == Decimal("1E-1000000000000000000")


def test_large_finite_scale_evidence_does_not_expand_exponents_in_reports():
    row, metadata, policy, _ = _fixture(factor=Decimal("1E+1000000"))
    result = _check(row, metadata, policy)
    assert result.accepted
    quality = build_quality_report(result, universe=_U, exceptions=())
    assert quality["conversions"][0]["policy"]["multiplier"]["decimal_exponent"] == 1000000
    package = build_evidence_package(result, policy=policy, assessment_as_of=_AT)
    assert package["binding_digest"] and package["real_readiness_eligible"] is False


def test_unrepresentable_product_is_quarantined_without_partial_output():
    row, metadata, policy, _ = _fixture(factor=Decimal("1E+999999999999999999"))
    row = replace(row, fields={**row.fields, "open": "10", "high": "10", "low": "10", "close": "10"})
    result = _check(row, metadata, policy)
    assert "CONVERSION_ARITHMETIC_FAILED" in _codes(result)
    assert not result.accepted and not result.conversions
    assert result.quarantine[0].raw_record is row


def test_absent_conversion_policy_keeps_existing_blocked_behavior():
    row, metadata, policy, _ = _fixture()
    result = _check(row, metadata, replace(policy, price_scale_conversions=()))
    assert "BLOCKED_UNSUPPORTED_CONVERSION" in _codes(result)
    assert not result.accepted and not result.conversions
    assert result.quarantine[0].raw_record is row


@pytest.mark.parametrize("flag", ["evidence_reviewed", "owner_approved"])
def test_unreviewed_or_unapproved_conversion_remains_blocked(flag):
    row, metadata, policy, rule = _fixture()
    rule = replace(rule, **{flag: False})
    result = _check(row, metadata, replace(policy, price_scale_conversions=(rule,)))
    assert "BLOCKED_UNVERIFIED_CONVERSION" in _codes(result)
    assert not result.accepted and not result.conversions


@pytest.mark.parametrize("field", ["policy_id", "version", "source_unit_evidence", "conversion_evidence", "owner_decision_ref"])
@pytest.mark.parametrize("value", [None, "unknown", ""])
def test_missing_conversion_identity_or_evidence_cannot_construct_policy(field, value):
    _, _, _, rule = _fixture()
    with pytest.raises(ContractError, match="Explicit conversion"):
        replace(rule, **{field: value})


@pytest.mark.parametrize("factor", [Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity"), Decimal("0"), Decimal("-1"), 1000, True])
def test_invalid_multiplier_is_rejected_before_normalization(factor):
    _, _, _, rule = _fixture()
    with pytest.raises(ContractError):
        replace(rule, multiplier=factor)


@pytest.mark.parametrize("change,code", [
    ({"target_currency": "USD"}, "CONVERSION_SCOPE_MISMATCH"),
    ({"target_price_unit": "USD"}, "CONVERSION_SCOPE_MISMATCH"),
    ({"target_price_scale": Decimal("1000")}, "CONVERSION_SCOPE_MISMATCH"),
    ({"source_unit_evidence": "synthetic:other-units"}, "CONVERSION_SCOPE_MISMATCH"),
    ({"multiplier": Decimal("100")}, "CONVERSION_FACTOR_MISMATCH"),
])
def test_incompatible_target_evidence_or_factor_cannot_change_price_economics(change, code):
    row, metadata, policy, rule = _fixture()
    result = _check(row, metadata, replace(policy, price_scale_conversions=(replace(rule, **change),)))
    assert code in _codes(result)
    assert not result.accepted and not result.conversions


@pytest.mark.parametrize("field,value", [
    ("provider_id", "synthetic-other"), ("service_id", "synthetic-other"), ("symbol", "VIC"),
    ("source_symbol", "SYNTHETIC_ALIAS"), ("exchange", "SYNTHETIC_OTHER_VENUE"),
    ("currency", "USD"), ("price_unit", "synthetic-other"), ("price_scale", Decimal("100")),
    ("volume_unit", "synthetic-other"), ("adjustment_policy", "adjusted"),
    ("mapping_version", "synthetic-v2"), ("normalization_version", "synthetic-v3"), ("vintage_id", "synthetic-v2"),
])
def test_conversion_cannot_spill_into_a_different_series(field, value):
    row, metadata, policy, _ = _fixture()
    result = _check(row, replace(metadata, **{field: value}), policy)
    assert "BLOCKED_UNSUPPORTED_CONVERSION" in _codes(result)
    assert not result.accepted and not result.conversions


def test_duplicate_matching_rules_fail_closed_even_if_identical():
    row, metadata, policy, rule = _fixture()
    result = _check(row, metadata, replace(policy, price_scale_conversions=(rule, rule)))
    assert "BLOCKED_AMBIGUOUS_CONVERSION" in _codes(result)
    assert not result.accepted and not result.conversions


@pytest.mark.parametrize("fields,code", [
    ({"high": "0.5"}, "INVALID_OHLC_RELATIONSHIP"), ({"close": "NaN"}, "NON_NUMERIC_PRICE"),
    ({"volume": None}, "MISSING_VOLUME"), ({"volume": -1}, "NEGATIVE_VOLUME"),
])
def test_conversion_does_not_repair_invalid_ohlc_or_volume(fields, code):
    row, metadata, policy, _ = _fixture()
    row = replace(row, fields={**row.fields, **fields})
    result = _check(row, metadata, policy)
    assert code in _codes(result) and not result.accepted and not result.conversions
    assert result.quarantine[0].raw_record is row


def test_unknown_currency_and_units_remain_blocked_without_default_vnd():
    row, metadata, policy, _ = _fixture()
    metadata = replace(metadata, currency=None, price_unit=None, volume_unit=None, unit_evidence=None)
    result = _check(row, metadata, policy)
    assert "OWNER_DECISION_REQUIRED" in _codes(result)
    assert not result.accepted and metadata.currency is None


def test_v1_and_v2_identity_scale_behavior_remains_compatible():
    row, metadata, policy, _ = _fixture(factor=Decimal("1"), source_unit="VND")
    legacy = validate_records((row,), policy=ValidationPolicy(frozenset({"HPG"}), frozenset({_PROVIDER})))
    strict = _check(row, metadata, replace(policy, price_scale_conversions=()))
    assert legacy.accepted[0].schema_version == "1.0.0"
    assert strict.accepted[0].schema_version == "2.0.0"
    assert legacy.accepted[0].close == strict.accepted[0].close == Decimal("1.5")
    assert not strict.conversions


def test_quality_and_evidence_bind_conversion_lineage_and_preserve_fixed_states():
    row, metadata, policy, _ = _fixture()
    result = _check(row, metadata, policy)
    quality = build_quality_report(result, universe=_U, exceptions=())
    assert quality["conversions"][0]["policy"]["target_price_unit"] == "VND"
    assert quality["conversions"][0]["independently_verified"] is False
    package = build_evidence_package(result, policy=policy, assessment_as_of=_AT)
    assert not any("SUPPLIED_VALIDATION_MISMATCH" in issue for issue in package["reconciliation_issues"])
    assert package["validation_snapshots"]["recomputed"]["conversions"][0]["record_id"] == row.record_id
    assert package["real_readiness_eligible"] is False
    assert (package["data_readiness"], package["phase_1"], package["phase_2"], package["selected_provider_id"]) == ("NOT_READY", "PARTIAL", "NO", None)


def test_accepted_content_digest_uses_output_units_not_source_scale():
    row, metadata, policy, rule = _fixture()
    converted = _check(row, metadata, policy)
    direct_row = replace(row, fields={
        **row.fields, **{field: getattr(converted.accepted[0], field) for field in ("open", "high", "low", "close")},
        "price_unit": "VND", "price_scale": Decimal("1"),
    })
    direct_metadata = replace(metadata, price_unit="VND", price_scale=Decimal("1"))
    direct_policy = replace(policy, price_scale_conversions=())
    direct = _check(direct_row, direct_metadata, direct_policy)
    first = build_evidence_package(converted, policy=policy, assessment_as_of=_AT)
    second = build_evidence_package(direct, policy=direct_policy, assessment_as_of=_AT)
    assert first["content_digest"] == second["content_digest"]
    assert converted.accepted[0].lineage.identity.price_scale != direct.accepted[0].lineage.identity.price_scale
    assert converted.accepted[0].lineage.content_digest != direct.accepted[0].lineage.content_digest
    assert first["raw_input_digest"] != second["raw_input_digest"]
    assert first["binding_digest"] != second["binding_digest"]
    changed_rule = replace(rule, conversion_evidence="synthetic:other-reviewed-evidence")
    changed_policy = replace(policy, price_scale_conversions=(changed_rule,))
    third = build_evidence_package(_check(row, metadata, changed_policy), policy=changed_policy, assessment_as_of=_AT)
    assert first["content_digest"] == third["content_digest"]
    assert first["binding_digest"] != third["binding_digest"]


def test_nonunit_conversion_remains_a_quality_failure_without_a_policy():
    row, metadata, policy, _ = _fixture()
    result = _check(row, metadata, replace(policy, price_scale_conversions=()))
    quality = build_quality_report(result, universe=_U, exceptions=())
    assert "BLOCKED_UNSUPPORTED_CONVERSION" in quality["validation_failures"]
    assert quality["real_readiness_eligible"] is False


def test_explicit_non_vnd_currency_is_preserved_without_fx_or_defaults():
    row, metadata, policy, rule = _fixture()
    row = replace(row, fields={**row.fields, "currency": "EUR", "price_unit": "synthetic_thousand_EUR"})
    metadata = replace(metadata, currency="EUR", price_unit="synthetic_thousand_EUR")
    rule = replace(rule, source_series_identity=metadata.series_identity, target_currency="EUR", target_price_unit="EUR")
    result = _check(row, metadata, replace(policy, price_scale_conversions=(rule,)))
    assert result.accepted[0].currency == "EUR"
    assert result.accepted[0].close == Decimal("1500")


def test_all16_converted_series_compose_with_coverage_quality_and_evidence():
    rows, sidecars, rules = [], [], []
    for symbol in _U.all_tickers:
        kind = InstrumentType.STOCK if symbol in _U.stock_tickers else InstrumentType.INDEX
        row, metadata, policy, rule = _fixture(kind=kind)
        source_id = "synthetic:source:" + symbol
        row = replace(row, record_id="synthetic:raw:" + symbol,
                      fields={**row.fields, "ticker": symbol},
                      provenance=replace(row.provenance, source_record_id=source_id))
        metadata = replace(metadata, symbol=symbol, source_symbol=symbol)
        rules.append(replace(rule, policy_id="synthetic:conversion:" + symbol, source_series_identity=metadata.series_identity))
        rows.append(row)
        sidecars.append(metadata)
    policy = replace(policy, price_scale_conversions=tuple(rules))
    result = validate_security_records(rows, metadata=sidecars, policy=policy, provider_status=ProviderStatus.AVAILABLE)
    assert result.is_valid and len(result.accepted) == len(result.conversions) == 16
    start = date(2021, 12, 1)
    window = CoverageWindow(start, _DAY, _AT, "WINDOW-P1", "synthetic:window-decision", True, None)
    chunk = RetrievalChunk(start, _DAY, 1, 1, True, False, False, False, "synthetic:chunk")
    retrieval = {symbol: RetrievalScopeEvidence(
        start, _DAY, (chunk,), "synthetic:query", "synthetic:completeness", "synthetic:calendar",
        "synthetic-calendar-v1", start, _DAY, (),
    ) for symbol in _U.all_tickers}
    coverage = build_coverage_report(result, policy=policy, window=window, retrieval=retrieval, exceptions=())
    quality = build_quality_report(result, universe=_U, exceptions=())
    assert coverage["software_report_status"] == quality["software_quality_status"] == "PASS"
    assert len(coverage["instruments"]) == len(quality["conversions"]) == 16
    package = build_evidence_package(result, policy=policy, window=window, retrieval=retrieval,
                                     assessment_as_of=_AT, exceptions=())
    assert package["coverage_report"]["totals"]["accepted_count"] == 16
    assert not package["reconciliation_issues"]
    assert all(item["policy"]["owner_approved"] is True for item in package["quality_report"]["conversions"])
    assert package["real_readiness_eligible"] is False
    assert package["data_readiness"] == "NOT_READY"
