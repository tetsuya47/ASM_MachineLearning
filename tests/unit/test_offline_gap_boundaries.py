"""B1-B4 regressions: declared synthetic facts, never source acceptance."""

from dataclasses import replace
from decimal import Decimal

import pytest

from asm_ml.config.loader import UniverseConfig
from asm_ml.core.errors import ContractError
from asm_ml.data.readiness.quality import build_quality_report
from asm_ml.data.validation import VolumeState
from unit.test_strict_daily import _AT, _T, _U, _bundle, _check, _codes, _policy, _raw_with


def test_b1_an_entire_internally_consistent_replacement_universe_is_rejected():
    rows, metadata = _bundle()
    other = UniverseConfig(tuple(f"SYNTH_STOCK_{i}" for i in range(10)),
                           tuple(f"SYNTH_INDEX_{i}" for i in range(6)), _U.cross_sector_status)
    mapping = dict(zip(_U.all_tickers, other.all_tickers))
    for index, item in enumerate(metadata):
        symbol = mapping[item.symbol]
        metadata[index] = replace(item, symbol=symbol, source_symbol=symbol)
        rows[index] = _raw_with(rows[index], ticker=symbol)
    policy = _policy(
        universe=other, expected_sessions={symbol: _T for symbol in other.all_tickers},
        calendar_evidence={symbol: "synthetic:calendar" for symbol in other.all_tickers},
        calendar_verified={symbol: True for symbol in other.all_tickers},
        latest_completed_sessions={symbol: _T[-1] for symbol in other.all_tickers},
    )
    result = _check(rows, metadata, policy)
    assert {"INVALID_UNIVERSE", "UNEXPECTED_INSTRUMENT", "MISSING_INSTRUMENT"} <= _codes(result)
    assert not result.accepted and len(result.quarantine) == len(rows)
    assert result.records == tuple(rows) and result.real_readiness_eligible is False


def test_b1_caller_cannot_swap_approved_stock_and_index_roles():
    universe = replace(_U, stock_tickers=_U.stock_tickers[:-1] + (_U.market_indices[0],),
                       market_indices=(_U.stock_tickers[-1],) + _U.market_indices[1:])
    result = _check(policy=_policy(universe=universe))
    assert "INVALID_UNIVERSE" in _codes(result) and not result.is_valid


def test_b1_approved_sets_may_be_supplied_in_a_different_order():
    universe = replace(_U, stock_tickers=_U.stock_tickers[::-1], market_indices=_U.market_indices[::-1])
    assert _check(policy=_policy(universe=universe)).is_valid


@pytest.mark.parametrize("field", ["interval", "source_resolution", "resolution_evidence"])
@pytest.mark.parametrize("value", [None, "", "unknown", "placeholder", "TBD"])
def test_b2_missing_resolution_facts_never_receive_daily_defaults(field, value):
    rows, metadata = _bundle()
    metadata[0] = replace(metadata[0], **{field: value})
    result = _check(rows, metadata)
    assert "OWNER_DECISION_REQUIRED" in _codes(result) and 0 not in result.accepted_raw_indices


@pytest.mark.parametrize("field,value,code", [
    ("interval", "1m", "INTERVAL_MISMATCH"),
    ("interval", "5m", "INTERVAL_MISMATCH"),
    ("source_resolution", "1m", "SOURCE_RESOLUTION_MISMATCH"),
    ("source_resolution", "5D", "SOURCE_RESOLUTION_MISMATCH"),
    ("source_resolution", "UNREVIEWED_ALIAS", "SOURCE_RESOLUTION_MISMATCH"),
])
def test_b2_non_daily_resolution_and_unreviewed_aliases_fail_closed(field, value, code):
    rows, metadata = _bundle()
    metadata[0] = replace(metadata[0], **{field: value})
    result = _check(rows, metadata)
    assert code in _codes(result) and 0 not in result.accepted_raw_indices


@pytest.mark.parametrize("field,value", [("interval", "1m"), ("source_resolution", "5m"),
                                         ("interval", None), ("source_resolution", "unknown")])
def test_b2_raw_resolution_contradictions_cannot_be_hidden_by_sidecar(field, value):
    rows, metadata = _bundle()
    rows[0] = _raw_with(rows[0], **{field: value})
    result = _check(rows, metadata)
    assert "SERIES_METADATA_MISMATCH" in _codes(result) and 0 not in result.accepted_raw_indices
    assert result.records[0] is rows[0] and rows[0].fields[field] == value


def test_b2_resolution_is_part_of_series_identity_and_quality_lineage():
    rows, metadata = _bundle()
    assert metadata[0].series_identity[-2:] == ("1d", "1D")
    metadata[0] = replace(metadata[0], source_resolution="1d")
    result = _check(rows, metadata)
    assert "SERIES_INCONSISTENT" in _codes(result) and 0 not in result.accepted_raw_indices
    quality = build_quality_report(result, universe=_U, exceptions=())
    identity = quality["instruments"][0]["raw_identities"][0]
    assert identity["interval"] == "1d" and identity["source_resolution"] == "1d"
    assert identity["resolution_evidence"] == "synthetic:daily-resolution"


@pytest.mark.parametrize("field", ["availability_basis", "availability_evidence"])
@pytest.mark.parametrize("value", ["unknown", " UNKNOWN ", "unverified", "not-verifiable", "none",
                                  "null", "n/a", "TBD", "TODO", "placeholder", "<evidence>",
                                  "${EVIDENCE}", "{{evidence}}", "TODO: supply proof", "-",
                                  "placeholder-evidence", "TODO evidence", "TBD_reference"])
def test_b3_sentinel_availability_is_missing_evidence_not_a_validated_fact(field, value):
    rows, metadata = _bundle()
    provenance = replace(rows[0].provenance, **{field: value})
    rows[0] = replace(rows[0], provenance=provenance)
    result = _check(rows, metadata)
    assert "AVAILABILITY_EVIDENCE_UNKNOWN" in _codes(result)
    assert 0 not in result.accepted_raw_indices and result.records[0].provenance is provenance
    quality = build_quality_report(result, universe=_U, exceptions=())
    assert "AVAILABILITY_EVIDENCE_UNKNOWN" in quality["missing_evidence"]
    assert "AVAILABILITY_EVIDENCE_UNKNOWN" not in quality["validation_failures"]


@pytest.mark.parametrize("field", ["availability_basis", "availability_evidence"])
@pytest.mark.parametrize("value,code", [(None, "AVAILABILITY_EVIDENCE_REQUIRED"),
                                       ("", "INVALID_AVAILABILITY_EVIDENCE"),
                                       ("  ", "INVALID_AVAILABILITY_EVIDENCE")])
def test_b3_structurally_absent_evidence_retains_the_existing_v1_contract_error(field, value, code):
    rows, _ = _bundle()
    with pytest.raises(ContractError) as caught:
        replace(rows[0].provenance, **{field: value})
    assert caught.value.code == code


def test_b3_explicit_references_pass_structurally_but_never_approve_real_evidence():
    rows, metadata = _bundle()
    provenance = replace(rows[0].provenance, availability_basis="synthetic:rule-v1",
                         availability_evidence="synthetic:record:original-vintage")
    rows[0] = replace(rows[0], provenance=provenance)
    result = _check(rows, metadata)
    assert result.is_valid and result.real_readiness_eligible is False
    assert rows[0].provenance.available_at < rows[0].provenance.retrieved_at


def test_b3_missing_availability_is_retained_without_copying_retrieval():
    rows, metadata = _bundle()
    rows[0] = replace(rows[0], provenance=replace(rows[0].provenance, available_at=None,
                                               availability_basis=None, availability_evidence=None))
    result = _check(rows, metadata)
    assert "AVAILABILITY_UNKNOWN" in _codes(result) and 0 not in result.accepted_raw_indices
    assert rows[0].provenance.available_at is None


@pytest.mark.parametrize("state,value,code", [
    (VolumeState.MISSING, None, "MISSING_VOLUME_OBSERVATION"),
    (VolumeState.UPSTREAM_IMPUTED_ZERO, 0, "UPSTREAM_IMPUTED_VOLUME"),
    (VolumeState.UNKNOWN, 0, "VOLUME_FIDELITY_UNKNOWN"),
    (None, 0, "VOLUME_FIDELITY_UNKNOWN"),
    ("observed", 0, "INVALID_VOLUME_STATE"),
])
def test_b4_missing_imputed_or_unknown_volume_is_quarantined_with_raw_lineage(state, value, code):
    rows, metadata = _bundle()
    rows[0] = _raw_with(rows[0], volume=value)
    metadata[0] = replace(metadata[0], volume_state=state)
    result = _check(rows, metadata)
    assert code in _codes(result) and 0 not in result.accepted_raw_indices
    assert result.quarantine[0].raw_record is rows[0] and rows[0].fields["volume"] == value
    assert result.metadata[0] is metadata[0]


@pytest.mark.parametrize("value", [0, Decimal("0"), "0", 10])
def test_b4_observed_zero_or_positive_volume_needs_explicit_fidelity_evidence(value):
    rows, metadata = _bundle()
    rows[0] = _raw_with(rows[0], volume=value)
    result = _check(rows, metadata)
    assert result.is_valid and result.accepted[0].volume == Decimal(str(value))
    assert rows[0].fields["volume"] == value and result.real_readiness_eligible is False
    quality = build_quality_report(result, universe=_U, exceptions=())
    identity = quality["instruments"][0]["raw_identities"][0]
    assert identity["volume_state"] == "observed" and identity["volume_evidence"].startswith("synthetic:")


@pytest.mark.parametrize("evidence", [None, "", "unknown", "placeholder"])
def test_b4_zero_without_fidelity_evidence_is_never_inferred_observed(evidence):
    rows, metadata = _bundle()
    rows[0] = _raw_with(rows[0], volume=0)
    metadata[0] = replace(metadata[0], volume_evidence=evidence)
    result = _check(rows, metadata)
    assert "VOLUME_FIDELITY_UNKNOWN" in _codes(result) and 0 not in result.accepted_raw_indices


@pytest.mark.parametrize("state,value", [(VolumeState.MISSING, 0), (VolumeState.UPSTREAM_IMPUTED_ZERO, 10)])
def test_b4_fidelity_declarations_cannot_contradict_original_volume(state, value):
    rows, metadata = _bundle()
    rows[0] = _raw_with(rows[0], volume=value)
    metadata[0] = replace(metadata[0], volume_state=state)
    result = _check(rows, metadata)
    assert "VOLUME_STATE_MISMATCH" in _codes(result) and 0 not in result.accepted_raw_indices


def test_b4_raw_upstream_imputation_cannot_be_hidden_by_observed_sidecar():
    rows, metadata = _bundle()
    rows[0] = _raw_with(rows[0], volume=0, volume_state="upstream_imputed_zero")
    result = _check(rows, metadata)
    assert "VOLUME_STATE_MISMATCH" in _codes(result) and 0 not in result.accepted_raw_indices
