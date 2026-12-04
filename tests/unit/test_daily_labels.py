"""Daily label and panel contracts on independent generated fixtures only."""

from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from asm_ml.config.loader import UniverseConfig
from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import InstrumentType
from asm_ml.data.panel import DailyPanel, EvidenceClass
from asm_ml.forecasting import LabelRow, LabelSet, generate_daily_labels
from unit.research_fixtures import SESSIONS, UNIVERSE, daily_panel, normalized_row


def _code(code, factory):
    with pytest.raises(ContractError) as error:
        factory()
    assert error.value.code == code


def test_labels_up_flat_down_and_last_session_unlabeled():
    panel = daily_panel()
    result = generate_daily_labels(panel)
    assert [row.target for row in result.rows] == [1, 0, 0, None]
    assert len(result.labeled) == 3 and len(result.unlabeled) == 1
    assert result.rows[0].trading_date == date(2026, 11, 27)
    assert result.rows[0].target_end_session == date(2026, 11, 30)
    assert result.rows[-1].unlabeled_reason == "NO_NEXT_SESSION_IN_SCOPE"
    assert result.horizon == "1d" and result.panel_digest == panel.content_digest
    assert result.real_readiness_eligible is panel.real_readiness_eligible is False


def test_label_does_not_bridge_a_missing_expected_trading_session():
    panel = daily_panel()
    _code("PANEL_SESSION_GAP", lambda: replace(panel, records=(panel.records[0], panel.records[2])))


def test_last_observed_row_with_missing_next_session_stays_unlabeled():
    panel = daily_panel(closes=(10, 11))
    result = generate_daily_labels(panel)
    last = result.rows[-1]
    assert last.target is None and last.target_end_session == SESSIONS[2]
    assert last.unlabeled_reason == "NEXT_SESSION_UNOBSERVED"
    assert last.successor_provenance is None and last.target_available_at is None


def test_single_observation_and_indices_have_no_fabricated_targets():
    panel = daily_panel(symbols=("VIC", "VNINDEX"), closes=(10,))
    result = generate_daily_labels(panel)
    assert [row.symbol for row in result.rows] == ["VIC"]
    assert result.rows[0].target is None
    assert generate_daily_labels(daily_panel(symbols=("VN30",))).rows == ()


def test_unordered_input_rows_are_explicitly_canonicalized_without_mutating_input():
    source = daily_panel(symbols=("VIC", "VHM"))
    original = list(reversed(source.records))
    snapshot = tuple(original)
    panel = replace(source, records=original)
    assert tuple(original) == snapshot
    assert panel.records == source.records
    assert panel.ordering_policy == "canonical_symbol_date"
    assert panel.content_digest == source.content_digest
    assert generate_daily_labels(panel).content_digest == generate_daily_labels(source).content_digest


def test_per_ticker_outcomes_never_cross_instrument_boundary():
    records = (normalized_row("VIC", SESSIONS[0], 10), normalized_row("VHM", SESSIONS[0], 30),
               normalized_row("VIC", SESSIONS[1], 11), normalized_row("VHM", SESSIONS[1], 20))
    panel = DailyPanel(records, UNIVERSE, {"VIC": SESSIONS, "VHM": SESSIONS}, EvidenceClass.SYNTHETIC, "synthetic-panel")
    targets = {row.key: row.target for row in generate_daily_labels(panel).rows}
    assert targets[("VIC", SESSIONS[0])] == 1 and targets[("VHM", SESSIONS[0])] == 0


def test_provenance_is_retained_and_availability_uses_both_source_instants():
    panel = daily_panel(closes=(10, 11))
    first, second = panel.records
    late = second.available_at + timedelta(hours=1)
    first = replace(first, provenance=replace(first.provenance, available_at=late))
    panel = replace(panel, records=(first, second))
    label = generate_daily_labels(panel).rows[0]
    assert label.current_provenance is first.provenance
    assert label.successor_provenance is second.provenance
    assert label.target_available_at == late
    assert label.latest_retrieved_at == second.retrieved_at


@pytest.mark.parametrize("which", [0, 1])
def test_unknown_availability_is_never_inferred_from_retrieval(which):
    panel = daily_panel(closes=(10, 11))
    records = list(panel.records)
    records[which] = replace(records[which], provenance=replace(
        records[which].provenance, available_at=None, availability_basis=None, availability_evidence=None))
    label = generate_daily_labels(replace(panel, records=records)).rows[0]
    assert label.target == 1 and label.target_available_at is None
    assert label.latest_retrieved_at is not None


def test_inputs_and_outputs_remain_immutable_and_detached_from_caller_containers():
    panel = daily_panel()
    scopes = {"VIC": list(SESSIONS)}
    other = replace(panel, sessions=scopes)
    scopes["VIC"].pop()
    assert other.sessions["VIC"] == SESSIONS
    with pytest.raises(TypeError):
        other.sessions["VIC"] = ()
    result = generate_daily_labels(other)
    with pytest.raises(FrozenInstanceError):
        result.rows[0].target = 0
    with pytest.raises(FrozenInstanceError):
        result.rows = ()


def test_universe_sequences_are_copied_and_malformed_mutable_metadata_is_rejected():
    stocks, indices = list(UNIVERSE.stock_tickers), list(UNIVERSE.market_indices)
    universe = UniverseConfig(stocks, indices, UNIVERSE.cross_sector_status)
    panel = replace(daily_panel(), universe=universe)
    stocks.pop()
    indices.pop()
    assert panel.universe == UNIVERSE
    _code("INVALID_PANEL_UNIVERSE", lambda: replace(panel, universe=replace(UNIVERSE, cross_sector_status={})))


def test_panel_and_label_digests_bind_supplied_scope_origin_and_source_evidence():
    panel = daily_panel(closes=(10, 11))
    original = generate_daily_labels(panel)
    changes = (
        replace(panel, sessions={"VIC": SESSIONS[:3]}),
        replace(panel, evidence_class=EvidenceClass.OFFLINE_DEVELOPMENT),
        replace(panel, records=(replace(panel.records[0], provenance=replace(
            panel.records[0].provenance, availability_evidence="synthetic:revised-evidence")), panel.records[1])),
    )
    assert all(item.content_digest != panel.content_digest for item in changes)
    assert all(generate_daily_labels(item).content_digest != original.content_digest for item in changes)


@pytest.mark.parametrize("change,code", [
    ({"records": ()}, "EMPTY_PANEL"),
    ({"records": (object(),)}, "INVALID_PANEL_RECORDS"),
    ({"sessions": {}}, "PANEL_SESSION_SCOPE_REQUIRED"),
    ({"sessions": {"VIC": SESSIONS[:-1]}}, "UNKNOWN_PANEL_SESSION"),
    ({"sessions": {"VIC": tuple(reversed(SESSIONS))}}, "INVALID_SESSION_ORDER"),
    ({"sessions": {"VIC": (SESSIONS[0],) * 2}}, "INVALID_SESSION_ORDER"),
    ({"sessions": {"OTHER": SESSIONS}}, "UNKNOWN_SESSION_SYMBOL"),
    ({"sessions": {"VIC": ()}}, "INVALID_PANEL_SESSIONS"),
    ({"sessions": {"VIC": (datetime(2026, 11, 27, tzinfo=timezone.utc),)}}, "INVALID_PANEL_SESSIONS"),
    ({"evidence_class": "synthetic"}, "INVALID_EVIDENCE_CLASS"),
    ({"dataset_id": " "}, "INVALID_DATASET_ID"),
    ({"schema_version": "9"}, "UNSUPPORTED_PANEL_SCHEMA"),
])
def test_panel_rejects_missing_or_malformed_boundaries(change, code):
    _code(code, lambda: replace(daily_panel(), **change))


def test_duplicate_logical_keys_are_rejected_without_deduplication():
    panel = daily_panel()
    _code("DUPLICATE_PANEL_KEY", lambda: replace(panel, records=panel.records + panel.records[:1]))


def test_roles_and_entire_replacement_universes_cannot_be_forged():
    panel = daily_panel(closes=(10,))
    index_role = replace(panel.records[0], instrument_type=InstrumentType.INDEX, currency=None)
    _code("PANEL_INSTRUMENT_ROLE_MISMATCH", lambda: replace(panel, records=(index_role,)))
    forged = UniverseConfig(tuple("S" + str(i) for i in range(10)), tuple("I" + str(i) for i in range(6)), "synthetic")
    _code("INVALID_PANEL_UNIVERSE", lambda: replace(panel, universe=forged))
    _code("UNKNOWN_PANEL_SYMBOL", lambda: replace(panel, records=(replace(panel.records[0], symbol="SYN"),)))


@pytest.mark.parametrize("changes", [
    {"exchange": "SYNTHETIC_OTHER"}, {"currency": "USD"}, {"adjustment_policy": "adjusted"},
])
def test_mixed_series_metadata_is_rejected(changes):
    panel = daily_panel(closes=(10, 11))
    records = panel.records[:1] + (replace(panel.records[1], **changes),)
    _code("PANEL_SERIES_MISMATCH", lambda: replace(panel, records=records))


def test_mixed_sources_are_not_merged_or_fallen_back():
    panel = daily_panel(closes=(10, 11))
    records = panel.records[:1] + (replace(panel.records[1], provenance=replace(
        panel.records[1].provenance, provider_id="synthetic-other-source")),)
    _code("PANEL_SERIES_MISMATCH", lambda: replace(panel, records=records))


def test_label_change_is_local_to_the_outcome_and_never_mutates_source_observations():
    panel = daily_panel()
    baseline = generate_daily_labels(panel)
    changed = replace(panel.records[-1], open=Decimal("20"), close=Decimal("20"),
                      high=Decimal("21"), low=Decimal("19"))
    updated = generate_daily_labels(replace(panel, records=panel.records[:-1] + (changed,)))
    assert updated.rows[:2] == baseline.rows[:2]
    assert updated.rows[2].target == 1 and baseline.rows[2].target == 0
    assert panel.records[-1].close == Decimal("9")
    assert baseline.content_digest != updated.content_digest


@pytest.mark.parametrize("evidence_class", list(EvidenceClass))
def test_declared_origin_never_promotes_real_data_acceptance(evidence_class):
    panel = daily_panel(evidence_class=evidence_class)
    result = generate_daily_labels(panel)
    assert result.evidence_class is evidence_class
    assert panel.real_readiness_eligible is result.real_readiness_eligible is False


def test_label_contracts_reject_forged_targets_times_order_and_versions():
    labels = generate_daily_labels(daily_panel())
    _code("INVALID_LABEL_INPUT", lambda: generate_daily_labels(labels))
    _code("INVALID_LABEL_TARGET", lambda: replace(labels.rows[0], target=True))
    _code("INVALID_LABEL_TIMESTAMPS", lambda: replace(labels.rows[0], target_available_at=None))
    _code("INVALID_UNLABELED_ROW", lambda: replace(labels.rows[-1], successor_provenance=labels.rows[0].current_provenance))
    _code("INVALID_LABEL_ORDER", lambda: replace(labels, rows=tuple(reversed(labels.rows))))
    _code("INVALID_LABEL_ORDER", lambda: replace(labels, rows=labels.rows + labels.rows[:1]))
    _code("INVALID_LABEL_SET", lambda: replace(labels, schema_version="9"))
    assert isinstance(labels, LabelSet) and isinstance(labels.rows[0], LabelRow)
