"""Known descriptive statistics on generated in-memory observations only."""

from dataclasses import FrozenInstanceError, replace
from datetime import date, timedelta
from decimal import Decimal, Overflow, ROUND_CEILING, ROUND_FLOOR, localcontext

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import DailyPanel, EvidenceClass
from asm_ml.research import summarize_daily_panel
from unit.research_fixtures import UNIVERSE, daily_panel, normalized_row


def _panel(values, scopes=None):
    sessions = tuple(date(2026, 1, 1) + timedelta(days=index) for index in range(max(map(len, values.values()))))
    rows = tuple(normalized_row(symbol, session, close)
                 for symbol, closes in values.items() for session, close in zip(sessions, closes))
    return DailyPanel(rows, UNIVERSE, scopes or {symbol: sessions[:len(closes)] for symbol, closes in values.items()},
                      EvidenceClass.SYNTHETIC, "synthetic-eda-panel")


def test_known_ohlcv_summary_keeps_population_deviation():
    panel = _panel({"VIC": (10, 20, 30)})
    report = summarize_daily_panel(panel)
    series = report.series_for("VIC")
    close = series.numeric_statistics["close"]
    assert close.count == 3
    assert close.minimum == 10 and close.maximum == 30
    assert close.mean == 20
    assert float(close.population_std) == pytest.approx((200 / 3) ** 0.5)
    assert series.numeric_statistics["open"] == close
    assert series.numeric_statistics["high"].mean == 21
    assert series.numeric_statistics["low"].mean == 19
    assert series.numeric_statistics["volume"].mean == 10
    assert series.numeric_statistics["volume"].population_std == 0
    assert report.statistics_convention == "decimal50_population_unannualized"
    assert report.horizon == "1d"


def test_known_simple_return_summary_never_includes_initial_zero():
    series = summarize_daily_panel(_panel({"VIC": (10, 20, 10)})).series_for("VIC")
    assert tuple(row.value for row in series.returns) == (Decimal(1), Decimal("-0.5"))
    assert series.return_statistics.count == 2
    assert series.return_statistics.mean == Decimal("0.25")
    assert series.return_statistics.population_std == Decimal("0.75")
    assert all(row.start_session < row.end_session for row in series.returns)


def test_missing_leading_trailing_and_unobserved_scopes_remain_explicit():
    sessions = tuple(date(2026, 1, 1) + timedelta(days=index) for index in range(5))
    rows = tuple(normalized_row("VIC", session, 10) for session in sessions[1:3])
    panel = DailyPanel(rows, UNIVERSE, {"VIC": sessions, "VNINDEX": sessions}, EvidenceClass.SYNTHETIC, "missing-eda")
    report = summarize_daily_panel(panel)
    observed = report.series_for("VIC")
    assert observed.expected_count == 5 and observed.observed_count == 2 and observed.missing_count == 3
    assert observed.missing_sessions == (sessions[0], sessions[3], sessions[4])
    absent = report.series_for("VNINDEX")
    assert absent.observed_count == 0 and absent.missing_sessions == sessions
    assert absent.source_id is None and absent.exchange is None and absent.adjustment_policy is None
    assert absent.source_provenance == ()
    assert absent.numeric_statistics["close"].mean is None
    assert absent.numeric_statistics["close"].population_std is None
    assert absent.return_statistics.count == 0
    assert report.correlations[0].undefined_reason == "insufficient_paired_returns"


def test_single_observation_has_zero_price_deviation_and_no_return_statistic():
    series = summarize_daily_panel(_panel({"VIC": (10,)})).series_for("VIC")
    assert series.numeric_statistics["close"].population_std == 0
    assert series.return_statistics.count == 0
    assert series.return_statistics.minimum is None
    assert series.return_statistics.maximum is None
    assert series.return_statistics.mean is None
    assert series.return_statistics.population_std is None


def test_stock_price_and_index_level_are_never_pooled_or_assigned_same_currency():
    report = summarize_daily_panel(_panel({"VIC": (10, 20), "VNINDEX": (1000, 1100)}))
    assert report.series_for("VIC").numeric_statistics["close"].mean == 15
    assert report.series_for("VNINDEX").numeric_statistics["close"].mean == 1050
    assert report.series_for("VIC").currency == "VND"
    assert report.series_for("VNINDEX").currency is None
    assert report.series_for("VIC").instrument_type.value == "STOCK"
    assert report.series_for("VNINDEX").instrument_type.value == "INDEX"


def test_unknown_availability_is_visible_and_not_replaced_by_retrieval():
    panel = daily_panel()
    rows = tuple(replace(row, provenance=replace(row.provenance, available_at=None,
                                                availability_basis=None, availability_evidence=None))
                 if index == 1 else row for index, row in enumerate(panel.records))
    series = summarize_daily_panel(replace(panel, records=rows)).series_for("VIC")
    assert series.unknown_availability_count == 1
    assert series.returns[0].available_at is None
    assert series.returns[1].available_at is None
    assert series.returns[2].available_at == rows[-1].available_at
    assert series.source_provenance[1].retrieved_at == rows[1].retrieved_at


def test_numeric_volume_zero_does_not_assert_observed_volume_semantics():
    panel = daily_panel()
    rows = tuple(replace(row, volume=Decimal(0)) if index == 1 else row for index, row in enumerate(panel.records))
    series = summarize_daily_panel(replace(panel, records=rows)).series_for("VIC")
    assert series.numeric_zero_volume_count == 1
    assert series.volume_semantics == "normalized_numeric_only"
    assert series.numeric_statistics["volume"].minimum == 0


@pytest.mark.parametrize("right_closes,expected", [((20, 40, 40, 80), 1), ((20, 10, 10, 5), -1)])
def test_correlation_matches_known_dimensionless_returns(right_closes, expected):
    panel = _panel({"VIC": (10, 20, 20, 40), "VNINDEX": right_closes})
    correlation = summarize_daily_panel(panel).correlations[0]
    assert correlation.paired_count == 3
    assert float(correlation.value) == pytest.approx(expected)
    assert correlation.undefined_reason is None
    assert correlation.left_source_id == correlation.right_source_id == "synthetic-research"


@pytest.mark.parametrize("right_closes", [(20, 20, 20, 20), (20, 40, 80, 160)])
def test_zero_variance_correlation_is_undefined(right_closes):
    result = summarize_daily_panel(_panel({"VIC": (10, 20, 20, 40), "VNINDEX": right_closes})).correlations[0]
    assert result.value is None and result.undefined_reason == "zero_variance"


def test_same_end_session_with_different_start_does_not_form_correlation_pair():
    days = tuple(date(2026, 1, 1) + timedelta(days=index) for index in range(5))
    scopes = {"VIC": days, "VNINDEX": (days[0], days[2], days[3], days[4])}
    rows = tuple(normalized_row(symbol, session, close)
                 for symbol, closes in (("VIC", (10, 20, 10, 20, 20)), ("VNINDEX", (30, 60, 30, 60)))
                 for session, close in zip(scopes[symbol], closes))
    result = summarize_daily_panel(DailyPanel(rows, UNIVERSE, scopes, EvidenceClass.SYNTHETIC, "session-intervals")).correlations[0]
    assert result.paired_intervals == ((days[2], days[3]), (days[3], days[4]))
    assert result.paired_count == 2


def test_source_identity_and_record_provenance_are_retained_per_series():
    panel = _panel({"VIC": (10, 20, 20), "VNINDEX": (20, 10, 10)})
    rows = tuple(replace(row, provenance=replace(row.provenance, provider_id="second-synthetic-source"))
                 if row.symbol == "VNINDEX" else row for row in panel.records)
    panel = replace(panel, records=rows)
    report = summarize_daily_panel(panel)
    series = report.series_for("VNINDEX")
    assert series.source_id == "second-synthetic-source"
    assert series.source_provenance == tuple(row.provenance for row in panel.records_for("VNINDEX"))
    assert series.source_record_ids == tuple(row.provenance.source_record_id for row in panel.records_for("VNINDEX"))
    assert series.exchange == "SYNTHETIC_EXCHANGE"
    assert series.adjustment_policy == "unadjusted"
    assert report.correlations[0].right_source_id == "second-synthetic-source"


def test_finite_decimal_price_range_does_not_overflow_through_float_conversion():
    panel = daily_panel(closes=(10, 10, 10, 10))
    prices = (Decimal("1E10000"), Decimal("2E10000"), Decimal("1E10000"), Decimal("2E10000"))
    rows = tuple(replace(row, open=value, high=value, low=value, close=value)
                 for row, value in zip(panel.records, prices))
    series = summarize_daily_panel(replace(panel, records=rows)).series_for("VIC")
    assert series.numeric_statistics["close"].mean == Decimal("1.5E10000")
    assert series.numeric_statistics["close"].population_std == Decimal("5E9999")
    assert tuple(row.value for row in series.returns) == (Decimal(1), Decimal("-0.5"), Decimal(1))


def test_unrepresentable_ratio_fails_with_stable_contract_error():
    panel = daily_panel(closes=(10, 10, 10, 10))
    prices = (Decimal("1E-999999999999999999"), Decimal("1E999999999999999999"), Decimal(10), Decimal(10))
    rows = tuple(replace(row, open=value, high=value, low=value, close=value)
                 for row, value in zip(panel.records, prices))
    with pytest.raises(ContractError) as error:
        summarize_daily_panel(replace(panel, records=rows))
    assert error.value.code == "EDA_NUMERIC_RANGE"


def test_results_are_immutable_canonical_and_bound_to_input():
    panel = _panel({"VIC": (10, 20, 10), "VNINDEX": (100, 110, 100)})
    report = summarize_daily_panel(panel)
    reordered = replace(panel, records=tuple(reversed(panel.records)))
    assert summarize_daily_panel(reordered) == report
    assert report.panel_digest == panel.content_digest
    assert report.dataset_id == panel.dataset_id
    assert report.evidence_class is EvidenceClass.SYNTHETIC
    assert report.real_readiness_eligible is False
    with pytest.raises(TypeError):
        report.series_for("VIC").numeric_statistics["close"] = None
    with pytest.raises(FrozenInstanceError):
        report.dataset_id = "changed"
    changed = replace(panel, dataset_id="other-synthetic-dataset")
    assert summarize_daily_panel(changed).content_digest != report.content_digest


@pytest.mark.parametrize("rounding", [ROUND_CEILING, ROUND_FLOOR])
def test_local_decimal_statistics_do_not_depend_on_caller_context(rounding):
    panel = _panel({"VIC": (10, 20, 30)})
    expected = summarize_daily_panel(panel)
    with localcontext() as context:
        context.prec = 6
        context.rounding = rounding
        context.traps[Overflow] = False
        assert summarize_daily_panel(panel) == expected
        assert context.prec == 6
        assert context.rounding == rounding
        assert context.traps[Overflow] is False


@pytest.mark.parametrize("evidence_class", list(EvidenceClass))
def test_summary_does_not_promote_input_origin_to_data_acceptance(evidence_class):
    report = summarize_daily_panel(daily_panel(evidence_class=evidence_class))
    assert report.evidence_class is evidence_class
    assert report.real_readiness_eligible is False


@pytest.mark.parametrize("bad", [None, {}, (), "panel", 1])
def test_invalid_panel_is_rejected_before_processing(bad):
    with pytest.raises(ContractError) as error:
        summarize_daily_panel(bad)
    assert error.value.code == "INVALID_EDA_PANEL"


def test_unscoped_symbol_request_has_stable_error():
    report = summarize_daily_panel(daily_panel())
    with pytest.raises(ContractError) as error:
        report.series_for("HPG")
    assert error.value.code == "UNKNOWN_EDA_SYMBOL"
