"""Known arithmetic and causal contracts on isolated synthetic panels only."""

from dataclasses import FrozenInstanceError, replace
from datetime import date, timedelta
from decimal import Decimal
from math import isfinite, log, sqrt

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import DailyPanel, EvidenceClass
from asm_ml.features import FeatureConfig, FeatureRow, FeatureSet, build_daily_features
from unit.research_fixtures import UNIVERSE, daily_panel, normalized_row


def _config(**changes):
    values = dict(return_windows=(1, 2), sma_windows=(2,), ema_windows=(2, 3),
                  rsi_window=2, macd_fast=2, macd_slow=3, macd_signal=2,
                  bollinger_window=2, bollinger_std=2.0, volatility_window=2,
                  volume_change_windows=(1,), close_lags=(1,), return_lags=(1,))
    values.update(changes)
    return FeatureConfig(**values)


def _panel(closes=(10, 12, 11, 15, 15), volumes=None, *, symbols=("VIC",)):
    # These are explicit arbitrary synthetic sessions, not a real calendar.
    sessions = tuple(date(2026, 1, 1) + timedelta(days=index) for index in range(len(closes)))
    volumes = tuple(volumes) if volumes is not None else (10,) * len(closes)
    records = tuple(replace(normalized_row(symbol, session, close), volume=Decimal(str(volume)))
                    for symbol in symbols for session, close, volume in zip(sessions, closes, volumes))
    return DailyPanel(records, UNIVERSE, {symbol: sessions for symbol in symbols},
                      EvidenceClass.SYNTHETIC, "synthetic-daily-features")


def _column(result, name, symbol="VIC"):
    index = result.names.index(name)
    return [row.values[index] for row in result.rows if row.symbol == symbol]


def _assert_column(result, name, expected):
    actual = _column(result, name)
    assert len(actual) == len(expected)
    for observed, value in zip(actual, expected):
        if value is None:
            assert observed is None
        else:
            assert observed == pytest.approx(value, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("name,expected", [
    ("return_1", (None, 1 / 5, -1 / 12, 4 / 11, 0)),
    ("return_2", (None, None, 1 / 10, 1 / 4, 4 / 11)),
    ("log_return_1", (None, log(12 / 10), log(11 / 12), log(15 / 11), 0)),
    ("log_return_2", (None, None, log(11 / 10), log(15 / 12), log(15 / 11))),
    ("sma_2", (None, 11, 11.5, 13, 15)),
    ("ema_2", (None, 11, 11, 41 / 3, 131 / 9)),
    ("ema_3", (None, None, 11, 13, 14)),
    ("rsi_2", (None, None, 200 / 3, 1000 / 11, 1000 / 11)),
    ("macd_2_3", (None, None, 0, 2 / 3, 5 / 9)),
    ("macd_signal_2_3_2", (None, None, None, 1 / 3, 13 / 27)),
    ("macd_histogram_2_3_2", (None, None, None, 1 / 3, 2 / 27)),
    ("bollinger_middle_2", (None, 11, 11.5, 13, 15)),
    ("bollinger_upper_2", (None, 13, 12.5, 17, 15)),
    ("bollinger_lower_2", (None, 9, 10.5, 9, 15)),
    ("volatility_2", (None, None, 17 / 120, 59 / 264, 2 / 11)),
    ("close_lag_1", (None, 10, 12, 11, 15)),
    ("return_lag_1", (None, None, 1 / 5, -1 / 12, 4 / 11)),
])
def test_known_mathematical_values_and_warmup(name, expected):
    _assert_column(build_daily_features(_panel(), _config()), name, expected)


@pytest.mark.parametrize("name,expected", [
    ("return_3", (None, None, None, 3 / 5, -1 / 13, 7 / 11)),
    ("sma_3", (None, None, 34 / 3, 40 / 3, 13, 46 / 3)),
    ("ema_3", (None, None, 34 / 3, 41 / 3, 77 / 6, 185 / 12)),
    ("rsi_3", (None, None, None, 80, 50, 4300 / 59)),
    ("bollinger_upper_3", (None, None, 34 / 3 + sqrt(14) / 2,
                           40 / 3 + sqrt(38) / 2, 13 + sqrt(42) / 2,
                           46 / 3 + sqrt(56) / 2)),
    ("bollinger_lower_3", (None, None, 34 / 3 - sqrt(14) / 2,
                           40 / 3 - sqrt(38) / 2, 13 - sqrt(42) / 2,
                           46 / 3 - sqrt(56) / 2)),
])
def test_three_observation_hand_calculations_and_recursive_updates(name, expected):
    # A non-linear price path distinguishes the seeds and population variance
    # from two-observation shortcuts, sample variance, and adjusted EMA.
    result = build_daily_features(_panel((10, 13, 11, 16, 12, 18)),
                                  _config(return_windows=(3,), sma_windows=(3,),
                                          rsi_window=3, bollinger_window=3, bollinger_std=1.5))
    _assert_column(result, name, expected)


def test_every_default_feature_has_the_exact_first_valid_observation():
    result = build_daily_features(_panel(tuple(10 + index % 7 for index in range(40))))
    # Indices are zero-based. MACD signal needs 26 closes plus 9 finite MACD
    # values: its first result is at index 26 + 9 - 2, not index 8 or 25.
    first_valid = {
        "return_1": 1, "log_return_1": 1,
        "sma_5": 4, "sma_20": 19, "ema_12": 11, "ema_26": 25,
        "rsi_14": 14, "macd_12_26": 25,
        "macd_signal_12_26_9": 33, "macd_histogram_12_26_9": 33,
        "bollinger_middle_20": 19, "bollinger_upper_20": 19,
        "bollinger_lower_20": 19, "volatility_20": 20,
        "volume_change_1": 1, "close_lag_1": 1, "return_lag_1": 2,
    }
    assert set(first_valid) == set(result.names)
    for name, index in first_valid.items():
        values = _column(result, name)
        assert values[:index] == [None] * index, name
        assert all(value is not None and isfinite(value) for value in values[index:]), name


def test_warmup_counts_supplied_observations_across_irregular_session_dates():
    closes = (10, 13, 11, 16, 12, 18)
    sessions = (date(2026, 1, 2), date(2026, 1, 5), date(2026, 1, 12),
                date(2026, 2, 3), date(2026, 2, 27), date(2026, 3, 4))
    irregular = build_daily_features(daily_panel(closes=closes, sessions=sessions), _config())
    contiguous = build_daily_features(_panel(closes), _config())
    assert tuple(row.values for row in irregular.rows) == tuple(row.values for row in contiguous.rows)
    assert tuple(row.trading_date for row in irregular.rows) == sessions
    assert tuple(row.source_sessions for row in irregular.rows) == tuple(
        sessions[:index + 1] for index in range(len(sessions)))


def test_volume_change_uses_the_configured_prior_observation_and_preserves_zero():
    result = build_daily_features(_panel((10,) * 6, volumes=(20, 10, 0, 10, 5, 30)),
                                  _config(volume_change_windows=(2,)))
    _assert_column(result, "volume_change_2", (None, None, -1, 0, None, 2))


def test_genuine_zero_volume_is_distinct_from_undefined_change_after_prior_zero():
    result = build_daily_features(_panel(volumes=(10, 0, 5, 5, 10)), _config())
    _assert_column(result, "volume_change_1", (None, -1, None, 0, 1))


@pytest.mark.parametrize("closes,expected_rsi", [
    ((10, 10, 10, 10, 10), 50),
    ((10, 11, 12, 13, 14), 100),
    ((14, 13, 12, 11, 10), 0),
])
def test_rsi_flat_rising_and_falling_conventions(closes, expected_rsi):
    result = build_daily_features(_panel(closes), _config())
    _assert_column(result, "rsi_2", (None, None, expected_rsi, expected_rsi, expected_rsi))


def test_flat_series_has_zero_indicators_after_correct_warmup_not_before():
    result = build_daily_features(_panel((10,) * 6), _config())
    for name in ("return_1", "log_return_1", "volatility_2", "macd_2_3", "macd_signal_2_3_2", "macd_histogram_2_3_2"):
        values = _column(result, name)
        assert values[0] is None
        assert values[-1] == 0.0
    for name in ("bollinger_middle_2", "bollinger_upper_2", "bollinger_lower_2"):
        _assert_column(result, name, (None, 10, 10, 10, 10, 10))


def test_window_one_and_signal_one_have_explicit_boundary_behavior():
    result = build_daily_features(_panel(), _config(sma_windows=(1,), ema_windows=(1,), rsi_window=1,
                                                    macd_signal=1, bollinger_window=1, volatility_window=1))
    _assert_column(result, "ema_1", (10, 12, 11, 15, 15))
    _assert_column(result, "sma_1", (10, 12, 11, 15, 15))
    _assert_column(result, "rsi_1", (None, 100, 0, 100, 50))
    _assert_column(result, "volatility_1", (None, 0, 0, 0, 0))
    _assert_column(result, "macd_histogram_2_3_1", (None, None, 0, 0, 0))


def test_short_series_retains_every_warmup_row_without_filling_or_dropping():
    panel = daily_panel(closes=(10,))
    result = build_daily_features(panel)
    assert len(result.rows) == 1
    assert all(value is None for value in result.rows[0].values)
    assert len(result.rows[0].values) == len(result.names)


def test_explicit_larger_lags_and_configured_windows_are_used():
    result = build_daily_features(_panel(), _config(return_windows=(3,), sma_windows=(3,),
                                                    volume_change_windows=(2,), close_lags=(2,), return_lags=(2,)))
    _assert_column(result, "return_3", (None, None, None, 0.5, 0.25))
    _assert_column(result, "close_lag_2", (None, None, 10, 12, 11))
    _assert_column(result, "return_lag_2", (None, None, None, 0.2, -1 / 12))
    _assert_column(result, "sma_3", (None, None, 11, 38 / 3, 41 / 3))
    assert "return_1" not in result.names and "sma_2" not in result.names


def test_a_window_larger_than_the_panel_stays_missing_without_large_allocation():
    enormous = 10 ** 100
    config = _config(return_windows=(enormous,), sma_windows=(enormous,), ema_windows=(enormous,),
                     rsi_window=enormous, macd_fast=enormous, macd_slow=enormous + 1,
                     macd_signal=enormous, bollinger_window=enormous, volatility_window=enormous,
                     volume_change_windows=(enormous,), close_lags=(enormous,), return_lags=(enormous,))
    result = build_daily_features(_panel(), config)
    assert all(value is None for row in result.rows for value in row.values)


@pytest.mark.parametrize("field", ("return_windows", "sma_windows", "ema_windows", "volume_change_windows", "close_lags", "return_lags"))
@pytest.mark.parametrize("value", ((), (0,), (-1,), (True,), (1.5,), (1, 1), "2"))
def test_window_sequences_reject_invalid_values_and_duplicates(field, value):
    with pytest.raises(ContractError) as error:
        _config(**{field: value})
    assert error.value.code == "INVALID_FEATURE_CONFIG" and error.value.field == field


@pytest.mark.parametrize("field", ("rsi_window", "macd_fast", "macd_slow", "macd_signal", "bollinger_window", "volatility_window"))
@pytest.mark.parametrize("value", (0, -1, True, 1.5, None))
def test_scalar_windows_reject_invalid_values(field, value):
    with pytest.raises(ContractError) as error:
        _config(**{field: value})
    assert error.value.code == "INVALID_FEATURE_CONFIG" and error.value.field == field


@pytest.mark.parametrize("changes", ({"macd_fast": 3, "macd_slow": 3}, {"macd_fast": 4, "macd_slow": 3}))
def test_macd_requires_fast_strictly_smaller_than_slow(changes):
    with pytest.raises(ContractError) as error:
        _config(**changes)
    assert error.value.code == "INVALID_FEATURE_CONFIG"


@pytest.mark.parametrize("value", (0, -1, True, float("nan"), float("inf"), float("-inf"), "2", None,
                                    pytest.param(10 ** 10000, id="huge-multiplier")))
def test_bollinger_multiplier_rejects_invalid_or_nonfinite_values(value):
    with pytest.raises(ContractError) as error:
        _config(bollinger_std=value)
    assert error.value.code == "INVALID_FEATURE_CONFIG" and error.value.field == "bollinger_std"


def test_config_is_detached_canonical_and_immutable():
    windows = [5, 2]
    config = _config(sma_windows=windows)
    windows.append(3)
    assert config.sma_windows == (2, 5)
    assert config == _config(sma_windows=(2, 5))
    with pytest.raises(FrozenInstanceError):
        config.rsi_window = 3


def test_future_append_preserves_existing_values_and_prefix_lineage():
    whole = _panel((10, 12, 11, 15, 15, 16, 13))
    prefix_panel = replace(whole, records=whole.records[:5], sessions={"VIC": whole.sessions["VIC"][:5]})
    original = build_daily_features(prefix_panel, _config())
    appended = build_daily_features(whole, _config())
    assert original.rows == appended.rows[:5]
    assert original.names == appended.names
    assert original.content_digest != appended.content_digest
    assert original.panel_digest != appended.panel_digest
    for row in appended.rows:
        assert max(row.source_sessions) == row.input_end_session == row.trading_date


def test_modifying_future_observations_does_not_change_earlier_rows():
    panel = _panel()
    last = panel.records[-1]
    changed = replace(panel, records=panel.records[:-1] + (replace(last, close=last.close + Decimal("0.5")),))
    first, second = build_daily_features(panel, _config()), build_daily_features(changed, _config())
    assert first.rows[:-1] == second.rows[:-1]
    assert first.rows[-1].values != second.rows[-1].values


def test_all_sixteen_instruments_match_separate_series_and_never_share_state():
    combined = _panel(symbols=UNIVERSE.all_tickers)
    rows = tuple(replace(row, close=row.close + Decimal(100 * index), open=row.open + Decimal(100 * index),
                         high=row.high + Decimal(100 * index), low=row.low + Decimal(100 * index))
                 for index, symbol in enumerate(UNIVERSE.all_tickers) for row in combined.records_for(symbol))
    combined = replace(combined, records=rows)
    result = build_daily_features(combined, _config())
    assert len(result.rows) == 16 * 5
    for symbol in UNIVERSE.all_tickers:
        separate = replace(combined, records=combined.records_for(symbol), sessions={symbol: combined.sessions[symbol]})
        assert tuple(row for row in result.rows if row.symbol == symbol) == build_daily_features(separate, _config()).rows
    assert len({row.symbol for row in result.rows}) == 16


def test_availability_and_retrieval_are_bound_to_the_full_causal_prefix():
    panel = _panel()
    first = panel.records[0]
    available = panel.records[2].available_at + timedelta(hours=1)
    records = (replace(first, provenance=replace(first.provenance, available_at=available)),) + panel.records[1:]
    panel = replace(panel, records=records)
    result = build_daily_features(panel, _config())
    assert result.rows[2].available_at == available
    assert result.rows[2].latest_retrieved_at == panel.records[2].retrieved_at
    for index, row in enumerate(result.rows):
        prefix = panel.records[:index + 1]
        assert row.source_record_ids == tuple(source.provenance.source_record_id for source in prefix)
        assert row.source_provenance == tuple(source.provenance for source in prefix)
        assert row.source_sessions == tuple(source.trading_date for source in prefix)


def test_unknown_availability_is_never_filled_from_retrieval_or_later_known_sources():
    panel = _panel()
    missing = replace(panel.records[1].provenance, available_at=None, availability_basis=None, availability_evidence=None)
    panel = replace(panel, records=(panel.records[0], replace(panel.records[1], provenance=missing), *panel.records[2:]))
    result = build_daily_features(panel, _config())
    assert result.rows[0].available_at is not None
    assert all(row.available_at is None for row in result.rows[1:])
    assert all(row.latest_retrieved_at is not None for row in result.rows)


def test_feature_output_and_input_containers_are_immutable_and_deterministic():
    panel = _panel()
    snapshot = tuple(panel.records)
    first, second = build_daily_features(panel, _config()), build_daily_features(panel, _config())
    assert first == second and first.content_digest == second.content_digest
    assert panel.records == snapshot
    with pytest.raises(FrozenInstanceError):
        first.rows[0].available_at = None
    with pytest.raises(TypeError):
        first.by_key[first.rows[0].key] = first.rows[1]
    with pytest.raises(TypeError):
        first.conventions["ema"] = "future"
    with pytest.raises(TypeError):
        first.rows[0].values[0] = 0.0


def test_public_row_and_set_copy_caller_sequences_and_validate_schema():
    result = build_daily_features(_panel(), _config())
    values, rows, names = list(result.rows[0].values), list(result.rows), list(result.names)
    row = replace(result.rows[0], values=values)
    output = replace(result, names=names, rows=rows)
    values[0] = 123.0; rows.clear(); names.clear()
    assert row == result.rows[0] and output == result
    with pytest.raises(ContractError) as error:
        replace(result, names=("unknown",))
    assert error.value.code == "INVALID_FEATURE_SCHEMA"
    with pytest.raises(ContractError) as error:
        replace(result, rows=tuple(reversed(result.rows)))
    assert error.value.code == "INVALID_FEATURE_ORDER"


@pytest.mark.parametrize("value", (float("nan"), float("inf"), True, 1))
def test_output_row_rejects_invalid_numeric_values(value):
    row = build_daily_features(_panel(), _config()).rows[0]
    with pytest.raises(ContractError) as error:
        replace(row, values=(value, *row.values[1:]))
    assert error.value.code == "INVALID_FEATURE_NUMBER"


def test_output_row_rejects_future_or_inconsistent_lineage_and_timestamps():
    row = build_daily_features(_panel(), _config()).rows[1]
    changes = (
        {"input_end_session": row.trading_date + timedelta(days=1)},
        {"source_sessions": (row.trading_date + timedelta(days=1),)},
        {"source_record_ids": ("invented",) * len(row.source_sessions)},
        {"available_at": None}, {"latest_retrieved_at": row.latest_retrieved_at + timedelta(seconds=1)},
    )
    for change in changes:
        with pytest.raises(ContractError):
            replace(row, **change)


@pytest.mark.parametrize("unknown_prefix", (False, True))
def test_feature_set_rejects_reset_lineage_and_regained_availability(unknown_prefix):
    panel = _panel()
    if unknown_prefix:
        first = replace(panel.records[0].provenance, available_at=None,
                        availability_basis=None, availability_evidence=None)
        panel = replace(panel, records=(replace(panel.records[0], provenance=first), *panel.records[1:]))
    result = build_daily_features(panel, _config())
    row = result.rows[1]
    final_source = row.source_provenance[-1]
    shortened = replace(row, source_sessions=(row.trading_date,),
                        source_record_ids=(final_source.source_record_id,), source_provenance=(final_source,),
                        available_at=final_source.available_at, latest_retrieved_at=final_source.retrieved_at)
    with pytest.raises(ContractError) as error:
        replace(result, rows=(result.rows[0], shortened, *result.rows[2:]))
    assert error.value.code == "INVALID_FEATURE_LINEAGE"


def test_feature_set_rejects_changed_earlier_provenance_within_a_later_prefix():
    result = build_daily_features(_panel(), _config())
    row = result.rows[1]
    changed = replace(row.source_provenance[0], availability_evidence="synthetic:changed-earlier-source")
    row = replace(row, source_provenance=(changed, *row.source_provenance[1:]))
    with pytest.raises(ContractError) as error:
        replace(result, rows=(result.rows[0], row, *result.rows[2:]))
    assert error.value.code == "INVALID_FEATURE_LINEAGE"


def test_row_lineage_cannot_mix_providers_from_distinct_source_series():
    row = build_daily_features(_panel(), _config()).rows[1]
    changed = replace(row.source_provenance[0], provider_id="synthetic-other-provider")
    with pytest.raises(ContractError) as error:
        replace(row, source_provenance=(changed, *row.source_provenance[1:]))
    assert error.value.code == "INVALID_FEATURE_LINEAGE"


@pytest.mark.parametrize("evidence", tuple(EvidenceClass))
def test_origin_is_preserved_without_any_readiness_promotion(evidence):
    panel = replace(_panel(), evidence_class=evidence)
    result = build_daily_features(panel, _config())
    assert result.evidence_class is evidence
    assert result.dataset_id == panel.dataset_id and result.panel_digest == panel.content_digest
    assert result.real_readiness_eligible is False
    assert result.horizon == "1d" and result.feature_version == "daily-technical-v1"
    assert len(result.content_digest) == 64


def test_feature_digest_binds_config_source_provenance_and_evidence_class():
    panel = _panel()
    original = build_daily_features(panel, _config())
    changed_source = replace(panel.records[0].provenance, availability_evidence="synthetic:changed")
    changed_panel = replace(panel, records=(replace(panel.records[0], provenance=changed_source), *panel.records[1:]))
    alternatives = (build_daily_features(panel, _config(bollinger_std=3)),
                    build_daily_features(changed_panel, _config()),
                    build_daily_features(replace(panel, evidence_class=EvidenceClass.OFFLINE_DEVELOPMENT), _config()))
    assert all(item.content_digest != original.content_digest for item in alternatives)


@pytest.mark.parametrize("prices", ((Decimal("1E+10000"),), (Decimal("1E-10000"),),
                                    (Decimal("1E-300"), Decimal("1E+300"))))
def test_float_conversion_or_arithmetic_overflow_has_a_stable_contract_error(prices):
    panel = _panel((10,) * len(prices))
    records = tuple(replace(row, open=price, high=price, low=price, close=price)
                    for row, price in zip(panel.records, prices))
    with pytest.raises(ContractError) as error:
        build_daily_features(replace(panel, records=records), _config())
    assert error.value.code == "FEATURE_NUMERIC_ERROR"


def test_large_finite_constant_prices_do_not_overflow_their_mean_or_variance():
    panel = _panel((10, 10, 10, 10, 10))
    price = Decimal("1E+308")
    records = tuple(replace(row, open=price, high=price, low=price, close=price) for row in panel.records)
    result = build_daily_features(replace(panel, records=records), _config())
    _assert_column(result, "sma_2", (None, 1e308, 1e308, 1e308, 1e308))
    assert all(value is None or isfinite(value) for row in result.rows for value in row.values)


@pytest.mark.parametrize("panel,config", ((None, FeatureConfig()), ("path.csv", FeatureConfig()), (daily_panel(), None)))
def test_builder_requires_typed_in_memory_inputs(panel, config):
    with pytest.raises(ContractError) as error:
        build_daily_features(panel, config)
    assert error.value.code == "INVALID_FEATURE_INPUT"
