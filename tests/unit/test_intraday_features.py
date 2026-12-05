"""Hand-calculated native-resolution Intraday features and causal dependencies."""

from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
from statistics import pstdev

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.intraday.features import IntradayFeatureConfig, build_intraday_features
from unit.intraday_fixtures import (
    ANCHOR, CandleInterval, changed_raw, changed_source, code_of, feature_cutoffs, feature_fixture,
    quality_for, raw_records, request_for, supplied_session,
)


def _values(features, row):
    return dict(zip(features.names, row.values))


def _stock_rows(features, symbol="VIC"):
    return tuple(row for row in features.rows if row.key[0] == symbol)


@pytest.fixture(scope="module")
def fixture():
    return feature_fixture()


def test_feature_schema_is_exactly_the_seven_requested_intraday_fields(fixture):
    features, _, _, _, _, _ = fixture
    assert features.names == (
        "return_1m", "return_5m", "volume_ratio", "volatility_5m",
        "high_low_range", "session_progress", "market_return",
    )
    assert features.feature_version == "intraday-features-v1"
    assert features.interval is CandleInterval.ONE_MINUTE


def test_native_one_minute_hand_calculations_and_first_valid_windows(fixture):
    features, _, _, _, _, _ = fixture
    rows = _stock_rows(features)
    first, second, sixth = (_values(features, rows[index]) for index in (0, 1, 5))
    assert first["return_1m"] is None
    assert first["return_5m"] is None
    assert first["volume_ratio"] is None
    assert first["volatility_5m"] is None
    assert second["return_1m"] == pytest.approx(101 / 100 - 1)
    assert _values(features, rows[4])["return_5m"] is None
    assert sixth["return_5m"] == pytest.approx(105 / 100 - 1)
    assert sixth["volume_ratio"] == pytest.approx(15 / 12)
    returns = [(101 + index) / (100 + index) - 1 for index in range(5)]
    assert sixth["volatility_5m"] == pytest.approx(pstdev(returns), rel=1e-12, abs=1e-15)
    assert sixth["high_low_range"] == pytest.approx(4 / 105)
    assert sixth["session_progress"] == pytest.approx(6 / 20)


def test_missing_values_keep_explicit_reasons_and_do_not_become_zero(fixture):
    features, _, _, _, _, _ = fixture
    first = _stock_rows(features)[0]
    for name, value in zip(features.names, first.values):
        if value is None:
            assert name in first.missing_reasons
            assert first.missing_reasons[name]
    assert _values(features, first)["market_return"] is None
    assert first.values[features.names.index("high_low_range")] > 0


def test_native_five_minute_features_never_invent_one_minute_resolution():
    features, _, _, _, _, _ = feature_fixture(interval=CandleInterval.FIVE_MINUTES)
    rows = _stock_rows(features)
    second = _values(features, rows[1])
    assert second["return_5m"] == pytest.approx(101 / 100 - 1)
    for row in rows:
        values = _values(features, row)
        assert values["return_1m"] is None
        assert values["volatility_5m"] is None
        assert row.missing_reasons["return_1m"] == "RESOLUTION_UNAVAILABLE"
        assert row.missing_reasons["volatility_5m"] == "RESOLUTION_UNAVAILABLE"


def test_windows_reset_at_a_supplied_break_and_progress_excludes_break_time(fixture):
    features, _, _, _, _, _ = fixture
    rows = _stock_rows(features)
    morning_last, afternoon_first = rows[9], rows[10]
    assert _values(features, morning_last)["session_progress"] == pytest.approx(0.5)
    after = _values(features, afternoon_first)
    assert after["session_progress"] == pytest.approx(11 / 20)
    assert after["return_1m"] is None
    assert after["return_5m"] is None
    assert after["volume_ratio"] is None
    assert after["volatility_5m"] is None


def test_zero_reference_volume_is_missing_and_observed_zero_current_volume_remains_zero():
    records = raw_records(volumes=(0,) * 20)
    features, _, _, _, _, _ = feature_fixture(records=records)
    sixth = _stock_rows(features)[5]
    assert _values(features, sixth)["volume_ratio"] is None
    assert sixth.missing_reasons["volume_ratio"] == "ZERO_REFERENCE_VOLUME"
    records = raw_records(volumes=tuple(0 if index == 5 else 10 for index in range(20)))
    features, _, _, _, _, _ = feature_fixture(records=records)
    assert _values(features, _stock_rows(features)[5])["volume_ratio"] == 0.0


def test_flat_prices_produce_observed_zero_returns_and_volatility_after_warmup():
    features, _, _, _, _, _ = feature_fixture(records=raw_records(closes=(100,) * 20))
    values = _values(features, _stock_rows(features)[5])
    assert values["return_1m"] == 0.0
    assert values["return_5m"] == 0.0
    assert values["volatility_5m"] == 0.0


def test_feature_timestamp_and_lineage_bind_closed_causal_source_prefix(fixture):
    features, _, _, _, _, _ = fixture
    for row in features.rows:
        assert row.feature_timestamp <= row.decision_at
        assert row.dependencies
        assert row.feature_timestamp == max(record.candle.end for record in row.dependencies)
        assert all(record.candle.end <= row.feature_timestamp for record in row.dependencies)
        assert all(record.candle.available_at <= row.decision_at for record in row.dependencies)
        assert all(record.candle.retrieved_at <= row.decision_at for record in row.dependencies)
        assert row.source_lineage == tuple(record.source_lineage for record in row.dependencies)
        assert all(record.candle.closed is True for record in row.dependencies)


def test_future_append_cannot_change_earlier_feature_rows_or_lineage(fixture):
    features, _, request, session, config, _ = fixture
    records = raw_records()
    prefix_end = ANCHOR + timedelta(minutes=8)
    prefix_records = tuple(record for record in records if record.fields["end_time"] <= prefix_end)
    prefix_request = replace(request, end=prefix_end, cutoff=prefix_end + timedelta(seconds=10))
    quality, _, _ = quality_for(prefix_records, request=prefix_request, session=session)
    prefix = build_intraday_features(quality, session=session, config=config, cutoffs=feature_cutoffs(quality))
    for row in prefix.rows:
        later = features.by_key[row.key]
        assert row.values == later.values
        assert row.dependencies == later.dependencies
        assert row.source_lineage == later.source_lineage
        assert row.content_digest == later.content_digest


def test_changing_future_prices_and_volume_cannot_change_past_features(fixture):
    features, _, request, session, config, _ = fixture
    boundary = ANCHOR + timedelta(minutes=7)
    altered = tuple(changed_raw(record, open=300, high=305, low=295, close=300, volume=700)
                    if record.fields["event_time"] >= boundary else record for record in raw_records())
    quality, _, _ = quality_for(altered, request=request, session=session)
    changed = build_intraday_features(quality, session=session, config=config, cutoffs=feature_cutoffs(quality))
    for row in features.rows:
        if row.feature_timestamp <= boundary:
            assert row.values == changed.by_key[row.key].values
            assert row.content_digest == changed.by_key[row.key].content_digest


def test_market_context_uses_exact_same_interval_end_and_its_actual_known_prefix():
    config = IntradayFeatureConfig(("VIC",), market_symbol="VNINDEX")
    features, _, _, _, _, _ = feature_fixture(symbols=("VIC", "VNINDEX"), config=config)
    second = _stock_rows(features)[1]
    assert _values(features, second)["market_return"] == pytest.approx(101 / 100 - 1)
    assert {record.candle.symbol for record in second.dependencies} == {"VIC", "VNINDEX"}
    assert any(lineage.identity.instrument_type == "INDEX" for lineage in second.source_lineage)


def test_later_context_retrieval_cannot_be_used_at_the_stock_decision_cutoff():
    config = IntradayFeatureConfig(("VIC",), market_symbol="VNINDEX")
    records = tuple(changed_source(record, retrieved_at=record.fields["end_time"] + timedelta(seconds=8))
                    if record.provenance.identity.symbol == "VNINDEX" else record
                    for record in raw_records(symbols=("VIC", "VNINDEX")))
    quality, request, session = quality_for(records, symbols=("VIC", "VNINDEX"))
    # The stock is known after five seconds, but its index arrives after eight.
    cutoffs = feature_cutoffs(quality, delay=timedelta(seconds=6))
    features = build_intraday_features(quality, session=session, config=config, cutoffs=cutoffs)
    assert all(_values(features, row)["market_return"] is None for row in features.rows)
    assert all(row.missing_reasons.get("market_return") for row in features.rows)
    assert all(_values(features, row)["high_low_range"] is not None for row in features.rows)
    assert all(code_of(row.status) == "PARTIAL" for row in features.rows)


@pytest.mark.parametrize("change", ["missing", "duplicate", "extra"])
def test_feature_cutoffs_must_cover_exact_target_observation_scope(fixture, change):
    _, quality, _, session, config, cutoffs = fixture
    if change == "missing":
        altered = cutoffs[1:]
    elif change == "duplicate":
        altered = cutoffs + cutoffs[:1]
    else:
        altered = cutoffs + (("OTHER", ANCHOR, ANCHOR + timedelta(minutes=1, seconds=10)),)
    with pytest.raises(ContractError):
        build_intraday_features(quality, session=session, config=config, cutoffs=altered)


@pytest.mark.parametrize("changes", [
    {"target_symbols": ()}, {"target_symbols": ("VIC", "VIC")}, {"target_symbols": ("vic",)},
    {"volume_window": 0}, {"volume_window": True}, {"volume_window": 10001},
    {"market_symbol": "VIC"},
])
def test_feature_configuration_is_explicit_bounded_and_separates_market_context(changes):
    with pytest.raises(ContractError):
        IntradayFeatureConfig(**{"target_symbols": ("VIC",), **changes})


def test_feature_outputs_are_immutable_and_identical_inputs_are_reproducible(fixture):
    features, quality, _, session, config, cutoffs = fixture
    again = build_intraday_features(quality, session=session, config=config, cutoffs=cutoffs)
    assert again.content_digest == features.content_digest
    assert again.rows == features.rows
    with pytest.raises(FrozenInstanceError):
        features.feature_version = "daily-technical-v1"
    with pytest.raises(FrozenInstanceError):
        features.rows[0].decision_at = ANCHOR


def test_unavailable_current_stock_row_has_no_values_or_executed_dependencies():
    quality, _, session = quality_for()
    cutoffs = feature_cutoffs(quality, delay=timedelta(seconds=1))
    features = build_intraday_features(quality, session=session,
                                      config=IntradayFeatureConfig(("VIC",)), cutoffs=cutoffs)
    for row in features.rows:
        assert all(value is None for value in row.values)
        assert set(row.missing_reasons.values()) == {"CURRENT_AFTER_CUTOFF"}
        assert row.dependencies == ()
        assert row.source_lineage == ()


def test_historical_stock_retrieval_after_decision_cannot_enter_return_window():
    records = list(raw_records())
    records[0] = changed_source(records[0], retrieved_at=ANCHOR + timedelta(minutes=3))
    quality, _, session = quality_for(records)
    features = build_intraday_features(quality, session=session,
                                      config=IntradayFeatureConfig(("VIC",)), cutoffs=feature_cutoffs(quality))
    second = _stock_rows(features)[1]
    assert _values(features, second)["return_1m"] is None
    assert second.missing_reasons["return_1m"] == "DEPENDENCY_AFTER_CUTOFF"
    assert all(source.candle.start != ANCHOR for source in second.dependencies)
    assert _values(features, second)["high_low_range"] is not None
