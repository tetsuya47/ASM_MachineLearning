"""Synthetic 1m/5m observations on explicit arbitrary session scopes."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import InstrumentType
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.intraday import CandleInterval, IntradayCandle, IntradayHorizon, build_intraday_snapshot


ANCHOR = datetime(2026, 1, 5, 2, tzinfo=timezone.utc)


def _candle(offset=0, *, interval=CandleInterval.ONE_MINUTE, session_start=ANCHOR):
    start = session_start + offset * interval.duration
    end = start + interval.duration
    provenance = ProviderProvenance("synthetic-intraday", "Synthetic", f"synthetic:{start.isoformat()}",
                                    end + timedelta(seconds=5), end + timedelta(seconds=2),
                                    "synthetic:availability", "synthetic:evidence")
    return IntradayCandle("VIC", InstrumentType.STOCK, "SYNTHETIC_EXCHANGE", "synthetic:exchange", "VND",
                          "unadjusted", interval, start, end, session_start,
                          session_start + timedelta(hours=1), Decimal(10), Decimal(12), Decimal(9),
                          Decimal(11), Decimal(100), provenance, True)


def _snapshot(candles=None, **changes):
    candles = (_candle(0), _candle(1), _candle(2)) if candles is None else candles
    values = dict(expected_starts=tuple(candle.start for candle in candles),
                  horizon=IntradayHorizon(CandleInterval.ONE_MINUTE, 5),
                  as_of=ANCHOR + timedelta(minutes=4), max_age=timedelta(minutes=1))
    values.update(changes)
    return build_intraday_snapshot(candles, **values)


@pytest.mark.parametrize("interval", tuple(CandleInterval))
def test_closed_candles_and_exact_freshness_boundary(interval):
    candles = tuple(_candle(index, interval=interval) for index in range(3))
    as_of = candles[-1].end + timedelta(seconds=5)
    result = _snapshot(candles, horizon=IntradayHorizon(interval, 2), as_of=as_of, max_age=timedelta(seconds=5))
    assert result.freshness == timedelta(seconds=5)
    assert result.horizon.horizon == f"intraday:{interval.value}:2bars"
    assert result.real_readiness_eligible is False
    assert result.candles == candles


def test_timestamp_normalization_preserves_instant_and_source_provenance():
    candle = _candle()
    local = timezone(timedelta(hours=7))
    normalized = replace(candle, start=candle.start.astimezone(local), end=candle.end.astimezone(local),
                          session_start=candle.session_start.astimezone(local), session_end=candle.session_end.astimezone(local))
    assert normalized == candle
    result = _snapshot((candle,), as_of=(candle.end + timedelta(seconds=5)).astimezone(local),
                       expected_starts=(candle.start.astimezone(local),))
    assert result.as_of.tzinfo is timezone.utc
    assert result.candles[0].provenance is candle.provenance


def test_explicit_expected_starts_can_skip_a_supplied_market_break():
    morning = _candle()
    afternoon = _candle(session_start=ANCHOR + timedelta(hours=3))
    result = _snapshot((morning, afternoon), as_of=afternoon.end + timedelta(seconds=5))
    assert result.expected_starts == (morning.start, afternoon.start)


def test_five_minute_snapshot_cannot_shift_anchor_through_overlapping_session_scopes():
    first = _candle(0, interval=CandleInterval.FIVE_MINUTES)
    # Both candles are individually aligned to their supplied anchors, but
    # the second scope shifts that anchor by one minute inside the same hour.
    shifted = _candle(1, interval=CandleInterval.FIVE_MINUTES,
                      session_start=ANCHOR + timedelta(minutes=1))
    assert shifted.start == ANCHOR + timedelta(minutes=6)
    with pytest.raises(ContractError) as error:
        _snapshot((first, shifted), horizon=IntradayHorizon(CandleInterval.FIVE_MINUTES, 2),
                  as_of=shifted.end + timedelta(seconds=5))
    assert error.value.code == "INTRADAY_SESSION_SCOPE_CONFLICT"


def test_snapshot_rejects_changed_session_end_even_when_anchor_stays_the_same():
    first = _candle(0)
    changed = replace(_candle(1), session_end=first.session_end + timedelta(minutes=1))
    with pytest.raises(ContractError) as error:
        _snapshot((first, changed))
    assert error.value.code == "INTRADAY_SESSION_SCOPE_CONFLICT"


@pytest.mark.parametrize("interval", tuple(CandleInterval))
@pytest.mark.parametrize("afternoon_offset", (timedelta(hours=1), timedelta(hours=3)))
def test_identical_or_disjoint_session_scopes_preserve_legitimate_intraday_segments(interval, afternoon_offset):
    morning = tuple(_candle(index, interval=interval) for index in range(2))
    afternoon = tuple(_candle(index, interval=interval, session_start=ANCHOR + afternoon_offset)
                      for index in range(2))
    result = _snapshot(morning + afternoon, horizon=IntradayHorizon(interval, 2),
                       as_of=afternoon[-1].end + timedelta(seconds=5))
    assert result.candles == morning + afternoon
    assert result.expected_starts == tuple(candle.start for candle in morning + afternoon)
    assert result.candles[0].session_start == result.candles[1].session_start
    assert result.candles[0].session_end <= result.candles[2].session_start


def test_missing_expected_bar_is_reported_without_bridging_or_filling():
    with pytest.raises(ContractError) as error:
        _snapshot((_candle(0), _candle(2)), expected_starts=tuple(_candle(index).start for index in range(3)))
    assert error.value.code == "INTRADAY_SNAPSHOT_GAP"


def test_candle_can_retain_unknown_availability_but_snapshot_cannot_infer_it():
    candle = _candle()
    unknown = replace(candle, provenance=replace(candle.provenance, available_at=None,
                                                availability_basis=None, availability_evidence=None))
    assert unknown.available_at is None and unknown.retrieved_at == candle.retrieved_at
    with pytest.raises(ContractError) as error:
        _snapshot((unknown,))
    assert error.value.code == "INTRADAY_AVAILABILITY_UNKNOWN"


@pytest.mark.parametrize("field", ("start", "end", "session_start", "session_end"))
def test_naive_candle_times_are_rejected(field):
    candle = _candle()
    with pytest.raises(ContractError) as error:
        replace(candle, **{field: getattr(candle, field).replace(tzinfo=None)})
    assert error.value.code == "INVALID_INTRADAY_TIMESTAMP"


@pytest.mark.parametrize("changes,code", (
    ({"closed": False}, "INTRADAY_OPEN_CANDLE"),
    ({"closed": 1}, "INVALID_INTRADAY_CLOSED_STATE"),
    ({"interval": "1d"}, "INVALID_INTRADAY_INTERVAL"),
    ({"end": ANCHOR + timedelta(minutes=2)}, "INVALID_INTRADAY_INTERVAL"),
    ({"start": ANCHOR - timedelta(minutes=1), "end": ANCHOR}, "INTRADAY_OUTSIDE_SESSION"),
    ({"start": ANCHOR + timedelta(seconds=1), "end": ANCHOR + timedelta(seconds=61)}, "INTRADAY_UNALIGNED_CANDLE"),
    ({"session_end": ANCHOR + timedelta(seconds=30)}, "INTRADAY_OUTSIDE_SESSION"),
    ({"high": Decimal(10)}, "INVALID_INTRADAY_OHLC"),
    ({"low": Decimal(11)}, "INVALID_INTRADAY_OHLC"),
    ({"schema_version": "2.0.0"}, "INTRADAY_VERSION_MISMATCH"),
))
def test_candle_consistency_and_daily_isolation(changes, code):
    with pytest.raises(ContractError) as error:
        replace(_candle(), **changes)
    assert error.value.code == code


@pytest.mark.parametrize("name", ("open", "high", "low", "close", "volume"))
@pytest.mark.parametrize("value", (True, 1.0, "10", Decimal("NaN"), Decimal("Infinity"), Decimal("-1"),
                                   Decimal("1E31"), Decimal("1E-13"), Decimal("1.00000000000000000000000000000000000000")))
def test_decimal_representation_and_value_bounds(name, value):
    with pytest.raises(ContractError) as error:
        replace(_candle(), **{name: value})
    assert error.value.code == "INVALID_INTRADAY_NUMBER"


def test_genuine_zero_volume_is_retained_but_zero_price_is_invalid():
    assert replace(_candle(), volume=Decimal(0)).volume == 0
    with pytest.raises(ContractError) as error:
        replace(_candle(), low=Decimal(0))
    assert error.value.code == "INVALID_INTRADAY_NUMBER"


@pytest.mark.parametrize("field", ("retrieved_at", "available_at"))
def test_final_candle_cannot_be_observed_or_available_before_its_end(field):
    candle = _candle()
    provenance = replace(candle.provenance, **{field: candle.end - timedelta(microseconds=1)})
    with pytest.raises(ContractError) as error:
        replace(candle, provenance=provenance)
    assert error.value.code == ("INTRADAY_PREMATURE_RETRIEVAL" if field == "retrieved_at" else "INTRADAY_PREMATURE_AVAILABILITY")


@pytest.mark.parametrize("field", ("retrieved_at", "available_at"))
def test_historical_cutoff_rejects_later_observations_or_availability(field):
    candle = _candle()
    as_of = candle.end + timedelta(seconds=5)
    provenance = replace(candle.provenance, **{field: as_of + timedelta(microseconds=1)})
    with pytest.raises(ContractError) as error:
        _snapshot((replace(candle, provenance=provenance),), as_of=as_of)
    assert error.value.code == "INTRADAY_AFTER_CUTOFF"


def test_staleness_uses_candle_end_not_recent_retrieval():
    candle = _candle()
    as_of = candle.end + timedelta(minutes=5)
    candle = replace(candle, provenance=replace(candle.provenance, retrieved_at=as_of))
    with pytest.raises(ContractError) as error:
        _snapshot((candle,), as_of=as_of, max_age=timedelta(minutes=1))
    assert error.value.code == "STALE_INTRADAY_SNAPSHOT"


@pytest.mark.parametrize("candles", ((_candle(1), _candle(0)), (_candle(0), _candle(0))))
def test_observed_order_and_duplicates_are_rejected(candles):
    with pytest.raises(ContractError) as error:
        _snapshot(candles, expected_starts=(_candle(0).start, _candle(1).start))
    assert error.value.code == "INVALID_INTRADAY_ORDER"


@pytest.mark.parametrize("changes", ({"symbol": "HPG"}, {"exchange": "OTHER_SYNTHETIC_EXCHANGE"},
                                     {"currency": "USD"}, {"adjustment_policy": "unknown"}))
def test_one_snapshot_cannot_mix_instrument_or_series_identity(changes):
    with pytest.raises(ContractError) as error:
        _snapshot((_candle(0), replace(_candle(1), **changes)))
    assert error.value.code == "INTRADAY_SERIES_MISMATCH"


def test_one_snapshot_cannot_merge_providers():
    candle = _candle(1)
    candle = replace(candle, provenance=replace(candle.provenance, provider_id="synthetic-other"))
    with pytest.raises(ContractError) as error:
        _snapshot((_candle(0), candle))
    assert error.value.code == "INTRADAY_SERIES_MISMATCH"


def test_snapshot_interval_must_match_intraday_horizon():
    with pytest.raises(ContractError) as error:
        _snapshot(horizon=IntradayHorizon(CandleInterval.FIVE_MINUTES, 1))
    assert error.value.code == "INTRADAY_SERIES_MISMATCH"


@pytest.mark.parametrize("changes,code", (
    ({"expected_starts": ()}, "INVALID_INTRADAY_EXPECTED_SCOPE"),
    ({"expected_starts": (ANCHOR, ANCHOR)}, "INVALID_INTRADAY_EXPECTED_SCOPE"),
    ({"expected_starts": (ANCHOR + timedelta(minutes=1), ANCHOR)}, "INVALID_INTRADAY_EXPECTED_SCOPE"),
    ({"max_age": timedelta(0)}, "INVALID_INTRADAY_FRESHNESS"),
    ({"max_age": timedelta(seconds=-1)}, "INVALID_INTRADAY_FRESHNESS"),
    ({"max_age": 60}, "INVALID_INTRADAY_FRESHNESS"),
    ({"as_of": ANCHOR.replace(tzinfo=None)}, "INVALID_INTRADAY_TIMESTAMP"),
    ({"horizon": "1d"}, "INTRADAY_VERSION_MISMATCH"),
))
def test_invalid_snapshot_policy_fails_closed(changes, code):
    with pytest.raises(ContractError) as error:
        _snapshot(**changes)
    assert error.value.code == code


@pytest.mark.parametrize("bars", (0, -1, True, 1.5, 10001, None))
def test_forward_bar_count_is_bounded_positive_plain_integer(bars):
    with pytest.raises(ContractError) as error:
        IntradayHorizon(CandleInterval.ONE_MINUTE, bars)
    assert error.value.code == "INVALID_INTRADAY_HORIZON"


@pytest.mark.parametrize("changes", ({"schema_version": "1.0.0"}, {"feature_version": "daily-technical-v1"}))
def test_intraday_versions_cannot_be_substituted_with_daily_versions(changes):
    with pytest.raises(ContractError) as error:
        IntradayHorizon(CandleInterval.ONE_MINUTE, 1, **changes)
    assert error.value.code == "INTRADAY_VERSION_MISMATCH"


@pytest.mark.parametrize("candles", ((), "candles.csv", ("untyped",), None))
def test_snapshot_requires_explicit_nonempty_typed_observations(candles):
    with pytest.raises(ContractError) as error:
        build_intraday_snapshot(candles, expected_starts=(ANCHOR,),
                                horizon=IntradayHorizon(CandleInterval.ONE_MINUTE, 1),
                                as_of=ANCHOR + timedelta(minutes=2), max_age=timedelta(minutes=1))
    assert error.value.code == "INVALID_INTRADAY_SNAPSHOT"


@pytest.mark.parametrize("currency", ([], None, "UNKNOWN", True))
def test_stock_currency_errors_remain_stable_for_untyped_values(currency):
    with pytest.raises(ContractError) as error:
        replace(_candle(), currency=currency)
    assert error.value.code == "INVALID_INTRADAY_IDENTITY"


def test_snapshot_copies_caller_sequences_and_preserves_immutable_candles():
    candles = [_candle(0), _candle(1)]
    starts = [candle.start for candle in candles]
    snapshot = _snapshot(candles, expected_starts=starts, as_of=ANCHOR + timedelta(minutes=3))
    candles.clear(); starts.clear()
    assert len(snapshot.candles) == len(snapshot.expected_starts) == 2
    with pytest.raises(FrozenInstanceError):
        snapshot.max_age = timedelta(minutes=5)
    with pytest.raises(FrozenInstanceError):
        snapshot.candles[0].closed = False


def test_index_units_remain_distinct_from_stock_currency():
    index = replace(_candle(), symbol="VNINDEX", instrument_type=InstrumentType.INDEX, currency=None)
    assert index.currency is None
    with pytest.raises(ContractError) as error:
        replace(index, currency="VND")
    assert error.value.code == "INVALID_INTRADAY_IDENTITY"
