"""Synthetic-only daily validation cases; no filesystem or provider access."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from asm_ml.data.contracts import DataStatus, RawMarketRecord, Severity
from asm_ml.data.providers import ProviderStatus
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.validation import ValidationPolicy, validate_records

_DAY = date(2024, 1, 2)
_TIME = datetime(2024, 1, 2, 12, tzinfo=timezone.utc)
_PRIMARY = "synthetic_primary"
_SECONDARY = "synthetic_secondary"


def _policy(**changes):
    values = {
        "allowed_tickers": frozenset({"AAA", "BBB"}),
        "allowed_provider_ids": frozenset({_PRIMARY, _SECONDARY}),
    }
    values.update(changes)
    return ValidationPolicy(**values)


def _provenance(provider=_PRIMARY, **changes):
    values = {
        "provider_id": provider,
        "provider_name": "Synthetic test provider, not market data",
        "source_record_id": "synthetic-only-record",
        "retrieved_at": _TIME,
    }
    values.update(changes)
    return ProviderProvenance(**values)


def _raw(record_id="synthetic-row", provenance=None, **changes):
    fields = {
        "trading_date": _DAY.isoformat(), "ticker": "AAA",
        "open": 100, "high": 110, "low": 90, "close": 105, "volume": 1000,
        "adjustment_policy": "unadjusted", "currency": "VND",
        "data_status": DataStatus.UNVALIDATED,
    }
    fields.update(changes)
    return RawMarketRecord(
        record_id=record_id, fields=fields,
        provenance=provenance or _provenance(),
    )


def _codes(result):
    return {issue.code for issue in result.issues}


def _validate(records, **kwargs):
    return validate_records(records, policy=_policy(), **kwargs)


def test_valid_normalization_retains_original_and_provenance():
    record = _raw(open="100.25", close=Decimal("105.50"))
    result = _validate([record], expected_sessions={"AAA": [_DAY]})
    assert result.is_valid
    assert result.records == (record,)
    assert result.records[0] is record
    assert result.quarantine == ()
    normalized = result.accepted[0]
    assert normalized.open == Decimal("100.25")
    assert normalized.close == Decimal("105.50")
    assert normalized.provenance is record.provenance
    assert normalized.available_at is None
    assert normalized.data_status is DataStatus.VALID
    assert record.fields["open"] == "100.25"
    assert record.fields["data_status"] is DataStatus.UNVALIDATED
    assert "CALENDAR_NOT_SUPPLIED" not in _codes(result)


@pytest.mark.parametrize("field", [
    "trading_date", "ticker", "open", "high", "low", "close", "volume",
    "adjustment_policy", "currency", "data_status",
])
def test_required_field_is_recorded_and_not_filled(field):
    original = _raw()
    fields = dict(original.fields)
    del fields[field]
    raw = RawMarketRecord("synthetic-missing", fields, original.provenance)
    result = _validate([raw])
    assert not result.is_valid
    assert not result.accepted
    assert result.quarantine[0].raw_record is raw
    assert field not in raw.fields
    assert any(
        issue.code == "MISSING_REQUIRED_FIELD" and issue.field == field
        and issue.record_index == 0 and issue.record_id == raw.record_id
        and issue.severity is Severity.ERROR
        for issue in result.issues
    )


@pytest.mark.parametrize("ticker", [None, "", "aaa", "OTHER", True])
def test_invalid_ticker(ticker):
    result = _validate([_raw(ticker=ticker)])
    assert "INVALID_TICKER" in _codes(result)
    assert len(result.quarantine) == 1


@pytest.mark.parametrize("value", [
    None, "2024-02-30", "20240102", "2024-1-2", datetime(2024, 1, 2), 0,
])
def test_invalid_daily_date(value):
    result = _validate([_raw(trading_date=value)])
    assert "INVALID_DATE" in _codes(result)
    assert not result.accepted


def test_date_object_is_accepted_without_fabricating_time():
    result = _validate([_raw(trading_date=_DAY)])
    assert result.accepted[0].trading_date == _DAY
    assert type(result.accepted[0].trading_date) is date


def test_same_source_duplicates_quarantine_every_copy():
    records = [_raw("synthetic-1"), _raw("synthetic-2")]
    result = _validate(records)
    duplicates = [i for i in result.issues if i.code == "DUPLICATE_TICKER_DATE"]
    assert [i.record_index for i in duplicates] == [0, 1]
    assert result.accepted == ()
    assert tuple(q.raw_record for q in result.quarantine) == tuple(records)
    assert result.records == tuple(records)


def test_cross_source_collision_never_merges_or_selects_provider():
    records = [_raw("synthetic-1"), _raw("synthetic-2", _provenance(_SECONDARY))]
    result = _validate(records)
    assert result.accepted == ()
    assert len(result.quarantine) == 2
    assert sum(i.code == "MULTIPLE_SOURCES" for i in result.issues) == 2
    assert {q.raw_record.provenance.provider_id for q in result.quarantine} == {
        _PRIMARY, _SECONDARY,
    }


@pytest.mark.parametrize("value", [-1, Decimal("-0.01")])
def test_negative_volume(value):
    result = _validate([_raw(volume=value)])
    assert "NEGATIVE_VOLUME" in _codes(result)
    assert not result.accepted


def test_zero_volume_is_not_missing_or_replaced():
    result = _validate([_raw(volume=0)])
    assert result.accepted[0].volume == Decimal(0)


@pytest.mark.parametrize("changes", [
    {"open": 111}, {"close": 89}, {"low": 111}, {"high": 89},
])
def test_ohlc_relationship(changes):
    result = _validate([_raw(**changes)])
    assert "INVALID_OHLC_RELATIONSHIP" in _codes(result)
    assert not result.accepted


@pytest.mark.parametrize("value", [None, ""])
def test_missing_ohlc_is_never_filled_from_close(value):
    raw = _raw(open=value)
    result = _validate([raw])
    assert "MISSING_OHLC" in _codes(result)
    assert raw.fields["open"] == value
    assert result.quarantine[0].raw_record is raw


@pytest.mark.parametrize("value", [
    "not-a-number", "NaN", "Infinity", True, False, float("nan"),
    float("inf"), Decimal("NaN"), Decimal("sNaN"), (100,), {"value": 100},
])
def test_non_numeric_nonfinite_and_boolean_prices(value):
    result = _validate([_raw(open=value)])
    assert "NON_NUMERIC_PRICE" in _codes(result)
    assert result.accepted == ()


@pytest.mark.parametrize("value", [0, -1])
def test_non_positive_prices(value):
    result = _validate([_raw(low=value)])
    assert "NON_POSITIVE_PRICE" in _codes(result)
    assert not result.accepted


@pytest.mark.parametrize("value", [None, "", True, "not-a-number", float("inf")])
def test_missing_or_non_numeric_volume(value):
    result = _validate([_raw(volume=value)])
    assert _codes(result) & {"MISSING_VOLUME", "NON_NUMERIC_VOLUME"}
    assert not result.accepted


def test_unknown_source_provenance_is_quarantined():
    raw = _raw(provenance=_provenance("unknown_synthetic_provider"))
    result = _validate([raw])
    assert "INVALID_PROVENANCE" in _codes(result)
    assert result.quarantine[0].raw_record.provenance is raw.provenance


def test_raw_source_must_match_provenance():
    result = _validate([_raw(source=_SECONDARY)])
    assert "SOURCE_PROVENANCE_MISMATCH" in _codes(result)


@pytest.mark.parametrize("field", ["retrieved_at", "available_at"])
def test_raw_timestamp_must_match_canonical_provenance(field):
    result = _validate([_raw(**{field: _TIME + timedelta(hours=1)})])
    assert "TIMESTAMP_PROVENANCE_MISMATCH" in _codes(result)
    assert not result.accepted


def test_out_of_order_is_not_silently_sorted():
    records = [
        _raw("synthetic-later", trading_date="2024-01-04"),
        _raw("synthetic-earlier", trading_date="2024-01-02"),
        _raw("synthetic-middle", trading_date="2024-01-03"),
    ]
    result = _validate(records)
    assert result.records == tuple(records)
    assert [i.record_index for i in result.issues if i.code == "OUT_OF_ORDER"] == [1, 2]
    assert len(result.accepted) == 1
    assert len(result.quarantine) == 2


def test_ordering_is_independent_by_ticker_and_source():
    records = [
        _raw("synthetic-1", trading_date="2024-01-04"),
        _raw("synthetic-2", ticker="BBB", trading_date="2024-01-02"),
        _raw("synthetic-3", _provenance(_SECONDARY), trading_date="2024-01-03"),
    ]
    result = _validate(records)
    assert "OUT_OF_ORDER" not in _codes(result)
    assert len(result.accepted) == 3


def test_missing_session_requires_supplied_authoritative_calendar():
    result = _validate([_raw()], expected_sessions={"AAA": [_DAY, date(2024, 1, 3)]})
    missing = [i for i in result.issues if i.code == "MISSING_TRADING_SESSION"]
    assert len(missing) == 1
    assert missing[0].record_index is None
    assert missing[0].ticker == "AAA"
    assert missing[0].trading_date == date(2024, 1, 3)
    assert not result.is_valid
    assert len(result.records) == len(result.accepted) == 1
    assert result.quarantine == ()


def test_calendar_can_detect_entirely_absent_ticker():
    result = _validate([], expected_sessions={"BBB": [_DAY]})
    assert "MISSING_TRADING_SESSION" in _codes(result)
    assert result.issues[0].ticker == "BBB"
    assert result.records == result.accepted == ()


def test_missing_calendar_is_explicit_and_no_weekday_or_holiday_guess():
    result = _validate([
        _raw("synthetic-before", trading_date="2024-01-05"),
        _raw("synthetic-after", trading_date="2024-01-10"),
    ])
    assert "CALENDAR_NOT_SUPPLIED" in _codes(result)
    assert "MISSING_TRADING_SESSION" not in _codes(result)
    assert len(result.accepted) == 2


@pytest.mark.parametrize("status", [
    ProviderStatus.UNAVAILABLE, ProviderStatus.UNVERIFIED, ProviderStatus.BLOCKED,
])
def test_provider_failure_quarantines_rows_and_batch(status):
    result = _validate([_raw()], provider_status=status)
    code = "PROVIDER_" + status.value.upper()
    assert code in _codes(result)
    assert not result.accepted
    assert len(result.quarantine) == 1
    assert any(i.code == code and i.record_index is None for i in result.issues)
    assert not result.is_valid


def test_empty_unavailable_provider_cannot_look_like_successful_empty_data():
    result = _validate([], provider_status=ProviderStatus.UNAVAILABLE)
    assert not result.is_valid
    assert "PROVIDER_UNAVAILABLE" in _codes(result)


def test_unknown_adjustment_and_availability_remain_warnings_without_inference():
    raw = _raw(adjustment_policy="unknown")
    result = _validate([raw])
    assert result.is_valid
    assert {"ADJUSTMENT_UNKNOWN", "AVAILABILITY_UNKNOWN"} <= _codes(result)
    assert result.accepted[0].available_at is None
    assert result.accepted[0].adjustment_policy == "unknown"
    assert result.records[0].provenance.available_at is None
    assert all(i.severity is Severity.WARNING for i in result.issues)


def test_availability_and_retrieval_are_distinct_with_evidence():
    available = _TIME - timedelta(hours=1)
    raw = _raw(provenance=_provenance(
        available_at=available, availability_basis="synthetic test basis",
        availability_evidence="synthetic-only documented fixture",
    ))
    result = _validate([raw])
    assert result.accepted[0].available_at == available
    assert result.accepted[0].retrieved_at == _TIME
    assert "AVAILABILITY_UNKNOWN" not in _codes(result)


def test_explicit_cutoff_rejects_future_availability_without_clock_access():
    provenance = _provenance(
        available_at=_TIME + timedelta(hours=1),
        availability_basis="synthetic processing completed",
        availability_evidence="synthetic-only fixture",
    )
    result = validate_records(
        [_raw(provenance=provenance)],
        policy=_policy(as_of=_TIME, as_of_market_date=_DAY),
    )
    assert "AVAILABILITY_AFTER_CUTOFF" in _codes(result)
    assert not result.accepted


def test_explicit_cutoff_rejects_future_retrieval_and_trading_date():
    result = validate_records(
        [_raw(trading_date="2024-01-03")],
        policy=_policy(
            as_of=_TIME - timedelta(minutes=1),
            as_of_market_date=date(2024, 1, 2),
        ),
    )
    assert {"RETRIEVAL_AFTER_CUTOFF", "FUTURE_TRADING_DATE"} <= _codes(result)


@pytest.mark.parametrize("status", [
    DataStatus.MISSING, DataStatus.INVALID, DataStatus.UNAVAILABLE, DataStatus.QUARANTINED,
])
def test_bad_input_status_is_retained_as_quarantined_without_relabeling_raw(status):
    raw = _raw(data_status=status)
    result = _validate([raw])
    assert "INVALID_DATA_STATUS" in _codes(result)
    assert raw.fields["data_status"] is status
    assert result.quarantine[0].data_status is DataStatus.QUARANTINED


@pytest.mark.parametrize("changes,code", [
    ({"currency": "USD"}, "INVALID_CURRENCY"),
    ({"adjustment_policy": ""}, "INVALID_ADJUSTMENT_POLICY"),
])
def test_metadata_validation(changes, code):
    assert code in _codes(_validate([_raw(**changes)]))


def test_policy_freezes_caller_allowlists_and_rejects_naive_cutoff():
    tickers = {"AAA"}
    policy = _policy(allowed_tickers=tickers)
    tickers.add("BBB")
    assert policy.allowed_tickers == frozenset({"AAA"})
    with pytest.raises(ValueError, match="timezone-aware"):
        replace(policy, as_of=datetime(2024, 1, 2))
    with pytest.raises(ValueError, match="as_of_market_date"):
        replace(policy, as_of=_TIME)


def test_policy_requires_explicit_date_for_market_timezone_cutoff():
    with pytest.raises(ValueError, match="configured market timezone"):
        _policy(as_of=_TIME)


def test_utc_cutoff_uses_exchange_date_supplied_by_caller_at_midnight_boundary():
    # 2024-01-02 18:00 UTC is 2024-01-03 01:00 in the Vietnam market timezone.
    cutoff = datetime(2024, 1, 2, 18, tzinfo=timezone.utc)
    result = validate_records(
        [_raw(trading_date="2024-01-03")],
        policy=_policy(as_of=cutoff, as_of_market_date=date(2024, 1, 3)),
        expected_sessions={"AAA": [date(2024, 1, 3)]},
    )
    assert result.is_valid
    assert result.accepted[0].trading_date == date(2024, 1, 3)


@pytest.mark.parametrize("expected", [
    {"AAA": ["2024-01-02"]}, {"AAA": [_DAY, _DAY]},
    {"AAA": [date(2024, 1, 3), _DAY]}, {"OTHER": [_DAY]},
])
def test_invalid_caller_calendar_rejected_without_guessing(expected):
    with pytest.raises(ValueError):
        _validate([_raw()], expected_sessions=expected)


def test_input_type_errors_are_explicit():
    with pytest.raises(TypeError, match="RawMarketRecord"):
        _validate([{}])
    with pytest.raises(TypeError, match="ProviderStatus"):
        _validate([], provider_status="available")
