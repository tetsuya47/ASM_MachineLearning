"""Independent tiny synthetic sessions, never a real exchange schedule."""

from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta, timezone

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.intraday.calendar import (
    SessionCalendar, SuppliedSessionCalendar, TradingSegment, TradingSession,
)
from asm_ml.intraday.contracts import CandleInterval


_DAY = date(2026, 12, 1)
_LOCAL = timezone(timedelta(hours=7))


def at(hour, minute=0, second=0):
    return datetime(2026, 12, 1, hour, minute, second, tzinfo=_LOCAL)


def session(**changes):
    values = dict(session_id="synthetic-session-001", session_date=_DAY,
                  segments=(TradingSegment(at(9), at(9, 10)), TradingSegment(at(9, 20), at(9, 30))),
                  timezone_name="Asia/Ho_Chi_Minh", calendar_id="synthetic-calendar",
                  calendar_version="fixture-v1", evidence_ref="fixture:explicit-segments")
    values.update(changes)
    return TradingSession(**values)


def test_session_normalizes_utc_and_retains_supplied_identity():
    value = session()
    assert value.start == at(9).astimezone(timezone.utc)
    assert value.start.tzinfo is timezone.utc
    assert value.end == at(9, 30)
    assert value.session_date == _DAY
    assert value.calendar_id == "synthetic-calendar"
    assert value.calendar_version == "fixture-v1"
    assert value.evidence_ref == "fixture:explicit-segments"
    assert value.active_duration == timedelta(minutes=20)
    assert value.breaks == (TradingSegment(at(9, 10), at(9, 20)),)


@pytest.mark.parametrize("interval,expected", [
    (CandleInterval.ONE_MINUTE, tuple([at(9, minute) for minute in range(10)]
                                    + [at(9, minute) for minute in range(20, 30)])),
    (CandleInterval.FIVE_MINUTES, (at(9), at(9, 5), at(9, 20), at(9, 25))),
])
def test_expected_closed_grid_excludes_explicit_break(interval, expected):
    assert session().expected_starts(interval) == expected
    assert all(item.tzinfo is timezone.utc for item in session().expected_starts(interval))


def test_cutoff_requires_candle_completion_and_includes_exact_boundary():
    value = session()
    assert value.expected_starts(CandleInterval.FIVE_MINUTES, cutoff=at(9, 4, 59)) == ()
    assert value.expected_starts(CandleInterval.FIVE_MINUTES, cutoff=at(9, 5)) == (at(9),)
    assert value.expected_starts(CandleInterval.FIVE_MINUTES, cutoff=at(9, 20)) == (at(9), at(9, 5))
    assert value.expected_starts(CandleInterval.FIVE_MINUTES, cutoff=at(8)) == ()


def test_explicit_grid_subwindow_and_break_boundary():
    value = session()
    assert value.expected_starts(CandleInterval.FIVE_MINUTES, start=at(9, 5), end=at(9, 25)) == (at(9, 5), at(9, 20))
    assert value.expected_starts(CandleInterval.FIVE_MINUTES, start=at(9, 15), end=at(9, 25)) == (at(9, 20),)


@pytest.mark.parametrize("changes", [
    {"start": at(8, 59)}, {"end": at(9, 31)}, {"start": at(9, 30)},
    {"start": at(9, 0, 30)}, {"end": at(9, 29, 30)}, {"cutoff": datetime(2026, 12, 1, 9)},
])
def test_invalid_or_offgrid_window_rejects(changes):
    with pytest.raises(ContractError):
        session().expected_starts(CandleInterval.ONE_MINUTE, **changes)


def test_partial_segment_is_not_silently_shortened_for_five_minute_grid():
    value = session(segments=(TradingSegment(at(9), at(9, 9)),))
    assert len(value.expected_starts(CandleInterval.ONE_MINUTE)) == 9
    with pytest.raises(ContractError) as caught:
        value.expected_starts(CandleInterval.FIVE_MINUTES)
    assert caught.value.code == "INVALID_INTRADAY_CALENDAR"


@pytest.mark.parametrize("start,end,interval", [
    (at(9, 5), at(9, 10), CandleInterval.FIVE_MINUTES),
    (at(9, 20), at(9, 21), CandleInterval.ONE_MINUTE),
])
def test_segment_for_returns_the_exact_declared_segment(start, end, interval):
    value = session()
    actual = value.segment_for(start, end, interval)
    assert actual in value.segments
    assert actual.start <= start < end <= actual.end


@pytest.mark.parametrize("start,end,interval", [
    (at(9, 9), at(9, 14), CandleInterval.FIVE_MINUTES),
    (at(9, 10), at(9, 15), CandleInterval.FIVE_MINUTES),
    (at(8, 59), at(9), CandleInterval.ONE_MINUTE),
    (at(9, 20, 30), at(9, 21, 30), CandleInterval.ONE_MINUTE),
    (at(9, 20), at(9, 22), CandleInterval.ONE_MINUTE),
])
def test_segment_for_rejects_break_outside_offgrid_and_wrong_duration(start, end, interval):
    with pytest.raises(ContractError):
        session().segment_for(start, end, interval)


@pytest.mark.parametrize("instant,expected", [
    (at(8), 0.0), (at(9), 0.0), (at(9, 5), 0.25), (at(9, 10), 0.5),
    (at(9, 15), 0.5), (at(9, 20), 0.5), (at(9, 25), 0.75), (at(9, 30), 1.0), (at(10), 1.0),
])
def test_progress_excludes_breaks_and_clips_outside_session(instant, expected):
    assert session().progress_at(instant) == expected


@pytest.mark.parametrize("changes", [
    {"session_date": date(2026, 12, 2)}, {"session_date": at(9)}, {"timezone_name": "UTC"},
    {"session_id": ""}, {"calendar_id": " "}, {"calendar_version": ""}, {"evidence_ref": ""},
    {"segments": ()}, {"segments": ("segment",)},
    {"segments": (TradingSegment(at(9, 20), at(9, 30)), TradingSegment(at(9), at(9, 10)))},
    {"segments": (TradingSegment(at(9), at(9, 10)), TradingSegment(at(9, 5), at(9, 15)))},
])
def test_invalid_session_declarations_reject(changes):
    with pytest.raises(ContractError):
        session(**changes)


@pytest.mark.parametrize("start,end", [
    (at(9), at(9)), (at(9, 1), at(9)),
    (datetime(2026, 12, 1, 9), at(9, 10)),
    (at(9), at(9) + timedelta(days=1, seconds=1)),
])
def test_invalid_segment_boundaries_reject(start, end):
    with pytest.raises(ContractError):
        TradingSegment(start, end)


def test_session_cannot_claim_an_end_on_another_vietnam_date():
    with pytest.raises(ContractError):
        session(segments=(TradingSegment(at(23, 59), at(23, 59) + timedelta(minutes=1)),))


def test_calendar_lookup_is_explicit_immutable_and_has_no_fallback():
    original = session()
    supplied = [original]
    calendar = SuppliedSessionCalendar(supplied)
    supplied.clear()
    assert isinstance(calendar, SessionCalendar)
    assert calendar.get_session(original.session_id) == original
    assert len(calendar.sessions) == 1
    with pytest.raises(ContractError) as caught:
        calendar.get_session("not-supplied")
    assert caught.value.code == "INTRADAY_SESSION_NOT_SUPPLIED"
    with pytest.raises(TypeError):
        calendar._by_id["new"] = original
    with pytest.raises(FrozenInstanceError):
        calendar.sessions = ()


def test_duplicate_session_id_and_abstract_calendar_reject():
    with pytest.raises(ContractError):
        SuppliedSessionCalendar((session(), session()))
    with pytest.raises(TypeError):
        SessionCalendar()


def test_digest_is_stable_and_binds_calendar_evidence_and_segments():
    original = session()
    assert original.content_digest == session().content_digest
    assert len(original.content_digest) == 64
    assert original.content_digest != replace(original, evidence_ref="fixture:changed").content_digest
    assert original.content_digest != replace(original, calendar_version="fixture-v2").content_digest


def test_forged_session_or_nested_segment_cannot_enter_grid():
    value = session()
    object.__setattr__(value, "evidence_ref", "fixture:unbound-change")
    with pytest.raises(ContractError):
        value.expected_starts(CandleInterval.ONE_MINUTE)
    value = session()
    object.__setattr__(value.segments[0], "end", at(8))
    with pytest.raises(ContractError):
        value.progress_at(at(9))


@pytest.mark.parametrize("interval", ["1m", None, True])
def test_interval_must_be_the_existing_explicit_contract(interval):
    with pytest.raises(ContractError):
        session().expected_starts(interval)
