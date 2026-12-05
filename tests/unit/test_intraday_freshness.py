"""Independent synthetic freshness facts; no real candle/provider data."""

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import InstrumentType
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.intraday.contracts import CandleInterval, IntradayCandle
from asm_ml.intraday.freshness import (
    FreshnessPolicy, FreshnessStatus, IntradayFreshness, evaluate_freshness,
)


_LOCAL = timezone(timedelta(hours=7))


def at(hour, minute=0, second=0):
    return datetime(2026, 12, 1, hour, minute, second, tzinfo=_LOCAL)


def candle(*, available_at=at(9, 1), retrieved_at=at(9, 2)):
    source = ProviderProvenance(
        "synthetic-intraday", "Synthetic Intraday", "synthetic-bar-0", retrieved_at,
        available_at, "synthetic-fixture" if available_at is not None else None,
        "fixture:explicit-availability" if available_at is not None else None,
    )
    return IntradayCandle(
        "HPG", InstrumentType.STOCK, "SYNTHETIC_EXCHANGE", "fixture:exchange", "VND",
        "synthetic-unadjusted", CandleInterval.ONE_MINUTE, at(9), at(9, 1), at(9), at(9, 30),
        Decimal("10"), Decimal("12"), Decimal("9"), Decimal("11"), Decimal("0"), source, True,
    )


def policy():
    return FreshnessPolicy(timedelta(minutes=3), timedelta(minutes=3))


def test_freshness_preserves_three_separate_ages_and_exact_inclusive_limits():
    result = evaluate_freshness(candle(), cutoff=at(9, 4), policy=policy())
    assert type(result) is IntradayFreshness
    assert result.status is FreshnessStatus.FRESH
    assert result.reason_codes == ()
    assert result.event_time == at(9)
    assert result.event_end == at(9, 1)
    assert result.event_age == result.availability_age == timedelta(minutes=3)
    assert result.retrieval_age == timedelta(minutes=2)
    assert result.cutoff.tzinfo is timezone.utc
    assert result.real_readiness_eligible is False


def test_one_microsecond_beyond_limit_is_stale():
    result = evaluate_freshness(candle(), cutoff=at(9, 4) + timedelta(microseconds=1), policy=policy())
    assert result.status is FreshnessStatus.STALE
    assert result.reason_codes == ("STALE_EVENT", "STALE_AVAILABILITY")


def test_recent_retrieval_cannot_promote_old_event_or_availability():
    result = evaluate_freshness(candle(retrieved_at=at(9, 10)), cutoff=at(9, 11), policy=policy())
    assert result.status is FreshnessStatus.STALE
    assert result.reason_codes == ("STALE_EVENT", "STALE_AVAILABILITY")
    assert result.retrieval_age == timedelta(minutes=1)
    assert result.availability_age == timedelta(minutes=10)


def test_recent_availability_cannot_hide_old_event():
    result = evaluate_freshness(candle(available_at=at(9, 10), retrieved_at=at(9, 10)),
                                cutoff=at(9, 11), policy=policy())
    assert result.status is FreshnessStatus.STALE
    assert result.reason_codes == ("STALE_EVENT",)
    assert result.availability_age == timedelta(minutes=1)


def test_availability_and_event_limits_are_configured_independently():
    result = evaluate_freshness(candle(), cutoff=at(9, 4), policy=FreshnessPolicy(
        max_availability_age=timedelta(minutes=2), max_event_age=timedelta(minutes=10)))
    assert result.status is FreshnessStatus.STALE
    assert result.reason_codes == ("STALE_AVAILABILITY",)


@pytest.mark.parametrize("cutoff,expected", [
    (at(8, 59), ("FUTURE_EVENT_TIME", "FUTURE_EVENT_END", "FUTURE_RETRIEVAL", "FUTURE_AVAILABILITY")),
    (at(9, 0, 30), ("FUTURE_EVENT_END", "FUTURE_RETRIEVAL", "FUTURE_AVAILABILITY")),
    (at(9, 1), ("FUTURE_RETRIEVAL",)),
])
def test_future_any_clock_is_never_fresh(cutoff, expected):
    result = evaluate_freshness(candle(), cutoff=cutoff, policy=policy())
    assert result.status is FreshnessStatus.FUTURE
    assert result.reason_codes == expected


def test_future_availability_is_distinct_from_retrieval():
    result = evaluate_freshness(candle(available_at=at(9, 5)), cutoff=at(9, 4), policy=policy())
    assert result.status is FreshnessStatus.FUTURE
    assert result.reason_codes == ("FUTURE_AVAILABILITY",)
    assert result.availability_age == -timedelta(minutes=1)


def test_unknown_availability_is_not_inferred_from_retrieval_or_stale_event():
    value = candle(available_at=None)
    result = evaluate_freshness(value, cutoff=at(9, 20), policy=policy())
    assert result.status is FreshnessStatus.UNKNOWN
    assert result.reason_codes == ("AVAILABILITY_UNKNOWN",)
    assert result.available_at is result.availability_age is None
    assert result.event_age == timedelta(minutes=19)
    assert value.available_at is None


def test_future_known_clock_precedes_unknown_availability_status():
    result = evaluate_freshness(candle(available_at=None), cutoff=at(9, 1), policy=policy())
    assert result.status is FreshnessStatus.FUTURE
    assert result.reason_codes == ("FUTURE_RETRIEVAL",)
    assert result.available_at is result.availability_age is None


@pytest.mark.parametrize("duration", [timedelta(0), timedelta(microseconds=-1), timedelta(days=32), 60, True, None])
@pytest.mark.parametrize("field", ["max_availability_age", "max_event_age"])
def test_policy_requires_two_explicit_positive_bounded_durations(field, duration):
    with pytest.raises(ContractError):
        FreshnessPolicy(**{"max_availability_age": timedelta(minutes=1),
                           "max_event_age": timedelta(minutes=1), field: duration})


@pytest.mark.parametrize("cutoff", [None, "2026-12-01", datetime(2026, 12, 1, 9)])
def test_naive_or_invalid_cutoff_rejects(cutoff):
    with pytest.raises(ContractError):
        evaluate_freshness(candle(), cutoff=cutoff, policy=policy())


@pytest.mark.parametrize("value", [None, object(), "candle"])
def test_untyped_candle_rejects_with_safe_contract_error(value):
    with pytest.raises(ContractError) as caught:
        evaluate_freshness(value, cutoff=at(9, 4), policy=policy())
    assert caught.value.code == "INVALID_INTRADAY_FRESHNESS"


@pytest.mark.parametrize("field,value", [("closed", False), ("volume", Decimal("-1")),
                                        ("open", Decimal("NaN")), ("schema_version", "unsupported")])
def test_forged_candle_state_is_revalidated(field, value):
    original = candle()
    object.__setattr__(original, field, value)
    with pytest.raises(ContractError) as caught:
        evaluate_freshness(original, cutoff=at(9, 4), policy=policy())
    assert caught.value.code == "INVALID_INTRADAY_FRESHNESS"


def test_forged_nested_provenance_and_incomplete_instances_reject_safely():
    original = candle()
    object.__setattr__(original.provenance, "retrieved_at", "not-an-instant")
    with pytest.raises(ContractError):
        evaluate_freshness(original, cutoff=at(9, 4), policy=policy())
    with pytest.raises(ContractError):
        evaluate_freshness(object.__new__(IntradayCandle), cutoff=at(9, 4), policy=policy())
    with pytest.raises(ContractError):
        evaluate_freshness(candle(), cutoff=at(9, 4), policy=object.__new__(FreshnessPolicy))


def test_forged_policy_cannot_extend_limits_silently():
    value = policy()
    object.__setattr__(value, "max_event_age", timedelta(0))
    with pytest.raises(ContractError):
        evaluate_freshness(candle(), cutoff=at(9, 4), policy=value)


def test_freshness_result_is_immutable_and_digest_is_reproducible():
    first = evaluate_freshness(candle(), cutoff=at(9, 4), policy=policy())
    second = evaluate_freshness(candle(), cutoff=at(9, 4), policy=policy())
    assert first == second
    assert len(first.content_digest) == 64
    assert len(policy().content_digest) == 64
    assert policy().content_digest != FreshnessPolicy(timedelta(minutes=4), timedelta(minutes=3)).content_digest
    with pytest.raises(FrozenInstanceError):
        first.status = FreshnessStatus.FRESH
    with pytest.raises(ContractError):
        replace(first, event_age=timedelta(0))
    with pytest.raises(ContractError):
        replace(first, status=FreshnessStatus.UNKNOWN, reason_codes=("AVAILABILITY_UNKNOWN",))
