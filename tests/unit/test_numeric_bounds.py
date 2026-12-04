"""B6 numeric boundaries use synthetic values only; no source or I/O."""

from decimal import Decimal
from fractions import Fraction

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.providers import DailySourcePage, RetrievalLimits


_DURATIONS = (
    "request_timeout_seconds", "total_duration_seconds", "retry_delay_seconds",
    "max_retry_delay_seconds", "minimum_interval_seconds",
)
_COUNTS = ("max_response_bytes", "max_records", "max_pages", "max_requests", "max_retries")
_INVALID_NUMBERS = (
    pytest.param(10 ** 10000, id="huge-positive-int"),
    pytest.param(-(10 ** 10000), id="huge-negative-int"),
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="positive-infinity"),
    pytest.param(float("-inf"), id="negative-infinity"),
    pytest.param(True, id="boolean"),
    pytest.param(None, id="null"),
    pytest.param("1.0", id="numeric-text"),
    pytest.param(Decimal("1"), id="decimal"),
    pytest.param(Fraction(1, 2), id="fraction"),
    pytest.param(complex(1, 0), id="complex"),
    pytest.param([], id="list"),
    pytest.param({}, id="mapping"),
)


def _limits(**changes):
    values = dict(
        request_timeout_seconds=1, total_duration_seconds=10.0,
        max_response_bytes=128, max_records=16, max_pages=16, max_requests=16,
        max_retries=0, retry_delay_seconds=0, max_retry_delay_seconds=0,
        minimum_interval_seconds=0,
    )
    values.update(changes)
    return RetrievalLimits(**values)


def _page(delay):
    return DailySourcePage((), 0, None, False, False, 429, delay)


@pytest.mark.parametrize("field", _DURATIONS)
@pytest.mark.parametrize("value", _INVALID_NUMBERS)
def test_invalid_duration_values_have_stable_contract_errors(field, value):
    with pytest.raises(ContractError) as error:
        _limits(**{field: value})
    assert error.value.code == "INVALID_RETRIEVAL_LIMIT"
    assert error.value.field == field


@pytest.mark.parametrize("field", _COUNTS)
@pytest.mark.parametrize("value", _INVALID_NUMBERS)
def test_invalid_count_values_have_stable_contract_errors(field, value):
    with pytest.raises(ContractError) as error:
        _limits(**{field: value})
    assert error.value.code == "INVALID_RETRIEVAL_LIMIT"
    assert error.value.field == field


@pytest.mark.parametrize("value", _INVALID_NUMBERS)
def test_invalid_response_byte_count_has_stable_contract_error(value):
    with pytest.raises(ContractError) as error:
        DailySourcePage((), value, None, True, False, 200, None)
    assert error.value.code == "INVALID_SOURCE_PAGE"
    assert error.value.field == "response_bytes"


def test_valid_large_integer_counts_are_not_rounded_or_arbitrarily_capped():
    count = 2 ** 64 + 1
    limits = _limits(**{field: count for field in _COUNTS})
    for field in _COUNTS:
        assert getattr(limits, field) is count
    assert DailySourcePage((), count, None, True, False, 200, None).response_bytes is count


@pytest.mark.parametrize("field", _DURATIONS)
def test_negative_finite_durations_have_stable_contract_errors(field):
    with pytest.raises(ContractError) as error:
        _limits(**{field: -0.125})
    assert error.value.code == "INVALID_RETRIEVAL_LIMIT"
    assert error.value.field == field


@pytest.mark.parametrize("field", ("request_timeout_seconds", "total_duration_seconds"))
@pytest.mark.parametrize("zero", (0, 0.0, -0.0))
def test_timeout_and_total_duration_still_require_positive_values(field, zero):
    with pytest.raises(ContractError) as error:
        _limits(**{field: zero})
    assert error.value.code == "INVALID_RETRIEVAL_LIMIT"
    assert error.value.field == field


@pytest.mark.parametrize("zero", (0, 0.0, -0.0))
def test_zero_waits_remain_valid_and_preserve_original_numeric_types(zero):
    limits = _limits(retry_delay_seconds=zero, max_retry_delay_seconds=zero,
                     minimum_interval_seconds=zero)
    for field in ("retry_delay_seconds", "max_retry_delay_seconds", "minimum_interval_seconds"):
        assert getattr(limits, field) is zero


def test_valid_plain_numeric_limits_preserve_public_field_values_and_types():
    limits = _limits(request_timeout_seconds=2, total_duration_seconds=20.5,
                     retry_delay_seconds=1, max_retry_delay_seconds=2.0,
                     minimum_interval_seconds=0.125)
    assert type(limits.request_timeout_seconds) is int
    assert limits.request_timeout_seconds == 2
    assert type(limits.total_duration_seconds) is float
    assert limits.total_duration_seconds == 20.5
    assert limits.retry_delay_seconds == 1
    assert limits.max_retry_delay_seconds == 2.0
    assert limits.minimum_interval_seconds == 0.125


@pytest.mark.parametrize("value", tuple(value for value in _INVALID_NUMBERS
                                       if value.id != "null"))
def test_invalid_retry_after_values_have_stable_contract_errors(value):
    with pytest.raises(ContractError) as error:
        _page(value)
    assert error.value.code == "INVALID_SOURCE_PAGE"
    assert error.value.field == "retry_after_seconds"


@pytest.mark.parametrize("value", (-1, -0.125))
def test_negative_finite_retry_after_has_stable_contract_error(value):
    with pytest.raises(ContractError) as error:
        _page(value)
    assert error.value.code == "INVALID_SOURCE_PAGE"
    assert error.value.field == "retry_after_seconds"


@pytest.mark.parametrize("value", (None, 0, 0.0, -0.0, 1, 0.125))
def test_optional_finite_nonnegative_retry_after_preserves_valid_values(value):
    assert _page(value).retry_after_seconds is value


def test_unsupported_numeric_objects_do_not_execute_conversion_hooks():
    class ConversionSentinel:
        def __float__(self):
            pytest.fail("unsupported values must be rejected before conversion")

        def __lt__(self, other):
            pytest.fail("unsupported values must be rejected before comparison")

    value = ConversionSentinel()
    with pytest.raises(ContractError) as limits_error:
        _limits(request_timeout_seconds=value)
    with pytest.raises(ContractError) as page_error:
        _page(value)
    assert limits_error.value.code == "INVALID_RETRIEVAL_LIMIT"
    assert page_error.value.code == "INVALID_SOURCE_PAGE"


def test_b6_retry_delay_exceeding_budget_reports_field_context():
    with pytest.raises(ContractError) as error:
        _limits(retry_delay_seconds=3.0, max_retry_delay_seconds=2.0)
    assert error.value.code == "INVALID_RETRIEVAL_LIMIT"
    assert error.value.field == "retry_delay_seconds"
