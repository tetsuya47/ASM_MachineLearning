"""I5/I6 offline rules only: fake sources, clocks and in-memory authorization.

No successful test supplies provider permission, upstream operational evidence,
market coverage, final Data Readiness acceptance or permission to start Phase 2.
"""

from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timezone
from pathlib import Path
import os

import pytest

from asm_ml.config import load_config
from asm_ml.core.errors import ContractError, ProviderError, ProviderTimeoutError, ProviderUnavailableError
from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.providers import (
    DailyMarketRequest,
    DailyRequestScope,
    DailySourcePage,
    ProviderStatus,
    RetrievalLimits,
    create_controlled_daily_provider,
)
from asm_ml.data.providers import vn_market_data_adapter as adapter_module


_ID = "dnse_vn_market_data"
_START = date(2026, 11, 1)
_END = date(2026, 11, 30)
_NOW = datetime(2026, 12, 1, 3, tzinfo=timezone.utc)


def _limits(**changes):
    """All numbers are synthetic fixture policy, never production defaults."""
    values = dict(
        request_timeout_seconds=0.5, total_duration_seconds=10.0,
        max_response_bytes=128, max_records=8, max_pages=20,
        max_requests=20, max_retries=2, retry_delay_seconds=1.0,
        max_retry_delay_seconds=2.0, minimum_interval_seconds=0.0,
    )
    values.update(changes)
    return RetrievalLimits(**values)


def _config(**changes):
    config = load_config(Path(__file__).parents[2] / "configs")
    providers = []
    for provider in config.sources:
        if provider.provider_id == _ID:
            provider = replace(
                provider, availability_status="available", access_status="approved",
                permission_status="approved", verification_status="verified",
                capabilities_verified=True, supported_instruments=("STOCK", "INDEX"),
                supported_intervals=("1D",), permitted_use_cases=("ml_research",),
                permission_evidence_ref="synthetic-only:permission",
                credential_mode="none", required_environment_variables=(),
                credential_configuration_evidence_ref="synthetic-only:no-credentials",
            )
            provider = replace(provider, **changes)
        providers.append(provider)
    return replace(
        config, sources=tuple(providers),
        selection_policy=replace(config.selection_policy, selected_provider_id=_ID),
    )


def _record(symbol="HPG", day=date(2026, 11, 30)):
    record_id = f"synthetic:{symbol}:{day}"
    return RawMarketRecord(
        record_id,
        {"ticker": symbol, "trading_date": day, "open": 100, "high": 110,
         "low": 90, "close": 105, "volume": 10},
        ProviderProvenance(_ID, "Synthetic source", record_id, _NOW),
    )


def _page(records=(), *, size=8, cursor=None, complete=True,
          partial=False, status=200, retry_after=None):
    return DailySourcePage(tuple(records), size, cursor, complete, partial, status, retry_after)


def _request(symbols=("HPG",), *, start=_START, end=_END, cap=5):
    return DailyMarketRequest(tuple(symbols), start, end, cap)


class FakeClock:
    def __init__(self):
        self.value = 0.0
        self.sleeps = []

    def now(self):
        return self.value

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.value += seconds


class FakePageSource:
    provider_id = _ID

    def __init__(self, responses, *, clock=None, advance=0.0):
        self.responses = list(responses)
        self.calls = []
        self.clock = clock
        self.advance = advance

    def fetch_page(self, request, **bounds):
        self.calls.append((request, bounds))
        if self.clock is not None:
            self.clock.value += self.advance
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def _workflow(*, config=None, source=None, limits=None, scope=None, clock=None):
    config = config or _config()
    source = source if source is not None else FakePageSource([_page([_record()])])
    clock = clock or FakeClock()
    loaded = []

    def loader(provider_id):
        loaded.append(provider_id)
        return source

    workflow = create_controlled_daily_provider(
        config, limits=limits or _limits(),
        scope=scope or DailyRequestScope(("HPG", "VN30"), _START, _END),
        monotonic_fn=clock.now, sleep_fn=clock.sleep, _source_loader=loader,
    )
    return workflow, config, source, clock, loaded


@pytest.mark.parametrize("changes", [
    {"max_pages": True}, {"max_records": 0}, {"max_requests": -1},
    {"max_retries": -1}, {"max_response_bytes": 1.5},
    {"request_timeout_seconds": 0}, {"total_duration_seconds": float("inf")},
    {"retry_delay_seconds": float("nan")}, {"minimum_interval_seconds": -1},
    {"retry_delay_seconds": 3.0},
])
def test_i5_limits_require_explicit_finite_valid_values(changes):
    with pytest.raises(ContractError):
        _limits(**changes)


def test_i5_limits_and_scope_are_immutable():
    limits = _limits()
    scope = DailyRequestScope(["HPG"], _START, _END)
    assert scope.tickers == ("HPG",)
    with pytest.raises(FrozenInstanceError):
        limits.max_records = 99
    with pytest.raises(FrozenInstanceError):
        scope.end_date = date(2027, 1, 1)


@pytest.mark.parametrize("market_request", [
    _request(("VIC",)), _request(start=date(2026, 10, 31)),
    _request(end=date(2026, 12, 1)), _request(cap=9),
])
def test_i5_scope_preflight_happens_before_source_loading(market_request):
    workflow, config, source, _, loaded = _workflow()
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(market_request, current_config=config)
    assert error.value.code == "PROVIDER_REQUEST_SCOPE_EXCEEDED"
    assert loaded == source.calls == []


def test_i5_typed_pages_forward_explicit_bounds_and_account_globally():
    source = FakePageSource([_page([_record("HPG")]), _page([_record("VN30")])])
    workflow, config, _, _, loaded = _workflow(source=source)
    result = workflow.fetch_daily(_request(("HPG", "VN30")), current_config=config)
    assert loaded == [_ID]
    assert result.completed_symbols == ("HPG", "VN30")
    assert (result.pages, result.requests, result.response_bytes) == (2, 2, 16)
    assert result.batch.status is ProviderStatus.AVAILABLE
    assert result.batch.records == (_record("HPG"), _record("VN30"))
    assert source.calls[0][1] == dict(
        cursor=_START, timeout_seconds=0.5, max_response_bytes=128, remaining_records=5,
    )
    assert source.calls[1][1]["remaining_records"] == 4


@pytest.mark.parametrize("size,expected", [(128, None), (129, "PROVIDER_RESPONSE_TOO_LARGE")])
def test_i5_response_byte_boundary_is_explicit(size, expected):
    source = FakePageSource([_page([_record()], size=size)])
    workflow, config, _, _, _ = _workflow(source=source)
    if expected:
        with pytest.raises(ProviderError) as error:
            workflow.fetch_daily(_request(), current_config=config)
        assert error.value.code == expected
    else:
        assert workflow.fetch_daily(_request(), current_config=config).response_bytes == 128
    assert source.calls[0][1]["max_response_bytes"] == 128


def test_i5_record_cap_is_global_and_never_silently_truncates():
    source = FakePageSource([_page([_record(), _record(day=date(2026, 11, 27))])])
    workflow, config, _, _, _ = _workflow(source=source, limits=_limits(max_records=1))
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(cap=1), current_config=config)
    assert error.value.code == "PROVIDER_RECORD_LIMIT_EXCEEDED"
    assert len(source.calls) == 1


def test_i5_record_cap_prevents_another_symbol_request_after_budget_exhaustion():
    source = FakePageSource([_page([_record("HPG")]), _page([_record("VN30")])])
    workflow, config, _, _, _ = _workflow(source=source, limits=_limits(max_records=1))
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(("HPG", "VN30"), cap=1), current_config=config)
    assert error.value.code == "PROVIDER_RECORD_LIMIT_EXCEEDED"
    assert len(source.calls) == 1


def test_i5_advancing_pages_complete_without_losing_records():
    first = _record(day=date(2026, 11, 27))
    last = _record()
    source = FakePageSource([
        _page([first], cursor=date(2026, 11, 30), complete=False), _page([last]),
    ])
    workflow, config, _, _, _ = _workflow(source=source)
    result = workflow.fetch_daily(_request(), current_config=config)
    assert result.batch.records == (first, last)
    assert source.calls[1][1]["cursor"] == date(2026, 11, 30)


def test_i5_overlapping_pages_are_rejected_without_dropping_evidence():
    original = _record(day=date(2026, 11, 27))
    source = FakePageSource([
        _page([original], cursor=_END, complete=False), _page([original]),
    ])
    workflow, config, _, _, _ = _workflow(source=source)
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_PAGE_OVERLAP"
    assert source.responses == []
    assert original.fields["trading_date"] == date(2026, 11, 27)


def test_i5_page_order_is_checked_without_sorting_the_raw_records():
    original = (_record(), _record(day=date(2026, 11, 27)))
    source = FakePageSource([_page(original)])
    workflow, config, _, _, _ = _workflow(source=source)
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_PAGE_ORDER_INVALID"
    assert tuple(record.fields["trading_date"] for record in original) == (_END, date(2026, 11, 27))


@pytest.mark.parametrize("cursor", [_START, date(2026, 12, 1), date(2026, 11, 27)])
def test_i5_invalid_page_cursors_do_not_trigger_another_request(cursor):
    source = FakePageSource([_page([_record(day=date(2026, 11, 27))], cursor=cursor, complete=False)])
    workflow, config, _, _, _ = _workflow(source=source)
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_CURSOR_INVALID"
    assert len(source.calls) == 1


@pytest.mark.parametrize("page", [
    _page(partial=True), _page(complete=False),
    _page(cursor=date(2026, 11, 30), complete=True),
])
def test_i5_partial_or_missing_terminal_evidence_cannot_become_complete(page):
    workflow, config, source, _, _ = _workflow(source=FakePageSource([page]))
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_COMPLETENESS_UNVERIFIED"
    assert len(source.calls) == 1


def test_i5_page_limit_blocks_request_three_and_is_global_across_symbols():
    source = FakePageSource([
        _page([_record("HPG", date(2026, 11, 26))]),
        _page([_record("VN30", date(2026, 11, 27))], cursor=_END, complete=False),
        _page([_record("VN30")]),
    ])
    workflow, config, _, _, _ = _workflow(source=source, limits=_limits(max_pages=2))
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(("HPG", "VN30")), current_config=config)
    assert error.value.code == "PROVIDER_PAGE_LIMIT_EXCEEDED"
    assert len(source.calls) == 2


def test_i5_page_attempt_budget_also_counts_retries():
    source = FakePageSource([TimeoutError(), TimeoutError(), _page()])
    workflow, config, _, _, _ = _workflow(source=source, limits=_limits(max_pages=2))
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_PAGE_LIMIT_EXCEEDED"
    assert len(source.calls) == 2


def test_i5_retry_budget_two_means_at_most_three_attempts_with_safe_error():
    source = FakePageSource([TimeoutError("synthetic diagnostic must not escape")] * 3)
    workflow, config, _, clock, _ = _workflow(source=source)
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_TIMEOUT"
    assert "synthetic diagnostic" not in str(error.value)
    assert len(source.calls) == 3
    assert clock.sleeps == [1.0, 1.0]


def test_i5_request_budget_is_global_across_retries():
    source = FakePageSource([TimeoutError(), _page()])
    workflow, config, _, _, _ = _workflow(source=source, limits=_limits(max_requests=1))
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_REQUEST_LIMIT_EXCEEDED"
    assert len(source.calls) == 1


def test_i5_retry_budget_is_global_across_symbols():
    source = FakePageSource([
        TimeoutError(), TimeoutError(), _page([_record("HPG")]),
        TimeoutError(), _page([_record("VN30")]),
    ])
    workflow, config, _, clock, _ = _workflow(source=source)
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(("HPG", "VN30")), current_config=config)
    assert error.value.code == "PROVIDER_TIMEOUT"
    assert len(source.calls) == 4
    assert clock.sleeps == [1.0, 1.0]


@pytest.mark.parametrize("status", [429, 503])
def test_i5_retry_after_is_honored_with_injected_sleep(status):
    source = FakePageSource([
        _page(status=status, complete=False, retry_after=1.0), _page([_record()]),
    ])
    workflow, config, _, clock, _ = _workflow(source=source)
    result = workflow.fetch_daily(_request(), current_config=config)
    assert clock.sleeps == [1.0]
    assert (result.requests, result.pages) == (2, 2)


@pytest.mark.parametrize("status", [429, 503])
def test_i5_retry_after_larger_than_budget_aborts_without_early_retry(status):
    source = FakePageSource([_page(status=status, complete=False, retry_after=3.0), _page()])
    workflow, config, _, clock, _ = _workflow(source=source)
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_RETRY_DELAY_EXCEEDED"
    assert len(source.calls) == 1
    assert clock.sleeps == []


def test_i5_minimum_interval_applies_across_symbols():
    source = FakePageSource([_page(), _page()])
    workflow, config, _, clock, _ = _workflow(source=source, limits=_limits(minimum_interval_seconds=0.5))
    workflow.fetch_daily(_request(("HPG", "VN30")), current_config=config)
    assert clock.sleeps == [0.5]


def test_i5_duration_violation_is_detected_without_claiming_call_cancellation():
    clock = FakeClock()
    source = FakePageSource([_page([_record()])], clock=clock, advance=1.001)
    workflow, config, _, _, _ = _workflow(source=source, clock=clock, limits=_limits(total_duration_seconds=1.0))
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_DURATION_EXCEEDED"
    assert len(source.calls) == 1
    assert source.calls[0][1]["timeout_seconds"] == 0.5
    assert clock.value == 1.001


def test_i5_per_call_deadline_violation_is_rejected_even_with_total_budget_left():
    clock = FakeClock()
    source = FakePageSource([_page([_record()])], clock=clock, advance=0.2)
    workflow, config, _, _, _ = _workflow(
        source=source, clock=clock, limits=_limits(request_timeout_seconds=0.1),
    )
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_TIMEOUT"
    assert len(source.calls) == 1
    assert source.calls[0][1]["timeout_seconds"] == 0.1
    assert clock.value == 0.2
    assert clock.sleeps == []


def test_i5_existing_provider_timeout_contract_uses_same_bounded_retry_policy():
    source = FakePageSource([ProviderTimeoutError(provider_id=_ID), _page([_record()])])
    workflow, config, _, clock, _ = _workflow(source=source)
    result = workflow.fetch_daily(_request(), current_config=config)
    assert result.requests == 2
    assert clock.sleeps == [1.0]


def test_i5_timeout_passed_to_next_attempt_is_capped_by_remaining_total_budget():
    source = FakePageSource([TimeoutError(), _page([_record()])])
    workflow, config, _, _, _ = _workflow(
        source=source, limits=_limits(request_timeout_seconds=2.0, total_duration_seconds=1.5),
    )
    workflow.fetch_daily(_request(), current_config=config)
    assert source.calls[0][1]["timeout_seconds"] == 1.5
    assert source.calls[1][1]["timeout_seconds"] == 0.5


def test_i5_timeout_and_remaining_duration_use_the_same_dispatch_instant():
    class AdvancingClock(FakeClock):
        def __init__(self):
            super().__init__()
            self.instants = iter((0.0, 0.0, 0.25, 0.75, 0.75))

        def now(self):
            self.value = next(self.instants, self.value)
            return self.value

    class CheckingSource(FakePageSource):
        def fetch_page(self, request, **bounds):
            # This asserts the handoff contract, not actual request cancellation.
            self.dispatched_at = clock.value
            return super().fetch_page(request, **bounds)

    clock = AdvancingClock()
    source = CheckingSource([_page([_record()])])
    workflow, config, _, _, _ = _workflow(
        source=source, clock=clock,
        limits=_limits(request_timeout_seconds=2.0, total_duration_seconds=1.0),
    )
    result = workflow.fetch_daily(_request(), current_config=config)
    assert result.requests == 1
    assert source.dispatched_at == 0.25
    assert source.calls[0][1]["timeout_seconds"] == 0.75
    assert source.dispatched_at + source.calls[0][1]["timeout_seconds"] == 1.0


def test_i5_exhausted_duration_prevents_dispatch_even_at_exact_deadline():
    class ExhaustedClock(FakeClock):
        def __init__(self):
            super().__init__()
            self.instants = iter((0.0, 1.0, 1.0))

        def now(self):
            self.value = next(self.instants, self.value)
            return self.value

    source = FakePageSource([_page()])
    workflow, config, _, _, _ = _workflow(
        source=source, clock=ExhaustedClock(), limits=_limits(total_duration_seconds=1.0),
    )
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_DURATION_EXCEEDED"
    assert source.calls == []


def test_i5_clock_exception_is_sanitized_before_source_loading():
    class BrokenClock(FakeClock):
        def now(self):
            raise RuntimeError("synthetic diagnostic must not escape")

    workflow, config, source, _, loaded = _workflow(clock=BrokenClock())
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_CLOCK_INVALID"
    assert "synthetic diagnostic" not in str(error.value)
    assert loaded == source.calls == []


@pytest.mark.parametrize("clock_value", [True, float("nan"), float("inf"), "invalid", 10 ** 1000])
def test_i5_invalid_clock_value_fails_before_source_loading(clock_value):
    class InvalidClock(FakeClock):
        def now(self):
            return clock_value

    workflow, config, source, _, loaded = _workflow(clock=InvalidClock())
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_CLOCK_INVALID"
    assert loaded == source.calls == []


def test_i5_clock_cannot_move_backwards_to_recover_duration_budget():
    class BackwardClock(FakeClock):
        def __init__(self):
            super().__init__()
            self.instants = iter((1.0, 0.0))

        def now(self):
            return next(self.instants, 0.0)

    workflow, config, source, _, _ = _workflow(clock=BackwardClock())
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_CLOCK_INVALID"
    assert source.calls == []


def test_i5_wait_that_returns_early_cannot_retry_before_required_delay():
    class EarlyClock(FakeClock):
        def sleep(self, seconds):
            self.sleeps.append(seconds)
            # Deliberately does not advance the clock.

    source = FakePageSource([_page(status=429, retry_after=1.0), _page()])
    workflow, config, _, clock, _ = _workflow(source=source, clock=EarlyClock())
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_DELAY_NOT_HONORED"
    assert len(source.calls) == 1 and clock.sleeps == [1.0]


def test_i5_retry_wait_cannot_exceed_remaining_duration():
    source = FakePageSource([TimeoutError(), _page()])
    workflow, config, _, clock, _ = _workflow(source=source, limits=_limits(total_duration_seconds=0.5))
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_DURATION_EXCEEDED"
    assert clock.sleeps == []
    assert len(source.calls) == 1


def test_i5_empty_terminal_pages_do_not_assert_market_coverage():
    workflow, config, _, _, _ = _workflow(source=FakePageSource([_page()]))
    result = workflow.fetch_daily(_request(), current_config=config)
    assert result.batch.status is ProviderStatus.AVAILABLE
    assert result.batch.records == ()
    assert result.completed_symbols == ("HPG",)
    assert not hasattr(result, "data_readiness_passed")


def test_i5_wrong_page_type_is_rejected_without_retrying_it():
    workflow, config, source, _, _ = _workflow(source=FakePageSource([None]))
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_INVALID_PAGE"
    assert len(source.calls) == 1


def test_i6_null_selection_prevents_loader_and_credential_reads(monkeypatch):
    config = load_config(Path(__file__).parents[2] / "configs")
    called = []

    def forbidden(*args, **kwargs):
        called.append(True)
        pytest.fail("authorization must precede loader/import/credential lookup")

    with monkeypatch.context() as isolated:
        isolated.setattr(adapter_module, "import_module", forbidden)
        isolated.setattr(os, "getenv", forbidden)
        with pytest.raises(ProviderError) as error:
            create_controlled_daily_provider(
                config, limits=_limits(), scope=DailyRequestScope(("HPG",), _START, _END),
                monotonic_fn=forbidden, sleep_fn=forbidden, _source_loader=forbidden,
            )
    assert error.value.code == "PROVIDER_NOT_SELECTED"
    assert called == []


@pytest.mark.parametrize("changes", [
    {"access_status": "unverified"}, {"permission_status": "unverified"},
    {"permitted_use_cases": ("research",)}, {"permission_evidence_ref": None},
    {"capabilities_verified": False}, {"supported_instruments": ("STOCK",)},
    {"supported_intervals": ("5m",)}, {"credential_mode": "unknown"},
])
def test_i6_incomplete_authorization_never_loads_source(changes):
    called = []
    with pytest.raises(ProviderError):
        create_controlled_daily_provider(
            _config(**changes), limits=_limits(), scope=DailyRequestScope(("HPG",), _START, _END),
            monotonic_fn=lambda: 0.0, sleep_fn=lambda value: None,
            _source_loader=lambda value: called.append(value),
        )
    assert called == []


def test_i6_real_package_path_is_unsupported_before_any_import_or_source_load(monkeypatch):
    config = _config()

    def forbidden(*args, **kwargs):
        pytest.fail("strict workflow must not initialize the unbounded package source")

    monkeypatch.setattr(adapter_module, "import_module", forbidden)
    monkeypatch.setattr(adapter_module, "_load_source", forbidden)
    with pytest.raises(ProviderError) as error:
        create_controlled_daily_provider(
            config, limits=_limits(), scope=DailyRequestScope(("HPG",), _START, _END),
            monotonic_fn=lambda: 0.0, sleep_fn=lambda value: None,
        )
    assert error.value.code == "PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED"


@pytest.mark.parametrize("provider_id", ["dnse_vn_market_data", "vietcap_vn_market_data"])
def test_i5_each_real_package_route_remains_blocked_without_controlled_transport(monkeypatch, provider_id):
    config = _config()
    authorized = next(provider for provider in config.sources if provider.provider_id == _ID)
    config = replace(
        config,
        sources=tuple(replace(authorized, provider_id=provider_id, provider_name=provider.provider_name)
                      if provider.provider_id == provider_id else provider for provider in config.sources),
        selection_policy=replace(config.selection_policy, selected_provider_id=provider_id),
    )

    def forbidden(*args, **kwargs):
        pytest.fail("strict workflow must reject before package import/source/cache/clock execution")

    monkeypatch.setattr(adapter_module, "import_module", forbidden)
    monkeypatch.setattr(adapter_module, "_load_source", forbidden)
    with pytest.raises(ProviderError) as error:
        create_controlled_daily_provider(
            config, limits=_limits(), scope=DailyRequestScope(("HPG",), _START, _END),
            monotonic_fn=forbidden, sleep_fn=forbidden,
        )
    assert error.value.code == "PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED"


def test_i6_each_dispatch_requires_an_explicit_current_config():
    workflow, _, source, _, loaded = _workflow()
    with pytest.raises(TypeError):
        workflow.fetch_daily(_request())
    assert loaded == source.calls == []


def test_i6_revocation_invalidates_instance_and_old_snapshot_cannot_revive_it():
    workflow, original, source, _, loaded = _workflow()
    revoked = replace(
        original,
        sources=tuple(replace(p, permission_status="unverified") if p.provider_id == _ID else p for p in original.sources),
    )
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=revoked)
    assert error.value.code == "PROVIDER_PERMISSION_UNAPPROVED"
    with pytest.raises(ProviderError) as stale:
        workflow.fetch_daily(_request(), current_config=original)
    assert stale.value.code == "PROVIDER_AUTHORIZATION_STALE"
    assert loaded == source.calls == []
    replacement, new_config, _, _, _ = _workflow(config=_config(permission_evidence_ref="synthetic-only:new-approval"))
    assert replacement.fetch_daily(_request(), current_config=new_config).batch.records


def test_i6_changed_authorized_snapshot_also_requires_replacement():
    workflow, original, source, _, loaded = _workflow()
    changed = _config(permission_evidence_ref="synthetic-only:changed-approval")
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=changed)
    assert error.value.code == "PROVIDER_AUTHORIZATION_STALE"
    with pytest.raises(ProviderError):
        workflow.fetch_daily(_request(), current_config=original)
    assert loaded == source.calls == []


@pytest.mark.parametrize("outcome", [_page(), ProviderUnavailableError(provider_id=_ID)])
def test_i6_empty_and_unavailable_never_select_another_source(outcome):
    source = FakePageSource([outcome])
    workflow, config, _, _, loaded = _workflow(source=source, limits=_limits(max_retries=0))
    if isinstance(outcome, Exception):
        with pytest.raises(ProviderError) as error:
            workflow.fetch_daily(_request(), current_config=config)
        assert error.value.code == "PROVIDER_UNAVAILABLE"
    else:
        assert workflow.fetch_daily(_request(), current_config=config).batch.records == ()
    assert loaded == [_ID]
    assert len(source.calls) == 1


def test_i6_legacy_or_direct_fetch_hook_is_rejected_before_fetch():
    class LegacySentinel:
        provider_id = _ID

        def __init__(self):
            self.calls = []

        def fetch_daily(self, request):
            self.calls.append(request)
            pytest.fail("legacy direct-fetch bypass must not execute")

    legacy = LegacySentinel()
    workflow, config, _, _, _ = _workflow(source=legacy)
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_CONTROLLED_SOURCE_UNSUPPORTED"
    assert legacy.calls == []


def test_i6_unbounded_get_ohlcv_hook_is_rejected_before_fetch():
    class UnboundedSentinel:
        provider_id = _ID

        def get_ohlcv(self, *args, **kwargs):
            pytest.fail("unbounded package-style call must not execute")

    workflow, config, _, _, _ = _workflow(source=UnboundedSentinel())
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_request(), current_config=config)
    assert error.value.code == "PROVIDER_CONTROLLED_SOURCE_UNSUPPORTED"
