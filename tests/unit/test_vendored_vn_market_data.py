"""Offline tests for vendored vn-market-data, B7 transport controls, and ASM pipeline.

Uses mock/fake streaming HTTP transports only. Zero sockets, zero live API calls,
zero external vn-market-data/httpx imports, and zero protected-data access.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from asm_ml.config import load_config
from asm_ml.core.errors import ProviderError
from asm_ml.data.contracts import InstrumentType
from asm_ml.data.providers import (
    DailyMarketRequest,
    DailyRequestScope,
    ProviderStatus,
    RetrievalLimits,
    create_controlled_daily_provider,
    create_vn_market_data_provider,
    inspect_controlled_transport_capabilities,
)
from asm_ml.data.providers.vn_market_data import (
    DNSESource,
    ResponseTooLargeError,
    SourceUnavailable,
    SourceUnreachable,
    TransportCancelledError,
    TransportTimeoutError,
    VietcapSource,
    dnse as vendored_dnse,
    get_capped,
    market_hours,
    request_capped,
)
from asm_ml.data.readiness import (
    CoverageWindow,
    RetrievalChunk,
    RetrievalScopeEvidence,
    assess_offline_data_readiness,
)
from asm_ml.data.validation import (
    SecurityRecordMetadata,
    SecurityValidationPolicy,
    VolumeState,
)


_DAY = date(2026, 12, 1)
_AT = datetime(2026, 12, 1, 10, tzinfo=timezone.utc)
_TS_DEC_1 = int(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc).timestamp())


class FakeStream:
    """Offline streaming HTTP response double tracking exact consumed bytes."""

    def __init__(
        self,
        status_code: int,
        chunks: list[bytes],
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.headers = headers or {}
        self._chunks = chunks
        self.consumed = 0
        self.closed = False

    def __enter__(self) -> FakeStream:
        return self

    def __exit__(self, *exc) -> bool:
        self.closed = True
        return False

    def iter_bytes(self, chunk_size: int = 8192):
        for chunk in self._chunks:
            self.consumed += len(chunk)
            yield chunk


    def read_chunk(self, chunk_size, *, timeout, deadline, monotonic_fn):
        index = getattr(self, "_read_index", 0)
        if index >= len(self._chunks):
            return b""
        self._read_index = index + 1
        chunk = self._chunks[index]
        self.consumed += len(chunk)
        return chunk


class _DeadlineTransport:
    """Nonblocking test transport; not a real operational capability claim."""
    def __init__(self, callback):
        self.callback = callback

    def open_with_deadline(self, method, url, headers, body, timeout, *, deadline, monotonic_fn):
        return self.callback(method, url, headers, body, timeout)


class FakeClock:
    def __init__(self) -> None:
        self.value = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.value

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.value += seconds


def _authorized_config(provider_id: str = "dnse_vn_market_data"):
    config = load_config(Path(__file__).parents[2] / "configs")
    sources = tuple(
        replace(
            source,
            availability_status="available",
            access_status="approved",
            permission_status="approved",
            verification_status="verified",
            capabilities_verified=True,
            supported_instruments=("STOCK", "INDEX"),
            supported_intervals=("1D",),
            permitted_use_cases=("ml_research",),
            permission_evidence_ref="synthetic:permission",
            credential_mode="none",
            required_environment_variables=(),
            credential_configuration_evidence_ref="synthetic:no-credentials",
        )
        if source.provider_id == provider_id
        else source
        for source in config.sources
    )
    return replace(
        config,
        sources=sources,
        selection_policy=replace(config.selection_policy, selected_provider_id=provider_id),
    )


def _limits(**changes) -> RetrievalLimits:
    values = dict(
        request_timeout_seconds=1.0,
        total_duration_seconds=30.0,
        max_response_bytes=4096,
        max_records=500,
        max_pages=100,
        max_requests=100,
        max_retries=2,
        retry_delay_seconds=1.0,
        max_retry_delay_seconds=2.0,
        minimum_interval_seconds=0.0,
    )
    values.update(changes)
    return RetrievalLimits(**values)


# ── 1. Vendored HTTP streaming cap, timeout, and cancellation ─────────────────

def test_vendored_http_streams_within_cap_and_aborts_hostile_body_early():
    ok = FakeStream(200, [b"abc", b"def"])
    assert get_capped("https://example.test", max_bytes=100, transport=lambda *a: ok) == (200, b"abcdef")
    assert ok.closed

    hostile = FakeStream(200, [b"x" * 1024] * 10_000)
    with pytest.raises(ResponseTooLargeError):
        get_capped("https://example.test", max_bytes=4096, transport=lambda *a: hostile)
    assert hostile.consumed < 16 * 1024
    assert hostile.closed


def test_vendored_http_does_not_read_non_200_body_and_extracts_retry_after():
    err = FakeStream(429, [b"large error body" * 500], headers={"Retry-After": "1.5"})
    res = request_capped("GET", "https://example.test", transport=lambda *a: err)
    assert res.status_code == 429
    assert res.body == b""
    assert res.response_bytes == 0
    assert res.retry_after_seconds == 1.5
    assert err.consumed == 0


def test_vendored_http_cooperative_cancellation_before_and_during_stream():
    dispatched = []

    def never_called(*args):
        dispatched.append(args)
        pytest.fail("cancelled request must not be dispatched")

    with pytest.raises(TransportCancelledError):
        request_capped(
            "GET", "https://example.test", transport=never_called, is_cancelled=lambda: True
        )
    assert dispatched == []

    stream = FakeStream(200, [b"chunk1", b"chunk2", b"chunk3"])
    def cancel_after_first_chunk() -> bool:
        return stream.consumed >= len(b"chunk1")

    with pytest.raises(TransportCancelledError):
        request_capped("GET", "https://example.test", transport=lambda *a: stream,
                       is_cancelled=cancel_after_first_chunk)
    assert stream.consumed == len(b"chunk1")
    assert stream.closed


def test_vendored_http_maps_timeout_to_transport_timeout_error():
    def slow_transport(*args):
        raise TimeoutError("timed out")

    with pytest.raises(TransportTimeoutError):
        request_capped("GET", "https://example.test", timeout=0.5, transport=slow_transport)


# ── 2. Vendored DNSE, Vietcap, and market_hours upstream compatibility ────────

@pytest.mark.parametrize("bad", ["1720000000", None, {}, 1e30, -1e30, float("nan"), True])
def test_vendored_dnse_bar_date_rejects_invalid_timestamps_and_uses_vietnam_tz(bad):
    assert vendored_dnse._bar_date(bad) is None
    assert vendored_dnse._bar_date(1782689400) == "2026-06-29"


def test_vendored_dnse_preserves_native_stock_prices_and_invalid_bar_evidence():
    payload = json.dumps({
        "t": [1782689400, "nope", 1782775800],
        "o": [25.0, 1.0, 26.0],
        "h": [26.0, 1.0, 27.0],
        "l": [24.5, 1.0, 25.5],
        "c": [25.5, 1.0, 26.5],
        "v": [1000, 1, 2000],
    }).encode()
    src = DNSESource(transport=lambda *a: FakeStream(200, [payload]))
    stock_rows = src.get_ohlcv("HPG", "2026-06-01", "2026-06-30", is_index=False)
    assert [r["date"] for r in stock_rows] == ["2026-06-29", None, "2026-06-30"]
    assert "INVALID_OR_MISSING_TIMESTAMP" in stock_rows[1]["_raw_evidence"]["parse_issues"]
    assert stock_rows[0]["close"] == Decimal("25.5")

    idx_rows = src.get_ohlcv("VNINDEX", "2026-06-01", "2026-06-30", is_index=True)
    assert idx_rows[0]["close"] == 25.5

    err_src = DNSESource(transport=lambda *a: FakeStream(503, []))
    with pytest.raises(SourceUnavailable):
        err_src.get_ohlcv("HPG", "2026-06-01", "2026-06-30")


def test_vendored_vietcap_keeps_native_values_outside_window_and_wire_mapping_evidence():
    seen_bodies = []

    def transport(method, url, headers, body, timeout):
        sent = json.loads(body.decode("utf-8"))
        seen_bodies.append((method, url, sent, timeout))
        ts0 = str(int(datetime(2026, 9, 30, tzinfo=timezone.utc).timestamp()))
        ts1 = str(int(datetime(2026, 10, 1, tzinfo=timezone.utc).timestamp()))
        payload = json.dumps([{
            "symbol": sent["symbols"][0],
            "t": [ts0, ts1],
            "o": [61000, 62700.5],
            "h": [61500, 63200],
            "l": [60900, 62100],
            "c": [61200, 62100],
            "v": [100, 3199600],
        }]).encode()
        return FakeStream(200, [payload])

    src = VietcapSource(transport=transport)
    rows = src.get_ohlcv("HPG", "2026-10-01", "2026-10-02")
    assert [row["date"] for row in rows] == ["2026-09-30", "2026-10-01"]
    assert rows[1]["open"] == Decimal("62700.5") and rows[1]["volume"] == 3199600
    assert "SOURCE_DATE_OUTSIDE_REQUEST" in rows[0]["_raw_evidence"]["parse_issues"]
    assert seen_bodies[0][2]["symbols"] == ["HPG"]
    assert seen_bodies[0][2]["timeFrame"] == "ONE_DAY"

    src.get_ohlcv("HNXUPCOMINDEX", "2026-10-01", "2026-10-02", is_index=True)
    assert seen_bodies[1][2]["symbols"] == ["HNXUpcomIndex"]

    with pytest.raises(SourceUnreachable):
        VietcapSource(transport=lambda *a: FakeStream(503, [])).get_ohlcv("HPG", "2026-10-01", "2026-10-02")
    with pytest.raises(SourceUnavailable):
        VietcapSource(transport=lambda *a: FakeStream(429, [])).get_ohlcv("HPG", "2026-10-01", "2026-10-02")


def test_vendored_market_hours_reference_utility():
    assert market_hours.calendar_covers(date(2026, 12, 1)) is True
    assert market_hours.is_trading_day(date(2026, 1, 1)) is False
    assert market_hours.is_trading_day(date(2026, 12, 5)) is False  # Saturday
    assert market_hours.is_trading_day(date(2026, 12, 1)) is True
    assert market_hours.sessions_between(date(2026, 11, 27), date(2026, 12, 1)) == 2


# ── 3. B7 Controlled Transport Controls via Vendored Sources ──────────────────

def test_b7_vendored_controlled_pagination_timeout_and_page_limit():
    config = _authorized_config("dnse_vn_market_data")
    calls = []

    def transport(method, url, headers, body, timeout):
        qs = parse_qs(urlsplit(url).query)
        frm = int(qs["from"][0])
        calls.append((method, url, timeout, frm))
        day = datetime.fromtimestamp(frm, tz=timezone.utc).date()
        ts = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp())
        payload = json.dumps({
            "t": [ts], "o": [25.0], "h": [26.0], "l": [24.0], "c": [25.5], "v": [100],
        }).encode()
        return FakeStream(200, [payload])

    clock = FakeClock()
    start, end = date(2026, 11, 25), date(2026, 11, 29)  # 5 days -> 3 pages at window=2
    workflow = create_controlled_daily_provider(
        config,
        limits=_limits(request_timeout_seconds=0.75, max_pages=3),
        scope=DailyRequestScope(("HPG",), start, end),
        monotonic_fn=clock.now,
        sleep_fn=clock.sleep,
        http_transport=_DeadlineTransport(transport),
        page_window_days=2,
        now_fn=lambda: _AT,
    )
    res = workflow.fetch_daily(DailyMarketRequest(("HPG",), start, end, 10), current_config=config)
    assert res.pages == res.requests == 3
    assert len(res.batch.records) == 3
    assert all(call[2] == 0.75 for call in calls)
    assert res.completed_symbols == ("HPG",)

    # Tighter max_pages=2 must block page 3 before dispatching request 3.
    calls.clear()
    capped = create_controlled_daily_provider(
        config,
        limits=_limits(max_pages=2),
        scope=DailyRequestScope(("HPG",), start, end),
        monotonic_fn=clock.now,
        sleep_fn=clock.sleep,
        http_transport=_DeadlineTransport(transport),
        page_window_days=2,
        now_fn=lambda: _AT,
    )
    with pytest.raises(ProviderError) as err:
        capped.fetch_daily(DailyMarketRequest(("HPG",), start, end, 10), current_config=config)
    assert err.value.code == "PROVIDER_PAGE_LIMIT_EXCEEDED"
    assert len(calls) == 2


def test_b7_vendored_controlled_byte_cap_retry_and_cancellation():
    config = _authorized_config("vietcap_vn_market_data")
    clock = FakeClock()

    # 1. Streaming byte cap aborts without retrying.
    hostile = FakeStream(200, [b"x" * 64] * 100)
    calls = 0

    def oversized_transport(*args):
        nonlocal calls
        calls += 1
        return hostile

    workflow = create_controlled_daily_provider(
        config,
        limits=_limits(max_response_bytes=128, max_retries=2),
        scope=DailyRequestScope(("HPG",), _DAY, _DAY),
        monotonic_fn=clock.now,
        sleep_fn=clock.sleep,
        http_transport=_DeadlineTransport(oversized_transport),
        now_fn=lambda: _AT,
    )
    with pytest.raises(ProviderError) as err:
        workflow.fetch_daily(DailyMarketRequest(("HPG",), _DAY, _DAY, 10), current_config=config)
    assert err.value.code == "PROVIDER_RESPONSE_TOO_LARGE"
    assert calls == 1
    assert hostile.consumed <= 256

    # 2. HTTP 429 Retry-After honored within budget, succeeds on attempt 2.
    payload = json.dumps([{
        "symbol": "HPG", "t": [str(_TS_DEC_1)],
        "o": [25000], "h": [26000], "l": [24000], "c": [25500], "v": [100],
    }]).encode()
    responses = iter([
        FakeStream(429, [], headers={"Retry-After": "1"}),
        FakeStream(200, [payload]),
    ])
    retry_wf = create_controlled_daily_provider(
        config,
        limits=_limits(max_retries=1, max_retry_delay_seconds=2.0),
        scope=DailyRequestScope(("HPG",), _DAY, _DAY),
        monotonic_fn=clock.now,
        sleep_fn=clock.sleep,
        http_transport=_DeadlineTransport(lambda *a: next(responses)),
        now_fn=lambda: _AT,
    )
    result = retry_wf.fetch_daily(DailyMarketRequest(("HPG",), _DAY, _DAY, 10), current_config=config)
    assert result.requests == 2
    assert clock.sleeps == [1.0]
    assert result.batch.records[0].fields["close"] == Decimal("25500.0")

    # 3. Cooperative cancellation aborts before dispatch without retrying.
    cancel_wf = create_controlled_daily_provider(
        config,
        limits=_limits(max_retries=2),
        scope=DailyRequestScope(("HPG",), _DAY, _DAY),
        monotonic_fn=clock.now,
        sleep_fn=clock.sleep,
        http_transport=_DeadlineTransport(lambda *a: pytest.fail("cancelled request must not reach transport")),
        is_cancelled=lambda: True,
        now_fn=lambda: _AT,
    )
    with pytest.raises(ProviderError) as cancelled:
        cancel_wf.fetch_daily(DailyMarketRequest(("HPG",), _DAY, _DAY, 10), current_config=config)
    assert cancelled.value.code == "PROVIDER_CANCELLED"

    # 4. Capability report distinguishes explicit vendored transport vs missing transport.
    cap = inspect_controlled_transport_capabilities(config, has_explicit_transport=True, deadline_supported=True)
    assert cap.supported is True
    assert cap.cancellation_supported is True
    assert cap.code == "VENDORED_CONTROLLED_TRANSPORT_AVAILABLE"
    assert cap.missing_capabilities == ("real_transport_deadline_verification",)
    assert not inspect_controlled_transport_capabilities(config, has_explicit_transport=True).supported
    assert cap.real_readiness_eligible is False


# ── 4. Full 16-instrument Daily pipeline integration (10 stocks + 6 indices) ──

@pytest.mark.parametrize("provider_id", ["dnse_vn_market_data", "vietcap_vn_market_data"])
def test_vendored_16_instrument_daily_pipeline_integrates_with_readiness_assessment(provider_id):
    config = _authorized_config(provider_id)
    symbols = config.universe.all_tickers
    assert len(config.universe.stock_tickers) == 10
    assert len(config.universe.market_indices) == 6

    def mock_http(method, url, headers, body, timeout):
        if provider_id == "dnse_vn_market_data":
            is_idx = "/index" in url
            px = 1200.0 if is_idx else 25.0
            payload = json.dumps({
                "t": [_TS_DEC_1], "o": [px], "h": [px + 1], "l": [px - 1], "c": [px + 0.5], "v": [1000],
            }).encode()
        else:
            sent = json.loads(body.decode("utf-8"))
            sym = sent["symbols"][0]
            px = 1200.0 if sym in ("VNINDEX", "VN30", "VN100", "HNXIndex", "HNX30", "HNXUpcomIndex") else 25000.0
            payload = json.dumps([{
                "symbol": sym, "t": [str(_TS_DEC_1)],
                "o": [px], "h": [px + 100], "l": [px - 100], "c": [px + 50], "v": [1000],
            }]).encode()
        return FakeStream(200, [payload])

    clock = FakeClock()
    workflow = create_controlled_daily_provider(
        config,
        limits=_limits(),
        scope=DailyRequestScope(symbols, _DAY, _DAY),
        monotonic_fn=clock.now,
        sleep_fn=clock.sleep,
        http_transport=_DeadlineTransport(mock_http),
        now_fn=lambda: _AT - timedelta(minutes=5),
    )
    fetched = workflow.fetch_daily(DailyMarketRequest(symbols, _DAY, _DAY, 16), current_config=config)
    assert fetched.completed_symbols == symbols
    assert len(fetched.batch.records) == 16
    assert all(r.provenance.available_at is None for r in fetched.batch.records)
    assert all(r.fields["exchange"] is None and r.fields["currency"] is None for r in fetched.batch.records)

    # Enrich with synthetic metadata to verify full pipeline composition into readiness assessment.
    metadata = []
    for raw in fetched.batch.records:
        sym = raw.fields["ticker"]
        is_stock = sym in config.universe.stock_tickers
        metadata.append(SecurityRecordMetadata(
            symbol=sym,
            source_symbol=sym,
            instrument_type=InstrumentType.STOCK if is_stock else InstrumentType.INDEX,
            provider_id=provider_id,
            service_id="synthetic-vendored-service",
            exchange="SYNTH_VENUE",
            exchange_evidence="synthetic:exchange",
            mapping_version="synthetic-m1",
            mapping_evidence="synthetic:mapping",
            normalization_version="synthetic-n1",
            currency="VND" if is_stock else None,
            price_unit="VND" if is_stock else "index_points",
            price_scale=Decimal("1"),
            volume_unit="synthetic:shares-or-points",
            unit_evidence="synthetic:units",
            adjustment_policy="unadjusted",
            adjustment_version="synthetic-a1",
            adjustment_evidence="synthetic:adjustment",
            ohlc_adjustment_bases=("unadjusted",) * 4,
            corporate_action_evidence="synthetic:actions",
            vintage_id="synthetic-v1",
            vintage_evidence="synthetic:vintage",
            finalized_at=_AT - timedelta(minutes=15),
            finality_evidence="synthetic:finality",
            facts_verified=True,
            interval="1d",
            source_resolution="1D",
            resolution_evidence="synthetic:daily-resolution",
            volume_state=VolumeState.OBSERVED,
            volume_evidence="synthetic:observed-volume",
        ))

    policy = SecurityValidationPolicy(
        universe=config.universe,
        allowed_provider_ids=frozenset({provider_id}),
        expected_sessions={sym: (_DAY,) for sym in symbols},
        calendar_evidence={sym: "synthetic:calendar" for sym in symbols},
        calendar_verified={sym: True for sym in symbols},
        as_of=_AT,
        as_of_market_date=_DAY,
        market_timezone="Asia/Ho_Chi_Minh",
        timezone_resolver=lambda name: timezone(timedelta(hours=7), name),
        latest_completed_sessions={sym: _DAY for sym in symbols},
        completed_session_grace=0,
        freshness_rule_evidence="synthetic:freshness",
        finality_rule_evidence="synthetic:finality",
    )
    start_5y = date(2021, 12, 1)
    window = CoverageWindow(start_5y, _DAY, _AT, "WINDOW-P1", "synthetic:window", True, None)
    chunk = RetrievalChunk(start_5y, _DAY, 1, 1, True, False, False, False, "synthetic:chunk")
    retrieval = {
        sym: RetrievalScopeEvidence(
            start_5y, _DAY, (chunk,), "synthetic:query", "synthetic:completeness",
            "synthetic-cal", "synthetic-cal-v1", start_5y, _DAY, (),
        )
        for sym in symbols
    }

    # Note: fetched raw records intentionally have available_at=None, so strict assessment
    # blocks temporal availability (AVAILABILITY_UNKNOWN) and preserves NOT_READY.
    assessment = assess_offline_data_readiness(
        fetched.batch.records,
        metadata=metadata,
        policy=policy,
        provider_status=fetched.batch.status,
        assessment_as_of=_AT,
        window=window,
        retrieval=retrieval,
        exceptions=(),
        config=load_config(Path(__file__).parents[2] / "configs"),
    )
    assert assessment["universe_summary"]["fixed_universe_valid"] is True
    assert assessment["universe_summary"]["total_instrument_count"] == 16
    assert "validation.AVAILABILITY_UNKNOWN" in assessment["evidence_package"]["missing_evidence"]
    assert assessment["real_readiness_eligible"] is False
    assert assessment["data_readiness"] == "NOT_READY"
    assert assessment["phase_1"] == "PARTIAL"
    assert assessment["phase_2"] == "NO"
    assert assessment["selected_provider_id"] is None
