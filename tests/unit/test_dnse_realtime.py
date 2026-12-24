"""Unit and mock integration tests for DNSE real-time ingestion (WS + HTTP polling).

Covers all 14 required test scenarios without live network access and without
writing inside the repository (uses pytest tmp_path and injected mocks).
"""

from __future__ import annotations

import csv
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import hmac
import json
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlsplit

import pytest

from asm_ml.core.errors import ContractError, ProviderError
from asm_ml.data.ingestion import DNSEMarketStore, IngestedOHLCVRecord, TrackedDNSEHttpClient
from asm_ml.data.providers.dnse_auth import DNSECredentials
from asm_ml.data.realtime import (
    DNSEPollingConfig,
    DNSERealtimeManager,
    DNSERealtimeStore,
    DNSEStreamConfig,
    MarketSessionState,
    REALTIME_CSV_COLUMNS,
    RealtimeDataType,
    RealtimeMarketEvent,
    build_ws_auth_payload,
    classify_market_state,
    normalize_rest_intraday_ohlcv,
    normalize_ws_message,
)


_CREDS = DNSECredentials("rt-unit-key", "rt-unit-secret")
_ICT = timezone(timedelta(hours=7))
_TRADING_NOW = datetime(2026, 12, 4, 10, 15, 0, tzinfo=_ICT).astimezone(timezone.utc)
_CLOSED_NOW = datetime(2026, 12, 5, 12, 0, 0, tzinfo=_ICT).astimezone(timezone.utc)


class _FakeWebSocket:
    """In-memory sync context manager mocking a DNSE WebSocket session."""

    def __init__(self, incoming: list[object], *, on_send=None) -> None:
        self._incoming = list(incoming)
        self._on_send = on_send
        self.sent: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def send(self, payload: str) -> None:
        parsed = json.loads(payload)
        self.sent.append(parsed)
        if self._on_send is not None:
            self._on_send(parsed)

    def recv(self, timeout: float | None = None) -> str:
        if not self._incoming:
            raise TimeoutError("idle")
        item = self._incoming.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, str) else json.dumps(item)


def _intraday_payload(timestamps: tuple[int, ...], close_val: float = 20.5) -> bytes:
    n = len(timestamps)
    return json.dumps({
        "t": list(timestamps),
        "o": [20.0] * n,
        "h": [21.0] * n,
        "l": [19.8] * n,
        "c": [close_val] * n,
        "v": [50_000] * n,
        "nextTime": 0,
    }).encode("utf-8")


# 1. Authentication (WS HMAC-SHA256 + failure abort + no secret leak)
def test_1_ws_authentication_signature_and_auth_failure(tmp_path: Path):
    payload = build_ws_auth_payload(_CREDS, timestamp_sec=1796447500, nonce="1796447500123456")
    expected_msg = b"rt-unit-key:1796447500:1796447500123456"
    expected_sig = hmac.new(b"rt-unit-secret", expected_msg, hashlib.sha256).hexdigest()
    assert payload["action"] == "auth"
    assert payload["signature"] == expected_sig
    assert "rt-unit-secret" not in json.dumps(payload)

    ws = _FakeWebSocket([
        {"action": "welcome", "session_id": "s1", "timestamp": 1796447500},
        {"action": "error", "code": "INVALID_SIGNATURE"},
    ])
    store = DNSERealtimeStore(tmp_path / "rt_auth_fail")
    manager = DNSERealtimeManager(
        store=store,
        credentials=_CREDS,
        ws_connector=lambda _url, _timeout: ws,
        now_fn=lambda: _TRADING_NOW,
    )
    with pytest.raises(ProviderError) as exc:
        manager.run_stream(DNSEStreamConfig(symbols=("HPG",), max_reconnects=3, recv_timeout_seconds=0.1))
    assert exc.value.code == "DNSE_WS_AUTH_FAILED"


# 2 & 4. WebSocket connection, subscription, ping/pong, and multi-channel normalization
def test_2_and_4_ws_connection_subscription_heartbeat_and_event_types(tmp_path: Path):
    stop_event = threading.Event()
    ts_ms = int(_TRADING_NOW.timestamp() * 1000)

    frames = [
        {"action": "welcome", "session_id": "s_ok", "timestamp": int(_TRADING_NOW.timestamp())},
        {"action": "auth_success", "rate_limit": {"messages_per_second": 100, "subscriptions_max": 100}},
        {"action": "ping", "timestamp": ts_ms},
        {"action": "subscribed", "channel": "tick.G1.msgpack", "status": "active", "symbols": ["HPG"]},
        {"action": "subscribed", "channel": "top_price.G1.msgpack", "status": "active", "symbols": ["HPG"]},
        {"action": "subscribed", "channel": "stock_info.G1.msgpack", "status": "active", "symbols": ["HPG"]},
        {
            "channel": "tick.G1.json",
            "data": {"symbol": "HPG", "matchPrice": 20.4, "matchQtty": 1500, "totalVolumeTraded": 900000, "timestamp": ts_ms},
        },
        {
            "channel": "top_price.G1.json",
            "data": {
                "symbol": "HPG",
                "bid": [{"price": 20.35, "qtty": 12000}],
                "offer": [{"price": 20.45, "qtty": 8000}],
                "timestamp": ts_ms,
            },
        },
        {
            "channel": "stock_info.G1.json",
            "data": {
                "symbol": "HPG",
                "matchPrice": 20.4,
                "openPrice": 20.1,
                "highestPrice": 20.6,
                "lowestPrice": 20.0,
                "totalVolumeTraded": 900000,
                "changedValue": 0.3,
                "changedRatio": 1.49,
                "timestamp": ts_ms,
            },
        },
    ]
    ws = _FakeWebSocket(frames)
    store = DNSERealtimeStore(tmp_path / "rt_ws")
    manager = DNSERealtimeManager(
        store=store,
        credentials=_CREDS,
        ws_connector=lambda _u, _t: ws,
        now_fn=lambda: _TRADING_NOW,
    )
    cfg = DNSEStreamConfig(
        symbols=("HPG",),
        channels=("tick", "top_price", "stock_info"),
        recv_timeout_seconds=0.05,
        duration_seconds=0.15,
    )
    report = manager.run_stream(cfg, stop_event=stop_event)
    assert report.connection_method == "websocket_streaming"
    assert report.total_records_received == 3
    assert report.total_records_inserted == 3
    assert any(msg.get("action") == "pong" for msg in ws.sent)
    assert any(msg.get("action") == "subscribe" for msg in ws.sent)
    assert any(msg.get("action") == "unsubscribe" for msg in ws.sent)

    latest = {ev.data_type: ev for ev in store.get_latest_state("HPG")}
    assert latest[RealtimeDataType.TICK].last_price == Decimal("20.4")
    assert latest[RealtimeDataType.TICK].matched_volume == Decimal("1500")
    assert latest[RealtimeDataType.TICK].bid_price is None  # never invented
    assert latest[RealtimeDataType.ORDER_BOOK].bid_price == Decimal("20.35")
    assert latest[RealtimeDataType.ORDER_BOOK].ask_price == Decimal("20.45")
    assert latest[RealtimeDataType.MARKET_QUOTE].change == Decimal("0.3")


# 3 & 8. HTTP polling + unchanged/duplicate detection
def test_3_and_8_http_polling_and_duplicate_deduplication(tmp_path: Path):
    bar1 = int(datetime(2026, 12, 4, 9, 15, tzinfo=_ICT).timestamp())
    bar2 = int(datetime(2026, 12, 4, 9, 16, tzinfo=_ICT).timestamp())
    responses = [
        (200, {}, _intraday_payload((bar1, bar2))),
        (200, {}, _intraday_payload((bar1, bar2))),  # unchanged on cycle 2
    ]

    def transport(url, headers, timeout, max_bytes):
        q = parse_qs(urlsplit(url).query)
        assert q["resolution"] == ["1"]
        return responses.pop(0)

    store = DNSERealtimeStore(tmp_path / "rt_poll")
    client = TrackedDNSEHttpClient(
        _CREDS, transport=transport, local_minimum_interval_seconds=0, now_fn=lambda: _TRADING_NOW
    )
    manager = DNSERealtimeManager(
        store=store, http_client=client, now_fn=lambda: _TRADING_NOW, sleep_fn=lambda _s: None
    )
    report = manager.run_polling(
        DNSEPollingConfig(symbols=("HPG",), resolution="1", interval_seconds=1.0, max_cycles=2)
    )
    assert report.requests_succeeded == 2
    assert report.requests_failed == 0
    assert report.total_records_inserted == 2
    assert report.total_records_duplicate == 2  # 2 unchanged bars skipped on cycle 2
    assert len(store.load_events("HPG")) == 2
    assert report.avg_transport_latency_ms is not None


# 5. WebSocket automatic reconnection with fresh nonce & subscription recovery
def test_5_ws_reconnection_backoff_fresh_nonce_and_resubscribe(tmp_path: Path):
    ts_ms = int(_TRADING_NOW.timestamp() * 1000)
    sessions = [
        _FakeWebSocket([
            {"action": "welcome", "session_id": "s1", "timestamp": int(_TRADING_NOW.timestamp())},
            {"action": "auth_success"},
            {"action": "subscribed", "channel": "tick.G1.msgpack", "status": "active", "symbols": ["VCB"]},
            {"action": "connection_expired"},
        ]),
        _FakeWebSocket([
            {"action": "welcome", "session_id": "s2", "timestamp": int(_TRADING_NOW.timestamp())},
            {"action": "auth_success"},
            {"action": "subscribed", "channel": "tick.G1.msgpack", "status": "active", "symbols": ["VCB"]},
            {"channel": "tick.G1.json", "data": {"symbol": "VCB", "matchPrice": 91.5, "matchQtty": 200, "timestamp": ts_ms}},
        ]),
    ]
    opened: list[_FakeWebSocket] = []
    sleeps: list[float] = []

    def connector(_url, _timeout):
        ws = sessions.pop(0)
        opened.append(ws)
        return ws

    def fake_sleep(delay: float):
        sleeps.append(delay)

    store = DNSERealtimeStore(tmp_path / "rt_reconn")
    manager = DNSERealtimeManager(
        store=store,
        credentials=_CREDS,
        ws_connector=connector,
        now_fn=lambda: _TRADING_NOW,
        sleep_fn=fake_sleep,
    )
    report = manager.run_stream(
        DNSEStreamConfig(
            symbols=("VCB",),
            channels=("tick",),
            max_reconnects=2,
            base_backoff_seconds=0.5,
            recv_timeout_seconds=0.05,
            duration_seconds=0.3,
        )
    )
    assert len(opened) == 2
    assert report.reconnect_count == 1
    assert sleeps == [0.5]
    nonce1 = next(m["nonce"] for m in opened[0].sent if m.get("action") == "auth")
    nonce2 = next(m["nonce"] for m in opened[1].sent if m.get("action") == "auth")
    assert nonce1 != nonce2
    assert any(m.get("action") == "subscribe" for m in opened[1].sent)
    assert report.total_records_inserted == 1


# 6 & 7. Timeout & Rate limit handling
def test_6_and_7_timeout_and_rate_limit_handling(tmp_path: Path):
    with pytest.raises(ContractError) as interval_err:
        DNSEPollingConfig(symbols=("HPG",), interval_seconds=0.2)
    assert interval_err.value.code == "INVALID_POLL_INTERVAL"

    def transport(url, headers, timeout, max_bytes):
        sym = parse_qs(urlsplit(url).query)["symbol"][0]
        if sym == "BID":
            return 429, {"Retry-After": "0"}, b"{}"
        raise TimeoutError("request timed out")

    store = DNSERealtimeStore(tmp_path / "rt_rl")
    client = TrackedDNSEHttpClient(
        _CREDS,
        transport=transport,
        max_retries=0,
        local_minimum_interval_seconds=0,
        now_fn=lambda: _TRADING_NOW,
    )
    manager = DNSERealtimeManager(
        store=store, http_client=client, now_fn=lambda: _TRADING_NOW, sleep_fn=lambda _s: None
    )
    report = manager.run_polling(
        DNSEPollingConfig(symbols=("BID", "CTG"), interval_seconds=1.0, max_cycles=1)
    )
    assert report.rate_limit_errors == 1
    assert report.requests_failed == 2
    assert report.symbols[0].error_code == "DNSE_RATE_LIMITED"
    assert report.symbols[1].error_code == "PROVIDER_TIMEOUT"


# 9. Timestamp normalization (seconds, milliseconds, ISO -> UTC + ICT trading_date)
def test_9_timestamp_normalization_across_units():
    # 2026-12-04 02:15:00 UTC == 2026-12-04 09:15:00 +07:00
    sec = int(datetime(2026, 12, 4, 2, 15, tzinfo=timezone.utc).timestamp())
    ms = sec * 1000
    ev = normalize_ws_message(
        {"channel": "tick.G1.json", "data": {"symbol": "GAS", "matchPrice": 70.0, "matchQtty": 100, "timestamp": ms}},
        received_at=datetime(2026, 12, 4, 2, 15, 1, tzinfo=timezone.utc),
    )
    assert ev is not None
    assert ev.event_timestamp == datetime(2026, 12, 4, 2, 15, tzinfo=timezone.utc)
    assert ev.trading_date == date(2026, 12, 4)
    assert ev.latency_ms == pytest.approx(1000.0)

    # Late UTC previous day (2026-12-03 17:30 UTC == 2026-12-04 00:30 ICT)
    late_utc = int(datetime(2026, 12, 3, 17, 30, tzinfo=timezone.utc).timestamp())
    rest_events, invalid = normalize_rest_intraday_ohlcv(
        {"t": [late_utc], "o": [10], "h": [11], "l": [9], "c": [10.5], "v": [100]},
        symbol="GAS",
        resolution="1",
        received_at=_TRADING_NOW,
        endpoint="https://openapi.dnse.com.vn/price/ohlc",
    )
    assert invalid == 0
    assert rest_events[0].trading_date == date(2026, 12, 4)


# 10. Storage persistence across restarts & CSV export + Test Firewall guard
def test_10_storage_persistence_across_restart_and_firewall_guard(tmp_path: Path):
    with pytest.raises(ContractError) as fw_err:
        DNSERealtimeStore(tmp_path / "data" / "processed")
    assert fw_err.value.code == "TEST_FIREWALL_VIOLATION"

    rt_dir = tmp_path / "rt_persist"
    store1 = DNSERealtimeStore(rt_dir)
    ev = RealtimeMarketEvent(
        event_id="dnse:ws:tick:MBB:1",
        symbol="MBB",
        data_type=RealtimeDataType.TICK,
        event_timestamp=_TRADING_NOW,
        trading_date=date(2026, 12, 4),
        received_at=_TRADING_NOW,
        source="dnse",
        channel_or_endpoint="tick.G1.json",
        market_state=MarketSessionState.CONTINUOUS_TRADING,
        last_price=Decimal("24.5"),
        matched_volume=Decimal("500"),
    )
    assert store1.insert_events((ev,)).inserted_count == 1
    assert store1.insert_events((ev,)).duplicate_count == 1
    latest_csv, events_csv = store1.export_csv_files()

    # Re-open store from disk simulating process restart
    store2 = DNSERealtimeStore(rt_dir)
    restored = store2.get_latest_state("MBB")
    assert len(restored) == 1
    assert restored[0].last_price == Decimal("24.5")
    with latest_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == REALTIME_CSV_COLUMNS
        assert len(list(reader)) == 1
    assert events_csv.exists()


# 11. Market state classification & closed-market handling
def test_11_market_states_and_closed_market_poller_behavior(tmp_path: Path):
    assert classify_market_state(datetime(2026, 12, 4, 8, 50, tzinfo=_ICT)) is MarketSessionState.PRE_MARKET
    assert classify_market_state(datetime(2026, 12, 4, 10, 0, tzinfo=_ICT)) is MarketSessionState.CONTINUOUS_TRADING
    assert classify_market_state(datetime(2026, 12, 4, 12, 0, tzinfo=_ICT)) is MarketSessionState.LUNCH_BREAK
    assert classify_market_state(datetime(2026, 12, 4, 14, 0, tzinfo=_ICT)) is MarketSessionState.AFTERNOON_TRADING
    assert classify_market_state(datetime(2026, 12, 4, 15, 30, tzinfo=_ICT)) is MarketSessionState.MARKET_CLOSED
    assert classify_market_state(datetime(2026, 12, 5, 10, 0, tzinfo=_ICT)) is MarketSessionState.MARKET_CLOSED
    assert classify_market_state(datetime(2026, 9, 2, 10, 0, tzinfo=_ICT)) is MarketSessionState.TRADING_HOLIDAY
    assert classify_market_state(datetime(2026, 12, 4, 10, 0, tzinfo=_ICT), symbol_status="HALT") is MarketSessionState.TRADING_HALT

    calls = 0

    def transport(url, headers, timeout, max_bytes):
        nonlocal calls
        calls += 1
        bar = int(datetime(2026, 12, 4, 14, 45, tzinfo=_ICT).timestamp())
        return 200, {}, _intraday_payload((bar,))

    store = DNSERealtimeStore(tmp_path / "rt_closed")
    client = TrackedDNSEHttpClient(
        _CREDS, transport=transport, local_minimum_interval_seconds=0, now_fn=lambda: _CLOSED_NOW
    )
    manager = DNSERealtimeManager(
        store=store, http_client=client, now_fn=lambda: _CLOSED_NOW, sleep_fn=lambda _s: None
    )
    # Two cycles while market is closed: cycle 1 captures last completed session, cycle 2 skips redundant fetch
    report = manager.run_polling(
        DNSEPollingConfig(symbols=("VIC",), interval_seconds=1.0, max_cycles=2, fetch_latest_session_when_closed=True)
    )
    assert report.market_state is MarketSessionState.MARKET_CLOSED
    assert calls == 1
    assert "MARKET_CLOSED" in report.symbols[0].status


# 12. Graceful shutdown
def test_12_graceful_shutdown_poller_stops_immediately(tmp_path: Path):
    stop_event = threading.Event()
    calls = 0

    def transport(url, headers, timeout, max_bytes):
        nonlocal calls
        calls += 1
        stop_event.set()
        bar = int(datetime(2026, 12, 4, 9, 30, tzinfo=_ICT).timestamp())
        return 200, {}, _intraday_payload((bar,))

    store = DNSERealtimeStore(tmp_path / "rt_stop")
    client = TrackedDNSEHttpClient(
        _CREDS, transport=transport, local_minimum_interval_seconds=0, now_fn=lambda: _TRADING_NOW
    )
    manager = DNSERealtimeManager(store=store, http_client=client, now_fn=lambda: _TRADING_NOW)
    report = manager.run_polling(
        DNSEPollingConfig(symbols=("TCB",), interval_seconds=30.0, max_cycles=10),
        stop_event=stop_event,
    )
    assert calls == 1
    assert report.total_records_inserted == 1


# 13. No mock/synthetic data accepted in live real-time contracts
def test_13_no_mock_or_synthetic_data_accepted():
    with pytest.raises(ContractError) as err1:
        RealtimeMarketEvent(
            event_id="dnse:ws:tick:HPG:1",
            symbol="HPG",
            data_type=RealtimeDataType.TICK,
            event_timestamp=_TRADING_NOW,
            trading_date=date(2026, 12, 4),
            received_at=_TRADING_NOW,
            source="mock",
            channel_or_endpoint="tick.G1.json",
            market_state=MarketSessionState.CONTINUOUS_TRADING,
            last_price=Decimal("20.0"),
        )
    assert err1.value.code == "UNAPPROVED_DATA_SOURCE"

    with pytest.raises(ContractError) as err2:
        RealtimeMarketEvent(
            event_id="synthetic:tick:HPG:1",
            symbol="HPG",
            data_type=RealtimeDataType.TICK,
            event_timestamp=_TRADING_NOW,
            trading_date=date(2026, 12, 4),
            received_at=_TRADING_NOW,
            source="dnse",
            channel_or_endpoint="tick.G1.json",
            market_state=MarketSessionState.CONTINUOUS_TRADING,
            last_price=Decimal("20.0"),
        )
    assert err2.value.code == "SYNTHETIC_DATA_FORBIDDEN"


# 14. Historical 5-year OHLCV store remains completely untouched and isolated
def test_14_historical_five_year_store_isolated_and_unmodified(tmp_path: Path):
    hist_dir = tmp_path / "dnse"
    hist_store = DNSEMarketStore(hist_dir)
    hist_record = IngestedOHLCVRecord(
        symbol="HPG",
        trading_date=date(2026, 12, 4),
        open=Decimal("20.1"),
        high=Decimal("20.25"),
        low=Decimal("19.8"),
        close=Decimal("20.0"),
        volume=Decimal("18000200"),
        source="dnse",
        fetched_at=_TRADING_NOW,
        source_record_id="STOCK:HPG:1796349600",
    )
    hist_store.insert_records((hist_record,))
    hist_store.export_csv_files(("HPG",))

    # Pointing real-time store directly at historical DB directory must fail closed
    with pytest.raises(ContractError) as iso_err:
        DNSERealtimeStore(hist_dir)
    assert iso_err.value.code == "HISTORICAL_STORE_ISOLATION_VIOLATION"

    # Separate real-time subdirectory leaves historical DB and CSV intact
    rt_store = DNSERealtimeStore(hist_dir / "realtime")
    rt_store.insert_events((
        RealtimeMarketEvent(
            event_id="dnse:rest:ohlc:1:HPG:1796370300",
            symbol="HPG",
            data_type=RealtimeDataType.INTRADAY_OHLCV,
            resolution="1",
            event_timestamp=_TRADING_NOW,
            trading_date=date(2026, 12, 4),
            received_at=_TRADING_NOW,
            source="dnse",
            channel_or_endpoint="https://openapi.dnse.com.vn/price/ohlc",
            market_state=MarketSessionState.CONTINUOUS_TRADING,
            last_price=Decimal("20.0"),
            open=Decimal("20.0"),
            high=Decimal("20.0"),
            low=Decimal("20.0"),
            close=Decimal("20.0"),
            volume=Decimal("1000"),
        ),
    ))
    assert hist_store.load_records("HPG") == (hist_record,)
    assert len(rt_store.load_events("HPG")) == 1


def test_15_http_poller_supports_market_context_indices_with_aliases(tmp_path: Path):
    seen = []

    def transport(url, headers, timeout, max_bytes):
        q = parse_qs(urlsplit(url).query)
        seen.append((q["symbol"][0], q["type"][0], q["resolution"][0]))
        bar = int(datetime(2026, 12, 4, 10, 0, tzinfo=_ICT).timestamp())
        return 200, {}, _intraday_payload((bar,))

    store = DNSERealtimeStore(tmp_path / "rt_idx")
    client = TrackedDNSEHttpClient(
        _CREDS, transport=transport, local_minimum_interval_seconds=0, now_fn=lambda: _TRADING_NOW
    )
    manager = DNSERealtimeManager(
        store=store, http_client=client, now_fn=lambda: _TRADING_NOW, sleep_fn=lambda _s: None
    )
    report = manager.run_polling(
        DNSEPollingConfig(
            symbols=("VNINDEX", "HNXINDEX", "HNXUPCOMINDEX"),
            resolution="5",
            interval_seconds=1.0,
            max_cycles=1,
        )
    )
    assert seen == [("VNINDEX", "INDEX", "5"), ("HNX", "INDEX", "5"), ("UPCOM", "INDEX", "5")]
    assert report.total_records_inserted == 3
    assert len(store.get_latest_state("HNXINDEX")) == 1
