"""Opt-in live integration tests for DNSE real-time WebSocket & HTTP intraday polling.

Skipped unless both DNSE_RUN_LIVE_TEST=1 and DNSE_DATA_PERMISSION_VERIFIED=1 are set.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def _require_live_credentials():
    if os.environ.get("DNSE_RUN_LIVE_TEST") != "1":
        pytest.skip("Set DNSE_RUN_LIVE_TEST=1 to opt in to live DNSE real-time tests.")
    if os.environ.get("DNSE_DATA_PERMISSION_VERIFIED") != "1":
        pytest.skip("Set DNSE_DATA_PERMISSION_VERIFIED=1 to run live DNSE real-time tests.")
    from asm_ml.data.providers.dnse_auth import DNSECredentials

    return DNSECredentials.from_environment()


def test_dnse_realtime_websocket_live_auth_and_subscribe(tmp_path: Path):
    """Connect to real DNSE WebSocket, authenticate, and confirm channel subscriptions."""
    credentials = _require_live_credentials()

    from asm_ml.data.realtime import DNSERealtimeManager, DNSERealtimeStore, DNSEStreamConfig

    store = DNSERealtimeStore(tmp_path / "ws_live")
    manager = DNSERealtimeManager(store=store, credentials=credentials)
    report = manager.run_stream(
        DNSEStreamConfig(
            symbols=("HPG", "VCB"),
            channels=("tick", "top_price", "stock_info", "ohlc", "security_definition"),
            duration_seconds=3.0,
            recv_timeout_seconds=1.0,
            max_reconnects=1,
        )
    )
    assert report.connection_method == "websocket_streaming"
    assert report.requests_failed == 0
    assert len(report.subscribed_channels) >= 5
    assert report.avg_transport_latency_ms is not None


def test_dnse_realtime_http_polling_live_intraday_and_dedup(tmp_path: Path):
    """Poll real DNSE intraday OHLCV endpoint (1m) and confirm idempotency & persistence."""
    credentials = _require_live_credentials()

    from asm_ml.data.realtime import DNSEPollingConfig, DNSERealtimeManager, DNSERealtimeStore

    store = DNSERealtimeStore(tmp_path / "poll_live")
    manager = DNSERealtimeManager(store=store, credentials=credentials)
    config = DNSEPollingConfig(
        symbols=("HPG",),
        resolution="1",
        interval_seconds=1.0,
        max_cycles=2,
        fetch_latest_session_when_closed=True,
    )
    report = manager.run_polling(config)
    assert report.requests_succeeded >= 1
    assert report.requests_failed == 0
    assert report.total_records_inserted > 0
    assert report.avg_transport_latency_ms is not None
    assert len(store.get_latest_state("HPG")) == 1
