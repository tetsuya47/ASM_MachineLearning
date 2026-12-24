"""Unit tests for DNSE Microstructure Research Collector & Point-in-Time Store."""
from __future__ import annotations

import json
from pathlib import Path

from asm_ml.data.providers.dnse_auth import DNSECredentials
from asm_ml.data.research_microstructure import (
    DNSEMicrostructureCollector,
    ResearchMicrostructureStore,
    aggregate_daily_microstructure,
    parse_ws_micro_frame,
)


def _sample_frames() -> list[str]:
    return [
        json.dumps({
            "channel": "foreign.G1.json",
            "data": {
                "symbol": "HPG",
                "sendingTime": "2026-12-14T10:15:00+07:00",
                "foreignBuyVol": 500000,
                "foreignSellVol": 200000,
                "foreignBuyVal": 14000000000,
                "foreignSellVal": 5600000000,
            },
        }),
        json.dumps({
            "channel": "tick.G1.json",
            "data": {
                "symbol": "HPG",
                "matchTime": "2026-12-14T10:16:00+07:00",
                "side": "BUY",
                "matchedVolume": 10000,
            },
        }),
        json.dumps({
            "channel": "tick.G1.json",
            "data": {
                "symbol": "HPG",
                "matchTime": "2026-12-14T10:17:00+07:00",
                "side": "SELL",
                "matchedVolume": 4000,
            },
        }),
        json.dumps({
            "channel": "top_price.G1.json",
            "data": {
                "symbol": "HPG",
                "sendingTime": "2026-12-14T10:18:00+07:00",
                "bestBidPrice": 28000,
                "bestBidVol": 15000,
                "bestAskPrice": 28050,
                "bestAskVol": 5000,
            },
        }),
    ]


def test_duplicate_events_are_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "micro.sqlite"
    store = ResearchMicrostructureStore(db_path)
    events = [parse_ws_micro_frame(f) for f in _sample_frames()]
    events = [e for e in events if e is not None]

    ins1, dup1 = store.insert_events(events)
    ins2, dup2 = store.insert_events(events)

    assert (ins1, dup1) == (4, 0)
    assert (ins2, dup2) == (0, 4)
    assert store.status_report()["raw_events"] == 4
    assert store.status_report()["top_price_snapshots"] == 1


def test_missing_channels_never_fabricated(tmp_path: Path) -> None:
    db_path = tmp_path / "micro.sqlite"
    store = ResearchMicrostructureStore(db_path)
    tick_only = parse_ws_micro_frame(_sample_frames()[1])
    assert tick_only is not None
    store.insert_events([tick_only])

    agg = store.compute_and_store_daily_features(symbol="HPG", trading_date="2026-12-14")
    assert agg["active_buy_volume"] == 10000.0
    assert agg["active_sell_volume"] == 0.0
    assert agg["active_buy_ratio"] == 1.0
    assert agg["foreign_net_volume"] is None
    assert agg["foreign_net_value"] is None
    assert agg["bid_ask_imbalance"] is None
    assert agg["spread"] is None
    assert "foreign:missing" in agg["missing_status"]
    assert "top_price:missing" in agg["missing_status"]


def test_all_nine_features_and_prefix_invariance(tmp_path: Path) -> None:
    morning = [parse_ws_micro_frame(f) for f in _sample_frames()]
    morning = [e for e in morning if e is not None]
    afternoon = parse_ws_micro_frame(json.dumps({
        "channel": "tick.G1.json",
        "data": {
            "symbol": "HPG",
            "matchTime": "2026-12-14T14:15:00+07:00",
            "side": "SELL",
            "matchedVolume": 99000,
        },
    }))
    assert afternoon is not None

    cutoff = "2026-12-14T11:30:00+07:00"
    agg_prefix = aggregate_daily_microstructure(morning, symbol="HPG", trading_date="2026-12-14", cutoff_ts_ict=cutoff)
    agg_with_future = aggregate_daily_microstructure([*morning, afternoon], symbol="HPG", trading_date="2026-12-14", cutoff_ts_ict=cutoff)

    assert agg_prefix == agg_with_future
    assert agg_prefix["foreign_net_volume"] == 300000.0
    assert agg_prefix["foreign_net_value"] == 8400000000.0
    assert agg_prefix["active_buy_volume"] == 10000.0
    assert agg_prefix["active_sell_volume"] == 4000.0
    assert abs(agg_prefix["active_buy_ratio"] - (10000.0 / 14000.0)) < 1e-9
    assert agg_prefix["tick_imbalance"] == 0.0
    assert agg_prefix["spread"] == 50.0
    assert abs(agg_prefix["bid_ask_imbalance"] - 0.5) < 1e-9
    assert abs(agg_prefix["intraday_volume_pressure"] - (6000.0 / 14000.0)) < 1e-9
    assert agg_prefix["missing_status"] == "ok"


class _FakeWebSocket:
    def __init__(self, frames: list[str], *, fail_after_auth: bool = False) -> None:
        self._frames = list(frames)
        self._fail_after_auth = fail_after_auth
        self.sent: list[dict] = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.closed = True
        return False

    def send(self, data: str) -> None:
        self.sent.append(json.loads(data))

    def recv(self, timeout: float | None = None) -> str:
        if not self._frames:
            if self._fail_after_auth:
                raise ConnectionError("Simulated socket drop")
            raise TimeoutError()
        return self._frames.pop(0)

    def close(self) -> None:
        self.closed = True


def test_collector_reconnect_ping_pong_and_restart_recovery(tmp_path: Path) -> None:
    import threading
    db_path = tmp_path / "micro.sqlite"
    creds = DNSECredentials(api_key="test_key", api_secret="test_secret")
    attempts = 0
    stop_event = threading.Event()

    def _connector(url: str, timeout: float) -> _FakeWebSocket:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _FakeWebSocket(
                [json.dumps({"action": "welcome"}), json.dumps({"action": "auth_success"})],
                fail_after_auth=True,
            )
        return _FakeWebSocket(
            [
                json.dumps({"action": "welcome"}),
                json.dumps({"action": "auth_success"}),
                json.dumps({"action": "subscribed", "channel": "foreign.G1.json", "status": "ok"}),
                json.dumps({"action": "ping"}),
                *_sample_frames(),
            ],
            fail_after_auth=False,
        )

    collector = DNSEMicrostructureCollector(
        creds,
        symbols=["HPG"],
        db_path=db_path,
        connector=_connector,
        max_reconnects=2,
    )
    collector.client._sleep_fn = lambda _s: None
    orig_insert = collector.store.insert_events
    inserted_count = 0

    def _insert_and_stop(events):
        nonlocal inserted_count
        res = orig_insert(events)
        inserted_count += res[0]
        if inserted_count >= 4:
            stop_event.set()
        return res

    collector.store.insert_events = _insert_and_stop
    summary = collector.run(stop_event=stop_event)

    assert summary["status"] == "COMPLETED"
    assert summary["reconnect_count"] >= 1
    assert summary["pings_received"] == 1
    assert summary["pongs_sent"] == 1
    assert summary["events_inserted"] == 4

    # Restart recovery: fresh store instance reads persisted data
    restarted_store = ResearchMicrostructureStore(db_path)
    report = restarted_store.status_report()
    assert report["raw_events"] == 4
    assert report["daily_feature_rows"] == 1
    assert report["distinct_symbols"] == 1
    assert report["distinct_sessions"] == 1


def test_pid_lock_prevents_duplicate_and_cleans_stale(tmp_path: Path) -> None:
    import importlib.util
    import os
    from datetime import datetime, timedelta, timezone

    cli_path = Path(__file__).resolve().parents[2] / "scripts" / "collect_dnse_microstructure.py"
    spec = importlib.util.spec_from_file_location("collect_dnse_microstructure", cli_path)
    assert spec and spec.loader
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    pid_file = tmp_path / "collector.pid"
    # Stale dead PID gets overwritten cleanly
    pid_file.write_text("99999999", encoding="utf-8")
    ok, existing = cli.acquire_pid_lock(pid_file)
    assert ok is True
    assert existing is None
    assert int(pid_file.read_text(encoding="utf-8")) == os.getpid()

    # Different live PID blocks duplicate launch
    pid_file.write_text("99999998", encoding="utf-8")
    orig_alive = cli.is_pid_alive
    try:
        cli.is_pid_alive = lambda pid: pid == 99999998
        ok2, existing2 = cli.acquire_pid_lock(pid_file)
        assert ok2 is False
        assert existing2 == 99999998
    finally:
        cli.is_pid_alive = orig_alive

    # Session window check (Mon 09:00 ICT -> active, Sat 09:00 ICT -> 0, Mon 16:00 ICT -> 0)
    ict = timezone(timedelta(hours=7))
    assert cli.compute_session_remaining_seconds(datetime(2026, 12, 14, 9, 0, tzinfo=ict)) == 6 * 3600 + 5 * 60
    assert cli.compute_session_remaining_seconds(datetime(2026, 12, 14, 16, 0, tzinfo=ict)) == 0.0
    assert cli.compute_session_remaining_seconds(datetime(2026, 12, 12, 10, 0, tzinfo=ict)) == 0.0


def test_readiness_monitor_gate_and_quality_checks(tmp_path: Path) -> None:
    from datetime import date, timedelta
    from asm_ml.data.research_microstructure import assess_microstructure_readiness

    db_path = tmp_path / "micro_readiness.sqlite"
    store = ResearchMicrostructureStore(db_path)

    # Empty DB -> NOT_READY
    r0 = assess_microstructure_readiness(db_path, target_symbols=["HPG", "VIC"], min_sessions=60)
    assert r0["status"] == "NOT_READY"
    assert r0["common_sessions_count"] == 0

    # Insert 60 valid weekday sessions for HPG and VIC
    cur = date(2026, 9, 1)
    dates_60: list[str] = []
    while len(dates_60) < 60:
        if cur.weekday() < 5:
            dates_60.append(cur.isoformat())
        cur += timedelta(days=1)

    with store._connect() as con:
        for d in dates_60:
            for sym in ("HPG", "VIC"):
                con.execute(
                    """
                    INSERT INTO micro_daily_features
                    (symbol, trading_date, available_at_ict, foreign_net_volume, foreign_net_value,
                     active_buy_volume, active_sell_volume, active_buy_ratio, tick_imbalance,
                     bid_ask_imbalance, spread, intraday_volume_pressure, event_count, missing_status)
                    VALUES (?, ?, ?, 1000.0, 28000000.0, 5000.0, 3000.0, 0.625, 0.25, 0.2, 50.0, 0.25, 10, 'ok')
                    """,
                    (sym, d, f"{d}T15:00:00+07:00"),
                )
        con.commit()

    r_ready = assess_microstructure_readiness(db_path, target_symbols=["HPG", "VIC"], min_sessions=60)
    assert r_ready["status"] == "DATA_READY"
    assert r_ready["common_sessions_count"] == 60
    assert r_ready["quality_checks"]["point_in_time_valid"] is True
    assert r_ready["quality_checks"]["anomaly_issues"] == 0
    assert r_ready["blockers"] == []

    # Inject anomaly (negative spread) + point-in-time violation -> must block DATA_READY
    with store._connect() as con:
        con.execute(
            "UPDATE micro_daily_features SET spread = -10.0, available_at_ict = ? WHERE symbol = 'HPG' AND trading_date = ?",
            (f"{dates_60[-1]}T16:30:00+07:00", dates_60[-1]),
        )
        con.commit()

    r_bad = assess_microstructure_readiness(db_path, target_symbols=["HPG", "VIC"], min_sessions=60)
    assert r_bad["status"] == "NOT_READY"
    assert r_bad["quality_checks"]["point_in_time_issues"] == 1
    assert r_bad["quality_checks"]["anomaly_issues"] == 1


def test_daily_quality_report_and_regression_detection(tmp_path: Path) -> None:
    from asm_ml.data.research_microstructure import generate_daily_quality_report

    db_path = tmp_path / "micro_rep.sqlite"
    rep_dir = tmp_path / "reports"
    store = ResearchMicrostructureStore(db_path)

    # Day 1: 1 session with full foreign + tick + top_price
    events_d1 = [parse_ws_micro_frame(f) for f in _sample_frames()]
    events_d1 = [e for e in events_d1 if e is not None]
    store.insert_events(events_d1)
    store.compute_and_store_daily_features(symbol="HPG", trading_date="2026-12-14")

    rep1 = generate_daily_quality_report(
        db_path, reports_dir=rep_dir, target_symbols=["HPG"], min_sessions=2, report_date="2026-12-14"
    )
    assert rep1["status"] == "NOT_READY"
    assert rep1["common_sessions_count"] == 1
    assert rep1["sessions_remaining"] == 1
    assert Path(rep1["report_paths"]["json"]).exists()
    assert Path(rep1["report_paths"]["markdown"]).exists()
    assert Path(rep1["report_paths"]["latest_json"]).exists()

    # Day 2: tick-only (foreign & top_price dropped -> missing rate jumps from 0% to 50%)
    tick_d2 = parse_ws_micro_frame(json.dumps({
        "channel": "tick.G1.json",
        "data": {"symbol": "HPG", "matchTime": "2026-12-15T10:00:00+07:00", "side": "BUY", "matchedVolume": 5000},
    }))
    assert tick_d2 is not None
    store.insert_events([tick_d2])
    store.compute_and_store_daily_features(symbol="HPG", trading_date="2026-12-15")

    rep2 = generate_daily_quality_report(
        db_path, reports_dir=rep_dir, target_symbols=["HPG"], min_sessions=2, report_date="2026-12-15"
    )
    assert rep2["status"] == "DATA_READY"
    assert rep2["common_sessions_count"] == 2
    assert rep2["comparison_with_prior"]["prior_report_date"] == "2026-12-14"
    assert rep2["comparison_with_prior"]["events_delta"] == 1
    assert any("CHANNEL_OR_FEATURE_DEGRADATION" in a for a in rep2["alerts"])
