"""Unified manager for DNSE real-time WebSocket streaming and HTTP intraday polling."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
import logging
import threading
from typing import Any
import uuid

from asm_ml.core.errors import ContractError
from asm_ml.data.providers.dnse_adapter import DNSE_OHLC_PATH
from asm_ml.data.providers.dnse_auth import DNSECredentials
from asm_ml.data.providers.dnse_http import DNSE_API_ORIGIN, DNSEHttpClient
from asm_ml.data.realtime.dnse_poller import DNSEHttpPoller, DNSEPollingConfig
from asm_ml.data.realtime.dnse_stream import (
    DNSE_WS_URL,
    DNSEStreamConfig,
    DNSEWebSocketClient,
)
from asm_ml.data.realtime.market_state import (
    MarketSessionState,
    classify_market_state,
    is_market_active,
)
from asm_ml.data.realtime.models import (
    RealtimeMarketEvent,
    RealtimeSessionReport,
    RealtimeSymbolReport,
)
from asm_ml.data.realtime.normalizer import normalize_ws_message
from asm_ml.data.realtime.storage import DNSERealtimeStore


logger = logging.getLogger(__name__)


class DNSERealtimeManager:
    """Coordinates real-time DNSE ingestion, storage, status inspection, and reporting."""

    def __init__(
        self,
        store: DNSERealtimeStore,
        *,
        credentials: DNSECredentials | None = None,
        http_client: DNSEHttpClient | None = None,
        ws_connector: Callable[[str, float], Any] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.store = store
        self._credentials = credentials
        self._http_client = http_client
        self._ws_connector = ws_connector
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._sleep_fn = sleep_fn

    def _resolve_credentials(self) -> DNSECredentials:
        return self._credentials or DNSECredentials.from_environment()

    def run_polling(
        self,
        config: DNSEPollingConfig,
        *,
        stop_event: threading.Event | None = None,
    ) -> RealtimeSessionReport:
        """Run bounded or continuous HTTP intraday OHLCV polling and persist results."""
        started_at = self._now_fn().astimezone(timezone.utc)
        session_id = f"dnse_rt_poll_{started_at.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        market_state = classify_market_state(started_at)

        poller = DNSEHttpPoller(
            config,
            client=self._http_client,
            credentials=None if self._http_client is not None else self._resolve_credentials(),
            now_fn=self._now_fn,
            sleep_fn=self._sleep_fn,
        )

        per_sym_received: dict[str, int] = defaultdict(int)
        per_sym_inserted: dict[str, int] = defaultdict(int)
        per_sym_dup: dict[str, int] = defaultdict(int)
        latest_received_at: datetime | None = None

        def on_batch(
            symbol: str,
            raw_payload: dict,
            fresh_events: tuple[RealtimeMarketEvent, ...],
            recv_at: datetime,
        ) -> None:
            nonlocal latest_received_at
            if raw_payload:
                self.store.append_raw_snapshot(
                    session_id, f"rest_ohlc_{symbol}", raw_payload, received_at=recv_at
                )
            if fresh_events:
                per_sym_received[symbol] += len(fresh_events)
                write_res = self.store.insert_events(fresh_events)
                per_sym_inserted[symbol] += write_res.inserted_count
                per_sym_dup[symbol] += write_res.duplicate_count
                if latest_received_at is None or recv_at > latest_received_at:
                    latest_received_at = recv_at

        metrics = poller.run(on_batch, stop_event=stop_event)
        self.store.export_csv_files()
        finished_at = self._now_fn().astimezone(timezone.utc)

        symbol_reports: list[RealtimeSymbolReport] = []
        unsupported: list[str] = []
        for symbol in config.symbols:
            stats = self.store.get_symbol_stats(symbol)
            err = metrics.symbol_errors.get(symbol)
            if err is not None:
                status = f"FAILED ({err})"
            elif not is_market_active(market_state) and per_sym_inserted[symbol] == 0 and stats.record_count > 0:
                status = f"MARKET_CLOSED_NO_NEW_UPDATES"
            elif not is_market_active(market_state) and stats.record_count > 0:
                status = "LAST_SESSION_CAPTURED (MARKET_CLOSED)"
            elif stats.record_count == 0:
                status = "NO_DATA"
                unsupported.append(symbol)
            else:
                status = "ACTIVE"

            symbol_reports.append(
                RealtimeSymbolReport(
                    symbol=symbol,
                    data_types=stats.data_types,
                    latest_timestamp=stats.latest_timestamp,
                    records_received=per_sym_received[symbol],
                    records_inserted=per_sym_inserted[symbol],
                    records_duplicate=per_sym_dup[symbol],
                    stored_records=stats.record_count,
                    status=status,
                    error_code=err,
                )
            )

        latencies = metrics.transport_latencies_ms
        limitations: list[str] = [
            f"HTTP polling uses DNSE intraday OHLCV endpoint (resolution={config.resolution}) rather than tick-by-tick streaming.",
        ]
        if not is_market_active(market_state):
            limitations.append(
                f"Vietnam exchange is currently {market_state.value} (Asia/Ho_Chi_Minh); "
                "no live in-session price updates occurred during this session."
            )

        report = RealtimeSessionReport(
            session_id=session_id,
            connection_method=f"http_polling (resolution={config.resolution}, interval={config.interval_seconds}s)",
            endpoint=f"{DNSE_API_ORIGIN}{DNSE_OHLC_PATH}",
            source="dnse",
            market_state=market_state,
            started_at=started_at,
            finished_at=finished_at,
            symbols=tuple(symbol_reports),
            requests_succeeded=metrics.requests_succeeded,
            requests_failed=metrics.requests_failed,
            total_records_received=metrics.events_received,
            total_records_inserted=sum(per_sym_inserted.values()),
            total_records_duplicate=sum(per_sym_dup.values()) + metrics.events_unchanged_skipped,
            total_records_invalid=metrics.events_invalid,
            latest_received_at=latest_received_at,
            avg_transport_latency_ms=(sum(latencies) / len(latencies)) if latencies else None,
            max_transport_latency_ms=max(latencies) if latencies else None,
            reconnect_count=0,
            rate_limit_errors=metrics.rate_limit_errors,
            unsupported_symbols=tuple(unsupported),
            subscribed_channels=(),
            storage_dir=str(self.store.base_dir),
            limitations=tuple(limitations),
        )
        self.store.record_session_report(report)
        return report

    def run_stream(
        self,
        config: DNSEStreamConfig,
        *,
        stop_event: threading.Event | None = None,
    ) -> RealtimeSessionReport:
        """Connect to DNSE WebSocket stream, persist real-time events, and return session report."""
        started_at = self._now_fn().astimezone(timezone.utc)
        session_id = f"dnse_rt_ws_{started_at.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        market_state = classify_market_state(started_at)
        credentials = self._resolve_credentials()

        ws_client = DNSEWebSocketClient(
            credentials,
            config,
            connector=self._ws_connector,
            now_fn=self._now_fn,
            sleep_fn=self._sleep_fn,
        )

        allowed = frozenset(config.symbols)
        per_sym_received: dict[str, int] = defaultdict(int)
        per_sym_inserted: dict[str, int] = defaultdict(int)
        per_sym_dup: dict[str, int] = defaultdict(int)
        invalid_count = 0
        latest_received_at: datetime | None = None

        def on_message(message: dict[str, Any], recv_at: datetime) -> None:
            nonlocal invalid_count, latest_received_at
            self.store.append_raw_snapshot(session_id, "ws_frames", message, received_at=recv_at)
            try:
                event = normalize_ws_message(message, received_at=recv_at, allowed_symbols=allowed)
            except ContractError:
                invalid_count += 1
                return
            if event is None:
                return
            per_sym_received[event.symbol] += 1
            write_res = self.store.insert_events((event,))
            per_sym_inserted[event.symbol] += write_res.inserted_count
            per_sym_dup[event.symbol] += write_res.duplicate_count
            if latest_received_at is None or recv_at > latest_received_at:
                latest_received_at = recv_at

        metrics = ws_client.run(on_message, stop_event=stop_event)
        self.store.export_csv_files()
        finished_at = self._now_fn().astimezone(timezone.utc)

        symbol_reports: list[RealtimeSymbolReport] = []
        for symbol in config.symbols:
            stats = self.store.get_symbol_stats(symbol)
            if per_sym_received[symbol] > 0:
                status = "STREAMING_ACTIVE"
            elif metrics.subscriptions_confirmed and not is_market_active(market_state):
                status = "SUBSCRIBED_MARKET_CLOSED"
            elif metrics.subscriptions_confirmed:
                status = "SUBSCRIBED_IDLE"
            else:
                status = f"FAILED ({metrics.last_error_code or 'NOT_SUBSCRIBED'})"

            symbol_reports.append(
                RealtimeSymbolReport(
                    symbol=symbol,
                    data_types=stats.data_types,
                    latest_timestamp=stats.latest_timestamp,
                    records_received=per_sym_received[symbol],
                    records_inserted=per_sym_inserted[symbol],
                    records_duplicate=per_sym_dup[symbol],
                    stored_records=stats.record_count,
                    status=status,
                )
            )

        latencies = metrics.transport_latencies_ms
        limitations: list[str] = []
        if metrics.rate_limit_info:
            limitations.append(f"DNSE WebSocket server limits: {metrics.rate_limit_info}.")
        limitations.append("DNSE WebSocket connections expire after 8 hours; automatic reconnect with fresh nonce is enabled.")
        if not is_market_active(market_state):
            limitations.append(
                f"Vietnam exchange is currently {market_state.value} (Asia/Ho_Chi_Minh); "
                "WebSocket subscriptions are active but 0 live ticks/quotes were pushed while market is closed."
            )

        report = RealtimeSessionReport(
            session_id=session_id,
            connection_method="websocket_streaming",
            endpoint=config.url or DNSE_WS_URL,
            source="dnse",
            market_state=market_state,
            started_at=started_at,
            finished_at=finished_at,
            symbols=tuple(symbol_reports),
            requests_succeeded=metrics.auth_succeeded + len(metrics.subscriptions_confirmed),
            requests_failed=metrics.auth_failed,
            total_records_received=sum(per_sym_received.values()),
            total_records_inserted=sum(per_sym_inserted.values()),
            total_records_duplicate=sum(per_sym_dup.values()),
            total_records_invalid=invalid_count,
            latest_received_at=latest_received_at,
            avg_transport_latency_ms=(sum(latencies) / len(latencies)) if latencies else None,
            max_transport_latency_ms=max(latencies) if latencies else None,
            reconnect_count=metrics.reconnect_count,
            rate_limit_errors=metrics.rate_limit_errors,
            unsupported_symbols=(),
            subscribed_channels=tuple(metrics.subscriptions_confirmed),
            storage_dir=str(self.store.base_dir),
            limitations=tuple(limitations),
        )
        self.store.record_session_report(report)
        return report

    def get_status_summary(self, symbols: tuple[str, ...]) -> dict[str, Any]:
        now = self._now_fn().astimezone(timezone.utc)
        state = classify_market_state(now)
        per_symbol = {}
        for sym in symbols:
            stats = self.store.get_symbol_stats(sym)
            latest = self.store.get_latest_state(sym)
            per_symbol[sym] = {
                "stored_records": stats.record_count,
                "data_types": list(stats.data_types),
                "latest_timestamp": stats.latest_timestamp.isoformat() if stats.latest_timestamp else None,
                "latest_states": [item.to_dict() for item in latest],
            }
        return {
            "checked_at_utc": now.isoformat(),
            "market_state": state.value,
            "market_active": is_market_active(state),
            "storage_dir": str(self.store.base_dir),
            "symbols": per_symbol,
        }


__all__ = ["DNSERealtimeManager"]
