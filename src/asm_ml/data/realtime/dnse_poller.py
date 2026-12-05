"""DNSE OpenAPI HTTP intraday OHLCV poller.

Polls GET https://openapi.dnse.com.vn/price/ohlc at intraday resolutions
(1, 3, 5, 15, 30, 1H) with explicit interval pacing, rate-limit protection,
unchanged-data deduplication, market-state awareness, and graceful shutdown.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import logging
import threading
import time
from urllib.parse import urlencode

from asm_ml.core.errors import ContractError, ProviderError
from asm_ml.data.realtime.http_client import (
    DEFAULT_INDEX_SYMBOLS,
    DNSE_INDEX_ALIASES,
    TrackedDNSEHttpClient,
)
from asm_ml.data.providers.dnse_adapter import DNSE_OHLC_PATH, daily_date_bounds
from asm_ml.data.providers.dnse_auth import DNSECredentials
from asm_ml.data.providers.dnse_http import DNSE_API_ORIGIN, DNSEHttpClient
from asm_ml.data.realtime.market_state import (
    MarketSessionState,
    classify_market_state,
    is_market_active,
    latest_trading_session_date,
)
from asm_ml.data.realtime.models import RealtimeMarketEvent
from asm_ml.data.realtime.normalizer import normalize_rest_intraday_ohlcv


logger = logging.getLogger(__name__)

SUPPORTED_INTRADAY_RESOLUTIONS = frozenset({"1", "3", "5", "15", "30", "1H"})


@dataclass(frozen=True, slots=True)
class DNSEPollingConfig:
    symbols: tuple[str, ...]
    resolution: str = "1"
    interval_seconds: float = 5.0
    max_cycles: int | None = None
    duration_seconds: float | None = None
    session_date: date | None = None
    fetch_latest_session_when_closed: bool = True
    local_minimum_interval_seconds: float = 0.25

    def __post_init__(self) -> None:
        if not self.symbols:
            raise ContractError("INVALID_POLL_CONFIG", "At least one symbol is required.", field="symbols")
        cleaned = tuple(s.strip().upper() for s in self.symbols)
        if any(not s for s in cleaned) or len(set(cleaned)) != len(cleaned):
            raise ContractError("INVALID_POLL_CONFIG", "Symbols must be unique non-empty uppercase strings.", field="symbols")
        object.__setattr__(self, "symbols", cleaned)
        if self.resolution not in SUPPORTED_INTRADAY_RESOLUTIONS:
            raise ContractError(
                "INVALID_RESOLUTION",
                f"Intraday resolution must be one of {sorted(SUPPORTED_INTRADAY_RESOLUTIONS)}.",
                field="resolution",
            )
        if type(self.interval_seconds) not in (int, float) or self.interval_seconds < 1.0:
            raise ContractError(
                "INVALID_POLL_INTERVAL",
                "Polling interval must be >= 1.0 second to respect DNSE rate limits.",
                field="interval_seconds",
            )
        if self.max_cycles is not None and (type(self.max_cycles) is not int or self.max_cycles < 1):
            raise ContractError("INVALID_POLL_CONFIG", "max_cycles must be a positive integer.", field="max_cycles")


@dataclass
class PollingMetrics:
    cycles_completed: int = 0
    requests_succeeded: int = 0
    requests_failed: int = 0
    rate_limit_errors: int = 0
    events_received: int = 0
    events_unchanged_skipped: int = 0
    events_invalid: int = 0
    transport_latencies_ms: list[float] = field(default_factory=list)
    symbol_errors: dict[str, str] = field(default_factory=dict)


class DNSEHttpPoller:
    """Rate-limited, duplicate-aware HTTP poller for DNSE intraday OHLCV."""

    def __init__(
        self,
        config: DNSEPollingConfig,
        *,
        client: DNSEHttpClient | None = None,
        credentials: DNSECredentials | None = None,
        now_fn: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if client is not None and credentials is not None:
            raise ValueError("Provide either client or credentials, not both.")
        self.config = config
        self._client = client or TrackedDNSEHttpClient(
            credentials=credentials,
            local_minimum_interval_seconds=config.local_minimum_interval_seconds,
        )
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._sleep_fn = sleep_fn or time.sleep
        self.metrics = PollingMetrics()
        self._seen_event_ids: set[str] = set()
        self._closed_session_fetched = False

    @staticmethod
    def _build_url(
        api_symbol: str,
        instrument_type: str,
        resolution: str,
        start_ts: int,
        end_ts: int,
    ) -> tuple[str, str]:
        query = urlencode((
            ("symbol", api_symbol),
            ("type", instrument_type),
            ("resolution", resolution),
            ("from", str(start_ts)),
            ("to", str(end_ts)),
        ))
        target = DNSE_OHLC_PATH + "?" + query
        return DNSE_API_ORIGIN + target, target

    def poll_once(
        self,
        on_batch: Callable[[str, dict, tuple[RealtimeMarketEvent, ...], datetime], None],
    ) -> tuple[MarketSessionState, int]:
        """Run a single polling pass over all symbols; return (market_state, new_events_count)."""
        now = self._now_fn().astimezone(timezone.utc)
        market_state = classify_market_state(now)
        active = is_market_active(market_state)

        if not active and not self.config.fetch_latest_session_when_closed:
            logger.info("Market state=%s; skipping live poll (no new session updates).", market_state.value)
            self.metrics.cycles_completed += 1
            return market_state, 0

        if not active and self._closed_session_fetched:
            logger.info(
                "Market state=%s; latest completed session already polled, no new real-time updates.",
                market_state.value,
            )
            self.metrics.cycles_completed += 1
            return market_state, 0

        target_day = self.config.session_date or latest_trading_session_date(now)
        start_ts, end_ts = daily_date_bounds(target_day, target_day)
        new_total = 0

        for symbol in self.config.symbols:
            instrument_type = "INDEX" if symbol in DEFAULT_INDEX_SYMBOLS else "STOCK"
            api_symbol = DNSE_INDEX_ALIASES.get(symbol, symbol) if instrument_type == "INDEX" else symbol
            url, target = self._build_url(api_symbol, instrument_type, self.config.resolution, start_ts, end_ts)
            t0 = time.monotonic()
            try:
                payload = self._client.get_json(url, target)
            except ProviderError as exc:
                self.metrics.requests_failed += 1
                self.metrics.symbol_errors[symbol] = exc.code
                if exc.code == "DNSE_RATE_LIMITED":
                    self.metrics.rate_limit_errors += 1
                logger.error("Polling symbol=%s failed code=%s", symbol, exc.code)
                if exc.code == "DNSE_AUTHENTICATION_FAILED":
                    raise
                continue
            except Exception as exc:
                self.metrics.requests_failed += 1
                self.metrics.symbol_errors[symbol] = type(exc).__name__
                logger.error("Polling symbol=%s unexpected error=%s", symbol, type(exc).__name__)
                continue

            latency_ms = (time.monotonic() - t0) * 1000.0
            self.metrics.requests_succeeded += 1
            self.metrics.transport_latencies_ms.append(latency_ms)
            recv_at = self._now_fn().astimezone(timezone.utc)

            events, invalid_count = normalize_rest_intraday_ohlcv(
                payload,
                symbol=symbol,
                resolution=self.config.resolution,
                received_at=recv_at,
                endpoint=DNSE_API_ORIGIN + DNSE_OHLC_PATH,
                market_state=market_state,
                transport_latency_ms=latency_ms,
            )
            self.metrics.events_invalid += invalid_count
            self.metrics.events_received += len(events)

            fresh_events: list[RealtimeMarketEvent] = []
            for ev in events:
                if ev.event_id in self._seen_event_ids:
                    self.metrics.events_unchanged_skipped += 1
                    continue
                self._seen_event_ids.add(ev.event_id)
                fresh_events.append(ev)

            new_total += len(fresh_events)
            on_batch(symbol, payload if isinstance(payload, dict) else {}, tuple(fresh_events), recv_at)

        if not active:
            self._closed_session_fetched = True
        self.metrics.cycles_completed += 1
        return market_state, new_total

    def run(
        self,
        on_batch: Callable[[str, dict, tuple[RealtimeMarketEvent, ...], datetime], None],
        *,
        stop_event: threading.Event | None = None,
    ) -> PollingMetrics:
        """Poll repeatedly until max_cycles, duration_seconds, or stop_event triggers."""
        stop = stop_event or threading.Event()
        deadline = (
            time.monotonic() + self.config.duration_seconds
            if self.config.duration_seconds is not None
            else None
        )

        while not stop.is_set():
            if self.config.max_cycles is not None and self.metrics.cycles_completed >= self.config.max_cycles:
                break
            if deadline is not None and time.monotonic() >= deadline:
                break

            cycle_started = time.monotonic()
            self.poll_once(on_batch)

            if self.config.max_cycles is not None and self.metrics.cycles_completed >= self.config.max_cycles:
                break
            if stop.is_set():
                break

            elapsed = time.monotonic() - cycle_started
            wait_s = max(0.0, self.config.interval_seconds - elapsed)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                wait_s = min(wait_s, remaining)
            if wait_s > 0:
                if stop_event is not None:
                    stop_event.wait(wait_s)
                else:
                    self._sleep_fn(wait_s)

        return self.metrics


__all__ = [
    "SUPPORTED_INTRADAY_RESOLUTIONS",
    "DNSEPollingConfig",
    "PollingMetrics",
    "DNSEHttpPoller",
]
