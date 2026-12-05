"""DNSE OpenAPI WebSocket real-time market data client.

Implements the verified DNSE v1/stream protocol:
- Endpoint: wss://ws-openapi.dnse.com.vn/v1/stream?encoding=json
- Welcome -> HMAC-SHA256 auth (api_key:timestamp:nonce) -> auth_success
- Application-level ping/pong keepalive (server pings every 3 min; client pongs)
- Multi-channel subscription & recovery on reconnect
- Exponential backoff reconnect & graceful shutdown via threading.Event
- Never logs API key, API secret, or raw signatures.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import hmac
import json
import logging
import threading
import time
from typing import Any

from asm_ml.core.errors import ContractError, ProviderError
from asm_ml.data.providers.dnse_auth import DNSECredentials


logger = logging.getLogger(__name__)

DNSE_WS_URL = "wss://ws-openapi.dnse.com.vn/v1/stream?encoding=json"
SUPPORTED_WS_CHANNEL_TEMPLATES = {
    "tick": "tick.G1.json",
    "top_price": "top_price.G1.json",
    "stock_info": "stock_info.G1.json",
    "ohlc": "ohlc.1.json",
    "ohlc_closed": "ohlc_closed.1.json",
    "security_definition": "security_definition.G1.json",
}
DEFAULT_WS_CHANNELS = ("tick", "top_price", "stock_info", "ohlc", "security_definition")


def build_ws_auth_payload(
    credentials: DNSECredentials,
    *,
    timestamp_sec: int | None = None,
    nonce: str | None = None,
) -> dict[str, Any]:
    """Build DNSE WebSocket HMAC-SHA256 authentication frame."""
    if not isinstance(credentials, DNSECredentials):
        raise TypeError("credentials must be DNSECredentials")
    ts = int(time.time()) if timestamp_sec is None else int(timestamp_sec)
    req_nonce = str(int(time.time() * 1_000_000)) if nonce is None else str(nonce)
    message = f"{credentials.api_key}:{ts}:{req_nonce}".encode("utf-8")
    signature = hmac.new(
        credentials.api_secret.encode("utf-8"),
        message,
        hashlib.sha256,
    ).hexdigest()
    return {
        "action": "auth",
        "api_key": credentials.api_key,
        "signature": signature,
        "timestamp": ts,
        "nonce": req_nonce,
    }


def resolve_channel_names(channels: Sequence[str], *, ohlc_resolution: str = "1") -> tuple[str, ...]:
    resolved: list[str] = []
    for name in channels:
        key = name.strip()
        if not key:
            continue
        if "." in key:
            resolved.append(key)
        elif key == "ohlc":
            resolved.append(f"ohlc.{ohlc_resolution}.json")
        elif key == "ohlc_closed":
            resolved.append(f"ohlc_closed.{ohlc_resolution}.json")
        elif key in SUPPORTED_WS_CHANNEL_TEMPLATES:
            resolved.append(SUPPORTED_WS_CHANNEL_TEMPLATES[key])
        else:
            raise ContractError(
                "UNSUPPORTED_WS_CHANNEL",
                f"Unsupported DNSE WebSocket channel alias: {key}",
                field="channels",
            )
    if not resolved:
        raise ContractError("EMPTY_WS_CHANNELS", "At least one WebSocket channel is required.", field="channels")
    return tuple(dict.fromkeys(resolved))


@dataclass(frozen=True, slots=True)
class DNSEStreamConfig:
    symbols: tuple[str, ...]
    channels: tuple[str, ...] = DEFAULT_WS_CHANNELS
    ohlc_resolution: str = "1"
    url: str = DNSE_WS_URL
    connect_timeout_seconds: float = 10.0
    auth_timeout_seconds: float = 15.0
    recv_timeout_seconds: float = 1.0
    max_reconnects: int = 5
    base_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 30.0
    duration_seconds: float | None = None

    def __post_init__(self) -> None:
        if not self.symbols:
            raise ContractError("INVALID_STREAM_CONFIG", "At least one symbol is required.", field="symbols")
        cleaned = tuple(s.strip().upper() for s in self.symbols)
        if any(not s for s in cleaned) or len(set(cleaned)) != len(cleaned):
            raise ContractError("INVALID_STREAM_CONFIG", "Symbols must be unique non-empty uppercase strings.", field="symbols")
        object.__setattr__(self, "symbols", cleaned)
        if not self.url.startswith("wss://"):
            raise ContractError("INVALID_STREAM_URL", "DNSE WebSocket URL must use wss://.", field="url")
        if self.connect_timeout_seconds <= 0 or self.auth_timeout_seconds <= 0 or self.recv_timeout_seconds <= 0:
            raise ContractError("INVALID_STREAM_TIMEOUT", "Timeouts must be positive.")
        if self.max_reconnects < 0:
            raise ContractError("INVALID_STREAM_CONFIG", "max_reconnects must be non-negative.")


@dataclass
class StreamMetrics:
    connect_attempts: int = 0
    auth_succeeded: int = 0
    auth_failed: int = 0
    subscriptions_confirmed: list[str] = field(default_factory=list)
    pings_received: int = 0
    pongs_sent: int = 0
    messages_received: int = 0
    reconnect_count: int = 0
    rate_limit_errors: int = 0
    transport_latencies_ms: list[float] = field(default_factory=list)
    rate_limit_info: dict[str, Any] = field(default_factory=dict)
    last_error_code: str | None = None


def _default_ws_connector(url: str, timeout: float):
    from websockets.sync.client import connect

    return connect(url, open_timeout=timeout, ping_interval=None)


class DNSEWebSocketClient:
    """Managed synchronous WebSocket client for DNSE OpenAPI v1/stream."""

    def __init__(
        self,
        credentials: DNSECredentials,
        config: DNSEStreamConfig,
        *,
        connector: Callable[[str, float], Any] | None = None,
        now_fn: Callable[[], datetime] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.credentials = credentials
        self.config = config
        self.channel_names = resolve_channel_names(config.channels, ohlc_resolution=config.ohlc_resolution)
        self._connector = connector or _default_ws_connector
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._sleep_fn = sleep_fn or time.sleep
        self.metrics = StreamMetrics()
        self._nonce_counter = 0

    def _next_nonce(self) -> str:
        self._nonce_counter += 1
        base = int(self._now_fn().timestamp() * 1_000_000)
        return str(base + self._nonce_counter)

    def _build_subscribe_payload(self) -> dict[str, Any]:
        return {
            "action": "subscribe",
            "channels": [
                {"name": channel_name, "symbols": list(self.config.symbols)}
                for channel_name in self.channel_names
            ],
        }

    def _build_unsubscribe_payload(self) -> dict[str, Any]:
        return {
            "action": "unsubscribe",
            "channels": [
                {"name": channel_name, "symbols": list(self.config.symbols)}
                for channel_name in self.channel_names
            ],
        }

    def run(
        self,
        on_message: Callable[[dict[str, Any], datetime], None],
        *,
        stop_event: threading.Event | None = None,
    ) -> StreamMetrics:
        """Connect, authenticate, subscribe, stream frames, and reconnect until stopped."""
        stop = stop_event or threading.Event()
        deadline = (
            time.monotonic() + self.config.duration_seconds
            if self.config.duration_seconds is not None
            else None
        )
        attempt = 0

        while not stop.is_set():
            if deadline is not None and time.monotonic() >= deadline:
                break

            self.metrics.connect_attempts += 1
            if attempt > 0:
                self.metrics.reconnect_count += 1
                backoff = min(
                    self.config.base_backoff_seconds * (2 ** (attempt - 1)),
                    self.config.max_backoff_seconds,
                )
                logger.info("Reconnecting DNSE WebSocket attempt=%d backoff=%.2fs", attempt, backoff)
                if stop_event is not None and self._sleep_fn is time.sleep:
                    stop_event.wait(backoff)
                else:
                    self._sleep_fn(backoff)
                if stop.is_set() or (deadline is not None and time.monotonic() >= deadline):
                    break

            try:
                t0 = time.monotonic()
                with self._connector(self.config.url, self.config.connect_timeout_seconds) as ws:
                    connect_ms = (time.monotonic() - t0) * 1000.0
                    self.metrics.transport_latencies_ms.append(connect_ms)

                    # 1. Wait for welcome frame
                    raw_welcome = ws.recv(timeout=self.config.auth_timeout_seconds)
                    welcome = json.loads(raw_welcome) if isinstance(raw_welcome, (str, bytes)) else raw_welcome
                    if not isinstance(welcome, dict) or welcome.get("action") != "welcome":
                        raise ProviderError(
                            "DNSE_WS_UNEXPECTED_WELCOME",
                            "DNSE WebSocket did not return expected welcome frame.",
                            provider_id="dnse",
                        )

                    # 2. Authenticate with fresh HMAC-SHA256 signature & nonce
                    t_auth = time.monotonic()
                    ts_sec = int(self._now_fn().timestamp())
                    auth_frame = build_ws_auth_payload(
                        self.credentials,
                        timestamp_sec=ts_sec,
                        nonce=self._next_nonce(),
                    )
                    ws.send(json.dumps(auth_frame))
                    raw_auth = ws.recv(timeout=self.config.auth_timeout_seconds)
                    auth_resp = json.loads(raw_auth) if isinstance(raw_auth, (str, bytes)) else raw_auth
                    auth_ms = (time.monotonic() - t_auth) * 1000.0
                    self.metrics.transport_latencies_ms.append(auth_ms)

                    if not isinstance(auth_resp, dict) or auth_resp.get("action") != "auth_success":
                        self.metrics.auth_failed += 1
                        self.metrics.last_error_code = "DNSE_WS_AUTH_FAILED"
                        raise ProviderError(
                            "DNSE_WS_AUTH_FAILED",
                            "DNSE WebSocket rejected authentication.",
                            provider_id="dnse",
                        )

                    self.metrics.auth_succeeded += 1
                    if isinstance(auth_resp.get("rate_limit"), dict):
                        self.metrics.rate_limit_info = dict(auth_resp["rate_limit"])
                    logger.info(
                        "DNSE WebSocket authenticated channels=%d symbols=%d",
                        len(self.channel_names),
                        len(self.config.symbols),
                    )

                    # 3. Subscribe configured channels (recovered cleanly on every reconnect)
                    ws.send(json.dumps(self._build_subscribe_payload()))
                    attempt = 0

                    # 4. Consume frames until stop/deadline/disconnect
                    while not stop.is_set():
                        remaining = self.config.recv_timeout_seconds
                        if deadline is not None:
                            left = deadline - time.monotonic()
                            if left <= 0:
                                break
                            remaining = min(remaining, max(0.05, left))
                        try:
                            raw_msg = ws.recv(timeout=remaining)
                        except TimeoutError:
                            continue

                        recv_at = self._now_fn().astimezone(timezone.utc)
                        if isinstance(raw_msg, bytes):
                            raw_msg = raw_msg.decode("utf-8", errors="replace")
                        try:
                            parsed = json.loads(raw_msg) if isinstance(raw_msg, str) else raw_msg
                        except json.JSONDecodeError:
                            logger.warning("Ignoring malformed JSON frame from DNSE WebSocket")
                            continue

                        if not isinstance(parsed, dict):
                            continue

                        action = parsed.get("action")
                        if action == "ping":
                            self.metrics.pings_received += 1
                            ws.send(json.dumps({"action": "pong"}))
                            self.metrics.pongs_sent += 1
                            continue
                        if action == "subscribed":
                            ch = str(parsed.get("channel") or "")
                            if ch and ch not in self.metrics.subscriptions_confirmed:
                                self.metrics.subscriptions_confirmed.append(ch)
                            logger.info("DNSE WebSocket subscribed channel=%s status=%s", ch, parsed.get("status"))
                            continue
                        if action == "connection_expired":
                            logger.info("DNSE WebSocket session expired (8h cap); triggering reconnect")
                            raise ConnectionResetError("connection_expired")
                        if action == "error":
                            err_code = str(parsed.get("code") or parsed.get("error") or "WS_ERROR")
                            if "rate" in err_code.lower() or "429" in err_code:
                                self.metrics.rate_limit_errors += 1
                            self.metrics.last_error_code = err_code
                            logger.warning("DNSE WebSocket error frame code=%s", err_code)
                            continue

                        self.metrics.messages_received += 1
                        on_message(parsed, recv_at)

                    # Graceful unsubscribe on normal stop
                    try:
                        ws.send(json.dumps(self._build_unsubscribe_payload()))
                    except Exception:
                        pass
                    break

            except ProviderError as exc:
                if exc.code == "DNSE_WS_AUTH_FAILED":
                    logger.error("DNSE WebSocket authentication failed; aborting reconnect loop.")
                    raise
                self.metrics.last_error_code = exc.code
                attempt += 1
                if attempt > self.config.max_reconnects:
                    raise
            except KeyboardInterrupt:
                logger.info("DNSE WebSocket interrupted; shutting down gracefully.")
                break
            except Exception as exc:
                self.metrics.last_error_code = type(exc).__name__
                logger.warning("DNSE WebSocket disconnected (%s)", type(exc).__name__)
                attempt += 1
                if attempt > self.config.max_reconnects:
                    logger.error("DNSE WebSocket exhausted max_reconnects=%d", self.config.max_reconnects)
                    break

        return self.metrics


__all__ = [
    "DNSE_WS_URL",
    "SUPPORTED_WS_CHANNEL_TEMPLATES",
    "DEFAULT_WS_CHANNELS",
    "build_ws_auth_payload",
    "resolve_channel_names",
    "DNSEStreamConfig",
    "StreamMetrics",
    "DNSEWebSocketClient",
]
