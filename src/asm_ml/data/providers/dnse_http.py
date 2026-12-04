"""Bounded HTTPS client for the DNSE OpenAPI host.

The transport is injectable for synthetic tests. Redirects are rejected by the
stdlib transport so signed credentials cannot be forwarded to another host.
"""

from __future__ import annotations

import json
import socket
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from asm_ml.core.errors import ProviderError, ProviderTimeoutError, ProviderUnavailableError
from asm_ml.data.providers.dnse_auth import DNSECredentials, build_auth_headers


DNSE_API_ORIGIN = "https://openapi.dnse.com.vn"
DNSE_API_HOST = "openapi.dnse.com.vn"
DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_RESPONSE_BYTES = 2_000_000
DEFAULT_MAX_RETRIES = 2
DEFAULT_LOCAL_MINIMUM_INTERVAL_SECONDS = 1.0

Transport = Callable[[str, Mapping[str, str], float, int], tuple[int, Mapping[str, str], bytes]]


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _stdlib_transport(
    url: str,
    headers: Mapping[str, str],
    timeout: float,
    max_response_bytes: int,
) -> tuple[int, Mapping[str, str], bytes]:
    request = Request(url, headers=dict(headers), method="GET")
    opener = build_opener(_NoRedirect())
    try:
        response = opener.open(request, timeout=timeout)
    except HTTPError as exc:
        # HTTPError owns a response handle too. Release it on both a bounded
        # successful read and a read failure, just like the normal response.
        with exc:
            body = exc.read(max_response_bytes + 1)
            return exc.code, exc.headers, body
    with response:
        body = response.read(max_response_bytes + 1)
        return response.status, response.headers, body


def _retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        try:
            parsed = parsedate_to_datetime(str(raw))
            if parsed.tzinfo is None:
                return None
            return max(0.0, (parsed.astimezone(timezone.utc) - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


class DNSEHttpClient:
    """A single-host, authenticated GET client with bounded retries/timeouts."""

    def __init__(
        self,
        credentials: DNSECredentials | None = None,
        *,
        transport: Transport | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        max_retries: int = DEFAULT_MAX_RETRIES,
        local_minimum_interval_seconds: float = DEFAULT_LOCAL_MINIMUM_INTERVAL_SECONDS,
        max_retry_delay_seconds: float = 8.0,
        api_version: str = "2026-07-23",
        now_fn: Callable[[], datetime] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.credentials = credentials or DNSECredentials.from_environment()
        if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= 60:
            raise ValueError("timeout_seconds must be > 0 and <= 60")
        if type(max_response_bytes) is not int or not 1 <= max_response_bytes <= 20_000_000:
            raise ValueError("max_response_bytes must be between 1 and 20000000")
        if type(max_retries) is not int or not 0 <= max_retries <= 3:
            raise ValueError("max_retries must be between 0 and 3")
        if (type(local_minimum_interval_seconds) not in (int, float)
                or not 0 <= local_minimum_interval_seconds <= 60):
            raise ValueError("local_minimum_interval_seconds must be between 0 and 60")
        if type(max_retry_delay_seconds) not in (int, float) or not 0 <= max_retry_delay_seconds <= 60:
            raise ValueError("max_retry_delay_seconds must be between 0 and 60")
        self.timeout_seconds = float(timeout_seconds)
        self.max_response_bytes = max_response_bytes
        self.max_retries = max_retries
        self.local_minimum_interval_seconds = float(local_minimum_interval_seconds)
        self.max_retry_delay_seconds = float(max_retry_delay_seconds)
        self.api_version = api_version
        self.transport = transport or _stdlib_transport
        self.now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self.monotonic_fn = monotonic_fn or time.monotonic
        self.sleep_fn = sleep_fn or time.sleep
        self._last_request_started: float | None = None

    def _wait_for_local_rate_limit(self) -> None:
        if self._last_request_started is None:
            return
        elapsed = self.monotonic_fn() - self._last_request_started
        remaining = self.local_minimum_interval_seconds - elapsed
        if remaining > 0:
            self.sleep_fn(remaining)

    @staticmethod
    def _validate_url(url: str, request_target: str) -> None:
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or parsed.hostname != DNSE_API_HOST
                or parsed.username is not None or parsed.password is not None
                or parsed.fragment):
            raise ProviderError(
                "DNSE_URL_REJECTED", "DNSE requests must use the configured HTTPS API host.",
                provider_id="dnse",
            )
        exact_target = parsed.path or "/"
        if parsed.query:
            exact_target += "?" + parsed.query
        if exact_target != request_target:
            raise ProviderError(
                "DNSE_SIGNED_TARGET_MISMATCH",
                "The signed request target must exactly match the outgoing URL.",
                provider_id="dnse",
            )

    def get_json(self, url: str, request_target: str) -> object:
        self._validate_url(url, request_target)
        last_network_error = False
        for attempt in range(self.max_retries + 1):
            self._wait_for_local_rate_limit()
            self._last_request_started = self.monotonic_fn()
            # Validation above binds the full outgoing path+query to this URL.
            # DNSE's canonical signing target is the URL path only.
            signing_path = urlsplit(url).path or "/"
            # Retry attempts receive fresh Date/nonce/signature values.
            headers = build_auth_headers(
                self.credentials, "GET", signing_path, now=self.now_fn(),
                api_version=self.api_version,
            )
            try:
                status, response_headers, body = self.transport(
                    url, headers, self.timeout_seconds, self.max_response_bytes
                )
            except (TimeoutError, socket.timeout):
                if attempt < self.max_retries:
                    self.sleep_fn(min(0.5 * (2 ** attempt), self.max_retry_delay_seconds))
                    continue
                raise ProviderTimeoutError(provider_id="dnse") from None
            except URLError as exc:
                if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                    if attempt < self.max_retries:
                        self.sleep_fn(min(0.5 * (2 ** attempt), self.max_retry_delay_seconds))
                        continue
                    raise ProviderTimeoutError(provider_id="dnse") from None
                last_network_error = True
                if attempt < self.max_retries:
                    self.sleep_fn(min(0.5 * (2 ** attempt), self.max_retry_delay_seconds))
                    continue
                raise ProviderUnavailableError(provider_id="dnse") from None
            except OSError:
                last_network_error = True
                if attempt < self.max_retries:
                    self.sleep_fn(min(0.5 * (2 ** attempt), self.max_retry_delay_seconds))
                    continue
                raise ProviderUnavailableError(provider_id="dnse") from None

            if not isinstance(body, bytes):
                raise ProviderError(
                    "DNSE_TRANSPORT_INVALID", "DNSE transport returned an invalid body.",
                    provider_id="dnse",
                )
            if len(body) > self.max_response_bytes:
                raise ProviderError(
                    "DNSE_RESPONSE_TOO_LARGE", "DNSE response exceeded the configured size limit.",
                    provider_id="dnse",
                )
            if status == 429:
                if attempt < self.max_retries:
                    retry_after = _retry_after_seconds(response_headers)
                    fallback = min(0.5 * (2 ** attempt), self.max_retry_delay_seconds)
                    delay = fallback if retry_after is None else min(retry_after, self.max_retry_delay_seconds)
                    self.sleep_fn(delay)
                    continue
                raise ProviderError(
                    "DNSE_RATE_LIMITED", "DNSE rejected the request due to rate limiting.",
                    provider_id="dnse",
                )
            if status in (408, 504):
                if attempt < self.max_retries:
                    self.sleep_fn(min(0.5 * (2 ** attempt), self.max_retry_delay_seconds))
                    continue
                raise ProviderTimeoutError(provider_id="dnse")
            if status in (401, 403):
                code = "DNSE_AUTHENTICATION_FAILED" if status == 401 else "DNSE_PERMISSION_DENIED"
                message = (
                    "DNSE rejected authentication for this request."
                    if status == 401 else
                    "DNSE denied permission for this market data request."
                )
                raise ProviderError(
                    code, message,
                    provider_id="dnse",
                )
            if status in (500, 502, 503):
                if attempt < self.max_retries:
                    self.sleep_fn(min(0.5 * (2 ** attempt), self.max_retry_delay_seconds))
                    continue
                raise ProviderUnavailableError(provider_id="dnse")
            if not 200 <= status < 300:
                raise ProviderError(
                    "DNSE_REQUEST_REJECTED", "DNSE rejected the market data request.",
                    provider_id="dnse",
                )
            try:
                return json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ProviderError(
                    "DNSE_INVALID_JSON", "DNSE returned a malformed JSON response.",
                    provider_id="dnse",
                ) from None
        if last_network_error:
            raise ProviderUnavailableError(provider_id="dnse")
        raise ProviderError(
            "DNSE_REQUEST_FAILED", "DNSE request could not be completed.", provider_id="dnse"
        )


__all__ = [
    "DNSE_API_ORIGIN", "DNSE_API_HOST", "DEFAULT_TIMEOUT_SECONDS",
    "DEFAULT_MAX_RESPONSE_BYTES", "DEFAULT_MAX_RETRIES",
    "DEFAULT_LOCAL_MINIMUM_INTERVAL_SECONDS", "DNSEHttpClient",
]
