"""Streaming byte-capped HTTP transport with timeout and cooperative cancellation.

Adapted from ``ternlabs/vn-market-data`` v0.4.1 ``sources/http.py`` (commit
``89c8d55054613509b1fd9db7226bcea0b7817c03``), MIT License, Copyright (c) 2026 Mino.

Changes for ASM_MachineLearning B7 transport controls:
- Uses Python 3.12 stdlib ``urllib.request`` as default transport (no ``httpx`` required),
  with redirects disabled so requests cannot silently leave the configured host.
- Supports injectable ``HttpTransport`` for offline mock/fake testing.
- Enforces ``max_bytes`` chunk-by-chunk during streaming before buffering full bodies.
- Checks cooperative cancellation before/after every read, including final EOF.
- An absolute monotonic deadline requires an explicit deadline-aware transport
  and response-reader contract. Legacy urllib cannot guarantee a total bound on
  DNS, headers or blocking reads, so that path fails closed before dispatch when
  a deadline is requested. Socket idle timeouts alone are not total deadlines.
- Extracts numeric or HTTP-date ``Retry-After`` delays for caller-controlled retries.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json as json_module
from math import isfinite
import socket
from time import monotonic
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .base import SourceUnavailable, SourceUnreachable

MAX_BYTES = 8 * 1024 * 1024
DEFAULT_CHUNK_BYTES = 8192


class TransportError(SourceUnreachable):
    """Base transport-layer failure without leaking raw upstream bodies."""


class TransportTimeoutError(TransportError):
    """A transport call exceeded its explicit per-request timeout."""


class TransportCancelledError(TransportError):
    """A transport call was cancelled cooperatively before or during streaming."""


class TransportDeadlineUnsupportedError(TransportError):
    """The transport cannot commit to an absolute total-operation deadline."""


class ResponseTooLargeError(SourceUnavailable):
    """A streamed response exceeded its explicit byte cap before full buffering."""


class HttpResponseStream(Protocol):
    """Minimal streaming HTTP response interface for real and fake transports."""

    status_code: int
    headers: Mapping[str, str]

    def __enter__(self) -> HttpResponseStream: ...

    def __exit__(self, exc_type, exc, tb) -> bool | None: ...

    def iter_bytes(self, chunk_size: int = DEFAULT_CHUNK_BYTES) -> Iterator[bytes]: ...


HttpTransport = Callable[
    [str, str, Mapping[str, str], bytes | None, float],
    HttpResponseStream,
]


class DeadlineHttpResponseStream(HttpResponseStream, Protocol):
    """Trusted synchronous reader with a bounded open/read/cleanup lifecycle.

    ``read_chunk`` must return bytes (empty at EOF) or raise before the supplied
    absolute deadline, even under a slow trickle. ``timeout`` is the remaining
    per-read limit, not permission to extend ``deadline``. Entry and cleanup
    must be nonblocking. Merely adding a method to an unbounded real transport
    does not establish this guarantee; no OS preemption is provided here.
    """

    def read_chunk(self, chunk_size: int, *, timeout: float, deadline: float,
                   monotonic_fn: Callable[[], float]) -> bytes: ...


class DeadlineHttpTransport(Protocol):
    """Explicit capability; all opening/DNS/headers work obeys the deadline."""

    def open_with_deadline(self, method: str, url: str, headers: Mapping[str, str],
                           body: bytes | None, timeout: float, *, deadline: float,
                           monotonic_fn: Callable[[], float]) -> DeadlineHttpResponseStream: ...


@dataclass(frozen=True, slots=True)
class CappedHttpResponse:
    """Bounded HTTP response with status, body, byte count, and Retry-After."""

    status_code: int
    body: bytes
    response_bytes: int
    retry_after_seconds: float | None = None


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _UrllibResponseStream:
    """Wrap a stdlib ``urllib`` response in ``HttpResponseStream``."""

    def __init__(self, status_code: int, headers: Mapping[str, str], handle) -> None:
        self.status_code = status_code
        self.headers = {str(k): str(v) for k, v in headers.items()} if headers else {}
        self._handle = handle

    def __enter__(self) -> _UrllibResponseStream:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._handle is not None:
            self._handle.close()
        return False

    def iter_bytes(self, chunk_size: int = DEFAULT_CHUNK_BYTES) -> Iterator[bytes]:
        if self._handle is None:
            return
        while True:
            chunk = self._handle.read(chunk_size)
            if not chunk:
                break
            yield chunk


def stdlib_stream_transport(
    method: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
    timeout: float,
) -> HttpResponseStream:
    """Legacy idle-timeout transport, without a hard total-deadline guarantee."""
    request = Request(url, data=body, headers=dict(headers), method=method)
    opener = build_opener(_NoRedirect())
    try:
        response = opener.open(request, timeout=timeout)
    except HTTPError as exc:
        return _UrllibResponseStream(exc.code, exc.headers, exc)
    except (TimeoutError, socket.timeout):
        raise TransportTimeoutError("HTTP request timed out.") from None
    except URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)):
            raise TransportTimeoutError("HTTP request timed out.") from None
        raise TransportError("HTTP transport request failed.") from None
    except OSError:
        raise TransportError("HTTP transport request failed.") from None
    return _UrllibResponseStream(response.status, response.headers, response)


def _with_query(url: str, params: Mapping[str, object] | None) -> str:
    if not params:
        return url
    parts = urlsplit(url)
    query = urlencode(params, doseq=True)
    combined = f"{parts.query}&{query}" if parts.query else query
    return urlunsplit((parts.scheme, parts.netloc, parts.path, combined, parts.fragment))


def parse_retry_after_seconds(
    headers: Mapping[str, str] | None,
    *,
    now_fn: Callable[[], datetime] | None = None,
) -> float | None:
    """Parse HTTP ``Retry-After`` seconds or RFC 9110 date into a finite delay."""
    if not headers:
        return None
    raw = None
    for key, value in headers.items():
        if str(key).lower() == "retry-after":
            raw = value
            break
    if raw is None:
        return None
    try:
        delay = float(raw)
        return max(0.0, delay) if isfinite(delay) else None
    except (TypeError, ValueError):
        try:
            parsed = parsedate_to_datetime(str(raw))
            if parsed.tzinfo is None:
                return None
            current = (now_fn or (lambda: datetime.now(timezone.utc)))()
            delay = (parsed.astimezone(timezone.utc) - current.astimezone(timezone.utc)).total_seconds()
            return max(0.0, delay) if isfinite(delay) else None
        except (TypeError, ValueError, OverflowError):
            return None


@contextmanager
def _managed_stream(stream, check_limits):
    """Close on every outcome; cleanup must not replace an original failure."""
    failure = None
    try:
        check_limits()
        response = stream.__enter__()
        check_limits()
        yield response
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            stream.__exit__(type(failure) if failure is not None else None,
                            failure, failure.__traceback__ if failure is not None else None)
        except Exception:
            if failure is None:
                raise TransportError("HTTP response cleanup failed.") from None


def request_capped(
    method: str,
    url: str,
    *,
    params: Mapping[str, object] | None = None,
    json: object | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = 15.0,
    max_bytes: int = MAX_BYTES,
    what: str = "",
    transport: HttpTransport | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    chunk_size: int = DEFAULT_CHUNK_BYTES,
    now_fn: Callable[[], datetime] | None = None,
    deadline: float | None = None,
    monotonic_fn: Callable[[], float] | None = None,
) -> CappedHttpResponse:
    """Read one capped response; absolute deadlines require the explicit protocol.

    Without ``deadline``, legacy callable/iterator transports remain supported
    with cooperative cancellation and their own idle-timeout semantics only.
    Checks around calls detect contract violations but cannot preempt hostile or
    unbounded synchronous implementations. No such implementation is supplied.
    """
    try:
        valid_timeout = type(timeout) in (int, float) and isfinite(timeout) and timeout > 0
        valid_deadline = deadline is None or type(deadline) in (int, float) and isfinite(deadline)
    except (TypeError, ValueError, OverflowError):
        valid_timeout = valid_deadline = False
    if not valid_timeout:
        raise ValueError("timeout must be a positive finite number")
    if not valid_deadline:
        raise ValueError("deadline must be a finite monotonic instant")
    if monotonic_fn is not None and not callable(monotonic_fn):
        raise ValueError("monotonic_fn must be callable")
    if is_cancelled is not None and not callable(is_cancelled):
        raise ValueError("is_cancelled must be callable")
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_bytes must be a non-negative integer")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    clock = monotonic if monotonic_fn is None else monotonic_fn
    label = what or "HTTP request"

    def check_limits():
        try:
            cancelled = is_cancelled is not None and is_cancelled()
        except Exception:
            raise TransportError("The transport cancellation check failed.") from None
        if cancelled:
            raise TransportCancelledError(f"{label}: request cancelled.")
        if deadline is None:
            return float(timeout)
        try:
            instant = clock()
            valid = type(instant) in (int, float) and isfinite(instant)
            remaining = deadline - instant if valid else None
        except Exception:
            valid = False
        if not valid:
            raise TransportError("The monotonic transport clock is invalid.")
        if remaining <= 0:
            raise TransportTimeoutError(f"{label}: total deadline exceeded.")
        return min(float(timeout), remaining)

    dispatch_timeout = check_limits()
    target_url = _with_query(url, params)
    req_headers = dict(headers or {})
    req_body: bytes | None = None
    if json is not None:
        req_body = json_module.dumps(json).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")

    sender = stdlib_stream_transport if transport is None else transport
    opener = getattr(sender, "open_with_deadline", None) if deadline is not None else sender
    if deadline is not None and not callable(opener):
        raise TransportDeadlineUnsupportedError("The transport does not support an absolute total deadline.")
    try:
        # Query/body preparation also consumes the same total deadline.
        dispatch_timeout = check_limits()
        if deadline is None:
            stream_cm = opener(method, target_url, req_headers, req_body, dispatch_timeout)
        else:
            stream_cm = opener(method, target_url, req_headers, req_body, dispatch_timeout,
                               deadline=deadline, monotonic_fn=clock)
    except (TransportError, ResponseTooLargeError):
        raise
    except (TimeoutError, socket.timeout):
        raise TransportTimeoutError(f"{label}: request timed out.") from None
    except Exception:
        raise TransportError(f"{label}: transport request failed.") from None

    try:
        with _managed_stream(stream_cm, check_limits) as response:
            check_limits()
            reader = getattr(response, "read_chunk", None) if deadline is not None else None
            if deadline is not None and not callable(reader):
                raise TransportDeadlineUnsupportedError("The response reader does not support an absolute total deadline.")
            status_code = response.status_code
            retry_after = parse_retry_after_seconds(
                getattr(response, "headers", None), now_fn=now_fn
            )
            check_limits()
            if status_code != 200:
                result = CappedHttpResponse(status_code=status_code, body=b"", response_bytes=0,
                                            retry_after_seconds=retry_after)
            else:
                buf = bytearray()
                chunks = iter(response.iter_bytes(chunk_size)) if deadline is None else None
                while True:
                    read_timeout = check_limits()
                    if deadline is None:
                        try:
                            chunk = next(chunks)
                        except StopIteration:
                            check_limits()
                            break
                    else:
                        chunk = reader(chunk_size, timeout=read_timeout, deadline=deadline, monotonic_fn=clock)
                    check_limits()
                    if not isinstance(chunk, (bytes, bytearray)):
                        raise TransportError(f"{label}: transport yielded non-bytes chunk.")
                    if deadline is not None and not chunk:
                        break
                    if len(chunk) > max_bytes - len(buf):
                        raise ResponseTooLargeError(
                            f"{label}: response exceeded {max_bytes} bytes — refusing to buffer it"
                        )
                    buf += chunk
                check_limits()
                raw = bytes(buf)
                result = CappedHttpResponse(status_code=status_code, body=raw, response_bytes=len(raw),
                                            retry_after_seconds=retry_after)
        check_limits()
        return result
    except (TransportError, ResponseTooLargeError):
        raise
    except (TimeoutError, socket.timeout):
        raise TransportTimeoutError(f"{label}: response read timed out.") from None
    except Exception:
        raise TransportError(f"{label}: response stream failed.") from None


def get_capped(
    url: str,
    *,
    params: Mapping[str, object] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = 15.0,
    max_bytes: int = MAX_BYTES,
    what: str = "",
    transport: HttpTransport | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    deadline: float | None = None,
    monotonic_fn: Callable[[], float] | None = None,
) -> tuple[int, bytes]:
    """``GET url`` -> ``(status_code, body)``, reading at most ``max_bytes``."""
    result = request_capped(
        "GET",
        url,
        params=params,
        headers=headers,
        timeout=timeout,
        max_bytes=max_bytes,
        what=what,
        transport=transport,
        is_cancelled=is_cancelled,
        deadline=deadline,
        monotonic_fn=monotonic_fn,
    )
    return result.status_code, result.body


def post_capped(
    url: str,
    *,
    json: object | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = 15.0,
    max_bytes: int = MAX_BYTES,
    what: str = "",
    transport: HttpTransport | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    deadline: float | None = None,
    monotonic_fn: Callable[[], float] | None = None,
) -> tuple[int, bytes]:
    """``POST url`` with JSON body -> ``(status_code, body)``, under ``max_bytes``."""
    result = request_capped(
        "POST",
        url,
        json=json,
        headers=headers,
        timeout=timeout,
        max_bytes=max_bytes,
        what=what,
        transport=transport,
        is_cancelled=is_cancelled,
        deadline=deadline,
        monotonic_fn=monotonic_fn,
    )
    return result.status_code, result.body
