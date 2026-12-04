"""Vendored daily OHLCV modules from ``ternlabs/vn-market-data`` v0.4.1.

Upstream source:
- Repository: https://github.com/ternlabs/vn-market-data
- Version: 0.4.1
- Commit: 89c8d55054613509b1fd9db7226bcea0b7817c03
- License: MIT (Copyright (c) 2026 Mino — see ``licenses/vn-market-data-LICENSE.txt``)

Scope vendored for ASM_MachineLearning:
- ``base.py``: DataSource interface and SourceUnavailable/SourceUnreachable errors.
- ``http.py``: Streaming byte-capped HTTP transport adapted to Python 3.12 stdlib
  with injectable transport, per-request timeout, cooperative cancellation, and
  Retry-After parsing (zero external ``httpx`` dependency).
- ``dnse.py``: DNSE Entrade daily OHLCV source (``DNSESource``) + controlled page fetch.
- ``vietcap.py``: Vietcap Trading daily OHLCV source (``VietcapSource``) + controlled page fetch.
- ``market_hours.py``: Vietnam ICT session clock and measured closure table
  (reference utility only; never replaces ASM's explicit calendar authority checks).

Excluded intentionally:
- SQLite cache/store (``db.py``, ``store.py``, ``schema.sql``) and fallback facade (``adapter.py``).
- Non-daily-OHLCV sources (``cafef.py``, ``kbs.py``, ``vndirect.py``, ``vci.py``).
"""

from .base import DataSource, NotSupported, SourceUnavailable, SourceUnreachable
from .dnse import DNSESource
from .http import (
    DEFAULT_CHUNK_BYTES,
    MAX_BYTES,
    HttpResponseStream,
    HttpTransport,
    ResponseTooLargeError,
    TransportCancelledError,
    TransportDeadlineUnsupportedError,
    TransportError,
    TransportTimeoutError,
    get_capped,
    post_capped,
    request_capped,
    stdlib_stream_transport,
)
from .vietcap import VietcapSource

VENDORED_VERSION = "0.4.1"
VENDORED_COMMIT = "89c8d55054613509b1fd9db7226bcea0b7817c03"

__all__ = [
    "VENDORED_VERSION",
    "VENDORED_COMMIT",
    "DataSource",
    "NotSupported",
    "SourceUnavailable",
    "SourceUnreachable",
    "DEFAULT_CHUNK_BYTES",
    "MAX_BYTES",
    "HttpResponseStream",
    "HttpTransport",
    "ResponseTooLargeError",
    "TransportCancelledError",
    "TransportDeadlineUnsupportedError",
    "TransportError",
    "TransportTimeoutError",
    "get_capped",
    "post_capped",
    "request_capped",
    "stdlib_stream_transport",
    "DNSESource",
    "VietcapSource",
]
