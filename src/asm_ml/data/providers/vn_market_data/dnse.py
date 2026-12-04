"""DNSE Entrade daily OHLCV source — vendored and adapted for ASM B7 controls.

Vendored from ``ternlabs/vn-market-data`` v0.4.1 ``sources/dnse.py`` (commit
``89c8d55054613509b1fd9db7226bcea0b7817c03``), MIT License, Copyright (c) 2026 Mino.

Changes for ASM_MachineLearning:
- Uses vendored stdlib/injectable ``http.request_capped`` instead of ``httpx``.
- Adds injectable ``transport`` and ``fetch_ohlcv_window`` so controlled callers
  enforce per-call timeout, streaming byte cap, cooperative cancellation,
  explicit date-window pagination, and caller-managed retries.
- Daily OHLCV only (intraday ``get_index_live`` is outside ASM Daily scope).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, DecimalException
from base64 import b64encode
from hashlib import sha256
import json
import logging

from .base import DataSource, SourceUnavailable
from .http import (
    MAX_BYTES,
    HttpTransport,
    ResponseTooLargeError,
    TransportError,
    request_capped,
)

log = logging.getLogger(__name__)

_BASE = "https://services.entrade.com.vn/chart-api/v2/ohlcs"
_HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
_VN_TZ = timezone(timedelta(hours=7))
_TIMEOUT = 15.0
_FIELDS = {"t": "date", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}


def _bar_date(v) -> str | None:
    """Unix seconds -> Vietnam trading date (ISO), or None when invalid."""
    if isinstance(v, bool) or not isinstance(v, (int, float, Decimal)):
        return None
    try:
        return datetime.fromtimestamp(float(v), tz=_VN_TZ).date().isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _epoch(iso: str) -> int:
    """An explicit ISO date; malformed bounds never fall back to today's clock."""
    session = date.fromisoformat(iso)
    return int(datetime.combine(session, datetime.min.time(), timezone.utc).timestamp())


def _parse_dnse_ohlcv_body(body: bytes, *, is_index: bool, symbol: str) -> list[dict]:
    """Project wire cells without scaling, sorting, dropping or filling them.

    Exact response bytes are retained as one shared immutable base64 string.
    Row positions, cell presence and malformed observations remain inspectable;
    this parser does not certify source units, symbol mapping or data quality.
    """
    body_evidence = {
        "parser_version": "raw_fidelity_v1", "provider_source": "dnse",
        "requested_symbol": symbol, "symbol_mapping_verified": False,
        "response_body_sha256": sha256(body).hexdigest(),
        "original_body_base64": b64encode(body).decode("ascii"),
    }
    duplicate_keys = []

    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                duplicate_keys.append(key)
            result[key] = value
        return result

    def diagnostic(code, payload=None):
        return [{
            "date": None,
            "_raw_evidence": {
                **body_evidence, "record_kind": "RESPONSE_DIAGNOSTIC",
                "source_series_index": 0, "source_bar_index": None,
                "source_symbol": None, "source_timestamp": None, "source_values": {},
                "field_presence": {key: "MISSING" for key in _FIELDS},
                "field_states": {key: "MISSING" for key in _FIELDS},
                "parse_issues": (code,), "source_payload": payload,
            },
        }]

    try:
        j = json.loads(body, parse_float=Decimal, parse_constant=Decimal, object_pairs_hook=object_pairs)
    except (ValueError, UnicodeError, RecursionError, DecimalException):
        return diagnostic("MALFORMED_JSON")
    if duplicate_keys:
        return diagnostic("DUPLICATE_JSON_KEYS", j)
    if not isinstance(j, dict):
        return diagnostic("INVALID_PAYLOAD_SHAPE", j)
    arrays = {key: value for key in _FIELDS if isinstance(value := j.get(key), list)}
    issues = [f"INVALID_OR_MISSING_ARRAY:{key}" for key in _FIELDS if key not in arrays]
    if "symbol" in j and j["symbol"] != symbol:
        issues.append("SOURCE_SYMBOL_MISMATCH")
    lengths = {key: len(value) for key, value in arrays.items()}
    if len(set(lengths.values())) > 1:
        issues.append("ARRAY_LENGTH_MISMATCH")
    count = max(lengths.values(), default=0)
    if not count:
        return diagnostic(issues[0] if issues else "EMPTY_SOURCE_RESPONSE", j)
    out: list[dict] = []
    for i in range(count):
        values = {key: value[i] for key, value in arrays.items() if i < len(value)}
        presence = {key: ("MISSING" if key not in values else "NULL" if values[key] is None else "PRESENT") for key in _FIELDS}
        states = dict(presence)
        row_issues = list(issues)
        for key, value in values.items():
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float, Decimal))
                                      or not Decimal(str(value)).is_finite()):
                states[key] = "INVALID"
                row_issues.append(f"INVALID_SOURCE_VALUE:{key}")
        bar_day = _bar_date(values.get("t"))
        if bar_day is None:
            row_issues.append("INVALID_OR_MISSING_TIMESTAMP")
            if presence["t"] == "PRESENT":
                states["t"] = "INVALID"
        out.append({
            "date": bar_day, **{name: values.get(key) for key, name in _FIELDS.items() if key != "t"},
            "_raw_evidence": {
                **body_evidence, "record_kind": "BAR_OBSERVATION",
                "source_series_index": 0, "source_bar_index": i,
                "source_symbol": j.get("symbol"), "source_timestamp": values.get("t"),
                "source_values": values, "field_presence": presence, "field_states": states,
                "source_array_lengths": lengths, "parse_issues": tuple(row_issues),
            },
        })
    return out


class DNSESource(DataSource):
    name = "dnse"

    def __init__(self, *, transport: HttpTransport | None = None) -> None:
        self._transport = transport

    def fetch_ohlcv_window(
        self,
        symbol: str,
        start: str,
        end: str,
        *,
        is_index: bool = False,
        timeout: float = _TIMEOUT,
        max_bytes: int = MAX_BYTES,
        is_cancelled: Callable[[], bool] | None = None,
        deadline: float | None = None,
        monotonic_fn: Callable[[], float] | None = None,
    ) -> tuple[int, list[dict], int, float | None]:
        """Single bounded HTTP fetch returning ``(status, rows, response_bytes, retry_after)``."""
        symbol = symbol.strip().upper()
        if not symbol:
            raise ValueError("an explicit symbol is required")
        kind = "index" if is_index else "stock"
        frm = _epoch(start)
        to = _epoch(end) + 86400
        if frm >= to:
            raise ValueError("start must not be after end")
        params = {"from": frm, "to": to, "symbol": symbol, "resolution": "1D"}
        response = request_capped(
            "GET",
            f"{_BASE}/{kind}",
            params=params,
            headers=_HEADERS,
            timeout=timeout,
            max_bytes=max_bytes,
            what=f"dnse {symbol} OHLCV",
            transport=self._transport,
            is_cancelled=is_cancelled,
            deadline=deadline,
            monotonic_fn=monotonic_fn,
        )
        if response.status_code != 200:
            return response.status_code, [], response.response_bytes, response.retry_after_seconds
        rows = _parse_dnse_ohlcv_body(response.body, is_index=is_index, symbol=symbol)
        return response.status_code, rows, response.response_bytes, response.retry_after_seconds

    def get_ohlcv(
        self, symbol: str, start: str, end: str, *, is_index: bool = False
    ) -> list[dict]:
        try:
            status, rows, _, _ = self.fetch_ohlcv_window(
                symbol, start, end, is_index=is_index
            )
        except (TransportError, ResponseTooLargeError):
            raise SourceUnavailable(symbol) from None
        if status == 429 or status >= 500:
            log.warning("dnse: %s OHLCV HTTP %s — unavailable", symbol, status)
            raise SourceUnavailable(symbol)
        if status != 200:
            log.warning("dnse: %s OHLCV HTTP %s — no data", symbol, status)
            return []
        return rows
