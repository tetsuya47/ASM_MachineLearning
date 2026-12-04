"""Vietcap Trading daily OHLCV source — vendored and adapted for ASM B7 controls.

Vendored from ``ternlabs/vn-market-data`` v0.4.1 ``sources/vietcap.py`` (commit
``89c8d55054613509b1fd9db7226bcea0b7817c03``), MIT License, Copyright (c) 2026 Mino.

Changes for ASM_MachineLearning:
- Daily OHLCV scope only (excludes board, IQ statements, corporate actions, and
  ``vci.py``/``vnstock`` imports; inlines 6-line ``_num`` helper).
- Uses vendored stdlib/injectable ``http.request_capped`` instead of ``httpx``.
- Adds injectable ``transport`` and single-attempt ``fetch_ohlcv_window`` so
  ``ControlledDailyProvider`` exclusively enforces per-call timeout, streaming
  byte cap, cooperative cancellation, date-window pagination, pacing, and retries.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, DecimalException
from base64 import b64encode
from hashlib import sha256
import json
import logging

from .base import DataSource, SourceUnavailable, SourceUnreachable
from .http import (
    MAX_BYTES,
    HttpTransport,
    ResponseTooLargeError,
    TransportError,
    request_capped,
)

log = logging.getLogger(__name__)

_TRADING = "https://trading.vietcap.com.vn/api"
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
    "Referer": "https://trading.vietcap.com.vn/",
    "Origin": "https://trading.vietcap.com.vn/",
}
_TIMEOUT = 6.0
_VN_TZ = timezone(timedelta(hours=7))
_FIELDS = {"t": "date", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}

# Wire names Vietcap's chart endpoint files index candles under.
# Preserved from upstream v0.4.1; ASM still requires explicit mapping evidence
# before any real dataset acceptance (B10).
_INDEX_SYMBOLS = {
    "VNI": "VNINDEX",
    "HNX": "HNXIndex",
    "HNXINDEX": "HNXIndex",
    "UPCOM": "HNXUpcomIndex",
    "UPCOMINDEX": "HNXUpcomIndex",
    "HNXUPCOMINDEX": "HNXUpcomIndex",
}


def _bar_date(v) -> str | None:
    """Unix seconds (served as int or numeric string) -> Vietnam date (ISO)."""
    if isinstance(v, bool):
        return None
    try:
        return datetime.fromtimestamp(float(v), tz=_VN_TZ).date().isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _parse_vietcap_ohlcv_body(
    body: bytes, *, d0: date, d1: date, is_index: bool, symbol: str,
    wire_symbol: str | None = None,
) -> list[dict]:
    """Keep wire values and source order, including malformed/out-of-window bars.

    Mapping aliases remain unverified request metadata, never evidence that a
    returned series is the requested canonical instrument. Exact bytes are
    retained as a shared immutable string for downstream validation/lineage.
    """
    body_evidence = {
        "parser_version": "raw_fidelity_v1", "provider_source": "vietcap",
        "requested_symbol": symbol, "requested_wire_symbol": wire_symbol or symbol,
        "symbol_mapping_verified": False,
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

    def diagnostic(code, payload=None, series_index=None):
        return {
            "date": None,
            "_raw_evidence": {
                **body_evidence, "record_kind": "RESPONSE_DIAGNOSTIC",
                "source_series_index": series_index, "source_bar_index": None,
                "source_symbol": None, "source_timestamp": None, "source_values": {},
                "field_presence": {key: "MISSING" for key in _FIELDS},
                "field_states": {key: "MISSING" for key in _FIELDS},
                "parse_issues": (code,), "source_payload": payload,
            },
        }

    try:
        j = json.loads(body, parse_float=Decimal, parse_constant=Decimal, object_pairs_hook=object_pairs)
    except (ValueError, UnicodeError, RecursionError, DecimalException):
        return [diagnostic("MALFORMED_JSON")]
    if duplicate_keys:
        return [diagnostic("DUPLICATE_JSON_KEYS", j)]
    if not isinstance(j, list):
        return [diagnostic("INVALID_PAYLOAD_SHAPE", j)]
    if not j:
        return [diagnostic("EMPTY_SOURCE_RESPONSE", j)]
    lo, hi = d0.isoformat(), d1.isoformat()
    out: list[dict] = []
    for series_index, series in enumerate(j):
        if not isinstance(series, dict):
            out.append(diagnostic("INVALID_SERIES_SHAPE", series, series_index))
            continue
        arrays = {key: value for key in _FIELDS if isinstance(value := series.get(key), list)}
        issues = [f"INVALID_OR_MISSING_ARRAY:{key}" for key in _FIELDS if key not in arrays]
        if series.get("symbol") != (wire_symbol or symbol):
            issues.append("SOURCE_SYMBOL_MISMATCH" if "symbol" in series else "SOURCE_SYMBOL_MISSING")
        lengths = {key: len(value) for key, value in arrays.items()}
        if len(set(lengths.values())) > 1:
            issues.append("ARRAY_LENGTH_MISMATCH")
        count = max(lengths.values(), default=0)
        if not count:
            out.append(diagnostic(issues[0] if issues else "EMPTY_SOURCE_SERIES", series, series_index))
            continue
        for i in range(count):
            values = {key: value[i] for key, value in arrays.items() if i < len(value)}
            presence = {key: ("MISSING" if key not in values else "NULL" if values[key] is None else "PRESENT") for key in _FIELDS}
            states = dict(presence)
            row_issues = list(issues)
            for key, value in values.items():
                numeric_string_timestamp = key == "t" and isinstance(value, str)
                if value is not None and not numeric_string_timestamp and (
                    isinstance(value, bool) or not isinstance(value, (int, float, Decimal))
                    or not Decimal(str(value)).is_finite()
                ):
                    states[key] = "INVALID"
                    row_issues.append(f"INVALID_SOURCE_VALUE:{key}")
            bar = _bar_date(values.get("t"))
            if bar is None:
                row_issues.append("INVALID_OR_MISSING_TIMESTAMP")
                if presence["t"] == "PRESENT":
                    states["t"] = "INVALID"
            elif not lo <= bar <= hi:
                row_issues.append("SOURCE_DATE_OUTSIDE_REQUEST")
            out.append({
                "date": bar, **{name: values.get(key) for key, name in _FIELDS.items() if key != "t"},
                "_raw_evidence": {
                    **body_evidence, "record_kind": "BAR_OBSERVATION",
                    "source_series_index": series_index, "source_bar_index": i,
                    "source_symbol": series.get("symbol"), "source_timestamp": values.get("t"),
                    "source_values": values, "field_presence": presence, "field_states": states,
                    "source_array_lengths": lengths, "parse_issues": tuple(row_issues),
                },
            })
    return out


class VietcapSource(DataSource):
    name = "vietcap"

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
        d0 = date.fromisoformat(start)
        d1 = date.fromisoformat(end)
        if d0 > d1:
            raise ValueError("start must not be after end")

        days = (d1 - d0).days + 1
        weekdays = sum(1 for i in range(days) if (d0 + timedelta(days=i)).weekday() < 5)
        to = int(datetime(d1.year, d1.month, d1.day, tzinfo=_VN_TZ).timestamp()) + 86400
        wire = _INDEX_SYMBOLS.get(symbol, symbol) if is_index else symbol
        response = request_capped(
            "POST",
            f"{_TRADING}/chart/OHLCChart/gap-chart",
            json={
                "timeFrame": "ONE_DAY",
                "symbols": [wire],
                "to": to,
                "countBack": weekdays + 1,
            },
            headers=_HEADERS,
            timeout=timeout,
            max_bytes=max_bytes,
            what=f"vietcap {symbol} OHLCV",
            transport=self._transport,
            is_cancelled=is_cancelled,
            deadline=deadline,
            monotonic_fn=monotonic_fn,
        )
        if response.status_code != 200:
            return response.status_code, [], response.response_bytes, response.retry_after_seconds
        rows = _parse_vietcap_ohlcv_body(
            response.body, d0=d0, d1=d1, is_index=is_index, symbol=symbol, wire_symbol=wire
        )
        return response.status_code, rows, response.response_bytes, response.retry_after_seconds

    def get_ohlcv(
        self, symbol: str, start: str, end: str, *, is_index: bool = False
    ) -> list[dict]:
        try:
            status, rows, _, _ = self.fetch_ohlcv_window(
                symbol, start, end, is_index=is_index
            )
        except TransportError:
            raise SourceUnreachable(symbol) from None
        except ResponseTooLargeError:
            raise SourceUnavailable(symbol) from None
        if status >= 500:
            log.warning("vietcap: %s OHLCV HTTP %s", symbol, status)
            raise SourceUnreachable(symbol)
        if status in (403, 418, 429):
            log.warning("vietcap: %s OHLCV HTTP %s — refused", symbol, status)
            raise SourceUnavailable(symbol)
        if status != 200:
            log.warning("vietcap: %s OHLCV HTTP %s — no data", symbol, status)
            return []
        return rows
