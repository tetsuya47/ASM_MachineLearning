"""One-use Phase 1.4 worker. No dotenv loading, persistence, or alternate auth.

Run through the companion PowerShell wrapper for a 35-second process deadline.
Only --live permits network; imports and synthetic injected transports are safe.
"""

from __future__ import annotations

import contextlib
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
import logging
import os
from pathlib import Path
import sys
import time
from urllib.parse import parse_qs, urlsplit


START_DATE = date(2026, 11, 21)
END_DATE = date(2026, 11, 30)
ERROR_BODY_MAX_BYTES = 8_192
RESPONSE_MAX_BYTES = 65_536
DIAGNOSTIC_MESSAGES = {
    "UNAVAILABLE": "DNSE error details are unavailable.",
    "SUPPRESSED": "DNSE returned an error; diagnostic details were suppressed.",
    "OA-003": "DNSE reported a documented OHLC request error.",
    "OA-400": "DNSE reported a documented request error.",
    "OA-401": "DNSE reported a documented authorization response.",
}
DOCUMENTED_DIAGNOSTICS = {
    (400, "OA-003"): DIAGNOSTIC_MESSAGES["OA-003"],
    (400, "OA-400"): DIAGNOSTIC_MESSAGES["OA-400"],
    (401, "OA-401"): DIAGNOSTIC_MESSAGES["OA-401"],
}
SUMMARY_FIELDS = (
    "credential_configured", "api_authenticated", "api_smoke_test", "http_status",
    "records_received", "validation", "error_code", "dnse_error_code",
    "diagnostic_message", "diagnostic_state",
)
VALIDATION_NAMES = (
    "http_status", "adapter_validation", "response_schema", "timestamps_and_bounds",
    "ohlc", "volume", "duplicate_timestamps", "duplicate_trading_dates",
    "provenance", "record_and_page_limits", "unknown_metadata_preserved",
)
ERROR_MAP = {
    "DNSE_CREDENTIALS_MISSING": "CREDENTIALS_MISSING",
    "DNSE_CREDENTIALS_INVALID": "CREDENTIALS_INVALID",
    "DNSE_AUTHENTICATION_FAILED": "AUTHENTICATION_FAILED",
    "DNSE_PERMISSION_DENIED": "PERMISSION_DENIED",
    "DNSE_RATE_LIMITED": "RATE_LIMITED",
    "PROVIDER_TIMEOUT": "TIMEOUT",
    "PROVIDER_UNAVAILABLE": "PROVIDER_UNAVAILABLE",
    "DNSE_INVALID_RESPONSE": "RESPONSE_INVALID",
    "DNSE_INVALID_JSON": "RESPONSE_INVALID",
    "DNSE_INVALID_OHLC": "RESPONSE_INVALID",
    "DNSE_TIMESTAMP_OUT_OF_RANGE": "RESPONSE_INVALID",
    "DNSE_PAGINATION_OVERLAP": "RESPONSE_INVALID",
    "DNSE_RECORD_LIMIT_EXCEEDED": "RECORD_LIMIT_EXCEEDED",
    "DNSE_PAGINATION_INVALID": "PAGINATION_INVALID",
    "DNSE_PAGINATION_LIMIT_EXCEEDED": "PAGINATION_INVALID",
    "DNSE_RESPONSE_TOO_LARGE": "RESPONSE_TOO_LARGE",
    "DNSE_REQUEST_REJECTED": "REQUEST_REJECTED",
}


class SmokeFailure(Exception):
    """Only constant codes are used, never messages derived from provider data."""

    def __init__(self, code: str):
        self.code = code


class _SilentOutput:
    def write(self, value):
        return len(value)

    def flush(self):
        pass


class _DuplicateJSONKey(ValueError):
    """Raised internally when an error response repeats an object key."""


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJSONKey
        result[key] = value
    return result


def _reject_json_constant(_value):
    raise ValueError("non-standard JSON constant")


def classify_diagnostic(status, body):
    """Return only fixed diagnostics from a tiny, strictly parsed error body.

    The documented status/code pairs are scoped to the fixed OHLC endpoint.
    Provider-supplied message text is validated as a string but never relayed.
    """
    unavailable = {
        "dnse_error_code": "UNAVAILABLE",
        "diagnostic_message": DIAGNOSTIC_MESSAGES["UNAVAILABLE"],
        "diagnostic_state": "UNAVAILABLE",
    }
    if type(status) is not int or not isinstance(body, bytes):
        return unavailable
    if len(body) > ERROR_BODY_MAX_BYTES or len(body) > RESPONSE_MAX_BYTES:
        return unavailable
    try:
        payload = json.loads(
            body.decode("utf-8"),
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, ValueError, RecursionError):
        return unavailable
    if not isinstance(payload, dict) or set(payload) not in (
        {"code", "message"}, {"status", "code", "message"},
    ):
        return unavailable
    code = payload["code"]
    message = payload["message"]
    if (not isinstance(code, str) or not code or code != code.strip()
            or not isinstance(message, str) or not message.strip()):
        return unavailable
    if "status" in payload:
        body_status = payload["status"]
        if body_status != "error" and (type(body_status) is not int or body_status != status):
            return unavailable

    local_message = DOCUMENTED_DIAGNOSTICS.get((status, code))
    if local_message is None:
        return {
            "dnse_error_code": "UNRECOGNIZED",
            "diagnostic_message": DIAGNOSTIC_MESSAGES["SUPPRESSED"],
            "diagnostic_state": "SUPPRESSED",
        }
    return {
        "dnse_error_code": code,
        "diagnostic_message": local_message,
        "diagnostic_state": "ALLOWLISTED",
    }


def empty_result(environ=None):
    values = os.environ if environ is None else environ
    configured = all(
        isinstance(values.get(name), str) and bool(values.get(name).strip())
        for name in ("DNSE_API_KEY", "DNSE_API_SECRET")
    )
    return {
        "credential_configured": "YES" if configured else "NO",
        "api_authenticated": "NO",
        "api_smoke_test": "NOT_RUN",
        "http_status": [],
        "records_received": 0,
        "validation": {name: "NOT_RUN" for name in VALIDATION_NAMES},
        "error_code": "NONE",
        "dnse_error_code": "UNAVAILABLE",
        "diagnostic_message": DIAGNOSTIC_MESSAGES["UNAVAILABLE"],
        "diagnostic_state": "UNAVAILABLE",
    }


def run_smoke(*, environ=None, transport=None):
    """Use the existing signer/client/adapter; injections are for offline checks."""
    result = empty_result(environ)
    if result["credential_configured"] == "NO":
        result["error_code"] = "CREDENTIALS_MISSING"
        return result

    statuses, payloads = [], []
    calls = 0
    started = time.monotonic()
    retrieved_before = datetime.now(timezone.utc)

    def check(name, condition):
        result["validation"][name] = "PASS" if condition else "FAIL"
        if not condition:
            raise SmokeFailure("VALIDATION_FAILED")

    try:
        sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
        from asm_ml.data.providers import DailyMarketRequest, ProviderStatus
        from asm_ml.data.providers.dnse_adapter import (
            DNSEDailyMarketProvider, DNSE_DAILY_RESOLUTION, daily_date_bounds,
        )
        from asm_ml.data.providers.dnse_auth import DNSECredentials
        from asm_ml.data.providers.dnse_http import DNSEHttpClient, _stdlib_transport

        lower, upper = daily_date_bounds(START_DATE, END_DATE)
        actual_transport = _stdlib_transport if transport is None else transport

        def bounded_transport(url, headers, timeout, maximum_bytes):
            nonlocal calls, result
            parsed = urlsplit(url)
            query = parse_qs(parsed.query, strict_parsing=True)
            scope_ok = (
                parsed.scheme == "https"
                and parsed.netloc == "openapi.dnse.com.vn"
                and parsed.path == "/price/ohlc"
                and not parsed.fragment
                and set(query) == {"symbol", "type", "resolution", "from", "to"}
                and query["symbol"] == ["HPG"] and query["type"] == ["STOCK"]
                and query["resolution"] == ["1D"]
                and len(query["from"]) == len(query["to"]) == 1
                and lower <= int(query["from"][0]) <= upper
                and query["to"] == [str(upper)]
            )
            if not scope_ok or timeout != 10 or maximum_bytes != RESPONSE_MAX_BYTES:
                raise SmokeFailure("SCOPE_REJECTED")
            if calls >= 2 or time.monotonic() - started >= 30:
                raise SmokeFailure("REQUEST_BUDGET_EXCEEDED")
            calls += 1
            status, response_headers, body = actual_transport(
                url, headers, timeout, maximum_bytes
            )
            if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
                raise SmokeFailure("INVALID_HTTP_STATUS")
            statuses.append(int(status))
            if not 200 <= status < 300:
                result.update(classify_diagnostic(status, body))
            return status, response_headers, body

        class ObservedClient(DNSEHttpClient):
            def get_json(self, url, request_target):
                payload = super().get_json(url, request_target)
                payloads.append(payload)
                return payload

        credentials = DNSECredentials.from_environment(environ)
        client = ObservedClient(
            credentials=credentials, transport=bounded_transport,
            timeout_seconds=10, max_retries=0, max_response_bytes=RESPONSE_MAX_BYTES,
        )
        provider = DNSEDailyMarketProvider(
            {"HPG": "STOCK"}, client=client, max_pages=2,
        )
        if DNSE_DAILY_RESOLUTION != "1D":
            raise SmokeFailure("SCOPE_REJECTED")
        result["api_smoke_test"] = "FAIL"
        batch = provider.fetch_daily(DailyMarketRequest(
            tickers=("HPG",), start_date=START_DATE, end_date=END_DATE, max_records=10,
        ))
        # A successful signed request plus recognized OHLC schema is the auth
        # evidence here. It does not establish terms, coverage or dataset acceptance.
        result["api_authenticated"] = "YES"
        result["validation"]["adapter_validation"] = "PASS"
        result["validation"]["response_schema"] = "PASS"
        timestamps = [int(value) for payload in payloads for value in payload["t"]]
        check("record_and_page_limits",
              1 <= calls <= 2 and len(timestamps) == len(batch.records) <= 10)
        if not batch.records:
            result["api_smoke_test"] = "NOT_PASS"
            result["error_code"] = "ZERO_RECORDS"
            return result

        check("duplicate_timestamps", len(set(timestamps)) == len(timestamps))
        now = datetime.now(timezone.utc)
        market_tz = timezone(timedelta(hours=7))
        trading_dates = [record.fields["trading_date"] for record in batch.records]
        check("timestamps_and_bounds", timestamps == sorted(timestamps) and all(
            lower <= stamp <= upper and stamp <= now.timestamp()
            and START_DATE <= day <= END_DATE
            and datetime.fromtimestamp(stamp, timezone.utc).astimezone(market_tz).date() == day
            for stamp, day in zip(timestamps, trading_dates)
        ))
        daily_keys = [(row.fields["ticker"], row.fields["trading_date"]) for row in batch.records]
        check("duplicate_trading_dates", len(set(daily_keys)) == len(daily_keys))
        check("ohlc", all(
            all(isinstance(row.fields[name], Decimal) and row.fields[name].is_finite()
                and row.fields[name] > 0 for name in ("open", "high", "low", "close"))
            and row.fields["low"] <= row.fields["open"] <= row.fields["high"]
            and row.fields["low"] <= row.fields["close"] <= row.fields["high"]
            for row in batch.records
        ))
        check("volume", all(
            isinstance(row.fields["volume"], Decimal)
            and row.fields["volume"].is_finite() and row.fields["volume"] >= 0
            for row in batch.records
        ))
        check("provenance", batch.provider_id == "dnse"
              and batch.status is ProviderStatus.AVAILABLE
              and batch.schema_version == "1.0.0" and all(
            row.schema_version == row.provenance.schema_version == "1.0.0"
            and row.fields["ticker"] == row.fields["symbol"] == "HPG"
            and row.fields["instrument_type"] == "STOCK"
            and row.provenance.provider_id == "dnse"
            and row.provenance.provider_name == "DNSE"
            and row.provenance.source_record_id == f"STOCK:HPG:{stamp}"
            and row.record_id == f"dnse:STOCK:HPG:{stamp}"
            and row.provenance.retrieved_at.tzinfo is not None
            and row.provenance.retrieved_at.utcoffset() is not None
            and retrieved_before <= row.provenance.retrieved_at <= now
            and row.provenance.available_at is None
            and row.provenance.availability_basis is None
            and row.provenance.availability_evidence is None
            for row, stamp in zip(batch.records, timestamps)
        ))
        check("unknown_metadata_preserved", all(
            row.fields["exchange"] is None and row.fields["currency"] is None
            and row.fields["adjustment_policy"] == "unknown"
            and row.fields["data_status"] == "unvalidated"
            for row in batch.records
        ))
        result["api_smoke_test"] = "PASS"
    except BaseException as exc:
        code = getattr(exc, "code", None)
        if isinstance(exc, SmokeFailure) and code in {
            "VALIDATION_FAILED", "SCOPE_REJECTED", "REQUEST_BUDGET_EXCEEDED",
            "INVALID_HTTP_STATUS",
        }:
            result["error_code"] = code
        else:
            result["error_code"] = ERROR_MAP.get(code, "UNEXPECTED_ERROR")
        if result["validation"]["adapter_validation"] != "PASS":
            result["validation"]["adapter_validation"] = "FAIL"
        result["api_smoke_test"] = "FAIL"
    finally:
        result["http_status"] = statuses
        if statuses:
            result["validation"]["http_status"] = (
                "PASS" if all(200 <= status < 300 for status in statuses) else "FAIL"
            )
        result["records_received"] = (
            sum(len(payload["t"]) for payload in payloads)
            if all(isinstance(payload, dict) and isinstance(payload.get("t"), list)
                   for payload in payloads) else None
        )
    return result


def main():
    logging.disable(logging.CRITICAL)
    try:
        with contextlib.redirect_stdout(_SilentOutput()), contextlib.redirect_stderr(_SilentOutput()):
            if sys.argv[1:] == ["--live"]:
                result = run_smoke()
            else:
                result = empty_result()
                result["error_code"] = "LIVE_NOT_REQUESTED"
    except BaseException:
        result = empty_result()
        result["api_smoke_test"] = "FAIL"
        result["error_code"] = "UNEXPECTED_ERROR"
    print(json.dumps(result, separators=(",", ":"), allow_nan=False))
    return 0 if result["api_smoke_test"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
