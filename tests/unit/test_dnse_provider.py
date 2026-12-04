"""DNSE adapter tests use injected transport and synthetic OHLC only."""

from datetime import date, datetime, timezone
import base64
import hashlib
import hmac
import importlib.util
from pathlib import Path
import re
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from asm_ml.core.errors import ContractError, ProviderError
from asm_ml.data.providers import DailyMarketRequest, ProviderStatus
from asm_ml.data.providers.dnse_adapter import (
    DNSEDailyMarketProvider,
    daily_date_bounds,
)
from asm_ml.data.providers.dnse_auth import (
    DNSECredentials,
    build_auth_headers,
    build_signing_string,
    format_dnse_date,
    new_nonce,
    signature_digest,
)
from asm_ml.data.providers.dnse_http import DNSE_API_ORIGIN, DNSEHttpClient


_NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
_CREDENTIALS = DNSECredentials("synthetic-key", "synthetic-secret")


class FakeClient:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.urls = []

    def get_json(self, url, request_target):
        assert urlsplit(url).path + "?" + urlsplit(url).query == request_target
        self.urls.append(url)
        return self.payloads.pop(0)


def _payload(timestamps=(1_775_000_000,), *, next_time=0):
    n = len(timestamps)
    return {
        "t": list(timestamps), "o": [10.0] * n, "h": [12.0] * n,
        "l": [9.0] * n, "c": [11.0] * n, "v": [100] * n,
        "nextTime": next_time,
    }


def _request(symbols=("HPG",), *, maximum=10):
    return DailyMarketRequest(
        tuple(symbols), date(2026, 4, 1), date(2026, 4, 30), maximum
    )


def test_auth_format_nonce_and_signed_target_are_endpoint_specific():
    nonce = new_nonce()
    assert len(nonce) == 32
    assert all(character in "0123456789abcdef" for character in nonce)
    date_header = format_dnse_date(_NOW)
    assert date_header == "Tue, 01 Dec 2026 12:00:00 +0000"
    canonical_path = "/price/ohlc"
    signing = build_signing_string("GET", canonical_path, date_header, nonce)
    assert signing == (
        f"(request-target): get {canonical_path}\n"
        f"x-aux-date: {date_header}\nnonce: {nonce}"
    )
    headers = build_auth_headers(
        _CREDENTIALS, "GET", canonical_path, now=_NOW, nonce=nonce
    )
    assert headers["X-Api-Key"] == "synthetic-key"
    assert headers["X-Aux-Date"] == date_header
    assert headers["version"] == "2026-07-23"
    assert f'headers="(request-target) x-aux-date"' in headers["X-Signature"]
    assert f'nonce="{nonce}"' in headers["X-Signature"]
    assert "synthetic-secret" not in repr(headers)
    with pytest.raises(ValueError):
        build_signing_string("GET", canonical_path + "?symbol=HPG", date_header, nonce)


def test_signature_digest_uses_utf8_hmac_base64_and_target_escaping():
    secret = "synthetic-secret"
    signing_string = "(request-target): get /x"
    digest = hmac.new(
        secret.encode("utf-8"), signing_string.encode("utf-8"), hashlib.sha256
    ).digest()
    expected = base64.b64encode(digest).decode("ascii")
    expected = expected.replace("+", "%2B").replace("/", "%2F").replace("=", "%3D")
    value = signature_digest(secret, signing_string)
    assert value == expected
    assert "%2B" not in value or "+" not in value
    assert "%2F" not in value or "/" not in value
    assert "%3D" not in value or "=" not in value
    assert "%252B" not in value


def test_daily_date_bounds_are_inclusive_vietnam_market_calendar_dates():
    start, end = daily_date_bounds(date(2026, 4, 1), date(2026, 4, 1))
    assert end - start == 86_399
    assert start == int(datetime(2026, 3, 31, 17, tzinfo=timezone.utc).timestamp())


def test_adapter_uses_explicit_instrument_type_and_preserves_unknown_metadata():
    client = FakeClient([_payload()])
    provider = DNSEDailyMarketProvider(
        {"HPG": "STOCK"}, client=client, now_fn=lambda: _NOW
    )
    batch = provider.fetch_daily(_request())
    assert batch.status is ProviderStatus.AVAILABLE
    assert len(batch.records) == 1
    record = batch.records[0]
    assert record.fields["ticker"] == record.fields["symbol"] == "HPG"
    assert record.fields["instrument_type"] == "STOCK"
    assert record.fields["exchange"] is None
    assert record.fields["currency"] is None
    assert record.fields["adjustment_policy"] == "unknown"
    assert record.provenance.available_at is None
    query = parse_qs(urlsplit(client.urls[0]).query)
    assert query["symbol"] == ["HPG"]
    assert query["type"] == ["STOCK"]
    assert query["resolution"] == ["1D"]
    assert provider.verification_status == "unverified"


def test_index_requires_explicit_index_mapping_and_does_not_assume_currency():
    client = FakeClient([_payload()])
    provider = DNSEDailyMarketProvider({"VNINDEX": "INDEX"}, client=client, now_fn=lambda: _NOW)
    batch = provider.fetch_daily(_request(("VNINDEX",)))
    record = batch.records[0]
    query = parse_qs(urlsplit(client.urls[0]).query)
    assert query["type"] == ["INDEX"]
    assert record.fields["instrument_type"] == "INDEX"
    assert record.fields["currency"] is None


def test_unknown_symbol_type_mapping_is_rejected_before_request():
    client = FakeClient([])
    provider = DNSEDailyMarketProvider({"HPG": "STOCK"}, client=client)
    with pytest.raises(ContractError) as error:
        provider.fetch_daily(_request(("VNINDEX",)))
    assert error.value.code == "INVALID_INSTRUMENT_TYPE"
    assert client.urls == []


@pytest.mark.parametrize("payload", [
    {"t": [1], "o": [1], "h": [], "l": [1], "c": [1], "v": [1]},
    {"t": [1], "o": [1], "h": [2], "l": [1], "c": [1]},
    {"t": [1], "o": [3], "h": [2], "l": [1], "c": [1], "v": [1]},
    {"t": [1], "o": [1], "h": [2], "l": [1], "c": [1], "v": [-1]},
    {"t": [1], "o": [1], "h": [2], "l": [1], "c": [1], "v": [1]},
])
def test_parser_rejects_malformed_arrays_or_ohlcv(payload):
    provider = DNSEDailyMarketProvider({"HPG": "STOCK"}, client=FakeClient([payload]))
    with pytest.raises(ProviderError) as error:
        provider.fetch_daily(_request())
    assert error.value.code.startswith("DNSE_INVALID")


def test_next_time_pagination_advances_from_cursor_and_obeys_record_cap():
    first, second = 1_775_000_000, 1_775_086_400
    client = FakeClient([_payload((first,), next_time=second), _payload((second,))])
    provider = DNSEDailyMarketProvider({"HPG": "STOCK"}, client=client, now_fn=lambda: _NOW)
    batch = provider.fetch_daily(_request(maximum=2))
    assert len(batch.records) == 2
    assert len(client.urls) == 2
    assert parse_qs(urlsplit(client.urls[1]).query)["from"] == [str(second)]
    assert [row.fields["trading_date"] for row in batch.records] == sorted(
        row.fields["trading_date"] for row in batch.records
    )


def test_pagination_overlap_or_invalid_cursor_is_rejected():
    first = 1_775_000_000
    client = FakeClient([_payload((first,), next_time=first)])
    provider = DNSEDailyMarketProvider({"HPG": "STOCK"}, client=client)
    with pytest.raises(ProviderError) as error:
        provider.fetch_daily(_request(maximum=2))
    assert error.value.code == "DNSE_PAGINATION_INVALID"


def test_response_which_exceeds_explicit_max_records_is_rejected_without_truncation():
    timestamps = (1_775_000_000, 1_775_000_100)
    provider = DNSEDailyMarketProvider(
        {"HPG": "STOCK"}, client=FakeClient([_payload(timestamps)])
    )
    with pytest.raises(ProviderError) as error:
        provider.fetch_daily(_request(maximum=1))
    assert error.value.code == "DNSE_RECORD_LIMIT_EXCEEDED"


def test_http_client_retries_with_fresh_signatures_and_maps_rate_limits():
    responses = [
        (503, {}, b"not exposed to callers"),
        (200, {"Content-Type": "application/json"}, b'{"ok":true}'),
    ]
    observed_headers = []

    def transport(url, headers, timeout, max_bytes):
        observed_headers.append(dict(headers))
        return responses.pop(0)

    sleeps = []
    client = DNSEHttpClient(
        _CREDENTIALS, transport=transport, local_minimum_interval_seconds=0,
        sleep_fn=sleeps.append, now_fn=lambda: _NOW,
    )
    url = DNSE_API_ORIGIN + "/price/ohlc?symbol=HPG"
    assert client.get_json(url, "/price/ohlc?symbol=HPG") == {"ok": True}
    assert len(observed_headers) == 2
    nonce0 = observed_headers[0]["X-Signature"].split('nonce="')[1].split('"')[0]
    nonce1 = observed_headers[1]["X-Signature"].split('nonce="')[1].split('"')[0]
    assert nonce0 != nonce1
    assert sleeps


def test_http_client_requires_exact_host_and_signed_url_match():
    client = DNSEHttpClient(
        _CREDENTIALS, transport=lambda *args: (200, {}, b"{}"),
        local_minimum_interval_seconds=0,
    )
    with pytest.raises(ProviderError) as host_error:
        client.get_json("https://attacker.example/price/ohlc", "/price/ohlc")
    assert host_error.value.code == "DNSE_URL_REJECTED"
    with pytest.raises(ProviderError) as https_error:
        client.get_json("http://openapi.dnse.com.vn/price/ohlc", "/price/ohlc")
    assert https_error.value.code == "DNSE_URL_REJECTED"
    with pytest.raises(ProviderError) as target_error:
        client.get_json(DNSE_API_ORIGIN + "/price/ohlc?x=1", "/price/ohlc?x=2")
    assert target_error.value.code == "DNSE_SIGNED_TARGET_MISMATCH"


def test_http_client_preserves_query_but_signs_only_the_path(monkeypatch):
    import asm_ml.data.providers.dnse_auth as auth

    nonce = "0123456789abcdef0123456789abcdef"
    monkeypatch.setattr(auth, "new_nonce", lambda: nonce)
    requests = []

    def transport(url, headers, timeout, max_bytes):
        requests.append((url, dict(headers)))
        return 200, {}, b"{}"

    client = DNSEHttpClient(
        _CREDENTIALS, transport=transport, max_retries=0,
        local_minimum_interval_seconds=0, now_fn=lambda: _NOW,
    )
    for query in ("symbol=HPG&type=STOCK", "symbol=VCB&type=STOCK"):
        target = "/price/ohlc?" + query
        assert client.get_json(DNSE_API_ORIGIN + target, target) == {}

    assert [urlsplit(url).query for url, _ in requests] == [
        "symbol=HPG&type=STOCK", "symbol=VCB&type=STOCK",
    ]
    assert all(urlsplit(url).path == "/price/ohlc" for url, _ in requests)
    for _, headers in requests:
        assert headers["X-Aux-Date"] == format_dnse_date(_NOW)
        assert headers["version"] == "2026-07-23"
        assert f'nonce="{nonce}"' in headers["X-Signature"]
        signed = build_signing_string(
            "GET", "/price/ohlc", headers["X-Aux-Date"], nonce,
        )
        assert f'signature="{signature_digest(_CREDENTIALS.api_secret, signed)}"' in headers["X-Signature"]
    signatures = [
        re.search(r'signature="([^"]+)"', headers["X-Signature"]).group(1)
        for _, headers in requests
    ]
    assert signatures[0] == signatures[1]


def test_http_client_normalizes_empty_url_path_to_root_for_signing():
    observed = {}
    nonce = "abcdef0123456789abcdef0123456789"

    def transport(url, headers, timeout, max_bytes):
        observed.update(url=url, headers=dict(headers))
        return 200, {}, b"{}"

    client = DNSEHttpClient(
        _CREDENTIALS, transport=transport, max_retries=0,
        local_minimum_interval_seconds=0, now_fn=lambda: _NOW,
    )
    target = "/?symbol=HPG"
    client.get_json(DNSE_API_ORIGIN + "?symbol=HPG", target)
    assert observed["url"].endswith("?symbol=HPG")
    headers = observed["headers"]
    signed = build_signing_string("GET", "/", headers["X-Aux-Date"],
                                  headers["X-Signature"].split('nonce="')[1].split('"')[0])
    expected = signature_digest(_CREDENTIALS.api_secret, signed)
    assert f'signature="{expected}"' in headers["X-Signature"]


def _load_smoke_worker():
    worker_path = Path(__file__).parents[2] / "scripts" / "dnse_phase_1_4_smoke.py"
    spec = importlib.util.spec_from_file_location("dnse_phase_1_4_smoke_worker", worker_path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    return worker


@pytest.mark.parametrize(
    "status,code",
    [(400, "OA-003"), (400, "OA-400"), (401, "OA-401")],
)
def test_worker_allowlists_documented_status_code_pairs_without_relaying_messages(status, code):
    worker = _load_smoke_worker()
    provider_message = "provider message must stay private"
    body = json.dumps({"code": code, "message": provider_message}).encode("utf-8")
    diagnostic = worker.classify_diagnostic(status, body)
    assert diagnostic["dnse_error_code"] == code
    assert diagnostic["diagnostic_state"] == "ALLOWLISTED"
    assert diagnostic["diagnostic_message"] != provider_message
    assert provider_message not in repr(diagnostic)


def test_worker_unknown_or_context_mismatched_code_is_suppressed():
    worker = _load_smoke_worker()
    for status, code in ((400, "OA-999"), (403, "OA-401")):
        diagnostic = worker.classify_diagnostic(
            status, json.dumps({"code": code, "message": "untrusted text"}).encode(),
        )
        assert diagnostic == {
            "dnse_error_code": "UNRECOGNIZED",
            "diagnostic_message": worker.DIAGNOSTIC_MESSAGES["SUPPRESSED"],
            "diagnostic_state": "SUPPRESSED",
        }


@pytest.mark.parametrize("body", [
    b"{", b"<html>not json</html>",
    b'{"code":"OA-003","code":"OA-400","message":"duplicate"}',
    b'{"code":"OA-003","message":{"nested":"value"}}',
    b'{"code":"OA-003"}',
    b'{"message":"missing code"}',
    b'{"code":42,"message":"wrong code type"}',
    b'{"code":"OA-003","message":42}',
    b'{"status":"other","code":"OA-003","message":"bad context"}',
    b'[{"code":"OA-003","message":"array"}]',
])
def test_worker_fails_closed_for_malformed_or_unsupported_error_json(body):
    worker = _load_smoke_worker()
    diagnostic = worker.classify_diagnostic(400, body)
    assert diagnostic == {
        "dnse_error_code": "UNAVAILABLE",
        "diagnostic_message": worker.DIAGNOSTIC_MESSAGES["UNAVAILABLE"],
        "diagnostic_state": "UNAVAILABLE",
    }


def test_worker_rejects_error_bodies_over_eight_kib_and_total_response_cap():
    worker = _load_smoke_worker()
    valid_prefix = b'{"code":"OA-003","message":"'
    oversized_error = valid_prefix + b"x" * worker.ERROR_BODY_MAX_BYTES + b'"}'
    over_response_cap = b" " * (worker.RESPONSE_MAX_BYTES + 1)
    for body in (oversized_error, over_response_cap):
        assert worker.classify_diagnostic(400, body)["diagnostic_state"] == "UNAVAILABLE"


def test_worker_summary_does_not_expose_body_credentials_signature_or_exception_canaries():
    worker = _load_smoke_worker()
    key_canary = "synthetic-key-canary"
    secret_canary = "synthetic-secret-canary"
    body_canary = "raw-response-body-canary"
    exception_canary = "exception-repr-canary"
    captured = {}

    def body_transport(url, headers, timeout, max_bytes):
        captured["signature"] = headers["X-Signature"]
        response_body = json.dumps({
            "code": "OA-999",
            "message": f"{body_canary} {key_canary} {captured['signature']}",
        }).encode("utf-8")
        return 400, {}, response_body

    env = {"DNSE_API_KEY": key_canary, "DNSE_API_SECRET": secret_canary}
    result = worker.run_smoke(environ=env, transport=body_transport)
    serialized = json.dumps(result)
    assert result["dnse_error_code"] == "UNRECOGNIZED"
    for canary in (key_canary, secret_canary, body_canary, captured["signature"]):
        assert canary not in serialized

    def exception_transport(*args):
        raise RuntimeError(exception_canary + " " + captured["signature"])

    exception_result = worker.run_smoke(environ=env, transport=exception_transport)
    exception_summary = json.dumps(exception_result)
    assert exception_canary not in exception_summary
    assert captured["signature"] not in exception_summary


def test_worker_response_over_total_cap_keeps_http_error_contract():
    worker = _load_smoke_worker()
    result = worker.run_smoke(
        environ={"DNSE_API_KEY": "synthetic-key", "DNSE_API_SECRET": "synthetic-secret"},
        transport=lambda *args: (400, {}, b"x" * (worker.RESPONSE_MAX_BYTES + 1)),
    )
    assert result["error_code"] == "RESPONSE_TOO_LARGE"
    assert result["diagnostic_state"] == "UNAVAILABLE"
    assert result["dnse_error_code"] == "UNAVAILABLE"
    assert result["records_received"] == 0


def test_worker_zero_records_remains_not_pass():
    worker = _load_smoke_worker()
    empty_payload = json.dumps({
        "t": [], "o": [], "h": [], "l": [], "c": [], "v": [], "nextTime": 0,
    }).encode()
    result = worker.run_smoke(
        environ={"DNSE_API_KEY": "synthetic-key", "DNSE_API_SECRET": "synthetic-secret"},
        transport=lambda *args: (200, {}, empty_payload),
    )
    assert result["api_smoke_test"] == "NOT_PASS"
    assert result["error_code"] == "ZERO_RECORDS"


def test_worker_and_powershell_launcher_schema_stay_in_sync():
    worker = _load_smoke_worker()
    empty_summary = worker.empty_result(environ={})
    powershell_path = Path(__file__).parents[2] / "scripts" / "dnse_phase_1_4_smoke.ps1"
    launcher = powershell_path.read_text(encoding="utf-8")
    expected_block = re.search(r"\$expected = @\((.*?)\)", launcher, re.DOTALL)
    assert expected_block is not None
    launcher_fields = set(re.findall(r"'([^']+)'", expected_block.group(1)))
    assert set(empty_summary) == set(worker.SUMMARY_FIELDS) == launcher_fields
    assert "@($summary.PSObject.Properties).Count -ne $expected.Count" in launcher
    assert "throw 'INVALID_WORKER_OUTPUT'" in launcher
    assert "@($summary.validation.PSObject.Properties).Count -ne $validationNames.Count" in launcher
    assert "$summary.http_status -notcontains $documentedDiagnosticStatuses" in launcher


@pytest.mark.parametrize(
    "status,code",
    [(401, "DNSE_AUTHENTICATION_FAILED"), (403, "DNSE_PERMISSION_DENIED")],
)
def test_http_client_maps_authentication_and_permission_status(status, code):
    client = DNSEHttpClient(
        _CREDENTIALS,
        transport=lambda *args: (status, {}, b"sensitive provider body is discarded"),
        max_retries=0,
        local_minimum_interval_seconds=0,
    )
    with pytest.raises(ProviderError) as error:
        client.get_json(DNSE_API_ORIGIN + "/price/ohlc", "/price/ohlc")
    assert error.value.code == code
    assert "sensitive" not in str(error.value)


def test_http_client_maps_429_after_bounded_retry_and_honors_capped_delay():
    calls = []
    sleeps = []

    def transport(*args):
        calls.append(1)
        return 429, {"Retry-After": "100"}, b"provider rate detail"

    client = DNSEHttpClient(
        _CREDENTIALS, transport=transport, max_retries=1,
        local_minimum_interval_seconds=0, max_retry_delay_seconds=2,
        sleep_fn=sleeps.append, now_fn=lambda: _NOW,
    )
    with pytest.raises(ProviderError) as error:
        client.get_json(DNSE_API_ORIGIN + "/price/ohlc", "/price/ohlc")
    assert error.value.code == "DNSE_RATE_LIMITED"
    assert len(calls) == 2
    assert 2 in sleeps
    assert "provider rate detail" not in str(error.value)


def test_credentials_missing_names_variables_without_exposing_values():
    from asm_ml.data.providers.dnse_auth import DNSECredentials

    with pytest.raises(ProviderError) as error:
        DNSECredentials.from_environment({})
    assert error.value.code == "DNSE_CREDENTIALS_MISSING"
    assert "DNSE_API_KEY" in str(error.value)
    assert "DNSE_API_SECRET" in str(error.value)
    assert "synthetic" not in str(error.value)


@pytest.mark.parametrize("read_fails", [False, True])
def test_stdlib_transport_closes_http_error_handle_even_when_reading_fails(monkeypatch, read_fails):
    import io
    from urllib.error import HTTPError

    from asm_ml.data.providers import dnse_http

    class ErrorBody(io.BytesIO):
        def read(self, size=-1):
            if read_fails:
                raise TimeoutError("synthetic response read timeout")
            return super().read(size)

    body = ErrorBody(b"synthetic rate-limit response")
    error = HTTPError(DNSE_API_ORIGIN + "/price/ohlc", 429, "synthetic failure", {}, body)

    class Opener:
        def open(self, request, *, timeout):
            raise error

    monkeypatch.setattr(dnse_http, "build_opener", lambda *args: Opener())
    if read_fails:
        with pytest.raises(TimeoutError, match="synthetic response read timeout"):
            dnse_http._stdlib_transport(DNSE_API_ORIGIN + "/price/ohlc", {}, 1, 8)
    else:
        assert dnse_http._stdlib_transport(DNSE_API_ORIGIN + "/price/ohlc", {}, 1, 8) == (
            429, {}, b"synthetic",
        )
    assert body.closed
