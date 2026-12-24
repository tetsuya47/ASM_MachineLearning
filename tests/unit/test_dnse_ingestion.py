"""Unit tests (mock transport/client) for the DNSE daily OHLCV ingestion pipeline.

Covers all 12 required verification areas without making live network calls or
writing inside the repository (uses pytest tmp_path and injected mocks).
"""

from __future__ import annotations

import csv
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
import logging
from pathlib import Path
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

import pytest

from asm_ml.core.errors import ContractError, ProviderError, ProviderTimeoutError, ProviderUnavailableError
from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.ingestion import (
    CANONICAL_CSV_COLUMNS,
    DEFAULT_STOCK_SYMBOLS,
    DNSEIngestionConfig,
    DNSEIngestionPipeline,
    DNSEMarketStore,
    IngestedOHLCVRecord,
    TrackedDNSEHttpClient,
    compute_history_start_date,
    load_target_stock_symbols,
    normalize_records,
)
from asm_ml.data.providers.dnse_auth import DNSECredentials, build_auth_headers
from asm_ml.data.providers.dnse_http import DNSE_API_ORIGIN
from asm_ml.data.provenance import ProviderProvenance


_NOW = datetime(2026, 12, 5, 2, 0, tzinfo=timezone.utc)
_CREDS = DNSECredentials("unit-key-canary", "unit-secret-canary")
_MARKET_TZ = timezone(timedelta(hours=7))


def _ts(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, 0, 0, tzinfo=_MARKET_TZ).timestamp())


def _ohlc_bytes(
    days: tuple[date, ...],
    *,
    next_time: int = 0,
    open_val: float = 25.0,
    high_val: float = 26.5,
    low_val: float = 24.5,
    close_val: float = 26.0,
    volume_val: int = 1_500_000,
) -> bytes:
    n = len(days)
    payload = {
        "t": [_ts(d) for d in days],
        "o": [open_val] * n,
        "h": [high_val] * n,
        "l": [low_val] * n,
        "c": [close_val] * n,
        "v": [volume_val] * n,
        "nextTime": next_time,
    }
    return json.dumps(payload).encode("utf-8")


def _raw_record(
    *,
    symbol: object = "HPG",
    trading_date: object = date(2026, 12, 4),
    open_v: object = Decimal("25.0"),
    high_v: object = Decimal("26.5"),
    low_v: object = Decimal("24.5"),
    close_v: object = Decimal("26.0"),
    volume_v: object = Decimal("1500000"),
    provider_id: str = "dnse",
    provider_name: str = "DNSE",
    source_record_id: str = "STOCK:HPG:1796317200",
    record_id: str = "dnse:STOCK:HPG:1796317200",
    extra_fields: dict | None = None,
) -> RawMarketRecord:
    fields: dict[str, object] = {
        "symbol": symbol,
        "ticker": symbol,
        "trading_date": trading_date,
        "open": open_v,
        "high": high_v,
        "low": low_v,
        "close": close_v,
        "volume": volume_v,
    }
    if extra_fields:
        fields.update(extra_fields)
    return RawMarketRecord(
        record_id=record_id,
        fields=fields,
        provenance=ProviderProvenance(
            provider_id=provider_id,
            provider_name=provider_name,
            source_record_id=source_record_id,
            retrieved_at=_NOW,
        ),
    )


# 1. DNSE authentication
def test_1_dnse_authentication_env_headers_and_no_secret_leak():
    with pytest.raises(ProviderError) as missing:
        DNSECredentials.from_environment({})
    assert missing.value.code == "DNSE_CREDENTIALS_MISSING"
    assert "DNSE_API_KEY" in missing.value.message
    assert "DNSE_API_SECRET" in missing.value.message

    creds = DNSECredentials.from_environment({
        "DNSE_API_KEY": "unit-key-canary",
        "DNSE_API_SECRET": "unit-secret-canary",
    })
    headers = build_auth_headers(creds, "GET", "/price/ohlc", now=_NOW)
    assert headers["X-Api-Key"] == "unit-key-canary"
    assert headers["X-Signature"].startswith('Signature keyId="unit-key-canary",algorithm="hmac-sha256"')
    assert headers["X-Aux-Date"].endswith("+0000")
    assert "unit-secret-canary" not in json.dumps(headers)


# 2. API connection & request tracking
def test_2_api_connection_host_guard_and_request_counters():
    seen_urls: list[str] = []

    def transport(url, headers, timeout, max_bytes):
        seen_urls.append(url)
        assert headers["X-Api-Key"] == "unit-key-canary"
        return 200, {"Content-Type": "application/json"}, b'{"t":[],"o":[],"h":[],"l":[],"c":[],"v":[],"nextTime":0}'

    client = TrackedDNSEHttpClient(
        _CREDS,
        transport=transport,
        local_minimum_interval_seconds=0,
        now_fn=lambda: _NOW,
    )
    target = "/price/ohlc?symbol=HPG&type=STOCK&resolution=1D&from=1&to=2"
    result = client.get_json(DNSE_API_ORIGIN + target, target)
    assert result["nextTime"] == 0
    assert client.counters.snapshot() == (1, 0)
    assert len(seen_urls) == 1

    with pytest.raises(ProviderError) as exc:
        client.get_json("https://untrusted.example/price/ohlc", "/price/ohlc")
    assert exc.value.code == "DNSE_URL_REJECTED"


# 3. OHLCV fetching for configured 10 symbols
def test_3_ohlcv_fetch_all_ten_symbols_and_exact_fields(tmp_path: Path):
    symbols = load_target_stock_symbols(Path(__file__).parents[2] / "configs")
    assert symbols == DEFAULT_STOCK_SYMBOLS
    assert len(symbols) == 10

    def transport(url, headers, timeout, max_bytes):
        query = parse_qs(urlsplit(url).query)
        assert query["type"] == ["STOCK"]
        assert query["resolution"] == ["1D"]
        return 200, {}, _ohlc_bytes((date(2026, 12, 3), date(2026, 12, 4)))

    store = DNSEMarketStore(tmp_path / "dnse_data")
    client = TrackedDNSEHttpClient(
        _CREDS, transport=transport, local_minimum_interval_seconds=0, now_fn=lambda: _NOW
    )
    pipeline = DNSEIngestionPipeline(store=store, client=client, now_fn=lambda: _NOW)
    report = pipeline.run(
        DNSEIngestionConfig(
            symbols=symbols,
            mode="full",
            start_date=date(2026, 12, 1),
            end_date=date(2026, 12, 5),
        )
    )
    assert report.total_stored_records == 20
    assert report.total_inserted_records == 20
    assert report.total_duplicate_records == 0
    assert report.total_invalid_records == 0
    assert report.requests_succeeded == 10
    assert report.requests_failed == 0
    assert report.failed_symbols == ()
    assert report.missing_symbols == ()
    assert report.overall_first_date == date(2026, 12, 3)
    assert report.overall_last_date == date(2026, 12, 4)

    stored = store.load_records("HPG")
    assert len(stored) == 2
    assert stored[0].source == "dnse"
    assert stored[0].fetched_at == _NOW
    assert stored[0].open == Decimal("25.0")
    assert stored[0].volume == Decimal("1500000")


# 4. Pagination (nextTime cursor + optional date chunking)
def test_4_pagination_next_time_and_date_chunks_without_missing_records(tmp_path: Path):
    d1, d2, d3, d4 = date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3), date(2026, 12, 4)
    pages = [
        (200, {}, _ohlc_bytes((d1, d2), next_time=_ts(d3))),
        (200, {}, _ohlc_bytes((d3, d4), next_time=0)),
    ]
    calls = []

    def transport(url, headers, timeout, max_bytes):
        calls.append(parse_qs(urlsplit(url).query))
        return pages.pop(0)

    store = DNSEMarketStore(tmp_path / "paginated")
    client = TrackedDNSEHttpClient(
        _CREDS, transport=transport, local_minimum_interval_seconds=0, now_fn=lambda: _NOW
    )
    pipeline = DNSEIngestionPipeline(store=store, client=client, now_fn=lambda: _NOW)
    report = pipeline.run(
        DNSEIngestionConfig(symbols=("HPG",), start_date=d1, end_date=d4)
    )
    assert report.total_stored_records == 4
    assert report.requests_succeeded == 2
    assert calls[1]["from"] == [str(_ts(d3))]
    assert [r.trading_date for r in store.load_records("HPG")] == [d1, d2, d3, d4]


def test_4b_chunked_window_fetching(tmp_path: Path):
    seen_windows = []

    def transport(url, headers, timeout, max_bytes):
        q = parse_qs(urlsplit(url).query)
        frm = int(q["from"][0])
        seen_windows.append((frm, int(q["to"][0])))
        day = datetime.fromtimestamp(frm, tz=timezone.utc).astimezone(_MARKET_TZ).date()
        return 200, {}, _ohlc_bytes((day,))

    store = DNSEMarketStore(tmp_path / "chunked")
    client = TrackedDNSEHttpClient(
        _CREDS, transport=transport, local_minimum_interval_seconds=0, now_fn=lambda: _NOW
    )
    pipeline = DNSEIngestionPipeline(store=store, client=client, now_fn=lambda: _NOW)
    report = pipeline.run(
        DNSEIngestionConfig(
            symbols=("VCB",),
            start_date=date(2026, 12, 1),
            end_date=date(2026, 12, 4),
            chunk_days=2,
        )
    )
    assert len(seen_windows) == 2
    assert report.total_stored_records == 2
    assert report.requests_succeeded == 2


# 5. Retry on network errors
@pytest.mark.parametrize("exc_factory", [
    lambda: TimeoutError("socket timed out"),
    lambda: URLError("temporary dns failure"),
    lambda: OSError("connection reset by peer"),
])
def test_5_network_error_retry_recovers_with_fresh_nonce(exc_factory):
    attempts = 0
    nonces = []
    sleeps = []

    def transport(url, headers, timeout, max_bytes):
        nonlocal attempts
        attempts += 1
        nonces.append(headers["X-Signature"].split('nonce="')[1].split('"')[0])
        if attempts == 1:
            raise exc_factory()
        return 200, {}, b'{"ok":true}'

    client = TrackedDNSEHttpClient(
        _CREDS,
        transport=transport,
        max_retries=2,
        local_minimum_interval_seconds=0,
        sleep_fn=sleeps.append,
        now_fn=lambda: _NOW,
    )
    assert client.get_json(DNSE_API_ORIGIN + "/price/ohlc", "/price/ohlc") == {"ok": True}
    assert attempts == 2
    assert nonces[0] != nonces[1]
    assert len(sleeps) == 1
    assert client.counters.snapshot() == (1, 1)


def test_5b_network_timeout_exhausts_retries_and_raises():
    client = TrackedDNSEHttpClient(
        _CREDS,
        transport=lambda *args: (_ for _ in ()).throw(TimeoutError("timeout")),
        max_retries=1,
        local_minimum_interval_seconds=0,
        sleep_fn=lambda _s: None,
        now_fn=lambda: _NOW,
    )
    with pytest.raises(ProviderTimeoutError):
        client.get_json(DNSE_API_ORIGIN + "/price/ohlc", "/price/ohlc")
    assert client.counters.snapshot() == (0, 2)


# 6. HTTP 401, 403, 429 and 5xx handling
@pytest.mark.parametrize(
    "status,expected_exc,expected_code,expected_calls",
    [
        (401, ProviderError, "DNSE_AUTHENTICATION_FAILED", 1),
        (403, ProviderError, "DNSE_PERMISSION_DENIED", 1),
        (429, ProviderError, "DNSE_RATE_LIMITED", 2),
        (500, ProviderUnavailableError, "PROVIDER_UNAVAILABLE", 2),
        (502, ProviderUnavailableError, "PROVIDER_UNAVAILABLE", 2),
        (503, ProviderUnavailableError, "PROVIDER_UNAVAILABLE", 2),
        (504, ProviderTimeoutError, "PROVIDER_TIMEOUT", 2),
    ],
)
def test_6_http_401_403_429_and_5xx_handling(status, expected_exc, expected_code, expected_calls):
    calls = 0
    sleeps = []

    def transport(url, headers, timeout, max_bytes):
        nonlocal calls
        calls += 1
        resp_headers = {"Retry-After": "1"} if status == 429 else {}
        return status, resp_headers, b'{"message":"do not leak"}'

    client = TrackedDNSEHttpClient(
        _CREDS,
        transport=transport,
        max_retries=1,
        local_minimum_interval_seconds=0,
        max_retry_delay_seconds=2,
        sleep_fn=sleeps.append,
        now_fn=lambda: _NOW,
    )
    with pytest.raises(expected_exc) as exc_info:
        client.get_json(DNSE_API_ORIGIN + "/price/ohlc", "/price/ohlc")
    assert exc_info.value.code == expected_code
    assert calls == expected_calls
    assert client.counters.snapshot() == (0, expected_calls)
    assert "do not leak" not in str(exc_info.value)


def test_6b_pipeline_isolates_403_per_symbol_and_aborts_on_401(tmp_path: Path):
    def transport_403(url, headers, timeout, max_bytes):
        sym = parse_qs(urlsplit(url).query)["symbol"][0]
        if sym == "BID":
            return 403, {}, b"{}"
        return 200, {}, _ohlc_bytes((date(2026, 12, 4),))

    store1 = DNSEMarketStore(tmp_path / "perm")
    c1 = TrackedDNSEHttpClient(
        _CREDS, transport=transport_403, max_retries=0, local_minimum_interval_seconds=0, now_fn=lambda: _NOW
    )
    r1 = DNSEIngestionPipeline(store=store1, client=c1, now_fn=lambda: _NOW).run(
        DNSEIngestionConfig(symbols=("BID", "CTG"), start_date=date(2026, 12, 1), end_date=date(2026, 12, 5))
    )
    assert r1.failed_symbols == ("BID",)
    assert r1.total_stored_records == 1
    assert r1.requests_succeeded == 1
    assert r1.requests_failed == 1

    store2 = DNSEMarketStore(tmp_path / "auth")
    c2 = TrackedDNSEHttpClient(
        _CREDS, transport=lambda *args: (401, {}, b"{}"), max_retries=0,
        local_minimum_interval_seconds=0, now_fn=lambda: _NOW,
    )
    r2 = DNSEIngestionPipeline(store=store2, client=c2, now_fn=lambda: _NOW).run(
        DNSEIngestionConfig(symbols=("BID", "CTG"), start_date=date(2026, 12, 1), end_date=date(2026, 12, 5))
    )
    assert r2.requests_failed == 1
    assert [s.status for s in r2.symbols] == ["FAILED", "ABORTED_AUTH_ERROR"]


# 7. Data normalization & invalid OHLC / negative volume quarantine
def test_7_normalization_types_invalid_ohlc_and_negative_volume():
    records = [
        _raw_record(symbol=" hpg ", trading_date="2026-12-03", open_v="25.1", high_v="26.0", low_v="24.9", close_v="25.5", volume_v="1000"),
        # Invalid OHLC: high < open
        _raw_record(trading_date=date(2026, 12, 4), open_v="30.0", high_v="26.0", low_v="24.0", close_v="25.0"),
        # Negative volume
        _raw_record(trading_date=date(2026, 12, 2), volume_v="-5"),
        # Non-positive price
        _raw_record(trading_date=date(2026, 12, 1), close_v="0"),
    ]
    res = normalize_records(records, allowed_symbols=frozenset({"HPG"}))
    assert len(res.valid_records) == 1
    assert res.valid_records[0].symbol == "HPG"
    assert res.valid_records[0].trading_date == date(2026, 12, 3)
    assert res.valid_records[0].open == Decimal("25.1")
    assert res.invalid_count == 3
    reason_sets = [set(q.reason_codes) for q in res.quarantined_records]
    assert {"INVALID_OHLC_RELATIONSHIP"} in reason_sets
    assert {"NEGATIVE_VOLUME"} in reason_sets
    assert {"NON_POSITIVE_CLOSE"} in reason_sets


# 8. Duplicate detection
def test_8_duplicate_detection_in_batch_and_across_reruns(tmp_path: Path):
    dup_batch = [
        _raw_record(trading_date=date(2026, 12, 4), source_record_id="STOCK:HPG:1"),
        _raw_record(trading_date=date(2026, 12, 4), source_record_id="STOCK:HPG:2"),
    ]
    res = normalize_records(dup_batch)
    assert len(res.valid_records) == 1
    assert res.duplicate_count == 1
    assert res.quarantined_records[0].reason_codes == ("DUPLICATE_SYMBOL_TRADING_DATE",)

    # Re-running the pipeline on the same date window must not duplicate stored rows
    def transport(url, headers, timeout, max_bytes):
        return 200, {}, _ohlc_bytes((date(2026, 12, 3), date(2026, 12, 4)))

    store = DNSEMarketStore(tmp_path / "rerun")
    client = TrackedDNSEHttpClient(
        _CREDS, transport=transport, local_minimum_interval_seconds=0, now_fn=lambda: _NOW
    )
    pipeline = DNSEIngestionPipeline(store=store, client=client, now_fn=lambda: _NOW)
    cfg = DNSEIngestionConfig(symbols=("HPG",), mode="full", start_date=date(2026, 12, 1), end_date=date(2026, 12, 5))

    first_report = pipeline.run(cfg)
    second_report = pipeline.run(cfg)
    assert first_report.total_inserted_records == 2
    assert second_report.total_inserted_records == 0
    assert second_report.total_duplicate_records == 2
    assert second_report.total_stored_records == 2
    assert len(store.load_records("HPG")) == 2


# 9. Missing / NULL data handling
def test_9_missing_and_null_fields_quarantined_without_imputation():
    records = [
        _raw_record(open_v=None),
        _raw_record(trading_date=None),
        _raw_record(volume_v=""),
        _raw_record(symbol=""),
    ]
    res = normalize_records(records)
    assert len(res.valid_records) == 0
    assert res.invalid_count == 4
    codes = {code for item in res.quarantined_records for code in item.reason_codes}
    assert "NULL_OR_MISSING_OPEN" in codes
    assert "MISSING_OR_INVALID_TRADING_DATE" in codes
    assert "NULL_OR_MISSING_VOLUME" in codes
    assert "MISSING_OR_INVALID_SYMBOL" in codes


# 10. Incremental update
def test_10_incremental_update_fetches_only_new_dates_and_skips_when_current(tmp_path: Path):
    requested_ranges: list[tuple[int, int]] = []

    def transport_day1(url, headers, timeout, max_bytes):
        q = parse_qs(urlsplit(url).query)
        requested_ranges.append((int(q["from"][0]), int(q["to"][0])))
        return 200, {}, _ohlc_bytes((date(2026, 12, 2), date(2026, 12, 3)))

    store = DNSEMarketStore(tmp_path / "inc")
    c1 = TrackedDNSEHttpClient(
        _CREDS, transport=transport_day1, local_minimum_interval_seconds=0, now_fn=lambda: _NOW
    )
    p1 = DNSEIngestionPipeline(store=store, client=c1, now_fn=lambda: _NOW)
    r1 = p1.run(
        DNSEIngestionConfig(
            symbols=("GAS",), mode="incremental", start_date=date(2026, 12, 1), end_date=date(2026, 12, 3)
        )
    )
    assert r1.total_inserted_records == 2
    assert store.get_last_trading_date("GAS") == date(2026, 12, 3)

    # Incremental run on same end_date -> UP_TO_DATE, 0 HTTP requests
    r2 = p1.run(
        DNSEIngestionConfig(
            symbols=("GAS",), mode="incremental", start_date=date(2026, 12, 1), end_date=date(2026, 12, 3)
        )
    )
    assert r2.symbols[0].status == "UP_TO_DATE"
    assert r2.requests_succeeded == 0
    assert len(requested_ranges) == 1

    # Incremental run advancing to 2026-12-04 -> requests only from 2026-12-04
    def transport_day2(url, headers, timeout, max_bytes):
        q = parse_qs(urlsplit(url).query)
        requested_ranges.append((int(q["from"][0]), int(q["to"][0])))
        return 200, {}, _ohlc_bytes((date(2026, 12, 4),))

    c2 = TrackedDNSEHttpClient(
        _CREDS, transport=transport_day2, local_minimum_interval_seconds=0, now_fn=lambda: _NOW
    )
    r3 = DNSEIngestionPipeline(store=store, client=c2, now_fn=lambda: _NOW).run(
        DNSEIngestionConfig(
            symbols=("GAS",), mode="incremental", start_date=date(2026, 12, 1), end_date=date(2026, 12, 4)
        )
    )
    assert r3.total_inserted_records == 1
    assert r3.total_stored_records == 3
    assert r3.symbols[0].requested_start == date(2026, 12, 4)
    assert [row.trading_date for row in store.load_records("GAS")] == [
        date(2026, 12, 2),
        date(2026, 12, 3),
        date(2026, 12, 4),
    ]


# 11. Storage layout, CSV export, raw immutability, and Test Firewall guard
def test_11_storage_outputs_and_test_firewall_guard(tmp_path: Path):
    with pytest.raises(ContractError) as fw_err:
        DNSEMarketStore(tmp_path / "data" / "processed")
    assert fw_err.value.code == "TEST_FIREWALL_VIOLATION"

    store = DNSEMarketStore(tmp_path / "dnse_store")
    client = TrackedDNSEHttpClient(
        _CREDS,
        transport=lambda *args: (200, {}, _ohlc_bytes((date(2026, 12, 4),))),
        local_minimum_interval_seconds=0,
        now_fn=lambda: _NOW,
    )
    report = DNSEIngestionPipeline(store=store, client=client, now_fn=lambda: _NOW).run(
        DNSEIngestionConfig(symbols=("MBB",), start_date=date(2026, 12, 1), end_date=date(2026, 12, 5))
    )

    combined_csv = store.normalized_dir / "ohlcv_daily.csv"
    symbol_csv = store.by_symbol_dir / "MBB.csv"
    raw_jsonl = store.raw_dir / report.run_id / "MBB.jsonl"
    latest_md = store.manifests_dir / "latest_report.md"
    latest_json = store.manifests_dir / "latest_report.json"

    assert combined_csv.exists()
    assert symbol_csv.exists()
    assert raw_jsonl.exists()
    assert latest_md.exists()
    assert latest_json.exists()

    with combined_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == CANONICAL_CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == 1
    assert rows[0]["symbol"] == "MBB"
    assert rows[0]["trading_date"] == "2026-12-04"
    assert rows[0]["source"] == "dnse"


# 12. No synthetic/fabricated data accepted or created
def test_12_no_synthetic_data_accepted_or_fabricated(tmp_path: Path):
    synthetic_records = [
        _raw_record(provider_id="synthetic", provider_name="Synthetic"),
        _raw_record(source_record_id="mock:HPG:123"),
        _raw_record(extra_fields={"is_synthetic": True}),
    ]
    res = normalize_records(synthetic_records)
    assert len(res.valid_records) == 0
    assert res.invalid_count == 3

    with pytest.raises(ContractError) as src_err:
        IngestedOHLCVRecord(
            symbol="HPG",
            trading_date=date(2026, 12, 4),
            open=Decimal("20"),
            high=Decimal("21"),
            low=Decimal("19"),
            close=Decimal("20.5"),
            volume=Decimal("100"),
            source="synthetic",
            fetched_at=_NOW,
            source_record_id="STOCK:HPG:1",
        )
    assert src_err.value.code == "UNAPPROVED_DATA_SOURCE"

    # Empty response from DNSE must result in 0 stored records (never fabricated)
    store = DNSEMarketStore(tmp_path / "empty_resp")
    client = TrackedDNSEHttpClient(
        _CREDS,
        transport=lambda *args: (200, {}, b'{"t":[],"o":[],"h":[],"l":[],"c":[],"v":[],"nextTime":0}'),
        local_minimum_interval_seconds=0,
        now_fn=lambda: _NOW,
    )
    report = DNSEIngestionPipeline(store=store, client=client, now_fn=lambda: _NOW).run(
        DNSEIngestionConfig(symbols=("VHM",), start_date=date(2026, 12, 1), end_date=date(2026, 12, 5))
    )
    assert report.total_stored_records == 0
    assert report.symbols[0].status == "NO_DATA"
    assert report.missing_symbols == ("VHM",)


def test_history_start_date_handles_leap_year():
    assert compute_history_start_date(date(2026, 12, 5), 5) == date(2021, 12, 5)
    assert compute_history_start_date(date(2024, 2, 29), 5) == date(2019, 2, 28)


def test_empty_non_trading_day_echoing_from_as_next_time_completes_cleanly(tmp_path: Path):
    def transport(url, headers, timeout, max_bytes):
        frm = int(parse_qs(urlsplit(url).query)["from"][0])
        payload = {"t": [], "o": [], "h": [], "l": [], "c": [], "v": [], "nextTime": frm}
        return 200, {}, json.dumps(payload).encode("utf-8")

    store = DNSEMarketStore(tmp_path / "weekend")
    client = TrackedDNSEHttpClient(
        _CREDS, transport=transport, local_minimum_interval_seconds=0, now_fn=lambda: _NOW
    )
    report = DNSEIngestionPipeline(store=store, client=client, now_fn=lambda: _NOW).run(
        DNSEIngestionConfig(
            symbols=("BID",),
            mode="incremental",
            start_date=date(2026, 12, 5),
            end_date=date(2026, 12, 5),
        )
    )
    assert report.failed_symbols == ()
    assert report.requests_succeeded == 1
    assert report.total_stored_records == 0
    assert report.symbols[0].status == "NO_DATA"


def test_market_context_index_aliases_are_queried_and_stored_under_canonical_symbol(tmp_path: Path):
    seen_queries = []

    def transport(url, headers, timeout, max_bytes):
        q = parse_qs(urlsplit(url).query)
        seen_queries.append((q["symbol"][0], q["type"][0]))
        return 200, {}, _ohlc_bytes((date(2026, 12, 4),))

    store = DNSEMarketStore(tmp_path / "indices")
    client = TrackedDNSEHttpClient(
        _CREDS, transport=transport, local_minimum_interval_seconds=0, now_fn=lambda: _NOW
    )
    report = DNSEIngestionPipeline(store=store, client=client, now_fn=lambda: _NOW).run(
        DNSEIngestionConfig(
            symbols=("VNINDEX", "HNXINDEX", "HNXUPCOMINDEX"),
            start_date=date(2026, 12, 1),
            end_date=date(2026, 12, 5),
        )
    )
    assert seen_queries == [("VNINDEX", "INDEX"), ("HNX", "INDEX"), ("UPCOM", "INDEX")]
    assert report.total_stored_records == 3
    assert [r.symbol for r in store.load_records()] == ["HNXINDEX", "HNXUPCOMINDEX", "VNINDEX"]
