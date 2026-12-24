"""Opt-in DNSE smoke test and offline gate checks; excluded from default runs.

DNSE_DATA_PERMISSION_VERIFIED is an operator assertion only. Setting it does
not independently verify permission evidence or approve data access/use.
"""

import builtins
from datetime import date
import os
from types import SimpleNamespace

import pytest

def _live_smoke_credentials():
    """Check both exact opt-ins before importing DNSE code or reading secrets."""
    if os.environ.get("DNSE_RUN_LIVE_TEST") != "1":
        pytest.skip("Set DNSE_RUN_LIVE_TEST=1 to opt in to the real DNSE API smoke test.")
    if os.environ.get("DNSE_DATA_PERMISSION_VERIFIED") != "1":
        pytest.skip(
            "Set DNSE_DATA_PERMISSION_VERIFIED=1 only after permission review; "
            "this is an operator assertion, not independently verified evidence."
        )

    from asm_ml.data.providers.dnse_auth import DNSECredentials

    # Missing credentials fail with names only; never log credential values.
    return DNSECredentials.from_environment()


def _live_smoke_dates():
    start_text = os.environ.get("DNSE_SMOKE_START_DATE", "")
    end_text = os.environ.get("DNSE_SMOKE_END_DATE", "")
    try:
        start_date = date.fromisoformat(start_text)
        end_date = date.fromisoformat(end_text)
    except ValueError:
        pytest.fail("Set DNSE_SMOKE_START_DATE and DNSE_SMOKE_END_DATE as YYYY-MM-DD.")
    if start_date.isoformat() != start_text or end_date.isoformat() != end_text:
        pytest.fail("Set DNSE_SMOKE_START_DATE and DNSE_SMOKE_END_DATE as YYYY-MM-DD.")
    if start_date > end_date:
        pytest.fail("DNSE smoke-test start date must not follow end date.")
    if (end_date - start_date).days + 1 > 14:
        pytest.fail("DNSE smoke-test date range must be at most 14 calendar days.")
    return start_date, end_date


def test_dnse_hpg_daily_smoke():
    credentials = _live_smoke_credentials()
    start_date, end_date = _live_smoke_dates()

    # No provider or HTTP client is imported/constructed before both gates.
    from asm_ml.data.providers import DailyMarketRequest
    from asm_ml.data.providers.dnse_adapter import DNSEDailyMarketProvider

    provider = DNSEDailyMarketProvider({"HPG": "STOCK"}, credentials=credentials)
    batch = provider.fetch_daily(DailyMarketRequest(
        tickers=("HPG",), start_date=start_date, end_date=end_date, max_records=10
    ))
    assert batch.provider_id == "dnse"
    assert len(batch.records) <= 10
    assert all(record.fields.get("ticker") == "HPG" for record in batch.records)
    assert all(record.provenance.provider_id == "dnse" for record in batch.records)


def test_dnse_ingestion_pipeline_live_integration(tmp_path):
    """Opt-in integration test verifying end-to-end DNSE ingestion and idempotency."""
    credentials = _live_smoke_credentials()
    start_date, end_date = _live_smoke_dates()

    from asm_ml.data.ingestion import (
        DNSEIngestionConfig,
        DNSEIngestionPipeline,
        DNSEMarketStore,
        TrackedDNSEHttpClient,
    )

    store = DNSEMarketStore(tmp_path / "dnse_live_integration")
    client = TrackedDNSEHttpClient(credentials=credentials, local_minimum_interval_seconds=0.5)
    pipeline = DNSEIngestionPipeline(store=store, client=client)

    config = DNSEIngestionConfig(
        symbols=("HPG",),
        mode="full",
        start_date=start_date,
        end_date=end_date,
    )
    first_report = pipeline.run(config)
    assert first_report.source == "dnse"
    assert first_report.failed_symbols == ()
    assert first_report.requests_succeeded >= 1
    assert first_report.requests_failed == 0
    assert first_report.total_invalid_records == 0
    assert first_report.total_stored_records == first_report.total_inserted_records

    # Second run must be idempotent with zero duplicate storage
    second_report = pipeline.run(config)
    assert second_report.total_inserted_records == 0
    assert second_report.total_stored_records == first_report.total_stored_records
    assert second_report.total_duplicate_records == first_report.total_fetched_records


class TestDNSELiveGateOffline:
    """Exercise preflight helpers only; never invoke the live smoke test."""

    @pytest.mark.parametrize("live,permission,expected_reads", [
        (None, "1", ["DNSE_RUN_LIVE_TEST"]),
        ("0", "1", ["DNSE_RUN_LIVE_TEST"]),
        ("true", "1", ["DNSE_RUN_LIVE_TEST"]),
        (" 1", "1", ["DNSE_RUN_LIVE_TEST"]),
        ("1 ", "1", ["DNSE_RUN_LIVE_TEST"]),
        ("1", None, ["DNSE_RUN_LIVE_TEST", "DNSE_DATA_PERMISSION_VERIFIED"]),
        ("1", "0", ["DNSE_RUN_LIVE_TEST", "DNSE_DATA_PERMISSION_VERIFIED"]),
        ("1", "true", ["DNSE_RUN_LIVE_TEST", "DNSE_DATA_PERMISSION_VERIFIED"]),
        ("1", " 1", ["DNSE_RUN_LIVE_TEST", "DNSE_DATA_PERMISSION_VERIFIED"]),
        ("1", "1 ", ["DNSE_RUN_LIVE_TEST", "DNSE_DATA_PERMISSION_VERIFIED"]),
    ])
    def test_disabled_gate_never_imports_dnse_or_reads_credentials(
        self, monkeypatch, live, permission, expected_reads
    ):
        reads = []

        class FakeEnvironment:
            def get(self, key, default=None):
                reads.append(key)
                assert key in {"DNSE_RUN_LIVE_TEST", "DNSE_DATA_PERMISSION_VERIFIED"}
                return {
                    "DNSE_RUN_LIVE_TEST": live,
                    "DNSE_DATA_PERMISSION_VERIFIED": permission,
                }.get(key, default)

        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            assert not name.startswith("asm_ml.data.providers"), "DNSE code imported before both gates passed"
            return original_import(name, *args, **kwargs)

        monkeypatch.setitem(globals(), "os", SimpleNamespace(environ=FakeEnvironment()))
        monkeypatch.setattr(builtins, "__import__", guarded_import)
        with pytest.raises(pytest.skip.Exception):
            _live_smoke_credentials()
        assert reads == expected_reads

    def test_both_gates_precede_fake_credential_load(self, monkeypatch):
        events = []
        fake_credentials = object()

        class FakeEnvironment:
            def get(self, key, default=None):
                events.append(key)
                assert key in {"DNSE_RUN_LIVE_TEST", "DNSE_DATA_PERMISSION_VERIFIED"}
                return "1"

        class FakeCredentials:
            @staticmethod
            def from_environment():
                events.append("credentials")
                return fake_credentials

        original_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "asm_ml.data.providers.dnse_auth":
                events.append("dnse_auth_import")
                return SimpleNamespace(DNSECredentials=FakeCredentials)
            assert not name.startswith("asm_ml.data.providers"), "Offline checks cannot construct a provider/client"
            return original_import(name, *args, **kwargs)

        monkeypatch.setitem(globals(), "os", SimpleNamespace(environ=FakeEnvironment()))
        monkeypatch.setattr(builtins, "__import__", fake_import)
        assert _live_smoke_credentials() is fake_credentials
        assert events == [
            "DNSE_RUN_LIVE_TEST", "DNSE_DATA_PERMISSION_VERIFIED",
            "dnse_auth_import", "credentials",
        ]

    @pytest.mark.parametrize("start,end,valid", [
        ("2026-11-01", "2026-11-01", True),
        ("2026-11-01", "2026-11-14", True),
        ("2026-11-01", "2026-11-15", False),
        ("2026-11-02", "2026-11-01", False),
        ("", "2026-11-01", False),
        ("2026-11-01", "", False),
        ("2026-11-31", "2026-12-01", False),
        ("20261101", "2026-11-01", False),
        ("2026-11-01", "20261101", False),
        ("2026-W45-1", "2026-11-02", False),
    ])
    def test_date_limits_with_fake_environment(self, monkeypatch, start, end, valid):
        monkeypatch.setitem(globals(), "os", SimpleNamespace(environ={
            "DNSE_SMOKE_START_DATE": start, "DNSE_SMOKE_END_DATE": end,
        }))
        if valid:
            assert _live_smoke_dates() == (date.fromisoformat(start), date.fromisoformat(end))
        else:
            with pytest.raises(pytest.fail.Exception):
                _live_smoke_dates()
