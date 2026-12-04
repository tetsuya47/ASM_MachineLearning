"""Synthetic tests for the gated vn-market-data provider factory and adapter."""

from dataclasses import replace
from datetime import date, datetime, timezone
from decimal import Decimal
import sqlite3
import os
from pathlib import Path

import pytest

from asm_ml.config import load_config
from asm_ml.core.errors import ContractError, ProviderError, ProviderUnavailableError
from asm_ml.data.providers import vn_market_data_adapter as adapter_module
from asm_ml.data.providers import (
    DailyMarketRequest,
    ProviderStatus,
    create_vn_market_data_provider,
)
from asm_ml.data.providers.vn_market_data_adapter import _VnMarketDataDailyProvider
from asm_ml.data.validation import ValidationPolicy, validate_records


_NOW = datetime(2026, 12, 2, 3, 0, tzinfo=timezone.utc)
_CONFIGS = Path(__file__).parents[2] / "configs"


class FakeSource:
    def __init__(self, rows_by_symbol):
        self.rows_by_symbol = rows_by_symbol
        self.calls = []

    def get_ohlcv(self, symbol, start, end, *, is_index=False):
        self.calls.append((symbol, start, end, is_index))
        return self.rows_by_symbol[symbol]


class FakeUnavailable(Exception):
    pass


class UnavailableSource:
    def get_ohlcv(self, symbol, start, end, *, is_index=False):
        raise FakeUnavailable("network details must not escape")


def _row(day="2026-11-30", **changes):
    value = {
        "date": day,
        "open": 10.25,
        "high": 12.5,
        "low": 9.75,
        "close": 11.5,
        "volume": 1234,
    }
    value.update(changes)
    return value


def _request(tickers=("HPG",), *, limit=10):
    return DailyMarketRequest(
        tuple(tickers), date(2026, 11, 1), date(2026, 11, 30), limit
    )


def _authorized_test_config(provider_id="dnse_vn_market_data", **provider_changes):
    """In-memory test-only approval; committed provider config remains unverified."""
    config = load_config(_CONFIGS)
    providers = []
    for provider in config.sources:
        if provider.provider_id == provider_id:
            provider = replace(
                provider,
                availability_status="available",
                access_status="approved",
                permission_status="approved",
                verification_status="verified",
                capabilities_verified=True,
                supported_instruments=("STOCK", "INDEX"),
                supported_intervals=("1D",),
                permitted_use_cases=("ml_research",),
                permission_evidence_ref="synthetic-test-only:approval-evidence",
                credential_mode="none",
                required_environment_variables=(),
                credential_configuration_evidence_ref="synthetic-test-only:no-credentials",
            )
            provider = replace(provider, **provider_changes)
        providers.append(provider)
    policy = replace(config.selection_policy, selected_provider_id=provider_id)
    return replace(config, selection_policy=policy, sources=tuple(providers))


def _factory(provider_id, source, *, now_fn=lambda: _NOW, config=None):
    source_name = {
        "dnse_vn_market_data": "dnse",
        "vietcap_vn_market_data": "vietcap",
    }.get(provider_id)
    return create_vn_market_data_provider(
        config or _authorized_test_config(provider_id),
        now_fn=now_fn,
        _source_loader=lambda requested_name: (
            source if requested_name == source_name else pytest.fail("wrong provider source requested"),
            (FakeUnavailable,),
        ),
    )


def test_public_factory_maps_ohlcv_and_keeps_unestablished_metadata_unknown():
    source = FakeSource({"HPG": [_row()]})
    provider = _factory("dnse_vn_market_data", source)

    batch = provider.fetch_daily(_request())

    assert batch.provider_id == "dnse_vn_market_data"
    assert batch.status is ProviderStatus.AVAILABLE
    assert len(batch.records) == 1
    record = batch.records[0]
    assert record.fields["trading_date"] == date(2026, 11, 30)
    assert record.fields["ticker"] == record.fields["symbol"] == "HPG"
    assert record.fields["instrument_type"] == "STOCK"
    assert record.fields["open"] == Decimal("10.25")
    assert record.fields["high"] == Decimal("12.5")
    assert record.fields["low"] == Decimal("9.75")
    assert record.fields["close"] == Decimal("11.5")
    assert record.fields["volume"] == Decimal("1234")
    assert record.fields["exchange"] is None
    assert record.fields["currency"] is None
    assert record.fields["adjustment_policy"] == "unknown"
    assert record.fields["source_adapter"] == "vn-market-data@0.4.1"
    assert record.provenance.provider_id == batch.provider_id
    assert record.provenance.retrieved_at == _NOW
    assert record.provenance.available_at is None
    assert record.provenance.source_record_id.startswith("vn-market-data:0.4.1:dnse:HPG:")


def test_factory_passes_explicit_dates_and_stock_index_types():
    source = FakeSource({"HPG": [_row()], "VN30": [_row()]})
    provider = _factory("vietcap_vn_market_data", source)

    batch = provider.fetch_daily(_request(("HPG", "VN30")))

    assert source.calls == [
        ("HPG", "2026-11-01", "2026-11-30", False),
        ("VN30", "2026-11-01", "2026-11-30", True),
    ]
    assert [record.fields["instrument_type"] for record in batch.records] == ["STOCK", "INDEX"]
    assert batch.provider_id == "vietcap_vn_market_data"


@pytest.mark.parametrize("provider_id", ["dnse_vn_market_data", "vietcap_vn_market_data"])
def test_factory_derives_explicit_mapping_for_the_full_configured_universe(provider_id):
    config = _authorized_test_config(provider_id)
    symbols = config.universe.all_tickers
    source = FakeSource({symbol: [] for symbol in symbols})
    provider = _factory(provider_id, source, config=config)

    batch = provider.fetch_daily(_request(symbols, limit=100))

    assert len(source.calls) == 16
    assert {symbol for symbol, *_ in source.calls} == set(symbols)
    assert {symbol for symbol, _, _, is_index in source.calls if not is_index} == set(config.universe.stock_tickers)
    assert {symbol for symbol, _, _, is_index in source.calls if is_index} == set(config.universe.market_indices)
    assert batch.records == ()


def test_empty_success_is_available_and_does_not_fallback():
    source = FakeSource({"HPG": []})
    provider = _factory("dnse_vn_market_data", source)

    batch = provider.fetch_daily(_request())

    assert batch.status is ProviderStatus.AVAILABLE
    assert batch.records == ()
    assert len(source.calls) == 1


def test_unavailable_source_maps_to_safe_error_without_retrying_another_source():
    source = UnavailableSource()
    provider = _factory("dnse_vn_market_data", source)

    with pytest.raises(ProviderUnavailableError) as error:
        provider.fetch_daily(_request())

    assert error.value.code == "PROVIDER_UNAVAILABLE"
    assert error.value.provider_id == "dnse_vn_market_data"
    assert "network details" not in str(error.value)
    assert provider.status is ProviderStatus.UNAVAILABLE


@pytest.mark.parametrize("symbols", [("UNKNOWN",), ("HPG", "UNKNOWN")])
def test_rejects_unknown_symbol_before_source_call(symbols):
    source = FakeSource({})
    provider = _factory("dnse_vn_market_data", source)

    with pytest.raises(ContractError) as error:
        provider.fetch_daily(_request(symbols))

    assert error.value.code == "INVALID_INSTRUMENT_TYPE"
    assert source.calls == []


def _validate(records):
    return validate_records(records, policy=ValidationPolicy(
        allowed_tickers=frozenset({"HPG"}),
        allowed_provider_ids=frozenset({"dnse_vn_market_data"}),
    ), provider_status=ProviderStatus.AVAILABLE)


def test_retains_out_of_range_and_duplicate_dates_for_rejection_evidence():
    source = FakeSource({"HPG": [_row(day="2026-10-31")]})
    record, = _factory("dnse_vn_market_data", source).fetch_daily(_request()).records
    assert record.fields["raw_issues"] == ("SOURCE_DATE_OUT_OF_REQUESTED_WINDOW",)
    assert "SOURCE_SCOPE_REJECTED" in _validate((record,)).quarantine[0].reason_codes
    records = _factory("dnse_vn_market_data", FakeSource({"HPG": [_row(), _row()]})).fetch_daily(_request()).records
    assert len(records) == 2 and records[0].record_id != records[1].record_id
    assert all("DUPLICATE_TICKER_DATE" in item.reason_codes for item in _validate(records).quarantine)


@pytest.mark.parametrize("row", [None, "malformed"])
def test_rejects_nonmapping_source_rows(row):
    provider = _factory("dnse_vn_market_data", FakeSource({"HPG": [row]}))
    with pytest.raises(ProviderError) as error:
        provider.fetch_daily(_request())
    assert error.value.code == "VN_MARKET_DATA_INVALID_RESPONSE"


@pytest.mark.parametrize("row,reason", [
    ({"date": "not-a-date"}, "INVALID_DATE"),
    ({**_row(), "open": "invalid"}, "NON_NUMERIC_PRICE"),
    ({**_row(), "high": True}, "NON_NUMERIC_PRICE"),
    ({**_row(), "close": float("nan")}, "NON_NUMERIC_PRICE"),
    ({**_row(), "low": Decimal("Infinity")}, "NON_NUMERIC_PRICE"),
    ({**_row(), "high": 8.0}, "INVALID_OHLC_RELATIONSHIP"),
    ({**_row(), "low": 11.0}, "INVALID_OHLC_RELATIONSHIP"),
    ({**_row(), "close": -1.0}, "NON_POSITIVE_PRICE"),
])
def test_invalid_mapping_values_survive_until_validator_quarantine(row, reason):
    record, = _factory("dnse_vn_market_data", FakeSource({"HPG": [row]})).fetch_daily(_request()).records
    assert reason in _validate((record,)).quarantine[0].reason_codes
    for key, value in row.items():
        actual = record.fields["source_row"][key]
        assert actual is value or actual == value


@pytest.mark.parametrize("field", ["open", "high", "low", "close"])
@pytest.mark.parametrize("missing", [True, False], ids=["absent", "null"])
def test_missing_required_ohlc_fields_are_preserved_for_quarantine(field, missing):
    row = _row()
    if missing:
        del row[field]
    else:
        row[field] = None
    record, = _factory("dnse_vn_market_data", FakeSource({"HPG": [row]})).fetch_daily(_request()).records
    assert (field not in record.fields) if missing else record.fields[field] is None
    assert "MISSING_OHLC" in _validate((record,)).quarantine[0].reason_codes


def test_preserves_missing_volume_without_filling_or_conflating_null():
    row = _row()
    del row["volume"]
    record, = _factory("dnse_vn_market_data", FakeSource({"HPG": [row]})).fetch_daily(_request()).records
    assert "volume" not in record.fields and "volume" not in record.fields["source_row"]
    assert "MISSING_VOLUME" in _validate((record,)).quarantine[0].reason_codes


def test_enforces_output_record_limit():
    source = FakeSource({"HPG": [_row("2026-11-27"), _row("2026-11-30")]})
    provider = _factory("dnse_vn_market_data", source)

    with pytest.raises(ProviderError) as error:
        provider.fetch_daily(_request(limit=1))

    assert error.value.code == "VN_MARKET_DATA_RECORD_LIMIT_EXCEEDED"


def test_factory_rejects_unselected_or_unverified_provider_before_loading_source():
    config = load_config(_CONFIGS)
    source_loader_calls = []

    with pytest.raises(ProviderError) as unselected:
        create_vn_market_data_provider(config, _source_loader=lambda name: source_loader_calls.append(name))
    assert unselected.value.code == "PROVIDER_NOT_SELECTED"

    selected_unverified = replace(
        config,
        selection_policy=replace(config.selection_policy, selected_provider_id="dnse_vn_market_data"),
    )
    with pytest.raises(ProviderError) as unverified:
        create_vn_market_data_provider(
            selected_unverified,
            _source_loader=lambda name: source_loader_calls.append(name),
        )
    assert unverified.value.code == "PROVIDER_UNAVAILABLE"
    assert source_loader_calls == []


@pytest.mark.parametrize("changes,expected_code", [
    ({"access_status": "unverified"}, "PROVIDER_ACCESS_UNAPPROVED"),
    ({"permission_status": "unverified"}, "PROVIDER_PERMISSION_UNAPPROVED"),
    ({"permitted_use_cases": ()}, "PROVIDER_PERMISSION_SCOPE_MISSING"),
    ({"permitted_use_cases": ("research",)}, "PROVIDER_PERMISSION_SCOPE_MISSING"),
    ({"permitted_use_cases": "ml_research"}, "PROVIDER_PERMISSION_SCOPE_MISSING"),
    ({"permitted_use_cases": ("ml_research", "ml_research")}, "PROVIDER_PERMISSION_SCOPE_MISSING"),
    ({"permitted_use_cases": ("ml_research", None)}, "PROVIDER_PERMISSION_SCOPE_MISSING"),
    ({"permission_evidence_ref": None}, "PROVIDER_PERMISSION_SCOPE_MISSING"),
    ({"permission_evidence_ref": "  "}, "PROVIDER_PERMISSION_SCOPE_MISSING"),
    ({"permission_evidence_ref": True}, "PROVIDER_PERMISSION_SCOPE_MISSING"),
    ({"verification_status": "unverified"}, "PROVIDER_UNVERIFIED"),
    ({"capabilities_verified": False}, "PROVIDER_UNVERIFIED"),
    ({"capabilities_verified": "true"}, "PROVIDER_UNVERIFIED"),
    ({"credential_mode": "unknown", "credential_configuration_evidence_ref": None},
     "PROVIDER_CREDENTIAL_CONFIGURATION_UNKNOWN"),
])
def test_factory_fails_closed_for_incomplete_authorization(changes, expected_code):
    config = _authorized_test_config(**changes)

    with pytest.raises(ProviderError) as error:
        create_vn_market_data_provider(
            config,
            _source_loader=lambda name: pytest.fail("source must not load before authorization"),
        )

    assert error.value.code == expected_code


def test_factory_rejects_credentialed_mode_without_reading_environment(monkeypatch):
    config = _authorized_test_config(
        credential_mode="environment",
        required_environment_variables=("ASM_TEST_MARKET_TOKEN",),
        credential_configuration_evidence_ref="synthetic-test-only:credential-config",
    )

    class NoCredentialReads(dict):
        def get(self, *args, **kwargs):
            pytest.fail("provider factory must not inspect credential values")

        def __getitem__(self, key):
            pytest.fail("provider factory must not inspect credential values")

    with monkeypatch.context() as isolated:
        isolated.setattr(os, "environ", NoCredentialReads())
        with pytest.raises(ProviderError) as error:
            create_vn_market_data_provider(config)

    assert error.value.code == "PROVIDER_CREDENTIAL_MODE_UNSUPPORTED"
    assert "ASM_TEST_MARKET_TOKEN" not in str(error.value)


@pytest.mark.parametrize("token", [None, object()])
def test_direct_internal_adapter_construction_requires_factory_token(token):
    with pytest.raises(ProviderError) as error:
        _VnMarketDataDailyProvider(
            "dnse", {"HPG": "STOCK"}, source=FakeSource({}),
            source_unavailable_errors=(), _factory_token=token,
        )

    assert error.value.code == "PROVIDER_FACTORY_REQUIRED"


@pytest.mark.parametrize("entry", ["factory", "adapter_constructor", "adapter_fetch"])
@pytest.mark.parametrize("case,expected_code", [
    ("no_selection", "PROVIDER_NOT_SELECTED"),
    ("unverified", "PROVIDER_UNVERIFIED"),
    ("unapproved_access", "PROVIDER_ACCESS_UNAPPROVED"),
    ("unapproved_permission", "PROVIDER_PERMISSION_UNAPPROVED"),
    ("missing_ml_permission", "PROVIDER_PERMISSION_SCOPE_MISSING"),
    ("ambiguous_ml_permission", "PROVIDER_PERMISSION_SCOPE_MISSING"),
    ("unsupported", "PROVIDER_ADAPTER_UNSUPPORTED"),
])
def test_all_provider_entry_points_fail_closed(entry, case, expected_code, monkeypatch):
    changes = {
        "unverified": {"verification_status": "unverified"},
        "unapproved_access": {"access_status": "unverified"},
        "unapproved_permission": {"permission_status": "unverified"},
        "missing_ml_permission": {"permitted_use_cases": ()},
        "ambiguous_ml_permission": {"permitted_use_cases": ("research",)},
    }.get(case, {})
    config = _authorized_test_config(**changes)
    if case in {"no_selection", "unsupported"}:
        selected = None if case == "no_selection" else "vndirect"
        config = replace(config, selection_policy=replace(config.selection_policy, selected_provider_id=selected))
    source = FakeSource({"HPG": [_row()]})
    loader_calls = []

    def forbidden_loader(name):
        loader_calls.append(name)
        pytest.fail("source must not load before authorization")

    if entry == "adapter_fetch":
        provider = _factory("dnse_vn_market_data", source)
        # Simulate a revoked configuration snapshot to verify the fetch boundary.
        monkeypatch.setattr(provider, "_config", config)

    with pytest.raises(ProviderError) as error:
        if entry == "factory":
            create_vn_market_data_provider(config, _source_loader=forbidden_loader)
        elif entry == "adapter_constructor":
            _VnMarketDataDailyProvider(
                "dnse", {"HPG": "STOCK"}, source=source,
                source_unavailable_errors=(), _factory_token=adapter_module._FACTORY_TOKEN,
                _config=config,
            )
        else:
            provider.fetch_daily(_request())

    assert error.value.code == expected_code
    assert loader_calls == source.calls == []


def test_factory_rejects_ambiguous_selected_provider():
    config = _authorized_test_config()
    selected = next(item for item in config.sources if item.provider_id == "dnse_vn_market_data")
    config = replace(config, sources=config.sources + (selected,))

    with pytest.raises(ProviderError) as error:
        create_vn_market_data_provider(config)

    assert error.value.code == "PROVIDER_CONFIGURATION_INVALID"


@pytest.mark.parametrize("field,value", [
    ("required_interval", "5m"), ("history_min_years", 2), ("history_max_years", 3),
])
def test_factory_preserves_daily_five_year_selection_policy(field, value):
    config = _authorized_test_config()
    config = replace(config, selection_policy=replace(config.selection_policy, **{field: value}))
    with pytest.raises(ProviderError):
        create_vn_market_data_provider(config)


def test_source_identity_cannot_be_changed_after_authorization():
    source = FakeSource({"HPG": [_row()]})
    provider = _factory("dnse_vn_market_data", source)
    with pytest.raises(AttributeError):
        provider.source_name = "vietcap"
    assert provider.fetch_daily(_request()).provider_id == "dnse_vn_market_data"


def test_unsupported_provider_selection_fails_before_loading_source():
    config = _authorized_test_config()
    config = replace(
        config,
        selection_policy=replace(config.selection_policy, selected_provider_id="vndirect"),
    )

    with pytest.raises(ProviderError) as error:
        create_vn_market_data_provider(
            config,
            _source_loader=lambda name: pytest.fail("unsupported source must not load"),
        )

    assert error.value.code == "PROVIDER_ADAPTER_UNSUPPORTED"


def test_adapter_bypasses_sqlite_cache_layer(monkeypatch):
    def forbidden_connect(*args, **kwargs):
        raise AssertionError("adapter must not initialize the package SQLite cache")

    monkeypatch.setattr(sqlite3, "connect", forbidden_connect)
    provider = _factory("dnse_vn_market_data", FakeSource({"HPG": [_row()]}))

    batch = provider.fetch_daily(_request())

    assert len(batch.records) == 1
