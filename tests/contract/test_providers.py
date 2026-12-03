"""Provider interface and application entry contracts, using fake data only."""

from datetime import date, datetime, timezone

import pytest

from asm_ml.core.errors import ContractError, ProviderTimeoutError, ProviderUnavailableError
from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.providers import DailyMarketRequest, MarketDataProvider, ProviderBatch, ProviderStatus
from asm_ml.data.provenance import ProviderProvenance
import asm_ml.data.providers as public_providers
from asm_ml.config import load_config
from asm_ml.core.errors import ProviderError
from pathlib import Path


class SyntheticTestProvider(MarketDataProvider):
    """In-memory fixture; never represents actual Vietstock/Vietcap observations."""

    @property
    def provider_id(self):
        return "synthetic"

    @property
    def status(self):
        return ProviderStatus.AVAILABLE

    def fetch_daily(self, request):
        provenance = ProviderProvenance(
            self.provider_id, "Synthetic test provider", "synthetic-1",
            datetime(2025, 1, 6, 9, tzinfo=timezone.utc),
        )
        record = RawMarketRecord(
            "synthetic-1", {"ticker": request.tickers[0], "trading_date": request.start_date},
            provenance,
        )
        return ProviderBatch(self.provider_id, self.status, (record,))


def test_supported_public_application_provider_entry_is_gated():
    assert "create_vn_market_data_provider" in public_providers.__all__
    assert not hasattr(public_providers, "VnMarketDataDailyProvider")
    assert not hasattr(public_providers, "DNSEDailyMarketProvider")
    assert "_VnMarketDataDailyProvider" not in public_providers.__all__


def test_current_config_cannot_create_an_application_provider(monkeypatch):
    from asm_ml.data.providers import vn_market_data_adapter

    def forbidden_loader(name):
        pytest.fail("unselected config must not import a package source")

    monkeypatch.setattr(vn_market_data_adapter, "_load_source", forbidden_loader)
    config = load_config(Path(__file__).parents[2] / "configs")
    with pytest.raises(ProviderError) as error:
        public_providers.create_vn_market_data_provider(config)
    assert error.value.code == "PROVIDER_NOT_SELECTED"


def test_provider_interface_cannot_be_instantiated():
    with pytest.raises(TypeError):
        MarketDataProvider()


def test_synthetic_provider_returns_typed_records_with_provenance():
    request = DailyMarketRequest(("SYN",), date(2025, 1, 6), date(2025, 1, 7), max_records=2)
    batch = SyntheticTestProvider().fetch_daily(request)
    assert batch.status is ProviderStatus.AVAILABLE
    assert len(batch.records) == 1
    assert len(batch.records) <= request.max_records
    assert batch.provenance == (batch.records[0].provenance,)
    assert batch.records[0].provenance.provider_id == "synthetic"


@pytest.mark.parametrize("changes", [
    {"tickers": ()}, {"tickers": ("SYN", "SYN")},
    {"start_date": date(2025, 1, 8)}, {"max_records": 0},
    {"max_records": True}, {"max_records": 100_001},
])
def test_daily_request_has_explicit_safe_bounds(changes):
    values = dict(tickers=("SYN",), start_date=date(2025, 1, 6), end_date=date(2025, 1, 7))
    values.update(changes)
    with pytest.raises(ContractError):
        DailyMarketRequest(**values)


def test_unavailable_is_distinct_from_available_empty_batch():
    unavailable = ProviderBatch("synthetic", ProviderStatus.UNAVAILABLE)
    empty_success = ProviderBatch("synthetic", ProviderStatus.AVAILABLE)
    assert unavailable.records == empty_success.records == ()
    assert unavailable.status is not empty_success.status


def test_provider_cannot_attach_successful_rows_to_unavailable_status():
    request = DailyMarketRequest(("SYN",), date(2025, 1, 6), date(2025, 1, 7))
    records = SyntheticTestProvider().fetch_daily(request).records
    with pytest.raises(ContractError):
        ProviderBatch("synthetic", ProviderStatus.UNAVAILABLE, records)
    with pytest.raises(ContractError) as error:
        ProviderBatch("different-synthetic", ProviderStatus.AVAILABLE, records)
    assert error.value.code == "PROVIDER_MISMATCH"


@pytest.mark.parametrize("error_type,code", [
    (ProviderUnavailableError, "PROVIDER_UNAVAILABLE"),
    (ProviderTimeoutError, "PROVIDER_TIMEOUT"),
])
def test_provider_errors_have_stable_codes(error_type, code):
    error = error_type(provider_id="synthetic")
    assert error.code == code
    assert error.provider_id == "synthetic"
    assert str(error) == error.message
