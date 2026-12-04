"""I1-I6 boundary composition using injected synthetic pages, never a provider."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from asm_ml.config import load_config
from asm_ml.data.contracts import InstrumentType, RawMarketRecord
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.providers import (
    DailyMarketRequest, DailyRequestScope, DailySourcePage, RetrievalLimits,
    create_controlled_daily_provider,
)
from asm_ml.data.validation import (
    SecurityRecordMetadata, SecurityValidationPolicy, VolumeState, validate_security_records,
)


DAY = date(2026, 12, 1)
CUTOFF = datetime(2026, 12, 1, 10, tzinfo=timezone.utc)
PROVIDER = "dnse_vn_market_data"


def synthetic_config():
    """Only an isolated configuration assertion; no real approval is granted."""
    config = load_config(Path(__file__).parents[2] / "configs")
    sources = tuple(
        replace(source, availability_status="available", access_status="approved",
                permission_status="approved", verification_status="verified",
                capabilities_verified=True, supported_instruments=("STOCK", "INDEX"),
                supported_intervals=("1D",), permitted_use_cases=("ml_research",),
                permission_evidence_ref="synthetic-only:permission",
                credential_mode="none", required_environment_variables=(),
                credential_configuration_evidence_ref="synthetic-only:no-credentials")
        if source.provider_id == PROVIDER else source
        for source in config.sources
    )
    return replace(config, sources=sources, selection_policy=replace(
        config.selection_policy, selected_provider_id=PROVIDER,
    ))


class SyntheticPages:
    provider_id = PROVIDER

    def __init__(self, *, availability_known):
        self.availability_known = availability_known
        self.calls = []

    def fetch_page(self, request, *, cursor, timeout_seconds,
                   max_response_bytes, remaining_records):
        symbol, = request.tickers
        self.calls.append(symbol)
        assert cursor == DAY and timeout_seconds == 1
        assert max_response_bytes == 128 and remaining_records > 0
        available = CUTOFF - timedelta(minutes=2) if self.availability_known else None
        provenance = ProviderProvenance(
            PROVIDER, "Synthetic page source only", "synthetic-only:" + symbol,
            CUTOFF - timedelta(minutes=1), available,
            "synthetic-only:availability" if available is not None else None,
            "synthetic-only:evidence" if available is not None else None,
        )
        raw = RawMarketRecord("synthetic-only:" + symbol, {
            "trading_date": DAY, "ticker": symbol, "symbol": symbol,
            "source_symbol": "SYNTH_" + symbol,
            "exchange": None, "currency": None, "adjustment_policy": "unknown",
            "open": 100, "high": 110, "low": 90, "close": 105, "volume": 10,
            "data_status": "unvalidated",
        }, provenance)
        return DailySourcePage((raw,), 16, None, True, False, 200, None)


def synthetic_policy(config):
    symbols = config.universe.all_tickers
    return SecurityValidationPolicy(
        universe=config.universe, allowed_provider_ids=frozenset({PROVIDER}),
        expected_sessions={symbol: (DAY,) for symbol in symbols},
        calendar_evidence={symbol: "synthetic-only:calendar" for symbol in symbols},
        calendar_verified={symbol: True for symbol in symbols},
        as_of=CUTOFF, as_of_market_date=DAY, market_timezone="Asia/Ho_Chi_Minh",
        timezone_resolver=lambda name: timezone(timedelta(hours=7), name),
        latest_completed_sessions={symbol: DAY for symbol in symbols},
        completed_session_grace=0, freshness_rule_evidence="synthetic-only:grace0",
        finality_rule_evidence="synthetic-only:finality",
    )


def synthetic_metadata(raw, config):
    symbol = raw.fields["ticker"]
    stock = symbol in config.universe.stock_tickers
    return SecurityRecordMetadata(
        symbol=symbol, source_symbol=raw.fields["source_symbol"],
        instrument_type=InstrumentType.STOCK if stock else InstrumentType.INDEX,
        provider_id=PROVIDER, service_id="synthetic-only:service",
        exchange="SYNTHETIC_VENUE", exchange_evidence="synthetic-only:exchange",
        mapping_version="synthetic-only:m1", mapping_evidence="synthetic-only:mapping",
        normalization_version="synthetic-only:n1", currency="VND" if stock else None,
        price_unit="VND" if stock else "index_points", price_scale=Decimal(1),
        volume_unit="synthetic-only:volume", unit_evidence="synthetic-only:units",
        adjustment_policy="unadjusted", adjustment_version="synthetic-only:a1",
        adjustment_evidence="synthetic-only:basis",
        ohlc_adjustment_bases=("unadjusted",) * 4,
        corporate_action_evidence="synthetic-only:no-conversion",
        vintage_id="synthetic-only:v1", vintage_evidence="synthetic-only:vintage",
        finalized_at=CUTOFF - timedelta(minutes=3),
        finality_evidence="synthetic-only:finalized", facts_verified=True,
        interval="1d", source_resolution="1D", resolution_evidence="synthetic-only:daily-resolution",
        volume_state=VolumeState.OBSERVED, volume_evidence="synthetic-only:observed-volume",
    )


@pytest.mark.parametrize("availability_known", [True, False])
def test_controlled_fake_pages_compose_with_strict_stock_index_validation(availability_known):
    config = synthetic_config()
    source = SyntheticPages(availability_known=availability_known)
    symbols = config.universe.all_tickers
    limits = RetrievalLimits(
        request_timeout_seconds=1, total_duration_seconds=10,
        max_response_bytes=128, max_records=16, max_pages=16, max_requests=16,
        max_retries=0, retry_delay_seconds=0, max_retry_delay_seconds=0,
        minimum_interval_seconds=0,
    )
    workflow = create_controlled_daily_provider(
        config, limits=limits, scope=DailyRequestScope(symbols, DAY, DAY),
        monotonic_fn=lambda: 0, sleep_fn=lambda delay: pytest.fail("no wait expected"),
        _source_loader=lambda selected: source if selected == PROVIDER else pytest.fail("wrong source"),
    )
    operation = workflow.fetch_daily(
        DailyMarketRequest(symbols, DAY, DAY, 16), current_config=config,
    )
    originals = operation.batch.records
    metadata = tuple(synthetic_metadata(raw, config) for raw in originals)
    result = validate_security_records(
        originals, metadata=metadata, policy=synthetic_policy(config),
        provider_status=operation.batch.status,
    )
    assert source.calls == list(symbols)
    assert operation.completed_symbols == symbols
    assert operation.pages == operation.requests == len(originals) == 16
    assert all(actual is original for actual, original in zip(result.records, originals))
    assert all(raw.fields["currency"] is None and raw.fields["adjustment_policy"] == "unknown"
               for raw in originals)
    assert result.real_readiness_eligible is False
    if availability_known:
        assert result.is_valid
        assert len(result.accepted) == 16
        assert sum(row.instrument_type is InstrumentType.STOCK for row in result.accepted) == 10
        assert sum(row.instrument_type is InstrumentType.INDEX for row in result.accepted) == 6
        assert all(row.currency is None for row in result.accepted
                   if row.instrument_type is InstrumentType.INDEX)
        assert result.metadata == metadata and result.accepted_raw_indices == tuple(range(16))
    else:
        assert not result.is_valid and not result.accepted
        assert len(result.quarantine) == 16
        assert "AVAILABILITY_UNKNOWN" in {issue.code for issue in result.issues}
        assert all(raw.provenance.available_at is None for raw in originals)
