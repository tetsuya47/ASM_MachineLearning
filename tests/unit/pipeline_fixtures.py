"""Deterministic in-memory Daily pipeline inputs, never market evidence."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.pipeline import DailyPipelineRequest
from asm_ml.data.providers import DailyMarketRequest, MarketDataProvider, ProviderBatch, ProviderStatus
from unit.test_strict_daily import _T, _U, _bundle, _policy


PROVIDER_ID = "synthetic_source"
SYMBOLS = _U.stock_tickers + _U.market_indices


def synthetic_sessions(count=40):
    """Return an explicit fixture calendar without asserting real sessions."""
    return tuple(date(2026, 10, 1) + timedelta(days=index) for index in range(count))


def synthetic_bundle(*, sessions=None):
    """Supply strict full-universe rows with causal per-session source clocks."""
    sessions = tuple(_T if sessions is None else sessions)
    baseline_rows, baseline_metadata = _bundle()
    templates = {
        symbol: (baseline_rows[index * len(_T)], baseline_metadata[index * len(_T)])
        for index, symbol in enumerate(SYMBOLS)
    }
    rows, metadata = [], []
    for symbol_index, symbol in enumerate(SYMBOLS):
        raw, facts = templates[symbol]
        for session_index, session in enumerate(sessions):
            finalized_at = datetime.combine(session, datetime.min.time(), timezone.utc) + timedelta(hours=8)
            record_id = f"synthetic:pipeline:{symbol}:{session.isoformat()}"
            provenance = replace(
                raw.provenance, source_record_id=record_id,
                retrieved_at=finalized_at + timedelta(minutes=10),
                available_at=finalized_at + timedelta(minutes=5),
            )
            close = 100 + symbol_index * 3 + session_index * 2 + (session_index % 3)
            fields = {
                **raw.fields, "trading_date": session, "open": close - 2,
                "high": close + 10, "low": close - 10, "close": close,
                "volume": 10 + session_index,
            }
            rows.append(RawMarketRecord(record_id, fields, provenance))
            metadata.append(replace(facts, finalized_at=finalized_at))
    cutoff = datetime.combine(sessions[-1], datetime.min.time(), timezone.utc) + timedelta(hours=9)
    policy = _policy(
        expected_sessions={symbol: sessions for symbol in SYMBOLS},
        latest_completed_sessions={symbol: sessions[-1] for symbol in SYMBOLS},
        as_of=cutoff, as_of_market_date=sessions[-1],
    )
    return tuple(rows), tuple(metadata), policy


def pipeline_request(*, run_id="synthetic-run-001", dataset_id="synthetic-daily",
                     dataset_version="1", sessions=None, max_records=1000):
    sessions = tuple(_T if sessions is None else sessions)
    return DailyPipelineRequest(
        run_id=run_id, dataset_id=dataset_id, dataset_version=dataset_version,
        acquisition=DailyMarketRequest(SYMBOLS, sessions[0], sessions[-1], max_records),
    )


class SyntheticProvider(MarketDataProvider):
    """Injected fake: stores requests and returns only caller-supplied objects."""

    def __init__(self, records=(), *, batch=None, error=None,
                 status=ProviderStatus.AVAILABLE, provider_id=PROVIDER_ID):
        self._provider_id = provider_id
        self._status = status
        self.batch = batch if batch is not None else ProviderBatch(provider_id, status, tuple(records))
        self.error = error
        self.calls = []

    @property
    def provider_id(self):
        return self._provider_id

    @property
    def status(self):
        return self._status

    def fetch_daily(self, request):
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return self.batch
