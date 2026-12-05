"""Generated Intraday declarations; no real calendar, provider or data files."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.lineage import RecordLineage, SourceSeriesIdentity
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.intraday.calendar import TradingSegment, TradingSession, SuppliedSessionCalendar
from asm_ml.intraday.contracts import CandleInterval, IntradayHorizon
from asm_ml.intraday.freshness import FreshnessPolicy
from asm_ml.intraday.provider import IntradayProvider
from asm_ml.intraday.schema import (
    IntradayBatch, IntradayProvenance, IntradayProviderStatus, IntradayRawRecord,
    IntradayRequest,
)


ANCHOR = datetime(2026, 1, 7, 2, tzinfo=timezone.utc)
PROVIDER_ID = "synthetic-intraday-fixture"


def supplied_session(*, split=True):
    segments = (TradingSegment(ANCHOR, ANCHOR + timedelta(minutes=10)),)
    if split:
        segments += (TradingSegment(ANCHOR + timedelta(minutes=15), ANCHOR + timedelta(minutes=25)),)
    return TradingSession("synthetic-session-001", date(2026, 1, 7), segments,
                          "Asia/Ho_Chi_Minh", "synthetic-calendar", "fixture-v1",
                          "synthetic:caller-supplied-session")


def request_for(records=None, *, interval=CandleInterval.ONE_MINUTE, session=None,
                symbols=("VIC",), **changes):
    session = supplied_session() if session is None else session
    values = {
        "request_id": "synthetic-intraday-request", "provider_id": PROVIDER_ID,
        "symbols": tuple(symbols), "interval": interval, "session_id": session.session_id,
        "start": session.start, "end": session.end,
        "cutoff": session.end + timedelta(seconds=10), "max_records": 10000,
        "evidence_class": EvidenceClass.SYNTHETIC,
    }
    values.update(changes)
    return IntradayRequest(**values)


def raw_record(start=ANCHOR, *, interval=CandleInterval.ONE_MINUTE, symbol="VIC", close=100,
               volume=10, session=None, fields=None, provider_id=PROVIDER_ID,
               record_id=None, available_at=None, retrieved_at=None):
    """Retain original payload, full source identity and explicit source clocks."""
    session = supplied_session() if session is None else session
    end = start + interval.duration
    record_id = (f"synthetic:intraday:{symbol}:{interval.value}:{start.isoformat()}"
                 if record_id is None else record_id)
    source = ProviderProvenance(
        provider_id, "Generated Intraday fixture", record_id,
        end + timedelta(seconds=5) if retrieved_at is None else retrieved_at,
        end + timedelta(seconds=2) if available_at is None else available_at,
        "synthetic:explicit-availability", "synthetic:fixture-declaration",
    )
    number = Decimal(str(close))
    raw_fields = {
        "symbol": symbol, "interval": interval.value, "event_time": start, "end_time": end,
        "timezone": "UTC", "session_id": session.session_id, "closed": True,
        "open": number, "high": number + 2, "low": number - 2,
        "close": number, "volume": Decimal(str(volume)),
    }
    if fields:
        raw_fields.update(fields)
    raw = RawMarketRecord(record_id, raw_fields, source)
    identity = SourceSeriesIdentity(
        provider_id=provider_id, service_id="synthetic-intraday-service", symbol=symbol,
        source_symbol=symbol, instrument_type="INDEX" if symbol == "VNINDEX" else "STOCK",
        exchange="SYNTHETIC_EXCHANGE", currency=None if symbol == "VNINDEX" else "VND",
        price_unit="index_points" if symbol == "VNINDEX" else "currency_per_share",
        price_scale=Decimal(1), volume_unit="synthetic_units", adjustment_policy="unadjusted",
        adjustment_version="fixture-v1", mapping_version="fixture-v1",
        normalization_version="intraday-normalization-v1", vintage_id="synthetic-vintage-001",
        interval=interval.value, source_resolution=interval.value,
    )
    lineage = RecordLineage(
        identity, record_id, canonical_digest(raw), source, session.session_date,
        "intraday-validation-v1", start, end,
        {"fixture": "synthetic", "closed": True}, {"raw": "retained"},
    )
    provenance = IntradayProvenance(lineage, session.session_id, "UTC", "synthetic:exchange")
    return IntradayRawRecord(raw, provenance)


def raw_records(*, interval=CandleInterval.ONE_MINUTE, session=None, symbols=("VIC",),
                closes=None, volumes=None):
    session = supplied_session() if session is None else session
    starts = session.expected_starts(interval)
    closes = tuple(100 + index for index in range(len(starts))) if closes is None else tuple(closes)
    volumes = tuple(10 + index for index in range(len(starts))) if volumes is None else tuple(volumes)
    if len(closes) != len(starts) or len(volumes) != len(starts):
        raise ValueError("Explicit fixture values must cover every supplied session bar")
    return tuple(raw_record(start, interval=interval, symbol=symbol, close=closes[index],
                            volume=volumes[index], session=session)
                 for symbol in symbols for index, start in enumerate(starts))


def changed_raw(record, **fields):
    """Change generated raw facts and rebind explicit fixture evidence."""
    raw = replace(record.raw, fields={**record.fields, **fields})
    lineage = replace(record.provenance.lineage, raw_record_digest=canonical_digest(raw))
    return replace(record, raw=raw, provenance=replace(record.provenance, lineage=lineage))


def raw_without(record, field):
    fields = dict(record.fields)
    fields.pop(field)
    raw = replace(record.raw, fields=fields)
    lineage = replace(record.provenance.lineage, raw_record_digest=canonical_digest(raw))
    return replace(record, raw=raw, provenance=replace(record.provenance, lineage=lineage))


def changed_source(record, **changes):
    """Change an explicitly supplied synthetic source clock and bind its raw."""
    source = replace(record.raw.provenance, **changes)
    raw = replace(record.raw, provenance=source)
    lineage = replace(record.provenance.lineage, provenance=source,
                      raw_record_digest=canonical_digest(raw))
    return replace(record, raw=raw, provenance=replace(record.provenance, lineage=lineage))


def batch_for(records, request, *, status=IntradayProviderStatus.AVAILABLE):
    return IntradayBatch(request.provider_id, status, tuple(records), request.request_id,
                         EvidenceClass.SYNTHETIC)


def freshness_policy():
    return FreshnessPolicy(timedelta(minutes=1), timedelta(minutes=1))


def quality_for(records=None, *, request=None, session=None, interval=CandleInterval.ONE_MINUTE,
                symbols=("VIC",), policy=None):
    from asm_ml.intraday.validation import validate_intraday_batch

    session = supplied_session() if session is None else session
    records = raw_records(interval=interval, session=session, symbols=symbols) if records is None else tuple(records)
    request = request_for(interval=interval, session=session, symbols=symbols) if request is None else request
    quality = validate_intraday_batch(batch_for(records, request), request=request, session=session,
                                      freshness_policy=freshness_policy() if policy is None else policy)
    return quality, request, session


def feature_cutoffs(quality, *, delay=timedelta(seconds=10)):
    return tuple((record.candle.symbol, record.candle.start, record.candle.end + delay)
                 for record in quality.accepted if record.candle.instrument_type.value == "STOCK")


def feature_fixture(*, interval=CandleInterval.ONE_MINUTE, symbols=("VIC",), config=None,
                    records=None, session=None):
    from asm_ml.intraday.features import IntradayFeatureConfig, build_intraday_features

    quality, request, session = quality_for(records, session=session, interval=interval, symbols=symbols)
    config = IntradayFeatureConfig(tuple(symbol for symbol in symbols if symbol != "VNINDEX")) if config is None else config
    cutoffs = feature_cutoffs(quality)
    features = build_intraday_features(quality, session=session, config=config, cutoffs=cutoffs)
    return features, quality, request, session, config, cutoffs


class SyntheticIntradayProvider(IntradayProvider):
    """Only a test double; no transport, discovery or production permission."""

    def __init__(self, records=(), *, provider_id=PROVIDER_ID,
                 status=IntradayProviderStatus.AVAILABLE, evidence_class=EvidenceClass.SYNTHETIC,
                 error=None, batch=None):
        self._records, self._provider_id, self._status = tuple(records), provider_id, status
        self._evidence_class, self._error, self._batch = evidence_class, error, batch
        self.calls = []

    @property
    def provider_id(self):
        return self._provider_id

    @property
    def status(self):
        return self._status

    @property
    def evidence_class(self):
        return self._evidence_class

    def fetch_intraday(self, request):
        self.calls.append(request)
        if self._error is not None:
            raise self._error
        return self._batch if self._batch is not None else batch_for(self._records, request, status=self._status)


def code_of(value):
    return getattr(value, "value", value)


def issue_codes(quality):
    return {issue.code for issue in quality.issues}


def assert_code(expected, operation):
    import pytest

    with pytest.raises(ContractError) as caught:
        operation()
    assert caught.value.code in expected if isinstance(expected, tuple) else caught.value.code == expected
    return caught.value


__all__ = ["ANCHOR", "PROVIDER_ID", "CandleInterval", "IntradayHorizon", "supplied_session",
           "request_for", "raw_record", "raw_records", "changed_raw", "changed_source", "raw_without", "batch_for",
           "freshness_policy", "quality_for", "feature_cutoffs", "feature_fixture",
           "SyntheticIntradayProvider", "SuppliedSessionCalendar", "code_of", "issue_codes", "assert_code"]
