"""Raw Intraday normalization/quality contracts over generated source facts."""

from dataclasses import FrozenInstanceError, replace
from datetime import timedelta, timezone
from decimal import Decimal

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.intraday.normalization import normalize_record
from asm_ml.intraday.provider import IntradayProvider
from asm_ml.intraday.schema import (
    IntradayBatch, IntradayProvenance, IntradayProviderStatus, IntradayRawRecord,
    RecordDisposition,
)
from asm_ml.intraday.validation import validate_intraday_batch
from unit.intraday_fixtures import (
    ANCHOR, CandleInterval, PROVIDER_ID, SyntheticIntradayProvider, assert_code,
    batch_for, changed_raw, changed_source, code_of, freshness_policy, issue_codes, quality_for,
    raw_record, raw_records, raw_without, request_for, supplied_session,
)


def test_request_and_source_sidecars_are_explicit_immutable_and_detached():
    symbols = ["VIC"]
    request = request_for(symbols=symbols)
    symbols.clear()
    assert request.symbols == ("VIC",)
    record = raw_record()
    assert record.provenance.source == record.raw.provenance
    assert record.provenance.identity.provider_id == PROVIDER_ID
    assert record.provenance.lineage.raw_record_digest == canonical_digest(record.raw)
    with pytest.raises(FrozenInstanceError):
        request.provider_id = "other"
    with pytest.raises(TypeError):
        record.fields["close"] = Decimal(0)


@pytest.mark.parametrize("changes", [
    {"symbols": ()}, {"symbols": ("VIC", "VIC")}, {"symbols": ("vic",)},
    {"symbols": ("INVALID/SYMBOL",)}, {"interval": "1d"}, {"provider_id": ""},
    {"request_id": ""}, {"session_id": ""}, {"max_records": 0},
    {"max_records": True}, {"max_records": 100001}, {"evidence_class": EvidenceClass.REAL_MARKET},
    {"schema_version": "1.0.0"}, {"end": ANCHOR}, {"cutoff": ANCHOR - timedelta(seconds=1)},
])
def test_request_rejects_ambiguous_or_non_synthetic_scopes(changes):
    assert_code("INVALID_INTRADAY_REQUEST", lambda: request_for(**changes))


@pytest.mark.parametrize("field", ["start", "end", "cutoff"])
def test_request_rejects_naive_clocks(field):
    request = request_for()
    assert_code("INVALID_INTRADAY_TIMESTAMP", lambda: replace(request, **{
        field: getattr(request, field).replace(tzinfo=None)}))


def test_batch_retains_raw_input_order_and_never_claims_real_readiness():
    request = request_for()
    records = raw_records()
    caller = list(records)
    batch = IntradayBatch(PROVIDER_ID, IntradayProviderStatus.AVAILABLE, caller, request.request_id)
    caller.clear()
    assert batch.records == records
    assert batch.evidence_class is EvidenceClass.SYNTHETIC
    with pytest.raises(FrozenInstanceError):
        batch.status = IntradayProviderStatus.FAILED


@pytest.mark.parametrize("status", [status for status in IntradayProviderStatus
                                    if status is not IntradayProviderStatus.AVAILABLE])
def test_unavailable_provider_status_cannot_return_apparently_valid_records(status):
    assert_code("INVALID_INTRADAY_BATCH", lambda: IntradayBatch(
        PROVIDER_ID, status, (raw_record(),), request_for().request_id))


def test_provider_boundary_is_an_abstract_independent_port():
    with pytest.raises(TypeError):
        IntradayProvider()
    records = raw_records()
    provider = SyntheticIntradayProvider(records)
    request = request_for()
    batch = provider.fetch_intraday(request)
    assert provider.calls == [request]
    assert batch.records == records
    assert batch.status is IntradayProviderStatus.AVAILABLE
    assert provider.evidence_class is EvidenceClass.SYNTHETIC


@pytest.mark.parametrize("interval", tuple(CandleInterval))
def test_normalization_preserves_original_raw_and_complete_source_lineage(interval):
    session = supplied_session()
    record = raw_record(interval=interval)
    request = request_for(interval=interval, session=session)
    before = record.content_digest
    normalized = normalize_record(record, session=session, request=request)
    assert normalized.key == ("VIC", interval, ANCHOR)
    assert normalized.candle.closed is True
    assert normalized.candle.start.tzinfo is timezone.utc
    assert normalized.candle.end == ANCHOR + interval.duration
    assert normalized.provenance == record.provenance
    assert normalized.raw_record == record
    assert normalized.source_lineage == record.provenance.lineage
    assert normalized.event_time == ANCHOR
    assert normalized.session_id == session.session_id
    assert record.content_digest == before


def test_documented_symbol_interval_numeric_and_clock_normalization_is_explicit():
    local = timezone(timedelta(hours=7))
    record = raw_record(fields={
        "symbol": " vic ", "interval": " 1M ", "event_time": ANCHOR.astimezone(local).isoformat(),
        "end_time": (ANCHOR + timedelta(minutes=1)).astimezone(local).isoformat(),
        "timezone": "Asia/Ho_Chi_Minh",
        "open": "100", "high": 102, "low": "98.0", "close": 100.0, "volume": "10",
    })
    record = replace(record, provenance=replace(record.provenance, source_timezone="Asia/Ho_Chi_Minh"))
    original_fields = dict(record.fields)
    normalized = normalize_record(record, session=supplied_session(), request=request_for())
    assert normalized.candle.symbol == "VIC"
    assert normalized.candle.interval is CandleInterval.ONE_MINUTE
    assert normalized.candle.start == ANCHOR
    assert normalized.candle.close == Decimal(100)
    assert normalized.candle.volume == Decimal(10)
    assert normalized.normalized_fields
    assert dict(record.fields) == original_fields


@pytest.mark.parametrize("field", [
    "symbol", "interval", "event_time", "end_time", "timezone", "session_id", "closed",
    "open", "high", "low", "close", "volume",
])
def test_missing_required_raw_fields_are_rejected_with_source_retained(field):
    record = raw_without(raw_record(), field)
    quality, _, _ = quality_for((record,))
    assert not quality.accepted
    assert len(quality.outcomes) == 1
    assert quality.outcomes[0].raw_record == record
    assert quality.outcomes[0].disposition in (RecordDisposition.REJECTED, RecordDisposition.QUARANTINED)
    assert quality.outcomes[0].issues


@pytest.mark.parametrize("changes", [
    {"symbol": "INVALID/SYMBOL"}, {"symbol": "OTHER"}, {"interval": "1d"},
    {"event_time": ANCHOR.replace(tzinfo=None)}, {"event_time": "not-an-instant"},
    {"timezone": "not/a-zone"}, {"session_id": "other-session"}, {"closed": False},
    {"closed": 1}, {"close": float("nan")}, {"volume": float("inf")},
    {"volume": -1}, {"volume": True}, {"high": 99}, {"low": 101},
    {"end_time": ANCHOR}, {"event_time": ANCHOR + timedelta(seconds=1)},
])
def test_malformed_raw_values_never_become_accepted_candles(changes):
    record = changed_raw(raw_record(), **changes)
    quality, _, _ = quality_for((record,))
    assert not quality.accepted
    assert quality.issues
    assert quality.status in (RecordDisposition.REJECTED, RecordDisposition.QUARANTINED)
    assert quality.outcomes[0].raw_record.content_digest == record.content_digest


def test_complete_history_is_valid_even_though_older_causal_records_are_old():
    records = raw_records()
    quality, request, session = quality_for(records)
    assert len(quality.accepted) == len(records)
    assert quality.status is RecordDisposition.VALID
    assert quality.missing == ()
    assert len(quality.freshness) == 1
    assert quality.request == request
    assert quality.calendar_digest == session.content_digest
    assert quality.real_readiness_eligible is False
    assert quality.accepted[0].candle.end < request.cutoff - freshness_policy().max_event_age


def test_safe_documented_normalization_is_warning_not_unflagged_valid():
    records = list(raw_records())
    records[0] = changed_raw(records[0], symbol=" vic ")
    quality, _, _ = quality_for(records)
    assert len(quality.accepted) == len(records)
    assert quality.status is RecordDisposition.WARNING
    assert quality.outcomes[0].disposition is RecordDisposition.WARNING


@pytest.mark.parametrize("conflict", [False, True])
def test_duplicate_bars_are_quarantined_without_choosing_first_or_last(conflict):
    records = list(raw_records())
    duplicate = changed_raw(records[0], close=Decimal(101)) if conflict else records[0]
    quality, _, _ = quality_for((records[0], duplicate, *records[1:]))
    key = ("VIC", CandleInterval.ONE_MINUTE, ANCHOR)
    assert not any(record.key == key for record in quality.accepted)
    assert len(quality.quarantined) >= 2
    assert quality.status is RecordDisposition.QUARANTINED


def test_out_of_order_records_are_reported_and_not_silently_sorted():
    records = list(raw_records())
    records[0], records[1] = records[1], records[0]
    quality, _, _ = quality_for(records)
    assert quality.status in (RecordDisposition.REJECTED, RecordDisposition.QUARANTINED)
    assert tuple(outcome.raw_record.record_id for outcome in quality.outcomes) == tuple(record.record_id for record in records)
    assert quality.issues


def test_missing_interval_is_distinct_from_an_explicit_session_break():
    records = raw_records()
    clean, _, _ = quality_for(records)
    missing, _, _ = quality_for(records[:3] + records[4:])
    assert clean.missing == ()
    assert ("VIC", records[3].fields["event_time"]) in missing.missing
    assert all(not ANCHOR + timedelta(minutes=10) <= instant < ANCHOR + timedelta(minutes=15)
               for _, instant in missing.missing)
    assert missing.status is RecordDisposition.QUARANTINED


def test_conflicting_provider_sidecar_is_quarantined_instead_of_rewritten():
    record = raw_record()
    raw = replace(record.raw, provenance=replace(record.raw.provenance, provider_id="other-synthetic-provider"))
    conflicted = replace(record, raw=raw)
    quality, _, _ = quality_for((conflicted,))
    assert not quality.accepted
    assert quality.outcomes[0].raw_record.raw.provenance.provider_id == "other-synthetic-provider"
    assert quality.outcomes[0].raw_record.provenance.identity.provider_id == PROVIDER_ID
    assert quality.status is RecordDisposition.QUARANTINED


def test_available_after_cutoff_is_not_eligible_even_when_event_is_complete():
    session = supplied_session()
    request = request_for(session=session)
    records = list(raw_records(session=session))
    last = records[-1]
    source = replace(last.raw.provenance, available_at=request.cutoff + timedelta(seconds=1),
                     retrieved_at=request.cutoff + timedelta(seconds=2))
    raw = replace(last.raw, provenance=source)
    lineage = replace(last.provenance.lineage, provenance=source, raw_record_digest=canonical_digest(raw))
    records[-1] = IntradayRawRecord(raw, replace(last.provenance, lineage=lineage))
    quality, _, _ = quality_for(records, request=request, session=session)
    assert not any(record.key[2] == last.fields["event_time"] for record in quality.accepted)
    assert quality.status is RecordDisposition.QUARANTINED


def test_unknown_availability_is_retained_and_never_filled_from_retrieval():
    records = list(raw_records())
    records[-1] = changed_source(records[-1], available_at=None, availability_basis=None,
                                 availability_evidence=None)
    quality, _, _ = quality_for(records)
    assert records[-1].provenance.source.available_at is None
    assert "INTRADAY_AVAILABILITY_UNKNOWN" in issue_codes(quality)
    assert not any(item.key[2] == records[-1].fields["event_time"] for item in quality.accepted)
    assert quality.status is RecordDisposition.QUARANTINED


def test_future_observations_cannot_enter_an_earlier_explicit_data_cutoff():
    request = request_for(cutoff=ANCHOR + timedelta(minutes=5, seconds=10))
    quality, _, _ = quality_for(raw_records(), request=request)
    assert all(item.candle.end <= request.cutoff for item in quality.accepted)
    assert "INTRADAY_FUTURE_EVENT" in issue_codes(quality)
    assert "INTRADAY_AVAILABLE_AFTER_CUTOFF" in issue_codes(quality)
    assert quality.status is RecordDisposition.QUARANTINED


@pytest.mark.parametrize("start", [ANCHOR + timedelta(minutes=10), ANCHOR + timedelta(minutes=9, seconds=30)])
def test_raw_bar_inside_or_spanning_an_explicit_break_is_not_admitted(start):
    record = raw_record(start)
    quality, _, _ = quality_for((record,))
    assert not quality.accepted
    assert quality.status is RecordDisposition.QUARANTINED
    assert "INVALID_INTRADAY_CALENDAR" in issue_codes(quality)


def test_quality_report_is_deterministic_and_retains_all_outcome_findings():
    records = raw_records()
    first, _, _ = quality_for(records)
    second, _, _ = quality_for(records)
    assert first.content_digest == second.content_digest
    assert first.accepted == second.accepted
    assert all(issue in first.issues for outcome in first.outcomes for issue in outcome.issues)
    with pytest.raises(FrozenInstanceError):
        first.expected_count = 0


@pytest.mark.parametrize("resolution", ["5m", "1d", None])
def test_native_one_minute_data_cannot_claim_a_different_or_unknown_source_resolution(resolution):
    records = []
    for record in raw_records():
        identity = replace(record.provenance.identity, source_resolution=resolution)
        lineage = replace(record.provenance.lineage, identity=identity)
        records.append(replace(record, provenance=replace(record.provenance, lineage=lineage)))
    quality, _, _ = quality_for(records)
    assert quality.status is RecordDisposition.QUARANTINED
    assert quality.accepted == ()
    assert "INTRADAY_SOURCE_RESOLUTION_MISMATCH" in issue_codes(quality)
    assert tuple(outcome.raw_record for outcome in quality.outcomes) == tuple(records)
