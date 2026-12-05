"""Synthetic Intraday quality gates preserving every input and its findings.

No sorting, deduplication, imputation, calendar inference, source fallback or
readiness promotion occurs. Historical causal bars may support features; only
each requested symbol's latest admitted bar is tested against freshness limits.
"""

from dataclasses import replace

from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import Severity
from .calendar import checked_session
from .freshness import FreshnessPolicy, FreshnessStatus, evaluate_freshness
from .normalization import normalize_record, _interval, _timestamp
from .schema import (
    IntradayBatch, IntradayRequest, IntradayProviderStatus, RecordDisposition,
    IntradayIssue, IntradayRecordOutcome, IntradayQualityReport, _fail, _symbol,
)


_REJECT_CODES = frozenset({
    "MISSING_INTRADAY_FIELD", "UNEXPECTED_INTRADAY_FIELD", "INVALID_INTRADAY_SYMBOL",
    "UNSUPPORTED_INTRADAY_INTERVAL", "INVALID_INTRADAY_TIMESTAMP", "INVALID_INTRADAY_TIMEZONE",
    "INVALID_INTRADAY_NUMBER", "INVALID_INTRADAY_CLOSED_STATE",
})


def _raw_key(record):
    fields = record.fields
    symbol = fields.get("symbol")
    if type(symbol) is not str or not _symbol(symbol.strip().upper()):
        return None
    try:
        return symbol.strip().upper(), _interval(fields.get("interval")), _timestamp(fields.get("event_time"), "event_time")
    except ContractError:
        return None


def validate_intraday_batch(batch, *, request, session, freshness_policy):
    """Return complete explicit outcomes for one bounded supplied raw batch."""
    if type(batch) is not IntradayBatch or type(request) is not IntradayRequest:
        _fail("INVALID_INTRADAY_VALIDATION_INPUT", "Exact Intraday batch and request contracts are required.")
    if type(freshness_policy) is not FreshnessPolicy:
        _fail("INVALID_INTRADAY_FRESHNESS", "An explicit supported freshness policy is required.")
    checked_batch, checked_request = replace(batch), replace(request)
    if (checked_batch.content_digest != batch.content_digest
            or checked_request.content_digest != request.content_digest):
        _fail("INTRADAY_BATCH_BINDING_CHANGED", "The retained batch or request no longer matches its recorded source.")
    batch, request, session, freshness_policy = checked_batch, checked_request, checked_session(session), replace(freshness_policy)
    if len(batch.records) > request.max_records:
        _fail("INTRADAY_BATCH_LIMIT_EXCEEDED", "The supplied batch exceeds its explicit requested record limit.")
    if request.session_id != session.session_id:
        _fail("INTRADAY_SESSION_MISMATCH", "The request must identify the explicitly supplied trading session.")
    expected = session.expected_starts(request.interval, start=request.start, end=request.end, cutoff=request.cutoff)
    global_issues, states, keys = [], [], []

    def global_issue(code, message):
        global_issues.append(IntradayIssue(code, Severity.ERROR, message))

    batch_conflict = False
    if batch.provider_id != request.provider_id:
        global_issue("INTRADAY_BATCH_PROVIDER_MISMATCH", "The returned batch provider does not match its request.")
        batch_conflict = True
    if batch.request_id != request.request_id:
        global_issue("INTRADAY_BATCH_REQUEST_MISMATCH", "The returned batch does not identify the exact request.")
        batch_conflict = True
    if batch.status is not IntradayProviderStatus.AVAILABLE:
        global_issue("INTRADAY_PROVIDER_" + batch.status.value, "The supplied synthetic provider batch is not available.")

    def add(index, code, message, *, severity=Severity.ERROR, field=None):
        state, key = states[index], keys[index]
        state["issues"].append(IntradayIssue(
            code=code, severity=severity, message=message, record_index=index,
            record_id=batch.records[index].record_id, field=field,
            symbol=None if key is None else key[0], event_time=None if key is None else key[2],
        ))
        if severity is Severity.ERROR:
            state["quarantine"] = True

    for index, record in enumerate(batch.records):
        keys.append(_raw_key(record))
        states.append({"normalized": None, "issues": [], "reject": False, "quarantine": False})
        state = states[index]
        try:
            normalized = normalize_record(record, session=session, request=request)
            state["normalized"] = normalized
        except ContractError as error:
            # Contract messages are fixed project messages; never include raw
            # values, source exception strings or provider response bodies.
            field = error.field if type(error.field) is str and len(error.field) <= 128 else None
            add(index, error.code, error.message, field=field)
            state["reject"] = error.code in _REJECT_CODES
            continue
        if normalized.normalized_fields:
            add(index, "INTRADAY_CANONICALIZED", "Supported raw representations were explicitly canonicalized.",
                severity=Severity.WARNING)
        candle, lineage = normalized.candle, normalized.source_lineage
        for code, instant, name in (
                ("INTRADAY_FUTURE_EVENT", candle.start, "event_time"),
                ("INTRADAY_FUTURE_EVENT_END", candle.end, "end_time"),
                ("INTRADAY_RETRIEVED_AFTER_CUTOFF", candle.retrieved_at, "retrieved_at"),
                ("INTRADAY_AVAILABLE_AFTER_CUTOFF", candle.available_at, "available_at"),
                ("INTRADAY_FINALIZED_AFTER_CUTOFF", lineage.finalized_at, "finalized_at")):
            if instant is not None and instant > request.cutoff:
                add(index, code, "A retained source clock occurs after the explicit data cutoff.", field=name)
        if candle.available_at is None:
            add(index, "INTRADAY_AVAILABILITY_UNKNOWN", "Unknown availability is retained and blocks an admitted observation.", field="available_at")
        if batch_conflict:
            add(index, "INTRADAY_BATCH_SCOPE_CONFLICT", "The observation belongs to a batch with conflicting request or provider identity.")

    # Find duplicate keys using raw canonical identities, including malformed
    # participants. A good row must not survive alongside a conflicting bad twin.
    by_key, by_series, by_raw_id, by_source_id, latest_seen = {}, {}, {}, {}, {}
    for index, record in enumerate(batch.records):
        by_raw_id.setdefault(record.record_id, []).append(index)
        source = record.provenance.source
        by_source_id.setdefault((source.provider_id, source.source_record_id), []).append(index)
    for index, key in enumerate(keys):
        if key is None:
            continue
        by_key.setdefault(key, []).append(index)
        by_series.setdefault(key[:2], []).append(index)
        previous = latest_seen.get(key[:2])
        if previous is not None and key[2] < keys[previous][2]:
            for participant in (previous, index):
                add(participant, "INTRADAY_OUT_OF_ORDER", "Observed source order is not chronological; input was not sorted.")
        if previous is None or key[2] > keys[previous][2]:
            latest_seen[key[:2]] = index
    for participants in by_key.values():
        if len(participants) > 1:
            for index in participants:
                add(index, "INTRADAY_DUPLICATE_CANDLE", "Every participant in a duplicate candle identity is excluded.")
    for groups in (by_raw_id, by_source_id):
        for participants in groups.values():
            if len(participants) > 1 and len({batch.records[index].content_digest for index in participants}) > 1:
                for index in participants:
                    add(index, "INTRADAY_CONFLICTING_PROVENANCE", "A reused raw or source record identity binds conflicting retained observations.")
    for participants in by_series.values():
        identities = {
            (batch.records[index].provenance.identity.content_digest,
             batch.records[index].provenance.source.provider_name,
             batch.records[index].provenance.source_timezone,
             batch.records[index].provenance.session_id)
            for index in participants
        }
        if len(identities) > 1:
            for index in participants:
                add(index, "INTRADAY_CONFLICTING_PROVENANCE", "A requested series contains conflicting source identities; no source was selected.")

    def admitted(state):
        return state["normalized"] is not None and not state["reject"] and not state["quarantine"]

    freshness = []
    for symbol in request.symbols:
        eligible = [index for index, state in enumerate(states)
                    if admitted(state) and state["normalized"].candle.symbol == symbol]
        if not eligible:
            continue
        latest = max(eligible, key=lambda index: states[index]["normalized"].candle.end)
        assessment = evaluate_freshness(states[latest]["normalized"].candle, cutoff=request.cutoff, policy=freshness_policy)
        freshness.append((symbol, assessment))
        if assessment.status is not FreshnessStatus.FRESH:
            for reason in assessment.reason_codes:
                add(latest, "INTRADAY_" + reason, "The latest admitted source does not satisfy the explicit freshness policy.")

    present = {(state["normalized"].candle.symbol, state["normalized"].candle.start)
               for state in states if admitted(state)}
    missing = tuple(sorted((symbol, start) for symbol in request.symbols for start in expected
                           if (symbol, start) not in present))
    if missing:
        global_issue("INTRADAY_MISSING_INTERVALS", "The admitted data does not cover the exact supplied closed interval grid.")
    outcomes = []
    for record, state in zip(batch.records, states):
        disposition = (RecordDisposition.REJECTED if state["reject"] else RecordDisposition.QUARANTINED
                       if state["quarantine"] else RecordDisposition.WARNING
                       if any(issue.severity is Severity.WARNING for issue in state["issues"]) else RecordDisposition.VALID)
        outcomes.append(IntradayRecordOutcome(record, disposition,
                        state["normalized"] if admitted(state) else None, tuple(state["issues"])))
    issues = tuple(global_issues) + tuple(issue for state in states for issue in state["issues"])
    return IntradayQualityReport(
        request=request, outcomes=tuple(outcomes), issues=issues, batch_digest=batch.content_digest,
        calendar_digest=session.content_digest, expected_count=len(expected) * len(request.symbols),
        missing=missing, freshness=tuple(freshness),
    )


__all__ = ["validate_intraday_batch"]
