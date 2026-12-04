"""Pure coverage arithmetic over explicitly supplied synthetic evidence.

Supplied-session math and declared calendar scope are separate from actual
five-year market coverage, which this offline report never verifies or approves.
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime

from asm_ml.data.validation import SecurityValidationPolicy, SecurityValidationResult
from asm_ml.data.validation.daily import _parse_date
from .quality import _exception_assessment, _inventory, _issue_kind, _json_safe, _known


@dataclass(frozen=True, slots=True)
class CoverageWindow:
    start_date: date | None
    end_date: date | None
    assessment_as_of_utc: datetime | None
    convention_id: str | None
    owner_decision_ref: str | None
    owner_decision_verified: bool | None
    leap_anniversary_rule: str | None


@dataclass(frozen=True, slots=True)
class RetrievalChunk:
    start_date: date | None
    end_date: date | None
    raw_count: int | None
    page_count: int | None
    terminal_confirmed: bool | None
    partial: bool | None
    record_cap_reached: bool | None
    page_cap_reached: bool | None
    evidence_ref: str | None


@dataclass(frozen=True, slots=True)
class RetrievalScopeEvidence:
    requested_start: date | None
    requested_end: date | None
    chunks: tuple[RetrievalChunk, ...] | None
    query_evidence_ref: str | None
    completeness_evidence_ref: str | None
    calendar_id: str | None
    calendar_version: str | None
    calendar_scope_start: date | None
    calendar_scope_end: date | None
    exception_refs: tuple[str, ...] | None

    def __post_init__(self):
        if self.chunks is not None:
            object.__setattr__(self, "chunks", tuple(self.chunks))
        if self.exception_refs is not None:
            object.__setattr__(self, "exception_refs", tuple(self.exception_refs))


def _status(missing, failed) -> str:
    return "FAIL" if failed else "NOT_VERIFIABLE" if missing else "PASS"


def _bounds(values) -> tuple[str | None, str | None]:
    return (min(values).isoformat(), max(values).isoformat()) if values else (None, None)


def _ratio(observed, expected):
    if not expected:
        return None
    return {"numerator": len(observed & expected), "denominator": len(expected)}


def _window_report(window, policy, symbols):
    missing, failed = [], []
    start, end = window.start_date, window.end_date
    if window.convention_id is None or not _known(window.convention_id):
        missing.append("WINDOW_CONVENTION_OWNER_DECISION_REQUIRED")
    elif window.convention_id != "WINDOW-P1":
        failed.append("UNSUPPORTED_WINDOW_CONVENTION")
    if window.owner_decision_verified is not True or not _known(window.owner_decision_ref):
        missing.append("WINDOW_OWNER_DECISION_REQUIRED")
    instant = window.assessment_as_of_utc
    if not isinstance(instant, datetime) or instant.tzinfo is None or instant.utcoffset() is None:
        missing.append("ASSESSMENT_CUTOFF_UNKNOWN")
    elif policy.as_of is None or instant != policy.as_of:
        failed.append("WINDOW_CUTOFF_MISMATCH")
    valid_bounds = type(start) is date and type(end) is date
    if not valid_bounds:
        missing.append("WINDOW_DATES_UNKNOWN")
    elif start > end or end.year <= 5:
        failed.append("INVALID_WINDOW")
    else:
        try:
            anniversary = end.replace(year=end.year - 5)
        except ValueError:
            if window.leap_anniversary_rule == "february_28":
                anniversary = date(end.year - 5, 2, 28)
            elif window.leap_anniversary_rule == "march_1":
                anniversary = date(end.year - 5, 3, 1)
            else:
                anniversary = None
                missing.append("LEAP_ANNIVERSARY_OWNER_DECISION_REQUIRED")
        if anniversary is not None and start != anniversary:
            failed.append("FIVE_YEAR_ANNIVERSARY_MISMATCH")
    latest = policy.latest_completed_sessions or {}
    if not symbols or any(type(latest.get(symbol)) is not date for symbol in symbols):
        missing.append("LATEST_COMPLETED_SCOPE_UNKNOWN")
    elif valid_bounds and end != max(latest[symbol] for symbol in symbols):
        failed.append("WINDOW_END_NOT_LATEST_COMPLETED")
    return {
        "start_date": _json_safe(start), "end_date": _json_safe(end),
        "assessment_as_of_utc": _json_safe(instant), "convention_id": window.convention_id,
        "owner_decision_ref": window.owner_decision_ref,
        "caller_asserts_decision_verified": window.owner_decision_verified,
        "leap_anniversary_rule": window.leap_anniversary_rule,
        "software_window_status": _status(missing, failed),
        "independently_verified": False, "missing_evidence": missing,
        "validation_failures": failed,
    }


def _scope_report(scope, window, expected, raw_count):
    missing, failed, calendar_missing, calendar_failed = [], [], [], []
    if scope is None:
        return {"missing_evidence": ["RETRIEVAL_SCOPE_UNKNOWN", "CALENDAR_SCOPE_UNKNOWN"],
                "validation_failures": [], "calendar_scope_status": "NOT_VERIFIABLE",
                "requested_start": None, "requested_end": None, "chunks": [],
                "query_evidence_ref": None, "completeness_evidence_ref": None,
                "calendar_id": None, "calendar_version": None,
                "calendar_scope_start": None, "calendar_scope_end": None,
                "calendar_scope_independently_verified": False,
                "chunk_missing_sessions": None, "chunk_overlap_sessions": None,
                "page_count": None, "declared_raw_count": None, "exception_refs": None}
    if not isinstance(scope, RetrievalScopeEvidence):
        raise TypeError("retrieval values must be RetrievalScopeEvidence or None")
    for name in ("query_evidence_ref", "completeness_evidence_ref"):
        if not _known(getattr(scope, name)):
            missing.append(name.upper() + "_UNKNOWN")
    for name in ("requested_start", "requested_end"):
        if type(getattr(scope, name)) is not date:
            missing.append("REQUEST_BOUNDS_UNKNOWN")
    if (type(scope.requested_start) is date and type(scope.requested_end) is date
            and (scope.requested_start != window.start_date or scope.requested_end != window.end_date)):
        failed.append("REQUEST_WINDOW_MISMATCH")
    for name in ("calendar_id", "calendar_version"):
        if not _known(getattr(scope, name)):
            calendar_missing.append(name.upper() + "_UNKNOWN")
    if type(scope.calendar_scope_start) is not date or type(scope.calendar_scope_end) is not date:
        calendar_missing.append("CALENDAR_SCOPE_UNKNOWN")
    elif type(window.start_date) is date and type(window.end_date) is date:
        if scope.calendar_scope_start > window.start_date or scope.calendar_scope_end < window.end_date:
            calendar_failed.append("CALENDAR_SCOPE_INCOMPLETE")
        if scope.calendar_scope_start > scope.calendar_scope_end:
            calendar_failed.append("CALENDAR_SCOPE_INVALID")
    if scope.exception_refs is None or any(not _known(ref) for ref in scope.exception_refs):
        missing.append("EXCEPTION_REFS_UNREVIEWED")
    chunks, covered, pages, declared_raw = [], Counter(), 0, 0
    accounting_known = True
    if not scope.chunks:
        missing.append("CHUNK_COMPLETENESS_UNKNOWN")
    for index, chunk in enumerate(scope.chunks or ()):
        if not isinstance(chunk, RetrievalChunk):
            raise TypeError("chunks must contain RetrievalChunk values")
        if not _known(chunk.evidence_ref):
            missing.append("CHUNK_EVIDENCE_UNKNOWN")
        valid = type(chunk.start_date) is date and type(chunk.end_date) is date
        if not valid:
            missing.append("CHUNK_BOUNDS_UNKNOWN")
        elif chunk.start_date > chunk.end_date:
            failed.append("CHUNK_BOUNDS_INVALID")
        else:
            if (type(scope.requested_start) is date and chunk.start_date < scope.requested_start
                    or type(scope.requested_end) is date and chunk.end_date > scope.requested_end):
                failed.append("CHUNK_OUTSIDE_REQUEST")
            for session in expected or ():
                if chunk.start_date <= session <= chunk.end_date:
                    covered[session] += 1
        for name, minimum in (("raw_count", 0), ("page_count", 1)):
            value = getattr(chunk, name)
            if value is None:
                missing.append("CHUNK_ACCOUNTING_UNKNOWN")
                accounting_known = False
            elif type(value) is not int or value < minimum:
                failed.append("CHUNK_ACCOUNTING_INVALID")
                accounting_known = False
            elif name == "raw_count":
                declared_raw += value
            else:
                pages += value
        for name, required in (("terminal_confirmed", True), ("partial", False),
                               ("record_cap_reached", False), ("page_cap_reached", False)):
            value = getattr(chunk, name)
            if type(value) is not bool:
                missing.append("CHUNK_COMPLETENESS_UNKNOWN")
            elif value is not required:
                failed.append("CHUNK_" + name.upper())
        chunks.append({"index": index, **{name: _json_safe(getattr(chunk, name)) for name in chunk.__dataclass_fields__}})
    chunk_missing = sorted(set(expected or ()) - set(covered)) if expected is not None else None
    overlaps = sorted(session for session, count in covered.items() if count > 1)
    if chunk_missing:
        failed.append("CHUNK_EXPECTED_SESSION_GAP")
    if overlaps:
        failed.append("CHUNK_EXPECTED_SESSION_OVERLAP")
    if accounting_known and scope.chunks and declared_raw != raw_count:
        failed.append("CHUNK_RAW_COUNT_MISMATCH")
    return {
        "requested_start": _json_safe(scope.requested_start), "requested_end": _json_safe(scope.requested_end),
        "query_evidence_ref": scope.query_evidence_ref,
        "completeness_evidence_ref": scope.completeness_evidence_ref,
        "calendar_id": scope.calendar_id, "calendar_version": scope.calendar_version,
        "calendar_scope_start": _json_safe(scope.calendar_scope_start),
        "calendar_scope_end": _json_safe(scope.calendar_scope_end),
        "calendar_scope_status": _status(calendar_missing, calendar_failed),
        "calendar_scope_independently_verified": False,
        "chunks": chunks, "chunk_missing_sessions": _json_safe(chunk_missing),
        "chunk_overlap_sessions": _json_safe(overlaps),
        "page_count": pages if accounting_known and scope.chunks else None,
        "declared_raw_count": declared_raw if accounting_known and scope.chunks else None,
        "exception_refs": _json_safe(scope.exception_refs),
        "missing_evidence": sorted(set(missing + calendar_missing)),
        "validation_failures": sorted(set(failed + calendar_failed)),
    }


def build_coverage_report(
    validation: SecurityValidationResult, *, policy: SecurityValidationPolicy,
    window: CoverageWindow, retrieval: Mapping[str, RetrievalScopeEvidence | None],
    exceptions=None,
) -> dict[str, object]:
    """Build deterministic coverage facts, never real-history acceptance."""
    if not isinstance(policy, SecurityValidationPolicy) or not isinstance(window, CoverageWindow):
        raise TypeError("Explicit SecurityValidationPolicy and CoverageWindow are required")
    if not isinstance(retrieval, Mapping):
        raise TypeError("retrieval must be an explicit per-instrument mapping")
    inventory = _inventory(validation, policy.universe)
    symbols = inventory["symbols"]
    # Missing exception review (exceptions=None) is never silently treated as an
    # empty reviewed set; _exception_assessment emits EXCEPTIONS_NOT_REVIEWED.
    exception_rows, exception_missing, exception_failed = _exception_assessment(
        exceptions, validation, inventory, window=window,
    )
    window_data = _window_report(window, policy, symbols)
    missing = ["window:" + code for code in window_data["missing_evidence"]]
    failed = ["window:" + code for code in window_data["validation_failures"]]
    missing.extend(exception_missing)
    failed.extend(exception_failed)
    if set(retrieval) != set(symbols):
        missing.append("RETRIEVAL_SCOPE_SYMBOL_MISMATCH")
    if set(retrieval) - set(symbols):
        failed.append("UNEXPECTED_RETRIEVAL_SYMBOL")
    rows = []
    for symbol in symbols:
        local_missing, local_failed = [], []
        supplied_sessions = (policy.expected_sessions or {}).get(symbol)
        expected = (set(supplied_sessions) if supplied_sessions
                    and all(type(session) is date for session in supplied_sessions) else None)
        if expected is None:
            local_missing.append("EXPECTED_SESSIONS_UNKNOWN")
        if (policy.calendar_verified is None or policy.calendar_verified.get(symbol) is not True
                or policy.calendar_evidence is None or not _known(policy.calendar_evidence.get(symbol))):
            local_missing.append("CALENDAR_UNVERIFIED")
        raw_indices = inventory["raw_by_symbol"][symbol]
        raw_dates, invalid_dates = [], []
        for index in raw_indices:
            session = _parse_date(validation.records[index].fields.get("trading_date"))
            if session is None:
                invalid_dates.append(index)
            else:
                raw_dates.append(session)
        raw_set, duplicates = set(raw_dates), Counter(raw_dates)
        accepted_dates = [row.trading_date for _, row in inventory["accepted_entries"] if row.symbol == symbol]
        accepted_set = set(accepted_dates)
        raw_missing = sorted(expected - raw_set) if expected is not None else None
        accepted_missing = sorted(expected - accepted_set) if expected is not None else None
        raw_extra = sorted(raw_set - expected) if expected is not None else None
        accepted_extra = sorted(accepted_set - expected) if expected is not None else None
        out_of_window = sorted(session for session in raw_set if (
            type(window.start_date) is date and session < window.start_date
            or type(window.end_date) is date and session > window.end_date))
        duplicate_dates = sorted(session for session, count in duplicates.items() if count > 1)
        if raw_missing:
            local_failed.append("MISSING_RAW_SESSIONS")
        if accepted_missing:
            local_failed.append("MISSING_ACCEPTED_SESSIONS")
        if raw_extra or accepted_extra:
            local_failed.append("EXTRA_SESSIONS")
        if out_of_window:
            local_failed.append("OUT_OF_WINDOW_OBSERVATIONS")
        if duplicate_dates or len(accepted_dates) != len(accepted_set):
            local_failed.append("DUPLICATE_SESSIONS")
        if invalid_dates:
            local_failed.append("INVALID_RAW_DATES")
        if expected and any(type(window.start_date) is date and session < window.start_date
                            or type(window.end_date) is date and session > window.end_date for session in expected):
            local_failed.append("EXPECTED_SESSIONS_OUTSIDE_WINDOW")
        latest = (policy.latest_completed_sessions or {}).get(symbol)
        if type(latest) is not date:
            local_missing.append("LATEST_COMPLETED_SESSION_UNKNOWN")
        elif expected and max(expected) != latest:
            local_failed.append("LATEST_EXPECTED_SESSION_MISMATCH")
        existing_issues = [issue for issue in validation.issues if issue.ticker == symbol or issue.record_index in raw_indices]
        ordering = sorted({issue.record_index for issue in existing_issues if issue.code == "OUT_OF_ORDER" and issue.record_index is not None})
        if ordering:
            local_failed.append("OUT_OF_ORDER")
        for issue in existing_issues:
            kind = _issue_kind(issue.code, issue.severity.value)
            (local_failed if kind == "VALIDATION_FAILURE" else local_missing if kind != "INFORMATION" else []).append(issue.code)
        scope_data = _scope_report(retrieval.get(symbol), window, expected, len(raw_indices))
        math_status = _status(local_missing, local_failed)
        local_missing.extend(scope_data["missing_evidence"])
        local_failed.extend(scope_data["validation_failures"])
        declared_refs = scope_data.get("exception_refs") or ()
        linked_exceptions = []
        for reference in declared_refs:
            matches = [item for item in exception_rows if reference in (
                item["exception_id"], item["details"].get("evidence_ref"))]
            if not matches:
                local_missing.append("EXCEPTION_DETAILS_NOT_SUPPLIED")
            elif len(matches) != 1:
                local_failed.append("EXCEPTION_REFERENCE_AMBIGUOUS")
            elif matches[0]["symbol"] != symbol:
                local_failed.append("EXCEPTION_REFERENCE_SCOPE_MISMATCH")
            else:
                linked_exceptions.append(matches[0])
        for item in exception_rows:
            if item["symbol"] == symbol and item not in linked_exceptions:
                local_missing.append("EXCEPTION_COVERAGE_LINK_MISSING")
        exception_views = []
        for item in linked_exceptions:
            local_missing.extend(item["missing_evidence"])
            local_failed.extend(item["validation_failures"])
            sessions = set(item["affected_sessions"])
            first, last = item["scope_start"], item["scope_end"]

            def in_scope(session):
                value = session.isoformat()
                return value in sessions if sessions else first is not None and last is not None and first <= value <= last

            exception_views.append({**item, "coverage_links": {
                "report_type": "daily_coverage", "symbol": symbol,
                "query_evidence_ref": scope_data.get("query_evidence_ref"),
                "completeness_evidence_ref": scope_data.get("completeness_evidence_ref"),
                "expected_sessions": _json_safe(sorted(session for session in expected or () if in_scope(session))),
                "missing_raw_sessions": _json_safe([session for session in raw_missing or () if in_scope(session)]),
                "missing_accepted_sessions": _json_safe([session for session in accepted_missing or () if in_scope(session)]),
            }})
        first_raw, last_raw = _bounds(raw_set)
        first_accepted, last_accepted = _bounds(accepted_set)
        first_expected, last_expected = _bounds(expected)
        metadata = [validation.metadata[index] for index in raw_indices if index < len(validation.metadata) and validation.metadata[index] is not None]
        identities = {name: sorted({getattr(item, name) for item in metadata if isinstance(getattr(item, name), str)})
                      for name in ("source_symbol", "provider_id", "service_id", "exchange", "mapping_version", "normalization_version")}
        row = {
            "symbol": symbol, "role": inventory["roles"][symbol],
            "instrument_type": "STOCK" if inventory["roles"][symbol] == "prediction_target" else "INDEX",
            "canonical_interval": "1d", "identities": identities,
            "raw_count": len(raw_indices), "distinct_raw_session_count": len(raw_set),
            "accepted_count": len(accepted_dates), "distinct_accepted_session_count": len(accepted_set),
            "quarantined_count": len(inventory["quarantine_by_symbol"][symbol]),
            "expected_count": len(expected) if expected is not None else None,
            "first_raw": first_raw, "last_raw": last_raw,
            "first_accepted": first_accepted, "last_accepted": last_accepted,
            "first_expected": first_expected, "last_expected": last_expected,
            "latest_completed_session": _json_safe(latest),
            "expected_sessions": _json_safe(sorted(expected)) if expected is not None else None,
            "raw_sessions": _json_safe(sorted(raw_set)), "accepted_sessions": _json_safe(sorted(accepted_set)),
            "missing_raw_sessions": _json_safe(raw_missing), "missing_accepted_sessions": _json_safe(accepted_missing),
            "extra_raw_sessions": _json_safe(raw_extra), "extra_accepted_sessions": _json_safe(accepted_extra),
            "out_of_window_sessions": _json_safe(out_of_window), "duplicate_sessions": _json_safe(duplicate_dates),
            "duplicate_extra_rows": sum(count - 1 for count in duplicates.values()),
            "out_of_order_indices": ordering, "invalid_date_indices": invalid_dates,
            "coverage_raw": _ratio(raw_set, expected), "coverage_accepted": _ratio(accepted_set, expected),
            "supplied_session_math_status": math_status,
            "software_coverage_status": _status(
                local_missing + window_data["missing_evidence"],
                local_failed + window_data["validation_failures"],
            ),
            "calendar_scope_status": scope_data["calendar_scope_status"],
            "actual_five_year_coverage_status": "NOT_VERIFIABLE",
            "retrieval": scope_data, "exceptions_do_not_waive_window": True,
            "exceptions": exception_views,
            "missing_evidence": sorted(set(local_missing)), "validation_failures": sorted(set(local_failed)),
        }
        rows.append(row)
        missing.extend(symbol + ":" + code for code in row["missing_evidence"])
        failed.extend(symbol + ":" + code for code in row["validation_failures"])
    attributed = {index for values in inventory["raw_by_symbol"].values() for index in values}
    for issue in validation.issues:
        if (issue.record_index is None and issue.ticker not in symbols
                or issue.record_index is not None and issue.record_index not in attributed):
            kind = _issue_kind(issue.code, issue.severity.value)
            if kind == "VALIDATION_FAILURE":
                failed.append("batch:" + issue.code)
            elif kind != "INFORMATION":
                missing.append("batch:" + issue.code)
    failed.extend(item["code"] for item in inventory["reconciliation_issues"])
    return {
        "schema_version": "1.0.0", "report_type": "daily_coverage",
        "evidence_class": "synthetic", "real_readiness_eligible": False,
        "window": window_data, "instruments": rows,
        "software_report_status": _status(missing, failed),
        "coverage_status": "FAIL" if failed else "NOT_VERIFIABLE",
        "actual_five_year_coverage_status": "NOT_VERIFIABLE",
        "missing_evidence": sorted(set(missing)), "validation_failures": sorted(set(failed)),
        "reconciliation_issues": inventory["reconciliation_issues"],
        "exceptions": exception_rows,
        "exceptions_review_status": "NOT_VERIFIABLE" if exception_missing or exception_failed else "CALLER_DECLARED",
        "totals": {"instrument_count": len(rows), "raw_count": len(validation.records),
                   "accepted_count": len(validation.accepted), "quarantined_count": len(inventory["quarantined_indices"]),
                   "unattributed_raw_count": sum(item["symbol"] is None for item in inventory["identities"].values())},
    }


__all__ = ["CoverageWindow", "RetrievalChunk", "RetrievalScopeEvidence", "build_coverage_report"]
