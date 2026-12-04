"""D1/D2: synthetic in-memory coverage and existing-validator aggregation only."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from asm_ml.config.loader import UniverseConfig
from asm_ml.data.contracts import DataQualityIssue, InstrumentType, RawMarketRecord, Severity
from asm_ml.data.providers import ProviderStatus
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.readiness.coverage import (
    CoverageWindow, RetrievalChunk, RetrievalScopeEvidence, build_coverage_report,
)
from asm_ml.data.readiness.quality import build_quality_report
from asm_ml.data.readiness import quality as quality_module
from asm_ml.data.validation import (
    SecurityRecordMetadata, SecurityValidationPolicy, VolumeState, validate_security_records,
)


# Explicit synthetic policy inputs; none assert actual market calendar/source facts.
_U = UniverseConfig(
    ("VIC", "VHM", "VCB", "BID", "CTG", "TCB", "VPB", "MBB", "HPG", "GAS"),
    ("VNINDEX", "VN30", "VN100", "HNXINDEX", "HNX30", "HNXUPCOMINDEX"),
    "pending_lecturer_confirmation",
)
_SYMBOLS = _U.stock_tickers + _U.market_indices
_T = (date(2026, 11, 27), date(2026, 11, 30), date(2026, 12, 1))
_AT = datetime(2026, 12, 1, 9, tzinfo=timezone.utc)


def _zone(name):
    assert name == "Asia/Ho_Chi_Minh"
    return timezone(timedelta(hours=7), "SYNTHETIC_MARKET_ZONE")


def _policy(**changes):
    values = dict(
        universe=_U, allowed_provider_ids=frozenset({"synthetic_source"}),
        expected_sessions={symbol: _T for symbol in _SYMBOLS},
        calendar_evidence={symbol: "synthetic-calendar-only" for symbol in _SYMBOLS},
        calendar_verified={symbol: True for symbol in _SYMBOLS},
        as_of=_AT, as_of_market_date=_T[-1], market_timezone="Asia/Ho_Chi_Minh",
        timezone_resolver=_zone, latest_completed_sessions={symbol: _T[-1] for symbol in _SYMBOLS},
        completed_session_grace=0, freshness_rule_evidence="synthetic-zero-grace",
        finality_rule_evidence="synthetic-finality-rule",
    )
    values.update(changes)
    return SecurityValidationPolicy(**values)


def _bundle():
    records, metadata = [], []
    for symbol in _SYMBOLS:
        kind = InstrumentType.STOCK if symbol in _U.stock_tickers else InstrumentType.INDEX
        for session in _T:
            provenance = ProviderProvenance(
                "synthetic_source", "Synthetic source", f"synthetic:{symbol}:{session}",
                _AT - timedelta(minutes=5), _AT - timedelta(minutes=10),
                "synthetic availability", "synthetic availability evidence",
            )
            records.append(RawMarketRecord(provenance.source_record_id, {
                "ticker": symbol, "instrument_type": kind.value, "trading_date": session,
                "open": 100, "high": 110, "low": 90, "close": 105, "volume": 10,
                "currency": "VND" if kind is InstrumentType.STOCK else None,
                "adjustment_policy": "unadjusted", "data_status": "unvalidated",
            }, provenance))
            metadata.append(SecurityRecordMetadata(
                symbol, symbol, kind, "synthetic_source", "synthetic-service",
                "SYNTH_VENUE_A", "synthetic-exchange", "synthetic-mapping-v1",
                "synthetic-alias", "synthetic-normalizer-v1",
                "VND" if kind is InstrumentType.STOCK else None,
                "VND" if kind is InstrumentType.STOCK else "index_points", Decimal("1"),
                "synthetic-volume", "synthetic-units", "unadjusted", "synthetic-basis-v1",
                "synthetic-adjustment", ("unadjusted",) * 4, "synthetic-actions",
                "synthetic-vintage-v1", "synthetic-vintage", _AT - timedelta(minutes=15),
                "synthetic-finality", True,
                interval="1d", source_resolution="1D", resolution_evidence="synthetic:daily-resolution",
                volume_state=VolumeState.OBSERVED, volume_evidence="synthetic:observed-volume",
            ))
    return records, metadata


def _window(**changes):
    values = dict(
        start_date=date(2021, 12, 1), end_date=_T[-1], assessment_as_of_utc=_AT,
        convention_id="WINDOW-P1", owner_decision_ref="synthetic-window-decision",
        owner_decision_verified=True, leap_anniversary_rule=None,
    )
    values.update(changes)
    return CoverageWindow(**values)


def _retrieval(window=None, validation=None):
    window = window or _window()
    counts = {symbol: 3 for symbol in _SYMBOLS}
    if validation is not None:
        counts = {symbol: sum(item is not None and item.symbol == symbol
                              for item in validation.metadata) for symbol in _SYMBOLS}
    return {symbol: RetrievalScopeEvidence(
        window.start_date, window.end_date,
        (RetrievalChunk(window.start_date, window.end_date, counts[symbol], 1,
                        True, False, False, False, "synthetic-terminal"),),
        "synthetic-query", "synthetic-completeness", "synthetic-calendar",
        "synthetic-calendar-v1", window.start_date, window.end_date, (),
    ) for symbol in _SYMBOLS}


def _check(records=None, metadata=None, policy=None):
    if records is None:
        records, metadata = _bundle()
    return validate_security_records(records, metadata=metadata, policy=policy or _policy(),
                                     provider_status=ProviderStatus.AVAILABLE)


def _raw_with(record, **fields):
    return RawMarketRecord(record.record_id, {**record.fields, **fields}, record.provenance)


def _coverage(result=None, policy=None, window=None, retrieval=None, exceptions=()):
    result = result or _check()
    window = window or _window()
    return build_coverage_report(result, policy=policy or _policy(), window=window,
                                 retrieval=_retrieval(window, result) if retrieval is None else retrieval,
                                 exceptions=exceptions)


def _row(report, symbol="VIC"):
    return next(row for row in report["instruments"] if row["symbol"] == symbol)


def test_d1_exact_sixteen_rows_roles_and_supplied_session_ratios_are_not_real_history():
    result = _check()
    report = _coverage(result)
    assert [row["symbol"] for row in report["instruments"]] == list(_SYMBOLS)
    assert report["totals"] == {
        "instrument_count": 16, "raw_count": 48, "accepted_count": 48,
        "quarantined_count": 0, "unattributed_raw_count": 0,
    }
    assert report["software_report_status"] == "PASS"
    for row in report["instruments"]:
        assert row["expected_count"] == row["raw_count"] == row["accepted_count"] == 3
        assert row["coverage_accepted"] == {"numerator": 3, "denominator": 3}
        assert row["missing_accepted_sessions"] == row["extra_raw_sessions"] == []
        assert row["software_coverage_status"] == "PASS"
        assert row["actual_five_year_coverage_status"] == "NOT_VERIFIABLE"
        assert row["role"] == ("prediction_target" if row["symbol"] in _U.stock_tickers else "market_context")
    assert report["evidence_class"] == "synthetic"
    assert report["real_readiness_eligible"] is False
    assert report["coverage_status"] == "NOT_VERIFIABLE"


def test_d1_absent_instrument_still_has_zero_count_and_every_missing_session():
    records, metadata = _bundle()
    result = _check(records[:-3], metadata[:-3])
    report = _coverage(result)
    row = _row(report, "HNXUPCOMINDEX")
    assert len(report["instruments"]) == 16 and row["raw_count"] == row["accepted_count"] == 0
    assert row["missing_raw_sessions"] == row["missing_accepted_sessions"] == [day.isoformat() for day in _T]
    assert row["coverage_accepted"] == {"numerator": 0, "denominator": 3}
    assert report["window"]["end_date"] == _T[-1].isoformat()
    assert row["software_coverage_status"] == "FAIL"


def test_d1_d2_empty_batch_is_failure_even_if_provider_status_is_available():
    result = _check([], [])
    quality = build_quality_report(result, universe=_U, exceptions=())
    coverage = _coverage(result)
    assert "EMPTY_BATCH" in quality["validation_failures"]
    assert quality["software_quality_status"] == coverage["software_report_status"] == "FAIL"
    assert len(quality["instruments"]) == len(coverage["instruments"]) == 16
    assert all(row["raw_count"] == 0 for row in coverage["instruments"])
    assert all(row["coverage_accepted"] == {"numerator": 0, "denominator": 3}
               for row in coverage["instruments"])


def test_d1_malformed_raw_date_remains_an_identified_quarantined_record():
    records, metadata = _bundle()
    records[0] = _raw_with(records[0], trading_date="malformed-synthetic-date")
    result = _check(records, metadata)
    row = _row(_coverage(result))
    assert row["invalid_date_indices"] == [0]
    assert row["raw_count"] == 3 and row["distinct_raw_session_count"] == 2
    assert row["quarantined_count"] == 1 and "INVALID_RAW_DATES" in row["validation_failures"]
    assert result.quarantine[0].raw_record is records[0]


def test_d1_missing_and_extra_sessions_cannot_cancel_at_equal_row_count():
    records, metadata = _bundle()
    extra = date(2026, 11, 28)  # Only declared outside the explicit synthetic calendar.
    records[1] = _raw_with(records[1], trading_date=extra)
    row = _row(_coverage(_check(records, metadata)))
    assert row["raw_count"] == row["expected_count"] == 3
    assert row["missing_raw_sessions"] == [_T[1].isoformat()]
    assert row["extra_raw_sessions"] == [extra.isoformat()]
    assert row["coverage_accepted"] == {"numerator": 2, "denominator": 3}
    assert row["software_coverage_status"] == "FAIL"


def test_d1_rejected_record_does_not_close_an_accepted_session_gap():
    records, metadata = _bundle()
    records[1] = _raw_with(records[1], high=90)
    row = _row(_coverage(_check(records, metadata)))
    assert row["missing_raw_sessions"] == []
    assert row["missing_accepted_sessions"] == [_T[1].isoformat()]
    assert row["coverage_raw"] == {"numerator": 3, "denominator": 3}
    assert row["coverage_accepted"] == {"numerator": 2, "denominator": 3}
    assert row["quarantined_count"] == 1


def test_d1_independent_context_calendar_does_not_force_shared_rows_or_fill():
    records, metadata = _bundle()
    index = next(i for i, item in enumerate(metadata) if item.symbol == "VN30") + 1
    del records[index]
    del metadata[index]
    calendars = {symbol: _T for symbol in _SYMBOLS}
    calendars["VN30"] = (_T[0], _T[2])
    policy = _policy(expected_sessions=calendars)
    result = _check(records, metadata, policy)
    row = _row(_coverage(result, policy), "VN30")
    assert row["expected_count"] == row["accepted_count"] == 2
    assert row["missing_accepted_sessions"] == []
    assert row["software_coverage_status"] == "PASS" and len(result.records) == 47


def test_d1_ordering_is_reported_from_original_input_without_sorting_it():
    records, metadata = _bundle()
    records[0], records[1] = records[1], records[0]
    metadata[0], metadata[1] = metadata[1], metadata[0]
    originals = tuple(records)
    report = _coverage(_check(records, metadata))
    assert _row(report)["out_of_order_indices"] == [1]
    assert _row(report)["software_coverage_status"] == "FAIL"
    assert tuple(records) == originals and all(a is b for a, b in zip(records, originals))


def test_d1_duplicates_are_visible_while_all_copies_remain_quarantined():
    records, metadata = _bundle()
    records.append(records[0])
    metadata.append(metadata[0])
    row = _row(_coverage(_check(records, metadata)))
    assert row["raw_count"] == 4 and row["distinct_raw_session_count"] == 3
    assert row["duplicate_sessions"] == [_T[0].isoformat()] and row["duplicate_extra_rows"] == 1
    assert row["accepted_count"] == 2 and row["quarantined_count"] == 2


@pytest.mark.parametrize("start", [date(2023, 12, 1), date(2021, 12, 2), _T[-1] - timedelta(days=1825)])
def test_d1_shorter_or_fixed_day_window_cannot_replace_five_civil_years(start):
    report = _coverage(window=_window(start_date=start))
    assert "FIVE_YEAR_ANNIVERSARY_MISMATCH" in report["window"]["validation_failures"]
    assert report["window"]["software_window_status"] == "FAIL"


def test_d1_calendar_holiday_boundary_does_not_require_an_observation_on_window_start():
    report = _coverage()
    assert report["window"]["start_date"] == "2021-12-01"
    assert _row(report)["first_expected"] == _T[0].isoformat()
    assert _row(report)["supplied_session_math_status"] == "PASS"
    assert report["actual_five_year_coverage_status"] == "NOT_VERIFIABLE"


def test_d1_missing_tail_cannot_move_the_window_end_to_last_observed_session():
    records, metadata = _bundle()
    keep = [i for i, item in enumerate(records) if item.fields["trading_date"] != _T[-1]]
    result = _check([records[i] for i in keep], [metadata[i] for i in keep])
    report = _coverage(result)
    assert _row(report)["last_raw"] == _T[-2].isoformat()
    assert report["window"]["end_date"] == _T[-1].isoformat()
    report = _coverage(result, window=_window(start_date=date(2021, 11, 30), end_date=_T[-2]))
    assert "WINDOW_END_NOT_LATEST_COMPLETED" in report["window"]["validation_failures"]


@pytest.mark.parametrize("rule,start,status", [
    (None, None, "NOT_VERIFIABLE"),
    (None, date(2019, 2, 28), "NOT_VERIFIABLE"),
    ("february_28", date(2019, 2, 28), "PASS"),
    ("march_1", date(2019, 3, 1), "PASS"),
])
def test_d1_leap_anniversary_has_no_implicit_rule(rule, start, status):
    leap = date(2024, 2, 29)
    policy = _policy(latest_completed_sessions={symbol: leap for symbol in _SYMBOLS})
    report = _coverage(policy=policy, window=_window(start_date=start, end_date=leap, leap_anniversary_rule=rule))
    assert report["window"]["software_window_status"] == status
    if rule is None and start is not None:
        assert "LEAP_ANNIVERSARY_OWNER_DECISION_REQUIRED" in report["window"]["missing_evidence"]


@pytest.mark.parametrize("changes,code", [
    ({"owner_decision_verified": False}, "WINDOW_OWNER_DECISION_REQUIRED"),
    ({"owner_decision_ref": None}, "WINDOW_OWNER_DECISION_REQUIRED"),
    ({"convention_id": None}, "WINDOW_CONVENTION_OWNER_DECISION_REQUIRED"),
    ({"assessment_as_of_utc": None}, "ASSESSMENT_CUTOFF_UNKNOWN"),
    ({"start_date": None}, "WINDOW_DATES_UNKNOWN"),
])
def test_d1_unknown_window_inputs_remain_missing_evidence(changes, code):
    report = _coverage(window=_window(**changes))
    assert code in report["window"]["missing_evidence"]
    assert report["real_readiness_eligible"] is False


@pytest.mark.parametrize("changes,code", [
    ({"convention_id": "unapproved-replacement"}, "UNSUPPORTED_WINDOW_CONVENTION"),
    ({"assessment_as_of_utc": _AT + timedelta(seconds=1)}, "WINDOW_CUTOFF_MISMATCH"),
])
def test_d1_conflicting_window_inputs_are_failures(changes, code):
    assert code in _coverage(window=_window(**changes))["window"]["validation_failures"]


@pytest.mark.parametrize("changes,missing,failed", [
    ({"terminal_confirmed": None}, "CHUNK_COMPLETENESS_UNKNOWN", None),
    ({"terminal_confirmed": False}, None, "CHUNK_TERMINAL_CONFIRMED"),
    ({"partial": True}, None, "CHUNK_PARTIAL"),
    ({"record_cap_reached": True}, None, "CHUNK_RECORD_CAP_REACHED"),
    ({"page_cap_reached": True}, None, "CHUNK_PAGE_CAP_REACHED"),
    ({"raw_count": None}, "CHUNK_ACCOUNTING_UNKNOWN", None),
    ({"raw_count": 2}, None, "CHUNK_RAW_COUNT_MISMATCH"),
    ({"raw_count": -1}, None, "CHUNK_ACCOUNTING_INVALID"),
    ({"page_count": 0}, None, "CHUNK_ACCOUNTING_INVALID"),
    ({"evidence_ref": None}, "CHUNK_EVIDENCE_UNKNOWN", None),
])
def test_d1_truncation_and_unknown_completeness_cannot_be_hidden(changes, missing, failed):
    retrieval = _retrieval()
    scope = retrieval["VIC"]
    retrieval["VIC"] = replace(scope, chunks=(replace(scope.chunks[0], **changes),))
    row = _row(_coverage(retrieval=retrieval))
    if missing:
        assert missing in row["missing_evidence"]
    if failed:
        assert failed in row["validation_failures"]
    assert row["software_coverage_status"] != "PASS"


def test_d1_chunk_union_reports_gaps_and_overlap_without_double_counting_records():
    retrieval = _retrieval()
    scope = retrieval["VIC"]
    base = scope.chunks[0]
    retrieval["VIC"] = replace(scope, chunks=(
        replace(base, end_date=_T[0], raw_count=1),
        replace(base, start_date=_T[0], end_date=_T[0], raw_count=1),
        replace(base, start_date=_T[2], raw_count=1),
    ))
    row = _row(_coverage(retrieval=retrieval))
    assert row["retrieval"]["chunk_missing_sessions"] == [_T[1].isoformat()]
    assert row["retrieval"]["chunk_overlap_sessions"] == [_T[0].isoformat()]
    assert row["raw_count"] == 3 and row["retrieval"]["declared_raw_count"] == 3
    assert "CHUNK_EXPECTED_SESSION_GAP" in row["validation_failures"]
    assert "CHUNK_EXPECTED_SESSION_OVERLAP" in row["validation_failures"]


@pytest.mark.parametrize("scope_change,code", [
    ({"calendar_scope_start": date(2023, 12, 1)}, "CALENDAR_SCOPE_INCOMPLETE"),
    ({"calendar_scope_end": _T[-2]}, "CALENDAR_SCOPE_INCOMPLETE"),
    ({"requested_start": date(2023, 12, 1)}, "REQUEST_WINDOW_MISMATCH"),
])
def test_d1_incomplete_calendar_or_query_window_is_not_excused_by_history_note(scope_change, code):
    retrieval = _retrieval()
    retrieval["VIC"] = replace(retrieval["VIC"], exception_refs=("synthetic-history-only-three-years",), **scope_change)
    row = _row(_coverage(retrieval=retrieval))
    assert code in row["validation_failures"] and row["exceptions_do_not_waive_window"] is True


def test_d1_missing_retrieval_and_calendar_do_not_generate_weekday_calendar_or_aliases():
    result = _check()
    policy = _policy(expected_sessions=None, calendar_evidence=None, calendar_verified=None)
    row = _row(_coverage(result, policy=policy, retrieval={}))
    assert row["expected_sessions"] is row["coverage_accepted"] is None
    assert row["missing_raw_sessions"] is None
    assert "EXPECTED_SESSIONS_UNKNOWN" in row["missing_evidence"]
    assert "RETRIEVAL_SCOPE_UNKNOWN" in row["missing_evidence"]


def test_d1_supplied_session_math_does_not_replace_missing_retrieval_evidence():
    report = _coverage(retrieval={symbol: None for symbol in _SYMBOLS})
    assert _row(report)["supplied_session_math_status"] == "PASS"
    assert _row(report)["software_coverage_status"] == "NOT_VERIFIABLE"
    assert report["software_report_status"] == "NOT_VERIFIABLE"
    assert report["actual_five_year_coverage_status"] == "NOT_VERIFIABLE"


@pytest.mark.parametrize("universe", [
    replace(_U, stock_tickers=("OTHER",) + _U.stock_tickers[1:]),
    replace(_U, stock_tickers=("VN30",) + _U.stock_tickers[1:],
            market_indices=("VNINDEX", "VIC") + _U.market_indices[2:]),
    replace(_U, stock_tickers=_U.stock_tickers[:-1]),
])
def test_d1_d2_fixed_universe_is_not_redefined_by_count_or_role_changes(universe):
    result = _check()
    quality = build_quality_report(result, universe=universe, exceptions=())
    coverage = _coverage(result, policy=_policy(universe=universe))
    for report in (quality, coverage):
        assert len(report["instruments"]) == 16
        assert [row["symbol"] for row in report["instruments"]] == list(_SYMBOLS)
        assert "INVALID_REPORT_UNIVERSE" in report["validation_failures"]
    assert _row(coverage, "VN30")["instrument_type"] == "INDEX"


def test_d2_raw_accepted_quarantined_counts_reconcile_separately_from_issue_counts():
    records, metadata = _bundle()
    records = records[:3] + [records[2], _raw_with(records[2], trading_date=date(2026, 11, 28), high=80)]
    metadata = metadata[:3] + [metadata[2], metadata[2]]
    result = _check(records, metadata)
    report = build_quality_report(result, universe=_U, exceptions=())
    row = _row(report)
    assert row["raw_count"] == 5 and row["accepted_count"] == 2 and row["quarantined_count"] == 3
    assert row["by_code"]["DUPLICATE_SYMBOL_DATE"] == 2
    assert row["by_code"]["INVALID_OHLC_RELATIONSHIP"] == 1
    assert row["by_category"]["duplicates"] == 2
    assert row["issue_count"] > row["quarantined_count"]
    assert report["reconciliation_issues"] == []
    assert report["software_quality_status"] == "FAIL"
    assert all(result.records[i] is record for i, record in enumerate(records))
    assert row["raw_identities"][0]["provenance"]["source_record_id"] == records[0].provenance.source_record_id


@pytest.mark.parametrize("field,value,code", [
    ("open", None, "MISSING_OHLC"), ("close", "bad", "NON_NUMERIC_PRICE"),
    ("high", float("nan"), "NON_NUMERIC_PRICE"), ("low", float("inf"), "NON_NUMERIC_PRICE"),
    ("open", True, "NON_NUMERIC_PRICE"), ("close", 0, "NON_POSITIVE_PRICE"),
    ("volume", None, "MISSING_VOLUME"), ("volume", -1, "NEGATIVE_VOLUME"),
    ("volume", float("inf"), "NON_NUMERIC_VOLUME"), ("volume", False, "NON_NUMERIC_VOLUME"),
    ("high", 80, "INVALID_OHLC_RELATIONSHIP"),
])
def test_d2_numeric_problems_use_existing_validator_reasons_without_repair(field, value, code):
    records, metadata = _bundle()
    records[0] = _raw_with(records[0], **{field: value})
    result = _check(records, metadata)
    report = build_quality_report(result, universe=_U, exceptions=())
    row = _row(report)
    assert row["by_code"][code] >= 1 and row["by_category"]["numeric"] >= 1
    assert row["accepted_count"] == 2 and row["quarantined_count"] == 1
    assert result.records[0] is records[0] and records[0].fields[field] is value
    assert code in report["validation_failures"] and report["real_readiness_eligible"] is False


def test_d2_zero_volume_is_numeric_valid_but_does_not_prove_upstream_missingness_fidelity():
    records, metadata = _bundle()
    records[0] = _raw_with(records[0], volume=0)
    result = _check(records, metadata)
    report = build_quality_report(result, universe=_U, exceptions=())
    assert 0 in result.accepted_raw_indices and result.accepted[0].volume == Decimal("0")
    assert report["software_quality_status"] == "PASS"
    assert report["actual_market_quality_status"] == "NOT_VERIFIABLE"


@pytest.mark.parametrize("metadata_change", [
    {"mapping_evidence": None}, {"unit_evidence": None}, {"vintage_evidence": None},
    {"finalized_at": None}, {"facts_verified": False},
])
def test_d2_unknown_mapping_units_vintage_and_finality_remain_evidence_blockers(metadata_change):
    records, metadata = _bundle()
    metadata[0] = replace(metadata[0], **metadata_change)
    report = build_quality_report(_check(records, metadata), universe=_U, exceptions=())
    assert report["missing_evidence"]
    # The missing fact and the resulting accepted-session gap are both visible.
    assert report["software_quality_status"] != "PASS"
    assert report["real_readiness_eligible"] is False


def test_d2_temporal_cutoff_is_counted_by_instrument_and_cannot_pass_on_raw_coverage():
    records, metadata = _bundle()
    provenance = replace(records[0].provenance, available_at=_AT + timedelta(microseconds=1))
    records[0] = replace(records[0], provenance=provenance)
    result = _check(records, metadata)
    report = build_quality_report(result, universe=_U, exceptions=())
    assert _row(report)["by_code"]["AVAILABILITY_AFTER_CUTOFF"] == 1
    assert _row(report)["by_category"]["temporal"] == 1
    assert _row(_coverage(result))["missing_raw_sessions"] == []
    assert _row(_coverage(result))["missing_accepted_sessions"] == [_T[0].isoformat()]


@pytest.mark.parametrize("code,kind", [
    ("INVALID_OHLC_RELATIONSHIP", "UNRESOLVED_WARNING"),
    ("FUTURE_UNCLASSIFIED_POLICY", "UNCLASSIFIED_ISSUE"),
])
def test_d2_unresolved_warnings_are_preserved_and_block_software_acceptance(code, kind):
    result = _check()
    warning = DataQualityIssue(0, result.records[0].record_id, code, Severity.WARNING,
                               "Synthetic warning", ticker="VIC")
    result = replace(result, issues=result.issues + (warning,))
    report = build_quality_report(result, universe=_U, exceptions=())
    assert _row(report)["by_severity"] == {"warning": 1}
    assert report["issues"][0]["kind"] == kind
    assert code in report["missing_evidence"] and report["software_quality_status"] == "NOT_VERIFIABLE"


@pytest.mark.parametrize("exceptions,code", [
    (None, "EXCEPTIONS_NOT_REVIEWED"),
    (({"symbol": "VIC", "resolved": False},), "EXCEPTION_UNRESOLVED"),
    (({"symbol": "VIC", "resolved": True, "evidence_ref": "synthetic-ref"},), "EXCEPTION_UNRESOLVED"),
])
def test_d2_exceptions_require_explicit_review_and_disposition(exceptions, code):
    report = build_quality_report(_check(), universe=_U, exceptions=exceptions)
    assert code in report["missing_evidence"] and report["software_quality_status"] == "NOT_VERIFIABLE"


def test_d2_caller_exception_flags_never_claim_independent_evidence_review():
    report = build_quality_report(_check(), universe=_U, exceptions=(
        {"exception_id": "synthetic-exception", "symbol": "VIC", "affected_sessions": (_T[0],),
         "exception_type": "invalid_row", "rule_id": "synthetic-rule", "rule_version": "synthetic-v1",
         "reviewer": "synthetic-reviewer", "acceptance_impact": "documentation_only",
         "resolved": True, "evidence_ref": "synthetic-ref", "disposition": "synthetic-reviewed"},
    ))
    assert report["exceptions"][0]["caller_declared_resolved"] is True
    assert report["exceptions"][0]["independently_verified"] is False
    assert report["real_readiness_eligible"] is False


def _exception_with_decimal(value):
    return {
        "exception_id": "synthetic-decimal-exception", "symbol": "VIC",
        "affected_sessions": (_T[0],), "exception_type": "invalid_row",
        "rule_id": "synthetic-rule", "rule_version": "synthetic-v1",
        "reviewer": "synthetic-reviewer", "acceptance_impact": "documentation_only",
        "resolved": True, "evidence_ref": "synthetic-ref", "disposition": "synthetic-reviewed",
        "metadata_value": value,
    }


@pytest.mark.parametrize("value", [
    Decimal("0"), Decimal("-0.00"), Decimal("123.4500"), Decimal("0.001"),
    Decimal("0E+3"), Decimal("1E+4095"), Decimal("-1E-4093"),
])
def test_d2_bounded_decimal_exception_metadata_keeps_its_exact_display(value):
    report = build_quality_report(_check(), universe=_U, exceptions=(_exception_with_decimal(value),))
    exception = report["exceptions"][0]
    assert exception["details"]["metadata_value"] == format(value, "f")
    assert exception["caller_declared_resolved"] is True


@pytest.mark.parametrize("value", [
    Decimal("1E+1000000"), Decimal("1E-1000000"),
    Decimal("-1E+4095"), Decimal("-1E-4094"),
])
def test_d2_oversized_decimal_exception_metadata_is_rejected_before_format(monkeypatch, value):
    def forbidden_format(*args, **kwargs):
        pytest.fail("Oversized Decimal must be rejected before fixed-point formatting.")

    monkeypatch.setattr(quality_module, "format", forbidden_format, raising=False)
    report = build_quality_report(_check(), universe=_U, exceptions=(_exception_with_decimal(value),))
    assert "EXCEPTION_SCHEMA_INVALID" in report["validation_failures"]
    assert report["exceptions"][0]["details"] == {"unsupported_declaration_values": True}
    assert report["software_quality_status"] == "FAIL"


@pytest.mark.parametrize("change,code", [
    ({"accepted_raw_indices": (999,) + tuple(range(1, 48))}, "RESULT_ACCEPTED_INDEX_INVALID"),
    ({"accepted_raw_indices": (0,) + tuple(range(47))}, "RESULT_ACCEPTED_INDEX_DUPLICATE"),
    ({"accepted_raw_indices": tuple(range(47))}, "RESULT_ACCEPTED_COUNT_MISMATCH"),
    ({"metadata": ()}, "RESULT_METADATA_COUNT_MISMATCH"),
])
def test_d2_inconsistent_result_accounting_cannot_be_silently_reported_as_pass(change, code):
    report = build_quality_report(replace(_check(), **change), universe=_U, exceptions=())
    assert code in report["validation_failures"] and report["software_quality_status"] == "FAIL"


def test_d1_d2_reports_are_deterministic_and_caller_data_remains_immutable():
    result = _check()
    retrieval = _retrieval(validation=result)
    policy = _policy()
    left = build_coverage_report(result, policy=policy, window=_window(), retrieval=retrieval)
    right = build_coverage_report(result, policy=policy, window=_window(), retrieval=dict(reversed(tuple(retrieval.items()))))
    assert left == right
    quality = build_quality_report(result, universe=_U, exceptions=())
    quality["instruments"][0]["raw_identities"][0]["provenance"]["provider_name"] = "changed report only"
    assert result.records[0].provenance.provider_name == "Synthetic source"
    assert build_quality_report(result, universe=_U, exceptions=())["instruments"][0]["raw_identities"][0]["provenance"]["provider_name"] == "Synthetic source"
