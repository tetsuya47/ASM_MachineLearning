"""B5 structured exception contracts and report links using synthetic inputs only."""

from dataclasses import asdict, replace
from datetime import date, datetime, timezone

import pytest

from asm_ml.data.readiness import ReadinessException, build_evidence_package, package_to_dict, verify_evidence_binding
from asm_ml.data.readiness.coverage import build_coverage_report
from asm_ml.data.readiness.quality import build_quality_report
from unit.test_data_readiness_reports import _check, _policy, _retrieval, _row, _window, _T, _U


def _exception(**changes):
    values = dict(
        exception_id="synthetic-exception", symbol="VIC", affected_sessions=(_T[0],),
        exception_type="invalid_row", evidence_ref="synthetic-exception-evidence",
        rule_id="synthetic-exception-rule", rule_version="synthetic-v1",
        reviewer="synthetic-reviewer", disposition="documented", acceptance_impact="documentation_only",
        resolved=True,
    )
    values.update(changes)
    return ReadinessException(**values)


def _quality(exceptions):
    return build_quality_report(_check(), universe=_U, exceptions=exceptions)


def _coverage(exceptions, *, retrieval=None, window=None, result=None):
    result = result or _check()
    retrieval = _retrieval(validation=result) if retrieval is None else retrieval
    if exceptions and retrieval["VIC"] is not None and not retrieval["VIC"].exception_refs:
        retrieval["VIC"] = replace(retrieval["VIC"], exception_refs=("synthetic-exception",))
    return build_coverage_report(result, policy=_policy(), window=window or _window(),
                                 retrieval=retrieval, exceptions=exceptions)


def test_b5_typed_and_mapping_declarations_share_structured_validation_and_raw_links():
    declaration = _exception()
    typed, mapping = _quality((declaration,)), _quality((asdict(declaration),))
    assert typed == mapping
    row = typed["exceptions"][0]
    assert row["caller_declared_resolved"] is True and row["independently_verified"] is False
    assert row["quality_links"]["symbol"] == "VIC"
    assert row["quality_links"]["raw_indices"] == [0]
    assert row["quality_links"]["record_ids"] == [_check().records[0].record_id]
    assert row["does_not_waive_five_year_requirement"] is True
    assert _row(typed)["exceptions"] == typed["exceptions"]
    assert typed["real_readiness_eligible"] is False


@pytest.mark.parametrize("field", [
    "exception_id", "symbol", "exception_type", "evidence_ref", "rule_id", "rule_version",
    "reviewer", "disposition", "acceptance_impact",
])
def test_b5_each_missing_required_field_blocks_even_with_resolved_true(field):
    report = _quality((_exception(**{field: None}),))
    assert "EXCEPTION_REQUIRED_FIELD:" + field in report["missing_evidence"]
    assert "EXCEPTION_UNRESOLVED" in report["missing_evidence"]
    assert report["exceptions"][0]["caller_declared_resolved"] is False
    assert report["exceptions_review_status"] == "NOT_VERIFIABLE"


@pytest.mark.parametrize("field", [
    "exception_id", "symbol", "exception_type", "evidence_ref", "rule_id", "rule_version",
    "reviewer", "disposition", "acceptance_impact",
])
@pytest.mark.parametrize("value", [1, True, ["synthetic"], {"synthetic": "value"}])
def test_b5_malformed_required_text_is_a_schema_failure_not_only_missing_evidence(field, value):
    report = _quality((_exception(**{field: value}),))
    assert "EXCEPTION_FIELD_TYPE_INVALID:" + field in report["validation_failures"]
    assert report["software_quality_status"] == "FAIL"
    assert report["exceptions"][0]["caller_declared_resolved"] is False


@pytest.mark.parametrize("value", [1, "true", {}, []])
def test_b5_resolution_requires_a_boolean_instead_of_truthy_coercion(value):
    report = _quality((_exception(resolved=value),))
    assert "EXCEPTION_RESOLUTION_INVALID" in report["validation_failures"]
    assert report["exceptions"][0]["caller_declared_resolved"] is False


@pytest.mark.parametrize("value", [" unresolved ", " ReJeCtEd\t", "\nDENIED "])
def test_b5_unresolved_disposition_cannot_be_hidden_by_surrounding_whitespace(value):
    report = _quality((_exception(disposition=value),))
    assert "EXCEPTION_DISPOSITION_UNRESOLVED" in report["validation_failures"]
    assert report["exceptions"][0]["caller_declared_resolved"] is False


@pytest.mark.parametrize("value", ["unknown", "unverified", "placeholder", "", "TBD"])
def test_b5_sentinel_references_do_not_complete_exception_evidence(value):
    assert "EXCEPTION_REQUIRED_FIELD:evidence_ref" in _quality((_exception(evidence_ref=value),))["missing_evidence"]


def test_b5_legacy_minimal_mapping_stays_accepted_as_input_but_is_incomplete():
    report = _quality((dict(symbol="VIC", resolved=True, evidence_ref="synthetic-ref", disposition="documented"),))
    assert report["exceptions"][0]["caller_declared_resolved"] is False
    assert "EXCEPTION_AFFECTED_SCOPE_REQUIRED" in report["missing_evidence"]
    assert report["software_quality_status"] == "NOT_VERIFIABLE"


@pytest.mark.parametrize("change,code", [
    ({"affected_sessions": ()}, "EXCEPTION_SESSION_SCOPE_INVALID"),
    ({"affected_sessions": "2026-11-27"}, "EXCEPTION_SESSION_SCOPE_INVALID"),
    ({"affected_sessions": (_T[0], _T[0])}, "EXCEPTION_SESSION_SCOPE_INVALID"),
    ({"affected_sessions": (datetime(2026, 11, 27, tzinfo=timezone.utc),)}, "EXCEPTION_SESSION_SCOPE_INVALID"),
    ({"affected_sessions": None, "scope_start": "bad", "scope_end": _T[1]}, "EXCEPTION_DATE_SCOPE_INVALID"),
    ({"affected_sessions": None, "scope_start": _T[2], "scope_end": _T[0]}, "EXCEPTION_DATE_SCOPE_INVALID"),
    ({"scope_start": _T[1], "scope_end": _T[2]}, "EXCEPTION_DATE_SCOPE_MISMATCH"),
    ({"symbol": "OTHER"}, "EXCEPTION_SYMBOL_SCOPE_MISMATCH"),
    ({"acceptance_impact": "waive_five_year_requirement"}, "EXCEPTION_WAIVER_FORBIDDEN"),
    ({"acceptance_impact": "automatically_accepted"}, "EXCEPTION_ACCEPTANCE_IMPACT_INVALID"),
    ({"disposition": "rejected"}, "EXCEPTION_DISPOSITION_UNRESOLVED"),
])
def test_b5_malformed_scope_identity_or_disposition_is_an_explicit_failure(change, code):
    report = _quality((_exception(**change),))
    assert code in report["validation_failures"]
    assert report["software_quality_status"] == "FAIL"


def test_b5_nonmapping_entry_becomes_schema_failure_without_fabricating_details():
    report = _quality((None,))
    assert "EXCEPTION_SCHEMA_INVALID" in report["validation_failures"]
    assert report["exceptions"][0]["caller_declared_resolved"] is False


def test_b5_duplicate_exception_ids_are_ambiguous_and_cannot_complete_review():
    report = _quality((_exception(), _exception(symbol="VN30")))
    assert "EXCEPTION_ID_DUPLICATE" in report["validation_failures"]
    coverage = _coverage((_exception(), _exception(symbol="VN30")))
    assert "EXCEPTION_REFERENCE_AMBIGUOUS" in _row(coverage)["validation_failures"]


def test_b5_interval_scope_links_all_affected_records_and_does_not_require_rows_on_holidays():
    declaration = _exception(affected_sessions=None, scope_start=_T[0], scope_end=_T[2])
    report = _quality((declaration,))
    assert report["exceptions"][0]["quality_links"]["raw_indices"] == [0, 1, 2]
    assert report["exceptions"][0]["caller_declared_resolved"] is True
    holiday = _exception(affected_sessions=(date(2026, 11, 28),), exception_type="market_closure")
    report = _coverage((holiday,))
    assert _row(report)["exceptions"][0]["coverage_links"]["expected_sessions"] == []
    assert _row(report)["software_coverage_status"] == "PASS"


def test_b5_coverage_and_quality_reports_share_exception_identity_and_session_evidence():
    report = _coverage((_exception(),))
    linked = _row(report)["exceptions"][0]
    assert linked["exception_id"] == "synthetic-exception"
    assert linked["coverage_links"]["symbol"] == linked["quality_links"]["symbol"] == "VIC"
    assert linked["coverage_links"]["expected_sessions"] == [_T[0].isoformat()]
    assert linked["coverage_links"]["query_evidence_ref"] == "synthetic-query"
    assert linked["coverage_links"]["completeness_evidence_ref"] == "synthetic-completeness"


def test_b5_cross_instrument_coverage_reference_is_rejected():
    declaration = _exception(symbol="VN30")
    report = _coverage((declaration,))
    assert "EXCEPTION_REFERENCE_SCOPE_MISMATCH" in _row(report, "VIC")["validation_failures"]
    assert "EXCEPTION_COVERAGE_LINK_MISSING" in _row(report, "VN30")["missing_evidence"]


def test_b5_exception_scope_must_fit_the_requested_assessment_window():
    report = _coverage((_exception(affected_sessions=(date(2021, 11, 30),)),))
    assert "EXCEPTION_WINDOW_SCOPE_MISMATCH" in report["validation_failures"]
    assert _row(report)["software_coverage_status"] == "FAIL"


def test_b5_dangling_or_omitted_retrieval_reference_cannot_complete_exception_linkage():
    retrieval = _retrieval()
    retrieval["VIC"] = replace(retrieval["VIC"], exception_refs=("synthetic-other-exception",))
    report = _coverage((_exception(),), retrieval=retrieval)
    assert {"EXCEPTION_DETAILS_NOT_SUPPLIED", "EXCEPTION_COVERAGE_LINK_MISSING"}.issubset(_row(report)["missing_evidence"])
    report = build_coverage_report(_check(), policy=_policy(), window=_window(), retrieval=retrieval)
    assert "EXCEPTION_DETAILS_NOT_SUPPLIED" in _row(report)["missing_evidence"]


def test_b5_documented_exception_does_not_remove_missing_sessions_or_shorten_five_year_window():
    result = _check()
    # Removing a row from raw requires a fresh existing-validator result.
    from asm_ml.data.validation import validate_security_records
    result = validate_security_records(result.records[1:], metadata=result.metadata[1:],
                                      policy=_policy(), provider_status=result.provider_status)
    report = _coverage((_exception(exception_type="provider_outage"),), result=result)
    assert _row(report)["coverage_accepted"] == {"numerator": 2, "denominator": 3}
    assert "MISSING_ACCEPTED_SESSIONS" in _row(report)["validation_failures"]
    linked = _row(report)["exceptions"][0]
    assert linked["coverage_links"]["missing_accepted_sessions"] == [_T[0].isoformat()]
    assert linked["quality_links"]["issues"]
    short = _coverage((_exception(),), window=_window(start_date=date(2023, 12, 1)))
    assert "FIVE_YEAR_ANNIVERSARY_MISMATCH" in short["window"]["validation_failures"]
    assert short["real_readiness_eligible"] is False


def test_b5_acceptance_blocking_impact_remains_a_blocker_even_if_caller_says_resolved():
    report = _quality((_exception(acceptance_impact="blocks_acceptance"),))
    assert "EXCEPTION_ACCEPTANCE_BLOCKED" in report["missing_evidence"]
    assert report["exceptions"][0]["caller_declared_resolved"] is False


def test_b5_evidence_package_commits_exception_links_and_rejects_cross_scope_reuse():
    result = _check()
    retrieval = _retrieval(validation=result)
    retrieval["VIC"] = replace(retrieval["VIC"], exception_refs=("synthetic-exception",))
    inputs = dict(policy=_policy(), assessment_as_of=_policy().as_of, window=_window(),
                  retrieval=retrieval, exceptions=(_exception(),))
    package = build_evidence_package(result, **inputs)
    assert verify_evidence_binding(package, result, **inputs)
    assert not verify_evidence_binding(package, result, **{**inputs, "exceptions": (_exception(symbol="VN30"),)})
    view = package_to_dict(package)
    assert _row(view["quality_report"])["exceptions"][0]["exception_id"] == "synthetic-exception"
    assert _row(view["coverage_report"])["exceptions"][0]["exception_id"] == "synthetic-exception"
    assert view["real_readiness_eligible"] is False and view["phase_2"] == "NO"


def test_b5_none_exceptions_is_consistent_across_coverage_quality_and_evidence():
    result = _check()
    policy = _policy()
    window = _window()
    retrieval = _retrieval(validation=result)
    coverage = build_coverage_report(result, policy=policy, window=window, retrieval=retrieval, exceptions=None)
    quality = build_quality_report(result, universe=_U, exceptions=None)
    package = build_evidence_package(result, policy=policy, assessment_as_of=policy.as_of,
                                     window=window, retrieval=retrieval, exceptions=None)
    assert "EXCEPTIONS_NOT_REVIEWED" in coverage["missing_evidence"]
    assert coverage["exceptions_review_status"] == "NOT_VERIFIABLE"
    assert coverage["software_report_status"] == "NOT_VERIFIABLE"
    assert "EXCEPTIONS_NOT_REVIEWED" in quality["missing_evidence"]
    assert quality["exceptions_review_status"] == "NOT_VERIFIABLE"
    assert quality["software_quality_status"] == "NOT_VERIFIABLE"
    assert "coverage.EXCEPTIONS_NOT_REVIEWED" in package["missing_evidence"]
    assert "quality.EXCEPTIONS_NOT_REVIEWED" in package["missing_evidence"]


def test_b5_empty_exceptions_passes_when_no_refs_but_blocks_dangling_or_sentinel_refs():
    result = _check()
    policy = _policy()
    window = _window()
    retrieval = _retrieval(validation=result)
    clean = build_coverage_report(result, policy=policy, window=window, retrieval=retrieval, exceptions=())
    assert clean["exceptions_review_status"] == "CALLER_DECLARED"
    assert clean["software_report_status"] == "PASS"

    dangling = dict(retrieval)
    dangling["VIC"] = replace(dangling["VIC"], exception_refs=("synthetic-missing-id",))
    dangling_report = build_coverage_report(result, policy=policy, window=window, retrieval=dangling, exceptions=())
    assert "EXCEPTION_DETAILS_NOT_SUPPLIED" in _row(dangling_report)["missing_evidence"]
    assert dangling_report["software_report_status"] == "NOT_VERIFIABLE"

    sentinel = dict(retrieval)
    sentinel["VIC"] = replace(sentinel["VIC"], exception_refs=("TBD_reference",))
    sentinel_report = build_coverage_report(result, policy=policy, window=window, retrieval=sentinel, exceptions=())
    assert "EXCEPTION_REFS_UNREVIEWED" in _row(sentinel_report)["missing_evidence"]
    assert sentinel_report["software_report_status"] == "NOT_VERIFIABLE"
