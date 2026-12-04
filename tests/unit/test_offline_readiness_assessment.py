"""Offline Data Readiness assessment workflow, B7 boundary, and gap regressions.

All inputs are synthetic in-memory fixtures. Passing tests verify software
contracts only and never establish provider permission, coverage, or real
Data Readiness acceptance.
"""

from __future__ import annotations

import builtins
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import socket

import pytest

from asm_ml.config import load_config
from asm_ml.config.loader import UniverseConfig
from asm_ml.core.errors import ContractError, ProviderError
from asm_ml.data.providers import (
    DailyMarketRequest,
    DailyRequestScope,
    DailySourcePage,
    ProviderStatus,
    RetrievalLimits,
    create_controlled_daily_provider,
    inspect_controlled_transport_capabilities,
)
from asm_ml.data.providers import vn_market_data_adapter as adapter_module
from asm_ml.data.readiness import (
    CoverageWindow,
    ReadinessException,
    assess_offline_data_readiness,
    assessment_to_dict,
    build_evidence_package,
    build_quality_report,
    canonical_digest,
    canonical_json,
)
from unit.test_provider_controls import _config as _authorized_config
from unit.test_provider_controls import _limits as _provider_limits
from unit.test_provider_controls import _page as _provider_page
from unit.test_provider_controls import _record as _provider_record
from unit.test_provider_controls import _request as _provider_request
from unit.test_readiness_evidence import _AT, _E, _S, _U, _complete_declarations


def _assessment_inputs():
    result, context = _complete_declarations()
    return dict(
        records=result.records,
        metadata=result.metadata,
        policy=context["policy"],
        provider_status=result.provider_status,
        assessment_as_of=context["assessment_as_of"],
        window=context["window"],
        retrieval=context["retrieval"],
        exceptions=context["exceptions"],
        identity=context["identity"],
        references=context["references"],
        versions=context["versions"],
        owner_claims=context["owner_claims"],
        operational_policy=context["operational_policy"],
        config=load_config(Path(__file__).parents[2] / "configs"),
    )


def test_integrated_offline_assessment_is_deterministic_and_never_real_eligible():
    inputs = _assessment_inputs()
    first = assess_offline_data_readiness(**inputs)
    second = assess_offline_data_readiness(**inputs)
    assert first == second
    assert first["assessment_digest"] == second["assessment_digest"]
    assert first["software_assessment_status"] == "PASS"
    assert first["evidence_class"] == "synthetic"
    assert first["real_readiness_eligible"] is False
    assert first["data_readiness"] == "NOT_READY"
    assert first["phase_1"] == "PARTIAL"
    assert first["phase_2"] == "NO"
    assert first["selected_provider_id"] is None
    assert first["real_dataset_acceptance"] == "NOT_VERIFIABLE"
    assert first["universe_summary"]["approved_stock_count"] == 10
    assert first["universe_summary"]["approved_index_count"] == 6
    assert first["universe_summary"]["fixed_universe_valid"] is True
    assert first["five_year_policy_summary"]["required_history_years"] == 5
    assert first["five_year_policy_summary"]["software_window_status"] == "PASS"
    assert first["five_year_policy_summary"]["actual_five_year_coverage_status"] == "NOT_VERIFIABLE"
    assert first["alignment_report"]["software_alignment_status"] == "PASS"
    assert first["alignment_report"]["actual_market_alignment_status"] == "NOT_VERIFIABLE"
    assert first["transport_capability"]["supported"] is False
    assert first["transport_capability"]["cancellation_supported"] is False
    blocker_ids = {item["blocker_id"] for item in first["blockers"]}
    assert {"B7", "B9", "B10", "B11", "B12"} == blocker_ids
    with pytest.raises(TypeError):
        first["real_readiness_eligible"] = True
    detached = assessment_to_dict(first)
    json.dumps(detached, allow_nan=False)


@pytest.mark.parametrize("field,value", [
    ("evidence_class", "real"),
    ("real_readiness_eligible", True),
    ("data_readiness", "READY"),
    ("phase_1", "COMPLETE"),
    ("phase_2", "YES"),
    ("selected_provider_id", "dnse_vn_market_data"),
    ("real_dataset_acceptance", "PASS"),
])
def test_assessment_renderer_rejects_overridden_safety_invariants(field, value):
    view = assessment_to_dict(assess_offline_data_readiness(**_assessment_inputs()))
    view[field] = value
    with pytest.raises(ContractError) as caught:
        assessment_to_dict(view)
    assert caught.value.code == "INVALID_ASSESSMENT_RESULT"
    assert caught.value.field == field


@pytest.mark.parametrize("section,field,value", [
    ("alignment_report", "actual_market_alignment_status", "PASS"),
    ("alignment_report", "forward_fill_performed", True),
    ("alignment_report", "shared_calendar_assumed", True),
    ("five_year_policy_summary", "actual_five_year_coverage_status", "PASS"),
    ("five_year_policy_summary", "required_history_years", 1),
    ("transport_capability", "real_readiness_eligible", True),
])
@pytest.mark.parametrize("recompute_digest", [False, True])
def test_assessment_renderer_rejects_nested_safety_relabel(section, field, value, recompute_digest):
    view = assessment_to_dict(assess_offline_data_readiness(**_assessment_inputs()))
    view[section][field] = value
    if recompute_digest:
        view["assessment_digest"] = canonical_digest({
            name: item for name, item in view.items() if name != "assessment_digest"
        })
    with pytest.raises(ContractError) as caught:
        assessment_to_dict(view)
    assert caught.value.code == "INVALID_ASSESSMENT_RESULT"
    assert caught.value.field == section + "." + field


def test_assessment_digest_survives_detachment_and_json_roundtrip():
    original = assess_offline_data_readiness(**_assessment_inputs())
    detached = assessment_to_dict(original)
    roundtripped = json.loads(json.dumps(detached, allow_nan=False))
    assert assessment_to_dict(detached) == detached
    assert assessment_to_dict(roundtripped) == detached
    assert detached["assessment_digest"] == canonical_digest({
        name: item for name, item in detached.items() if name != "assessment_digest"
    })


@pytest.mark.parametrize("changed", ["digest", "content", "nested_evidence"])
def test_assessment_renderer_rejects_stale_or_modified_digest(changed):
    view = assessment_to_dict(assess_offline_data_readiness(**_assessment_inputs()))
    if changed == "digest":
        view["assessment_digest"] = "0" * 64
    elif changed == "content":
        view["blocker_count"] = 0
    else:
        view["evidence_package"]["identity"]["dataset_id"] = "synthetic-tampered"
    with pytest.raises(ContractError) as caught:
        assessment_to_dict(view)
    assert caught.value.code == "INVALID_ASSESSMENT_RESULT"
    assert caught.value.field == "assessment_digest"


@pytest.mark.parametrize("section", [
    "alignment_report", "five_year_policy_summary", "transport_capability",
])
def test_assessment_renderer_requires_nested_safety_summaries(section):
    view = assessment_to_dict(assess_offline_data_readiness(**_assessment_inputs()))
    del view[section]
    with pytest.raises(ContractError) as caught:
        assessment_to_dict(view)
    assert caught.value.code == "INVALID_ASSESSMENT_RESULT"
    assert caught.value.field == section


def test_assessment_flags_fixed_universe_and_five_year_policy_violations():
    inputs = _assessment_inputs()
    swapped = replace(
        _U,
        stock_tickers=_U.stock_tickers[:-1] + (_U.market_indices[0],),
        market_indices=(_U.stock_tickers[-1],) + _U.market_indices[1:],
    )
    inputs["policy"] = replace(inputs["policy"], universe=swapped)
    inputs["window"] = replace(inputs["window"], start_date=date(2023, 12, 1))
    assessment = assess_offline_data_readiness(**inputs)
    assert assessment["software_assessment_status"] == "FAIL"
    assert assessment["universe_summary"]["fixed_universe_valid"] is False
    assert assessment["five_year_policy_summary"]["software_window_status"] == "FAIL"
    codes = {item["code"] for item in assessment["blockers"]}
    assert "validation.INVALID_UNIVERSE" in codes
    assert "coverage.window:FIVE_YEAR_ANNIVERSARY_MISMATCH" in codes
    assert assessment["real_readiness_eligible"] is False


def test_assessment_alignment_reports_missing_expected_context_without_ffill():
    inputs = _assessment_inputs()
    # Drop VN30 observation while VN30 calendar still expects _E.
    keep = [i for i, item in enumerate(inputs["metadata"]) if item.symbol != "VN30"]
    inputs["records"] = tuple(inputs["records"][i] for i in keep)
    inputs["metadata"] = tuple(inputs["metadata"][i] for i in keep)
    assessment = assess_offline_data_readiness(**inputs)
    alignment = assessment["alignment_report"]
    assert alignment["software_alignment_status"] == "FAIL"
    assert alignment["forward_fill_performed"] is False
    assert alignment["shared_calendar_assumed"] is False
    assert len(alignment["missing_expected_context_sessions"]) == 10
    assert all(
        item["index_symbol"] == "VN30" and item["code"] == "MISSING_EXPECTED_CONTEXT_SESSION"
        for item in alignment["missing_expected_context_sessions"]
    )
    assert any(item["blocker_id"] == "SW-ALIGN" for item in assessment["blockers"])


def test_assessment_alignment_preserves_legitimate_venue_calendar_differences():
    inputs = _assessment_inputs()
    other_day = _E - timedelta(days=1)
    expected = dict(inputs["policy"].expected_sessions)
    expected["HNXINDEX"] = (other_day,)
    latest = dict(inputs["policy"].latest_completed_sessions)
    latest["HNXINDEX"] = other_day
    inputs["policy"] = replace(
        inputs["policy"],
        expected_sessions=expected,
        latest_completed_sessions=latest,
    )
    records = list(inputs["records"])
    for idx, item in enumerate(inputs["metadata"]):
        if item.symbol == "HNXINDEX":
            records[idx] = replace(records[idx], fields={**records[idx].fields, "trading_date": other_day})
    inputs["records"] = tuple(records)
    assessment = assess_offline_data_readiness(**inputs)
    alignment = assessment["alignment_report"]
    assert alignment["software_alignment_status"] == "PASS"
    assert alignment["missing_expected_context_sessions"] == ()
    assert len(alignment["venue_calendar_differences"]) == 10
    assert all(item["index_symbol"] == "HNXINDEX" for item in alignment["venue_calendar_differences"])


def test_assessment_integrates_temporal_and_exception_blockers():
    inputs = _assessment_inputs()
    future_prov = replace(inputs["records"][0].provenance, available_at=_AT + timedelta(seconds=1))
    inputs["records"] = (replace(inputs["records"][0], provenance=future_prov),) + inputs["records"][1:]
    exc = ReadinessException(
        exception_id="synthetic-exc-1",
        symbol="VIC",
        affected_sessions=(_E,),
        exception_type="invalid_row",
        evidence_ref="synthetic:exc-ref",
        rule_id="synthetic-rule",
        rule_version="synthetic-v1",
        reviewer="synthetic-reviewer",
        disposition="documented",
        acceptance_impact="blocks_acceptance",
        resolved=True,
    )
    retrieval = dict(inputs["retrieval"])
    retrieval["VIC"] = replace(retrieval["VIC"], exception_refs=("synthetic-exc-1",))
    inputs["retrieval"] = retrieval
    inputs["exceptions"] = (exc,)
    assessment = assess_offline_data_readiness(**inputs)
    assert assessment["software_assessment_status"] == "FAIL"
    codes = {item["code"] for item in assessment["blockers"]}
    assert "validation.AVAILABILITY_AFTER_CUTOFF" in codes
    assert "quality.EXCEPTION_ACCEPTANCE_BLOCKED" in codes
    assert assessment["real_readiness_eligible"] is False


@pytest.mark.parametrize("placeholder", [
    "TBD_reference", "placeholder-evidence", "<evidence>", "${REF}", "{{ref}}", "[evidence]", "TODO: proof",
])
def test_unified_sentinel_rejection_across_exceptions_and_evidence_package(placeholder):
    inputs = _assessment_inputs()
    inputs["identity"]["dataset_id"] = placeholder
    inputs["references"]["permission"]["reference_id"] = placeholder
    cal_evidence = dict(inputs["policy"].calendar_evidence)
    cal_evidence["VIC"] = placeholder
    inputs["policy"] = replace(inputs["policy"], calendar_evidence=cal_evidence)
    exc = ReadinessException(
        exception_id="synthetic-exc-1",
        symbol="VIC",
        affected_sessions=(_E,),
        exception_type="invalid_row",
        evidence_ref=placeholder,
        rule_id="synthetic-rule",
        rule_version="synthetic-v1",
        reviewer="synthetic-reviewer",
        disposition="documented",
        acceptance_impact="documentation_only",
        resolved=True,
    )
    retrieval = dict(inputs["retrieval"])
    retrieval["VIC"] = replace(
        retrieval["VIC"],
        query_evidence_ref=placeholder,
        exception_refs=("synthetic-exc-1",),
    )
    inputs["retrieval"] = retrieval
    inputs["exceptions"] = (exc,)
    assessment = assess_offline_data_readiness(**inputs)
    assert assessment["software_assessment_status"] == "NOT_VERIFIABLE"
    missing = set(assessment["evidence_package"]["missing_evidence"])
    assert "identity.dataset_id" in missing
    assert "references.permission.reference_id" in missing
    assert "quality.EXCEPTION_REQUIRED_FIELD:evidence_ref" in missing
    assert "coverage.VIC:QUERY_EVIDENCE_REF_UNKNOWN" in missing
    assert "alignment.VIC:CALENDAR_UNVERIFIED" in assessment["alignment_report"]["missing_evidence"]
    assert not assessment["evidence_package"]["validation_failures"]


@pytest.mark.parametrize("legitimate", [
    "doc:not-a-placeholder-actually",
    "hose-calendar-2026-review",
    "owner-approval-todo-audit-passed",
])
def test_b3_legitimate_evidence_identifiers_with_ordinary_text_are_accepted(legitimate):
    inputs = _assessment_inputs()
    inputs["identity"]["dataset_id"] = legitimate
    inputs["references"]["owner_acceptance"]["dataset_id"] = legitimate
    inputs["references"]["permission"]["reference_id"] = legitimate
    assessment = assess_offline_data_readiness(**inputs)
    assert assessment["software_assessment_status"] == "PASS"


@pytest.mark.parametrize("huge", [
    pytest.param(10 ** 10000, id="huge-positive-int"),
    pytest.param(-(10 ** 10000), id="huge-negative-int"),
])
def test_oversized_integer_in_evidence_canonicalization_raises_stable_contract_error(huge):
    from asm_ml.data.readiness import package_to_dict

    nested = {"outer": [{"inner": (1, huge)}]}
    for payload in (huge, nested):
        with pytest.raises(ContractError) as json_err:
            canonical_json(payload)
        assert json_err.value.code == "INVALID_EVIDENCE_VALUE"
        with pytest.raises(ContractError) as digest_err:
            canonical_digest(payload)
        assert digest_err.value.code == "INVALID_EVIDENCE_VALUE"
        with pytest.raises(ContractError) as pkg_err:
            build_evidence_package(owner_claims={"nested": payload})
        assert pkg_err.value.code == "INVALID_EVIDENCE_VALUE"

    base_view = package_to_dict(build_evidence_package())
    base_view["owner_claims"] = nested
    with pytest.raises(ContractError) as display_err:
        package_to_dict(base_view)
    assert display_err.value.code == "INVALID_EVIDENCE_VALUE"


@pytest.mark.parametrize("field,value,code", [
    ("interval", "5m", "INTERVAL_MISMATCH"),
    ("source_resolution", "5m", "SOURCE_RESOLUTION_MISMATCH"),
])
def test_b2_interval_and_source_resolution_mismatches_are_categorized_under_identity(field, value, code):
    inputs = _assessment_inputs()
    inputs["metadata"] = (replace(inputs["metadata"][0], **{field: value}),) + inputs["metadata"][1:]
    assessment = assess_offline_data_readiness(**inputs)
    quality = assessment["evidence_package"]["quality_report"]
    vic_row = next(row for row in quality["instruments"] if row["symbol"] == "VIC")
    assert vic_row["by_code"][code] == 1
    assert vic_row["by_category"]["identity"] >= 1
    issue = next(item for item in vic_row["issues"] if item["code"] == code)
    assert issue["category"] == "identity"
    assert issue["severity"] == "error"
    assert issue["kind"] == "VALIDATION_FAILURE"


def test_b7_transport_capability_inspection_fails_closed_without_import_or_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("transport capability inspection must remain pure and offline")

    with monkeypatch.context() as isolated:
        isolated.setattr(adapter_module, "import_module", forbidden)
        isolated.setattr(os, "getenv", forbidden)
        isolated.setattr(socket, "create_connection", forbidden)
        isolated.setattr(socket, "getaddrinfo", forbidden)

        none_report = inspect_controlled_transport_capabilities(None)
        assert none_report.supported is False
        assert none_report.code == "PROVIDER_CONFIGURATION_INVALID"
        assert none_report.cancellation_supported is False

        committed = load_config(Path(__file__).parents[2] / "configs")
        unselected_report = inspect_controlled_transport_capabilities(committed)
        assert unselected_report.supported is False
        assert unselected_report.code == "PROVIDER_NOT_SELECTED"
        assert unselected_report.provider_id is None
        assert unselected_report.cancellation_supported is False

        authorized = _authorized_config()
        package_report = inspect_controlled_transport_capabilities(authorized)
        assert package_report.supported is False
        assert package_report.code == "PROVIDER_OPERATIONAL_BOUNDS_UNSUPPORTED"
        assert package_report.provider_id == "dnse_vn_market_data"
        assert package_report.cancellation_supported is False
        assert "transport_cancellation" in package_report.missing_capabilities
        assert "per_call_timeout_enforcement" in package_report.missing_capabilities


def test_b7_hybrid_source_exposing_get_ohlcv_and_fetch_page_is_rejected_fail_closed():
    class HybridSource:
        provider_id = "dnse_vn_market_data"

        def get_ohlcv(self, *args, **kwargs):
            pytest.fail("get_ohlcv must never be invoked")

        def fetch_page(self, *args, **kwargs):
            pytest.fail("hybrid get_ohlcv source must be rejected before fetch_page")

    config = _authorized_config()
    workflow = create_controlled_daily_provider(
        config,
        limits=_provider_limits(),
        scope=DailyRequestScope(("HPG",), date(2026, 11, 1), date(2026, 11, 30)),
        monotonic_fn=lambda: 0.0,
        sleep_fn=lambda delay: None,
        _source_loader=lambda selected: HybridSource(),
    )
    with pytest.raises(ProviderError) as error:
        workflow.fetch_daily(_provider_request(), current_config=config)
    assert error.value.code == "PROVIDER_CONTROLLED_SOURCE_UNSUPPORTED"


def test_assessment_performs_zero_network_filesystem_or_env_access(monkeypatch):
    inputs = _assessment_inputs()
    called = []

    def forbidden(*args, **kwargs):
        called.append(True)
        pytest.fail("offline readiness assessment must not access external resources")

    with monkeypatch.context() as isolated:
        isolated.setattr(builtins, "open", forbidden)
        isolated.setattr(os, "getenv", forbidden)
        isolated.setattr(socket, "create_connection", forbidden)
        isolated.setattr(socket, "getaddrinfo", forbidden)
        assessment = assess_offline_data_readiness(**inputs)
        assessment_to_dict(assessment)
    assert called == []
    assert assessment["real_readiness_eligible"] is False
