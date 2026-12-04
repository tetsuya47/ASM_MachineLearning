"""D3 deterministic synthetic evidence only; no sources, files or approvals."""

import builtins
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, localcontext
import json
import os
import socket

import pytest

from asm_ml.config.loader import UniverseConfig
from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import DataQualityIssue, InstrumentType, RawMarketRecord, Severity
from asm_ml.data.provenance import ProviderProvenance
from asm_ml.data.providers import ProviderStatus
from asm_ml.data.validation import (
    SecurityRecordMetadata, SecurityValidationPolicy, VolumeState, validate_security_records,
)
from asm_ml.data.readiness.coverage import CoverageWindow, RetrievalChunk, RetrievalScopeEvidence
from asm_ml.data.readiness.evidence import (
    build_evidence_package, canonical_digest, canonical_json,
    package_to_dict, verify_evidence_binding,
)


_U = UniverseConfig(
    ("VIC", "VHM", "VCB", "BID", "CTG", "TCB", "VPB", "MBB", "HPG", "GAS"),
    ("VNINDEX", "VN30", "VN100", "HNXINDEX", "HNX30", "HNXUPCOMINDEX"),
    "pending_lecturer_confirmation",
)
_S = date(2021, 12, 1)
_E = date(2026, 12, 1)
_AT = datetime(2026, 12, 1, 9, tzinfo=timezone.utc)
_SOURCE = "synthetic_evidence_source"


def _zone(name):
    assert name == "Asia/Ho_Chi_Minh"
    return timezone(timedelta(hours=7), "SYNTHETIC_ZONE")


def _fixture():
    """Small explicit synthetic calendar: it is not five-year market proof."""
    symbols = _U.stock_tickers + _U.market_indices
    policy = SecurityValidationPolicy(
        universe=_U, allowed_provider_ids=frozenset({_SOURCE}),
        expected_sessions={symbol: (_E,) for symbol in symbols},
        calendar_evidence={symbol: "synthetic:calendar" for symbol in symbols},
        calendar_verified={symbol: True for symbol in symbols},
        as_of=_AT, as_of_market_date=_E, market_timezone="Asia/Ho_Chi_Minh",
        timezone_resolver=_zone, latest_completed_sessions={symbol: _E for symbol in symbols},
        completed_session_grace=0, freshness_rule_evidence="synthetic:freshness",
        finality_rule_evidence="synthetic:finality",
    )
    rows, metadata = [], []
    for symbol in symbols:
        kind = InstrumentType.STOCK if symbol in _U.stock_tickers else InstrumentType.INDEX
        record_id = f"synthetic:{symbol}:{_E}"
        provenance = ProviderProvenance(
            _SOURCE, "Synthetic source", record_id,
            _AT - timedelta(minutes=5), _AT - timedelta(minutes=10),
            "synthetic availability basis", "synthetic:availability",
        )
        rows.append(RawMarketRecord(record_id, {
            "ticker": symbol, "instrument_type": kind.value, "trading_date": _E,
            "open": 100, "high": 110, "low": 90, "close": 105, "volume": 10,
            "currency": "VND" if kind is InstrumentType.STOCK else None,
            "adjustment_policy": "unadjusted", "data_status": "unvalidated",
        }, provenance))
        metadata.append(SecurityRecordMetadata(
            symbol=symbol, source_symbol=symbol, instrument_type=kind,
            provider_id=_SOURCE, service_id="synthetic-service", exchange="SYNTH_VENUE_A",
            exchange_evidence="synthetic:exchange", mapping_version="synthetic-mapping-v1",
            mapping_evidence="synthetic:mapping", normalization_version="synthetic-normalization-v1",
            currency="VND" if kind is InstrumentType.STOCK else None,
            price_unit="VND" if kind is InstrumentType.STOCK else "index_points",
            price_scale=Decimal("1"), volume_unit="synthetic-volume",
            unit_evidence="synthetic:units", adjustment_policy="unadjusted",
            adjustment_version="synthetic-adjustment-v1", adjustment_evidence="synthetic:adjustment",
            ohlc_adjustment_bases=("unadjusted",) * 4,
            corporate_action_evidence="synthetic:actions", vintage_id="synthetic-vintage-v1",
            vintage_evidence="synthetic:vintage", finalized_at=_AT - timedelta(minutes=15),
            finality_evidence="synthetic:finality", facts_verified=True,
            interval="1d", source_resolution="1D", resolution_evidence="synthetic:daily-resolution",
            volume_state=VolumeState.OBSERVED, volume_evidence="synthetic:observed-volume",
        ))
    result = validate_security_records(rows, metadata=metadata, policy=policy, provider_status=ProviderStatus.AVAILABLE)
    chunk = RetrievalChunk(_S, _E, 1, 1, True, False, False, False, "synthetic:chunk")
    retrieval = {symbol: RetrievalScopeEvidence(
        _S, _E, (chunk,), "synthetic:query", "synthetic:terminal", "synthetic-calendar",
        "synthetic-calendar-v1", _S, _E, (),
    ) for symbol in symbols}
    identity = dict(evidence_package_id="synthetic-package", assessment_id="synthetic-assessment",
                    retrieval_run_id="synthetic-run", spec_version="0.1.0")
    references = {name: dict(
        reference_id="synthetic:" + name, issuer="Synthetic fixture issuer", scope=name,
        version="synthetic-v1", reviewer="Synthetic fixture reviewer", disposition="declared",
        verified=True,
    ) for name in ("permission", "mapping", "calendar", "units", "adjustment", "availability",
                   "finality", "reproducibility", "owner_acceptance")}
    versions = {name: "synthetic-v1" for name in (
        "code_commit", "adapter_version", "package_version", "package_source_commit", "runtime_version",
        "config_version", "schema_version", "mapping_version", "normalization_version",
        "validation_policy_version", "timezone_policy_version",
    )}
    versions["spec_version"] = "0.1.0"
    context = dict(
        policy=policy, assessment_as_of=_AT,
        window=CoverageWindow(_S, _E, _AT, "WINDOW-P1", "synthetic:window", True, None),
        retrieval=retrieval, identity=identity, references=references, versions=versions,
        owner_claims={"owner_approved": True}, exceptions=[],
    )
    return result, context


def test_d3_canonical_types_and_mapping_order_are_distinct_and_deterministic():
    assert canonical_digest({"b": 2, "a": 1}) == canonical_digest({"a": 1, "b": 2})
    values = [Decimal("1"), "1", 1, 1.0, True, None, (1,), [1], InstrumentType.STOCK, "STOCK"]
    assert len({canonical_digest(value) for value in values}) == len(values)
    assert canonical_digest([1, 2]) != canonical_digest([2, 1])


def test_lineage_hash_is_independent_of_shared_object_layout_and_binds_evidence():
    result, context = _fixture()
    lineage = result.accepted[0].lineage
    assert canonical_digest((lineage, lineage)) == canonical_digest((lineage, replace(lineage)))
    changed = replace(lineage, evidence={**lineage.evidence, "review": "synthetic-revision"})
    assert canonical_digest(lineage) != canonical_digest(changed)
    package = build_evidence_package(result, **context)
    displayed = package["validation_snapshots"]["recomputed"]["accepted"][0]["lineage"]
    assert displayed["content_digest"] == lineage.content_digest
    assert displayed["identity"]["service_id"] == lineage.identity.service_id
    assert displayed["evidence"]  # Detached reports retain full evidence, not only a hash.


@pytest.mark.parametrize("field", ["evidence", "identity_digest"])
def test_lineage_hash_rechecks_integrity_on_each_call(field):
    result, _ = _fixture()
    lineage = result.accepted[0].lineage
    canonical_digest(lineage)
    if field == "evidence":
        object.__setattr__(lineage, "evidence", {"origin": "tampered"})
    else:
        object.__setattr__(lineage.identity, "content_digest", "0" * 64)
    with pytest.raises(ContractError) as error:
        canonical_digest(lineage)
    assert error.value.code == "INVALID_EVIDENCE_VALUE"


def test_d3_decimal_encoding_is_context_independent_and_does_not_expand_exponents():
    values = (Decimal("1.234567890123456789"), Decimal("1E+1000000"), Decimal("sNaN123"))
    with localcontext() as ctx:
        ctx.prec = 2
        low = canonical_json(values)
    with localcontext() as ctx:
        ctx.prec = 60
        high = canonical_json(values)
    assert low == high
    assert len(low) < 400
    assert canonical_digest(Decimal("1.0")) != canonical_digest(Decimal("1.00"))


def test_d3_datetime_is_not_date_and_naive_invalidity_is_preserved():
    assert canonical_digest(_AT) == canonical_digest(_AT.astimezone(timezone(timedelta(hours=7))))
    assert canonical_digest(_AT) != canonical_digest(_AT.date())
    naive = _AT.replace(tzinfo=None)
    assert "invalid_naive_datetime" in canonical_json(naive)
    assert canonical_digest(naive) != canonical_digest(_AT)
    json.loads(canonical_json((float("nan"), float("inf"), Decimal("NaN12"))))


def test_d3_unknown_objects_do_not_use_arbitrary_repr_or_str_fallback():
    class Unsupported:
        def __repr__(self):
            pytest.fail("arbitrary repr must never be used")

        def __str__(self):
            pytest.fail("arbitrary str must never be used")

    with pytest.raises(ContractError):
        canonical_json(Unsupported())


def test_d3_all_synthetic_flags_stay_ineligible_and_references_unverified():
    result, context = _fixture()
    assert result.is_valid
    package = build_evidence_package(result, **context)
    assert package["data_readiness"] == "NOT_READY"
    assert package["phase_1"] == "PARTIAL" and package["phase_2"] == "NO"
    assert package["selected_provider_id"] is None
    assert package["owner_acceptance"] == package["verification_status"] == "NOT_VERIFIABLE"
    assert package["evidence_class"] == "synthetic" and package["real_readiness_eligible"] is False
    for reference in package["references"].values():
        assert reference["verification_status"] == "NOT_VERIFIABLE"
        assert reference["independently_verified"] is False
    json.dumps(package_to_dict(package), allow_nan=False)


def test_d3_deep_immutability_and_detached_output_prevent_input_aliasing():
    result, context = _fixture()
    package = build_evidence_package(result, **context)
    with pytest.raises(TypeError):
        package["phase_2"] = "YES"
    with pytest.raises(TypeError):
        package["identity"]["assessment_id"] = "replacement"
    context["identity"]["assessment_id"] = "caller-mutated"
    assert package["identity"]["assessment_id"] == "synthetic-assessment"
    view = package_to_dict(package)
    view["identity"]["assessment_id"] = "view-mutated"
    assert package["identity"]["assessment_id"] == "synthetic-assessment"


def test_d3_accepted_order_is_canonical_but_original_raw_order_remains_bound():
    result, context = _fixture()
    first = build_evidence_package(result, **context)
    reversed_result = validate_security_records(
        tuple(reversed(result.records)), metadata=tuple(reversed(result.metadata)),
        policy=context["policy"], provider_status=result.provider_status,
    )
    second = build_evidence_package(reversed_result, **context)
    assert first["content_digest"] == second["content_digest"]
    assert first["raw_input_digest"] != second["raw_input_digest"]
    assert first["binding_digest"] != second["binding_digest"]


def test_d3_changed_input_recomputes_validation_and_retains_supplied_discrepancy():
    result, context = _fixture()
    original = result.records[0]
    changed = RawMarketRecord(original.record_id, {**original.fields, "close": 106}, original.provenance)
    stale = replace(result, records=(changed,) + result.records[1:])
    package = build_evidence_package(stale, **context)
    assert "SUPPLIED_VALIDATION_MISMATCH" in package["reconciliation_issues"]
    assert package["validation_snapshots"]["supplied"]["accepted"][0]["close"]["digits"] == "105"
    assert package["validation_snapshots"]["recomputed"]["accepted"][0]["close"]["digits"] == "106"
    assert package["binding_digest"] != build_evidence_package(result, **context)["binding_digest"]


def test_d3_fabricated_accepted_state_cannot_replace_recomputed_result():
    result, context = _fixture()
    fabricated = replace(result, accepted=(), accepted_raw_indices=())
    package = build_evidence_package(fabricated, **context)
    assert "SUPPLIED_VALIDATION_MISMATCH" in package["reconciliation_issues"]
    assert package["validation_snapshots"]["supplied"]["accepted"] == ()
    assert len(package["validation_snapshots"]["recomputed"]["accepted"]) == 16


def test_d3_supplied_warning_is_preserved_even_when_fresh_validation_differs():
    result, context = _fixture()
    warning = DataQualityIssue(None, None, "SYNTHETIC_WARNING", Severity.WARNING, "Retain this supplied finding.")
    supplied = replace(result, issues=result.issues + (warning,))
    package = build_evidence_package(supplied, **context)
    assert "SUPPLIED_VALIDATION_MISMATCH" in package["reconciliation_issues"]
    assert package["validation_snapshots"]["supplied"]["issues"][-1]["code"] == "SYNTHETIC_WARNING"
    assert package["validation_snapshots"]["recomputed"]["issues"] == ()


def test_d3_volatile_retrieval_changes_raw_and_binding_without_erasing_provenance():
    result, context = _fixture()
    changed_rows = tuple(replace(row, provenance=replace(
        row.provenance, retrieved_at=row.provenance.retrieved_at + timedelta(seconds=1),
    )) for row in result.records)
    changed_result = validate_security_records(
        changed_rows, metadata=result.metadata, policy=context["policy"], provider_status=result.provider_status,
    )
    first, second = build_evidence_package(result, **context), build_evidence_package(changed_result, **context)
    assert first["content_digest"] == second["content_digest"]
    assert first["raw_input_digest"] != second["raw_input_digest"]
    assert first["binding_digest"] != second["binding_digest"]


def test_d3_resolver_executable_is_omitted_but_declared_timezone_version_is_required():
    result, context = _fixture()
    first = build_evidence_package(result, **context)
    other = dict(context, policy=replace(context["policy"], timezone_resolver=lambda name: _zone(name)))
    assert first["binding_digest"] == build_evidence_package(result, **other)["binding_digest"]
    assert first["policy_snapshot"]["timezone_resolver"].startswith("EXCLUDED_EXECUTABLE")
    context["versions"].pop("timezone_policy_version")
    assert "versions.timezone_policy_version" in build_evidence_package(result, **context)["missing_evidence"]


def test_d3_empty_package_does_not_invent_time_ids_or_success():
    package = build_evidence_package()
    assert package["assessment_as_of_utc"] is None and package["identity"] is None
    assert {"validation", "policy", "assessment_as_of", "window", "retrieval", "coverage_report", "quality_report"}.issubset(package["missing_evidence"])
    assert package["validation_failures"] == ()
    assert package["real_readiness_eligible"] is False


@pytest.mark.parametrize("field", ["policy", "assessment_as_of", "window", "retrieval", "identity", "references", "versions"])
def test_d3_partial_sections_are_explicit_missing_evidence(field):
    result, context = _fixture()
    context[field] = None
    package = build_evidence_package(result, **context)
    assert any(item == field or item.startswith(field + ".") for item in package["missing_evidence"])
    assert package["data_readiness"] == "NOT_READY"


def test_d3_naive_or_inconsistent_assessment_is_an_explicit_blocker():
    result, context = _fixture()
    invalid = build_evidence_package(result, **dict(context, assessment_as_of=_AT.replace(tzinfo=None)))
    assert "INVALID_ASSESSMENT_TIMESTAMP" in invalid["validation_failures"]
    mismatch = build_evidence_package(result, **dict(context, assessment_as_of=_AT + timedelta(seconds=1)))
    assert {"POLICY_ASSESSMENT_MISMATCH", "WINDOW_ASSESSMENT_MISMATCH"}.issubset(mismatch["reconciliation_issues"])


@pytest.mark.parametrize("change,expected", [
    ({"expires_at": _AT - timedelta(seconds=1)}, "DECLARED_REFERENCE_OUTSIDE_VALIDITY:permission"),
    ({"scope_matches": False}, "DECLARED_REFERENCE_INVALID:permission"),
    ({"disposition": "denied"}, "DECLARED_REFERENCE_REJECTED:permission"),
])
def test_d3_declared_failed_references_are_distinct_from_missing_references(change, expected):
    result, context = _fixture()
    context["references"]["permission"].update(change)
    package = build_evidence_package(result, **context)
    assert expected in package["validation_failures"]
    assert "references.permission" not in package["missing_evidence"]
    assert package["references"]["permission"]["verification_status"] == "NOT_VERIFIABLE"


def test_d3_claimed_digests_are_compared_without_self_referential_binding():
    result, context = _fixture()
    first = build_evidence_package(result, **context)
    correct = {name: first[name] for name in ("content_digest", "raw_input_digest", "binding_digest")}
    claims = {**context["owner_claims"], "claimed_digests": correct}
    checked = build_evidence_package(result, **dict(context, owner_claims=claims))
    assert checked["binding_digest"] == first["binding_digest"]
    assert not any(item.startswith("CLAIMED_DIGEST_MISMATCH") for item in checked["reconciliation_issues"])
    claims["claimed_digests"] = {"binding_digest": "0" * 64}
    mismatch = build_evidence_package(result, **dict(context, owner_claims=claims))
    assert "CLAIMED_DIGEST_MISMATCH:binding_digest" in mismatch["reconciliation_issues"]


def test_d3_verified_or_owner_flags_cannot_relabel_synthetic_evidence():
    result, context = _fixture()
    claims = {"owner_approved": True, "facts_verified": True, "evidence_class": "real", "real_readiness_eligible": True}
    package = build_evidence_package(result, **dict(context, owner_claims=claims))
    assert "SYNTHETIC_EVIDENCE_RELABEL_ATTEMPT" in package["validation_failures"]
    assert package["evidence_class"] == "synthetic" and package["real_readiness_eligible"] is False


@pytest.mark.parametrize("field,value", [
    ("evidence_class", "real"), ("real_readiness_eligible", True), ("data_readiness", "READY"),
    ("phase_2", "YES"), ("selected_provider_id", _SOURCE), ("owner_acceptance", "PASS"),
])
def test_d3_renderer_rejects_spoofed_package_safety_states(field, value):
    package = package_to_dict(build_evidence_package())
    package[field] = value
    with pytest.raises(ContractError):
        package_to_dict(package)


@pytest.mark.parametrize("field", ["actual_five_year_coverage_status", "coverage_status"])
def test_d3_renderer_cannot_upgrade_nested_actual_coverage(field):
    result, context = _fixture()
    package = package_to_dict(build_evidence_package(result, **context))
    package["coverage_report"][field] = "PASS"
    with pytest.raises(ContractError):
        package_to_dict(package)


def test_d3_verification_rebuilds_package_and_detects_stale_or_tampered_views():
    result, context = _fixture()
    package = build_evidence_package(result, **context)
    assert verify_evidence_binding(package, result, **context)
    view = package_to_dict(package)
    view["identity"]["assessment_id"] = "synthetic-tampered"
    assert not verify_evidence_binding(view, result, **context)
    context["versions"]["config_version"] = "synthetic-changed-config"
    assert not verify_evidence_binding(package, result, **context)


def test_d3_invalid_numeric_and_naive_raw_values_remain_json_safe_evidence():
    result, context = _fixture()
    original = result.records[0]
    row = RawMarketRecord(original.record_id, {
        **original.fields, "close": Decimal("sNaN123"),
        "source_supplied_date_without_zone": _AT.replace(tzinfo=None),
    }, original.provenance)
    supplied = replace(result, records=(row,) + result.records[1:])
    package = build_evidence_package(supplied, **context)
    assert any("NON_NUMERIC_PRICE" in item for item in package["validation_failures"])
    raw_view = package["validation_snapshots"]["supplied"]["records"][0]["fields"]
    assert raw_view["close"]["t"] == "decimal"
    assert raw_view["source_supplied_date_without_zone"]["t"] == "invalid_naive_datetime"
    json.dumps(package_to_dict(package), allow_nan=False)


def test_d3_reference_strings_never_trigger_filesystem_network_or_environment_lookup(monkeypatch):
    result, context = _fixture()
    context["references"]["permission"]["reference_id"] = "https://synthetic.invalid/evidence"
    called = []

    def forbidden(*args, **kwargs):
        called.append(True)
        pytest.fail("evidence assembly must not access external resources")

    with monkeypatch.context() as isolated:
        isolated.setattr(builtins, "open", forbidden)
        isolated.setattr(os, "getenv", forbidden)
        isolated.setattr(socket, "create_connection", forbidden)
        isolated.setattr(socket, "getaddrinfo", forbidden)
        package = build_evidence_package(result, **context)
        view = package_to_dict(package)
    assert called == []
    assert view["references"]["permission"]["independently_verified"] is False


def _complete_declarations():
    """Complete structural declarations, never evidence about a real source."""
    from asm_ml.data.providers import RetrievalLimits

    result, context = _fixture()
    context["identity"]["dataset_id"] = "synthetic-dataset"
    context["versions"].update(
        configuration_digest="synthetic-config-digest", schema_version="2.0.0",
        mapping_version="synthetic-mapping-v1", normalization_version="synthetic-normalization-v1",
    )
    for reference in context["references"].values():
        reference["reviewed_at"] = _AT
    context["references"]["permission"].update(
        provider_id=_SOURCE, service_id="synthetic-service", access_route="synthetic-in-memory",
        owner_authorization_ref="synthetic:authorization", retention_policy_ref="synthetic:retention",
        rights={name: "fixture_declared" for name in (
            "retrieval", "processing", "ml_research", "retention", "sharing", "re_retrieval",
        )},
    )
    context["references"]["owner_acceptance"].update(
        accepted_at=_AT, dataset_id="synthetic-dataset", assessment_id="synthetic-assessment",
    )
    context["references"]["reproducibility"].update(
        retention_policy_ref="synthetic:retention", revision_policy_ref="synthetic:revision",
        re_retrieval_policy_ref="synthetic:re-retrieval", limitations=(),
    )
    # Explicit fixture budgets are supplied only as report declarations.
    context["operational_policy"] = dict(
        limits=RetrievalLimits(
            request_timeout_seconds=1, total_duration_seconds=2, max_response_bytes=128,
            max_records=16, max_pages=16, max_requests=16, max_retries=0,
            retry_delay_seconds=0, max_retry_delay_seconds=0, minimum_interval_seconds=0,
        ),
        rate_limit_evidence_ref="synthetic:rate", budget_decision_ref="synthetic:budget",
    )
    return result, context


def test_d3_complete_structural_declarations_still_cannot_accept_real_dataset():
    result, context = _complete_declarations()
    package = build_evidence_package(result, **context)
    assert not package["missing_evidence"]
    assert not package["validation_failures"]
    assert not package["reconciliation_issues"]
    assert package["unverified_evidence"]
    assert package["owner_acceptance"] == "NOT_VERIFIABLE"
    assert package["real_readiness_eligible"] is False


def test_d3_accepted_decimal_equivalence_preserves_lossless_raw_binding():
    result, context = _complete_declarations()
    rows = tuple(replace(row, fields={
        **row.fields, "open": Decimal("100.00"), "close": Decimal("105.000"),
    }) for row in result.records)
    numeric_variant = validate_security_records(
        rows, metadata=result.metadata, policy=context["policy"], provider_status=result.provider_status,
    )
    first = build_evidence_package(result, **context)
    with localcontext() as decimal_context:
        decimal_context.prec = 2
        second = build_evidence_package(numeric_variant, **context)
    assert first["content_digest"] == second["content_digest"]
    assert first["raw_input_digest"] != second["raw_input_digest"]
    assert first["binding_digest"] != second["binding_digest"]


def test_d3_evidence_reference_changes_binding_without_changing_content():
    result, context = _complete_declarations()
    first = build_evidence_package(result, **context)
    metadata = tuple(replace(item, unit_evidence="synthetic:revised-unit-reference") for item in result.metadata)
    updated = validate_security_records(
        result.records, metadata=metadata, policy=context["policy"], provider_status=result.provider_status,
    )
    second = build_evidence_package(updated, **context)
    assert first["content_digest"] == second["content_digest"]
    assert first["binding_digest"] != second["binding_digest"]


@pytest.mark.parametrize("version", ["schema_version", "mapping_version", "normalization_version"])
def test_d3_declared_known_versions_are_reconciled_with_inputs(version):
    result, context = _complete_declarations()
    context["versions"][version] = "synthetic-wrong-version"
    package = build_evidence_package(result, **context)
    assert "DECLARED_" + version.upper() + "_MISMATCH" in package["reconciliation_issues"]


def test_d3_matching_unsupported_spec_versions_are_rejected():
    result, context = _complete_declarations()
    context["identity"]["spec_version"] = context["versions"]["spec_version"] = "99.0.0"
    assert "UNSUPPORTED_SPEC_VERSION" in build_evidence_package(result, **context)["validation_failures"]


def test_d3_omitted_permission_operational_and_acceptance_facts_are_named_blockers():
    result, context = _fixture()
    package = build_evidence_package(result, **context)
    assert {
        "identity.dataset_id", "references.permission.provider_id",
        "references.permission.service_id", "references.permission.access_route",
        "references.permission.owner_authorization_ref", "references.permission.retention_policy_ref",
        "references.permission.rights.ml_research", "references.owner_acceptance.accepted_at",
        "references.reproducibility.revision_policy_ref", "operational_policy.limits",
        "operational_policy.rate_limit_evidence_ref", "versions.configuration_digest",
    }.issubset(package["missing_evidence"])


@pytest.mark.parametrize("field", ["provider_id", "service_id"])
def test_d3_permission_provider_scope_is_reconciled_without_approving_source(field):
    result, context = _complete_declarations()
    context["references"]["permission"][field] = "synthetic-other"
    package = build_evidence_package(result, **context)
    assert "PERMISSION_" + field.upper() + "_MISMATCH" in package["reconciliation_issues"]
    assert package["selected_provider_id"] is None


def test_d3_explicit_denied_required_right_cannot_be_hidden_by_verified_flag():
    result, context = _complete_declarations()
    context["references"]["permission"]["rights"]["ml_research"] = "denied"
    assert "DECLARED_PERMISSION_DENIED:ml_research" in build_evidence_package(result, **context)["validation_failures"]


def test_d3_review_can_occur_after_frozen_data_cutoff_without_inventing_time():
    result, context = _complete_declarations()
    later = _AT + timedelta(days=1)
    context["references"]["owner_acceptance"]["reviewed_at"] = later
    context["references"]["owner_acceptance"]["accepted_at"] = later
    package = build_evidence_package(result, **context)
    assert not package["validation_failures"]
    assert package["references"]["owner_acceptance"]["verification_status"] == "NOT_VERIFIABLE"


@pytest.mark.parametrize("field", ["resolution_evidence", "volume_evidence"])
def test_b2_b4_evidence_refs_change_raw_binding_without_changing_market_content(field):
    result, context = _fixture()
    metadata = (replace(result.metadata[0], **{field: "synthetic:another-reviewed-reference"}),) + result.metadata[1:]
    changed = validate_security_records(result.records, metadata=metadata,
                                       policy=context["policy"], provider_status=result.provider_status)
    assert changed.is_valid
    first, second = build_evidence_package(result, **context), build_evidence_package(changed, **context)
    assert first["content_digest"] == second["content_digest"]
    assert first["raw_input_digest"] != second["raw_input_digest"]
    assert first["binding_digest"] != second["binding_digest"]


@pytest.mark.parametrize("variant,code", [("availability", "AVAILABILITY_EVIDENCE_UNKNOWN"),
                                         ("volume", "VOLUME_FIDELITY_UNKNOWN")])
def test_b3_b4_missing_evidence_classification_is_preserved_in_d3(variant, code):
    result, context = _fixture()
    rows, metadata = list(result.records), list(result.metadata)
    if variant == "availability":
        rows[0] = replace(rows[0], provenance=replace(rows[0].provenance, availability_evidence="unknown"))
    else:
        metadata[0] = replace(metadata[0], volume_evidence="unknown")
    changed = validate_security_records(rows, metadata=metadata,
                                       policy=context["policy"], provider_status=result.provider_status)
    package = build_evidence_package(changed, **context)
    assert "validation." + code in package["missing_evidence"]
    assert "validation." + code not in package["validation_failures"]
    assert "quality." + code in package["missing_evidence"]
    assert package["real_readiness_eligible"] is False


def test_b2_daily_source_resolution_identity_is_committed_to_content():
    result, context = _fixture()
    metadata = tuple(replace(item, source_resolution="1d") for item in result.metadata)
    changed = validate_security_records(result.records, metadata=metadata,
                                       policy=context["policy"], provider_status=result.provider_status)
    assert changed.is_valid
    first, second = build_evidence_package(result, **context), build_evidence_package(changed, **context)
    assert first["content_digest"] != second["content_digest"]
    assert first["binding_digest"] != second["binding_digest"]
