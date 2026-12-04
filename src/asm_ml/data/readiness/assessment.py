"""Coherent offline Data Readiness assessment workflow; never real approval.

This module composes strict v2 validation, cross-instrument session alignment,
coverage, quality, exception review, B7 transport capability inspection, and
deterministic evidence packaging into one pure in-memory assessment. Synthetic
or offline fixtures can never produce real_readiness_eligible=True.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from types import MappingProxyType

from asm_ml.config.loader import FoundationConfig
from asm_ml.core.errors import ContractError
from asm_ml.data.contracts import RawMarketRecord
from asm_ml.data.providers import (
    ProviderStatus,
    TransportCapabilityReport,
    inspect_controlled_transport_capabilities,
)
from asm_ml.data.validation import (
    SecurityRecordMetadata,
    SecurityValidationPolicy,
    SecurityValidationResult,
    validate_security_records,
)
from asm_ml.data.validation.strict_daily import (
    _APPROVED_INDICES,
    _APPROVED_STOCKS,
    _known as _strict_known,
)
from .coverage import CoverageWindow, RetrievalScopeEvidence
from .evidence import (
    CANONICALIZATION_VERSION,
    SPECIFICATION_VERSION,
    _display,
    _freeze,
    build_evidence_package,
    canonical_digest,
    package_to_dict,
)
from .quality import ReadinessException


_ASSESSMENT_SAFETY = {
    "schema_version": "1.0.0",
    "report_type": "offline_data_readiness_assessment",
    "evidence_class": "synthetic",
    "real_readiness_eligible": False,
    "data_readiness": "NOT_READY",
    "phase_1": "PARTIAL",
    "phase_2": "NO",
    "selected_provider_id": None,
    "real_dataset_acceptance": "NOT_VERIFIABLE",
}

_NESTED_ASSESSMENT_SAFETY = {
    "five_year_policy_summary": {
        "required_history_years": 5,
        "actual_five_year_coverage_status": "NOT_VERIFIABLE",
    },
    "alignment_report": {
        "actual_market_alignment_status": "NOT_VERIFIABLE",
        "forward_fill_performed": False,
        "shared_calendar_assumed": False,
    },
    "transport_capability": {"real_readiness_eligible": False},
}

_EXTERNAL_BLOCKERS = (
    (
        "B9",
        "external_evidence",
        "EXTERNAL_PERMISSION_UNVERIFIED",
        "Provider permission and Owner authorization evidence cannot be verified offline.",
        "external",
    ),
    (
        "B10",
        "external_evidence",
        "EXTERNAL_MAPPING_CALENDAR_UNVERIFIED",
        "Actual mapping, source capability, exchange, and authoritative calendar evidence for all 16 instruments remain unverified.",
        "external",
    ),
    (
        "B11",
        "external_evidence",
        "EXTERNAL_UNITS_ADJUSTMENT_AVAILABILITY_UNVERIFIED",
        "Actual price/volume units, volume fidelity, adjustments, corporate actions, vintage, and availability evidence remain unverified.",
        "external",
    ),
    (
        "B12",
        "external_evidence",
        "EXTERNAL_FIVE_YEAR_ACCEPTANCE_UNVERIFIED",
        "Actual five-year dataset coverage, market quality, and Owner acceptance remain NOT_VERIFIABLE.",
        "external",
    ),
)


def _build_alignment_report(
    validation: SecurityValidationResult,
    policy: SecurityValidationPolicy,
) -> dict[str, object]:
    """Check per-instrument and stock-vs-index session alignment without ffill.

    Each instrument is aligned strictly against its own explicit expected
    calendar. Cross-instrument checks report any target session where a context
    index was expected to trade per its own calendar but has no accepted row,
    while keeping legitimate venue-calendar differences separate from errors.
    """
    symbols = _APPROVED_STOCKS + _APPROVED_INDICES
    accepted_by_symbol: dict[str, set[date]] = defaultdict(set)
    for row in validation.accepted:
        accepted_by_symbol[row.symbol].add(row.trading_date)

    expected_map = policy.expected_sessions or {}
    verified_map = policy.calendar_verified or {}
    evidence_map = policy.calendar_evidence or {}

    missing_evidence: list[str] = []
    validation_failures: list[str] = []
    per_instrument: list[dict[str, object]] = []
    expected_sets: dict[str, set[date] | None] = {}

    for symbol in symbols:
        sessions = expected_map.get(symbol)
        valid_calendar = (
            sessions is not None
            and len(sessions) > 0
            and all(type(item) is date for item in sessions)
        )
        expected = set(sessions) if valid_calendar else None
        expected_sets[symbol] = expected
        accepted = accepted_by_symbol[symbol]
        if expected is None:
            missing_evidence.append(f"alignment.{symbol}:CALENDAR_NOT_SUPPLIED")
            missing_accepted = None
            extra_accepted = None
        else:
            missing_accepted = sorted(expected - accepted)
            extra_accepted = sorted(accepted - expected)
            if missing_accepted:
                validation_failures.append(f"alignment.{symbol}:MISSING_ACCEPTED_SESSIONS")
            if extra_accepted:
                validation_failures.append(f"alignment.{symbol}:EXTRA_ACCEPTED_SESSIONS")
        if verified_map.get(symbol) is not True or not _strict_known(evidence_map.get(symbol)):
            missing_evidence.append(f"alignment.{symbol}:CALENDAR_UNVERIFIED")
        per_instrument.append({
            "symbol": symbol,
            "role": "prediction_target" if symbol in _APPROVED_STOCKS else "market_context",
            "expected_count": len(expected) if expected is not None else None,
            "accepted_count": len(accepted),
            "missing_accepted_sessions": [day.isoformat() for day in missing_accepted] if missing_accepted is not None else None,
            "extra_accepted_sessions": [day.isoformat() for day in extra_accepted] if extra_accepted is not None else None,
        })

    cross_missing_context: list[dict[str, object]] = []
    venue_calendar_differences: list[dict[str, object]] = []
    for stock in _APPROVED_STOCKS:
        for session in sorted(accepted_by_symbol[stock]):
            for index_symbol in _APPROVED_INDICES:
                index_expected = expected_sets[index_symbol]
                if index_expected is None:
                    continue
                if session in index_expected:
                    if session not in accepted_by_symbol[index_symbol]:
                        cross_missing_context.append({
                            "stock_symbol": stock,
                            "index_symbol": index_symbol,
                            "trading_date": session.isoformat(),
                            "code": "MISSING_EXPECTED_CONTEXT_SESSION",
                        })
                else:
                    venue_calendar_differences.append({
                        "stock_symbol": stock,
                        "index_symbol": index_symbol,
                        "trading_date": session.isoformat(),
                    })

    if cross_missing_context:
        validation_failures.append("alignment:MISSING_EXPECTED_CONTEXT_SESSION")

    status = (
        "FAIL"
        if validation_failures
        else "NOT_VERIFIABLE"
        if missing_evidence
        else "PASS"
    )
    return {
        "software_alignment_status": status,
        "actual_market_alignment_status": "NOT_VERIFIABLE",
        "forward_fill_performed": False,
        "shared_calendar_assumed": False,
        "instruments": per_instrument,
        "missing_expected_context_sessions": cross_missing_context,
        "venue_calendar_differences": venue_calendar_differences,
        "missing_evidence": sorted(set(missing_evidence)),
        "validation_failures": sorted(set(validation_failures)),
    }


def _blocker(
    blocker_id: str,
    category: str,
    code: str,
    reason: str,
    source: str,
) -> dict[str, str]:
    return {
        "blocker_id": blocker_id,
        "category": category,
        "code": code,
        "reason": reason,
        "source": source,
    }


def _transport_dict(report: TransportCapabilityReport) -> dict[str, object]:
    return {
        "provider_id": report.provider_id,
        "supported": report.supported,
        "code": report.code,
        "reason": report.reason,
        "missing_capabilities": list(report.missing_capabilities),
        "cancellation_supported": report.cancellation_supported,
        "real_readiness_eligible": report.real_readiness_eligible,
    }


def assess_offline_data_readiness(
    records: Sequence[RawMarketRecord],
    *,
    metadata: Sequence[SecurityRecordMetadata | None],
    policy: SecurityValidationPolicy,
    provider_status: ProviderStatus,
    assessment_as_of: datetime | None,
    window: CoverageWindow | None,
    retrieval: Mapping[str, RetrievalScopeEvidence | None] | None,
    exceptions: Sequence[Mapping[str, object] | ReadinessException] | None = None,
    identity: Mapping[str, object] | None = None,
    references: Mapping[str, object] | None = None,
    versions: Mapping[str, object] | None = None,
    owner_claims: Mapping[str, object] | None = None,
    operational_policy: Mapping[str, object] | None = None,
    config: FoundationConfig | None = None,
) -> Mapping[str, object]:
    """Run one deterministic offline Data Readiness assessment in memory.

    Composes strict v2 validation, cross-instrument session alignment, coverage,
    quality, exception review, B7 transport capability inspection, and evidence
    packaging. Synthetic fixtures can never produce real_readiness_eligible=True.
    """
    validation = validate_security_records(
        records,
        metadata=metadata,
        policy=policy,
        provider_status=provider_status,
    )
    transport = inspect_controlled_transport_capabilities(config)
    evidence_package = build_evidence_package(
        validation,
        policy=policy,
        assessment_as_of=assessment_as_of,
        window=window,
        retrieval=retrieval,
        identity=identity,
        references=references,
        versions=versions,
        owner_claims=owner_claims,
        exceptions=exceptions,
        operational_policy=operational_policy,
    )
    alignment = _build_alignment_report(validation, policy)

    validation_failures = tuple(evidence_package["validation_failures"])
    missing_evidence = tuple(evidence_package["missing_evidence"])
    reconciliation_issues = tuple(evidence_package["reconciliation_issues"])

    blockers: list[dict[str, str]] = []
    for code in validation_failures:
        blockers.append(_blocker(
            "SW-FAIL",
            "software_failure",
            code,
            "Strict offline validation, coverage, quality, or evidence check failed.",
            "evidence_package",
        ))
    for code in reconciliation_issues:
        blockers.append(_blocker(
            "SW-RECON",
            "reconciliation",
            code,
            "Supplied declarations or snapshots did not reconcile deterministically.",
            "evidence_package",
        ))
    for code in missing_evidence:
        blockers.append(_blocker(
            "SW-EVIDENCE",
            "missing_evidence",
            code,
            "Required offline declaration or evidence reference is missing or sentinel.",
            "evidence_package",
        ))
    for code in alignment["validation_failures"]:
        blockers.append(_blocker(
            "SW-ALIGN",
            "alignment_failure",
            code,
            "Cross-instrument or per-instrument session alignment failed.",
            "alignment_report",
        ))
    for code in alignment["missing_evidence"]:
        blockers.append(_blocker(
            "SW-ALIGN-EVIDENCE",
            "missing_evidence",
            code,
            "Authoritative calendar evidence required for session alignment is missing.",
            "alignment_report",
        ))

    if not transport.supported:
        blockers.append(_blocker(
            "B7",
            "transport_capability",
            transport.code,
            transport.reason,
            "transport_capability",
        ))
    for blocker_id, category, code, reason, source in _EXTERNAL_BLOCKERS:
        blockers.append(_blocker(blocker_id, category, code, reason, source))

    blockers.sort(key=lambda item: (
        item["blocker_id"], item["category"], item["code"], item["source"],
    ))

    has_software_failure = bool(
        validation_failures or reconciliation_issues or alignment["validation_failures"]
    )
    has_missing_evidence = bool(missing_evidence or alignment["missing_evidence"])
    software_status = (
        "FAIL"
        if has_software_failure
        else "NOT_VERIFIABLE"
        if has_missing_evidence
        else "PASS"
    )

    issue_codes = {issue.code for issue in validation.issues}
    fixed_universe_valid = (
        "INVALID_UNIVERSE" not in issue_codes
        and not any("INVALID_REPORT_UNIVERSE" in item for item in validation_failures)
    )
    universe_summary = {
        "approved_stocks": _APPROVED_STOCKS,
        "approved_indices": _APPROVED_INDICES,
        "approved_stock_count": len(_APPROVED_STOCKS),
        "approved_index_count": len(_APPROVED_INDICES),
        "total_instrument_count": len(_APPROVED_STOCKS) + len(_APPROVED_INDICES),
        "fixed_universe_valid": fixed_universe_valid,
    }

    coverage_report = evidence_package["coverage_report"]
    window_snapshot = coverage_report["window"] if coverage_report is not None else None
    five_year_summary = {
        "required_history_years": 5,
        "software_window_status": (
            window_snapshot["software_window_status"] if window_snapshot is not None else "NOT_VERIFIABLE"
        ),
        "convention_id": window_snapshot["convention_id"] if window_snapshot is not None else None,
        "start_date": window_snapshot["start_date"] if window_snapshot is not None else None,
        "end_date": window_snapshot["end_date"] if window_snapshot is not None else None,
        "actual_five_year_coverage_status": "NOT_VERIFIABLE",
    }

    payload = {
        **_ASSESSMENT_SAFETY,
        "canonicalization_version": CANONICALIZATION_VERSION,
        "specification_version": SPECIFICATION_VERSION,
        "software_assessment_status": software_status,
        "universe_summary": universe_summary,
        "five_year_policy_summary": five_year_summary,
        "alignment_report": alignment,
        "transport_capability": _transport_dict(transport),
        "evidence_package": evidence_package,
        "blockers": tuple(blockers),
        "blocker_count": len(blockers),
    }
    # Bind the JSON-safe view so freezing lists into tuples and a legitimate
    # JSON roundtrip cannot change the digest preimage. This unkeyed checksum
    # detects stale/modified reports; it does not authenticate caller evidence.
    assessment_digest = canonical_digest(_display(payload))
    return _freeze({**payload, "assessment_digest": assessment_digest})


def assessment_to_dict(assessment: Mapping[str, object]) -> dict[str, object]:
    """Validate fixed safety states and checksum, then return a detached view.

    Generated immutable assessments and unchanged JSON-roundtripped views are
    supported. The unkeyed digest checks consistency, never source authenticity.
    Nested safety states remain mandatory even if a caller recomputes a digest.
    """
    if not isinstance(assessment, Mapping):
        raise ContractError(
            "INVALID_ASSESSMENT_RESULT",
            "An offline Data Readiness assessment mapping is required.",
        )
    for name, expected in _ASSESSMENT_SAFETY.items():
        value = assessment.get(name)
        if type(value) is not type(expected) or value != expected:
            raise ContractError(
                "INVALID_ASSESSMENT_RESULT",
                "Offline assessment safety invariants cannot be overridden.",
                field=name,
            )
    for section, invariants in _NESTED_ASSESSMENT_SAFETY.items():
        supplied = assessment.get(section)
        if not isinstance(supplied, Mapping):
            raise ContractError(
                "INVALID_ASSESSMENT_RESULT",
                "Offline assessment requires its nested safety summaries.",
                field=section,
            )
        for name, expected in invariants.items():
            value = supplied.get(name)
            if type(value) is not type(expected) or value != expected:
                raise ContractError(
                    "INVALID_ASSESSMENT_RESULT",
                    "Nested offline assessment safety invariants cannot be overridden.",
                    field=section + "." + name,
                )
    evidence_package = assessment.get("evidence_package")
    if not isinstance(evidence_package, Mapping):
        raise ContractError(
            "INVALID_ASSESSMENT_RESULT",
            "Offline assessment requires a nested evidence package.",
            field="evidence_package",
        )
    package_view = package_to_dict(evidence_package)
    result = _display(assessment)
    result["evidence_package"] = package_view
    digest = result.get("assessment_digest")
    payload = {name: value for name, value in result.items() if name != "assessment_digest"}
    if type(digest) is not str or digest != canonical_digest(payload):
        raise ContractError(
            "INVALID_ASSESSMENT_RESULT",
            "The offline assessment digest does not match its content.",
            field="assessment_digest",
        )
    return result


__all__ = [
    "assess_offline_data_readiness",
    "assessment_to_dict",
]
