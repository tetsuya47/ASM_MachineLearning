"""Synthetic-only, in-memory evidence assembly; never independent verification.

No reference is opened, resolved, fetched or hashed as a file. Hashes commit to
the supplied in-memory values, not the truth, permission or origin of those
values. Caller assertions and original validation findings remain auditable.
"""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from hashlib import sha256
import json
from math import isfinite
import sys
from types import MappingProxyType

from asm_ml.core.errors import ContractError
from asm_ml.data.lineage import RecordLineage, SourceLineageCatalog, lineage_digest
from asm_ml.data.providers import RetrievalLimits
from asm_ml.data.validation import (
    SecurityValidationPolicy, SecurityValidationResult, validate_security_records,
)
from asm_ml.data.validation.strict_daily import _known as _strict_known
from .coverage import CoverageWindow, build_coverage_report
from .quality import build_quality_report


CANONICALIZATION_VERSION = "asm-offline-evidence-v1"
SPECIFICATION_VERSION = "0.1.0"
_SAFETY = {
    "schema_version": "1.0.0", "report_type": "offline_readiness_evidence",
    "evidence_class": "synthetic", "real_readiness_eligible": False,
    "data_readiness": "NOT_READY", "phase_1": "PARTIAL", "phase_2": "NO",
    "selected_provider_id": None, "verification_status": "NOT_VERIFIABLE",
    "owner_acceptance": "NOT_VERIFIABLE",
}
_IDENTITY = ("evidence_package_id", "assessment_id", "retrieval_run_id", "dataset_id", "spec_version")
_REFERENCES = (
    "permission", "mapping", "calendar", "units", "adjustment", "availability",
    "finality", "reproducibility", "owner_acceptance",
)
_REFERENCE_FIELDS = ("reference_id", "issuer", "scope", "version", "reviewer", "disposition")
_PERMISSION_FIELDS = ("provider_id", "service_id", "access_route", "owner_authorization_ref", "retention_policy_ref")
_RIGHTS = ("retrieval", "processing", "ml_research", "retention", "sharing", "re_retrieval")
_VERSIONS = (
    "spec_version", "code_commit", "adapter_version", "package_version",
    "package_source_commit", "runtime_version", "config_version", "schema_version",
    "mapping_version", "normalization_version", "validation_policy_version",
    "timezone_policy_version", "configuration_digest",
)
_MISSING_CODES = {
    "OWNER_DECISION_REQUIRED", "CALENDAR_NOT_SUPPLIED", "CALENDAR_UNVERIFIED",
    "METADATA_REQUIRED", "METADATA_UNVERIFIED", "AVAILABILITY_UNKNOWN", "FINALITY_UNKNOWN",
    "BLOCKED_UNVERIFIED_CONVERSION",
    "AVAILABILITY_EVIDENCE_UNKNOWN", "VOLUME_FIDELITY_UNKNOWN",
}


def _aware(value):
    try:
        return isinstance(value, datetime) and value.tzinfo is not None and value.utcoffset() is not None
    except (TypeError, ValueError, OverflowError):
        return False


def _utc(value):
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _known(value):
    return _strict_known(value)


def _object_data(value):
    """Never serialize an executable resolver or its process-dependent repr."""
    result = {field.name: getattr(value, field.name) for field in fields(value)
              if not isinstance(value, SecurityValidationPolicy) or field.name != "timezone_resolver"}
    # A catalog has typed (symbol, session) keys internally. Preserve their
    # types as ordered entries without relaxing the string-key map contract.
    if type(value) is SourceLineageCatalog:
        result["entries"] = tuple((symbol, session, record)
                                  for (symbol, session), record in value.entries.items())
    if isinstance(value, SecurityValidationPolicy):
        result["timezone_resolver"] = "EXCLUDED_EXECUTABLE_REQUIRES_DECLARED_POLICY_VERSION"
    return result


def _typed(value, lineage_cache=None):
    """Type-preserving canonical tree, including malformed raw numeric values.

    Decimal coefficient/exponent is independent of the active Decimal context.
    No normalize(), fixed-point expansion, arbitrary repr() or string fallback.
    Aware instants normalize to UTC; naive datetimes retain explicit invalidity.
    """
    if lineage_cache is None:
        lineage_cache = {}

    def encode(item):
        return _typed(item, lineage_cache)

    if type(value) is RecordLineage:
        # Recursive indicators reuse the same immutable source record in many
        # prefixes. Commit its full checked digest rather than duplicating the
        # record payload for every dependency edge. The cache lives for this
        # canonicalization only; detached display still includes all fields.
        key = id(value)
        if key not in lineage_cache:
            if (lineage_digest(value._payload()) != value.content_digest
                    or lineage_digest(value.identity._payload()) != value.identity.content_digest):
                raise ContractError("INVALID_EVIDENCE_VALUE", "Record lineage no longer matches its recorded digest.")
            lineage_cache[key] = (value, {"schema_version": value.schema_version,
                                           "content_digest": value.content_digest})
        return {"t": "record_lineage_ref", "v": encode(lineage_cache[key][1])}
    if (type(value).__module__ == "asm_ml.forecasting.training"
            and type(value).__name__ == "TrainingBoundaryEvidence"):
        # Inspect the exact already-loaded class without importing forecasting
        # into the data layer. The source remains available for verification.
        training_module = sys.modules.get("asm_ml.forecasting.training")
        if training_module is not None and type(value) is vars(training_module).get("TrainingBoundaryEvidence"):
            key = ("training_boundary", id(value))
            if key not in lineage_cache:
                checked = replace(value)
                if checked.content_digest != value.content_digest:
                    raise ContractError("INVALID_EVIDENCE_VALUE", "Training evidence no longer matches its actual source bindings.")
                lineage_cache[key] = (value, {
                    "schema_version": checked.schema_version, "content_digest": checked.content_digest,
                    "partition_digest": checked.partition_digest, "sample_clocks": checked.sample_clocks,
                    "lineage_digest": checked.lineage_digest,
                    "source_partition_digest": checked.source_partition.content_digest,
                })
            return {"t": "training_boundary_ref", "v": encode(lineage_cache[key][1])}
    if value is None:
        return {"t": "null"}
    if isinstance(value, Enum):
        return {"t": "enum", "class": type(value).__module__ + "." + type(value).__qualname__, "v": encode(value.value)}
    if type(value) is bool:
        return {"t": "bool", "v": value}
    if type(value) is int:
        try:
            return {"t": "int", "v": str(value)}
        except ValueError:
            raise ContractError("INVALID_EVIDENCE_VALUE", "Integer exceeds canonical string representation limits.") from None
    if type(value) is float:
        return {"t": "float", "v": value.hex()}
    if isinstance(value, Decimal):
        parts = value.as_tuple()
        return {"t": "decimal", "sign": parts.sign, "digits": "".join(map(str, parts.digits)),
                "exponent": parts.exponent}
    if isinstance(value, datetime):
        return {"t": "datetime_utc" if _aware(value) else "invalid_naive_datetime",
                "v": _utc(value) if _aware(value) else value.isoformat(timespec="microseconds")}
    if type(value) is date:
        return {"t": "date", "v": value.isoformat()}
    if type(value) is str:
        return {"t": "str", "v": value}
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ContractError("INVALID_EVIDENCE_VALUE", "Canonical evidence mappings require string keys.")
        return {"t": "map", "v": [[key, encode(value[key])] for key in sorted(value)]}
    if isinstance(value, (tuple, list)):
        return {"t": "tuple" if isinstance(value, tuple) else "list", "v": [encode(item) for item in value]}
    if isinstance(value, (set, frozenset)):
        children = [encode(item) for item in value]
        children.sort(key=_dump)
        return {"t": "frozenset" if isinstance(value, frozenset) else "set", "v": children}
    if is_dataclass(value) and not isinstance(value, type):
        return {"t": "dataclass", "class": type(value).__module__ + "." + type(value).__qualname__,
                "v": encode(_object_data(value))}
    raise ContractError("INVALID_EVIDENCE_VALUE", "Unsupported in-memory evidence value; no representation was guessed.")


def _dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def canonical_json(value) -> str:
    """Canonical JSON for supported in-memory values, never filesystem input."""
    try:
        return _dump(_typed(value))
    except (RecursionError, OverflowError, ValueError):
        raise ContractError("INVALID_EVIDENCE_VALUE", "Evidence cannot be represented canonically.") from None


def canonical_digest(value) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _display(value):
    """Detached JSON-safe view; digests use the original typed values above."""
    if value is None or type(value) in (str, bool):
        return value
    if type(value) is int:
        try:
            str(value)
        except ValueError:
            raise ContractError("INVALID_EVIDENCE_VALUE", "Integer exceeds canonical string representation limits.") from None
        return value
    if isinstance(value, Enum):
        return _typed(value)
    if isinstance(value, Decimal) or type(value) is float and not isfinite(value):
        return _typed(value)
    if type(value) is float:
        return value
    if isinstance(value, datetime):
        return _utc(value) if _aware(value) else _typed(value)
    if type(value) is date:
        return value.isoformat()
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ContractError("INVALID_EVIDENCE_VALUE", "Evidence mappings require string keys.")
        return {key: _display(value[key]) for key in sorted(value)}
    if isinstance(value, (tuple, list)):
        return [_display(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_display(item) for item in sorted(value, key=canonical_json)]
    if is_dataclass(value) and not isinstance(value, type):
        return _display(_object_data(value))
    raise ContractError("INVALID_EVIDENCE_VALUE", "Unsupported evidence value; no representation was guessed.")


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _mapping(value, field):
    if value is not None and not isinstance(value, Mapping):
        raise ContractError("INVALID_EVIDENCE_INPUT", "Evidence sections must be mappings or null.", field=field)
    if value is not None and any(type(key) is not str for key in value):
        raise ContractError("INVALID_EVIDENCE_INPUT", "Evidence section keys must be strings.", field=field)
    return value or {}


def _accepted_content(result):
    if result is None:
        return ()
    content = []
    conversions = {trace.raw_index: trace.policy for trace in result.conversions}
    for position, record in enumerate(result.accepted):
        data = _object_data(record)
        # Content is separate from run, evidence references and timing. All of
        # those remain committed by raw_input_digest and the full binding.
        data.pop("exchange_evidence")
        data.pop("lineage", None)
        data["provenance"] = {"provider_id": record.provenance.provider_id}
        raw_index = result.accepted_raw_indices[position]
        metadata = result.metadata[raw_index]
        sidecar = {name: getattr(metadata, name) for name in (
            "source_symbol", "service_id", "price_unit", "price_scale", "volume_unit",
            "adjustment_version", "ohlc_adjustment_bases", "mapping_version",
            "normalization_version", "vintage_id",
            "interval", "source_resolution", "volume_state",
        )}
        if raw_index in conversions:
            rule = conversions[raw_index]
            # Source metadata remains raw; describe the derived output here so
            # an evidence consumer cannot apply its source scale a second time.
            sidecar["price_unit"] = rule.target_price_unit
            sidecar["price_scale"] = rule.target_price_scale
        content.append(_semantic_numbers({"record": data, "metadata": sidecar}))
    return tuple(sorted(content, key=canonical_json))


def _semantic_numbers(value):
    """Canonicalize accepted Decimal values without rounding or expansion.

    Raw hashing stays lossless. This content-only representation treats 100,
    100.0 and 1E2 equally, even with a small active Decimal precision.
    """
    if isinstance(value, Decimal):
        parts = value.as_tuple()
        digits, exponent = list(parts.digits), parts.exponent
        if not value.is_finite():
            raise ContractError("INVALID_ACCEPTED_CONTENT", "Accepted numbers must be finite.")
        if not any(digits):
            return {"decimal_value": [0, "0", 0]}
        while digits[-1] == 0:
            digits.pop()
            exponent += 1
        return {"decimal_value": [parts.sign, "".join(map(str, digits)), exponent]}
    if isinstance(value, Mapping):
        return {key: _semantic_numbers(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_semantic_numbers(item) for item in value)
    return value


def _report_findings(name, report, missing, failures, reconciliation):
    for field, destination in (("missing_evidence", missing), ("validation_failures", failures),
                               ("reconciliation_issues", reconciliation)):
        for item in report.get(field, ()):
            code = item if isinstance(item, str) else item.get("code", "UNCLASSIFIED") if isinstance(item, Mapping) else "UNCLASSIFIED"
            destination.add(name + "." + code)


def build_evidence_package(
    validation: SecurityValidationResult | None = None, *,
    policy: SecurityValidationPolicy | None = None, assessment_as_of: datetime | None = None,
    window: CoverageWindow | None = None, retrieval=None, identity=None,
    references=None, versions=None, owner_claims=None, exceptions=None,
    operational_policy=None,
) -> Mapping:
    """Recompute software findings and assemble a conservative offline package.

    Caller-supplied verification/Owner flags never provide independent evidence.
    Claimed digests belong in owner_claims['claimed_digests']; those assertions
    are excluded from their own preimage to avoid a self-referential hash.
    Every other claim is bound. Missing evidence never invents IDs or time.
    """
    sections = {name: _mapping(value, name) for name, value in (
        ("identity", identity), ("references", references), ("versions", versions),
        ("owner_claims", owner_claims), ("operational_policy", operational_policy),
    )}
    missing, failures, reconciliation = set(), set(), set()
    unverified = {"SYNTHETIC_ONLY", "EXTERNAL_EVIDENCE_NOT_INDEPENDENTLY_VERIFIED", "OWNER_ACCEPTANCE_NOT_VERIFIABLE"}
    if validation is not None and not isinstance(validation, SecurityValidationResult):
        raise ContractError("INVALID_EVIDENCE_INPUT", "A typed security validation result or null is required.", field="validation")
    if policy is not None and not isinstance(policy, SecurityValidationPolicy):
        raise ContractError("INVALID_EVIDENCE_INPUT", "A typed security validation policy or null is required.", field="policy")
    if validation is None:
        missing.add("validation")
    if policy is None:
        missing.add("policy")
    if assessment_as_of is None:
        missing.add("assessment_as_of")
    elif not _aware(assessment_as_of):
        failures.add("INVALID_ASSESSMENT_TIMESTAMP")
    if window is None:
        missing.add("window")
    elif not isinstance(window, CoverageWindow):
        raise ContractError("INVALID_EVIDENCE_INPUT", "A typed coverage window or null is required.", field="window")
    if retrieval is None:
        missing.add("retrieval")
    if _aware(assessment_as_of):
        for name, instant in (("policy", policy.as_of if policy is not None else None),
                              ("window", window.assessment_as_of_utc if window is not None else None)):
            if instant is None:
                missing.add(name + ".assessment_as_of")
            elif not _aware(instant):
                failures.add("INVALID_" + name.upper() + "_ASSESSMENT_TIMESTAMP")
            elif instant != assessment_as_of:
                reconciliation.add(name.upper() + "_ASSESSMENT_MISMATCH")
    for name in _IDENTITY:
        if not _known(sections["identity"].get(name)):
            missing.add("identity." + name)
    for name in _VERSIONS:
        if not _known(sections["versions"].get(name)):
            missing.add("versions." + name)
    spec_identity, spec_version = sections["identity"].get("spec_version"), sections["versions"].get("spec_version")
    if _known(spec_identity) and _known(spec_version) and spec_identity != spec_version:
        reconciliation.add("SPEC_VERSION_MISMATCH")
    if any(_known(value) and value != SPECIFICATION_VERSION for value in (spec_identity, spec_version)):
        failures.add("UNSUPPORTED_SPEC_VERSION")

    operations = sections["operational_policy"]
    # Reuse the I5 contract; do not introduce a second budget validator.
    if operations.get("limits") is None:
        missing.add("operational_policy.limits")
    elif not isinstance(operations["limits"], RetrievalLimits):
        failures.add("INVALID_OPERATIONAL_LIMITS_CONTRACT")
    for name in ("rate_limit_evidence_ref", "budget_decision_ref"):
        if not _known(operations.get(name)):
            missing.add("operational_policy." + name)

    reference_views = {}
    for name in sorted(set(_REFERENCES) | set(sections["references"])):
        declaration = sections["references"].get(name)
        if declaration is None:
            missing.add("references." + name)
        elif not isinstance(declaration, Mapping):
            missing.add("references." + name + ".structured_details")
        else:
            for field in _REFERENCE_FIELDS:
                if not _known(declaration.get(field)):
                    missing.add("references." + name + "." + field)
            if not _aware(declaration.get("reviewed_at")):
                missing.add("references." + name + ".reviewed_at")
            if name == "permission":
                for field in _PERMISSION_FIELDS:
                    if not _known(declaration.get(field)):
                        missing.add("references.permission." + field)
                rights = declaration.get("rights")
                for right in _RIGHTS:
                    status = rights.get(right) if isinstance(rights, Mapping) else None
                    if not _known(status):
                        missing.add("references.permission.rights." + right)
                    elif right in {"retrieval", "processing", "ml_research", "retention"} and status.lower() in {"denied", "forbidden"}:
                        failures.add("DECLARED_PERMISSION_DENIED:" + right)
            if name == "owner_acceptance":
                if not _aware(declaration.get("accepted_at")):
                    missing.add("references.owner_acceptance.accepted_at")
                for field in ("dataset_id", "assessment_id"):
                    value = declaration.get(field)
                    if not _known(value):
                        missing.add("references.owner_acceptance." + field)
                    elif _known(sections["identity"].get(field)) and value != sections["identity"][field]:
                        reconciliation.add("OWNER_ACCEPTANCE_" + field.upper() + "_MISMATCH")
            if name == "reproducibility":
                for field in ("retention_policy_ref", "revision_policy_ref", "re_retrieval_policy_ref"):
                    if not _known(declaration.get(field)):
                        missing.add("references.reproducibility." + field)
                if declaration.get("limitations") is None:
                    missing.add("references.reproducibility.limitations")
            if declaration.get("expired") is True or declaration.get("scope_matches") is False:
                failures.add("DECLARED_REFERENCE_INVALID:" + name)
            disposition = declaration.get("disposition")
            if isinstance(disposition, str) and disposition.lower() in {"denied", "rejected"}:
                failures.add("DECLARED_REFERENCE_REJECTED:" + name)
            for field in ("effective_from", "expires_at"):
                instant = declaration.get(field)
                if instant is not None:
                    if not _aware(instant):
                        missing.add("references." + name + "." + field + ".precise_aware_instant")
                    elif _aware(assessment_as_of) and (
                        field == "effective_from" and instant > assessment_as_of
                        or field == "expires_at" and instant < assessment_as_of
                    ):
                        failures.add("DECLARED_REFERENCE_OUTSIDE_VALIDITY:" + name)
        reference_views[name] = {"declaration": _display(declaration),
                                 "verification_status": "NOT_VERIFIABLE", "independently_verified": False}
        if declaration is not None:
            unverified.add("references." + name)

    fresh = None
    if validation is not None and policy is not None:
        try:
            fresh = validate_security_records(
                validation.records, metadata=validation.metadata, policy=policy,
                provider_status=validation.provider_status,
            )
        except Exception:
            failures.add("VALIDATION_RECOMPUTE_FAILED")
        if fresh is not None and canonical_digest(validation) != canonical_digest(fresh):
            reconciliation.add("SUPPLIED_VALIDATION_MISMATCH")
    if fresh is not None:
        known_versions = {
            "schema_version": {row.schema_version for row in fresh.accepted},
            "mapping_version": {item.mapping_version for item in fresh.metadata if item is not None and _known(item.mapping_version)},
            "normalization_version": {item.normalization_version for item in fresh.metadata if item is not None and _known(item.normalization_version)},
        }
        for name, observed in known_versions.items():
            declared = sections["versions"].get(name)
            if observed and _known(declared) and observed != {declared}:
                reconciliation.add("DECLARED_" + name.upper() + "_MISMATCH")
        permission = sections["references"].get("permission")
        if isinstance(permission, Mapping):
            providers = {row.provenance.provider_id for row in fresh.records}
            services = {item.service_id for item in fresh.metadata if item is not None and _known(item.service_id)}
            for name, observed in (("provider_id", providers), ("service_id", services)):
                declared = permission.get(name)
                if observed and _known(declared) and observed != {declared}:
                    reconciliation.add("PERMISSION_" + name.upper() + "_MISMATCH")
        for issue in fresh.issues:
            (missing if issue.code in _MISSING_CODES else failures).add("validation." + issue.code)
    coverage = quality = None
    if fresh is not None:
        quality = build_quality_report(fresh, universe=policy.universe, exceptions=exceptions)
        _report_findings("quality", quality, missing, failures, reconciliation)
        if window is not None:
            coverage = build_coverage_report(fresh, policy=policy, window=window,
                                             retrieval=retrieval or {}, exceptions=exceptions)
            _report_findings("coverage", coverage, missing, failures, reconciliation)
    if quality is None:
        missing.add("quality_report")
    if coverage is None:
        missing.add("coverage_report")

    claims = sections["owner_claims"]
    if (claims.get("evidence_class", "synthetic") != "synthetic"
            or claims.get("real_readiness_eligible", False) is not False):
        failures.add("SYNTHETIC_EVIDENCE_RELABEL_ATTEMPT")
    content_digest = canonical_digest(_accepted_content(fresh))
    raw_digest = canonical_digest(None if validation is None else {
        "records": validation.records, "metadata": validation.metadata,
    })
    claims_bound = {key: value for key, value in claims.items() if key != "claimed_digests"}
    binding = {
        "canonicalization_version": CANONICALIZATION_VERSION,
        "content_digest": content_digest, "raw_input_digest": raw_digest,
        "supplied_validation": validation, "recomputed_validation": fresh,
        "policy": policy, "assessment_as_of": assessment_as_of, "window": window,
        "retrieval": retrieval, "identity": identity, "references": references,
        "versions": versions, "owner_claims": claims_bound, "exceptions": exceptions,
        "operational_policy": operational_policy,
        "coverage_report": coverage, "quality_report": quality,
    }
    binding_digest = canonical_digest(binding)
    actual = {"content_digest": content_digest, "raw_input_digest": raw_digest, "binding_digest": binding_digest}
    claimed = claims.get("claimed_digests")
    if claimed is not None:
        if not isinstance(claimed, Mapping):
            failures.add("INVALID_CLAIMED_DIGESTS")
        else:
            for name, digest in claimed.items():
                if name not in actual or type(digest) is not str or digest != actual[name]:
                    reconciliation.add("CLAIMED_DIGEST_MISMATCH:" + name if isinstance(name, str) else "INVALID_CLAIMED_DIGEST_NAME")
    package = {
        **_SAFETY, **actual, "canonicalization_version": CANONICALIZATION_VERSION,
        "specification_version": SPECIFICATION_VERSION,
        "assessment_as_of_utc": _utc(assessment_as_of) if _aware(assessment_as_of) else None,
        "identity": _display(identity), "references": reference_views,
        "versions": _display(versions), "owner_claims": _display(owner_claims),
        "policy_snapshot": _display(policy), "window_snapshot": _display(window),
        "retrieval_snapshot": _display(retrieval), "exceptions": _display(exceptions),
        "operational_policy_snapshot": _display(operational_policy),
        "limitations": (
            "References, rights, versions and Owner decisions are caller declarations, never independently verified.",
            "Timezone resolver code is not hashed; its declared policy version and recomputed outcomes are bound.",
            "Content hashes exclude run identifiers, evidence references and provenance timing; full binding retains them.",
            "Operational limits describe declared policy; this report does not execute or verify transport enforcement.",
        ),
        "validation_snapshots": {"supplied": _display(validation), "recomputed": _display(fresh)},
        "coverage_report": _display(coverage), "quality_report": _display(quality),
        "missing_evidence": sorted(missing), "validation_failures": sorted(failures),
        "reconciliation_issues": sorted(reconciliation), "unverified_evidence": sorted(unverified),
    }
    return _freeze(package)


def package_to_dict(package: Mapping) -> dict:
    """Return a detached JSON-safe view only if fixed safety states are intact."""
    if not isinstance(package, Mapping):
        raise ContractError("INVALID_EVIDENCE_PACKAGE", "An offline evidence package mapping is required.")
    for name, expected in _SAFETY.items():
        value = package.get(name)
        if type(value) is not type(expected) or value != expected:
            raise ContractError("INVALID_EVIDENCE_PACKAGE", "Offline evidence safety invariants cannot be overridden.", field=name)
    for name in ("coverage_report", "quality_report"):
        report = package.get(name)
        if report is not None:
            if (not isinstance(report, Mapping) or report.get("evidence_class") != "synthetic"
                    or report.get("real_readiness_eligible") is not False):
                raise ContractError("INVALID_EVIDENCE_PACKAGE", "Nested reports must remain synthetic and ineligible.", field=name)
            for state in ("data_readiness", "phase_1", "phase_2", "selected_provider_id", "verification_status", "owner_acceptance"):
                if state in report and report[state] != _SAFETY[state]:
                    raise ContractError("INVALID_EVIDENCE_PACKAGE", "Nested report safety states cannot be overridden.", field=state)
            for item in (report, *report.get("instruments", ())):
                if not isinstance(item, Mapping):
                    raise ContractError("INVALID_EVIDENCE_PACKAGE", "Nested report rows must be mappings.", field=name)
                for state in ("actual_five_year_coverage_status", "actual_market_quality_status"):
                    if state in item and item[state] != "NOT_VERIFIABLE":
                        raise ContractError("INVALID_EVIDENCE_PACKAGE", "Actual market evidence cannot be verified by this renderer.", field=state)
            if "coverage_status" in report and report["coverage_status"] not in {"FAIL", "NOT_VERIFIABLE"}:
                raise ContractError("INVALID_EVIDENCE_PACKAGE", "Actual coverage cannot pass in this offline package.", field="coverage_status")
    try:
        return _display(package)
    except (RecursionError, OverflowError, ValueError):
        raise ContractError("INVALID_EVIDENCE_VALUE", "Evidence package cannot be represented safely.") from None


def verify_evidence_binding(package: Mapping, validation=None, **inputs) -> bool:
    """Compare the entire package with a fresh build, without verifying sources."""
    try:
        observed = package_to_dict(package)
        expected = package_to_dict(build_evidence_package(validation, **inputs))
        return canonical_json(observed) == canonical_json(expected)
    except (ContractError, TypeError, ValueError, KeyError):
        return False


__all__ = [
    "CANONICALIZATION_VERSION", "SPECIFICATION_VERSION", "canonical_json", "canonical_digest",
    "build_evidence_package", "package_to_dict", "verify_evidence_binding",
]
