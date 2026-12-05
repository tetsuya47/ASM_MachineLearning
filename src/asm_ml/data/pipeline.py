"""Daily synthetic acquisition through strict validation to immutable assembly.

This module performs no configuration discovery, provider construction, storage,
network or model operation of its own. The injected MarketDataProvider is a
trusted synthetic/mock dependency, not permission to execute a real adapter.
Input origin is a caller assertion, never independently verified market evidence.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import date
from enum import Enum
from re import fullmatch
from types import MappingProxyType

from asm_ml.core.errors import ContractError, ProviderError
from asm_ml.data.panel import DailyPanel, EvidenceClass
from asm_ml.data.providers.contracts import (
    DailyMarketRequest, MarketDataProvider, ProviderBatch, ProviderStatus,
)
from asm_ml.data.readiness.evidence import canonical_digest
from asm_ml.data.readiness.quality import build_quality_report
from asm_ml.data.validation import (
    SecurityRecordMetadata, SecurityValidationPolicy, SecurityValidationResult,
    validate_security_records,
)


_DIMENSIONS = (
    "completeness", "validity", "uniqueness", "consistency",
    "temporal_continuity", "provider_coverage", "provenance_completeness",
)


class PipelineStatus(str, Enum):
    SUCCEEDED = "SUCCEEDED"
    REJECTED = "REJECTED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in value)
    return value


def _identifier(value):
    return isinstance(value, str) and fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", value) is not None


@dataclass(frozen=True, slots=True)
class DailyPipelineRequest:
    run_id: str
    dataset_id: str
    dataset_version: str
    acquisition: DailyMarketRequest
    evidence_class: EvidenceClass = EvidenceClass.SYNTHETIC

    def __post_init__(self):
        if any(not _identifier(getattr(self, name)) for name in ("run_id", "dataset_id", "dataset_version")):
            raise ContractError("INVALID_PIPELINE_REQUEST", "Explicit bounded run, dataset and version identifiers are required.")
        if not isinstance(self.acquisition, DailyMarketRequest):
            raise ContractError("INVALID_PIPELINE_REQUEST", "A typed Daily acquisition request is required.")
        if self.evidence_class is not EvidenceClass.SYNTHETIC:
            raise ContractError("OFFLINE_PIPELINE_ONLY", "This pipeline accepts declared synthetic fixtures only.")
        # Recheck/snapshot the nested contract rather than retain a caller list.
        object.__setattr__(self, "acquisition", replace(self.acquisition))


def _unknown_quality():
    return {
        "status": "UNKNOWN", "dimensions": {name: "UNKNOWN" for name in _DIMENSIONS},
        "validation_report": None, "missing_sessions": {},
        "counts": {"raw": None, "accepted": None, "quarantined": None, "expected_sessions": None},
        "scope": "requested_daily_window",
        "actual_five_year_coverage_status": "NOT_VERIFIABLE",
        "real_readiness_eligible": False,
    }


def _quality(validation, policy, request, exceptions):
    """Project existing findings; do not reimplement strict acceptance rules."""
    report = build_quality_report(validation, universe=policy.universe, exceptions=exceptions)
    baseline = "PASS" if report["software_quality_status"] == "PASS" else "UNKNOWN"
    dimensions = dict.fromkeys(_DIMENSIONS, baseline)
    issues = report["issues"]
    categories = {item["category"] for item in issues if item["kind"] == "VALIDATION_FAILURE"}
    if report["software_quality_status"] == "FAIL":
        dimensions["validity"] = "FAIL"
    if "duplicates" in categories:
        dimensions["uniqueness"] = "FAIL"
    if categories & {"identity", "units", "adjustment_vintage", "provenance", "duplicates"}:
        dimensions["consistency"] = "FAIL"
    if categories & {"ordering", "temporal", "calendar_coverage"}:
        dimensions["temporal_continuity"] = "FAIL"
    if categories & {"provenance"} or any(
        item["kind"] == "VALIDATION_FAILURE" and "PROVENANCE" in item["code"] for item in issues
    ):
        dimensions["provenance_completeness"] = "FAIL"

    accepted = {}
    for row in validation.accepted:
        accepted.setdefault(row.symbol, set()).add(row.trading_date)
    missing, expected_count, known = {}, 0, True
    for symbol in policy.universe.all_tickers:
        sessions = (policy.expected_sessions or {}).get(symbol)
        if (not sessions or any(type(day) is not date for day in sessions)
                or any(a >= b for a, b in zip(sessions, sessions[1:]))):
            missing[symbol] = None
            known = False
            continue
        expected_count += len(sessions)
        missing[symbol] = tuple(day for day in sessions if day not in accepted.get(symbol, set()))
    if any(value for value in missing.values() if value is not None):
        dimensions["completeness"] = "FAIL"
        dimensions["temporal_continuity"] = "FAIL"
    if not known or any(item["code"] in {"CALENDAR_UNVERIFIED", "CALENDAR_NOT_SUPPLIED"} for item in issues):
        dimensions["completeness"] = "UNKNOWN"
    if not set(request.acquisition.tickers) <= set(accepted):
        dimensions["provider_coverage"] = "FAIL"
    status = "FAIL" if "FAIL" in dimensions.values() else "UNKNOWN" if "UNKNOWN" in dimensions.values() else "PASS"
    return {
        "status": status, "dimensions": dimensions, "validation_report": report,
        "missing_sessions": missing,
        "counts": {"raw": len(validation.records), "accepted": len(validation.accepted),
                   "quarantined": len(validation.quarantine), "expected_sessions": expected_count if known else None},
        "scope": "requested_daily_window",
        "actual_five_year_coverage_status": "NOT_VERIFIABLE",
        "real_readiness_eligible": False,
    }


@dataclass(frozen=True, slots=True)
class DailyPipelineResult:
    request: DailyPipelineRequest
    status: PipelineStatus
    batch: ProviderBatch | None
    validation: SecurityValidationResult | None
    quality: Mapping
    panel: DailyPanel | None
    error_codes: tuple[str, ...]
    request_digest: str
    input_digest: str | None
    context_digest: str
    content_digest: str = field(init=False)

    def __post_init__(self):
        if not isinstance(self.request, DailyPipelineRequest) or not isinstance(self.status, PipelineStatus):
            raise ContractError("INVALID_PIPELINE_RESULT", "Typed pipeline request and status are required.")
        object.__setattr__(self, "quality", _freeze(self.quality))
        object.__setattr__(self, "error_codes", tuple(dict.fromkeys(self.error_codes)))
        if self.request_digest != canonical_digest(self.request):
            raise ContractError("INVALID_PIPELINE_RESULT", "Request evidence does not match the executed request.")
        if not isinstance(self.context_digest, str) or fullmatch(r"[a-f0-9]{64}", self.context_digest) is None:
            raise ContractError("INVALID_PIPELINE_RESULT", "Explicit policy and metadata context binding is required.")
        if self.batch is not None:
            expected_input = canonical_digest({"request_digest": self.request_digest,
                                               "context_digest": self.context_digest, "batch": self.batch})
            if self.input_digest != expected_input:
                raise ContractError("INVALID_PIPELINE_RESULT", "Input evidence does not match the acquired batch.")
        elif self.input_digest is not None:
            raise ContractError("INVALID_PIPELINE_RESULT", "An input batch digest requires an acquired batch.")
        if self.status is PipelineStatus.SUCCEEDED:
            if (self.batch is None or self.validation is None or not self.validation.is_valid
                    or self.panel is None or self.error_codes
                    or self.quality["validation_report"]["software_quality_status"] != "PASS"
                    or set(self.quality["dimensions"]) != set(_DIMENSIONS)
                    or any(value != "PASS" for value in self.quality["dimensions"].values())
                    or self.panel.dataset_id != self.request.dataset_id
                    or self.panel.evidence_class is not self.request.evidence_class
                    or self.batch.records != self.validation.records
                    or self.panel.records != tuple(sorted(self.validation.accepted,
                                                         key=lambda row: (row.symbol, row.trading_date)))
                    or replace(self.panel).content_digest != self.panel.content_digest):
                raise ContractError("INVALID_PIPELINE_RESULT", "Successful execution requires complete validation and assembly evidence.")
        elif self.panel is not None:
            raise ContractError("INVALID_PIPELINE_RESULT", "Unsuccessful runs cannot expose an assembled dataset.")
        object.__setattr__(self, "content_digest", canonical_digest({
            "request": self.request, "status": self.status, "batch": self.batch,
            "validation": self.validation, "quality": self.quality,
            "panel_digest": self.panel.content_digest if self.panel else None,
            "error_codes": self.error_codes, "request_digest": self.request_digest,
            "input_digest": self.input_digest, "context_digest": self.context_digest,
        }))

    @property
    def real_readiness_eligible(self):
        return False

    @property
    def summary(self):
        """Bounded metadata only; never emit raw fields or exception messages."""
        counts = self.quality["counts"]
        return MappingProxyType({
            "run_id": self.request.run_id, "dataset_id": self.request.dataset_id,
            "dataset_version": self.request.dataset_version, "status": self.status.value,
            "evidence_class": self.request.evidence_class.value,
            "raw_count": counts["raw"], "accepted_count": counts["accepted"],
            "quarantined_count": counts["quarantined"],
            "error_codes": self.error_codes, "request_digest": self.request_digest,
            "input_digest": self.input_digest, "context_digest": self.context_digest,
            "content_digest": self.content_digest,
            "panel_digest": self.panel.content_digest if self.panel else None,
            "lineage_status": self.panel.lineage_status if self.panel else "UNKNOWN",
            "data_readiness": "NOT_READY", "selected_provider_id": None,
            "real_readiness_eligible": False, "real_dataset_acceptance": "NOT_VERIFIABLE",
            "production_runtime": "BLOCKED",
        })


def _scope_errors(batch, request, metadata, provider_id):
    errors = []
    if batch.provider_id != provider_id:
        errors.append("PIPELINE_PROVIDER_MISMATCH")
    if len(batch.records) > request.max_records:
        errors.append("PIPELINE_RECORD_LIMIT_EXCEEDED")
    for index, raw in enumerate(batch.records):
        item = metadata[index] if index < len(metadata) else None
        if item is not None and item.symbol is not None and item.symbol not in request.tickers:
            errors.append("PIPELINE_SCOPE_MISMATCH")
        day = raw.fields.get("trading_date")
        if isinstance(day, str):
            try:
                day = date.fromisoformat(day)
            except ValueError:
                day = None  # The strict validator retains/rejects the original.
        if type(day) is date and not request.start_date <= day <= request.end_date:
            errors.append("PIPELINE_SCOPE_MISMATCH")
    return tuple(dict.fromkeys(errors))


class DailyDataPipeline:
    """Trusted injected synthetic provider, explicit policy and in-memory history.

    Each completed attempt claims a unique run ID and dataset/version pair in
    this instance. There is no durable/multi-process catalog, implicit retry,
    live provider factory, permission override or persistence operation.
    """

    def __init__(self, *, provider: MarketDataProvider, policy: SecurityValidationPolicy):
        if not isinstance(provider, MarketDataProvider):
            raise ContractError("INVALID_PIPELINE_PROVIDER", "An injected typed synthetic provider is required.")
        if not isinstance(policy, SecurityValidationPolicy):
            raise ContractError("INVALID_PIPELINE_POLICY", "An explicit strict Daily policy is required.")
        self._provider = provider
        universe = replace(policy.universe,
                           stock_tickers=tuple(policy.universe.stock_tickers),
                           market_indices=tuple(policy.universe.market_indices))
        self._policy = replace(policy, universe=universe,
                               calendar_evidence=_freeze(policy.calendar_evidence),
                               calendar_verified=_freeze(policy.calendar_verified),
                               latest_completed_sessions=_freeze(policy.latest_completed_sessions))
        self._runs = {}
        self._versions = set()

    @property
    def history(self):
        return tuple(self._runs.values())

    def execute(self, request: DailyPipelineRequest, *, metadata: Sequence[SecurityRecordMetadata | None], exceptions=None):
        if not isinstance(request, DailyPipelineRequest):
            raise ContractError("INVALID_PIPELINE_REQUEST", "A typed Daily pipeline request is required.")
        request = replace(request)
        if request.run_id in self._runs:
            raise ContractError("DUPLICATE_PIPELINE_RUN", "A completed run identifier cannot be overwritten.")
        version = request.dataset_id, request.dataset_version
        if version in self._versions:
            raise ContractError("DATASET_VERSION_EXISTS", "A recorded dataset version cannot be overwritten.")
        if (not isinstance(metadata, Sequence) or isinstance(metadata, (str, bytes))
                or any(item is not None and not isinstance(item, SecurityRecordMetadata) for item in metadata)):
            raise ContractError("INVALID_PIPELINE_METADATA", "Explicit positional strict metadata is required.")
        metadata = tuple(None if item is None else replace(item, **{
            member.name: _freeze(getattr(item, member.name)) for member in fields(item)
        }) for item in metadata)
        if exceptions is not None:
            if not isinstance(exceptions, Sequence) or isinstance(exceptions, (str, bytes)):
                raise ContractError("INVALID_PIPELINE_EXCEPTIONS", "An explicit exception review sequence is required.")
            exceptions = tuple(_freeze(item) for item in exceptions)
        if any(symbol not in self._policy.universe.all_tickers for symbol in request.acquisition.tickers):
            raise ContractError("INVALID_PIPELINE_SCOPE", "Requested instruments must belong to the configured universe.")
        request_digest = canonical_digest(request)
        context_digest = canonical_digest({
            "policy": self._policy, "metadata": metadata,
            "exceptions": exceptions,
        })
        batch = validation = panel = None
        quality = _unknown_quality()
        input_digest = None

        def finish(status, codes):
            result = DailyPipelineResult(request, status, batch, validation, quality, panel,
                                         tuple(codes), request_digest, input_digest, context_digest)
            self._runs[request.run_id] = result
            self._versions.add(version)
            return result

        try:
            provider_id, provider_status = self._provider.provider_id, self._provider.status
            if not isinstance(provider_id, str) or not isinstance(provider_status, ProviderStatus):
                return finish(PipelineStatus.FAILED, ("INVALID_PROVIDER_STATUS",))
            if provider_status is not ProviderStatus.AVAILABLE:
                return finish(PipelineStatus.BLOCKED, ("PROVIDER_" + provider_status.value.upper(),))
            if provider_id not in self._policy.allowed_provider_ids:
                return finish(PipelineStatus.BLOCKED, ("PROVIDER_NOT_ALLOWED",))
            batch = self._provider.fetch_daily(request.acquisition)
        except ProviderError as error:
            code = error.code if isinstance(error.code, str) and fullmatch(r"[A-Z][A-Z0-9_]{0,95}", error.code) else "PIPELINE_PROVIDER_FAILED"
            return finish(PipelineStatus.FAILED, (code,))
        except Exception:
            return finish(PipelineStatus.FAILED, ("PIPELINE_PROVIDER_FAILED",))
        if not isinstance(batch, ProviderBatch):
            batch = None
            return finish(PipelineStatus.FAILED, ("INVALID_PROVIDER_RESPONSE",))
        input_digest = canonical_digest({"request_digest": request_digest,
                                         "context_digest": context_digest, "batch": batch})
        errors = _scope_errors(batch, request.acquisition, metadata, provider_id)
        # Do not spend unbounded normalization work on a provider contract breach.
        if "PIPELINE_RECORD_LIMIT_EXCEEDED" in errors:
            quality["status"] = "FAIL"
            quality["counts"]["raw"] = len(batch.records)
            quality["dimensions"]["provider_coverage"] = "FAIL"
            return finish(PipelineStatus.REJECTED, errors)
        try:
            validation = validate_security_records(batch.records, metadata=metadata,
                                                  policy=self._policy, provider_status=batch.status)
            quality = _quality(validation, self._policy, request, exceptions)
            if errors:
                quality["status"] = "FAIL"
                quality["dimensions"]["consistency"] = "FAIL"
                quality["dimensions"]["provider_coverage"] = "FAIL"
            codes = tuple(issue.code for issue in validation.issues)
            if errors or not validation.is_valid:
                return finish(PipelineStatus.REJECTED, errors + codes)
            if quality["validation_report"]["software_quality_status"] != "PASS":
                return finish(PipelineStatus.BLOCKED, ("PIPELINE_QUALITY_UNKNOWN",))
            panel = DailyPanel(
                validation.accepted, self._policy.universe, self._policy.expected_sessions,
                request.evidence_class, request.dataset_id,
            )
        except ContractError as error:
            panel = None
            code = error.code if isinstance(error.code, str) and fullmatch(r"[A-Z][A-Z0-9_]{0,95}", error.code) else "PIPELINE_VALIDATION_FAILED"
            return finish(PipelineStatus.REJECTED, (code,))
        except Exception:
            panel = None
            return finish(PipelineStatus.FAILED, ("PIPELINE_VALIDATION_FAILED",))
        return finish(PipelineStatus.SUCCEEDED, ())


__all__ = ["PipelineStatus", "DailyPipelineRequest", "DailyPipelineResult", "DailyDataPipeline"]
