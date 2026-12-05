"""In-memory synthetic Intraday orchestration; no transport or model runtime."""

from dataclasses import dataclass, field, replace
from enum import Enum

from asm_ml.core.errors import ContractError, ProviderError, ProviderTimeoutError, ProviderUnavailableError
from asm_ml.data.contracts import Severity
from asm_ml.data.panel import EvidenceClass
from asm_ml.data.readiness.evidence import canonical_digest
from .calendar import SessionCalendar, checked_session
from .datasets import IntradayDataset, IntradayTargetSpec, build_intraday_dataset
from .features import IntradayFeatureConfig, IntradayFeatureSet, _checked_cutoffs, build_intraday_features
from .freshness import FreshnessPolicy
from .provider import IntradayProvider
from .schema import (
    IntradayBatch, IntradayProviderStatus, IntradayQualityReport, IntradayRequest,
    RecordDisposition, _identifier,
)
from .validation import validate_intraday_batch


class IntradayPipelineStatus(str, Enum):
    SUCCEEDED = "SUCCEEDED"
    REJECTED = "REJECTED"
    QUARANTINED = "QUARANTINED"
    BLOCKED = "BLOCKED"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class IntradayPipelineResult:
    run_id: str
    request: IntradayRequest
    status: IntradayPipelineStatus
    error_codes: tuple[str, ...] = ()
    batch: IntradayBatch | None = None
    quality: IntradayQualityReport | None = None
    features: IntradayFeatureSet | None = None
    dataset: IntradayDataset | None = None
    schema_version: str = field(default="intraday-pipeline-v1", init=False)
    data_readiness: str = field(default="NOT_READY", init=False)
    production_readiness: str = field(default="BLOCKED", init=False)
    real_readiness_eligible: bool = field(default=False, init=False)
    content_digest: str = field(init=False)

    def __post_init__(self):
        if (not _identifier(self.run_id) or type(self.request) is not IntradayRequest
                or type(self.status) is not IntradayPipelineStatus
                or type(self.error_codes) is not tuple
                or any(not _identifier(code) for code in self.error_codes)
                or len(set(self.error_codes)) != len(self.error_codes)):
            raise ContractError("INVALID_INTRADAY_PIPELINE_RESULT", "An explicit synthetic run result is required.")
        for name, expected in (("request", IntradayRequest), ("batch", IntradayBatch),
                               ("quality", IntradayQualityReport), ("features", IntradayFeatureSet),
                               ("dataset", IntradayDataset)):
            value = getattr(self, name)
            if value is None:
                continue
            if type(value) is not expected:
                raise ContractError("INVALID_INTRADAY_PIPELINE_RESULT", "Run stages must use their exact typed contracts.")
            checked = replace(value)
            if checked.content_digest != value.content_digest:
                raise ContractError("INTRADAY_PIPELINE_BINDING_CHANGED", "A retained stage no longer matches its recorded binding.")
            object.__setattr__(self, name, checked)
        if (self.quality is not None and (self.batch is None
                or self.quality.batch_digest != self.batch.content_digest
                or self.quality.request.content_digest != self.request.content_digest)
                or self.features is not None and (self.quality is None
                or self.features.quality_digest != self.quality.content_digest)
                or self.dataset is not None and (self.features is None
                or self.dataset.features.content_digest != self.features.content_digest)):
            raise ContractError("INTRADAY_PIPELINE_BINDING_CHANGED", "Every run stage must bind its actual preceding input.")
        succeeded = self.status is IntradayPipelineStatus.SUCCEEDED
        if (succeeded and (self.dataset is None or self.quality is None
                or self.quality.status not in (RecordDisposition.VALID, RecordDisposition.WARNING)
                or self.error_codes)
                or not succeeded and (not self.error_codes or self.features is not None or self.dataset is not None)
                or self.status is IntradayPipelineStatus.REJECTED
                and (self.quality is None or self.quality.status is not RecordDisposition.REJECTED)
                or self.status is IntradayPipelineStatus.QUARANTINED
                and (self.quality is None or self.quality.status is not RecordDisposition.QUARANTINED)):
            raise ContractError("INVALID_INTRADAY_PIPELINE_RESULT", "Run status must agree with its outcomes and blocked stages.")
        object.__setattr__(self, "content_digest", canonical_digest({
            "schema_version": self.schema_version, "run_id": self.run_id,
            "request": self.request.content_digest, "status": self.status,
            "error_codes": self.error_codes,
            **{name: None if getattr(self, name) is None else getattr(self, name).content_digest
               for name in ("batch", "quality", "features", "dataset")},
            "data_readiness": self.data_readiness, "production_readiness": self.production_readiness,
            "real_readiness_eligible": self.real_readiness_eligible,
        }))


class IntradayDataPipeline:
    """Compose trusted injected fixture ports, without selecting any real source.

    Declared SYNTHETIC evidence is a caller assertion, not authentication or a
    sandbox for hostile provider implementations. No live adapter is supplied.
    """

    def __init__(self, *, provider: IntradayProvider, calendar: SessionCalendar):
        if not isinstance(provider, IntradayProvider) or not isinstance(calendar, SessionCalendar):
            raise ContractError("INVALID_INTRADAY_PIPELINE", "Explicit provider and session-calendar ports are required.")
        self._provider, self._calendar = provider, calendar

    def execute(self, request, *, run_id, dataset_id, dataset_version, freshness_policy,
                feature_config, feature_cutoffs, target):
        if (type(request) is not IntradayRequest or not _identifier(run_id)
                or not _identifier(dataset_id) or not _identifier(dataset_version)):
            raise ContractError("INVALID_INTRADAY_PIPELINE_INPUT", "Explicit bounded run, dataset and request identities are required.")
        checked = replace(request)
        if checked.content_digest != request.content_digest:
            raise ContractError("INTRADAY_REQUEST_BINDING_CHANGED", "Request scope no longer matches its recorded binding.")
        request = checked

        def result(status, codes=(), **stages):
            return IntradayPipelineResult(run_id, request, status, tuple(dict.fromkeys(codes)), **stages)

        # Check declarations before invoking the injected provider's fetch port.
        try:
            if (self._provider.evidence_class is not EvidenceClass.SYNTHETIC
                    or self._provider.status is not IntradayProviderStatus.AVAILABLE
                    or self._provider.provider_id != request.provider_id):
                return result(IntradayPipelineStatus.BLOCKED, ("INTRADAY_PROVIDER_GATE_BLOCKED",))
        except Exception:
            return result(IntradayPipelineStatus.FAILED, ("INTRADAY_PROVIDER_DECLARATION_FAILED",))
        try:
            if (type(freshness_policy) is not FreshnessPolicy
                    or type(feature_config) is not IntradayFeatureConfig or type(target) is not IntradayTargetSpec):
                raise ContractError("INVALID_INTRADAY_PIPELINE_INPUT", "Explicit Intraday freshness, features and provisional target contracts are required.")
            freshness_policy, feature_config, target = replace(freshness_policy), replace(feature_config), replace(target)
            if target.horizon.interval is not request.interval:
                raise ContractError("INTRADAY_DATASET_SCHEMA_MISMATCH", "Requested interval and provisional horizon must agree.")
            cutoffs = _checked_cutoffs(feature_cutoffs)
            symbols = set(feature_config.target_symbols) | ({feature_config.market_symbol} if feature_config.market_symbol else set())
            if (not symbols.issubset(request.symbols)
                    or any(symbol not in feature_config.target_symbols or instant > request.cutoff
                           for symbol, _, instant in cutoffs)):
                raise ContractError("INVALID_INTRADAY_FEATURE_CUTOFF", "Feature scope and decision cutoffs must belong to the explicit request.")
            try:
                supplied_session = self._calendar.get_session(request.session_id)
            except ContractError as error:
                code = (error.code if error.code in ("INTRADAY_SESSION_NOT_SUPPLIED", "INVALID_INTRADAY_CALENDAR")
                        else "INTRADAY_CALENDAR_FAILED")
                return result(IntradayPipelineStatus.BLOCKED, (code,))
            session = checked_session(supplied_session)
            if session.session_id != request.session_id:
                raise ContractError("INTRADAY_SESSION_MISMATCH", "The calendar must return the exact requested session.")
            session.expected_starts(request.interval, start=request.start, end=request.end, cutoff=request.cutoff)
        except ContractError as error:
            return result(IntradayPipelineStatus.BLOCKED, (error.code,))
        except Exception:
            return result(IntradayPipelineStatus.FAILED, ("INTRADAY_PREFLIGHT_FAILED",))
        try:
            batch = self._provider.fetch_intraday(request)
        except ProviderTimeoutError:
            return result(IntradayPipelineStatus.FAILED, ("PROVIDER_TIMEOUT",))
        except ProviderUnavailableError:
            return result(IntradayPipelineStatus.FAILED, ("PROVIDER_UNAVAILABLE",))
        except ProviderError:
            return result(IntradayPipelineStatus.FAILED, ("INTRADAY_PROVIDER_FAILED",))
        except Exception:
            return result(IntradayPipelineStatus.FAILED, ("INTRADAY_PROVIDER_FAILED",))
        if type(batch) is not IntradayBatch:
            return result(IntradayPipelineStatus.FAILED, ("INVALID_INTRADAY_BATCH",))
        try:
            quality = validate_intraday_batch(batch, request=request, session=session, freshness_policy=freshness_policy)
            if quality.status in (RecordDisposition.REJECTED, RecordDisposition.QUARANTINED):
                status = (IntradayPipelineStatus.REJECTED if quality.status is RecordDisposition.REJECTED
                          else IntradayPipelineStatus.QUARANTINED)
                codes = tuple(issue.code for issue in quality.issues if issue.severity is Severity.ERROR)
                return result(status, codes, batch=batch, quality=quality)
            features = build_intraday_features(quality, session=session, config=feature_config, cutoffs=cutoffs)
            dataset = build_intraday_dataset(features, target, dataset_id=dataset_id, dataset_version=dataset_version)
            return result(IntradayPipelineStatus.SUCCEEDED, batch=batch, quality=quality, features=features, dataset=dataset)
        except ContractError as error:
            return result(IntradayPipelineStatus.FAILED, (error.code,))
        except Exception:
            return result(IntradayPipelineStatus.FAILED, ("INTRADAY_PROCESSING_FAILED",))


__all__ = ["IntradayPipelineStatus", "IntradayPipelineResult", "IntradayDataPipeline"]
