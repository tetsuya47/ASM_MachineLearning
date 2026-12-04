"""Lazy Pydantic v2 public contracts; no provider, artifact or model objects."""

from types import MappingProxyType
from typing import Literal

from asm_ml.core.errors import ContractError
from asm_ml.data.validation.strict_daily import _APPROVED_STOCKS
from asm_ml.forecasting.training import ModelKind


def build_schemas():
    """Construct real Pydantic schemas only when the optional runtime is used."""
    try:
        from pydantic import BaseModel, ConfigDict, Field, RootModel, field_validator
    except ImportError:
        raise ContractError("DEPENDENCY_UNAVAILABLE", "Pydantic v2 is required for the optional API adapter.") from None
    from asm_ml.application import parse_prediction_as_of

    class PublicModel(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)

    class PredictionRequest(PublicModel):
        ticker: str = Field(min_length=1, max_length=20, json_schema_extra={"enum": list(_APPROVED_STOCKS)})
        model_id: str = Field(min_length=1, max_length=64,
                              json_schema_extra={"enum": ["asm_daily_" + value.value for value in ModelKind]})
        model_version: str = Field(pattern=r"^[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}$")
        run_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
        prediction_as_of: str = Field(min_length=1, max_length=64, json_schema_extra={"format": "date-time"})
        horizon: Literal["1d"] = "1d"
        dataset_ref: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
        snapshot_ref: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
        lineage_ref: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")

        @field_validator("ticker")
        @classmethod
        def approved_ticker(cls, value):
            if value not in _APPROVED_STOCKS:
                raise ValueError("Unsupported Daily target symbol.")
            return value

        @field_validator("model_id")
        @classmethod
        def approved_model(cls, value):
            if value not in {"asm_daily_" + kind.value for kind in ModelKind}:
                raise ValueError("Unsupported Daily model identifier.")
            return value

        @field_validator("prediction_as_of")
        @classmethod
        def aware_cutoff(cls, value):
            try:
                parse_prediction_as_of(value)
            except ContractError:
                raise ValueError("An explicit RFC 3339 offset datetime is required.") from None
            return value

    class BatchPredictionRequest(PublicModel):
        requests: list[PredictionRequest] = Field(min_length=1, max_length=10)

    class ErrorDetail(PublicModel):
        code: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")
        message: str = Field(min_length=1, max_length=256)
        request_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")

    class ErrorResponse(PublicModel):
        error: ErrorDetail

    class HealthResponse(PublicModel):
        status: Literal["ok"]
        service: Literal["asm-ml"]
        schema_version: Literal["1.0.0"]

    class ProjectStatusResponse(PublicModel):
        project_id: str
        version: str
        python_target: str
        scope: Literal["offline_software"]
        data_readiness: Literal["NOT_READY"]
        phase_1: Literal["PARTIAL"]
        phase_2: Literal["NO"]
        selected_provider_id: None
        provider_permission: Literal["NEEDS_PROVIDER_CONFIRMATION"]
        runtime_gate: Literal["BLOCKED"]
        evidence_class: Literal["metadata_only"]
        real_readiness_eligible: Literal[False]
        supported_model_ids: list[str]
        supported_horizons: list[Literal["1d"]]
        prediction_status: Literal["blocked"]

    class DataReadinessResponse(PublicModel):
        status: Literal["NOT_READY"]
        runtime_gate: Literal["BLOCKED"]
        selected_provider_id: None
        provider_permission: Literal["NEEDS_PROVIDER_CONFIRMATION"]
        real_readiness_eligible: Literal[False]
        evidence_class: Literal["metadata_only"]
        real_dataset_acceptance: Literal["NOT_VERIFIABLE"]
        blockers: list[str]

    class InstrumentMetadata(PublicModel):
        symbol: str
        role: Literal["prediction_target", "market_context"]

    class UniverseResponse(PublicModel):
        stocks: list[str]
        market_indices: list[str]
        instruments: list[InstrumentMetadata]
        cross_sector_status: str
        horizon: Literal["1d"]
        evidence_class: Literal["configuration"]

    class StockResponse(PublicModel):
        symbol: str
        role: Literal["prediction_target"]
        horizon: Literal["1d"]
        evidence_class: Literal["configuration"]
        real_readiness_eligible: Literal[False]

    class ProviderMetadata(PublicModel):
        provider_id: str
        provider_name: str
        availability_status: str
        access_status: str
        permission_status: str
        verification_status: str
        integration_status: str
        selected: Literal[False]

    class ProvidersResponse(PublicModel):
        permission_status: Literal["NEEDS_PROVIDER_CONFIRMATION"]
        selected_provider_id: None
        evidence_class: Literal["configuration"]
        providers: list[ProviderMetadata]

    class LineageSummary(PublicModel):
        schema_version: Literal["1.0.0"]
        content_digest: str | None = Field(pattern=r"^[0-9a-f]{64}$")
        completeness: Literal["UNKNOWN", "PARTIAL", "COMPLETE"]
        record_count: int = Field(ge=0)
        missing_record_count: int = Field(ge=0)
        source_count: int = Field(ge=0)
        source_catalog_digest: str | None = Field(pattern=r"^[0-9a-f]{64}$")

    class CandidateMetadata(PublicModel):
        registration_id: str
        registered_at: str = Field(json_schema_extra={"format": "date-time"})
        model_id: str
        model_version: str
        run_id: str
        feature_version: str
        schema_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
        acceptance_status: Literal["OFFLINE_CANDIDATE"]
        evidence_class: Literal["synthetic"]
        real_readiness_eligible: Literal[False]
        dataset_id: str | None = None
        panel_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
        train_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
        training_lineage: LineageSummary | None = None
        model_state: Literal["CANDIDATE", "EVALUATED", "REJECTED", "BLOCKED"] | None = None
        production_eligible: Literal[False] | None = None
        acceptance_decision_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
        acceptance_policy_version: str | None = None

    class ModelResponse(CandidateMetadata):
        pass

    class CalibrationBinMetadata(PublicModel):
        lower: float = Field(ge=0, le=1)
        upper: float = Field(ge=0, le=1)
        count: int = Field(ge=0)
        mean_probability: float | None = Field(ge=0, le=1)
        positive_rate: float | None = Field(ge=0, le=1)
        undefined_reason: Literal["NO_OBSERVATIONS"] | None

    class MetricsMetadata(PublicModel):
        sample_count: int = Field(gt=0)
        threshold: float = Field(gt=0, lt=1)
        confusion_matrix: list[list[int]] = Field(min_length=2, max_length=2)
        accuracy: float = Field(ge=0, le=1)
        precision: float | None = Field(ge=0, le=1)
        recall: float | None = Field(ge=0, le=1)
        f1: float | None = Field(ge=0, le=1)
        balanced_accuracy: float | None = Field(ge=0, le=1)
        balanced_accuracy_reason: Literal["SINGLE_TRUE_CLASS"] | None
        roc_auc: float | None = Field(ge=0, le=1)
        roc_auc_reason: Literal["SINGLE_TRUE_CLASS"] | None
        brier_score: float = Field(ge=0, le=1)
        class_distribution: dict[str, int] | None = None
        precision_reason: str | None = None
        recall_reason: str | None = None
        f1_reason: str | None = None
        pr_auc: float | None = Field(default=None, ge=0, le=1)
        pr_auc_reason: Literal["NO_POSITIVE_CLASS", "NOT_COMPUTED"] | None = None
        expected_calibration_error: float | None = Field(default=None, ge=0, le=1)
        calibration: list[CalibrationBinMetadata] | None = Field(default=None, max_length=100)

    class SymbolMetrics(MetricsMetadata):
        symbol: str

    class WindowMetrics(PublicModel):
        window_id: str
        start_at: str = Field(json_schema_extra={"format": "date-time"})
        end_at: str = Field(json_schema_extra={"format": "date-time"})
        metrics: MetricsMetadata | None
        undefined_reason: Literal["NO_OBSERVATIONS"] | None

    class RegimeMetrics(MetricsMetadata):
        regime: str

    class EvaluationMetadata(CandidateMetadata, MetricsMetadata):
        partition_role: Literal["validation"]
        prediction_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
        by_symbol: list[SymbolMetrics]
        partition_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
        evaluation_lineage: LineageSummary | None = None
        evaluation_report_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
        evaluation_policy_version: str | None = None
        evaluation_policy_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
        evaluation_as_of: str | None = Field(default=None, json_schema_extra={"format": "date-time"})
        heldout_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
        by_window: list[WindowMetrics] | None = None
        by_regime: list[RegimeMetrics] | None = None
        regime_unassigned_count: int | None = Field(default=None, ge=0)

    class InferenceGovernanceMetadata(PublicModel):
        schema_version: Literal["1.0.0"]
        policy_version: Literal["1.0.0"]
        assessed_at: str = Field(json_schema_extra={"format": "date-time"})
        model_state: Literal["CANDIDATE", "EVALUATED", "ACCEPTED", "REJECTED", "BLOCKED"] | None
        reason_codes: list[str] = Field(min_length=1, max_length=64)
        metadata_check_passed: bool
        production_eligible: Literal[False]
        runtime_gate: Literal["BLOCKED"]
        assessment_digest: str = Field(pattern=r"^[0-9a-f]{64}$")

    class PredictionResponse(PredictionRequest):
        prediction_id: str = Field(pattern=r"^pred_[0-9a-f]{32}$")
        status: Literal["blocked"]
        runtime_gate: Literal["BLOCKED"]
        prediction: None
        probability_up: None
        feature_version: None
        input_snapshot_id: None
        error: ErrorDetail
        record_kind: Literal["blocked_prediction_request"]
        evidence_class: Literal["metadata_only"]
        real_readiness_eligible: Literal[False]
        lineage_verification: Literal["UNVERIFIED"] | None = None
        executed_lineage_ref: None = None
        request_recorded_at: str | None = Field(default=None, json_schema_extra={"format": "date-time"})
        prediction_generated_at: None = None
        audit_id: str | None = Field(default=None, pattern=r"^audit_[0-9a-f]{32}$")
        request_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
        inference_governance: InferenceGovernanceMetadata | None = None

    class BatchPredictionResponse(PublicModel):
        items: list[PredictionResponse] = Field(min_length=1, max_length=10)
        total: int = Field(ge=1, le=10)
        status: Literal["blocked"]
        runtime_gate: Literal["BLOCKED"]
        evidence_class: Literal["metadata_only"]
        real_readiness_eligible: Literal[False]

    # Named unions document both kinds of HTTP 503 body without broadening the
    # strict blocked-only response_model used for normal route return values.
    class PredictionUnavailableResponse(RootModel[PredictionResponse | ErrorResponse]):
        pass

    class BatchPredictionUnavailableResponse(RootModel[BatchPredictionResponse | ErrorResponse]):
        pass

    class PageMetadata(PublicModel):
        total: int = Field(ge=0)
        limit: int = Field(ge=1, le=100)
        offset: int = Field(ge=0, le=1_000_000)
        real_readiness_eligible: Literal[False]

    class ModelsResponse(PageMetadata):
        items: list[CandidateMetadata] = Field(max_length=100)
        evidence_class: Literal["synthetic"]

    class EvaluationsResponse(PageMetadata):
        items: list[EvaluationMetadata] = Field(max_length=100)
        evidence_class: Literal["synthetic"]

    class PredictionHistoryResponse(PageMetadata):
        items: list[PredictionResponse] = Field(max_length=100)
        evidence_class: Literal["metadata_only"]

    return MappingProxyType({model.__name__: model for model in (
        PredictionRequest, BatchPredictionRequest, ErrorResponse, HealthResponse,
        ProjectStatusResponse, DataReadinessResponse, UniverseResponse, ProvidersResponse,
        StockResponse, ModelResponse,
        ModelsResponse, EvaluationsResponse, PredictionResponse, BatchPredictionResponse,
        PredictionUnavailableResponse, BatchPredictionUnavailableResponse,
        PredictionHistoryResponse,
    )})


__all__ = ["build_schemas"]
