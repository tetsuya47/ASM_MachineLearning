"""Blocked serving FOUNDATION, deliberately unable to run production inference.

The current runtime gate is immutable BLOCKED. A request is validated before
the gate is evaluated; the gate returns an explicit unavailable result before
any registry, model or provider operation. There is no unblocking parameter,
artifact loader, probability fallback or training path in this module.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from re import fullmatch

from asm_ml.core.errors import ContractError
from asm_ml.data.validation.strict_daily import _APPROVED_STOCKS
from asm_ml.forecasting.training import ModelKind


_MODEL_IDS = frozenset("asm_daily_" + kind.value for kind in ModelKind)


@dataclass(frozen=True, slots=True)
class DailyRuntimeGate:
    status: str = field(default="BLOCKED", init=False)
    error_code: str = field(default="RUNTIME_GATE_BLOCKED", init=False)
    error_message: str = field(default="Daily production inference is blocked pending data and model acceptance.", init=False)


_RUNTIME_GATE = DailyRuntimeGate()


@dataclass(frozen=True, slots=True)
class DailyPredictionRequest:
    stock: str
    model_id: str
    model_version: str
    run_id: str
    prediction_as_of: datetime
    horizon: str = "1d"
    schema_version: str = "1.0.0"
    dataset_ref: str | None = None
    snapshot_ref: str | None = None
    lineage_ref: str | None = None

    def __post_init__(self) -> None:
        for value in (self.dataset_ref, self.snapshot_ref, self.lineage_ref):
            if value is not None and (not isinstance(value, str)
                    or fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value) is None):
                raise ContractError("INVALID_REQUEST", "Requested lineage references must be bounded opaque identifiers, never paths.")
        if not isinstance(self.stock, str) or self.stock not in _APPROVED_STOCKS:
            raise ContractError("INVALID_PREDICTION_STOCK", "A stock from the approved Daily target universe is required.")
        if not isinstance(self.model_id, str) or self.model_id not in _MODEL_IDS:
            raise ContractError("INVALID_PREDICTION_MODEL", "An explicit fixed Daily model identifier is required.")
        if (not isinstance(self.model_version, str)
                or fullmatch(r"[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}", self.model_version) is None
                or not isinstance(self.run_id, str)
                or fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", self.run_id) is None):
            raise ContractError("INVALID_PREDICTION_IDENTITY", "Bounded version and run identifiers are required; paths are not accepted.")
        try:
            aware = (isinstance(self.prediction_as_of, datetime) and self.prediction_as_of.tzinfo is not None
                     and self.prediction_as_of.utcoffset() is not None)
        except (TypeError, ValueError, OverflowError):
            aware = False
        if not aware:
            raise ContractError("INVALID_PREDICTION_AS_OF", "An explicit timezone-aware prediction cutoff is required.")
        if self.horizon != "1d" or self.schema_version != "1.0.0":
            raise ContractError("UNSUPPORTED_PREDICTION_CONTRACT", "Only the versioned Daily 1d request contract is supported.")


@dataclass(frozen=True, slots=True)
class DailyPredictionResponse:
    request: DailyPredictionRequest
    status: str = field(default="blocked", init=False)
    runtime_gate: str = field(default="BLOCKED", init=False)
    error_code: str = field(default="RUNTIME_GATE_BLOCKED", init=False)
    error_message: str = field(default=_RUNTIME_GATE.error_message, init=False)
    prediction: None = field(default=None, init=False)
    probability_up: None = field(default=None, init=False)
    feature_version: None = field(default=None, init=False)
    input_snapshot_id: None = field(default=None, init=False)

    @property
    def real_readiness_eligible(self) -> bool:
        return False

    @property
    def lineage_verification(self) -> str | None:
        return "UNVERIFIED" if any(value is not None for value in (
            self.request.dataset_ref, self.request.snapshot_ref, self.request.lineage_ref)) else None

    @property
    def executed_lineage_ref(self) -> None:
        return None


class DailyPredictionService:
    """Validate requests and expose the current immutable blocking decision."""

    __slots__ = ("_registry", "_provider", "_clock")

    def __init__(self, registry=None, provider=None, *, clock=None) -> None:
        if clock is not None and not callable(clock):
            raise ContractError("INVALID_INFERENCE_GOVERNANCE", "A callable governance clock is required.")
        self._registry, self._provider = registry, provider
        self._clock = clock if clock is not None else lambda: datetime.now(timezone.utc)

    @property
    def runtime_gate(self) -> DailyRuntimeGate:
        return _RUNTIME_GATE

    def predict(self, request: DailyPredictionRequest) -> DailyPredictionResponse:
        if type(request) is not DailyPredictionRequest:
            raise ContractError("INVALID_PREDICTION_REQUEST", "An explicit typed DailyPredictionRequest is required.")
        request.__post_init__()
        # This fixed gate precedes every possible external operation. This
        # foundation intentionally has no executable branch beyond it.
        return DailyPredictionResponse(request)

    def assess(self, request: DailyPredictionRequest, *, model=None, acceptance=None, snapshot=None, policy=None):
        """Inspect supplied metadata with an observed clock, without resolving dependencies.

        This separate preflight does not change predict's fixed blocked response
        or execute a model, including when all supplied metadata checks pass.
        """
        from .governance import assess_inference_eligibility

        return assess_inference_eligibility(request, model=model, acceptance=acceptance,
                                            snapshot=snapshot, policy=policy, assessed_at=self._clock())


__all__ = ["DailyPredictionRequest", "DailyPredictionResponse", "DailyPredictionService", "DailyRuntimeGate"]
