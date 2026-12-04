"""Shared bounded use cases for optional interfaces; no provider or data I/O.

Only the explicit default factory reads the four existing configuration files.
History records blocked requests, not successful forecasts; it is process-local,
bounded and never persisted. Governance cannot be changed through this layer.
"""

from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from re import fullmatch
from threading import RLock
from uuid import uuid4

from asm_ml.config.loader import FoundationConfig, load_config
from asm_ml.core.errors import ContractError
from asm_ml.registry import CandidateRegistry
from asm_ml.serving import DailyPredictionRequest, DailyPredictionService
from asm_ml.forecasting.training import lineage_summary
from asm_ml.data.readiness.evidence import canonical_digest
from .audit import PredictionAuditEvent
from .errors import public_error


_MODEL_IDS = ("asm_daily_logistic_regression", "asm_daily_knn", "asm_daily_decision_tree", "asm_daily_random_forest")
_OPERATIONS = frozenset({"health", "project_status", "data_readiness", "universe", "provider_status", "model_registry",
                         "stock_metadata", "model_metadata", "evaluation_reports", "predict_daily", "predict_batch",
                         "prediction_history", "prediction_metadata"})
_LINEAGE_REFS = frozenset({"dataset_ref", "snapshot_ref", "lineage_ref"})
_PREDICTION_FIELDS = frozenset({"ticker", "model_id", "model_version", "run_id", "prediction_as_of", "horizon"}) | _LINEAGE_REFS
_REQUIRED_FIELDS = _PREDICTION_FIELDS - {"horizon"} - _LINEAGE_REFS


def _pagination(limit, offset):
    if type(limit) is not int or not 1 <= limit <= 100 or type(offset) is not int or not 0 <= offset <= 1_000_000:
        raise ContractError("INVALID_PAGINATION", "Invalid metadata page bounds.")


def _page(items, limit, offset, evidence):
    _pagination(limit, offset)
    return {"items": list(items[offset:offset + limit]), "total": len(items), "limit": limit,
            "offset": offset, "evidence_class": evidence, "real_readiness_eligible": False}


def parse_prediction_as_of(value: object) -> datetime:
    """Validate an RFC 3339 instant at supported microsecond precision.

    UTC markers and -00:00 identify a known UTC instant; no market-local zone
    is inferred. Reject finer precision rather than silently truncate it.
    """
    try:
        if (not isinstance(value, str) or len(value) > 64
                or fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt][0-9]{2}:[0-5][0-9]:[0-5][0-9]"
                             r"(?:\.[0-9]{1,6})?(?:[Zz]|[+-][0-9]{2}:[0-5][0-9])", value) is None):
            raise ValueError
        instant = datetime.fromisoformat(value.upper())
        if instant.utcoffset() is None:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ContractError("INVALID_PREDICTION_AS_OF", "Supply an explicit RFC 3339 offset datetime with seconds.") from None
    return instant


def _command(payload):
    if (not isinstance(payload, Mapping) or any(not isinstance(key, str) for key in payload)
            or not _REQUIRED_FIELDS.issubset(payload) or not set(payload).issubset(_PREDICTION_FIELDS)):
        raise ContractError("INVALID_REQUEST", "Unsupported Daily request fields.")
    instant = parse_prediction_as_of(payload["prediction_as_of"])
    return DailyPredictionRequest(payload["ticker"], payload["model_id"], payload["model_version"],
                                  payload["run_id"], instant, payload.get("horizon", "1d"),
                                  **{name: payload[name] for name in _LINEAGE_REFS if name in payload})


def _metrics(metrics):
    return {"sample_count": metrics.sample_count, "threshold": metrics.threshold,
            "confusion_matrix": [list(row) for row in metrics.confusion_matrix],
            "accuracy": metrics.accuracy, "precision": metrics.precision, "recall": metrics.recall,
            "f1": metrics.f1, "balanced_accuracy": metrics.balanced_accuracy,
            "balanced_accuracy_reason": metrics.balanced_accuracy_reason,
            "roc_auc": metrics.roc_auc, "roc_auc_reason": metrics.roc_auc_reason, "brier_score": metrics.brier_score,
            "class_distribution": dict(metrics.class_distribution),
            "precision_reason": metrics.precision_reason, "recall_reason": metrics.recall_reason, "f1_reason": metrics.f1_reason,
            "pr_auc": metrics.pr_auc, "pr_auc_reason": metrics.pr_auc_reason,
            "expected_calibration_error": metrics.expected_calibration_error,
            "calibration": [{"lower": item.lower, "upper": item.upper, "count": item.count,
                             "mean_probability": item.mean_probability, "positive_rate": item.positive_rate,
                             "undefined_reason": item.undefined_reason} for item in metrics.calibration]}


def _registration(entry):
    manifest = entry.manifest
    return {"registration_id": entry.registration_id, "registered_at": entry.registered_at.isoformat(),
            "model_id": manifest.model_id, "model_version": manifest.model_version, "run_id": manifest.run_id,
            "feature_version": manifest.feature_version, "schema_digest": manifest.schema_digest,
            "dataset_id": manifest.dataset_id, "panel_digest": manifest.panel_digest,
            "train_digest": manifest.train_digest, "training_lineage": lineage_summary(manifest.lineage),
            "acceptance_status": entry.acceptance_status, "evidence_class": "synthetic",
            "real_readiness_eligible": False}


class ApplicationServices:
    """Central interface boundary. No mutation of config, registry or governance."""

    def __init__(self, config: FoundationConfig, registry: CandidateRegistry | None = None, *, history_capacity: int = 200,
                 audit_capacity: int = 1000, clock=None, acceptance_ledger=None):
        if (not isinstance(config, FoundationConfig) or config.selection_policy is None
                or config.selection_policy.selected_provider_id is not None):
            raise ContractError("GOVERNANCE_CONFIGURATION_MISMATCH", "Offline interfaces require the unselected provider configuration.")
        if registry is not None and type(registry) is not CandidateRegistry:
            raise ContractError("INVALID_REQUEST", "A controlled candidate metadata registry is required.")
        if type(history_capacity) is not int or not 1 <= history_capacity <= 1000:
            raise ContractError("INVALID_REQUEST", "History capacity must be a bounded positive integer.")
        if (type(audit_capacity) is not int or not 1 <= audit_capacity <= 10_000
                or clock is not None and not callable(clock)):
            raise ContractError("INVALID_REQUEST", "Audit capacity and an explicit callable clock must satisfy the bounded contract.")
        if acceptance_ledger is not None:
            from asm_ml.registry.acceptance import AcceptanceLedger
            if type(acceptance_ledger) is not AcceptanceLedger:
                raise ContractError("INVALID_REQUEST", "A controlled in-memory acceptance ledger is required.")
        self._config = config
        self._registry = CandidateRegistry() if registry is None else registry
        self._prediction_service = DailyPredictionService()
        self._history_capacity = history_capacity
        self._history = OrderedDict()
        self._audit = ()
        self._audit_sequence = 0
        self._audit_capacity = audit_capacity
        self._clock = (lambda: datetime.now(timezone.utc)) if clock is None else clock
        self._acceptance_ledger = acceptance_ledger
        self._lock = RLock()

    def health(self):
        return {"status": "ok", "service": "asm-ml", "schema_version": "1.0.0"}

    def project_status(self):
        project = self._config.project
        return {"project_id": project.name, "version": project.version, "python_target": project.python_target,
                "scope": "offline_software", "data_readiness": "NOT_READY", "phase_1": "PARTIAL", "phase_2": "NO",
                "selected_provider_id": None, "provider_permission": "NEEDS_PROVIDER_CONFIRMATION",
                "runtime_gate": "BLOCKED", "evidence_class": "metadata_only", "real_readiness_eligible": False,
                "supported_model_ids": list(_MODEL_IDS), "supported_horizons": ["1d"], "prediction_status": "blocked"}

    def data_readiness(self):
        return {"status": "NOT_READY", "runtime_gate": "BLOCKED", "selected_provider_id": None,
                "provider_permission": "NEEDS_PROVIDER_CONFIRMATION", "real_readiness_eligible": False,
                "evidence_class": "metadata_only", "real_dataset_acceptance": "NOT_VERIFIABLE",
                "blockers": ["PROVIDER_PERMISSION_UNCONFIRMED", "REAL_DATASET_NOT_ACCEPTED", "PRODUCTION_MODEL_NOT_APPROVED"]}

    def universe(self):
        universe = self._config.universe
        return {"stocks": list(universe.stock_tickers), "market_indices": list(universe.market_indices),
                "instruments": [{"symbol": value, "role": role} for role, values in (
                    ("prediction_target", universe.stock_tickers), ("market_context", universe.market_indices)) for value in values],
                "cross_sector_status": universe.cross_sector_status, "horizon": "1d", "evidence_class": "configuration"}

    def provider_status(self):
        return {"permission_status": "NEEDS_PROVIDER_CONFIRMATION", "selected_provider_id": None,
                "evidence_class": "configuration", "providers": [{
                    "provider_id": provider.provider_id, "provider_name": provider.provider_name,
                    "availability_status": provider.availability_status, "access_status": provider.access_status,
                    "permission_status": provider.permission_status, "verification_status": provider.verification_status,
                    "integration_status": provider.integration_status, "selected": False,
                } for provider in sorted(self._config.sources, key=lambda item: item.provider_id)]}

    def stock_metadata(self, ticker: str):
        """Configuration metadata only; never fetch prices or infer freshness."""
        if not isinstance(ticker, str) or fullmatch(r"[A-Z][A-Z0-9]{0,15}", ticker) is None:
            raise ContractError("INVALID_REQUEST", "A bounded uppercase target stock symbol is required.")
        if ticker not in self._config.universe.stock_tickers:
            raise ContractError("STOCK_NOT_FOUND", "The target stock is not in the configured Daily universe.")
        return {"symbol": ticker, "role": "prediction_target", "horizon": "1d",
                "evidence_class": "configuration", "real_readiness_eligible": False}

    def model_registry(self, *, limit=50, offset=0):
        _pagination(limit, offset)
        return _page(tuple(self._candidate_metadata(entry) for entry in self._registry.list_candidates()), limit, offset, "synthetic")

    def _candidate_metadata(self, entry):
        result = _registration(entry)
        decision = (None if self._acceptance_ledger is None else self._acceptance_ledger.latest_decision(*entry.key))
        if decision is not None and decision.manifest_digest != entry.manifest.content_digest:
            raise ContractError("GOVERNANCE_CONFIGURATION_MISMATCH", "Acceptance metadata does not bind this exact candidate.")
        state = None if self._acceptance_ledger is None else self._acceptance_ledger.state_for_model(*entry.key)
        result.update(model_state="EVALUATED" if state is None else state.value,
                      production_eligible=False,
                      acceptance_decision_digest=None if decision is None else decision.content_digest,
                      acceptance_policy_version=None if decision is None else decision.policy_version)
        return result

    def model_metadata(self, registration_id: str):
        """Resolve the opaque ID published by the catalog, without artifacts."""
        if (not isinstance(registration_id, str)
                or fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", registration_id) is None):
            raise ContractError("INVALID_REQUEST", "A bounded candidate registration identifier is required.")
        for entry in self._registry.list_candidates():
            if entry.registration_id == registration_id:
                return self._candidate_metadata(entry)
        raise ContractError("MODEL_NOT_REGISTERED", "The requested candidate metadata is not registered.")

    def evaluation_reports(self, *, limit=50, offset=0):
        _pagination(limit, offset)
        items = []
        for entry in self._registry.list_candidates():
            report = entry.validation_report
            items.append({**self._candidate_metadata(entry), **_metrics(report.overall), "partition_role": report.partition_role,
                          "prediction_digest": report.prediction_digest,
                          "partition_digest": report.partition_digest,
                          "evaluation_lineage": lineage_summary(report.evaluation_lineage),
                          "evaluation_report_digest": report.content_digest,
                          "evaluation_policy_version": None if report.policy is None else report.policy.version,
                          "evaluation_policy_digest": None if report.policy is None else report.policy.content_digest,
                          "evaluation_as_of": None if report.evaluation_as_of is None else report.evaluation_as_of.isoformat(),
                          "heldout_digest": report.heldout_digest,
                          "by_window": [{"window_id": window.window_id, "start_at": window.start_at.isoformat(),
                                         "end_at": window.end_at.isoformat(),
                                         "metrics": None if report.by_window[window.window_id] is None else _metrics(report.by_window[window.window_id]),
                                         "undefined_reason": report.window_undefined_reasons.get(window.window_id)} for window in report.windows],
                          "by_regime": [{"regime": name, **_metrics(metrics)} for name, metrics in report.by_regime.items()],
                          "regime_unassigned_count": report.regime_unassigned_count,
                          "by_symbol": [{"symbol": symbol, **_metrics(metrics)} for symbol, metrics in report.by_symbol.items()]})
        return _page(tuple(items), limit, offset, "synthetic")

    def _blocked_result(self, command):
        response = self._prediction_service.predict(command)
        # Defense in depth: even an accidental future domain change cannot open
        # the interface while this task's fixed governance remains in force.
        if response.status != "blocked" or response.runtime_gate != "BLOCKED" or response.probability_up is not None:
            raise ContractError("GOVERNANCE_CONFIGURATION_MISMATCH", "The domain response violated the blocked serving contract.")
        result = {"prediction_id": "pred_" + uuid4().hex, "ticker": command.stock, "horizon": command.horizon,
                "prediction_as_of": command.prediction_as_of.isoformat(), "model_id": command.model_id,
                "model_version": command.model_version, "run_id": command.run_id,
                "status": "blocked", "runtime_gate": "BLOCKED", "prediction": None, "probability_up": None,
                "feature_version": None, "input_snapshot_id": None,
                "error": public_error(ContractError("RUNTIME_GATE_BLOCKED", ""))["error"],
                "record_kind": "blocked_prediction_request", "evidence_class": "metadata_only", "real_readiness_eligible": False}
        requested = {name: getattr(command, name) for name in _LINEAGE_REFS if getattr(command, name) is not None}
        if requested:
            result.update(requested, lineage_verification="UNVERIFIED", executed_lineage_ref=None)
        return result

    def _observed_at(self):
        try:
            instant = self._clock()
            if not isinstance(instant, datetime) or instant.utcoffset() is None:
                raise ValueError
            return instant.astimezone(timezone.utc)
        except Exception:
            raise ContractError("AUDIT_UNAVAILABLE", "An explicit aware audit clock is unavailable.") from None

    def _record(self, results, commands, operation):
        from asm_ml.serving.governance import assess_inference_eligibility

        with self._lock:
            instant = self._observed_at()
            digest = canonical_digest(tuple(commands))
            event = PredictionAuditEvent(self._audit_sequence + 1, "audit_" + uuid4().hex, instant,
                                         operation, "BLOCKED", "RUNTIME_GATE_BLOCKED", digest,
                                         tuple(result["prediction_id"] for result in results))
            # Prepare every detached record before committing history and audit.
            for result, command in zip(results, commands):
                assessment = assess_inference_eligibility(command, assessed_at=instant)
                result.update(request_recorded_at=instant.isoformat(), prediction_generated_at=None,
                              audit_id=event.audit_id, request_digest=digest,
                              inference_governance=assessment.summary())
            copies = tuple(deepcopy(result) for result in results)
            for result in copies:
                self._history[result["prediction_id"]] = result
                while len(self._history) > self._history_capacity:
                    self._history.popitem(last=False)
            self._audit = (*self._audit, event)[-self._audit_capacity:]
            self._audit_sequence = event.sequence_number

    def record_prediction_rejection(self, operation, error_code):
        """Record safe codes only; rejected raw commands are never hashed/logged."""
        code = public_error(ContractError(error_code, ""))["error"]["code"]
        with self._lock:
            event = PredictionAuditEvent(self._audit_sequence + 1, "audit_" + uuid4().hex,
                                         self._observed_at(), operation, "REJECTED", code, None, ())
            self._audit = (*self._audit, event)[-self._audit_capacity:]
            self._audit_sequence = event.sequence_number

    def prediction_audit(self, *, limit=50, offset=0):
        _pagination(limit, offset)
        with self._lock:
            events = tuple(event.to_dict() for event in reversed(self._audit))
        return _page(events, limit, offset, "metadata_only")

    def predict_daily(self, payload: Mapping):
        try:
            command = _command(payload)
            result = self._blocked_result(command)
            self._record((result,), (command,), "predict_daily")
        except ContractError as error:
            if error.code != "AUDIT_UNAVAILABLE":
                self.record_prediction_rejection("predict_daily", error.code)
            raise
        return result

    def predict_batch(self, payload: Mapping):
        try:
            if (not isinstance(payload, Mapping) or set(payload) != {"requests"}
                    or not isinstance(payload["requests"], (tuple, list)) or not 1 <= len(payload["requests"]) <= 10):
                raise ContractError("INVALID_BATCH_REQUEST", "A bounded explicit Daily request list is required.")
            # Validate the complete batch before generating IDs/history side effects.
            commands = tuple(_command(value) for value in payload["requests"])
            results = tuple(self._blocked_result(command) for command in commands)
            self._record(results, commands, "predict_batch")
        except ContractError as error:
            if error.code != "AUDIT_UNAVAILABLE":
                self.record_prediction_rejection("predict_batch", error.code)
            raise
        return {"items": list(results), "total": len(results), "status": "blocked", "runtime_gate": "BLOCKED",
                "evidence_class": "metadata_only", "real_readiness_eligible": False}

    def prediction_history(self, *, limit=50, offset=0):
        _pagination(limit, offset)
        with self._lock:
            items = deepcopy(tuple(reversed(self._history.values())))
        return _page(items, limit, offset, "metadata_only")

    def prediction_metadata(self, prediction_id: str):
        if not isinstance(prediction_id, str) or fullmatch(r"pred_[0-9a-f]{32}", prediction_id) is None:
            raise ContractError("INVALID_REQUEST", "An opaque prediction request identifier is required.")
        with self._lock:
            result = self._history.get(prediction_id)
            if result is None:
                raise ContractError("PREDICTION_NOT_FOUND", "No retained request metadata matches this identifier.")
            return deepcopy(result)

    async def invoke(self, operation: str, arguments: Mapping | None = None):
        """Async adapter facade over fixed, bounded in-memory use cases.

        No tasks, threads or transports are created by these operations. Adapter
        deadlines also cover injected async test services; future external work
        must retain cancellation semantics rather than hiding uncancellable I/O.
        """
        if not isinstance(operation, str) or operation not in _OPERATIONS:
            raise ContractError("INVALID_REQUEST", "The application operation is not exposed.")
        arguments = {} if arguments is None else arguments
        if not isinstance(arguments, Mapping) or any(not isinstance(key, str) for key in arguments):
            raise ContractError("INVALID_REQUEST", "Operation arguments must be a string-keyed mapping.")
        method = getattr(self, operation)
        if operation in {"predict_daily", "predict_batch"}:
            return method(arguments)
        detail_field = {"prediction_metadata": "prediction_id", "stock_metadata": "ticker",
                        "model_metadata": "registration_id"}.get(operation)
        allowed = ({"limit", "offset"} if operation in {"model_registry", "evaluation_reports", "prediction_history"}
                   else {detail_field} if detail_field else set())
        if not set(arguments).issubset(allowed) or detail_field and detail_field not in arguments:
            raise ContractError("INVALID_REQUEST", "Unexpected or missing operation arguments.")
        return method(**arguments)


def create_application_services() -> ApplicationServices:
    """Explicit configuration-only startup; never read credentials or data."""
    return ApplicationServices(load_config(Path(__file__).parents[3] / "configs"))


__all__ = ["ApplicationServices", "create_application_services", "parse_prediction_as_of"]
