"""Bounded application-service tool dispatch, independent of the MCP transport.

This is the actual tool boundary, not an MCP protocol implementation. The real
SDK adapter is in server.py. No handler reaches providers, models, registry
storage or paths: every operation awaits the shared ApplicationServices port.
Permission labels describe these fixed operations. A trusted embedding host
may inject a local authorization predicate; no authentication or role system
is invented here. Production prediction remains gate-blocked.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import logging
from math import isfinite
from re import fullmatch
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Literal, TypedDict
from uuid import uuid4

from asm_ml.application.errors import public_error
from asm_ml.application.services import parse_prediction_as_of
from asm_ml.core.errors import ContractError

if TYPE_CHECKING:
    from asm_ml.application import ApplicationServices


class ToolError(TypedDict):
    code: str
    message: str


class ToolResult(TypedDict):
    status: Literal["success", "blocked", "error"]
    data: dict[str, object] | None
    error: ToolError | None
    request_id: str


_ERROR_MESSAGES = {
    "UNKNOWN_TOOL": "The requested tool is not available.",
    "INVALID_TOOL_ARGUMENTS": "Tool arguments do not match the bounded input contract.",
    "TOOL_INPUT_TOO_LARGE": "Tool arguments exceed the configured size limit.",
    "TOOL_OUTPUT_TOO_LARGE": "The service result exceeds the configured tool output limit.",
    "TOOL_TIMEOUT": "The application service exceeded the tool execution deadline.",
    "TOOL_BUSY": "The tool execution capacity is currently in use.",
    "TOOL_PERMISSION_DENIED": "The requested tool operation is not authorized.",
    "INTERNAL_ERROR": "The requested operation could not be completed.",
}
_PAGINATED = frozenset(("model_registry", "evaluation_reports", "prediction_history"))
_NO_ARGUMENTS = frozenset(("project_status", "data_readiness", "universe", "provider_status"))
_LINEAGE_REFS = frozenset(("dataset_ref", "snapshot_ref", "lineage_ref"))
_DAILY_FIELDS = frozenset(("ticker", "model_id", "model_version", "run_id", "prediction_as_of", "horizon")) | _LINEAGE_REFS
_DAILY_REQUIRED = _DAILY_FIELDS - {"horizon"} - _LINEAGE_REFS
_PREDICTION_OUTPUT_FIELDS = frozenset({
    "prediction_id", "ticker", "horizon", "prediction_as_of", "model_id", "model_version", "run_id",
    "status", "runtime_gate", "prediction", "probability_up", "feature_version", "input_snapshot_id",
    "error", "record_kind", "evidence_class", "real_readiness_eligible",
    "lineage_verification", "executed_lineage_ref",
    "request_recorded_at", "prediction_generated_at", "audit_id", "request_digest", "inference_governance",
}) | _LINEAGE_REFS
_BATCH_OUTPUT_FIELDS = frozenset({"items", "total", "status", "runtime_gate", "error",
                                  "evidence_class", "real_readiness_eligible"})
_LOGGER = logging.getLogger(__name__)


def _permission(name):
    return "REQUEST_BLOCKED_PREDICTION" if name in ("predict_daily", "predict_batch") else "READ_METADATA"


def _daily_schema():
    return {"type": "object", "additionalProperties": False,
            "required": sorted(_DAILY_REQUIRED),
            "properties": {
                "ticker": {"type": "string", "pattern": "^[A-Z][A-Z0-9]{0,19}$", "maxLength": 20},
                "model_id": {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_-]{0,63}$", "maxLength": 64},
                "model_version": {"type": "string", "pattern": "^[0-9]{1,4}\\.[0-9]{1,4}\\.[0-9]{1,4}$", "maxLength": 14},
                "run_id": {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$", "maxLength": 128},
                "prediction_as_of": {"type": "string", "format": "date-time", "maxLength": 64},
                "horizon": {"type": "string", "enum": ["1d"], "default": "1d"},
                **{name: {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$", "maxLength": 128}
                   for name in _LINEAGE_REFS},
            }}


_OUTPUT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["status", "data", "error", "request_id"],
    "properties": {
        "status": {"type": "string", "enum": ["success", "blocked", "error"]},
        "data": {"type": ["object", "null"]},
        "error": {"anyOf": [{"type": "null"}, {"type": "object", "additionalProperties": False,
                   "required": ["code", "message"],
                   "properties": {"code": {"type": "string"}, "message": {"type": "string"}}}]},
        "request_id": {"type": "string", "maxLength": 64},
    },
}
_DESCRIPTIONS = {
    "project_status": "Read the current project phase and immutable runtime governance status.",
    "data_readiness": "Read data acceptance status without opening or scanning datasets.",
    "universe": "List approved Daily stock targets and market context instruments.",
    "stock_metadata": "Read one approved Daily stock's configuration metadata without market data access.",
    "provider_status": "Read configured provider permission and selection metadata.",
    "model_registry": "List bounded candidate model metadata without loading or approving models.",
    "model_metadata": "Read one registered candidate's metadata without loading an artifact.",
    "evaluation_reports": "List bounded synthetic evaluation summaries without running evaluation.",
    "predict_daily": "Request a validated Daily prediction through the shared blocked runtime gate.",
    "predict_batch": "Request up to ten Daily predictions through the same shared blocked runtime gate.",
    "prediction_history": "Read a bounded page of in-memory prediction request metadata.",
    "prediction_metadata": "Read metadata for one known opaque prediction identifier.",
}


def tool_specifications() -> tuple[dict[str, object], ...]:
    """Return detached tool discovery schemas; no service or storage is queried."""
    specs = []
    for name, description in _DESCRIPTIONS.items():
        schema = {"type": "object", "properties": {}, "additionalProperties": False}
        if name in _PAGINATED:
            schema["properties"] = {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 50},
                "offset": {"type": "integer", "minimum": 0, "maximum": 10000, "default": 0},
            }
        elif name in ("prediction_metadata", "model_metadata"):
            field = "prediction_id" if name == "prediction_metadata" else "registration_id"
            schema["required"] = [field]
            schema["properties"] = {field: {"type": "string", "maxLength": 128,
                                       "pattern": "^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$"}}
        elif name == "stock_metadata":
            schema["required"] = ["ticker"]
            schema["properties"] = {"ticker": {"type": "string", "maxLength": 16,
                                       "pattern": "^[A-Z][A-Z0-9]{0,15}$"}}
        elif name == "predict_daily":
            schema = _daily_schema()
        elif name == "predict_batch":
            schema["required"] = ["requests"]
            schema["properties"] = {"requests": {"type": "array", "minItems": 1, "maxItems": 10,
                                                        "items": _daily_schema()}}
        specs.append({"name": name, "description": description, "input_schema": schema,
                      "output_schema": _OUTPUT_SCHEMA, "read_only": name not in ("predict_daily", "predict_batch"),
                      "permission": _permission(name)})
    return tuple(json.loads(json.dumps(spec)) for spec in specs)


@dataclass(frozen=True, slots=True)
class MCPPolicy:
    timeout_seconds: float = 3.0
    max_input_bytes: int = 16384
    max_output_bytes: int = 131072
    max_concurrent_calls: int = 8

    def __post_init__(self):
        try:
            timeout = float(self.timeout_seconds) if type(self.timeout_seconds) in (int, float) else None
        except (TypeError, ValueError, OverflowError):
            timeout = None
        if timeout is None or not isfinite(timeout) or not 0 < timeout <= 30:
            raise ContractError("INVALID_MCP_POLICY", "Tool deadlines must be finite positive durations of at most 30 seconds.")
        for name, low, high in (("max_input_bytes", 1024, 65536), ("max_output_bytes", 1024, 262144),
                                ("max_concurrent_calls", 1, 32)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ContractError("INVALID_MCP_POLICY", "Tool resource settings must be bounded plain integers.", field=name)
        object.__setattr__(self, "timeout_seconds", timeout)


@dataclass(frozen=True, slots=True)
class MCPAuditEvent:
    request_id: str
    tool_name: str
    outcome: str
    error_code: str | None
    elapsed_ms: float


def _daily_arguments(arguments):
    if not isinstance(arguments, Mapping) or set(arguments) - _DAILY_FIELDS or not _DAILY_REQUIRED.issubset(arguments):
        raise ContractError("INVALID_TOOL_ARGUMENTS", _ERROR_MESSAGES["INVALID_TOOL_ARGUMENTS"])
    patterns = {"ticker": r"[A-Z][A-Z0-9]{0,19}", "model_id": r"[A-Za-z][A-Za-z0-9_-]{0,63}",
                "model_version": r"[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}",
                "run_id": r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}"}
    patterns.update({name: r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}" for name in _LINEAGE_REFS if name in arguments})
    if any(not isinstance(arguments[name], str) or fullmatch(pattern, arguments[name]) is None
           for name, pattern in patterns.items()):
        raise ContractError("INVALID_TOOL_ARGUMENTS", _ERROR_MESSAGES["INVALID_TOOL_ARGUMENTS"])
    stamp = arguments["prediction_as_of"]
    try:
        parse_prediction_as_of(stamp)
    except ContractError:
        raise ContractError("INVALID_TOOL_ARGUMENTS", _ERROR_MESSAGES["INVALID_TOOL_ARGUMENTS"]) from None
    if arguments.get("horizon", "1d") != "1d":
        raise ContractError("INVALID_TOOL_ARGUMENTS", _ERROR_MESSAGES["INVALID_TOOL_ARGUMENTS"])
    return {**arguments, "horizon": "1d"}


def _arguments(name, arguments):
    if not isinstance(arguments, Mapping) or any(type(key) is not str for key in arguments):
        raise ContractError("INVALID_TOOL_ARGUMENTS", _ERROR_MESSAGES["INVALID_TOOL_ARGUMENTS"])
    if name in _NO_ARGUMENTS:
        if arguments:
            raise ContractError("INVALID_TOOL_ARGUMENTS", _ERROR_MESSAGES["INVALID_TOOL_ARGUMENTS"])
        return {}
    if name in _PAGINATED:
        if set(arguments) - {"limit", "offset"}:
            raise ContractError("INVALID_TOOL_ARGUMENTS", _ERROR_MESSAGES["INVALID_TOOL_ARGUMENTS"])
        limit, offset = arguments.get("limit", 50), arguments.get("offset", 0)
        if type(limit) is not int or not 1 <= limit <= 100 or type(offset) is not int or not 0 <= offset <= 10000:
            raise ContractError("INVALID_TOOL_ARGUMENTS", _ERROR_MESSAGES["INVALID_TOOL_ARGUMENTS"])
        return {"limit": limit, "offset": offset}
    if name in ("prediction_metadata", "model_metadata"):
        field = "prediction_id" if name == "prediction_metadata" else "registration_id"
        value = arguments.get(field)
        if set(arguments) != {field} or not isinstance(value, str) or fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value) is None:
            raise ContractError("INVALID_TOOL_ARGUMENTS", _ERROR_MESSAGES["INVALID_TOOL_ARGUMENTS"])
        return {field: value}
    if name == "stock_metadata":
        value = arguments.get("ticker")
        if set(arguments) != {"ticker"} or not isinstance(value, str) or fullmatch(r"[A-Z][A-Z0-9]{0,15}", value) is None:
            raise ContractError("INVALID_TOOL_ARGUMENTS", _ERROR_MESSAGES["INVALID_TOOL_ARGUMENTS"])
        return {"ticker": value}
    if name == "predict_daily":
        return _daily_arguments(arguments)
    values = arguments.get("requests")
    if set(arguments) != {"requests"} or not isinstance(values, list) or not 1 <= len(values) <= 10:
        raise ContractError("INVALID_TOOL_ARGUMENTS", _ERROR_MESSAGES["INVALID_TOOL_ARGUMENTS"])
    return {"requests": [_daily_arguments(value) for value in values]}


def _json_size(value, limit=None):
    """Validate a bounded JSON tree before serialization; reject opaque objects."""
    remaining, lower_bound = [10000], [0]

    class SizeLimitExceeded(ValueError):
        pass

    def visit(item, depth):
        remaining[0] -= 1
        if depth > 10 or remaining[0] < 0:
            raise ValueError("JSON tree exceeds resource limits")
        if type(item) is str:
            lower_bound[0] += len(item)
            if limit is not None and lower_bound[0] > limit:
                raise SizeLimitExceeded
            return
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float:
            if not isfinite(item):
                raise ValueError("Nonfinite JSON number")
            return
        if type(item) is dict and len(item) <= 1000 and all(type(key) is str for key in item):
            for key, value in item.items():
                visit(key, depth + 1)
                visit(value, depth + 1)
            return
        if type(item) is list and len(item) <= 1000:
            for value in item:
                visit(value, depth + 1)
            return
        raise ValueError("Unsupported JSON value")

    try:
        visit(value, 0)
    except SizeLimitExceeded:
        return limit + 1
    return len(json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(",", ":")).encode("ascii"))


def _require_blocked_prediction(data):
    """Fail closed on a service attempting to return a usable forecast."""
    if (type(data) is not dict or set(data) - _PREDICTION_OUTPUT_FIELDS
            or not {"status", "runtime_gate", "prediction", "probability_up"}.issubset(data)
            or data["status"] != "blocked" or data["runtime_gate"] != "BLOCKED"
            or data["prediction"] is not None or data["probability_up"] is not None
            or data.get("real_readiness_eligible", False) is not False):
        raise ContractError("GOVERNANCE_CONFIGURATION_MISMATCH", "The service response violated the blocked prediction boundary.")
    if (any(name in data for name in _LINEAGE_REFS)
            and (data.get("lineage_verification") != "UNVERIFIED" or data.get("executed_lineage_ref") is not None)):
        raise ContractError("GOVERNANCE_CONFIGURATION_MISMATCH", "Requested lineage cannot be claimed as executed or verified.")
    governance = data.get("inference_governance")
    if (data.get("prediction_generated_at") is not None or governance is not None and (
            type(governance) is not dict or governance.get("production_eligible") is not False
            or governance.get("runtime_gate") != "BLOCKED"
            or "RUNTIME_GATE_BLOCKED" not in governance.get("reason_codes", ()))):
        raise ContractError("GOVERNANCE_CONFIGURATION_MISMATCH", "Inference governance cannot claim an executed production forecast.")
    if "error" in data:
        error = data["error"]
        code = error.get("code") if type(error) is dict else "RUNTIME_GATE_BLOCKED"
        data["error"] = public_error(ContractError(code, ""))["error"]


def _require_blocked_batch(data, requested_count):
    if (set(data) - _BATCH_OUTPUT_FIELDS or data.get("status") != "blocked"
            or data.get("runtime_gate") != "BLOCKED"
            or data.get("real_readiness_eligible", False) is not False
            or type(data.get("items")) is not list or not 1 <= len(data["items"]) <= 10
            or type(data.get("total")) is not int or data["total"] != len(data["items"])
            or data["total"] != requested_count):
        raise ContractError("GOVERNANCE_CONFIGURATION_MISMATCH", "The service response violated the blocked batch boundary.")
    for item in data["items"]:
        _require_blocked_prediction(item)


class MCPToolDispatcher:
    """One bounded async facade over shared application use cases.

    Cancellation propagates to the awaited service and is audited. Services
    must honor cooperative cancellation and avoid blocking I/O; this boundary
    cannot interrupt synchronous CPU code that does not yield to its loop.
    The supplied ApplicationServices implementation only operates in memory.
    """

    def __init__(self, services: ApplicationServices, *, policy: MCPPolicy | None = None,
                 audit_sink: Callable[[MCPAuditEvent], None] | None = None,
                 authorize: Callable[[str, str], bool] | None = None):
        if not callable(getattr(services, "invoke", None)):
            raise ContractError("INVALID_MCP_SERVICES", "Shared application services with an async invoke port are required.")
        self._services = services
        self._policy = MCPPolicy() if policy is None else policy
        if not isinstance(self._policy, MCPPolicy) or audit_sink is not None and not callable(audit_sink):
            raise ContractError("INVALID_MCP_POLICY", "An explicit typed resource policy and callable audit sink are required.")
        if authorize is not None and not callable(authorize):
            raise ContractError("INVALID_MCP_POLICY", "Tool authorization must be an explicit callable predicate.")
        # This predicate belongs to the trusted embedding host, runs locally,
        # and must be nonblocking. No identity or permission comes from args.
        # With no predicate, the fixed metadata/blocked-prediction surface is
        # retained for an already trusted in-process caller.
        self._authorize = authorize
        self._audit_sink, self._active, self._lock = audit_sink, 0, Lock()

    @property
    def specifications(self):
        return tool_specifications()

    def _audit(self, event):
        # These fields are all generated IDs, allowlisted names or fixed codes.
        _LOGGER.info("mcp_tool_invocation", extra={"request_id": event.request_id, "tool_name": event.tool_name,
                     "outcome": event.outcome, "error_code": event.error_code, "elapsed_ms": event.elapsed_ms})
        if self._audit_sink is not None:
            try:
                self._audit_sink(event)
            except Exception:
                _LOGGER.warning("mcp_audit_sink_failed")

    async def call(self, tool_name: str, arguments: Mapping[str, object] | None = None) -> ToolResult:
        request_id, started = uuid4().hex, monotonic()
        known = isinstance(tool_name, str) and tool_name in _DESCRIPTIONS
        audit_name = tool_name if known else "UNKNOWN_TOOL"
        outcome, error_code, admitted = "error", None, False

        def failure(code):
            return {"status": "error", "data": None,
                    "error": {"code": code, "message": _ERROR_MESSAGES[code]}, "request_id": request_id}

        try:
            if not known:
                error_code = "UNKNOWN_TOOL"
                return failure(error_code)
            raw = {} if arguments is None else arguments
            try:
                # Copy only after rejecting unsupported trees and excessive size.
                if _json_size(raw, self._policy.max_input_bytes) > self._policy.max_input_bytes:
                    error_code = "TOOL_INPUT_TOO_LARGE"
                    return failure(error_code)
                validated = _arguments(tool_name, raw)
            except (ContractError, TypeError, ValueError, OverflowError, RecursionError):
                error_code = "INVALID_TOOL_ARGUMENTS"
                return failure(error_code)
            if self._authorize is not None:
                try:
                    authorized = self._authorize(tool_name, _permission(tool_name)) is True
                except Exception:
                    authorized = False
                if not authorized:
                    error_code, outcome = "TOOL_PERMISSION_DENIED", "denied"
                    return failure(error_code)
            with self._lock:
                if self._active >= self._policy.max_concurrent_calls:
                    error_code, outcome = "TOOL_BUSY", "busy"
                    return failure(error_code)
                self._active += 1
                admitted = True
            try:
                data = await asyncio.wait_for(self._services.invoke(tool_name, validated), timeout=self._policy.timeout_seconds)
            except TimeoutError:
                error_code, outcome = "TOOL_TIMEOUT", "timeout"
                return failure(error_code)
            if type(data) is not dict:
                error_code = "INTERNAL_ERROR"
                return failure(error_code)
            try:
                # A detached copy prevents a shared mutable service projection
                # from changing the returned data after the byte-limit check.
                if _json_size(data, self._policy.max_output_bytes) > self._policy.max_output_bytes:
                    error_code = "TOOL_OUTPUT_TOO_LARGE"
                    return failure(error_code)
                data = json.loads(json.dumps(data, allow_nan=False))
            except (TypeError, ValueError, OverflowError, RecursionError):
                error_code = "INTERNAL_ERROR"
                return failure(error_code)
            blocked = tool_name in ("predict_daily", "predict_batch")
            if tool_name == "predict_daily":
                _require_blocked_prediction(data)
            elif tool_name == "predict_batch":
                _require_blocked_batch(data, len(validated["requests"]))
            outcome = "blocked" if blocked else "success"
            error = data.get("error") if blocked else None
            if blocked:
                # Shared services return this safe application error. Re-map
                # the code instead of trusting a service's arbitrary message.
                code = error.get("code") if type(error) is dict else "RUNTIME_GATE_BLOCKED"
                safe = public_error(ContractError(code, ""))
                error = safe["error"]
                data["error"] = error
                error_code = error["code"]
            result = {"status": outcome, "data": data, "error": error, "request_id": request_id}
            if _json_size(result, self._policy.max_output_bytes) > self._policy.max_output_bytes:
                outcome, error_code = "error", "TOOL_OUTPUT_TOO_LARGE"
                return failure(error_code)
            return result
        except asyncio.CancelledError:
            outcome, error_code = "cancelled", "TOOL_CANCELLED"
            raise
        except Exception as exc:
            safe = public_error(exc)
            outcome, error_code = "error", safe["error"]["code"]
            return {"status": "error", "data": None, "error": safe["error"], "request_id": request_id}
        finally:
            if admitted:
                with self._lock:
                    self._active -= 1
            self._audit(MCPAuditEvent(request_id, audit_name, outcome, error_code,
                                       round((monotonic() - started) * 1000, 3)))


__all__ = ["MCPAuditEvent", "MCPPolicy", "MCPToolDispatcher", "ToolError", "ToolResult", "tool_specifications"]
