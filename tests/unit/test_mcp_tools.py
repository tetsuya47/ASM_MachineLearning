"""Actual stdlib tool dispatch on in-memory services, without SDK substitutes."""

import asyncio
from dataclasses import FrozenInstanceError
import json
from importlib.util import find_spec

import pytest

from asm_ml.core.errors import ContractError
from asm_ml.application.errors import public_error
from asm_ml.mcp.tools import MCPPolicy, MCPToolDispatcher, tool_specifications
from interface_test_helpers import run_async


def blocked_result(**changes):
    result = {"status": "blocked", "runtime_gate": "BLOCKED", "prediction": None, "probability_up": None,
              "error": public_error(ContractError("RUNTIME_GATE_BLOCKED", ""))["error"]}
    result.update(changes)
    return result


class ServiceDouble:
    def __init__(self, result=None, error=None):
        self.default_result = result is None
        self.result = {"data_readiness": "NOT_READY"} if result is None else result
        self.error, self.calls = error, []

    async def invoke(self, operation, arguments=None):
        self.calls.append((operation, arguments))
        if self.error is not None:
            raise self.error
        if self.default_result and operation == "predict_daily":
            self.result = blocked_result()
        elif self.default_result and operation == "predict_batch":
            self.result = {"status": "blocked", "runtime_gate": "BLOCKED",
                           "items": [blocked_result() for _ in arguments["requests"]],
                           "total": len(arguments["requests"]), "error": blocked_result()["error"]}
        return self.result


def daily_payload(**changes):
    values = dict(ticker="VIC", model_id="asm_daily_logistic_regression", model_version="1.0.0",
                  run_id="synthetic-mcp", prediction_as_of="2026-12-03T09:30:00+07:00", horizon="1d")
    values.update(changes)
    return values


@pytest.mark.parametrize("name,args,expected", [
    ("project_status", {}, {}), ("data_readiness", {}, {}), ("universe", {}, {}), ("provider_status", {}, {}),
    ("model_registry", {}, {"limit": 50, "offset": 0}),
    ("evaluation_reports", {"limit": 2, "offset": 3}, {"limit": 2, "offset": 3}),
    ("prediction_history", {"limit": 100, "offset": 10000}, {"limit": 100, "offset": 10000}),
    ("prediction_metadata", {"prediction_id": "pred_opaque_123"}, {"prediction_id": "pred_opaque_123"}),
    ("stock_metadata", {"ticker": "VIC"}, {"ticker": "VIC"}),
    ("model_metadata", {"registration_id": "synthetic_model_1"}, {"registration_id": "synthetic_model_1"}),
    ("predict_daily", daily_payload(), daily_payload()),
    ("predict_batch", {"requests": [daily_payload()]}, {"requests": [daily_payload()]}),
])
def test_each_tool_calls_only_the_matching_shared_service_operation(name, args, expected):
    service, audit = ServiceDouble(), []
    response = run_async(MCPToolDispatcher(service, audit_sink=audit.append).call(name, args))
    expected_status = "blocked" if name in {"predict_daily", "predict_batch"} else "success"
    assert response["status"] == expected_status
    assert response["data"] == service.result
    assert response["error"] == (blocked_result()["error"] if expected_status == "blocked" else None)
    assert service.calls == [(name, expected)]
    assert len(response["request_id"]) == 32
    assert len(audit) == 1 and audit[0].request_id == response["request_id"]
    assert audit[0].tool_name == name and audit[0].outcome == expected_status
    assert not hasattr(audit[0], "arguments")


@pytest.mark.parametrize("name,args", [
    ("project_status", {"path": "private.json"}),
    ("data_readiness", {"include_raw": True}),
    ("model_registry", {"limit": True}), ("model_registry", {"limit": 0}),
    ("model_registry", {"limit": 101}), ("model_registry", {"offset": -1}),
    ("evaluation_reports", {"offset": 10001}),
    ("prediction_metadata", {"prediction_id": "../private.json"}),
    ("prediction_metadata", {"prediction_id": "x", "model_path": "untrusted.pkl"}),
    ("stock_metadata", {"ticker": "VIC", "source_path": "private.csv"}),
    ("stock_metadata", {"ticker": "vic"}),
    ("stock_metadata", {"ticker": "A" * 17}),
    ("stock_metadata", {}),
    ("model_metadata", {"registration_id": "../private.pkl"}),
    ("model_metadata", {"registration_id": True}),
    ("model_metadata", {"registration_id": "A" * 129}),
    ("model_metadata", {"registration_id": "synthetic", "model_path": "private.pkl"}),
    ("predict_daily", daily_payload(ticker="VIC;command")),
    ("predict_daily", daily_payload(model_id="../model.pkl")),
    ("predict_daily", daily_payload(prediction_as_of="2026-12-03T09:30:00")),
    ("predict_daily", daily_payload(prediction_as_of=None)),
    ("predict_daily", daily_payload(horizon="5m")),
    ("predict_daily", {**daily_payload(), "shell": "command"}),
    ("predict_batch", {"requests": []}), ("predict_batch", {"requests": [daily_payload()] * 11}),
    ("predict_batch", {"requests": [daily_payload(), {"ticker": "VIC"}]}),
])
def test_unknown_or_unsafe_arguments_are_rejected_before_any_service_call(name, args):
    service, audit = ServiceDouble(), []
    response = run_async(MCPToolDispatcher(service, audit_sink=audit.append).call(name, args))
    assert response["error"]["code"] == "INVALID_TOOL_ARGUMENTS"
    assert response["data"] is None and response["status"] == "error"
    assert service.calls == []
    assert audit[0].error_code == "INVALID_TOOL_ARGUMENTS"


@pytest.mark.parametrize("name", ["shell", "train_model", "read_file", "approve_model", "unknown\nsecret"])
def test_only_fixed_tools_are_available_and_audit_does_not_echo_unknown_input(name):
    service, audit = ServiceDouble(), []
    result = run_async(MCPToolDispatcher(service, audit_sink=audit.append).call(name, {}))
    assert result["error"]["code"] == "UNKNOWN_TOOL"
    assert service.calls == []
    assert audit[0].tool_name == "UNKNOWN_TOOL"
    assert name not in json.dumps(result)


def test_blocked_inference_preserves_domain_status_and_safe_error_without_probability_fallback():
    service = ServiceDouble({"status": "blocked", "runtime_gate": "BLOCKED", "prediction": None,
                             "probability_up": None, "error": {"code": "RUNTIME_GATE_BLOCKED", "message": "discarded raw detail"}})
    audit = []
    response = run_async(MCPToolDispatcher(service, audit_sink=audit.append).call("predict_daily", daily_payload()))
    assert response["status"] == "blocked" and response["data"]["status"] == "blocked"
    assert response["error"]["code"] == "RUNTIME_GATE_BLOCKED"
    assert response["data"]["error"] == response["error"]
    assert response["data"]["prediction"] is None and response["data"]["probability_up"] is None
    assert "discarded raw detail" not in json.dumps(response)
    assert audit[0].outcome == "blocked"


@pytest.mark.parametrize("error", [RuntimeError("private internal path or credential detail"),
                                 ContractError("UNREVIEWED_CODE", "private internal detail")])
def test_service_errors_are_mapped_without_returning_exception_text(error):
    service, audit = ServiceDouble(error=error), []
    response = run_async(MCPToolDispatcher(service, audit_sink=audit.append).call("project_status"))
    assert response["status"] == "error" and response["data"] is None
    assert response["error"]["code"] == "INTERNAL_ERROR"
    assert "private" not in json.dumps(response)
    assert audit[0].error_code == "INTERNAL_ERROR"


def test_input_and_output_byte_limits_precede_public_result_exposure():
    service = ServiceDouble({"oversized": "x" * 4096})
    dispatcher = MCPToolDispatcher(service, policy=MCPPolicy(max_input_bytes=1024, max_output_bytes=1024))
    response = run_async(dispatcher.call("project_status", {"extra": "x" * 2048}))
    assert response["error"]["code"] == "TOOL_INPUT_TOO_LARGE" and service.calls == []
    response = run_async(dispatcher.call("project_status"))
    assert response["error"]["code"] == "TOOL_OUTPUT_TOO_LARGE"
    assert response["data"] is None and "oversized" not in json.dumps(response)


@pytest.mark.parametrize("result", [{"bad": float("nan")}, {"bad": object()}, ["untyped result"]])
def test_invalid_service_output_never_becomes_a_tool_success(result):
    response = run_async(MCPToolDispatcher(ServiceDouble(result)).call("project_status"))
    assert response["error"]["code"] == "INTERNAL_ERROR"


def test_response_is_detached_from_mutable_application_projection():
    service = ServiceDouble({"items": [{"status": "original"}]})
    response = run_async(MCPToolDispatcher(service).call("project_status"))
    service.result["items"][0]["status"] = "changed"
    assert response["data"]["items"][0]["status"] == "original"


def test_execution_timeout_cancels_the_awaited_service_and_records_safe_audit():
    class WaitingService:
        cancelled = False

        async def invoke(self, operation, arguments=None):
            try:
                await asyncio.sleep(60)
            finally:
                self.cancelled = True

    service, audit = WaitingService(), []
    result = run_async(MCPToolDispatcher(service, policy=MCPPolicy(timeout_seconds=0.005),
                                        audit_sink=audit.append).call("project_status"))
    assert result["error"]["code"] == "TOOL_TIMEOUT"
    assert service.cancelled is True
    assert audit[0].outcome == "timeout"


def test_client_cancellation_propagates_and_releases_execution_capacity():
    async def scenario():
        started = asyncio.Event()

        class WaitingService:
            cancelled = False

            async def invoke(self, operation, arguments=None):
                started.set()
                try:
                    await asyncio.sleep(60)
                finally:
                    self.cancelled = True

        service, audit = WaitingService(), []
        dispatcher = MCPToolDispatcher(service, policy=MCPPolicy(max_concurrent_calls=1), audit_sink=audit.append)
        task = asyncio.create_task(dispatcher.call("project_status"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert service.cancelled and audit[0].outcome == "cancelled"
        dispatcher._services = ServiceDouble()
        assert (await dispatcher.call("project_status"))["status"] == "success"

    run_async(scenario())


def test_concurrency_limit_rejects_excess_calls_without_extra_service_execution():
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()

        class WaitingService:
            calls = 0

            async def invoke(self, operation, arguments=None):
                self.calls += 1
                started.set()
                await release.wait()
                return {"status": "metadata"}

        service = WaitingService()
        dispatcher = MCPToolDispatcher(service, policy=MCPPolicy(max_concurrent_calls=1))
        first = asyncio.create_task(dispatcher.call("project_status"))
        await started.wait()
        excess = await dispatcher.call("data_readiness")
        assert excess["error"]["code"] == "TOOL_BUSY" and service.calls == 1
        release.set()
        assert (await first)["status"] == "success"

    run_async(scenario())


def test_audit_sink_failure_does_not_replace_a_valid_service_result():
    def failing_sink(event):
        raise RuntimeError("private audit sink details")

    response = run_async(MCPToolDispatcher(ServiceDouble(), audit_sink=failing_sink).call("project_status"))
    assert response["status"] == "success"


def test_tool_schemas_are_detached_bounded_and_document_permissions():
    definitions = tool_specifications()
    assert len(definitions) == 12
    assert len({spec["name"] for spec in definitions}) == 12
    for spec in definitions:
        assert spec["input_schema"]["additionalProperties"] is False
        assert spec["output_schema"]["additionalProperties"] is False
        assert spec["permission"] in {"READ_METADATA", "REQUEST_BLOCKED_PREDICTION"}
    definitions[0]["input_schema"]["properties"]["path"] = {}
    assert "path" not in tool_specifications()[0]["input_schema"]["properties"]


@pytest.mark.parametrize("changes", [{"timeout_seconds": True}, {"timeout_seconds": float("inf")},
    {"timeout_seconds": 0}, {"max_input_bytes": 1}, {"max_output_bytes": 262145}, {"max_concurrent_calls": True}])
def test_resource_policy_is_strictly_bounded(changes):
    with pytest.raises(ContractError) as error:
        MCPPolicy(**changes)
    assert error.value.code == "INVALID_MCP_POLICY"


def test_policy_and_audit_metadata_are_immutable():
    events = []
    policy = MCPPolicy()
    run_async(MCPToolDispatcher(ServiceDouble(), policy=policy, audit_sink=events.append).call("project_status"))
    with pytest.raises(FrozenInstanceError):
        policy.timeout_seconds = 30
    with pytest.raises(FrozenInstanceError):
        events[0].tool_name = "changed"


def test_explicit_factory_reports_actual_missing_sdk_without_constructing_a_fake_server():
    if find_spec("mcp") is not None:
        return  # Real installed SDK construction is checked in tests/framework.
    from asm_ml.mcp import create_mcp_server

    with pytest.raises(ContractError) as error:
        create_mcp_server(ServiceDouble())
    assert error.value.code == "DEPENDENCY_UNAVAILABLE"


@pytest.mark.parametrize("stamp", ["20261203T093000+0700", "2026-W49-4T09:30:00+07:00",
    "2026-12-03 09:30:00+07:00", "2026-12-03T09:30:00+07:00:30",
    "2026-12-03T09:30:00+07:99", "2026-12-03T09:61:00+07:00"])
def test_prediction_timestamp_matches_declared_rfc3339_schema(stamp):
    service = ServiceDouble()
    result = run_async(MCPToolDispatcher(service).call("predict_daily", daily_payload(prediction_as_of=stamp)))
    assert result["error"]["code"] == "INVALID_TOOL_ARGUMENTS"
    assert service.calls == []


@pytest.mark.parametrize("stamp", ["2026-12-03T02:30:00Z", "2026-12-03t02:30:00z",
                                  "2026-12-03T09:30:00.123456+07:00"])
def test_rfc3339_utc_offset_and_fraction_forms_reach_the_shared_service(stamp):
    service = ServiceDouble()
    result = run_async(MCPToolDispatcher(service).call("predict_daily", daily_payload(prediction_as_of=stamp)))
    assert result["status"] == "blocked"
    assert service.calls[0][1]["prediction_as_of"] == stamp


def test_host_authorization_can_allow_metadata_and_deny_prediction_before_history_changes():
    service, events, decisions = ServiceDouble(), [], []

    def authorize(name, permission):
        decisions.append((name, permission))
        return permission == "READ_METADATA"

    dispatcher = MCPToolDispatcher(service, authorize=authorize, audit_sink=events.append)
    assert run_async(dispatcher.call("project_status"))["status"] == "success"
    denied = run_async(dispatcher.call("predict_daily", daily_payload()))
    assert denied["error"]["code"] == "TOOL_PERMISSION_DENIED"
    assert denied["data"] is None and denied["status"] == "error"
    assert service.calls == [("project_status", {})]
    assert decisions == [("project_status", "READ_METADATA"), ("predict_daily", "REQUEST_BLOCKED_PREDICTION")]
    assert events[-1].outcome == "denied" and events[-1].request_id == denied["request_id"]


@pytest.mark.parametrize("decision", [False, None, 1, "allowed"])
def test_authorization_requires_explicit_true_and_never_coerces_truthy_values(decision):
    service = ServiceDouble()
    dispatcher = MCPToolDispatcher(service, authorize=lambda name, permission: decision)
    result = run_async(dispatcher.call("stock_metadata", {"ticker": "VIC"}))
    assert result["error"]["code"] == "TOOL_PERMISSION_DENIED"
    assert service.calls == []


def test_authorization_failure_is_safe_denial_and_does_not_reach_the_service():
    def fail_authorization(name, permission):
        raise RuntimeError("private credential detail")

    service, events = ServiceDouble(), []
    result = run_async(MCPToolDispatcher(service, authorize=fail_authorization,
                                        audit_sink=events.append).call("project_status"))
    assert result["error"]["code"] == "TOOL_PERMISSION_DENIED"
    assert "private" not in json.dumps(result) and service.calls == []
    assert events[0].error_code == "TOOL_PERMISSION_DENIED"


def test_unknown_or_invalid_requests_never_reach_the_authorization_predicate():
    decisions = []
    dispatcher = MCPToolDispatcher(ServiceDouble(), authorize=lambda *args: decisions.append(args))
    assert run_async(dispatcher.call("shell", {}))["error"]["code"] == "UNKNOWN_TOOL"
    assert run_async(dispatcher.call("project_status", {"path": "private"}))["error"]["code"] == "INVALID_TOOL_ARGUMENTS"
    assert decisions == []


def test_authorization_predicate_must_be_callable():
    with pytest.raises(ContractError) as error:
        MCPToolDispatcher(ServiceDouble(), authorize=True)
    assert error.value.code == "INVALID_MCP_POLICY"


@pytest.mark.parametrize("result", [
    blocked_result(status="success"), blocked_result(runtime_gate="READY"),
    blocked_result(prediction="UP"), blocked_result(probability_up=0.5),
    blocked_result(real_readiness_eligible=True), blocked_result(result={"direction": "UP"}),
    blocked_result(probability_down=0.8),
    {key: value for key, value in blocked_result().items() if key != "prediction"},
    {key: value for key, value in blocked_result().items() if key != "probability_up"},
    {"data_readiness": "NOT_READY"},
])
def test_prediction_output_cannot_silently_promote_or_fabricate_the_offline_gate(result):
    events = []
    response = run_async(MCPToolDispatcher(ServiceDouble(result), audit_sink=events.append)
                         .call("predict_daily", daily_payload()))
    assert response["status"] == "error" and response["data"] is None
    assert response["error"]["code"] == "GOVERNANCE_CONFIGURATION_MISMATCH"
    assert "probability_up" not in json.dumps(response)
    assert events[0].outcome == "error" and events[0].error_code == "GOVERNANCE_CONFIGURATION_MISMATCH"


@pytest.mark.parametrize("changes", [
    {"status": "success"}, {"runtime_gate": "READY"}, {"total": True}, {"total": 2},
    {"items": [], "total": 0}, {"items": [blocked_result()] * 11, "total": 11},
    {"items": [blocked_result(probability_up=0.5)]}, {"items": [blocked_result(status="success")]},
    {"items": [blocked_result(runtime_gate="READY")]}, {"items": [blocked_result(prediction="UP")]},
    {"items": [{"status": "blocked", "runtime_gate": "BLOCKED"}]},
    {"items": [None]}, {"items": None}, {"prediction": "UP"},
])
def test_batch_output_requires_every_requested_item_to_preserve_the_blocked_contract(changes):
    result = {"status": "blocked", "runtime_gate": "BLOCKED", "items": [blocked_result()], "total": 1}
    result.update(changes)
    events = []
    response = run_async(MCPToolDispatcher(ServiceDouble(result), audit_sink=events.append)
                         .call("predict_batch", {"requests": [daily_payload()]}))
    assert response["status"] == "error" and response["data"] is None
    assert response["error"]["code"] == "GOVERNANCE_CONFIGURATION_MISMATCH"
    assert events[0].outcome == "error"


def test_batch_count_must_match_the_complete_request_count():
    result = {"status": "blocked", "runtime_gate": "BLOCKED", "items": [blocked_result()], "total": 1}
    response = run_async(MCPToolDispatcher(ServiceDouble(result)).call("predict_batch", {
        "requests": [daily_payload(), daily_payload(ticker="HPG")]}))
    assert response["error"]["code"] == "GOVERNANCE_CONFIGURATION_MISMATCH"
    assert response["data"] is None


def test_batch_nested_errors_are_sanitized_before_exposure_without_mutating_the_service_result():
    raw = blocked_result(error={"code": "RUNTIME_GATE_BLOCKED", "message": "private provider detail"})
    result = {"status": "blocked", "runtime_gate": "BLOCKED", "items": [raw], "total": 1}
    response = run_async(MCPToolDispatcher(ServiceDouble(result)).call("predict_batch", {"requests": [daily_payload()]}))
    assert response["status"] == "blocked" and response["error"]["code"] == "RUNTIME_GATE_BLOCKED"
    assert response["data"]["items"][0]["error"] == response["error"]
    assert "private provider detail" not in json.dumps(response)
    assert raw["error"]["message"] == "private provider detail"
