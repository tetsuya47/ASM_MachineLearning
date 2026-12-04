"""Actual optional MCP SDK checks and in-memory JSON-RPC roundtrips.

Absent SDK dependencies produce explicit skips. The SDK's own memory streams,
ClientSession and Server perform the protocol work; service doubles below only
control application outcomes. No stdio/HTTP transport, sockets, credentials or
protected paths are involved, and no isolation guard is replaced.

The memory-stream lifecycle follows the public v2 migration guide's Testing
utilities example and the pinned v2.3.0 mcp/shared/memory.py implementation.
Source preparation is not runtime evidence: these tests require execution with
the actual approved dependency environment before compatibility can be claimed.
"""

import asyncio
from contextlib import asynccontextmanager
from importlib.util import find_spec
import json

import pytest

from asm_ml.application import create_application_services
from asm_ml.mcp import MCPPolicy, create_mcp_server, tool_specifications
from asm_ml.mcp.server import run_stdio_server
from interface_test_helpers import run_async


pytestmark = pytest.mark.skipif(find_spec("mcp") is None,
    reason="Optional real MCP SDK 2.3 runtime is not installed; no framework shim is permitted.")


def test_factory_constructs_the_real_public_sdk_server_without_launching_a_transport():
    from mcp.server import Server

    server = create_mcp_server(create_application_services())
    assert isinstance(server, Server)
    initialization = server.create_initialization_options()
    assert initialization.server_name == "ASM_MachineLearning"
    assert initialization.server_version == "1.0.0"


def test_stdio_runner_uses_the_real_sdk_over_the_host_managed_streams(monkeypatch):
    async def scenario():
        import anyio
        import mcp.server.stdio
        from mcp.client.session import ClientSession
        from mcp.shared.memory import create_client_server_memory_streams

        async with create_client_server_memory_streams() as (client_streams, server_streams):
            @asynccontextmanager
            async def injected_stdio():
                yield server_streams

            monkeypatch.setattr(mcp.server.stdio, "stdio_server", injected_stdio)
            async with anyio.create_task_group() as group:
                group.start_soon(run_stdio_server, create_application_services())
                async with ClientSession(*client_streams, read_timeout_seconds=2.0) as session:
                    await session.initialize()
                    listing = await session.list_tools()
                    assert len(listing.tools) == 12
                    assert session.server_info.name == "ASM_MachineLearning"
                group.cancel_scope.cancel()

    run_async(scenario())


def test_real_server_capabilities_expose_tools_without_arbitrary_resource_or_prompt_handlers():
    server = create_mcp_server(create_application_services())
    capabilities = server.get_capabilities()
    assert capabilities.tools is not None
    assert capabilities.resources is None
    assert capabilities.prompts is None


@asynccontextmanager
async def sdk_session(server):
    """Use the SDK's real framed transport with bounded setup and shutdown."""
    import anyio
    from mcp.client.session import ClientSession
    from mcp.shared.memory import create_client_server_memory_streams

    # The existing timer-only loop is sufficient for these same-thread memory
    # streams. Any accidental socket/subprocess operation remains forbidden by
    # tests/conftest.py; there is no alternate event-loop or guard fallback.
    with anyio.fail_after(5):
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            async with anyio.create_task_group() as group:
                group.start_soon(server.run, *server_streams, server.create_initialization_options())
                try:
                    async with ClientSession(*client_streams, read_timeout_seconds=2.0) as session:
                        await session.initialize()
                        yield session
                finally:
                    group.cancel_scope.cancel()


def daily_request(**changes):
    request = {"ticker": "VIC", "model_id": "asm_daily_logistic_regression", "model_version": "1.0.0",
               "run_id": "synthetic-sdk", "prediction_as_of": "2026-12-03T09:30:00+07:00", "horizon": "1d"}
    request.update(changes)
    return request


class RecordingServices:
    """Application port double; the actual SDK still transports every request."""

    def __init__(self, result=None, error=None):
        self.result = {"evidence_class": "synthetic"} if result is None else result
        self.error, self.calls = error, []

    async def invoke(self, operation, arguments=None):
        self.calls.append((operation, arguments))
        if self.error is not None:
            raise self.error
        return self.result


def test_real_sdk_discovery_roundtrip_preserves_all_bounded_tool_contracts():
    async def scenario():
        async with sdk_session(create_mcp_server(create_application_services())) as session:
            listing = await session.list_tools()
            assert listing.next_cursor is None
            tools = {tool.name: tool for tool in listing.tools}
            expected = {spec["name"]: spec for spec in tool_specifications()}
            assert set(tools) == set(expected) and len(tools) == 12
            for name, tool in tools.items():
                assert tool.input_schema == expected[name]["input_schema"]
                assert tool.output_schema == expected[name]["output_schema"]
                assert tool.annotations.read_only_hint is expected[name]["read_only"]
                assert tool.annotations.destructive_hint is False
                assert tool.annotations.open_world_hint is False
            assert session.server_info.name == "ASM_MachineLearning"
            assert session.server_capabilities.tools is not None
            assert session.server_capabilities.resources is None

    run_async(scenario())


def test_real_sdk_calls_shared_metadata_and_retains_blocked_prediction_history():
    services, audit = create_application_services(), []

    async def scenario():
        async with sdk_session(create_mcp_server(services, audit_sink=audit.append)) as session:
            metadata = await session.call_tool("project_status", {})
            assert metadata.is_error is False
            assert metadata.structured_content["data"] == services.project_status()
            result = await session.call_tool("predict_daily", daily_request())
            assert result.is_error is True
            blocked = result.structured_content
            assert blocked["status"] == "blocked" and blocked["error"]["code"] == "RUNTIME_GATE_BLOCKED"
            assert blocked["data"]["prediction"] is None and blocked["data"]["probability_up"] is None
            details = await session.call_tool("prediction_metadata", {
                "prediction_id": blocked["data"]["prediction_id"]})
            assert details.is_error is False
            assert details.structured_content["data"] == blocked["data"]
            assert services.prediction_history()["total"] == 1
            assert len(audit) == 3 and audit[1].request_id == blocked["request_id"]
            assert audit[1].outcome == "blocked"
            assert all(not hasattr(event, "arguments") for event in audit)

    run_async(scenario())


@pytest.mark.parametrize("name,arguments", [
    ("project_status", {"path": "private-source.json"}),
    ("model_registry", {"limit": True}), ("model_registry", {"limit": "10"}),
    ("model_registry", {"offset": 1.0}),
    ("predict_daily", daily_request(model_path="private-model.pkl")),
    ("predict_daily", daily_request(prediction_as_of="2026-12-03T09:30:00")),
    ("predict_batch", {"requests": [daily_request(), {"ticker": "HPG"}]}),
])
def test_real_sdk_keeps_raw_arguments_strict_before_application_execution(name, arguments):
    services, audit = RecordingServices(), []

    async def scenario():
        async with sdk_session(create_mcp_server(services, audit_sink=audit.append)) as session:
            result = await session.call_tool(name, arguments)
            assert result.is_error is True
            response = result.structured_content
            assert response["error"]["code"] == "INVALID_TOOL_ARGUMENTS" and response["data"] is None
            assert services.calls == []
            assert len(audit) == 1 and audit[0].request_id == response["request_id"]
            assert audit[0].error_code == "INVALID_TOOL_ARGUMENTS"
            assert "private-" not in json.dumps(response)

    run_async(scenario())


def test_real_sdk_authorization_denial_is_audited_without_creating_history():
    services, audit, decisions = create_application_services(), [], []

    def authorize(name, permission):
        decisions.append((name, permission))
        return permission == "READ_METADATA"

    async def scenario():
        async with sdk_session(create_mcp_server(services, authorize=authorize, audit_sink=audit.append)) as session:
            denied = await session.call_tool("predict_daily", daily_request())
            assert denied.is_error is True
            assert denied.structured_content["error"]["code"] == "TOOL_PERMISSION_DENIED"
            assert audit[0].outcome == "denied"
            assert audit[0].request_id == denied.structured_content["request_id"]
            history = await session.call_tool("prediction_history", {})
            assert history.is_error is False and history.structured_content["data"]["total"] == 0
            assert decisions == [("predict_daily", "REQUEST_BLOCKED_PREDICTION"),
                                 ("prediction_history", "READ_METADATA")]

    run_async(scenario())


def test_real_sdk_input_and_output_limits_return_small_safe_protocol_results():
    services, audit = RecordingServices({"oversized": "private-value-" * 256}), []
    policy = MCPPolicy(max_input_bytes=1024, max_output_bytes=1024)

    async def scenario():
        async with sdk_session(create_mcp_server(services, policy=policy, audit_sink=audit.append)) as session:
            oversized_input = await session.call_tool("project_status", {"extra": "x" * 2048})
            assert oversized_input.is_error is True
            assert oversized_input.structured_content["error"]["code"] == "TOOL_INPUT_TOO_LARGE"
            assert services.calls == []
            oversized_output = await session.call_tool("project_status", {})
            response = oversized_output.structured_content
            assert oversized_output.is_error is True
            assert response["error"]["code"] == "TOOL_OUTPUT_TOO_LARGE" and response["data"] is None
            assert len(json.dumps(response).encode("utf-8")) <= 1024
            assert "private-value-" not in json.dumps(response)
            assert len(audit) == 2 and audit[-1].error_code == "TOOL_OUTPUT_TOO_LARGE"

    run_async(scenario())


def test_real_sdk_unexpected_service_error_never_exposes_exception_text():
    services = RecordingServices(error=RuntimeError("private-credential-or-internal-path"))

    async def scenario():
        async with sdk_session(create_mcp_server(services)) as session:
            result = await session.call_tool("project_status", {})
            assert result.is_error is True
            assert result.structured_content["error"]["code"] == "INTERNAL_ERROR"
            assert "private-" not in result.model_dump_json()

    run_async(scenario())


class WaitingServices:
    """A cooperative application operation controlled by coroutine events."""

    def __init__(self):
        self.started, self.cancelled = asyncio.Event(), asyncio.Event()
        self.block = True

    async def invoke(self, operation, arguments=None):
        if self.block:
            self.started.set()
            try:
                await asyncio.Event().wait()
            finally:
                self.cancelled.set()
        return {"evidence_class": "synthetic"}


def test_real_sdk_tool_deadline_cancels_application_work_and_preserves_session():
    async def scenario():
        services, audit = WaitingServices(), []
        server = create_mcp_server(services, policy=MCPPolicy(timeout_seconds=0.01), audit_sink=audit.append)
        async with sdk_session(server) as session:
            result = await session.call_tool("project_status", {})
            assert result.is_error is True and result.structured_content["error"]["code"] == "TOOL_TIMEOUT"
            assert services.cancelled.is_set() and audit[0].outcome == "timeout"
            services.block = False
            recovered = await session.call_tool("project_status", {})
            assert recovered.is_error is False and recovered.structured_content["status"] == "success"

    run_async(scenario())


def test_real_sdk_client_cancellation_reaches_dispatcher_and_releases_capacity():
    async def scenario():
        services, audit = WaitingServices(), []
        server = create_mcp_server(services, policy=MCPPolicy(max_concurrent_calls=1), audit_sink=audit.append)
        async with sdk_session(server) as session:
            call = asyncio.create_task(session.call_tool("project_status", {}))
            await asyncio.wait_for(services.started.wait(), timeout=1.0)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            await asyncio.wait_for(services.cancelled.wait(), timeout=1.0)
            assert audit[0].outcome == "cancelled" and audit[0].error_code == "TOOL_CANCELLED"
            services.block = False
            recovered = await session.call_tool("project_status", {})
            assert recovered.is_error is False and recovered.structured_content["status"] == "success"

    run_async(scenario())
