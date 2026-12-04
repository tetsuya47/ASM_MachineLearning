"""Real MCP Python SDK 2.3 low-level server over the shared tool dispatcher.

The pinned public low-level API receives raw tool arguments so unknown fields
and coerced scalar types cannot evade the dispatcher's strict validation.
No SDK, configuration, credentials, environment file or transport is loaded at
module import. Creating the server does not start a transport; the explicit
stdio runner is used by the installed ``asm-ml-mcp`` command.
"""

from asm_ml.core.errors import ContractError
from .tools import MCPToolDispatcher


def create_mcp_server(services=None, *, policy=None, audit_sink=None, authorize=None):
    """Construct the actual optional SDK server; fail explicitly if unavailable.

    SDK v2 Settings are plain Pydantic models and do not perform the v1
    FastMCP automatic .env loading. The v2 constructor handler API is used
    directly; no local replacement server or framework shim is provided.
    """
    try:
        from mcp.server import Server, ServerRequestContext
        from mcp.types import (
            CallToolRequestParams, CallToolResult, ListToolsResult,
            PaginatedRequestParams, TextContent, Tool, ToolAnnotations,
        )
    except (ImportError, AttributeError):
        raise ContractError("DEPENDENCY_UNAVAILABLE", "The compatible optional MCP SDK 2.3 runtime is unavailable.") from None
    if services is None:
        from asm_ml.application import create_application_services

        services = create_application_services()
    dispatcher = MCPToolDispatcher(services, policy=policy, audit_sink=audit_sink, authorize=authorize)

    async def list_tools(context: ServerRequestContext, params: PaginatedRequestParams | None) -> ListToolsResult:
        # All fixed tools fit in one bounded discovery page. There are no
        # resources, prompts, administrative tools or arbitrary file tools.
        return ListToolsResult(tools=[Tool(
            name=spec["name"], description=spec["description"],
            input_schema=spec["input_schema"], output_schema=spec["output_schema"],
            annotations=ToolAnnotations(read_only_hint=spec["read_only"], destructive_hint=False,
                                        idempotent_hint=spec["read_only"], open_world_hint=False),
        ) for spec in dispatcher.specifications])

    async def call_tool(context: ServerRequestContext, params: CallToolRequestParams) -> CallToolResult:
        result = await dispatcher.call(params.name, params.arguments)
        # Structured output contains the complete bounded response. A short
        # constant text block avoids duplicating a large JSON payload.
        summary = {"success": "Application metadata returned.",
                   "blocked": "Daily production inference remains blocked.",
                   "error": "The tool request could not be completed."}[result["status"]]
        return CallToolResult(content=[TextContent(type="text", text=summary)],
                              structured_content=result, is_error=result["status"] != "success")

    return Server("ASM_MachineLearning", version="1.0.0",
                  instructions="Read bounded project metadata and request gate-blocked Daily inference through shared application services.",
                  on_list_tools=list_tools, on_call_tool=call_tool)


async def run_stdio_server(services=None, *, policy=None, audit_sink=None, authorize=None):
    """Serve the fixed MCP tools on the host-managed stdio transport.

    This is intended for a trusted local MCP host. It does not expose an HTTP
    listener, add authentication, or change the blocked prediction policy.
    """
    try:
        from mcp.server.stdio import stdio_server
    except (ImportError, AttributeError):
        raise ContractError("DEPENDENCY_UNAVAILABLE", "The compatible optional MCP SDK 2.3 runtime is unavailable.") from None
    server = create_mcp_server(services, policy=policy, audit_sink=audit_sink, authorize=authorize)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> None:
    """Run the stdio server from the installed ``asm-ml-mcp`` entry point."""
    try:
        import anyio
    except ImportError:
        raise ContractError("DEPENDENCY_UNAVAILABLE", "The compatible optional MCP SDK 2.3 runtime is unavailable.") from None
    anyio.run(run_stdio_server)


if __name__ == "__main__":
    main()


__all__ = ["create_mcp_server", "main", "run_stdio_server"]
