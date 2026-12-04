"""Narrow MCP tools over shared application services; no SDK import on load."""

from .tools import MCPAuditEvent, MCPPolicy, MCPToolDispatcher, ToolError, ToolResult, tool_specifications


def create_mcp_server(services=None, *, policy=None, audit_sink=None, authorize=None):
    """Build the real optional SDK server explicitly, never at package import."""
    from .server import create_mcp_server as factory

    return factory(services, policy=policy, audit_sink=audit_sink, authorize=authorize)


__all__ = ["MCPAuditEvent", "MCPPolicy", "MCPToolDispatcher", "ToolError", "ToolResult",
           "create_mcp_server", "tool_specifications"]
