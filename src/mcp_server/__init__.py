"""VeriSpeak MCP integration package.

The server is a dependency-free JSON-RPC 2.0 implementation over stdio; the
client is an asyncio wrapper used by the LangGraph agent.
"""

from src.mcp_server.client import MCPClient, MCPError, MCPToolError

__all__ = ["MCPClient", "MCPError", "MCPToolError"]
