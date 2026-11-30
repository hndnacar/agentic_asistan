"""Envanter ve İK MCP araçlarını `langchain-mcp-adapters` ile yükleyen modül."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from agents.config import AppConfig


@dataclass(frozen=True)
class MCPToolBundle:
    """Sunucu bazında ayrılmış LangChain MCP araç koleksiyonu."""

    envanter_tools: list[BaseTool]
    ik_tools: list[BaseTool]


def create_mcp_client(config: AppConfig, *, bearer_token: str) -> MultiServerMCPClient:
    """Envanter ve İK Streamable HTTP MCP sunucularına bağlı `MultiServerMCPClient` üretir."""
    headers = {"Authorization": f"Bearer {bearer_token}"}
    connections = {
        "envanter": {
            "transport": "streamable_http",
            "url": config.mcp.envanter_url,
            "headers": headers,
            "timeout": 180.0,
        },
        "ik": {
            "transport": "streamable_http",
            "url": config.mcp.ik_url,
            "headers": headers,
            "timeout": 180.0,
        },
    }
    return MultiServerMCPClient(
        connections=connections,  # type: ignore[arg-type]
        handle_tool_errors=False,
    )


async def load_mcp_tools(config: AppConfig, *, bearer_token: str) -> MCPToolBundle:
    """Envanter ve İK sunucularındaki MCP araçlarını LangChain `BaseTool` olarak yükler."""
    client = create_mcp_client(config, bearer_token=bearer_token)
    envanter_tools = await client.get_tools(server_name="envanter")
    ik_tools = await client.get_tools(server_name="ik")
    return MCPToolBundle(
        envanter_tools=envanter_tools,
        ik_tools=ik_tools,
    )
