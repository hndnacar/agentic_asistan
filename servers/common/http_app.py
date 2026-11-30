"""FastMCP Streamable HTTP uygulamasını CORS desteğiyle sunan yardımcı modül."""

from __future__ import annotations

import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware


def build_http_app(mcp: FastMCP) -> Starlette:
    """FastMCP Streamable HTTP ASGI uygulamasını MCP Inspector uyumlu CORS ile sarar."""
    app = mcp.streamable_http_app()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "Accept",
            "Mcp-Session-Id",
            "MCP-Protocol-Version",
            "Last-Event-ID",
        ],
        expose_headers=["Mcp-Session-Id"],
    )
    return app


def run_http_server(mcp: FastMCP, *, host: str, port: int, log_level: str = "INFO") -> None:
    """FastMCP sunucusunu Uvicorn üzerinden Streamable HTTP olarak başlatır."""
    app = build_http_app(mcp)
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level=log_level.lower(),
    )
