"""Testler için ortak fixture'lar ve MCP Streamable HTTP istemci yardımcıları."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult

from servers.common.auth import JWTSettings, create_access_token
from servers.common.http_app import build_http_app
from servers.envanter.server import create_envanter_server
from servers.ik.server import create_ik_server


@pytest.fixture()
def jwt_settings() -> JWTSettings:
    """Testler için izole ve sabit JWT yapılandırması."""
    return JWTSettings(
        secret_key="pytest-icin-guclu-test-gizli-anahtari-2026-32byte",
        algorithm="HS256",
        issuer="kurumsal-agentic-asistan-test",
        default_expire_minutes=60,
    )


@pytest.fixture()
def yetkili_token(jwt_settings: JWTSettings) -> str:
    """Yazma yetkisine sahip ('yetkili') geçerli JWT token."""
    return create_access_token(
        sub="yetkili.kullanici@ornek-kurum.local",
        rol="yetkili",
        settings=jwt_settings,
    )


@pytest.fixture()
def standart_token(jwt_settings: JWTSettings) -> str:
    """Yalnızca okuma yetkisine sahip ('standart') geçerli JWT token."""
    return create_access_token(
        sub="standart.kullanici@ornek-kurum.local",
        rol="standart",
        settings=jwt_settings,
    )


@pytest.fixture()
def suresi_dolmus_token(jwt_settings: JWTSettings) -> str:
    """Süresi geçmiş JWT token."""
    return create_access_token(
        sub="eski.kullanici@ornek-kurum.local",
        rol="yetkili",
        settings=jwt_settings,
        expires_in_minutes=-10,
    )


@pytest.fixture()
def envanter_db_path(tmp_path: Path) -> Path:
    return tmp_path / "envanter_test.db"


@pytest.fixture()
def ik_db_path(tmp_path: Path) -> Path:
    return tmp_path / "ik_test.db"


@pytest.fixture()
def envanter_server(envanter_db_path: Path, jwt_settings: JWTSettings) -> FastMCP:
    return create_envanter_server(
        db_path=envanter_db_path,
        jwt_settings=jwt_settings,
        public_url="http://testserver",
        stateless_http=True,
        auto_seed=True,
    )


@pytest.fixture()
def ik_server(ik_db_path: Path, jwt_settings: JWTSettings) -> FastMCP:
    return create_ik_server(
        db_path=ik_db_path,
        jwt_settings=jwt_settings,
        public_url="http://testserver",
        stateless_http=True,
        auto_seed=True,
    )


@asynccontextmanager
async def mcp_session(server: FastMCP, token: str) -> AsyncIterator[ClientSession]:
    """FastMCP sunucusuna ASGI üzerinden gerçek Streamable HTTP MCP oturumu açar."""
    app = build_http_app(server)
    async with server.session_manager.run():
        transport = httpx.ASGITransport(app=app)
        headers = {"Authorization": f"Bearer {token}"}
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            headers=headers,
        ) as http_client, streamable_http_client(
            "http://testserver/mcp",
            http_client=http_client,
        ) as (read_stream, write_stream, _), ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            yield session


def parse_tool_json(result: CallToolResult) -> dict[str, Any]:
    """Başarılı bir MCP tool yanıtından JSON sözlüğünü ayrıştırır."""
    assert not result.isError, f"Beklenmeyen tool hatası: {extract_error_text(result)}"
    if result.structuredContent is not None:
        return dict(result.structuredContent)
    assert result.content, "Tool yanıtı boş geldi."
    first = result.content[0]
    text = getattr(first, "text", "")
    return json.loads(text)


def extract_error_text(result: CallToolResult) -> str:
    """Hatalı MCP tool yanıtındaki metin içeriğini birleştirerek döndürür."""
    parcalar = [getattr(item, "text", str(item)) for item in result.content]
    return " ".join(parcalar)
