"""Her iki MCP sunucusu için JWT/Bearer kimlik doğrulama testleri."""

from __future__ import annotations

import httpx
import jwt
from mcp.server.fastmcp import FastMCP

from servers.common.auth import JWTSettings, JWTTokenVerifier, create_access_token
from servers.common.http_app import build_http_app
from tests.conftest import mcp_session

_MCP_INIT_PAYLOAD = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "pytest-client", "version": "1.0.0"},
    },
}

_MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


async def _post_mcp(server: FastMCP, headers: dict[str, str] | None = None) -> httpx.Response:
    app = build_http_app(server)
    async with server.session_manager.run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            merged_headers = dict(_MCP_HEADERS)
            if headers:
                merged_headers.update(headers)
            return await client.post("/mcp", json=_MCP_INIT_PAYLOAD, headers=merged_headers)


async def test_health_endpoint_jwt_gerektirmez(
    envanter_server: FastMCP,
    ik_server: FastMCP,
) -> None:
    """Docker sağlık kontrolü için /health uç noktası token olmadan 200 dönmelidir."""
    for server, beklenen_servis in ((envanter_server, "envanter"), (ik_server, "ik")):
        app = build_http_app(server)
        async with server.session_manager.run():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                resp = await client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["service"] == beklenen_servis


async def test_token_olmadan_istek_401_doner(
    envanter_server: FastMCP,
    ik_server: FastMCP,
) -> None:
    """Authorization başlığı olmadan /mcp çağrısı her iki sunucuda da 401 dönmelidir."""
    resp_env = await _post_mcp(envanter_server)
    resp_ik = await _post_mcp(ik_server)
    assert resp_env.status_code == 401
    assert resp_ik.status_code == 401


async def test_bozuk_veya_yanlis_imzali_token_401_doner(
    envanter_server: FastMCP,
    ik_server: FastMCP,
    jwt_settings: JWTSettings,
) -> None:
    """Bozuk formatlı veya farklı gizli anahtarla imzalanmış JWT reddedilmelidir."""
    yanlis_secret_settings = JWTSettings(
        secret_key="tamamen-farkli-yanlis-bir-gizli-anahtar-2026-32byte",
        algorithm=jwt_settings.algorithm,
        issuer=jwt_settings.issuer,
    )
    yanlis_imzali = create_access_token(
        sub="sahte@ornek-kurum.local",
        rol="yetkili",
        settings=yanlis_secret_settings,
    )

    resp_bozuk = await _post_mcp(envanter_server, {"Authorization": "Bearer gecersiz.jwt.metni"})
    resp_imza = await _post_mcp(ik_server, {"Authorization": f"Bearer {yanlis_imzali}"})

    assert resp_bozuk.status_code == 401
    assert resp_imza.status_code == 401


async def test_suresi_dolmus_token_401_doner(
    envanter_server: FastMCP,
    suresi_dolmus_token: str,
) -> None:
    """Süresi dolmuş (expired) JWT 401 Unauthorized ile reddedilmelidir."""
    resp = await _post_mcp(envanter_server, {"Authorization": f"Bearer {suresi_dolmus_token}"})
    assert resp.status_code == 401


async def test_rol_icermeyen_veya_yanlis_issuer_token_reddedilir(
    jwt_settings: JWTSettings,
) -> None:
    """`rol` alanı eksik veya yanlış `iss` içeren token doğrulayıcıdan geçmemelidir."""
    verifier = JWTTokenVerifier(jwt_settings)

    rolsuz_token = jwt.encode(
        {
            "sub": "kullanici@ornek-kurum.local",
            "iss": jwt_settings.issuer,
            "exp": 4102444800,
        },
        jwt_settings.secret_key,
        algorithm=jwt_settings.algorithm,
    )
    assert await verifier.verify_token(rolsuz_token) is None

    yanlis_iss_settings = JWTSettings(
        secret_key=jwt_settings.secret_key,
        algorithm=jwt_settings.algorithm,
        issuer="baska-bir-issuer",
    )
    yanlis_iss_token = create_access_token(
        sub="kullanici@ornek-kurum.local",
        rol="yetkili",
        settings=yanlis_iss_settings,
    )
    assert await verifier.verify_token(yanlis_iss_token) is None


async def test_gecerli_token_ile_mcp_oturumu_acilir(
    envanter_server: FastMCP,
    ik_server: FastMCP,
    standart_token: str,
) -> None:
    """Geçerli JWT token ile her iki sunucuda MCP initialize ve list_tools çalışmalıdır."""
    async with mcp_session(envanter_server, standart_token) as session:
        tools = await session.list_tools()
        isimler = {t.name for t in tools.tools}
        assert isimler == {
            "stok_sorgula",
            "kritik_stok_listele",
            "stok_hareketi_ekle",
            "depo_ozeti",
        }
        for tool in tools.tools:
            assert tool.description and len(tool.description.strip()) > 40
            assert "properties" in tool.inputSchema

    async with mcp_session(ik_server, standart_token) as session:
        tools = await session.list_tools()
        isimler = {t.name for t in tools.tools}
        assert isimler == {"izin_bakiyesi_sorgula", "izin_talebi_olustur"}
        for tool in tools.tools:
            assert tool.description and len(tool.description.strip()) > 40
            assert "properties" in tool.inputSchema
