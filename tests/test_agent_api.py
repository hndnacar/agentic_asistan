"""FastAPI web sohbet arayüzü, `/health` ve `/chat` (oturum + tool etiketi + onay) testleri."""

from __future__ import annotations

import httpx
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

from agents.api import create_app
from agents.config import AppConfig
from agents.graph import build_agent_graph
from tests.test_agent_graph import SahteSohbetModeli, _router_modeli_olustur


async def test_web_ui_ana_sayfa_ve_statik_dosyalar_servis_edilir() -> None:
    """GET / HTML web sohbet arayüzünü, /static/* ise CSS ve JS dosyalarını servis etmelidir."""
    llm = SahteSohbetModeli(
        handler=lambda _msgs: AIMessage(content="Hazır"),
    )
    graph = build_agent_graph(
        llm=llm,
        router_llm=_router_modeli_olustur(),
        envanter_tools=[],
        ik_tools=[],
        checkpointer=MemorySaver(),
    )
    app = create_app(config=AppConfig(), injected_graph=graph)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        index_resp = await client.get("/")
        assert index_resp.status_code == 200
        assert "text/html" in index_resp.headers["content-type"]
        html = index_resp.text
        assert 'id="rol-select"' in html
        assert "yetkili" in html and "standart" in html
        assert 'id="yeni-sohbet-btn"' in html
        assert "Yeni sohbet" in html
        assert 'id="mesaj-input"' in html
        assert 'id="gonder-btn"' in html
        assert "/static/style.css" in html
        assert "/static/app.js" in html

        css_resp = await client.get("/static/style.css")
        assert css_resp.status_code == 200
        assert "text/css" in css_resp.headers["content-type"]

        js_resp = await client.get("/static/app.js")
        assert js_resp.status_code == 200
        assert "Onayla" in js_resp.text and "Reddet" in js_resp.text
        assert "/chat" in js_resp.text


async def test_fastapi_health_ve_chat_normal_akis() -> None:
    """GET /health ve POST /chat normal sohbet akışında beklenen şemayı döndürmelidir."""
    llm = SahteSohbetModeli(
        handler=lambda _msgs: AIMessage(content="Merhaba, kurumsal asistan hazır!"),
    )
    graph = build_agent_graph(
        llm=llm,
        router_llm=_router_modeli_olustur(),
        envanter_tools=[],
        ik_tools=[],
        checkpointer=MemorySaver(),
    )
    app = create_app(config=AppConfig(), injected_graph=graph)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
        assert health_resp.json()["service"] == "agent-api"

        chat_resp = await client.post(
            "/chat",
            json={"session_id": "api-oturum-1", "message": "Merhaba"},
        )
        assert chat_resp.status_code == 200
        body = chat_resp.json()
        assert body["session_id"] == "api-oturum-1"
        assert body["durum"] == "tamamlandi"
        assert body["secilen_ajan"] == "genel"
        assert body["kullanilan_araclar"] == []
        assert "hazır" in body["yanit"]


async def test_chat_yaniti_son_turda_kullanilan_araclari_dogru_raporlar() -> None:
    """Web arayüzündeki agent/tool etiketleri için her tur yalnızca o turdaki araçları dönmelidir."""

    @tool("stok_sorgula")
    def stok_sorgula(urun_kodu: str) -> str:
        """Stok sorgulama test aracı."""
        return f'{{"urun_kodu": "{urun_kodu}", "stok_miktari": 18}}'

    def uzman_cevap(messages: list[BaseMessage]) -> AIMessage:
        if messages[-1].type == "tool":
            return AIMessage(content="URN-0001 için 18 adet stok bulunuyor.")
        son_metin = str(messages[-1].content).lower()
        if "stok" in son_metin or "urn-" in son_metin:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "tc-ui-1", "name": "stok_sorgula", "args": {"urun_kodu": "URN-0001"}}
                ],
            )
        return AIMessage(content="Rica ederim, başka nasıl yardımcı olabilirim?")

    graph = build_agent_graph(
        llm=SahteSohbetModeli(handler=uzman_cevap),
        router_llm=_router_modeli_olustur(),
        envanter_tools=[stok_sorgula],
        ik_tools=[],
        checkpointer=MemorySaver(),
    )
    app = create_app(config=AppConfig(), injected_graph=graph)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        tur1 = await client.post(
            "/chat",
            json={"session_id": "ui-tag-oturum", "message": "URN-0001 stok miktarı nedir?"},
        )
        assert tur1.status_code == 200
        b1 = tur1.json()
        assert b1["secilen_ajan"] == "envanter"
        assert b1["kullanilan_araclar"] == ["stok_sorgula"]

        # İkinci tur araçsız genel mesaj olduğunda önceki turun aracı sızmamalı
        tur2 = await client.post(
            "/chat",
            json={"session_id": "ui-tag-oturum", "message": "Teşekkürler"},
        )
        assert tur2.status_code == 200
        b2 = tur2.json()
        assert b2["secilen_ajan"] == "genel"
        assert b2["kullanilan_araclar"] == []


async def test_fastapi_chat_insan_onayi_duraklatma_ve_devam_etme() -> None:
    """POST /chat yazma aracında `onay_bekliyor` dönmeli, `onay: true` ile tamamlanmalıdır."""
    sayac = {"n": 0}

    @tool("stok_hareketi_ekle")
    def stok_hareketi_ekle(urun_kodu: str, hareket_tipi: str, miktar: int, aciklama: str) -> str:
        """Test yazma aracı."""
        sayac["n"] += 1
        return f'{{"durum": "basarili", "urun_kodu": "{urun_kodu}", "miktar": {miktar}}}'

    def uzman_cevap(messages: list[BaseMessage]) -> AIMessage:
        if messages[-1].type == "tool":
            return AIMessage(content="Stok hareketi onayınızla tamamlandı.")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "tc-api-write",
                    "name": "stok_hareketi_ekle",
                    "args": {
                        "urun_kodu": "URN-0005",
                        "hareket_tipi": "giris",
                        "miktar": 7,
                        "aciklama": "API onay testi",
                    },
                }
            ],
        )

    graph = build_agent_graph(
        llm=SahteSohbetModeli(handler=uzman_cevap),
        router_llm=_router_modeli_olustur(),
        envanter_tools=[stok_hareketi_ekle],
        ik_tools=[],
        checkpointer=MemorySaver(),
    )
    app = create_app(config=AppConfig(), injected_graph=graph)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        ilk = await client.post(
            "/chat",
            json={
                "session_id": "api-hitl-1",
                "message": "URN-0005 için 7 adet stok girişi ekle",
                "rol": "yetkili",
            },
        )
        assert ilk.status_code == 200
        ilk_body = ilk.json()
        assert ilk_body["durum"] == "onay_bekliyor"
        assert ilk_body["secilen_ajan"] == "envanter"
        assert ilk_body["kullanilan_araclar"] == ["stok_hareketi_ekle"]
        assert ilk_body["onay_istegi"]["islemler"][0]["arac"] == "stok_hareketi_ekle"
        assert sayac["n"] == 0

        devam = await client.post(
            "/chat",
            json={
                "session_id": "api-hitl-1",
                "onay": True,
                "rol": "yetkili",
            },
        )
        assert devam.status_code == 200
        devam_body = devam.json()
        assert devam_body["durum"] == "tamamlandi"
        assert devam_body["kullanilan_araclar"] == ["stok_hareketi_ekle"]
        assert sayac["n"] == 1
        assert "tamamlandı" in devam_body["yanit"]
