"""Faz 2 LangGraph supervisor/router, retry/fallback, HITL onay, RAG ve LLM fabrika testleri."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import Field

from agents.config import AppConfig
from agents.graph import build_agent_graph
from agents.llm import build_chat_model
from agents.rag import PolitikaRAGDeposu, create_politika_ara_tool


class SahteSohbetModeli(BaseChatModel):
    """Testler için deterministik, `bind_tools` destekli sahte LangChain ChatModel."""

    handler: Callable[[list[BaseMessage]], AIMessage]
    kayitli_cagrilar: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "sahte-test-llm"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> SahteSohbetModeli:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.kayitli_cagrilar.append(list(messages))
        ai_msg = self.handler(list(messages))
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])


class DeterministikTestEmbeddings(Embeddings):
    """FAISS RAG testleri için kelime-tabanlı deterministik vektör üreteci."""

    def __init__(self, boyut: int = 64) -> None:
        self.boyut = boyut

    def _embed(self, text: str) -> list[float]:
        vektor = [0.0] * self.boyut
        kelimeler = [k.strip(".,:;!?()[]{}\"'").lower() for k in text.split() if len(k) > 2]
        for kelime in kelimeler:
            idx = int(hashlib.md5(kelime.encode("utf-8")).hexdigest(), 16) % self.boyut
            vektor[idx] += 1.0
        norm = sum(v * v for v in vektor) ** 0.5
        return [v / norm for v in vektor] if norm > 0 else vektor

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _router_modeli_olustur() -> SahteSohbetModeli:
    def karar(messages: list[BaseMessage]) -> AIMessage:
        metin = str(messages[-1].content).lower()
        if any(k in metin for k in ("stok", "depo", "urn-", "envanter")):
            return AIMessage(content='{"ajan": "envanter", "gerekce": "Envanter sorusu"}')
        if any(k in metin for k in ("izin", "mesai", "politika", "emp-", "yan hak")):
            return AIMessage(content='{"ajan": "ik", "gerekce": "İK/politika sorusu"}')
        return AIMessage(content='{"ajan": "genel", "gerekce": "Genel sohbet"}')

    return SahteSohbetModeli(handler=karar, kayitli_cagrilar=[])


async def test_router_envanter_yonlendirmesi_ve_okuma_araci() -> None:
    """Envanter sorusu router tarafından `envanter_agent`a yönlendirilmeli ve onay istemeden çalışmalıdır."""
    cagri_kaydi: list[str] = []

    @tool("stok_sorgula")
    def stok_sorgula(urun_kodu: str) -> str:
        """Stok sorgulama test aracı."""
        cagri_kaydi.append(urun_kodu)
        return '{"urun_kodu": "URN-0001", "stok_miktari": 42}'

    def uzman_cevap(messages: list[BaseMessage]) -> AIMessage:
        if messages[-1].type == "tool":
            return AIMessage(content="URN-0001 ürününde 42 adet stok bulunmaktadır.")
        return AIMessage(
            content="",
            tool_calls=[{"id": "tc-1", "name": "stok_sorgula", "args": {"urun_kodu": "URN-0001"}}],
        )

    graph = build_agent_graph(
        llm=SahteSohbetModeli(handler=uzman_cevap, kayitli_cagrilar=[]),
        router_llm=_router_modeli_olustur(),
        envanter_tools=[stok_sorgula],
        ik_tools=[],
        checkpointer=MemorySaver(),
    )

    cfg = {"configurable": {"thread_id": "test-router-env"}}
    sonuc = await graph.ainvoke(
        {"messages": [{"role": "user", "content": "URN-0001 ürününün stok durumunu söyler misin?"}]},
        config=cfg,
    )
    assert sonuc["secilen_ajan"] == "envanter"
    assert cagri_kaydi == ["URN-0001"]
    assert "42" in str(sonuc["messages"][-1].content)


async def test_router_ik_yonlendirmesi_ve_politika_ara(tmp_path: Path) -> None:
    """İK politika sorusu `ik_agent`a yönlendirilip FAISS `politika_ara` aracını çağırmalıdır."""
    depo = PolitikaRAGDeposu(
        docs_dir=Path("docs"),
        index_dir=tmp_path / "faiss_idx",
        embeddings=DeterministikTestEmbeddings(),
    )
    politika_tool = create_politika_ara_tool(depo)

    def uzman_cevap(messages: list[BaseMessage]) -> AIMessage:
        if messages[-1].type == "tool":
            return AIMessage(content=f"Politika sonucu bulundu: {str(messages[-1].content)[:120]}")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "tc-ik-1",
                    "name": "politika_ara",
                    "args": {"sorgu": "fazla mesai ücret katsayısı"},
                }
            ],
        )

    graph = build_agent_graph(
        llm=SahteSohbetModeli(handler=uzman_cevap, kayitli_cagrilar=[]),
        router_llm=_router_modeli_olustur(),
        envanter_tools=[],
        ik_tools=[],
        politika_ara_tool=politika_tool,
        checkpointer=MemorySaver(),
    )

    cfg = {"configurable": {"thread_id": "test-router-ik"}}
    sonuc = await graph.ainvoke(
        {"messages": [{"role": "user", "content": "Fazla mesai politikamız nedir?"}]},
        config=cfg,
    )
    assert sonuc["secilen_ajan"] == "ik"
    assert "Politika sonucu bulundu" in str(sonuc["messages"][-1].content)


async def test_router_genel_yonlendirmesi() -> None:
    """Selamlama/genel soru araç çağırmadan `genel_agent`a yönlendirilmelidir."""
    def genel_cevap(_messages: list[BaseMessage]) -> AIMessage:
        return AIMessage(content="Merhaba! Envanter ve İK konularında size yardımcı olabilirim.")

    graph = build_agent_graph(
        llm=SahteSohbetModeli(handler=genel_cevap, kayitli_cagrilar=[]),
        router_llm=_router_modeli_olustur(),
        envanter_tools=[],
        ik_tools=[],
        checkpointer=MemorySaver(),
    )

    cfg = {"configurable": {"thread_id": "test-router-genel"}}
    sonuc = await graph.ainvoke(
        {"messages": [{"role": "user", "content": "Merhaba, nasılsın?"}]},
        config=cfg,
    )
    assert sonuc["secilen_ajan"] == "genel"
    assert "Merhaba" in str(sonuc["messages"][-1].content)


async def test_tool_hatasi_yeniden_dene_ve_basariyla_toparla() -> None:
    """İlk çağrıda geçici hata veren tool, yeniden denemede başarılı olup normal yanıt dönmelidir."""
    deneme_sayaci = {"n": 0}

    @tool("depo_ozeti")
    def kararsiz_depo_ozeti() -> str:
        """İlk çağrıda geçici bağlantı hatası fırlatan test aracı."""
        deneme_sayaci["n"] += 1
        if deneme_sayaci["n"] == 1:
            raise RuntimeError("Geçici ağ zaman aşımı")
        return '{"depo_sayisi": 5, "toplam_urun_cesidi": 240}'

    def uzman_cevap(messages: list[BaseMessage]) -> AIMessage:
        if messages[-1].type == "tool":
            return AIMessage(content="5 depoda toplam 240 ürün çeşidi bulunuyor.")
        return AIMessage(
            content="",
            tool_calls=[{"id": "tc-retry-ok", "name": "depo_ozeti", "args": {}}],
        )

    graph = build_agent_graph(
        llm=SahteSohbetModeli(handler=uzman_cevap, kayitli_cagrilar=[]),
        router_llm=_router_modeli_olustur(),
        envanter_tools=[kararsiz_depo_ozeti],
        ik_tools=[],
        checkpointer=MemorySaver(),
        max_tool_retries=2,
    )

    cfg = {"configurable": {"thread_id": "test-retry-recover"}}
    sonuc = await graph.ainvoke(
        {"messages": [{"role": "user", "content": "Depo özetini getir"}]},
        config=cfg,
    )
    assert deneme_sayaci["n"] == 2
    assert "240" in str(sonuc["messages"][-1].content)


async def test_tool_hatasi_en_fazla_2_kez_yeniden_dener_ve_geri_donus_verir() -> None:
    """Sürekli hata veren tool ilk deneme + en fazla 2 yeniden deneme (toplam 3) sonrası geri dönüş mesajı vermelidir."""
    deneme_sayaci = {"n": 0}

    @tool("kritik_stok_listele")
    def bozuk_arac() -> str:
        """Her çağrıda hata fırlatan test aracı."""
        deneme_sayaci["n"] += 1
        raise RuntimeError("MCP sunucusu erişilemiyor (503)")

    def uzman_cevap(_messages: list[BaseMessage]) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[{"id": "tc-retry-fail", "name": "kritik_stok_listele", "args": {}}],
        )

    graph = build_agent_graph(
        llm=SahteSohbetModeli(handler=uzman_cevap, kayitli_cagrilar=[]),
        router_llm=_router_modeli_olustur(),
        envanter_tools=[bozuk_arac],
        ik_tools=[],
        checkpointer=MemorySaver(),
        max_tool_retries=2,
    )

    cfg = {"configurable": {"thread_id": "test-retry-fallback"}}
    sonuc = await graph.ainvoke(
        {"messages": [{"role": "user", "content": "Kritik stokları listele"}]},
        config=cfg,
    )
    # 1 ilk deneme + 2 yeniden deneme = toplam 3 çağrı
    assert deneme_sayaci["n"] == 3
    son_mesaj = str(sonuc["messages"][-1].content).lower()
    assert "2 kez yeniden denenmesine rağmen" in son_mesaj
    assert "503" in son_mesaj


async def test_yazma_araci_insan_onayi_bekler_ve_onaylaninca_calisir() -> None:
    """`stok_hareketi_ekle` çağrısında graph `insan_onayi` düğümünde durmalı, onay sonrası çalışmalıdır."""
    yazma_sayaci = {"n": 0}

    @tool("stok_hareketi_ekle")
    def stok_hareketi_ekle(urun_kodu: str, hareket_tipi: str, miktar: int, aciklama: str) -> str:
        """Stok hareketi ekleyen test yazma aracı."""
        yazma_sayaci["n"] += 1
        return f'{{"durum": "basarili", "urun_kodu": "{urun_kodu}", "miktar": {miktar}}}'

    def uzman_cevap(messages: list[BaseMessage]) -> AIMessage:
        if messages[-1].type == "tool":
            return AIMessage(content="URN-0001 ürününe 10 adet giriş başarıyla işlendi.")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "tc-write-1",
                    "name": "stok_hareketi_ekle",
                    "args": {
                        "urun_kodu": "URN-0001",
                        "hareket_tipi": "giris",
                        "miktar": 10,
                        "aciklama": "Test mal kabul",
                    },
                }
            ],
        )

    graph = build_agent_graph(
        llm=SahteSohbetModeli(handler=uzman_cevap, kayitli_cagrilar=[]),
        router_llm=_router_modeli_olustur(),
        envanter_tools=[stok_hareketi_ekle],
        ik_tools=[],
        checkpointer=MemorySaver(),
    )

    cfg = {"configurable": {"thread_id": "test-hitl-approve"}}
    await graph.ainvoke(
        {"messages": [{"role": "user", "content": "URN-0001 için 10 adet stok girişi ekle"}]},
        config=cfg,
    )

    # Onay gelmeden yazma aracı kesinlikle çalışmamış olmalı
    assert yazma_sayaci["n"] == 0
    durum = await graph.aget_state(cfg)
    assert durum.tasks and durum.tasks[0].interrupts
    onay_yuk = durum.tasks[0].interrupts[0].value
    assert onay_yuk["tip"] == "yazma_onayi"
    assert onay_yuk["islemler"][0]["arac"] == "stok_hareketi_ekle"

    # Kullanıcı onay verdiğinde araç çalışmalı ve tamamlanmalı
    sonuc = await graph.ainvoke(Command(resume={"onay": True}), config=cfg)
    assert yazma_sayaci["n"] == 1
    assert sonuc["onay_durumu"] == "onaylandi"
    assert "başarıyla işlendi" in str(sonuc["messages"][-1].content)


async def test_yazma_araci_insan_onayi_reddedilince_calismaz() -> None:
    """`izin_talebi_olustur` kullanıcı tarafından reddedildiğinde yazma aracı hiç çalışmamalıdır."""
    yazma_sayaci = {"n": 0}

    @tool("izin_talebi_olustur")
    def izin_talebi_olustur(
        calisan_id: str,
        izin_turu: str,
        baslangic_tarihi: str,
        bitis_tarihi: str,
        aciklama: str,
    ) -> str:
        """İzin talebi oluşturan test yazma aracı."""
        yazma_sayaci["n"] += 1
        return '{"durum": "basarili"}'

    def uzman_cevap(_messages: list[BaseMessage]) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "tc-write-ik",
                    "name": "izin_talebi_olustur",
                    "args": {
                        "calisan_id": "EMP-1001",
                        "izin_turu": "yillik",
                        "baslangic_tarihi": "2026-12-10",
                        "bitis_tarihi": "2026-12-12",
                        "aciklama": "Test izni",
                    },
                }
            ],
        )

    graph = build_agent_graph(
        llm=SahteSohbetModeli(handler=uzman_cevap, kayitli_cagrilar=[]),
        router_llm=_router_modeli_olustur(),
        envanter_tools=[],
        ik_tools=[izin_talebi_olustur],
        checkpointer=MemorySaver(),
    )

    cfg = {"configurable": {"thread_id": "test-hitl-reject"}}
    await graph.ainvoke(
        {"messages": [{"role": "user", "content": "EMP-1001 için 10-12 Aralık izin talebi aç"}]},
        config=cfg,
    )
    assert yazma_sayaci["n"] == 0

    sonuc = await graph.ainvoke(Command(resume={"onay": False}), config=cfg)
    assert yazma_sayaci["n"] == 0
    assert sonuc["onay_durumu"] == "reddedildi"
    assert "iptal edildi" in str(sonuc["messages"][-1].content).lower()


async def test_checkpointer_konusma_hafizasini_korur() -> None:
    """Aynı thread_id ile ikinci mesaj gönderildiğinde önceki konuşma geçmişi korunmalıdır."""
    llm = SahteSohbetModeli(
        handler=lambda msgs: AIMessage(content=f"Geçmiş mesaj sayısı: {len(msgs)}"),
        kayitli_cagrilar=[],
    )
    graph = build_agent_graph(
        llm=llm,
        router_llm=_router_modeli_olustur(),
        envanter_tools=[],
        ik_tools=[],
        checkpointer=MemorySaver(),
    )

    cfg_a = {"configurable": {"thread_id": "oturum-A"}}
    cfg_b = {"configurable": {"thread_id": "oturum-B"}}

    await graph.ainvoke({"messages": [{"role": "user", "content": "Merhaba"}]}, config=cfg_a)
    ikinci = await graph.ainvoke(
        {"messages": [{"role": "user", "content": "Neler yapabilirsin?"}]},
        config=cfg_a,
    )
    farkli = await graph.ainvoke(
        {"messages": [{"role": "user", "content": "Selam"}]},
        config=cfg_b,
    )

    # Oturum A'da 2 kullanıcı + 2 asistan mesajı = 4 mesaj olmalı; Oturum B'de 2 mesaj olmalı
    assert len(ikinci["messages"]) == 4
    assert len(farkli["messages"]) == 2


def test_rag_faiss_indeksi_dokumanlari_indeksler_ve_arar(tmp_path: Path) -> None:
    """docs/ klasöründeki 6 İK politikası FAISS ile indekslenmeli ve politika_ara doğru sonuç dönmelidir."""
    depo = PolitikaRAGDeposu(
        docs_dir=Path("docs"),
        index_dir=tmp_path / "faiss_cache",
        embeddings=DeterministikTestEmbeddings(),
        top_k=3,
    )
    sonuclar = depo.ara("yemek kartı tamamlayıcı sağlık sigortası eğitim bütçesi")
    assert len(sonuclar) == 3
    assert (tmp_path / "faiss_cache" / "index.faiss").exists()

    kaynaklar = {str(s["kaynak"]) for s in sonuclar}
    assert "05_yan_haklar_ve_destekler.md" in kaynaklar

    arac = create_politika_ara_tool(depo)
    cikti = arac.invoke({"sorgu": "fazla mesai serbest zaman"})
    assert "03_fazla_mesai_ve_calisma_saatleri.md" in cikti


def test_llm_factory_ollama_ve_gemini_secimi(monkeypatch: pytest.MonkeyPatch) -> None:
    """config.yaml sağlayıcı seçimine göre Ollama ve Gemini modelleri doğru üretilmelidir."""
    cfg_ollama = AppConfig()
    cfg_ollama.llm.provider = "ollama"
    model_ollama = build_chat_model(cfg_ollama)
    assert isinstance(model_ollama, ChatOllama)

    cfg_gemini = AppConfig()
    cfg_gemini.llm.provider = "gemini"
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_chat_model(cfg_gemini)

    monkeypatch.setenv("GEMINI_API_KEY", "test-sahte-gemini-anahtari")
    model_gemini = build_chat_model(cfg_gemini)
    assert isinstance(model_gemini, ChatGoogleGenerativeAI)
