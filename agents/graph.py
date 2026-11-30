"""LangGraph Supervisor/Router, uzman ajanlar, yeniden deneme ve insan onayı (HITL) grafiği."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from agents.state import YAZMA_ARACLARI, AgentState, AjanTuru

logger = logging.getLogger(__name__)

_IS_KURALI_HATA_IPUCLARI = (
    "yetkisiz işlem",
    "geçersiz",
    "yetersiz",
    "bulunamadı",
    "tarih çakışması",
    "önce olamaz",
    "boş bırakılamaz",
    "en az bir",
    "en fazla",
)

_ROUTER_SYSTEM_PROMPT = """Sen "Kurumsal Agentic Asistan" yönlendiricisisin (Supervisor/Router).
Görevin, kullanıcının son mesajını analiz edip en uygun tek bir uzman ajanı seçmektir.

Uzman ajanlar:
1. "envanter": Stok miktarı, ürün kodu (URN-xxxx), depo durumu (IST-MERKEZ, ANK-LOJISTIK vb.), kritik/tükenen ürünler, stok giriş/çıkış hareketi veya depo özeti ile ilgili tüm sorular.
2. "ik": Çalışan izin bakiyesi (EMP-xxxx), izin talebi oluşturma, yıllık/mazeret/hastalık izni, fazla mesai, hibrit/uzaktan çalışma, yan haklar (yemek, servis, sigorta, eğitim bütçesi), harcırah veya şirket İK politikaları ile ilgili tüm sorular.
3. "genel": Selamlama, asistanın yetenekleri hakkında sorular, teşekkür veya envanter/İK kapsamı dışındaki genel kurumsal sohbetler.

YALNIZCA geçerli bir JSON nesnesi döndür, başka açıklama ekleme:
{"ajan": "envanter" | "ik" | "genel", "gerekce": "kısa gerekçe"}"""

_ENVANTER_SYSTEM_PROMPT = """Sen Kurumsal Envanter Uzman Ajanısın.
Yalnızca sana bağlı Envanter MCP araçlarını (stok_sorgula, kritik_stok_listele, stok_hareketi_ekle, depo_ozeti) kullanarak doğru, net ve Türkçe yanıt ver.
- Veri uydurma; her zaman araç çıktısına dayan.
- Depo özetleri için `depo_ozeti`, kritik ürünler için `kritik_stok_listele`, belirli ürün/depo araması için `stok_sorgula` kullan.
- Stok girişi veya çıkışı için `stok_hareketi_ekle` çağır (sistem kullanıcı onayı ve yetki kontrolünü otomatik uygular).
- Araç yetkisiz işlem veya geçersiz girdi dönerse bunu kullanıcıya anlaşılır biçimde açıkla."""

_IK_SYSTEM_PROMPT = """Sen Kurumsal İnsan Kaynakları (İK) Uzman Ajanısın.
Sana bağlı İK MCP araçlarını (`izin_bakiyesi_sorgula`, `izin_talebi_olustur`) ve kurumsal politika RAG aracını (`politika_ara`) kullanarak doğru, net ve Türkçe yanıt ver.
- Şirket izin, mesai, uzaktan çalışma, yan haklar veya harcırah kuralları sorulduğunda mutlaka `politika_ara` aracını çağır ve kaynak politika dosyasına atıf yap.
- Belirli bir çalışanın kalan izin günleri sorulduğunda `izin_bakiyesi_sorgula` aracını kullan.
- Yeni izin talebi oluşturmak için `izin_talebi_olustur` aracını kullan (sistem kullanıcı onayı ve yetki kontrolünü otomatik uygular).
- Bilgi uydurma; araçlardan gelen gerçek sonuçlara göre yanıt üret."""

_GENEL_SYSTEM_PROMPT = """Sen Anadolu Kuzey Teknoloji A.Ş. (kurgusal) için çalışan Kurumsal Agentic Asistan'ın Genel Ajanısın.
Kısa, nazik ve net Türkçe yanıtlar ver.
Gerektiğinde kullanıcılara şu iki uzmanlık alanında yardımcı olabileceğini hatırlat:
1) Envanter ve depo yönetimi (stok sorgulama, kritik stoklar, depo özeti, stok hareketi)
2) İnsan Kaynakları (izin bakiyesi, izin talebi oluşturma ve İK politikaları araması)"""


def _metin_icerigi(content: Any) -> str:
    """LangChain mesaj içeriğini (str veya parça listesi) düz metne çevirir."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parcalar: list[str] = []
        for item in content:
            if isinstance(item, str):
                parcalar.append(item)
            elif isinstance(item, dict) and "text" in item:
                parcalar.append(str(item["text"]))
        return "\n".join(parcalar)
    return str(content)


def _son_kullanici_mesaji(messages: Sequence[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return _metin_icerigi(msg.content).strip()
    return ""


def _anahtar_kelime_ile_yedek_sinifla(mesaj: str) -> tuple[AjanTuru, str]:
    """LLM yanıtı JSON olarak ayrıştırılamazsa deterministik yedek sınıflandırma yapar."""
    kucuk = mesaj.lower()
    envanter_kelimeleri = (
        "stok",
        "envanter",
        "depo",
        "urn-",
        "kritik",
        "tükenen",
        "sevkiyat",
        "ürün",
        "urun",
        "mal kabul",
    )
    ik_kelimeleri = (
        "izin",
        "emp-",
        "çalışan",
        "calisan",
        "mesai",
        "yan hak",
        "sigorta",
        "yemek kart",
        "harcırah",
        "harcirah",
        "hibrit",
        "uzaktan",
        "rapor",
        "politika",
        "ik ",
        "insan kaynak",
    )
    if any(k in kucuk for k in envanter_kelimeleri):
        return "envanter", "Anahtar kelime eşleşmesi: envanter/stok"
    if any(k in kucuk for k in ik_kelimeleri):
        return "ik", "Anahtar kelime eşleşmesi: İK/politika"
    return "genel", "Genel sohbet / diğer"


def _router_yanitini_ayristir(ham_metin: str, kullanici_mesaji: str) -> tuple[AjanTuru, str]:
    """Router LLM çıktısından (`envanter` | `ik` | `genel`) kararını çıkarır."""
    temiz = ham_metin.strip()
    # Markdown kod bloğu varsa içini çıkar
    kod_eslesme = re.search(r"\{.*?\}", temiz, flags=re.DOTALL)
    if kod_eslesme:
        try:
            veri = json.loads(kod_eslesme.group(0))
            ajan = str(veri.get("ajan", "")).strip().lower()
            gerekce = str(veri.get("gerekce", "")).strip() or "LLM sınıflandırması"
            if ajan in ("envanter", "ik", "genel"):
                return ajan, gerekce  # type: ignore[return-value]
        except json.JSONDecodeError:
            pass

    kucuk = temiz.lower()
    for aday in ("envanter", "ik", "genel"):
        if re.search(rf"\b{aday}\b", kucuk):
            return aday, "LLM metin sınıflandırması"  # type: ignore[return-value]

    return _anahtar_kelime_ile_yedek_sinifla(kullanici_mesaji)


def _is_kurali_hatasi_mi(hata_metni: str) -> bool:
    kucuk = hata_metni.lower()
    return any(ipucu in kucuk for ipucu in _IS_KURALI_HATA_IPUCLARI)


def _onay_kararini_coz(karar: Any) -> bool:
    """`interrupt()` sonrası dönen kullanıcı kararını bool değerine çevirir."""
    if isinstance(karar, bool):
        return karar
    if isinstance(karar, dict):
        for anahtar in ("onay", "approved", "onaylandi"):
            if anahtar in karar:
                return _onay_kararini_coz(karar[anahtar])
    if isinstance(karar, str):
        metin = karar.strip().lower()
        return metin in {"evet", "e", "onay", "onayla", "onaylıyorum", "yes", "y", "true", "1"}
    return False


def _son_ai_tool_cagrilari(messages: Sequence[Any]) -> list[dict[str, Any]]:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return list(msg.tool_calls or [])
    return []


def build_agent_graph(
    *,
    llm: BaseChatModel,
    envanter_tools: Sequence[BaseTool],
    ik_tools: Sequence[BaseTool],
    politika_ara_tool: BaseTool | None = None,
    router_llm: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    max_tool_retries: int = 2,
) -> CompiledStateGraph:
    """Kurumsal Agentic Asistan LangGraph iş akışını oluşturur ve derler.

    Düğümler:
    - `supervisor_router`: Mesajı `envanter`, `ik` veya `genel` uzmanına yönlendirir.
    - `envanter_agent`: Envanter MCP araçlarını kullanır.
    - `ik_agent`: İK MCP araçları + `politika_ara` RAG aracını kullanır.
    - `genel_agent`: Genel kurumsal sorulara araçsız yanıt verir.
    - `insan_onayi`: Veri yazan araçlardan önce `interrupt()` ile kullanıcı onayı ister.
    - `tool_calistir`: Araç çağrılarını yürütür ve hataları yakalar.
    - `hata_yeniden_dene`: Tool hatalarında en fazla `max_tool_retries` (varsayılan 2) kez
      yeniden deneme yapar.
    - `hata_geri_donus`: Yeniden denemelere rağmen hata sürerse kullanıcıya anlaşılır
      geri dönüş mesajı üretir.
    """
    aktif_router_llm = router_llm or llm
    tum_ik_araclari: list[BaseTool] = list(ik_tools)
    if politika_ara_tool is not None:
        tum_ik_araclari.append(politika_ara_tool)

    envanter_arac_listesi = list(envanter_tools)
    tum_araclar_haritasi: dict[str, BaseTool] = {
        arac.name: arac for arac in [*envanter_arac_listesi, *tum_ik_araclari]
    }

    envanter_llm = llm.bind_tools(envanter_arac_listesi) if envanter_arac_listesi else llm
    ik_llm = llm.bind_tools(tum_ik_araclari) if tum_ik_araclari else llm

    async def supervisor_router(state: AgentState) -> dict[str, Any]:
        kullanici_mesaji = _son_kullanici_mesaji(state["messages"])
        cevap = await aktif_router_llm.ainvoke(
            [
                SystemMessage(content=_ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=kullanici_mesaji),
            ]
        )
        ajan, gerekce = _router_yanitini_ayristir(
            _metin_icerigi(cevap.content),
            kullanici_mesaji,
        )
        logger.info("Router kararı: %s (%s)", ajan, gerekce)
        return {
            "secilen_ajan": ajan,
            "yonlendirme_gerekcesi": gerekce,
            "onay_gerekli": False,
            "onay_durumu": None,
            "bekleyen_onay_istegi": None,
            "yeniden_deneme_sayisi": 0,
            "son_tool_basarisiz": False,
            "son_hata": None,
        }

    async def envanter_agent(state: AgentState) -> dict[str, Any]:
        cevap = await envanter_llm.ainvoke(
            [SystemMessage(content=_ENVANTER_SYSTEM_PROMPT), *state["messages"]]
        )
        tool_calls = list(getattr(cevap, "tool_calls", None) or [])
        onay_gerekli = any(tc.get("name") in YAZMA_ARACLARI for tc in tool_calls)
        return {
            "messages": [cevap],
            "onay_gerekli": onay_gerekli,
            "onay_durumu": "bekliyor" if onay_gerekli else state.get("onay_durumu"),
        }

    async def ik_agent(state: AgentState) -> dict[str, Any]:
        cevap = await ik_llm.ainvoke(
            [SystemMessage(content=_IK_SYSTEM_PROMPT), *state["messages"]]
        )
        tool_calls = list(getattr(cevap, "tool_calls", None) or [])
        onay_gerekli = any(tc.get("name") in YAZMA_ARACLARI for tc in tool_calls)
        return {
            "messages": [cevap],
            "onay_gerekli": onay_gerekli,
            "onay_durumu": "bekliyor" if onay_gerekli else state.get("onay_durumu"),
        }

    async def genel_agent(state: AgentState) -> dict[str, Any]:
        cevap = await llm.ainvoke(
            [SystemMessage(content=_GENEL_SYSTEM_PROMPT), *state["messages"]]
        )
        return {
            "messages": [cevap],
            "onay_gerekli": False,
            "onay_durumu": None,
        }

    async def insan_onayi(state: AgentState) -> dict[str, Any]:
        tool_calls = _son_ai_tool_cagrilari(state["messages"])
        yazma_cagrilari = [
            {"arac": tc.get("name"), "argumanlar": tc.get("args", {})}
            for tc in tool_calls
            if tc.get("name") in YAZMA_ARACLARI
        ]
        ozet_satirlar = [
            f"- {c['arac']}({json.dumps(c['argumanlar'], ensure_ascii=False)})"
            for c in yazma_cagrilari
        ]
        onay_istegi: dict[str, Any] = {
            "tip": "yazma_onayi",
            "islemler": yazma_cagrilari,
            "mesaj": (
                "Aşağıdaki veri değiştirme işlemini yürütmek için onayınız gerekiyor:\n"
                + "\n".join(ozet_satirlar)
                + "\nOnaylıyor musunuz? (evet / hayır)"
            ),
        }

        kullanici_karari = interrupt(onay_istegi)
        onaylandi = _onay_kararini_coz(kullanici_karari)

        if onaylandi:
            return {
                "onay_durumu": "onaylandi",
                "bekleyen_onay_istegi": None,
            }

        # Reddedildiğinde konuşma geçmişi bütünlüğü için her tool_call_id'ye ToolMessage ekle
        iptal_mesajlari: list[Any] = [
            ToolMessage(
                tool_call_id=str(tc.get("id", "iptal")),
                name=str(tc.get("name", "bilinmeyen")),
                content="İşlem kullanıcı tarafından onaylanmadığı için iptal edildi.",
            )
            for tc in tool_calls
        ]
        iptal_mesajlari.append(
            AIMessage(
                content=(
                    "İsteğiniz üzerine veri değiştirme işlemi iptal edildi; "
                    "herhangi bir kayıt güncellenmedi."
                )
            )
        )
        return {
            "messages": iptal_mesajlari,
            "onay_durumu": "reddedildi",
            "onay_gerekli": False,
            "bekleyen_onay_istegi": None,
        }

    async def tool_calistir(state: AgentState) -> dict[str, Any]:
        tool_calls = _son_ai_tool_cagrilari(state["messages"])
        sonuc_mesajlari: list[ToolMessage] = []

        for tc in tool_calls:
            arac_adi = str(tc.get("name", ""))
            arac_id = str(tc.get("id", ""))
            # Küçük açık kaynak modellerin isteğe bağlı alanlara null veya boş string göndermesini temizle
            argumanlar = {
                k: v
                for k, v in (tc.get("args") or {}).items()
                if v is not None and not (isinstance(v, str) and not v.strip())
            }
            arac = tum_araclar_haritasi.get(arac_adi)

            if arac is None:
                return {
                    "son_tool_basarisiz": True,
                    "son_hata": f"'{arac_adi}' adlı araç bulunamadı.",
                }

            try:
                cikti = await arac.ainvoke(argumanlar)
                icerik = (
                    cikti
                    if isinstance(cikti, str)
                    else json.dumps(cikti, ensure_ascii=False, default=str)
                )
                sonuc_mesajlari.append(
                    ToolMessage(tool_call_id=arac_id, name=arac_adi, content=icerik)
                )
            except Exception as exc:  # noqa: BLE001
                hata_metni = str(exc) or exc.__class__.__name__
                # Deterministik yetki/doğrulama hatalarını yeniden denemeden ajana bildir
                if _is_kurali_hatasi_mi(hata_metni):
                    sonuc_mesajlari.append(
                        ToolMessage(
                            tool_call_id=arac_id,
                            name=arac_adi,
                            content=f"HATA: {hata_metni}",
                            status="error",
                        )
                    )
                    continue

                logger.warning(
                    "Araç yürütme hatası (%s, deneme=%d): %s",
                    arac_adi,
                    state["yeniden_deneme_sayisi"],
                    hata_metni,
                )
                return {
                    "son_tool_basarisiz": True,
                    "son_hata": f"{arac_adi} hatası: {hata_metni}",
                }

        return {
            "messages": sonuc_mesajlari,
            "son_tool_basarisiz": False,
            "son_hata": None,
            "yeniden_deneme_sayisi": 0,
            "onay_gerekli": False,
        }

    async def hata_yeniden_dene(state: AgentState) -> dict[str, Any]:
        yeni_sayac = state["yeniden_deneme_sayisi"] + 1
        logger.info(
            "Tool hatası sonrası yeniden deneme değerlendirmesi: %d / %d",
            yeni_sayac,
            max_tool_retries,
        )
        return {"yeniden_deneme_sayisi": yeni_sayac}

    async def hata_geri_donus(state: AgentState) -> dict[str, Any]:
        tool_calls = _son_ai_tool_cagrilari(state["messages"])
        hata_detay = state.get("son_hata") or "Bilinmeyen araç hatası"

        mesajlar: list[Any] = [
            ToolMessage(
                tool_call_id=str(tc.get("id", "hata")),
                name=str(tc.get("name", "bilinmeyen")),
                content=f"Araç {max_tool_retries} yeniden deneme sonunda başarısız oldu: {hata_detay}",
                status="error",
            )
            for tc in tool_calls
        ]
        mesajlar.append(
            AIMessage(
                content=(
                    f"Üzgünüm, işleminiz sırasında ilgili arka uç servisine ulaşırken "
                    f"hata oluştu ve {max_tool_retries} kez yeniden denenmesine rağmen "
                    f"tamamlanamadı ({hata_detay}). Lütfen servis durumunu kontrol edip "
                    "kısa süre sonra tekrar deneyin."
                )
            )
        )
        return {
            "messages": mesajlar,
            "son_tool_basarisiz": False,
        }

    # --- Koşullu yönlendirme fonksiyonları ---
    def router_sonrasi(state: AgentState) -> Literal["envanter_agent", "ik_agent", "genel_agent"]:
        secim = state.get("secilen_ajan")
        if secim == "envanter":
            return "envanter_agent"
        if secim == "ik":
            return "ik_agent"
        return "genel_agent"

    def ajan_sonrasi(state: AgentState) -> Literal["insan_onayi", "tool_calistir", "__end__"]:
        tool_calls = _son_ai_tool_cagrilari(state["messages"])
        if not tool_calls:
            return END
        if state.get("onay_gerekli"):
            return "insan_onayi"
        return "tool_calistir"

    def onay_sonrasi(state: AgentState) -> Literal["tool_calistir", "__end__"]:
        if state.get("onay_durumu") == "onaylandi":
            return "tool_calistir"
        return END

    def tool_sonrasi(
        state: AgentState,
    ) -> Literal["hata_yeniden_dene", "envanter_agent", "ik_agent"]:
        if state.get("son_tool_basarisiz"):
            return "hata_yeniden_dene"
        if state.get("secilen_ajan") == "ik":
            return "ik_agent"
        return "envanter_agent"

    def yeniden_deneme_sonrasi(
        state: AgentState,
    ) -> Literal["tool_calistir", "hata_geri_donus"]:
        if state["yeniden_deneme_sayisi"] <= max_tool_retries:
            return "tool_calistir"
        return "hata_geri_donus"

    # --- StateGraph kurulumu ---
    builder = StateGraph(AgentState)
    builder.add_node("supervisor_router", supervisor_router)
    builder.add_node("envanter_agent", envanter_agent)
    builder.add_node("ik_agent", ik_agent)
    builder.add_node("genel_agent", genel_agent)
    builder.add_node("insan_onayi", insan_onayi)
    builder.add_node("tool_calistir", tool_calistir)
    builder.add_node("hata_yeniden_dene", hata_yeniden_dene)
    builder.add_node("hata_geri_donus", hata_geri_donus)

    builder.add_edge(START, "supervisor_router")
    builder.add_conditional_edges(
        "supervisor_router",
        router_sonrasi,
        {
            "envanter_agent": "envanter_agent",
            "ik_agent": "ik_agent",
            "genel_agent": "genel_agent",
        },
    )
    builder.add_conditional_edges(
        "envanter_agent",
        ajan_sonrasi,
        {
            "insan_onayi": "insan_onayi",
            "tool_calistir": "tool_calistir",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "ik_agent",
        ajan_sonrasi,
        {
            "insan_onayi": "insan_onayi",
            "tool_calistir": "tool_calistir",
            END: END,
        },
    )
    builder.add_edge("genel_agent", END)

    builder.add_conditional_edges(
        "insan_onayi",
        onay_sonrasi,
        {
            "tool_calistir": "tool_calistir",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "tool_calistir",
        tool_sonrasi,
        {
            "hata_yeniden_dene": "hata_yeniden_dene",
            "envanter_agent": "envanter_agent",
            "ik_agent": "ik_agent",
        },
    )
    builder.add_conditional_edges(
        "hata_yeniden_dene",
        yeniden_deneme_sonrasi,
        {
            "tool_calistir": "tool_calistir",
            "hata_geri_donus": "hata_geri_donus",
        },
    )
    builder.add_edge("hata_geri_donus", END)

    aktif_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=aktif_checkpointer)
