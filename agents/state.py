"""LangGraph Supervisor/Router mimarisi için açık State şeması ve sabitler."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

AjanTuru = Literal["envanter", "ik", "genel"]
OnayDurumu = Literal["bekliyor", "onaylandi", "reddedildi"]

# Çalıştırılmadan önce insan onayı (human-in-the-loop) gerektiren veri yazma araçları
YAZMA_ARACLARI: frozenset[str] = frozenset(
    {
        "stok_hareketi_ekle",
        "izin_talebi_olustur",
    }
)


class AgentState(TypedDict):
    """Kurumsal Agentic Asistan LangGraph durum (state) şeması."""

    messages: Annotated[list[AnyMessage], add_messages]
    secilen_ajan: AjanTuru | None
    yonlendirme_gerekcesi: str
    kullanici_rolu: str
    onay_gerekli: bool
    onay_durumu: OnayDurumu | None
    bekleyen_onay_istegi: dict[str, Any] | None
    yeniden_deneme_sayisi: int
    son_tool_basarisiz: bool
    son_hata: str | None
