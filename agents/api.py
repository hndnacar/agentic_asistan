"""Kurumsal Agentic Asistan FastAPI `/chat` servisi.

Oturum kimliği (`session_id`) ile LangGraph konuşma hafızasını (checkpointer) korur,
veri yazma işlemlerinde human-in-the-loop onay akışını yönetir ve `config.yaml`
üzerinden Ollama veya Gemini LLM sağlayıcısını kullanır.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import aiosqlite
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from agents.config import AppConfig, load_config
from agents.graph import build_agent_graph
from agents.llm import build_chat_model
from agents.mcp_tools import load_mcp_tools
from agents.observability import (
    build_langgraph_run_config,
    flush_langfuse_handler,
    load_langfuse_settings,
)
from agents.rag import PolitikaRAGDeposu, create_politika_ara_tool
from servers.common.auth import create_access_token, load_jwt_settings

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatRequest(BaseModel):
    """`/chat` uç noktasına gönderilen sohbet veya onay isteği."""

    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Konuşma hafızası (checkpointer thread_id) için oturum kimliği.",
    )
    message: str | None = Field(
        default=None,
        description="Kullanıcı mesajı. Onay yanıtı gönderilirken isteğe bağlıdır.",
    )
    rol: Literal["standart", "yetkili"] = Field(
        default="standart",
        description="MCP sunucularına gönderilecek JWT rolü ('standart' veya 'yetkili').",
    )
    kullanici: str = Field(
        default="api.kullanici@ornek-kurum.local",
        description="JWT 'sub' alanına yazılacak kurgusal kullanıcı kimliği.",
    )
    onay: bool | None = Field(
        default=None,
        description="Bekleyen bir human-in-the-loop yazma onayı varsa True/False kararı.",
    )


class ChatResponse(BaseModel):
    """`/chat` uç noktasından dönen yapılandırılmış yanıt."""

    session_id: str
    durum: Literal["tamamlandi", "onay_bekliyor"]
    secilen_ajan: str | None = None
    kullanilan_araclar: list[str] = Field(default_factory=list)
    yanit: str
    onay_istegi: dict[str, Any] | None = None


def _son_tur_araclari(messages: list[Any]) -> list[str]:
    """Son kullanıcı mesajından sonra çağrılmış benzersiz araç adlarını sırayla döner."""
    son_human_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            son_human_idx = idx
            break
    ilgili_mesajlar = messages[son_human_idx + 1 :] if son_human_idx >= 0 else messages
    araclar: list[str] = []
    for msg in ilgili_mesajlar:
        if isinstance(msg, AIMessage):
            for tc in getattr(msg, "tool_calls", None) or []:
                ad = tc.get("name")
                if ad and str(ad) not in araclar:
                    araclar.append(str(ad))
    return araclar


def _metin_cikar(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(p.get("text", p)) if isinstance(p, dict) else str(p) for p in content
        )
    return str(content)


def _son_ai_yaniti(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            return _metin_cikar(msg.content)
    return ""


def _bekleyen_kesinti_bilgisi(state_snapshot: Any) -> dict[str, Any] | None:
    """LangGraph durum anlık görüntüsünde bekleyen `interrupt` varsa bilgisini döner."""
    for task in getattr(state_snapshot, "tasks", ()) or ():
        interrupts = getattr(task, "interrupts", ()) or ()
        if interrupts:
            val = interrupts[0].value
            return val if isinstance(val, dict) else {"mesaj": str(val)}
    return None


def _mesajdan_onay_coz(onay: bool | None, message: str | None) -> bool | None:
    if onay is not None:
        return onay
    if not message:
        return None
    kucuk = message.strip().lower()
    if kucuk in {"evet", "e", "onay", "onayla", "onaylıyorum", "yes", "y"}:
        return True
    if kucuk in {"hayır", "hayir", "h", "iptal", "reddet", "no", "n"}:
        return False
    return None


class AgentRuntime:
    """Rol bazlı derlenmiş LangGraph örneklerini ve ortak checkpointer/RAG deposunu yönetir."""

    def __init__(
        self,
        *,
        config: AppConfig,
        injected_graph: CompiledStateGraph | None = None,
    ) -> None:
        self.config = config
        self._injected_graph = injected_graph
        self._conn: aiosqlite.Connection | None = None
        self._checkpointer: AsyncSqliteSaver | None = None
        self._graphs_by_key: dict[str, CompiledStateGraph] = {}
        self._rag_depo = PolitikaRAGDeposu(
            docs_dir=config.rag.docs_dir,
            index_dir=config.rag.index_dir,
            embedding_model=config.rag.embedding_model,
            ollama_base_url=config.rag.ollama_base_url,
            chunk_size=config.rag.chunk_size,
            chunk_overlap=config.rag.chunk_overlap,
            top_k=config.rag.top_k,
        )
        self._politika_tool = create_politika_ara_tool(self._rag_depo)

    async def start(self) -> None:
        if self._injected_graph is not None:
            return
        db_path = Path(self.config.graph.checkpoint_db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(db_path))
        self._checkpointer = AsyncSqliteSaver(self._conn)
        await self._checkpointer.setup()

        # Başlangıçta Ollama embedding erişilebilirse FAISS indeksini önceden ısıt
        try:
            self._rag_depo.indeks_olustur_veya_yukle()
            logger.info("FAISS İK politika indeksi başlangıçta başarıyla hazırlandı.")
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "FAISS indeksi başlangıçta oluşturulamadı (ilk politika_ara çağrısında tekrar denenecek): %s",
                exc,
            )

    async def stop(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def get_graph(
        self,
        *,
        rol: str,
        kullanici: str,
        explicit_bearer: str | None = None,
    ) -> CompiledStateGraph:
        if self._injected_graph is not None:
            return self._injected_graph

        cache_key = explicit_bearer or f"{rol}:{kullanici}"
        if cache_key in self._graphs_by_key:
            return self._graphs_by_key[cache_key]

        jwt_settings = load_jwt_settings()
        token = explicit_bearer or create_access_token(
            sub=kullanici,
            rol=rol,
            settings=jwt_settings,
        )
        llm = build_chat_model(self.config)
        mcp_bundle = await load_mcp_tools(self.config, bearer_token=token)
        graph = build_agent_graph(
            llm=llm,
            envanter_tools=mcp_bundle.envanter_tools,
            ik_tools=mcp_bundle.ik_tools,
            politika_ara_tool=self._politika_tool,
            checkpointer=self._checkpointer,
            max_tool_retries=self.config.graph.max_tool_retries,
        )
        self._graphs_by_key[cache_key] = graph
        return graph


def create_app(
    *,
    config: AppConfig | None = None,
    injected_graph: CompiledStateGraph | None = None,
) -> FastAPI:
    """FastAPI uygulamasını oluşturur (testler için enjekte edilebilir graph destekler)."""
    aktif_config = config or load_config()
    runtime = AgentRuntime(config=aktif_config, injected_graph=injected_graph)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await runtime.start()
        try:
            yield
        finally:
            await runtime.stop()

    app = FastAPI(
        title="Kurumsal Agentic Asistan API",
        version="0.3.0",
        description=(
            "LangGraph Supervisor/Router, Envanter & İK MCP araçları, FAISS/Ollama RAG, "
            "Human-in-the-Loop onay akışı ve statik web sohbet arayüzü sunan kurumsal API."
        ),
        lifespan=lifespan,
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def web_ui() -> FileResponse:
        index_dosyasi = STATIC_DIR / "index.html"
        if not index_dosyasi.exists():
            raise HTTPException(status_code=404, detail="Web arayüzü dosyası bulunamadı.")
        return FileResponse(index_dosyasi)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        aktif_model = (
            aktif_config.llm.ollama.model
            if aktif_config.llm.provider == "ollama"
            else aktif_config.llm.gemini.model
        )
        lf_settings = load_langfuse_settings()
        return {
            "status": "ok",
            "service": "agent-api",
            "llm_provider": aktif_config.llm.provider,
            "llm_model": aktif_model,
            "llm_timeout_seconds": aktif_config.llm.timeout_seconds,
            "rag_embedding_model": aktif_config.rag.embedding_model,
            "mcp_envanter_url": aktif_config.mcp.envanter_url,
            "mcp_ik_url": aktif_config.mcp.ik_url,
            "langfuse_mode": lf_settings.mode,
            "langfuse_host": lf_settings.host,
        }

    @app.post("/chat", response_model=ChatResponse)
    async def chat(
        request: ChatRequest,
        authorization: str | None = Header(default=None),
    ) -> ChatResponse:
        explicit_bearer: str | None = None
        if authorization and authorization.lower().startswith("bearer "):
            explicit_bearer = authorization[7:].strip()

        try:
            graph = await runtime.get_graph(
                rol=request.rol,
                kullanici=request.kullanici,
                explicit_bearer=explicit_bearer,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Agent çalışma ortamı başlatılamadı: {exc}",
            ) from exc

        lf_settings = load_langfuse_settings() if injected_graph is None else None
        thread_config, lf_handler = build_langgraph_run_config(
            thread_id=request.session_id,
            user_id=request.kullanici,
            rol=request.rol,
            tags=[f"provider:{aktif_config.llm.provider}"],
            settings=lf_settings,
        )
        if injected_graph is not None:
            lf_handler = None
            thread_config = {"configurable": {"thread_id": request.session_id}}

        mevcut_durum = await graph.aget_state(thread_config)
        bekleyen_onay = _bekleyen_kesinti_bilgisi(mevcut_durum)

        try:
            if bekleyen_onay is not None:
                karar = _mesajdan_onay_coz(request.onay, request.message)
                if karar is None:
                    return ChatResponse(
                        session_id=request.session_id,
                        durum="onay_bekliyor",
                        secilen_ajan=mevcut_durum.values.get("secilen_ajan"),
                        yanit=(
                            bekleyen_onay.get("mesaj", "Onayınız bekleniyor.")
                            + "\nLütfen 'evet' veya 'hayır' ile yanıtlayın "
                            "(veya onay: true/false gönderin)."
                        ),
                        onay_istegi=bekleyen_onay,
                    )
                await graph.ainvoke(Command(resume={"onay": karar}), config=thread_config)
            else:
                if not request.message or not request.message.strip():
                    raise HTTPException(
                        status_code=422,
                        detail="Yeni bir mesaj başlatmak için 'message' alanı boş bırakılamaz.",
                    )
                await graph.ainvoke(
                    {
                        "messages": [HumanMessage(content=request.message.strip())],
                        "kullanici_rolu": request.rol,
                    },
                    config=thread_config,
                )
        finally:
            flush_langfuse_handler(lf_handler)

        yeni_durum = await graph.aget_state(thread_config)
        yeni_onay = _bekleyen_kesinti_bilgisi(yeni_durum)
        secilen_ajan = yeni_durum.values.get("secilen_ajan")
        mesaj_listesi = yeni_durum.values.get("messages", [])
        kullanilan_araclar = _son_tur_araclari(mesaj_listesi)

        if yeni_onay is not None:
            return ChatResponse(
                session_id=request.session_id,
                durum="onay_bekliyor",
                secilen_ajan=secilen_ajan,
                kullanilan_araclar=kullanilan_araclar,
                yanit=str(yeni_onay.get("mesaj", "İşlem için onayınız bekleniyor.")),
                onay_istegi=yeni_onay,
            )

        yanit = _son_ai_yaniti(mesaj_listesi)
        return ChatResponse(
            session_id=request.session_id,
            durum="tamamlandi",
            secilen_ajan=secilen_ajan,
            kullanilan_araclar=kullanilan_araclar,
            yanit=yanit,
            onay_istegi=None,
        )

    return app


app = create_app()


def main() -> None:
    host = os.getenv("AGENT_API_HOST", "0.0.0.0")
    port = int(os.getenv("AGENT_API_PORT", "8000"))
    uvicorn.run("agents.api:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
