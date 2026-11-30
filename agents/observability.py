"""Langfuse gözlemlenebilirlik (observability) entegrasyonu.

`.env` içinde Langfuse Cloud anahtarları tanımlıysa otomatik olarak Langfuse Cloud'a,
değilse yerel Docker Compose Langfuse servisine bağlanır.
- LangChain 1.x + Langfuse v2 (`langfuse/langfuse:2` ve Cloud) için resmi `langfuse.Langfuse`
  istemcisi üzerine kurulu `LangfuseCallbackHandler` ile her agent adımını, router seçimini,
  MCP/RAG tool çağrısını, token kullanımını, gecikmeyi ve hataları trace olarak kaydeder.
- Langfuse v3/v4/v5 SDK ortamlarında da `langfuse.langchain.CallbackHandler` ile uyumludur.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

logger = logging.getLogger(__name__)

DEFAULT_CLOUD_HOST = "https://cloud.langfuse.com"
DEFAULT_LOCAL_HOST = "http://localhost:3000"
DEFAULT_LOCAL_PUBLIC_KEY = "pk-lf-kurumsal-local"
DEFAULT_LOCAL_SECRET_KEY = "sk-lf-kurumsal-local"


@dataclass(frozen=True)
class LangfuseSettings:
    """Çözümlenmiş Langfuse bağlantı yapılandırması."""

    enabled: bool
    mode: Literal["cloud", "local", "disabled"]
    public_key: str | None = None
    secret_key: str | None = None
    host: str | None = None


def load_langfuse_settings() -> LangfuseSettings:
    """Ortam değişkenlerinden Langfuse Cloud veya yerel Docker ayarlarını otomatik seçer.

    Öncelik sırası:
    1. `LANGFUSE_ENABLED=false` ise izleme kapatılır (`disabled`).
    2. `LANGFUSE_CLOUD_PUBLIC_KEY` + `LANGFUSE_CLOUD_SECRET_KEY` doluysa `cloud`.
    3. `LANGFUSE_PUBLIC_KEY` + `LANGFUSE_SECRET_KEY` doluysa `LANGFUSE_HOST` adresine göre
       `cloud` (cloud.langfuse.com içeriyorsa) veya `local`.
    4. `LANGFUSE_LOCAL_HOST` veya `LANGFUSE_LOCAL_PUBLIC_KEY`/`SECRET_KEY` tanımlıysa
       yerel Docker Langfuse servisi (`local`).
    """
    load_dotenv()

    enabled_raw = os.getenv("LANGFUSE_ENABLED", "true").strip().lower()
    if enabled_raw in {"false", "0", "no", "off"}:
        return LangfuseSettings(enabled=False, mode="disabled")

    cloud_pk = os.getenv("LANGFUSE_CLOUD_PUBLIC_KEY", "").strip()
    cloud_sk = os.getenv("LANGFUSE_CLOUD_SECRET_KEY", "").strip()
    if cloud_pk and cloud_sk:
        cloud_host = os.getenv("LANGFUSE_CLOUD_HOST", DEFAULT_CLOUD_HOST).strip()
        return LangfuseSettings(
            enabled=True,
            mode="cloud",
            public_key=cloud_pk,
            secret_key=cloud_sk,
            host=cloud_host,
        )

    direct_pk = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    direct_sk = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if direct_pk and direct_sk:
        direct_host = (
            os.getenv("LANGFUSE_HOST")
            or os.getenv("LANGFUSE_BASE_URL")
            or DEFAULT_CLOUD_HOST
        ).strip()
        mode: Literal["cloud", "local"] = (
            "cloud" if "cloud.langfuse.com" in direct_host.lower() else "local"
        )
        return LangfuseSettings(
            enabled=True,
            mode=mode,
            public_key=direct_pk,
            secret_key=direct_sk,
            host=direct_host,
        )

    local_host = os.getenv("LANGFUSE_LOCAL_HOST", "").strip()
    local_pk = os.getenv("LANGFUSE_LOCAL_PUBLIC_KEY", "").strip()
    local_sk = os.getenv("LANGFUSE_LOCAL_SECRET_KEY", "").strip()
    if local_host or (local_pk and local_sk):
        return LangfuseSettings(
            enabled=True,
            mode="local",
            public_key=local_pk or DEFAULT_LOCAL_PUBLIC_KEY,
            secret_key=local_sk or DEFAULT_LOCAL_SECRET_KEY,
            host=local_host or DEFAULT_LOCAL_HOST,
        )

    return LangfuseSettings(enabled=False, mode="disabled")


def _guvenli_ozet(veri: Any, limit: int = 1200) -> Any:
    """Langfuse payload'larını JSON-serileştirilebilir ve kompakt tutar."""
    if veri is None or isinstance(veri, (bool, int, float)):
        return veri
    if isinstance(veri, str):
        return veri[:limit]
    if isinstance(veri, dict):
        return {str(k): _guvenli_ozet(v, limit=limit) for k, v in list(veri.items())[:20]}
    if isinstance(veri, (list, tuple)):
        return [_guvenli_ozet(item, limit=limit) for item in list(veri)[:20]]
    return str(veri)[:limit]


class LangfuseCallbackHandler(BaseCallbackHandler):
    """LangChain 1.x + LangGraph ile tam uyumlu resmi Langfuse v2 istemci callback'i."""

    def __init__(
        self,
        *,
        client: Any,
        session_id: str,
        user_id: str | None = None,
        tags: list[str] | None = None,
        trace_name: str = "kurumsal-agentic-asistan",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.client = client
        self._trace = client.trace(
            name=trace_name,
            session_id=session_id,
            user_id=user_id,
            tags=tags or [],
            metadata=metadata or {},
        )
        self._runs: dict[UUID, Any] = {}
        self._root_run_id: UUID | None = None

    def _parent_obs(self, parent_run_id: UUID | None) -> Any:
        if parent_run_id is not None and parent_run_id in self._runs:
            return self._runs[parent_run_id]
        return self._trace

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        ad = (
            kwargs.get("name")
            or (serialized or {}).get("name")
            or ((serialized or {}).get("id") or ["chain"])[-1]
        )
        if self._root_run_id is None and parent_run_id is None:
            self._root_run_id = run_id
            self._trace.update(input=_guvenli_ozet(inputs))
            self._runs[run_id] = self._trace
            return
        parent = self._parent_obs(parent_run_id)
        span = parent.span(
            name=str(ad),
            input=_guvenli_ozet(inputs),
            metadata=_guvenli_ozet(metadata or {}),
        )
        self._runs[run_id] = span

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        obs = self._runs.pop(run_id, None)
        if obs is None:
            return
        ozet = _guvenli_ozet(outputs)
        if run_id == self._root_run_id:
            self._trace.update(output=ozet)
        else:
            obs.end(output=ozet)

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        obs = self._runs.pop(run_id, None)
        if obs is None:
            return
        if run_id == self._root_run_id:
            self._trace.update(metadata={"error": str(error)})
        else:
            obs.end(level="ERROR", status_message=str(error))

    def on_chat_model_start(
        self,
        serialized: dict[str, Any] | None,
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        invocation_params: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        params = invocation_params or {}
        model = (
            params.get("model")
            or params.get("model_name")
            or (metadata or {}).get("ls_model_name")
            or (serialized or {}).get("name")
            or "llm"
        )
        parent = self._parent_obs(parent_run_id)
        gen = parent.generation(
            name=f"llm:{model}",
            model=str(model),
            input=_guvenli_ozet(messages),
            metadata=_guvenli_ozet(metadata or {}),
        )
        self._runs[run_id] = gen

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        gen = self._runs.pop(run_id, None)
        if gen is None:
            return
        cikti_metni = ""
        usage: dict[str, int] | None = None
        if response.generations and response.generations[0]:
            ilk = response.generations[0][0]
            msg = getattr(ilk, "message", None)
            cikti_metni = getattr(ilk, "text", "") or str(getattr(msg, "content", ""))
            um = getattr(msg, "usage_metadata", None) if msg is not None else None
            if isinstance(um, dict) and (um.get("input_tokens") or um.get("output_tokens")):
                in_tok = int(um.get("input_tokens", 0) or 0)
                out_tok = int(um.get("output_tokens", 0) or 0)
                usage = {"input": in_tok, "output": out_tok, "total": in_tok + out_tok}
            else:
                rm = getattr(msg, "response_metadata", None) if msg is not None else None
                if isinstance(rm, dict) and (
                    rm.get("prompt_eval_count") or rm.get("eval_count")
                ):
                    in_tok = int(rm.get("prompt_eval_count", 0) or 0)
                    out_tok = int(rm.get("eval_count", 0) or 0)
                    usage = {"input": in_tok, "output": out_tok, "total": in_tok + out_tok}

        gen.end(output=_guvenli_ozet(cikti_metni), usage=usage)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        gen = self._runs.pop(run_id, None)
        if gen is not None:
            gen.end(level="ERROR", status_message=str(error))

    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        inputs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        arac_adi = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        parent = self._parent_obs(parent_run_id)
        span = parent.span(
            name=f"tool:{arac_adi}",
            input=_guvenli_ozet(inputs if inputs is not None else input_str),
            metadata=_guvenli_ozet(metadata or {}),
        )
        self._runs[run_id] = span

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        span = self._runs.pop(run_id, None)
        if span is not None:
            span.end(output=_guvenli_ozet(output))

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        span = self._runs.pop(run_id, None)
        if span is not None:
            span.end(level="ERROR", status_message=str(error))

    def flush(self) -> None:
        self.client.flush()


def create_langfuse_handler(
    *,
    session_id: str,
    user_id: str | None = None,
    tags: list[str] | None = None,
    trace_name: str = "kurumsal-agentic-asistan",
    settings: LangfuseSettings | None = None,
) -> tuple[BaseCallbackHandler | None, dict[str, Any]]:
    """LangGraph çağrısı için Langfuse `CallbackHandler` ve izleme metadata sözlüğü üretir."""
    cfg = settings or load_langfuse_settings()
    if not cfg.enabled or not cfg.public_key or not cfg.secret_key or not cfg.host:
        return None, {}

    metadata: dict[str, Any] = {
        "langfuse_session_id": session_id,
        "session_id": session_id,
        "langfuse_mode": cfg.mode,
    }
    if user_id:
        metadata["langfuse_user_id"] = user_id
    if tags:
        metadata["langfuse_tags"] = tags

    # 1) Langfuse Python SDK v3/v4/v5 (langfuse.langchain mevcutsa — Cloud/v4+ sunucular)
    try:
        from langfuse import Langfuse
        from langfuse.langchain import CallbackHandler as CallbackHandlerV3

        Langfuse(
            public_key=cfg.public_key,
            secret_key=cfg.secret_key,
            host=cfg.host,
        )
        return CallbackHandlerV3(public_key=cfg.public_key), metadata
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse v3+ CallbackHandler başlatılamadı: %s", exc)

    # 2) Langfuse Python SDK v2 (langfuse/langfuse:2 ve Cloud ile tam uyumlu, LangChain 1.x native)
    try:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=cfg.public_key,
            secret_key=cfg.secret_key,
            host=cfg.host,
        )
        handler = LangfuseCallbackHandler(
            client=client,
            session_id=session_id,
            user_id=user_id,
            tags=tags or [],
            trace_name=trace_name,
            metadata=metadata,
        )
        return handler, metadata
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse v2 CallbackHandler başlatılamadı: %s", exc)
        return None, {}


def build_langgraph_run_config(
    *,
    thread_id: str,
    user_id: str | None = None,
    rol: str = "standart",
    tags: list[str] | None = None,
    trace_name: str = "kurumsal-agentic-asistan",
    settings: LangfuseSettings | None = None,
) -> tuple[dict[str, Any], BaseCallbackHandler | None]:
    """LangGraph `ainvoke` için checkpointer + Langfuse callback yapılandırmasını hazırlar."""
    birlesik_etiketler = list(dict.fromkeys([*(tags or []), f"rol:{rol}"]))
    handler, lf_meta = create_langfuse_handler(
        session_id=thread_id,
        user_id=user_id,
        tags=birlesik_etiketler,
        trace_name=trace_name,
        settings=settings,
    )

    run_config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "run_name": trace_name,
        "tags": birlesik_etiketler,
        "metadata": {"rol": rol, **lf_meta},
    }
    if handler is not None:
        run_config["callbacks"] = [handler]
    return run_config, handler


def flush_langfuse_handler(handler: BaseCallbackHandler | None) -> None:
    """Kuyruktaki Langfuse trace verilerini güvenli biçimde sunucuya gönderir."""
    if handler is None:
        return
    try:
        flush_fn = getattr(handler, "flush", None)
        if callable(flush_fn):
            flush_fn()
            return
        client = getattr(handler, "client", None) or getattr(handler, "langfuse", None)
        if client is not None and callable(getattr(client, "flush", None)):
            client.flush()
    except Exception as exc:  # noqa: BLE001
        logger.debug("Langfuse flush sırasında hata yoksayıldı: %s", exc)
