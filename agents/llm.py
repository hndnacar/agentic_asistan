"""config.yaml seçimine göre Ollama veya Gemini sohbet modelini üreten fabrika."""

from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

from agents.config import AppConfig

DEFAULT_LLM_TIMEOUT_SECONDS = 180.0


def build_chat_model(config: AppConfig) -> BaseChatModel:
    """`config.llm.provider` değerine göre Ollama veya Gemini `BaseChatModel` döner.

    - `ollama`: Yerel/host Ollama sunucusuna (`ChatOllama`) 180s zaman aşımıyla bağlanır.
    - `gemini`: `.env` içindeki `GEMINI_API_KEY` (veya `GOOGLE_API_KEY`) ile
      `ChatGoogleGenerativeAI` örneği oluşturur.
    """
    provider = config.llm.provider.lower().strip()
    timeout = float(getattr(config.llm, "timeout_seconds", DEFAULT_LLM_TIMEOUT_SECONDS))

    if provider == "ollama":
        return ChatOllama(
            model=config.llm.ollama.model,
            base_url=config.llm.ollama.base_url,
            temperature=config.llm.temperature,
            client_kwargs={"timeout": timeout},
        )

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key or not api_key.strip():
            raise ValueError(
                "Gemini sağlayıcısı seçili ancak API anahtarı bulunamadı. "
                "Lütfen .env dosyasında 'GEMINI_API_KEY' (veya 'GOOGLE_API_KEY') "
                "değişkenini tanımlayın."
            )
        return ChatGoogleGenerativeAI(
            model=config.llm.gemini.model,
            google_api_key=api_key.strip(),
            temperature=config.llm.temperature,
            timeout=timeout,
        )

    raise ValueError(
        f"Desteklenmeyen LLM sağlayıcısı: '{provider}'. "
        "config.yaml içinde 'ollama' veya 'gemini' seçilmelidir."
    )
