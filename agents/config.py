"""config.yaml ve .env üzerinden Agent katmanı yapılandırma yükleyici."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class OllamaConfig(BaseModel):
    model: str = "llama3.2:latest"
    base_url: str = "http://host.docker.internal:11434"


class GeminiConfig(BaseModel):
    model: str = "gemini-2.5-flash"


class LLMConfig(BaseModel):
    provider: Literal["ollama", "gemini"] = "ollama"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=180.0, ge=5.0, le=600.0)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)


class RAGConfig(BaseModel):
    docs_dir: str = "docs"
    index_dir: str = "data/faiss_index"
    embedding_model: str = "nomic-embed-text"
    ollama_base_url: str = "http://host.docker.internal:11434"
    chunk_size: int = Field(default=600, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)
    top_k: int = Field(default=4, ge=1, le=20)


class MCPConfig(BaseModel):
    envanter_url: str = "http://envanter:8001/mcp"
    ik_url: str = "http://ik:8002/mcp"


class GraphConfig(BaseModel):
    max_tool_retries: int = Field(default=2, ge=0, le=5)
    checkpoint_db_path: str = "data/checkpoints.db"


class AppConfig(BaseModel):
    """Tüm Agent katmanı yapılandırmasını tutan kök şema."""

    llm: LLMConfig = Field(default_factory=LLMConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """`config.yaml` dosyasını okur ve tanımlı ortam değişkenleriyle birleştirir."""
    load_dotenv()

    yol = Path(config_path or os.getenv("CONFIG_PATH", "config.yaml"))
    ham_veri: dict = {}
    if yol.exists():
        icerik = yaml.safe_load(yol.read_text(encoding="utf-8"))
        if isinstance(icerik, dict):
            ham_veri = icerik

    cfg = AppConfig.model_validate(ham_veri)

    # Ortam değişkeni geçersiz kılmaları (Docker / yerel çalıştırma esnekliği için)
    env_provider = os.getenv("LLM_PROVIDER")
    if env_provider:
        cfg.llm.provider = env_provider.strip().lower()  # type: ignore[assignment]

    if os.getenv("OLLAMA_MODEL"):
        cfg.llm.ollama.model = os.environ["OLLAMA_MODEL"].strip()
    if os.getenv("LLM_TIMEOUT_SECONDS"):
        cfg.llm.timeout_seconds = float(os.environ["LLM_TIMEOUT_SECONDS"].strip())
    if os.getenv("OLLAMA_BASE_URL"):
        base = os.environ["OLLAMA_BASE_URL"].strip()
        cfg.llm.ollama.base_url = base
        cfg.rag.ollama_base_url = base
    if os.getenv("RAG_OLLAMA_BASE_URL"):
        cfg.rag.ollama_base_url = os.environ["RAG_OLLAMA_BASE_URL"].strip()
    if os.getenv("RAG_EMBEDDING_MODEL"):
        cfg.rag.embedding_model = os.environ["RAG_EMBEDDING_MODEL"].strip()
    if os.getenv("GEMINI_MODEL"):
        cfg.llm.gemini.model = os.environ["GEMINI_MODEL"].strip()
    if os.getenv("ENVANTER_MCP_URL"):
        cfg.mcp.envanter_url = os.environ["ENVANTER_MCP_URL"].strip()
    if os.getenv("IK_MCP_URL"):
        cfg.mcp.ik_url = os.environ["IK_MCP_URL"].strip()
    if os.getenv("CHECKPOINT_DB_PATH"):
        cfg.graph.checkpoint_db_path = os.environ["CHECKPOINT_DB_PATH"].strip()

    return cfg
