"""Faz 3: 180s timeout, Langfuse session_id gruplama ve 40 soruluk eval benchmark testleri."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage

from agents.config import AppConfig
from agents.llm import build_chat_model
from agents.observability import (
    LangfuseCallbackHandler,
    LangfuseSettings,
    build_langgraph_run_config,
    flush_langfuse_handler,
    load_langfuse_settings,
)
from eval.run_eval import (
    anahtar_bilgi_ile_cevap_degerlendir,
    llm_as_judge_degerlendir,
    markdown_raporu_olustur,
    saglayiciyi_degerlendir,
    tahmini_maliyet_hesapla,
    veri_setini_yukle,
)
from tests.test_agent_graph import SahteSohbetModeli


class _SahteLangfuseTrace:
    def __init__(self, kwargs: dict[str, Any]) -> None:
        self.kwargs = kwargs
        self.updates: list[dict[str, Any]] = []
        self.spans: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)

    def span(self, **kwargs: Any) -> _SahteLangfuseTrace:
        self.spans.append(kwargs)
        return self

    def generation(self, **kwargs: Any) -> _SahteLangfuseTrace:
        self.spans.append(kwargs)
        return self

    def end(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class _SahteLangfuseClient:
    def __init__(self) -> None:
        self.traceler: list[_SahteLangfuseTrace] = []
        self.flushed = False

    def trace(self, **kwargs: Any) -> _SahteLangfuseTrace:
        t = _SahteLangfuseTrace(kwargs)
        self.traceler.append(t)
        return t

    def flush(self) -> None:
        self.flushed = True


def test_llm_ve_cli_timeout_180_saniye(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ollama, Gemini ve CLI istemci zaman aşımı varsayılan olarak 180 saniye olmalıdır."""
    cfg = AppConfig()
    assert cfg.llm.timeout_seconds == 180.0

    cfg.llm.provider = "ollama"
    ollama_model = build_chat_model(cfg)
    assert ollama_model.client_kwargs["timeout"] == 180.0

    cfg.llm.provider = "gemini"
    monkeypatch.setenv("GEMINI_API_KEY", "test-sahte-anahtar")
    gemini_model = build_chat_model(cfg)
    assert gemini_model.timeout == 180.0

    cli_kaynak = Path("agents/cli.py").read_text(encoding="utf-8")
    assert "timeout=180.0" in cli_kaynak


def test_langfuse_cloud_ve_yerel_otomatik_secimi(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cloud anahtarları varsa Cloud, yoksa yerel Docker Langfuse, kapalıysa disabled seçilmelidir."""
    for var in (
        "LANGFUSE_ENABLED",
        "LANGFUSE_CLOUD_PUBLIC_KEY",
        "LANGFUSE_CLOUD_SECRET_KEY",
        "LANGFUSE_CLOUD_HOST",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "LANGFUSE_BASE_URL",
        "LANGFUSE_LOCAL_HOST",
        "LANGFUSE_LOCAL_PUBLIC_KEY",
        "LANGFUSE_LOCAL_SECRET_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("LANGFUSE_CLOUD_PUBLIC_KEY", "pk-lf-cloud-test")
    monkeypatch.setenv("LANGFUSE_CLOUD_SECRET_KEY", "sk-lf-cloud-test")
    cloud_cfg = load_langfuse_settings()
    assert cloud_cfg.enabled is True
    assert cloud_cfg.mode == "cloud"
    assert cloud_cfg.host == "https://cloud.langfuse.com"

    monkeypatch.delenv("LANGFUSE_CLOUD_PUBLIC_KEY")
    monkeypatch.delenv("LANGFUSE_CLOUD_SECRET_KEY")
    monkeypatch.setenv("LANGFUSE_LOCAL_HOST", "http://langfuse:3000")
    local_cfg = load_langfuse_settings()
    assert local_cfg.enabled is True
    assert local_cfg.mode == "local"
    assert local_cfg.host == "http://langfuse:3000"

    monkeypatch.setenv("LANGFUSE_ENABLED", "false")
    disabled_cfg = load_langfuse_settings()
    assert disabled_cfg.enabled is False
    assert disabled_cfg.mode == "disabled"

    run_cfg, handler = build_langgraph_run_config(
        thread_id="oturum-xyz",
        user_id="test@ornek-kurum.local",
        rol="yetkili",
        settings=LangfuseSettings(enabled=False, mode="disabled"),
    )
    assert handler is None
    assert run_cfg["configurable"]["thread_id"] == "oturum-xyz"
    flush_langfuse_handler(handler)


def test_langfuse_trace_session_id_ile_gruplanir() -> None:
    """Aynı session_id ile yapılan çoklu turlar Langfuse'ta aynı session_id ile eşleşmelidir."""
    sahte_client = _SahteLangfuseClient()
    for tur in (1, 2):
        handler = LangfuseCallbackHandler(
            client=sahte_client,
            session_id="oturum-grup-42",
            user_id="ayse@ornek-kurum.local",
            tags=[f"tur:{tur}"],
            trace_name="kurumsal-agentic-asistan",
        )
        run_id = uuid4()
        handler.on_chain_start({"name": "graph"}, {"message": f"tur-{tur}"}, run_id=run_id)
        handler.on_chain_end({"yanit": "ok"}, run_id=run_id)
        flush_langfuse_handler(handler)

    assert len(sahte_client.traceler) == 2
    assert all(t.kwargs["session_id"] == "oturum-grup-42" for t in sahte_client.traceler)
    assert sahte_client.flushed is True


def test_eval_dataset_40_soru_edge_case_ve_anahtar_bilgiler() -> None:
    """eval/dataset.json 40 soru, edge-case kategorisi ve anahtar bilgi listesi içermelidir."""
    kayitlar = veri_setini_yukle("eval/dataset.json")
    assert len(kayitlar) == 40

    ajanlar = {k["beklenen_agent"] for k in kayitlar}
    assert ajanlar == {"envanter", "ik", "genel"}

    edge_cases = [k for k in kayitlar if k.get("kategori") == "zor_belirsiz_edge_case"]
    assert len(edge_cases) >= 5

    toollar = {k["beklenen_tool"] for k in kayitlar}
    assert {
        "stok_sorgula",
        "kritik_stok_listele",
        "stok_hareketi_ekle",
        "depo_ozeti",
        "izin_bakiyesi_sorgula",
        "izin_talebi_olustur",
        "politika_ara",
        None,
    }.issubset(toollar)

    for k in kayitlar:
        assert k["soru"].strip()
        assert k["beklenen_cevap"].strip()
        assert isinstance(k.get("beklenen_anahtar_bilgiler"), list)
        assert len(k["beklenen_anahtar_bilgiler"]) >= 2


async def test_eval_cevap_dogrulugu_anahtar_bilgi_llm_judge_ve_sonuclar_md(tmp_path: Path) -> None:
    """Anahtar bilgi kontrolü, LLM-as-Judge ve `eval/sonuclar.md` raporu doğru çalışmalıdır."""
    dogru, skor = anahtar_bilgi_ile_cevap_degerlendir(
        gercek_cevap="1-5 yıl 14 gün, 6-10 yıl 20 gün ve 11+ yıl 26 iş günü yıllık izin verilir.",
        beklenen_cevap="14, 20, 26 gün",
        anahtar_bilgiler=["14", "20", "26"],
    )
    assert dogru is True
    assert skor == 1.0

    yanlis, dusuk_skor = anahtar_bilgi_ile_cevap_degerlendir(
        gercek_cevap="Bu konuda bilgim yok.",
        beklenen_cevap="14, 20, 26 gün",
        anahtar_bilgiler=["14", "20", "26"],
    )
    assert yanlis is False
    assert dusuk_skor == 0.0

    judge = SahteSohbetModeli(
        handler=lambda _m: AIMessage(content='{"dogru": true, "gerekce": "Tam eşleşme"}'),
    )
    j_dogru, j_skor = await llm_as_judge_degerlendir(
        judge_llm=judge,
        soru="Yıllık izin kaç gündür?",
        beklenen_cevap="14, 20, 26 gün",
        gercek_cevap="Kıdeme göre 14, 20 ve 26 iş günüdür.",
    )
    assert j_dogru is True
    assert j_skor == 1.0

    kayitlar = veri_setini_yukle("eval/dataset.json")[:8]
    cfg = AppConfig()
    ollama_ozet = await saglayiciyi_degerlendir(
        saglayici="ollama",
        kayitlar=kayitlar,
        cfg=cfg,
        mode="mock",
    )
    gemini_ozet = await saglayiciyi_degerlendir(
        saglayici="gemini",
        kayitlar=kayitlar,
        cfg=cfg,
        mode="mock",
        use_llm_judge=True,
    )

    assert ollama_ozet.agent_dogruluk_orani == 100.0
    assert ollama_ozet.tool_dogruluk_orani == 100.0
    assert ollama_ozet.cevap_dogruluk_orani == 100.0
    assert gemini_ozet.cevap_dogruluk_orani == 100.0
    assert ollama_ozet.tahmini_maliyet_usd == 0.0
    assert gemini_ozet.tahmini_maliyet_usd > 0.0
    assert tahmini_maliyet_hesapla(
        saglayici="gemini",
        model_adi="gemini-2.5-flash",
        girdi_token=1_000_000,
        cikti_token=1_000_000,
    ) == pytest.approx(0.75)

    rapor = markdown_raporu_olustur([ollama_ozet, gemini_ozet], dataset_sayisi=len(kayitlar))
    rapor_yolu = tmp_path / "sonuclar.md"
    rapor_yolu.write_text(rapor, encoding="utf-8")

    icerik = rapor_yolu.read_text(encoding="utf-8")
    assert "Doğru Agent (%)" in icerik
    assert "Doğru Tool (%)" in icerik
    assert "Cevap Doğruluğu (%)" in icerik
    assert "Ort. Gecikme (sn)" in icerik
    assert "Tahmini Maliyet ($)" in icerik

    readme_metin = Path("README.md").read_text(encoding="utf-8")
    assert "## Bilinen Sınırlamalar" in readme_metin
    assert "```mermaid" in readme_metin
