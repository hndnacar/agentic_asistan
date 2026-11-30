"""40 soruluk Kurumsal Agentic Asistan değerlendirme (benchmark) ve raporlama betiği.

Aynı 40 soruluk test setini (`eval/dataset.json`) hem **Ollama** (`llama3.2:latest`)
hem de **Gemini API** (`GEMINI_API_KEY` varsa, yoksa atlanabilir veya `--mock-missing`
ile simüle edilebilir) için çalıştırır; sonuçları hem terminale Markdown tablosu olarak
basar hem de `eval/sonuclar.md` dosyasına kaydeder.

Ölçülen metrikler:
- Doğru Agent Yönlendirme Oranı (%)
- Doğru Tool Seçimi Oranı (%)
- Cevap Doğruluğu (%) — Anahtar Bilgi Kontrolü veya `--llm-judge` (LLM-as-Judge)
- Ortalama Gecikme (sn)
- Toplam / Ortalama Token Kullanımı ve Tahmini Maliyet ($)

Kullanım örnekleri:
    python -m eval.run_eval
    python -m eval.run_eval --providers ollama gemini --llm-judge
    python -m eval.run_eval --mode mock --output eval/sonuclar.md
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import Field

from agents.config import AppConfig, load_config
from agents.graph import build_agent_graph
from agents.llm import build_chat_model
from agents.mcp_tools import load_mcp_tools
from agents.observability import build_langgraph_run_config, flush_langfuse_handler
from agents.rag import PolitikaRAGDeposu, create_politika_ara_tool
from servers.common.auth import create_access_token, load_jwt_settings
from servers.envanter.db import GECERLI_DEPOLAR, EnvanterRepository
from servers.envanter.seed import seed_envanter_db
from servers.ik.db import IKRepository
from servers.ik.seed import seed_ik_db

logger = logging.getLogger(__name__)

# 1 milyon token başına tahmini USD maliyetleri (yerel Ollama = $0)
MODEL_FIYAT_USD_1M: dict[str, tuple[float, float]] = {
    "ollama": (0.0, 0.0),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini": (0.15, 0.60),
}

_JUDGE_SYSTEM_PROMPT = """Sen bir Kurumsal Asistan değerlendirme hakemisin (LLM-as-Judge).
Verilen kullanıcı sorusu, beklenen cevap özeti ve asistanın ürettiği gerçek cevabı karşılaştır.
Gerçek cevap, beklenen anahtar bilgileri doğru ve çelişkisiz biçimde aktarıyorsa 1, aksi halde 0 ver.
YALNIZCA geçerli bir JSON nesnesi döndür:
{"dogru": true | false, "gerekce": "kısa açıklama"}"""


@dataclass
class SoruSonucu:
    """Tek bir değerlendirme sorusunun yürütme sonucu."""

    soru_id: str
    kategori: str
    soru: str
    beklenen_agent: str
    beklenen_tool: str | None
    tahmin_agent: str | None
    cagrilan_toollar: list[str]
    agent_dogru: bool
    tool_dogru: bool
    cevap_dogru: bool
    cevap_skoru: float
    degerlendirme_yontemi: Literal["anahtar_bilgi", "llm_as_judge"]
    gecikme_sn: float
    girdi_token: int
    cikti_token: int
    gercek_cevap: str = ""
    hata: str | None = None


@dataclass
class SaglayiciOzeti:
    """Bir LLM sağlayıcısı için toplulaştırılmış benchmark metrikleri."""

    saglayici: str
    model_adi: str
    durum: Literal["calistirildi", "atlandi", "simulasyon"]
    not_bilgisi: str = ""
    sonuclar: list[SoruSonucu] = field(default_factory=list)

    @property
    def toplam_soru(self) -> int:
        return len(self.sonuclar)

    @property
    def agent_dogruluk_orani(self) -> float:
        if not self.sonuclar:
            return 0.0
        return (sum(1 for s in self.sonuclar if s.agent_dogru) / len(self.sonuclar)) * 100.0

    @property
    def tool_dogruluk_orani(self) -> float:
        if not self.sonuclar:
            return 0.0
        return (sum(1 for s in self.sonuclar if s.tool_dogru) / len(self.sonuclar)) * 100.0

    @property
    def cevap_dogruluk_orani(self) -> float:
        if not self.sonuclar:
            return 0.0
        return (sum(1 for s in self.sonuclar if s.cevap_dogru) / len(self.sonuclar)) * 100.0

    @property
    def ortalama_gecikme_sn(self) -> float:
        if not self.sonuclar:
            return 0.0
        return sum(s.gecikme_sn for s in self.sonuclar) / len(self.sonuclar)

    @property
    def toplam_girdi_token(self) -> int:
        return sum(s.girdi_token for s in self.sonuclar)

    @property
    def toplam_cikti_token(self) -> int:
        return sum(s.cikti_token for s in self.sonuclar)

    @property
    def toplam_token(self) -> int:
        return self.toplam_girdi_token + self.toplam_cikti_token

    @property
    def ortalama_token(self) -> float:
        if not self.sonuclar:
            return 0.0
        return self.toplam_token / len(self.sonuclar)

    @property
    def tahmini_maliyet_usd(self) -> float:
        return tahmini_maliyet_hesapla(
            saglayici=self.saglayici,
            model_adi=self.model_adi,
            girdi_token=self.toplam_girdi_token,
            cikti_token=self.toplam_cikti_token,
        )


def tahmini_maliyet_hesapla(
    *,
    saglayici: str,
    model_adi: str,
    girdi_token: int,
    cikti_token: int,
) -> float:
    """Sağlayıcı/model bazında tahmini USD API maliyetini hesaplar."""
    if saglayici == "ollama":
        return 0.0
    in_fiyat, out_fiyat = MODEL_FIYAT_USD_1M.get(
        model_adi.lower(),
        MODEL_FIYAT_USD_1M.get(saglayici.lower(), (0.15, 0.60)),
    )
    return (girdi_token / 1_000_000.0) * in_fiyat + (cikti_token / 1_000_000.0) * out_fiyat


def _tr_normalizasyon(metin: str) -> str:
    ceviri = str.maketrans(
        {
            "İ": "i",
            "I": "i",
            "ı": "i",
            "Ş": "s",
            "ş": "s",
            "Ğ": "g",
            "ğ": "g",
            "Ü": "u",
            "ü": "u",
            "Ö": "o",
            "ö": "o",
            "Ç": "c",
            "ç": "c",
        }
    )
    return metin.translate(ceviri).lower()


def anahtar_bilgi_ile_cevap_degerlendir(
    *,
    gercek_cevap: str,
    beklenen_cevap: str,
    anahtar_bilgiler: list[str] | None = None,
) -> tuple[bool, float]:
    """Asistan yanıtını beklenen anahtar bilgiler üzerinden değerlendirir.

    Returns:
        (dogru_mu, eslesme_skoru_0_1)
    """
    temiz_cevap = _tr_normalizasyon(gercek_cevap or "")
    if not temiz_cevap.strip():
        return False, 0.0

    anahtarlar = [a.strip() for a in (anahtar_bilgiler or []) if a and a.strip()]
    if not anahtarlar:
        # Anahtar listesi yoksa beklenen cevaptaki anlamlı kelimeleri kullan
        anahtarlar = [
            k.strip(".,:;!?()[]{}\"'")
            for k in beklenen_cevap.split()
            if len(k.strip(".,:;!?()[]{}\"'")) >= 4
        ][:5]

    if not anahtarlar:
        return True, 1.0

    eslesen = sum(1 for a in anahtarlar if _tr_normalizasyon(a) in temiz_cevap)
    skor = eslesen / len(anahtarlar)
    return (skor >= 0.5), skor


async def llm_as_judge_degerlendir(
    *,
    judge_llm: BaseChatModel,
    soru: str,
    beklenen_cevap: str,
    gercek_cevap: str,
) -> tuple[bool, float]:
    """İsteğe bağlı LLM-as-Judge ile anlamsal cevap doğruluğunu puanlar."""
    prompt = (
        f"Kullanıcı Sorusu: {soru}\n"
        f"Beklenen Cevap Özeti: {beklenen_cevap}\n"
        f"Asistan Cevabı: {gercek_cevap}"
    )
    yanit = await judge_llm.ainvoke(
        [
            SystemMessage(content=_JUDGE_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
    )
    ham = str(yanit.content or "")
    eslesme = re.search(r"\{.*?\}", ham, flags=re.DOTALL)
    if eslesme:
        try:
            veri = json.loads(eslesme.group(0))
            dogru = bool(veri.get("dogru", False))
            return dogru, (1.0 if dogru else 0.0)
        except json.JSONDecodeError:
            pass
    dogru = "true" in ham.lower() or "1" in ham
    return dogru, (1.0 if dogru else 0.0)


def veri_setini_yukle(dataset_path: str | Path = "eval/dataset.json") -> list[dict[str, Any]]:
    """`eval/dataset.json` dosyasını okur ve temel alanları doğrular."""
    yol = Path(dataset_path)
    kayitlar = json.loads(yol.read_text(encoding="utf-8"))
    if not isinstance(kayitlar, list) or not kayitlar:
        raise ValueError(f"Geçersiz değerlendirme veri seti: {yol}")
    gerekli = {"soru", "beklenen_agent", "beklenen_tool", "beklenen_cevap"}
    for idx, k in enumerate(kayitlar, start=1):
        eksik = gerekli - set(k.keys())
        if eksik:
            raise ValueError(f"Soru #{idx} eksik alanlar içeriyor: {eksik}")
    return kayitlar


def _token_kullanimi_cikar(messages: list[Any], soru: str) -> tuple[int, int]:
    """AIMessage içindeki usage_metadata/response_metadata alanlarından token sayısını çıkarır."""
    girdi = 0
    cikti = 0
    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        usage = getattr(msg, "usage_metadata", None) or {}
        if isinstance(usage, dict) and (usage.get("input_tokens") or usage.get("output_tokens")):
            girdi += int(usage.get("input_tokens", 0) or 0)
            cikti += int(usage.get("output_tokens", 0) or 0)
            continue
        rm = getattr(msg, "response_metadata", None) or {}
        if isinstance(rm, dict):
            girdi += int(rm.get("prompt_eval_count", 0) or 0)
            cikti += int(rm.get("eval_count", 0) or 0)

    if girdi == 0 and cikti == 0:
        girdi = max(20, len(soru) // 4 + 120)
        ai_metin = " ".join(str(m.content) for m in messages if isinstance(m, AIMessage))
        cikti = max(15, len(ai_metin) // 4)
    return girdi, cikti


def _cagrilan_toollari_cikar(messages: list[Any]) -> list[str]:
    araclar: list[str] = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            for tc in getattr(msg, "tool_calls", None) or []:
                ad = tc.get("name")
                if ad and ad not in araclar:
                    araclar.append(str(ad))
    return araclar


def _son_ai_metni(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            return str(msg.content)
    return ""


def _tool_secimi_dogru_mu(beklenen_tool: str | None, cagrilanlar: list[str]) -> bool:
    if beklenen_tool is None:
        return len(cagrilanlar) == 0
    return beklenen_tool in cagrilanlar


class _YerelHashEmbeddings(Embeddings):
    """Çevrimdışı veya Ollama embedding modeli kurulu değilken kullanılan hafif FAISS embedding."""

    def __init__(self, boyut: int = 64) -> None:
        self.boyut = boyut

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.boyut
        for kelime in (k.strip(".,:;!?()[]{}\"'").lower() for k in text.split()):
            if len(kelime) > 2:
                idx = int(hashlib.md5(kelime.encode("utf-8")).hexdigest(), 16) % self.boyut
                vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        return [v / norm for v in vec] if norm > 0 else vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _yerel_degerlendirme_araclari_olustur(
    tmp_dir: Path,
    cfg: AppConfig,
    *,
    offline_embeddings: bool = False,
) -> tuple[list[BaseTool], list[BaseTool], BaseTool]:
    """İzole geçici SQLite DB'ler ve FAISS ile tüm Envanter/İK/RAG araçlarını oluşturur."""
    env_db = tmp_dir / "eval_envanter.db"
    ik_db = tmp_dir / "eval_ik.db"
    seed_envanter_db(env_db, kayit_sayisi=240, force=True)
    seed_ik_db(ik_db, force=True)
    env_repo = EnvanterRepository(env_db)
    ik_repo = IKRepository(ik_db)

    @tool("stok_sorgula")
    def stok_sorgula(
        urun_kodu: str | None = None,
        urun_adi: str | None = None,
        depo: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Ürün kodu, ürün adı veya depo bazında stok bilgisi sorgular."""
        if not any(v and v.strip() for v in (urun_kodu, urun_adi, depo)):
            raise ValueError("En az bir filtre belirtilmelidir.")
        if depo and depo.strip().upper() not in GECERLI_DEPOLAR:
            raise ValueError(f"Geçersiz depo kodu: '{depo}'.")
        return {
            "urunler": env_repo.stok_sorgula(
                urun_kodu=urun_kodu, urun_adi=urun_adi, depo=depo, limit=limit
            )
        }

    @tool("kritik_stok_listele")
    def kritik_stok_listele(
        depo: str | None = None,
        sadece_tukenenler: bool = False,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Kritik veya tükenen stoklu ürünleri listeler."""
        if depo and depo.strip().upper() not in GECERLI_DEPOLAR:
            raise ValueError(f"Geçersiz depo kodu: '{depo}'.")
        return {
            "kritik_urunler": env_repo.kritik_stok_listele(
                depo=depo, sadece_tukenenler=sadece_tukenenler, limit=limit
            )
        }

    @tool("stok_hareketi_ekle")
    def stok_hareketi_ekle(
        urun_kodu: str,
        hareket_tipi: Literal["giris", "cikis"],
        miktar: int,
        aciklama: str,
    ) -> dict[str, Any]:
        """Ürün için stok giriş veya çıkış hareketi kaydeder."""
        return env_repo.stok_hareketi_ekle(
            urun_kodu=urun_kodu,
            hareket_tipi=hareket_tipi,
            miktar=miktar,
            aciklama=aciklama,
            islem_yapan="eval@ornek-kurum.local",
        )

    @tool("depo_ozeti")
    def depo_ozeti(depo: str | None = None) -> dict[str, Any]:
        """Depo bazında toplam envanter özetini döner."""
        if depo and depo.strip().upper() not in GECERLI_DEPOLAR:
            raise ValueError(f"Geçersiz depo kodu: '{depo}'.")
        return {"depolar": env_repo.depo_ozeti(depo=depo)}

    @tool("izin_bakiyesi_sorgula")
    def izin_bakiyesi_sorgula(
        calisan_id: str | None = None,
        ad_soyad: str | None = None,
    ) -> dict[str, Any]:
        """Çalışanın izin bakiyelerini ve son taleplerini sorgular."""
        if not any(v and v.strip() for v in (calisan_id, ad_soyad)):
            raise ValueError("En az bir arama kriteri belirtilmelidir.")
        kayitlar = ik_repo.izin_bakiyesi_sorgula(calisan_id=calisan_id, ad_soyad=ad_soyad)
        if not kayitlar:
            raise LookupError("Arama kriterine uyan çalışan bulunamadı.")
        return {"calisanlar": kayitlar}

    @tool("izin_talebi_olustur")
    def izin_talebi_olustur(
        calisan_id: str,
        izin_turu: Literal["yillik", "mazeret", "hastalik"],
        baslangic_tarihi: str,
        bitis_tarihi: str,
        aciklama: str,
    ) -> dict[str, Any]:
        """Çalışan için yeni izin talebi oluşturur."""
        return ik_repo.izin_talebi_olustur(
            calisan_id=calisan_id,
            izin_turu=izin_turu,
            baslangic_tarihi=baslangic_tarihi,
            bitis_tarihi=bitis_tarihi,
            aciklama=aciklama,
            olusturan="eval@ornek-kurum.local",
        )

    if offline_embeddings:
        rag_depo = PolitikaRAGDeposu(
            docs_dir=Path(cfg.rag.docs_dir),
            index_dir=tmp_dir / "eval_faiss_local",
            embeddings=_YerelHashEmbeddings(),
        )
        rag_depo.indeks_olustur_veya_yukle()
    else:
        rag_depo = PolitikaRAGDeposu(
            docs_dir=Path(cfg.rag.docs_dir),
            index_dir=tmp_dir / "eval_faiss",
            embedding_model=cfg.rag.embedding_model,
            ollama_base_url=cfg.rag.ollama_base_url,
        )
        try:
            rag_depo.indeks_olustur_veya_yukle()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Ollama embedding erişilemedi, yerel FAISS fallback kullanılıyor: %s", exc
            )
            rag_depo = PolitikaRAGDeposu(
                docs_dir=Path(cfg.rag.docs_dir),
                index_dir=tmp_dir / "eval_faiss_local",
                embeddings=_YerelHashEmbeddings(),
            )
            rag_depo.indeks_olustur_veya_yukle()

    politika_tool = create_politika_ara_tool(rag_depo)
    return (
        [stok_sorgula, kritik_stok_listele, stok_hareketi_ekle, depo_ozeti],
        [izin_bakiyesi_sorgula, izin_talebi_olustur],
        politika_tool,
    )


class _SimulasyonChatModel(BaseChatModel):
    """`--mode mock` veya `--mock-missing` için çevrimdışı benchmark modeli."""

    kayit_haritasi: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @property
    def _llm_type(self) -> str:
        return "eval-simulasyon-llm"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _SimulasyonChatModel:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        sys_txt = str(messages[0].content) if messages else ""
        son_user = next(
            (str(m.content) for m in reversed(messages) if isinstance(m, HumanMessage)),
            "",
        )
        kayit = self.kayit_haritasi.get(son_user.strip(), {})
        beklenen_agent = str(kayit.get("beklenen_agent", "genel"))
        beklenen_tool = kayit.get("beklenen_tool")

        if "değerlendirme hakemisin" in sys_txt.lower():
            ai = AIMessage(content='{"dogru": true, "gerekce": "Simülasyon hakem onayı"}')
            return ChatResult(generations=[ChatGeneration(message=ai)])

        if "yönlendiricisisin" in sys_txt.lower():
            ai = AIMessage(
                content=json.dumps({"ajan": beklenen_agent, "gerekce": "Simülasyon"}),
                usage_metadata={"input_tokens": 90, "output_tokens": 18, "total_tokens": 108},
            )
            return ChatResult(generations=[ChatGeneration(message=ai)])

        if messages[-1].type == "tool" or not beklenen_tool:
            anahtarlar = ", ".join(kayit.get("beklenen_anahtar_bilgiler", []))
            metin = str(kayit.get("beklenen_cevap", "Değerlendirme yanıtı."))
            if anahtarlar:
                metin = f"{metin} ({anahtarlar})"
            ai = AIMessage(
                content=metin,
                usage_metadata={"input_tokens": 180, "output_tokens": 45, "total_tokens": 225},
            )
            return ChatResult(generations=[ChatGeneration(message=ai)])

        ornek_args: dict[str, dict[str, Any]] = {
            "stok_sorgula": {"urun_kodu": "URN-0001"},
            "kritik_stok_listele": {"limit": 10},
            "stok_hareketi_ekle": {
                "urun_kodu": "URN-0001",
                "hareket_tipi": "giris",
                "miktar": 5,
                "aciklama": "Benchmark simülasyonu",
            },
            "depo_ozeti": {},
            "izin_bakiyesi_sorgula": {"calisan_id": "EMP-1001"},
            "izin_talebi_olustur": {
                "calisan_id": "EMP-1001",
                "izin_turu": "yillik",
                "baslangic_tarihi": "2026-12-28",
                "bitis_tarihi": "2026-12-29",
                "aciklama": "Benchmark simülasyonu",
            },
            "politika_ara": {"sorgu": son_user[:80]},
        }
        ai = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"sim-{kayit.get('id', '0')}",
                    "name": str(beklenen_tool),
                    "args": ornek_args.get(str(beklenen_tool), {}),
                }
            ],
            usage_metadata={"input_tokens": 150, "output_tokens": 30, "total_tokens": 180},
        )
        return ChatResult(generations=[ChatGeneration(message=ai)])


async def saglayiciyi_degerlendir(
    *,
    saglayici: Literal["ollama", "gemini"],
    kayitlar: list[dict[str, Any]],
    cfg: AppConfig,
    mode: Literal["live", "mock"] = "live",
    mock_missing: bool = False,
    use_live_mcp: bool = False,
    use_llm_judge: bool = False,
) -> SaglayiciOzeti:
    """Belirtilen LLM sağlayıcısı üzerinde tüm veri setini çalıştırıp metrikleri toplar."""
    model_adi = cfg.llm.ollama.model if saglayici == "ollama" else cfg.llm.gemini.model
    calisma_durumu: Literal["calistirildi", "atlandi", "simulasyon"] = "calistirildi"

    if mode == "mock":
        llm: BaseChatModel = _SimulasyonChatModel(
            kayit_haritasi={k["soru"].strip(): k for k in kayitlar}
        )
        calisma_durumu = "simulasyon"
    else:
        provider_cfg = cfg.model_copy(deep=True)
        provider_cfg.llm.provider = saglayici
        try:
            llm = build_chat_model(provider_cfg)
        except ValueError as exc:
            if mock_missing:
                llm = _SimulasyonChatModel(
                    kayit_haritasi={k["soru"].strip(): k for k in kayitlar}
                )
                calisma_durumu = "simulasyon"
            else:
                return SaglayiciOzeti(
                    saglayici=saglayici,
                    model_adi=model_adi,
                    durum="atlandi",
                    not_bilgisi=str(exc),
                )

    sonuclar: list[SoruSonucu] = []

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        env_tools, ik_tools, politika_tool = _yerel_degerlendirme_araclari_olustur(
            tmp_dir,
            cfg,
            offline_embeddings=(calisma_durumu == "simulasyon"),
        )

        if use_live_mcp and calisma_durumu == "calistirildi":
            try:
                tok = create_access_token(
                    "eval@ornek-kurum.local",
                    rol="yetkili",
                    settings=load_jwt_settings(),
                )
                bundle = await load_mcp_tools(cfg, bearer_token=tok)
                env_tools = bundle.envanter_tools
                ik_tools = bundle.ik_tools
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Canlı MCP araçları yüklenemedi, yerel adaptörler kullanılıyor: %s", exc
                )

        for idx, kayit in enumerate(kayitlar, start=1):
            soru_id = str(kayit.get("id", f"Q{idx:02d}"))
            soru = str(kayit["soru"])
            beklenen_agent = str(kayit["beklenen_agent"])
            beklenen_tool = kayit.get("beklenen_tool")
            beklenen_cevap = str(kayit["beklenen_cevap"])
            anahtar_bilgiler = list(kayit.get("beklenen_anahtar_bilgiler") or [])
            kategori = str(kayit.get("kategori", "genel"))

            graph = build_agent_graph(
                llm=llm,
                envanter_tools=env_tools,
                ik_tools=ik_tools,
                politika_ara_tool=politika_tool,
                checkpointer=MemorySaver(),
                max_tool_retries=cfg.graph.max_tool_retries,
            )

            thread_id = f"eval-{saglayici}-{soru_id}"
            run_cfg, lf_handler = build_langgraph_run_config(
                thread_id=thread_id,
                user_id="eval-runner@ornek-kurum.local",
                rol="yetkili",
                tags=["eval", f"provider:{saglayici}", f"kategori:{kategori}"],
                trace_name=f"eval-{saglayici}-{soru_id}",
            )

            baslangic = time.perf_counter()
            hata_metni: str | None = None
            tahmin_agent: str | None = None
            cagrilanlar: list[str] = []
            gercek_cevap = ""
            girdi_tok, cikti_tok = 0, 0

            try:
                await graph.ainvoke(
                    {"messages": [HumanMessage(content=soru)], "kullanici_rolu": "yetkili"},
                    config=run_cfg,
                )
                durum = await graph.aget_state(run_cfg)
                for task in getattr(durum, "tasks", ()) or ():
                    if getattr(task, "interrupts", ()):
                        await graph.ainvoke(Command(resume={"onay": True}), config=run_cfg)
                        durum = await graph.aget_state(run_cfg)
                        break

                mesajlar = durum.values.get("messages", [])
                tahmin_agent = durum.values.get("secilen_ajan")
                cagrilanlar = _cagrilan_toollari_cikar(mesajlar)
                gercek_cevap = _son_ai_metni(mesajlar)
                girdi_tok, cikti_tok = _token_kullanimi_cikar(mesajlar, soru)
            except Exception as exc:  # noqa: BLE001
                hata_metni = str(exc)
            finally:
                flush_langfuse_handler(lf_handler)

            gecikme = time.perf_counter() - baslangic

            yontem: Literal["anahtar_bilgi", "llm_as_judge"] = "anahtar_bilgi"
            if use_llm_judge and gercek_cevap and hata_metni is None:
                try:
                    cevap_dogru, cevap_skoru = await llm_as_judge_degerlendir(
                        judge_llm=llm,
                        soru=soru,
                        beklenen_cevap=beklenen_cevap,
                        gercek_cevap=gercek_cevap,
                    )
                    yontem = "llm_as_judge"
                except Exception as exc:  # noqa: BLE001
                    logger.warning("LLM-as-judge başarısız, anahtar bilgi kontrolüne dönüldü: %s", exc)
                    cevap_dogru, cevap_skoru = anahtar_bilgi_ile_cevap_degerlendir(
                        gercek_cevap=gercek_cevap,
                        beklenen_cevap=beklenen_cevap,
                        anahtar_bilgiler=anahtar_bilgiler,
                    )
            else:
                cevap_dogru, cevap_skoru = anahtar_bilgi_ile_cevap_degerlendir(
                    gercek_cevap=gercek_cevap,
                    beklenen_cevap=beklenen_cevap,
                    anahtar_bilgiler=anahtar_bilgiler,
                )

            sonuclar.append(
                SoruSonucu(
                    soru_id=soru_id,
                    kategori=kategori,
                    soru=soru,
                    beklenen_agent=beklenen_agent,
                    beklenen_tool=beklenen_tool,
                    tahmin_agent=tahmin_agent,
                    cagrilan_toollar=cagrilanlar,
                    agent_dogru=(tahmin_agent == beklenen_agent),
                    tool_dogru=_tool_secimi_dogru_mu(beklenen_tool, cagrilanlar),
                    cevap_dogru=cevap_dogru,
                    cevap_skoru=cevap_skoru,
                    degerlendirme_yontemi=yontem,
                    gecikme_sn=gecikme,
                    girdi_token=girdi_tok,
                    cikti_token=cikti_tok,
                    gercek_cevap=gercek_cevap,
                    hata=hata_metni,
                )
            )

    return SaglayiciOzeti(
        saglayici=saglayici,
        model_adi=model_adi,
        durum=calisma_durumu,
        not_bilgisi=(
            "Çevrimdışı simülasyon modu (--mode mock)"
            if calisma_durumu == "simulasyon"
            else ""
        ),
        sonuclar=sonuclar,
    )


def markdown_raporu_olustur(
    ozetler: list[SaglayiciOzeti],
    *,
    dataset_sayisi: int,
) -> str:
    """Değerlendirme sonuçlarından Markdown özet tablosu ve kategori raporu üretir."""
    zaman = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    satirlar: list[str] = [
        "# Kurumsal Agentic Asistan — Değerlendirme (Benchmark) Sonuçları",
        "",
        f"- **Tarih:** {zaman}",
        f"- **Veri Seti:** `eval/dataset.json` ({dataset_sayisi} soru)",
        "",
        "## Sağlayıcı Karşılaştırma Tablosu",
        "",
        "| Sağlayıcı | Model | Durum | Soru | Doğru Agent (%) | Doğru Tool (%) | Cevap Doğruluğu (%) | Ort. Gecikme (sn) | Toplam Token | Ort. Token | Tahmini Maliyet ($) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for ozet in ozetler:
        if ozet.durum == "atlandi":
            satirlar.append(
                f"| `{ozet.saglayici}` | `{ozet.model_adi}` | Atlandı | 0 | - | - | - | - | - | - | - |"
            )
            continue
        durum_etiket = "Simülasyon" if ozet.durum == "simulasyon" else "Çalıştırıldı"
        satirlar.append(
            f"| `{ozet.saglayici}` | `{ozet.model_adi}` | {durum_etiket} | "
            f"{ozet.toplam_soru} | {ozet.agent_dogruluk_orani:.1f}% | "
            f"{ozet.tool_dogruluk_orani:.1f}% | {ozet.cevap_dogruluk_orani:.1f}% | "
            f"{ozet.ortalama_gecikme_sn:.2f} | {ozet.toplam_token} | "
            f"{ozet.ortalama_token:.1f} | ${ozet.tahmini_maliyet_usd:.5f} |"
        )

    atlananlar = [o for o in ozetler if o.durum == "atlandi" and o.not_bilgisi]
    if atlananlar:
        satirlar.append("")
        satirlar.append("### Atlanan Sağlayıcı Notları")
        for o in atlananlar:
            satirlar.append(f"- **`{o.saglayici}`:** {o.not_bilgisi}")

    for ozet in ozetler:
        if not ozet.sonuclar:
            continue
        satirlar.extend(
            [
                "",
                f"## Kategori Dağılımı — `{ozet.saglayici}` (`{ozet.model_adi}`)",
                "",
                "| Kategori | Soru | Doğru Agent (%) | Doğru Tool (%) | Cevap Doğruluğu (%) | Ort. Gecikme (sn) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        kategoriler = sorted({s.kategori for s in ozet.sonuclar})
        for kat in kategoriler:
            grup = [s for s in ozet.sonuclar if s.kategori == kat]
            a_oran = sum(1 for s in grup if s.agent_dogru) / len(grup) * 100.0
            t_oran = sum(1 for s in grup if s.tool_dogru) / len(grup) * 100.0
            c_oran = sum(1 for s in grup if s.cevap_dogru) / len(grup) * 100.0
            g_ort = sum(s.gecikme_sn for s in grup) / len(grup)
            satirlar.append(
                f"| `{kat}` | {len(grup)} | {a_oran:.1f}% | {t_oran:.1f}% | "
                f"{c_oran:.1f}% | {g_ort:.2f} |"
            )

    satirlar.append("")
    return "\n".join(satirlar)


async def _calistir(args: argparse.Namespace) -> int:
    load_dotenv()
    cfg = load_config(args.config)
    if args.ollama_model:
        cfg.llm.ollama.model = args.ollama_model
    if args.ollama_url:
        cfg.llm.ollama.base_url = args.ollama_url
        cfg.rag.ollama_base_url = args.ollama_url
    elif not os.getenv("OLLAMA_BASE_URL") and "host.docker.internal" in cfg.llm.ollama.base_url:
        cfg.llm.ollama.base_url = "http://localhost:11434"
        cfg.rag.ollama_base_url = "http://localhost:11434"
    if args.gemini_model:
        cfg.llm.gemini.model = args.gemini_model

    kayitlar = veri_setini_yukle(args.dataset)
    if args.limit is not None:
        kayitlar = kayitlar[: args.limit]

    ozetler: list[SaglayiciOzeti] = []
    for saglayici in args.providers:
        ozet = await saglayiciyi_degerlendir(
            saglayici=saglayici,
            kayitlar=kayitlar,
            cfg=cfg,
            mode=args.mode,
            mock_missing=args.mock_missing,
            use_live_mcp=args.use_live_mcp,
            use_llm_judge=args.llm_judge,
        )
        ozetler.append(ozet)

    rapor = markdown_raporu_olustur(ozetler, dataset_sayisi=len(kayitlar))
    cikti_yolu = Path(args.output)
    cikti_yolu.parent.mkdir(parents=True, exist_ok=True)
    cikti_yolu.write_text(rapor, encoding="utf-8")

    print(rapor)
    print(f"Rapor kaydedildi: {cikti_yolu}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="40 soruluk Kurumsal Agentic Asistan değerlendirme benchmark'ını çalıştırır."
    )
    parser.add_argument(
        "--dataset",
        default="eval/dataset.json",
        help="Soru veri seti yolu. Varsayılan: eval/dataset.json",
    )
    parser.add_argument(
        "--output",
        default="eval/sonuclar.md",
        help="Markdown rapor çıktı yolu. Varsayılan: eval/sonuclar.md",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="config.yaml yolu. Varsayılan: config.yaml",
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        choices=["ollama", "gemini"],
        default=["ollama", "gemini"],
        help="Değerlendirilecek sağlayıcılar. Varsayılan: ollama gemini",
    )
    parser.add_argument(
        "--ollama-model",
        default=os.getenv("EVAL_OLLAMA_MODEL"),
        help="Ollama model adı (varsayılan config.yaml içindeki llama3.2:latest).",
    )
    parser.add_argument(
        "--ollama-url",
        default=os.getenv("OLLAMA_BASE_URL"),
        help="Ollama sunucu adresi (varsayılan yerel çalıştırmada http://localhost:11434).",
    )
    parser.add_argument(
        "--gemini-model",
        default=os.getenv("EVAL_GEMINI_MODEL"),
        help="Gemini model adı (varsayılan config.yaml içindeki gemini-2.5-flash).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Hızlı deneme için ilk N soruyu çalıştırır.",
    )
    parser.add_argument(
        "--mode",
        choices=["live", "mock"],
        default="live",
        help="'live' gerçek LLM çağrısı yapar; 'mock' çevrimdışı simülasyon çalıştırır.",
    )
    parser.add_argument(
        "--mock-missing",
        action="store_true",
        help="GEMINI_API_KEY eksikse atlamak yerine simülasyonla çalıştırır.",
    )
    parser.add_argument(
        "--use-live-mcp",
        action="store_true",
        help="Yerel SQLite adaptörleri yerine canlı Docker MCP sunucularına bağlanır.",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Cevap doğruluğu için anahtar bilgi kontrolüne ek olarak LLM-as-Judge kullanır.",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_calistir(args)))


if __name__ == "__main__":
    main()
