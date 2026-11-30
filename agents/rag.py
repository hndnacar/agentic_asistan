"""İK Politikaları için FAISS + Ollama Embeddings tabanlı RAG modülü.

`docs/` klasöründeki kurgusal İK politikası Markdown dosyalarını parçalar,
Ollama embedding modeli (varsayılan olarak Docker'dan `host.docker.internal:11434`)
ile FAISS vektör indeksine aktarır ve İK Agent'ın çağırabileceği `politika_ara`
aracını sunar.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Annotated

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import BaseTool, tool
from langchain_ollama import OllamaEmbeddings
from pydantic import Field

logger = logging.getLogger(__name__)


def _belgeleri_yukle_ve_parcala(
    docs_dir: Path,
    *,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[Document]:
    """`docs/` altındaki Markdown/metin dosyalarını okuyup örtüşmeli parçalara böler."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Politika dokümanları klasörü bulunamadı: {docs_dir}")

    dosyalar = sorted(
        p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    if not dosyalar:
        raise ValueError(f"Politika klasöründe indekslenecek .md/.txt dosyası yok: {docs_dir}")

    belgeler: list[Document] = []
    for dosya in dosyalar:
        icerik = dosya.read_text(encoding="utf-8").strip()
        if not icerik:
            continue

        # İlk satırdaki Markdown başlığını metadata olarak çıkar
        ilk_satir = icerik.splitlines()[0].lstrip("#").strip()
        baslik = ilk_satir or dosya.stem

        parcalar = _metni_bol(icerik, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, parca in enumerate(parcalar, start=1):
            belgeler.append(
                Document(
                    page_content=parca,
                    metadata={
                        "kaynak": dosya.name,
                        "baslik": baslik,
                        "parca_no": idx,
                    },
                )
            )
    return belgeler


def _metni_bol(metin: str, *, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Paragraf sınırlarına saygılı basit, deterministik metin parçalayıcı."""
    if len(metin) <= chunk_size:
        return [metin]

    paragraflar = [p.strip() for p in metin.split("\n\n") if p.strip()]
    parcalar: list[str] = []
    mevcut = ""

    for paragraf in paragraflar:
        aday = f"{mevcut}\n\n{paragraf}".strip() if mevcut else paragraf
        if len(aday) <= chunk_size:
            mevcut = aday
        else:
            if mevcut:
                parcalar.append(mevcut)
                ortusme = mevcut[-chunk_overlap:] if chunk_overlap > 0 else ""
                mevcut = f"{ortusme}\n\n{paragraf}".strip()
            else:
                # Tek paragraf chunk_size'dan büyükse sabit adımla böl
                adim = max(1, chunk_size - chunk_overlap)
                for bas in range(0, len(paragraf), adim):
                    dilim = paragraf[bas : bas + chunk_size].strip()
                    if dilim:
                        parcalar.append(dilim)
                mevcut = ""

    if mevcut:
        parcalar.append(mevcut)
    return parcalar


def _belge_imzasi(docs_dir: Path, embedding_model: str) -> str:
    """Dokümanlar veya embedding modeli değiştiğinde indeksi yenilemek için özet hesaplar."""
    h = hashlib.sha256()
    h.update(embedding_model.encode("utf-8"))
    for dosya in sorted(p for p in docs_dir.iterdir() if p.is_file()):
        h.update(dosya.name.encode("utf-8"))
        h.update(dosya.read_bytes())
    return h.hexdigest()[:16]


class PolitikaRAGDeposu:
    """FAISS + OllamaEmbeddings ile İK politikalarını indeksleyen ve arayan depo."""

    def __init__(
        self,
        *,
        docs_dir: str | Path = "docs",
        index_dir: str | Path | None = "data/faiss_index",
        embedding_model: str = "nomic-embed-text",
        ollama_base_url: str = "http://host.docker.internal:11434",
        chunk_size: int = 600,
        chunk_overlap: int = 100,
        top_k: int = 4,
        embeddings: Embeddings | None = None,
    ) -> None:
        self.docs_dir = Path(docs_dir)
        self.index_dir = Path(index_dir) if index_dir else None
        self.embedding_model = embedding_model
        self.ollama_base_url = ollama_base_url
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self._embeddings: Embeddings = embeddings or OllamaEmbeddings(
            model=embedding_model,
            base_url=ollama_base_url,
        )
        self._vectorstore: FAISS | None = None

    def indeks_olustur_veya_yukle(self, *, force_rebuild: bool = False) -> FAISS:
        """FAISS indeksini disk önbelleğinden yükler veya `docs/` üzerinden oluşturur."""
        if self._vectorstore is not None and not force_rebuild:
            return self._vectorstore

        imza = _belge_imzasi(self.docs_dir, self.embedding_model)
        imza_dosyasi = (self.index_dir / ".index_hash") if self.index_dir else None

        if (
            not force_rebuild
            and self.index_dir is not None
            and imza_dosyasi is not None
            and (self.index_dir / "index.faiss").exists()
            and imza_dosyasi.exists()
            and imza_dosyasi.read_text(encoding="utf-8").strip() == imza
        ):
            logger.info("FAISS politika indeksi önbellekten yükleniyor: %s", self.index_dir)
            self._vectorstore = FAISS.load_local(
                str(self.index_dir),
                self._embeddings,
                allow_dangerous_deserialization=True,
            )
            return self._vectorstore

        logger.info(
            "FAISS politika indeksi oluşturuluyor (docs=%s, model=%s, ollama=%s)",
            self.docs_dir,
            self.embedding_model,
            self.ollama_base_url,
        )
        belgeler = _belgeleri_yukle_ve_parcala(
            self.docs_dir,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        vs = FAISS.from_documents(belgeler, self._embeddings)

        if self.index_dir is not None and imza_dosyasi is not None:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            vs.save_local(str(self.index_dir))
            imza_dosyasi.write_text(imza, encoding="utf-8")

        self._vectorstore = vs
        return vs

    def ara(self, sorgu: str, *, k: int | None = None) -> list[dict[str, str | int]]:
        """Verilen Türkçe sorguya en yakın İK politikası parçalarını FAISS üzerinden döndürür."""
        temiz_sorgu = sorgu.strip()
        if not temiz_sorgu:
            raise ValueError("Arama sorgusu boş olamaz.")

        vs = self.indeks_olustur_veya_yukle()
        sonuc_sayisi = k or self.top_k
        bulunanlar = vs.similarity_search(temiz_sorgu, k=sonuc_sayisi)

        return [
            {
                "kaynak": str(doc.metadata.get("kaynak", "bilinmiyor")),
                "baslik": str(doc.metadata.get("baslik", "")),
                "parca_no": int(doc.metadata.get("parca_no", 1)),
                "icerik": doc.page_content,
            }
            for doc in bulunanlar
        ]


def create_politika_ara_tool(depo: PolitikaRAGDeposu) -> BaseTool:
    """İK Agent'ın çağırabileceği `politika_ara` LangChain aracını oluşturur."""

    @tool("politika_ara")
    def politika_ara(
        sorgu: Annotated[
            str,
            Field(
                min_length=2,
                max_length=300,
                description=(
                    "Kurumsal İK politikalarında aranacak konu veya soru. "
                    "Örnek: 'yıllık izin kıdem süresi', 'fazla mesai katsayısı', "
                    "'yemek kartı ve sağlık sigortası yan hakları', 'hibrit çalışma günleri'."
                ),
            ),
        ],
    ) -> str:
        """Kurumsal İK politikası dokümanlarında (izin, hastalık raporu, fazla mesai,
        hibrit çalışma, yan haklar, harcırah) anlamsal arama yapar.

        Ne zaman kullanılır:
        - Şirket kuralları, izin hakları/süreleri, mesai katsayıları, uzaktan çalışma,
          yan haklar veya seyahat harcırahı sorulduğunda.
        - Kişiye özel kalan izin bakiyesi için bu araç yerine `izin_bakiyesi_sorgula` kullanın.
        """
        sonuclar = depo.ara(sorgu)
        if not sonuclar:
            return "İlgili İK politikası dokümanında eşleşen bilgi bulunamadı."

        bloklar: list[str] = []
        for idx, s in enumerate(sonuclar, start=1):
            bloklar.append(
                f"[{idx}] Kaynak: {s['kaynak']} — {s['baslik']}\n{s['icerik']}"
            )
        return "\n\n---\n\n".join(bloklar)

    return politika_ara
