"""Envanter MCP sunucusu için SQLite veri erişim katmanı."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GECERLI_DEPOLAR = (
    "IST-MERKEZ",
    "ANK-LOJISTIK",
    "IZM-EGE",
    "BRS-URETIM",
    "ADN-GUNEY",
)

GECERLI_HAREKET_TIPLERI = ("giris", "cikis")


def _tr_lower(metin: str | None) -> str:
    """Türkçe karakterleri (İ/I/Ş/Ğ/Ü/Ö/Ç) doğru şekilde küçük harfe çevirir."""
    if metin is None:
        return ""
    ceviri = str.maketrans({"İ": "i", "I": "ı", "Ş": "ş", "Ğ": "ğ", "Ü": "ü", "Ö": "ö", "Ç": "ç"})
    return metin.translate(ceviri).lower()


class EnvanterRepository:
    """Envanter ve stok hareketi tablolarını yöneten SQLite deposu."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.create_function("tr_lower", 1, _tr_lower)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Veritabanı tablolarını ve indekslerini oluşturur."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS envanter (
                    urun_kodu TEXT PRIMARY KEY,
                    urun_adi TEXT NOT NULL,
                    depo TEXT NOT NULL,
                    stok_miktari INTEGER NOT NULL CHECK (stok_miktari >= 0),
                    minimum_stok INTEGER NOT NULL CHECK (minimum_stok >= 0),
                    son_hareket_tarihi TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS stok_hareketleri (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    urun_kodu TEXT NOT NULL REFERENCES envanter(urun_kodu) ON DELETE CASCADE,
                    hareket_tipi TEXT NOT NULL CHECK (hareket_tipi IN ('giris', 'cikis')),
                    miktar INTEGER NOT NULL CHECK (miktar > 0),
                    onceki_stok INTEGER NOT NULL,
                    yeni_stok INTEGER NOT NULL,
                    aciklama TEXT NOT NULL,
                    islem_yapan TEXT NOT NULL,
                    tarih TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_envanter_depo ON envanter(depo);
                CREATE INDEX IF NOT EXISTS idx_envanter_stok ON envanter(stok_miktari, minimum_stok);
                CREATE INDEX IF NOT EXISTS idx_hareket_urun ON stok_hareketleri(urun_kodu);
                """
            )

    def kayit_sayisi(self) -> int:
        """Envanter tablosundaki toplam ürün kaydı sayısını döndürür."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS toplam FROM envanter").fetchone()
            return int(row["toplam"]) if row else 0

    def mevcut_depolar(self) -> list[str]:
        """Veritabanında bulunan benzersiz depo kodlarını sıralı döndürür."""
        with self._connect() as conn:
            rows = conn.execute("SELECT DISTINCT depo FROM envanter ORDER BY depo ASC").fetchall()
            return [str(r["depo"]) for r in rows]

    def stok_sorgula(
        self,
        *,
        urun_kodu: str | None = None,
        urun_adi: str | None = None,
        depo: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Ürün kodu, ürün adı ve/veya depo filtresine göre stok kayıtlarını sorgular."""
        kosullar: list[str] = []
        parametreler: list[Any] = []

        if urun_kodu:
            kosullar.append("UPPER(urun_kodu) = UPPER(?)")
            parametreler.append(urun_kodu.strip())
        if urun_adi:
            kosullar.append("tr_lower(urun_adi) LIKE ?")
            parametreler.append(f"%{_tr_lower(urun_adi.strip())}%")
        if depo:
            kosullar.append("UPPER(depo) = UPPER(?)")
            parametreler.append(depo.strip())

        where_ifadesi = f"WHERE {' AND '.join(kosullar)}" if kosullar else ""
        sql = f"""
            SELECT
                urun_kodu,
                urun_adi,
                depo,
                stok_miktari,
                minimum_stok,
                son_hareket_tarihi
            FROM envanter
            {where_ifadesi}
            ORDER BY urun_kodu ASC
            LIMIT ?
        """
        parametreler.append(limit)

        with self._connect() as conn:
            rows = conn.execute(sql, parametreler).fetchall()

        sonuclar: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["kritik_durum"] = item["stok_miktari"] <= item["minimum_stok"]
            sonuclar.append(item)
        return sonuclar

    def kritik_stok_listele(
        self,
        *,
        depo: str | None = None,
        sadece_tukenenler: bool = False,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Stok miktarı minimum stok seviyesinde veya altında olan ürünleri listeler."""
        kosullar = ["stok_miktari = 0"] if sadece_tukenenler else ["stok_miktari <= minimum_stok"]
        parametreler: list[Any] = []

        if depo:
            kosullar.append("UPPER(depo) = UPPER(?)")
            parametreler.append(depo.strip())

        where_ifadesi = " AND ".join(kosullar)
        sql = f"""
            SELECT
                urun_kodu,
                urun_adi,
                depo,
                stok_miktari,
                minimum_stok,
                (minimum_stok - stok_miktari) AS eksik_miktar,
                son_hareket_tarihi
            FROM envanter
            WHERE {where_ifadesi}
            ORDER BY eksik_miktar DESC, stok_miktari ASC, urun_kodu ASC
            LIMIT ?
        """
        parametreler.append(limit)

        with self._connect() as conn:
            rows = conn.execute(sql, parametreler).fetchall()

        return [dict(row) for row in rows]

    def stok_hareketi_ekle(
        self,
        *,
        urun_kodu: str,
        hareket_tipi: str,
        miktar: int,
        aciklama: str,
        islem_yapan: str,
    ) -> dict[str, Any]:
        """Belirtilen ürün için stok girişi veya çıkışı işler ve hareket kaydı oluşturur."""
        temiz_kod = urun_kodu.strip().upper()
        temiz_tip = hareket_tipi.strip().lower()
        temiz_aciklama = aciklama.strip()

        if temiz_tip not in GECERLI_HAREKET_TIPLERI:
            raise ValueError(
                f"Geçersiz hareket_tipi: '{hareket_tipi}'. "
                "Yalnızca 'giris' veya 'cikis' değerleri kabul edilir."
            )
        if miktar <= 0:
            raise ValueError("miktar 0'dan büyük pozitif bir tam sayı olmalıdır.")
        if not temiz_aciklama:
            raise ValueError("aciklama alanı boş bırakılamaz.")

        simdi = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

        with self._connect() as conn:
            mevcut = conn.execute(
                """
                SELECT urun_kodu, urun_adi, depo, stok_miktari, minimum_stok
                FROM envanter
                WHERE UPPER(urun_kodu) = ?
                """,
                (temiz_kod,),
            ).fetchone()

            if mevcut is None:
                raise LookupError(f"'{temiz_kod}' kodlu ürün envanterde bulunamadı.")

            onceki_stok = int(mevcut["stok_miktari"])
            minimum_stok = int(mevcut["minimum_stok"])

            if temiz_tip == "giris":
                yeni_stok = onceki_stok + miktar
            else:
                if miktar > onceki_stok:
                    raise ValueError(
                        f"Yetersiz stok: '{mevcut['urun_kodu']}' ({mevcut['urun_adi']}) için "
                        f"mevcut stok {onceki_stok}, talep edilen çıkış miktarı {miktar}."
                    )
                yeni_stok = onceki_stok - miktar

            conn.execute(
                """
                UPDATE envanter
                SET stok_miktari = ?, son_hareket_tarihi = ?
                WHERE urun_kodu = ?
                """,
                (yeni_stok, simdi, mevcut["urun_kodu"]),
            )
            cursor = conn.execute(
                """
                INSERT INTO stok_hareketleri (
                    urun_kodu, hareket_tipi, miktar, onceki_stok,
                    yeni_stok, aciklama, islem_yapan, tarih
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mevcut["urun_kodu"],
                    temiz_tip,
                    miktar,
                    onceki_stok,
                    yeni_stok,
                    temiz_aciklama,
                    islem_yapan,
                    simdi,
                ),
            )
            hareket_id = int(cursor.lastrowid or 0)

        return {
            "hareket_id": hareket_id,
            "urun_kodu": mevcut["urun_kodu"],
            "urun_adi": mevcut["urun_adi"],
            "depo": mevcut["depo"],
            "hareket_tipi": temiz_tip,
            "miktar": miktar,
            "onceki_stok": onceki_stok,
            "yeni_stok": yeni_stok,
            "minimum_stok": minimum_stok,
            "kritik_durum": yeni_stok <= minimum_stok,
            "aciklama": temiz_aciklama,
            "islem_yapan": islem_yapan,
            "son_hareket_tarihi": simdi,
        }

    def depo_ozeti(self, *, depo: str | None = None) -> list[dict[str, Any]]:
        """Depo bazında özet envanter metriklerini hesaplar."""
        kosul = ""
        parametreler: list[Any] = []
        if depo:
            kosul = "WHERE UPPER(depo) = UPPER(?)"
            parametreler.append(depo.strip())

        sql = f"""
            SELECT
                depo,
                COUNT(*) AS toplam_urun_cesidi,
                COALESCE(SUM(stok_miktari), 0) AS toplam_stok_miktari,
                SUM(CASE WHEN stok_miktari <= minimum_stok THEN 1 ELSE 0 END) AS kritik_stok_urun_sayisi,
                SUM(CASE WHEN stok_miktari = 0 THEN 1 ELSE 0 END) AS tukenen_urun_sayisi,
                MAX(son_hareket_tarihi) AS son_hareket_tarihi
            FROM envanter
            {kosul}
            GROUP BY depo
            ORDER BY depo ASC
        """
        with self._connect() as conn:
            rows = conn.execute(sql, parametreler).fetchall()

        return [dict(row) for row in rows]
