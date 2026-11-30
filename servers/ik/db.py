"""İK MCP sunucusu için SQLite veri erişim katmanı."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

GECERLI_IZIN_TURLERI = ("yillik", "mazeret", "hastalik")

_IZIN_SUTUNLARI: dict[str, tuple[str, str]] = {
    "yillik": ("yillik_izin_hakki", "kullanilan_yillik_izin"),
    "mazeret": ("mazeret_izin_hakki", "kullanilan_mazeret_izin"),
    "hastalik": ("hastalik_izin_hakki", "kullanilan_hastalik_izin"),
}


def _tr_lower(metin: str | None) -> str:
    """Türkçe karakterleri doğru şekilde küçük harfe çevirir."""
    if metin is None:
        return ""
    ceviri = str.maketrans({"İ": "i", "I": "ı", "Ş": "ş", "Ğ": "ğ", "Ü": "ü", "Ö": "ö", "Ç": "ç"})
    return metin.translate(ceviri).lower()


class IKRepository:
    """Çalışan izin bakiyeleri ve izin taleplerini yöneten SQLite deposu."""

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
        """Çalışanlar ve izin talepleri tablolarını oluşturur."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS calisanlar (
                    calisan_id TEXT PRIMARY KEY,
                    ad_soyad TEXT NOT NULL,
                    departman TEXT NOT NULL,
                    unvan TEXT NOT NULL,
                    eposta TEXT NOT NULL UNIQUE,
                    ise_giris_tarihi TEXT NOT NULL,
                    yillik_izin_hakki INTEGER NOT NULL CHECK (yillik_izin_hakki >= 0),
                    kullanilan_yillik_izin INTEGER NOT NULL CHECK (kullanilan_yillik_izin >= 0),
                    mazeret_izin_hakki INTEGER NOT NULL CHECK (mazeret_izin_hakki >= 0),
                    kullanilan_mazeret_izin INTEGER NOT NULL CHECK (kullanilan_mazeret_izin >= 0),
                    hastalik_izin_hakki INTEGER NOT NULL CHECK (hastalik_izin_hakki >= 0),
                    kullanilan_hastalik_izin INTEGER NOT NULL CHECK (kullanilan_hastalik_izin >= 0)
                );

                CREATE TABLE IF NOT EXISTS izin_talepleri (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    talep_id TEXT NOT NULL UNIQUE,
                    calisan_id TEXT NOT NULL REFERENCES calisanlar(calisan_id) ON DELETE CASCADE,
                    izin_turu TEXT NOT NULL CHECK (izin_turu IN ('yillik', 'mazeret', 'hastalik')),
                    baslangic_tarihi TEXT NOT NULL,
                    bitis_tarihi TEXT NOT NULL,
                    gun_sayisi INTEGER NOT NULL CHECK (gun_sayisi > 0),
                    aciklama TEXT NOT NULL,
                    durum TEXT NOT NULL CHECK (durum IN ('beklemede', 'onaylandi', 'reddedildi')),
                    olusturan TEXT NOT NULL,
                    olusturma_tarihi TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_izin_calisan ON izin_talepleri(calisan_id);
                """
            )

    def calisan_sayisi(self) -> int:
        """Kayıtlı çalışan sayısını döndürür."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS toplam FROM calisanlar").fetchone()
            return int(row["toplam"]) if row else 0

    def _bakiye_sozlugu(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "calisan_id": row["calisan_id"],
            "ad_soyad": row["ad_soyad"],
            "departman": row["departman"],
            "unvan": row["unvan"],
            "eposta": row["eposta"],
            "ise_giris_tarihi": row["ise_giris_tarihi"],
            "izin_bakiyeleri": {
                "yillik": {
                    "toplam_hak": int(row["yillik_izin_hakki"]),
                    "kullanilan": int(row["kullanilan_yillik_izin"]),
                    "kalan": int(row["yillik_izin_hakki"]) - int(row["kullanilan_yillik_izin"]),
                },
                "mazeret": {
                    "toplam_hak": int(row["mazeret_izin_hakki"]),
                    "kullanilan": int(row["kullanilan_mazeret_izin"]),
                    "kalan": int(row["mazeret_izin_hakki"]) - int(row["kullanilan_mazeret_izin"]),
                },
                "hastalik": {
                    "toplam_hak": int(row["hastalik_izin_hakki"]),
                    "kullanilan": int(row["kullanilan_hastalik_izin"]),
                    "kalan": int(row["hastalik_izin_hakki"]) - int(row["kullanilan_hastalik_izin"]),
                },
            },
        }

    def izin_bakiyesi_sorgula(
        self,
        *,
        calisan_id: str | None = None,
        ad_soyad: str | None = None,
    ) -> list[dict[str, Any]]:
        """Çalışan ID veya ad-soyad filtresine göre izin bakiyelerini ve son talepleri getirir."""
        kosullar: list[str] = []
        parametreler: list[Any] = []

        if calisan_id:
            kosullar.append("UPPER(calisan_id) = UPPER(?)")
            parametreler.append(calisan_id.strip())
        if ad_soyad:
            kosullar.append("tr_lower(ad_soyad) LIKE ?")
            parametreler.append(f"%{_tr_lower(ad_soyad.strip())}%")

        where_ifadesi = f"WHERE {' AND '.join(kosullar)}" if kosullar else ""
        sql = f"SELECT * FROM calisanlar {where_ifadesi} ORDER BY calisan_id ASC LIMIT 20"

        with self._connect() as conn:
            calisan_rows = conn.execute(sql, parametreler).fetchall()
            sonuclar: list[dict[str, Any]] = []
            for row in calisan_rows:
                kayit = self._bakiye_sozlugu(row)
                talep_rows = conn.execute(
                    """
                    SELECT talep_id, izin_turu, baslangic_tarihi, bitis_tarihi,
                           gun_sayisi, durum, aciklama, olusturma_tarihi
                    FROM izin_talepleri
                    WHERE calisan_id = ?
                    ORDER BY id DESC
                    LIMIT 5
                    """,
                    (row["calisan_id"],),
                ).fetchall()
                kayit["son_izin_talepleri"] = [dict(t) for t in talep_rows]
                sonuclar.append(kayit)

        return sonuclar

    def izin_talebi_olustur(
        self,
        *,
        calisan_id: str,
        izin_turu: str,
        baslangic_tarihi: str,
        bitis_tarihi: str,
        aciklama: str,
        olusturan: str,
    ) -> dict[str, Any]:
        """Belirtilen çalışan için yeni bir izin talebi oluşturur ve bakiyeyi günceller."""
        temiz_id = calisan_id.strip().upper()
        temiz_tur = izin_turu.strip().lower()
        temiz_aciklama = aciklama.strip()

        if temiz_tur not in GECERLI_IZIN_TURLERI:
            raise ValueError(
                f"Geçersiz izin_turu: '{izin_turu}'. "
                f"Geçerli izin türleri: {', '.join(GECERLI_IZIN_TURLERI)}."
            )
        if not temiz_aciklama:
            raise ValueError("aciklama alanı boş bırakılamaz.")

        try:
            baslangic = date.fromisoformat(baslangic_tarihi.strip())
            bitis = date.fromisoformat(bitis_tarihi.strip())
        except ValueError as exc:
            raise ValueError(
                "Geçersiz tarih formatı. Tarihler 'YYYY-AA-GG' (ör. '2026-12-10') biçiminde olmalıdır."
            ) from exc

        if bitis < baslangic:
            raise ValueError(
                f"Bitiş tarihi ({bitis.isoformat()}), başlangıç tarihinden "
                f"({baslangic.isoformat()}) önce olamaz."
            )

        gun_sayisi = (bitis - baslangic).days + 1
        if gun_sayisi > 60:
            raise ValueError("Tek seferde en fazla 60 günlük izin talebi oluşturulabilir.")

        hak_sutunu, kullanilan_sutunu = _IZIN_SUTUNLARI[temiz_tur]
        simdi = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

        with self._connect() as conn:
            calisan = conn.execute(
                "SELECT * FROM calisanlar WHERE UPPER(calisan_id) = ?",
                (temiz_id,),
            ).fetchone()
            if calisan is None:
                raise LookupError(f"'{temiz_id}' numaralı çalışan İK kayıtlarında bulunamadı.")

            cakisma = conn.execute(
                """
                SELECT talep_id, baslangic_tarihi, bitis_tarihi
                FROM izin_talepleri
                WHERE calisan_id = ?
                  AND durum IN ('beklemede', 'onaylandi')
                  AND baslangic_tarihi <= ?
                  AND bitis_tarihi >= ?
                LIMIT 1
                """,
                (calisan["calisan_id"], bitis.isoformat(), baslangic.isoformat()),
            ).fetchone()
            if cakisma is not None:
                raise ValueError(
                    f"Tarih çakışması: {calisan['calisan_id']} için {cakisma['baslangic_tarihi']} - "
                    f"{cakisma['bitis_tarihi']} tarihleri arasında aktif bir izin talebi "
                    f"({cakisma['talep_id']}) zaten mevcut."
                )

            toplam_hak = int(calisan[hak_sutunu])
            mevcut_kullanilan = int(calisan[kullanilan_sutunu])
            kalan_gun = toplam_hak - mevcut_kullanilan

            if gun_sayisi > kalan_gun:
                raise ValueError(
                    f"Yetersiz {temiz_tur} izin bakiyesi: {calisan['ad_soyad']} "
                    f"({calisan['calisan_id']}) için kalan {temiz_tur} izni {kalan_gun} gün, "
                    f"talep edilen süre {gun_sayisi} gün."
                )

            yeni_kullanilan = mevcut_kullanilan + gun_sayisi
            yeni_kalan = toplam_hak - yeni_kullanilan

            sira_row = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 AS sonraki FROM izin_talepleri").fetchone()
            sonraki_sira = int(sira_row["sonraki"]) if sira_row else 1
            talep_id = f"IZN-{baslangic.year}-{sonraki_sira:04d}"

            conn.execute(
                f"UPDATE calisanlar SET {kullanilan_sutunu} = ? WHERE calisan_id = ?",
                (yeni_kullanilan, calisan["calisan_id"]),
            )
            conn.execute(
                """
                INSERT INTO izin_talepleri (
                    talep_id, calisan_id, izin_turu, baslangic_tarihi, bitis_tarihi,
                    gun_sayisi, aciklama, durum, olusturan, olusturma_tarihi
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'beklemede', ?, ?)
                """,
                (
                    talep_id,
                    calisan["calisan_id"],
                    temiz_tur,
                    baslangic.isoformat(),
                    bitis.isoformat(),
                    gun_sayisi,
                    temiz_aciklama,
                    olusturan,
                    simdi,
                ),
            )

        return {
            "talep_id": talep_id,
            "calisan_id": calisan["calisan_id"],
            "ad_soyad": calisan["ad_soyad"],
            "departman": calisan["departman"],
            "izin_turu": temiz_tur,
            "baslangic_tarihi": baslangic.isoformat(),
            "bitis_tarihi": bitis.isoformat(),
            "gun_sayisi": gun_sayisi,
            "durum": "beklemede",
            "aciklama": temiz_aciklama,
            "olusturan": olusturan,
            "olusturma_tarihi": simdi,
            "guncel_bakiye": {
                "izin_turu": temiz_tur,
                "toplam_hak": toplam_hak,
                "kullanilan": yeni_kullanilan,
                "kalan": yeni_kalan,
            },
        }
