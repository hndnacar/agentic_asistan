"""Envanter SQLite veritabanı için en az 200 uydurma kayıt üreten seed betiği.

Tüm markalar, ürün adları ve depo kodları tamamen kurgusaldır; gerçek şirket verisi içermez.
"""

from __future__ import annotations

import argparse
import os
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

from servers.envanter.db import GECERLI_DEPOLAR, EnvanterRepository

KURGU_MARKALAR = (
    "KuzeyTek",
    "AnadoluPro",
    "MarmaraLine",
    "EgeOptik",
    "TorosEndüstri",
    "BozkırOfis",
    "PoyrazNet",
    "DorukGüvenlik",
)

URUN_SABLONLARI = (
    ("27 inç IPS Ofis Monitörü", 8, 25),
    ("24 inç Ergonomik Monitör", 10, 30),
    ("Kablosuz Mekanik Klavye", 15, 50),
    ("Ergonomik Optik Fare", 20, 60),
    ("USB-C Çoklu Bağlantı İstasyonu", 12, 35),
    ("Gürültü Engelleyici Kulaklık", 10, 30),
    ("1080p Toplantı Web Kamerası", 8, 25),
    ("24 Port Yönetilebilir Ağ Anahtarı", 5, 15),
    ("Çift Bantlı Wi-Fi Erişim Noktası", 8, 20),
    ("Cat6A Yama Kablosu 3m (10'lu Paket)", 25, 80),
    ("1500VA Kesintisiz Güç Kaynağı (UPS)", 6, 18),
    ("Lazer Yazıcı Siyah Toner Kartuşu", 20, 60),
    ("A4 Fotokopi Kağıdı (5'li Koli)", 30, 100),
    ("Barkod Okuyucu El Terminali", 6, 18),
    ("Termal Etiket Yazıcısı", 5, 15),
    ("Termal Barkod Etiket Rulosu", 35, 110),
    ("Akülü Darbeli Matkap Seti 18V", 6, 20),
    ("Dijital Kumpas 150mm", 8, 24),
    ("Yalıtımlı El Aleti Çantası", 10, 28),
    ("Endüstriyel LED Projektör 100W", 12, 35),
    ("Reflektörlü İş Güvenliği Yeleği", 25, 80),
    ("Çelik Burunlu Koruyucu İş Botu", 15, 45),
    ("Koruyucu Güvenlik Gözlüğü", 30, 90),
    ("Endüstriyel Koruyucu Eldiven (12'li)", 25, 85),
    ("Ayarlanabilir Bel Destekli Ofis Koltuğu", 8, 22),
    ("Akıllı Kart Okuyucu Modülü", 10, 30),
    ("Taşınabilir NVMe SSD 1TB", 12, 40),
    ("Taşınabilir Güç İstasyonu 500Wh", 4, 12),
    ("Çoklu Priz Akım Korumalı 6'lı", 20, 65),
    ("Depo Raf Etiket Tutucu (50'li)", 20, 70),
)

SERI_EKLERI = ("Seri-A", "Seri-B", "Pro", "Lite", "Plus", "Eco", "Max", "Standart")


def uydurma_envanter_kayitlari_uret(
    kayit_sayisi: int = 240,
    *,
    seed: int = 202601,
) -> list[tuple[str, str, str, int, int, str]]:
    """Deterministik ve tamamen kurgusal envanter kayıtları üretir."""
    if kayit_sayisi < 200:
        raise ValueError("Seed betiği en az 200 kayıt üretmelidir.")

    rng = random.Random(seed)
    referans_tarih = datetime(2026, 11, 20, 12, 0, 0, tzinfo=UTC)
    kayitlar: list[tuple[str, str, str, int, int, str]] = []

    for i in range(1, kayit_sayisi + 1):
        urun_kodu = f"URN-{i:04d}"
        marka = KURGU_MARKALAR[(i - 1) % len(KURGU_MARKALAR)]
        sablon_adi, min_alt, min_ust = URUN_SABLONLARI[(i - 1) % len(URUN_SABLONLARI)]
        seri = SERI_EKLERI[((i - 1) // len(URUN_SABLONLARI)) % len(SERI_EKLERI)]
        urun_adi = f"{marka} {sablon_adi} {seri}"
        depo = GECERLI_DEPOLAR[(i - 1) % len(GECERLI_DEPOLAR)]

        minimum_stok = rng.randint(min_alt, min_ust)

        # Kayıtların yaklaşık %20'si kritik seviyede (yaklaşık %5'i tükenmiş) olsun
        durum_zari = rng.random()
        if durum_zari < 0.05:
            stok_miktari = 0
        elif durum_zari < 0.22:
            stok_miktari = rng.randint(1, minimum_stok)
        else:
            stok_miktari = rng.randint(minimum_stok + 1, minimum_stok * 4 + 15)

        gun_farki = rng.randint(0, 90)
        saat_farki = rng.randint(0, 23)
        dakika_farki = rng.randint(0, 59)
        son_hareket = referans_tarih - timedelta(
            days=gun_farki, hours=saat_farki, minutes=dakika_farki
        )
        son_hareket_tarihi = son_hareket.strftime("%Y-%m-%dT%H:%M:%SZ")

        kayitlar.append(
            (urun_kodu, urun_adi, depo, stok_miktari, minimum_stok, son_hareket_tarihi)
        )

    return kayitlar


def seed_envanter_db(
    db_path: str | Path,
    *,
    kayit_sayisi: int = 240,
    force: bool = False,
) -> int:
    """Envanter veritabanını kurgusal kayıtlarla doldurur.

    Args:
        db_path: SQLite veritabanı dosya yolu.
        kayit_sayisi: Üretilecek toplam kayıt sayısı (en az 200).
        force: True ise mevcut kayıtları silip yeniden doldurur; False ise
            veritabanı zaten doluysa dokunmaz.

    Returns:
        Veritabanındaki toplam kayıt sayısı.
    """
    repo = EnvanterRepository(db_path)
    mevcut = repo.kayit_sayisi()
    if mevcut > 0 and not force:
        return mevcut

    kayitlar = uydurma_envanter_kayitlari_uret(kayit_sayisi=kayit_sayisi)

    with repo._connect() as conn:
        if force:
            conn.execute("DELETE FROM stok_hareketleri")
            conn.execute("DELETE FROM envanter")
        conn.executemany(
            """
            INSERT INTO envanter (
                urun_kodu, urun_adi, depo, stok_miktari, minimum_stok, son_hareket_tarihi
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            kayitlar,
        )

    return repo.kayit_sayisi()


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Envanter SQLite veritabanına en az 200 kurgusal kayıt ekler."
    )
    parser.add_argument(
        "--db-path",
        default=os.getenv("ENVANTER_DB_PATH", "data/envanter.db"),
        help="SQLite veritabanı yolu. Varsayılan: ENVANTER_DB_PATH veya data/envanter.db",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=240,
        help="Üretilecek kayıt sayısı (en az 200). Varsayılan: 240",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Mevcut veritabanı kayıtlarını sıfırlayıp yeniden üretir.",
    )
    args = parser.parse_args()

    toplam = seed_envanter_db(args.db_path, kayit_sayisi=args.count, force=args.force)
    print(f"Envanter veritabanı hazır: {args.db_path} ({toplam} kayıt)")


if __name__ == "__main__":
    main()
