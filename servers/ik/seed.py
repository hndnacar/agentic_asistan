"""İK SQLite veritabanı için tamamen uydurma çalışan ve izin verisi üreten seed betiği.

Tüm çalışan adları, e-postalar ve departman kayıtları kurgusaldır; gerçek kişi/şirket verisi içermez.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from servers.ik.db import IKRepository

KURGU_CALISANLAR: tuple[tuple[str, str, str, str, str, str, int, int, int, int, int, int], ...] = (
    ("EMP-1001", "Selin Karahan", "Bilgi Teknolojileri", "Kıdemli Yazılım Mühendisi", "selin.karahan@ornek-kurum.local", "2020-03-15", 20, 6, 5, 1, 10, 0),
    ("EMP-1002", "Mert Demirsoy", "Tedarik Zinciri", "Depo Operasyon Uzmanı", "mert.demirsoy@ornek-kurum.local", "2022-06-01", 14, 4, 5, 0, 10, 2),
    ("EMP-1003", "Ece Yalçınkaya", "İnsan Kaynakları", "İK İş Ortağı", "ece.yalcinkaya@ornek-kurum.local", "2019-09-10", 20, 12, 5, 2, 10, 1),
    ("EMP-1004", "Burak Özdemirci", "Finans ve Muhasebe", "Bütçe Planlama Analisti", "burak.ozdemirci@ornek-kurum.local", "2021-01-18", 14, 11, 5, 3, 10, 0),
    ("EMP-1005", "Zeynep Akbulut", "Üretim Operasyonları", "Vardiya Amiri", "zeynep.akbulut@ornek-kurum.local", "2018-04-22", 20, 8, 5, 1, 10, 3),
    ("EMP-1006", "Kaan Yıldırır", "Bilgi Teknolojileri", "Sistem ve Ağ Uzmanı", "kaan.yildirir@ornek-kurum.local", "2023-02-06", 14, 2, 5, 0, 10, 0),
    ("EMP-1007", "Defne Çetinkaya", "Kalite Güvence", "Kalite Kontrol Mühendisi", "defne.cetinkaya@ornek-kurum.local", "2021-11-01", 14, 5, 5, 1, 10, 1),
    ("EMP-1008", "Emre Korkmazel", "Müşteri Destek", "Teknik Destek Takım Lideri", "emre.korkmazel@ornek-kurum.local", "2020-07-13", 20, 14, 5, 2, 10, 2),
    ("EMP-1009", "İrem Taşkıran", "Tedarik Zinciri", "Satın Alma Uzmanı", "irem.taskiran@ornek-kurum.local", "2022-09-19", 14, 3, 5, 0, 10, 0),
    ("EMP-1010", "Onur Güneyli", "Finans ve Muhasebe", "Mali İşler Uzmanı", "onur.guneyli@ornek-kurum.local", "2017-05-08", 20, 15, 5, 4, 10, 1),
    ("EMP-1011", "Nazlı Aydınlık", "İnsan Kaynakları", "Ücret ve Yan Haklar Uzmanı", "nazli.aydinlik@ornek-kurum.local", "2023-08-14", 14, 1, 5, 0, 10, 0),
    ("EMP-1012", "Arda Şenel", "Üretim Operasyonları", "Bakım Teknisyeni", "arda.senel@ornek-kurum.local", "2021-05-03", 14, 9, 5, 2, 10, 4),
    ("EMP-1013", "Ceren Bozkurtlu", "Bilgi Teknolojileri", "Veri Platformu Mühendisi", "ceren.bozkurtlu@ornek-kurum.local", "2020-10-05", 20, 7, 5, 1, 10, 0),
    ("EMP-1014", "Tolga Erdemli", "Tedarik Zinciri", "Lojistik Planlama Koordinatörü", "tolga.erdemli@ornek-kurum.local", "2019-02-11", 20, 18, 5, 3, 10, 2),
    ("EMP-1015", "Melis Soydan", "Kalite Güvence", "Süreç Denetim Uzmanı", "melis.soydan@ornek-kurum.local", "2022-03-28", 14, 6, 5, 1, 10, 0),
    ("EMP-1016", "Hakan Uçarlı", "Müşteri Destek", "Kurumsal Müşteri Temsilcisi", "hakan.ucarli@ornek-kurum.local", "2024-01-15", 14, 0, 5, 0, 10, 1),
    ("EMP-1017", "Deniz Kılıçer", "Bilgi Teknolojileri", "Bilgi Güvenliği Analisti", "deniz.kilicer@ornek-kurum.local", "2021-08-09", 14, 4, 5, 1, 10, 0),
    ("EMP-1018", "Gizem Sarıoğlu", "Finans ve Muhasebe", "Vergi ve Raporlama Uzmanı", "gizem.sarioglu@ornek-kurum.local", "2018-11-12", 20, 10, 5, 2, 10, 2),
    ("EMP-1019", "Yusuf Tekinsoy", "Üretim Operasyonları", "Üretim Planlama Mühendisi", "yusuf.tekinsoy@ornek-kurum.local", "2022-07-04", 14, 7, 5, 1, 10, 0),
    ("EMP-1020", "Aslıhan Yörükoğlu", "İnsan Kaynakları", "Eğitim ve Gelişim Uzmanı", "aslihan.yorukoglu@ornek-kurum.local", "2020-01-20", 20, 5, 5, 0, 10, 1),
    ("EMP-1021", "Serkan Alptekin", "Tedarik Zinciri", "Envanter Kontrol Analisti", "serkan.alptekin@ornek-kurum.local", "2023-04-17", 14, 12, 5, 4, 10, 3),
    ("EMP-1022", "Pınar Öztürker", "Kalite Güvence", "Test Otomasyon Uzmanı", "pinar.ozturker@ornek-kurum.local", "2021-06-21", 14, 3, 5, 1, 10, 0),
    ("EMP-1023", "Caner Bayraklı", "Müşteri Destek", "Saha Destek Uzmanı", "caner.bayrakli@ornek-kurum.local", "2022-11-07", 14, 8, 5, 2, 10, 1),
    ("EMP-1024", "Derya Koçyiğit", "Bilgi Teknolojileri", "Ürün Tasarım Uzmanı", "derya.kocyigit@ornek-kurum.local", "2019-06-17", 20, 11, 5, 1, 10, 0),
    ("EMP-1025", "Furkan Altunel", "Üretim Operasyonları", "İş Sağlığı ve Güvenliği Uzmanı", "furkan.altunel@ornek-kurum.local", "2020-09-01", 20, 9, 5, 2, 10, 1),
)

KURGU_IZIN_TALEPLERI: tuple[tuple[str, str, str, str, str, int, str, str, str, str], ...] = (
    ("IZN-2026-0001", "EMP-1001", "yillik", "2026-07-13", "2026-07-18", 6, "Yaz dönemi planlı yıllık izin", "onaylandi", "ik.yoneticisi@ornek-kurum.local", "2026-06-20T09:30:00Z"),
    ("IZN-2026-0002", "EMP-1002", "yillik", "2026-08-03", "2026-08-06", 4, "Aile ziyareti yıllık izin", "onaylandi", "ik.yoneticisi@ornek-kurum.local", "2026-07-15T11:00:00Z"),
    ("IZN-2026-0003", "EMP-1003", "mazeret", "2026-10-12", "2026-10-13", 2, "Resmi kurum işlemleri mazeret izni", "onaylandi", "ik.yoneticisi@ornek-kurum.local", "2026-10-08T14:15:00Z"),
    ("IZN-2026-0004", "EMP-1014", "yillik", "2026-09-01", "2026-09-10", 10, "Sonbahar yıllık izni", "onaylandi", "ik.yoneticisi@ornek-kurum.local", "2026-08-18T08:45:00Z"),
)


def seed_ik_db(db_path: str | Path, *, force: bool = False) -> int:
    """İK veritabanını kurgusal çalışan ve örnek izin talepleriyle doldurur."""
    repo = IKRepository(db_path)
    mevcut = repo.calisan_sayisi()
    if mevcut > 0 and not force:
        return mevcut

    with repo._connect() as conn:
        if force:
            conn.execute("DELETE FROM izin_talepleri")
            conn.execute("DELETE FROM calisanlar")

        conn.executemany(
            """
            INSERT INTO calisanlar (
                calisan_id, ad_soyad, departman, unvan, eposta, ise_giris_tarihi,
                yillik_izin_hakki, kullanilan_yillik_izin,
                mazeret_izin_hakki, kullanilan_mazeret_izin,
                hastalik_izin_hakki, kullanilan_hastalik_izin
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            KURGU_CALISANLAR,
        )
        conn.executemany(
            """
            INSERT INTO izin_talepleri (
                talep_id, calisan_id, izin_turu, baslangic_tarihi, bitis_tarihi,
                gun_sayisi, aciklama, durum, olusturan, olusturma_tarihi
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            KURGU_IZIN_TALEPLERI,
        )

    return repo.calisan_sayisi()


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="İK SQLite veritabanına kurgusal çalışan ve izin verileri ekler."
    )
    parser.add_argument(
        "--db-path",
        default=os.getenv("IK_DB_PATH", "data/ik.db"),
        help="SQLite veritabanı yolu. Varsayılan: IK_DB_PATH veya data/ik.db",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Mevcut veritabanı kayıtlarını sıfırlayıp yeniden üretir.",
    )
    args = parser.parse_args()

    toplam = seed_ik_db(args.db_path, force=args.force)
    print(f"İK veritabanı hazır: {args.db_path} ({toplam} çalışan)")


if __name__ == "__main__":
    main()
