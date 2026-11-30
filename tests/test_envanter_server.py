"""Envanter MCP sunucusu, seed verisi, rol kontrolü ve hata senaryoları testleri."""

from __future__ import annotations

from pathlib import Path

from mcp.server.fastmcp import FastMCP

from servers.envanter.db import EnvanterRepository
from servers.envanter.seed import seed_envanter_db
from tests.conftest import extract_error_text, mcp_session, parse_tool_json


def test_seed_en_az_200_kayit_uretir_ve_idempotent_calisir(tmp_path: Path) -> None:
    """Seed betiği en az 200 uydurma kayıt üretmeli ve tekrar çalıştırıldığında çoğaltmamalıdır."""
    db_file = tmp_path / "seed_check.db"
    ilk_sayi = seed_envanter_db(db_file, kayit_sayisi=240, force=False)
    ikinci_sayi = seed_envanter_db(db_file, kayit_sayisi=240, force=False)

    assert ilk_sayi >= 200
    assert ilk_sayi == 240
    assert ikinci_sayi == ilk_sayi

    repo = EnvanterRepository(db_file)
    kritikler = repo.kritik_stok_listele(limit=200)
    assert len(kritikler) >= 10


async def test_stok_sorgula_kod_ve_isim_ile_sonuc_doner(
    envanter_server: FastMCP,
    standart_token: str,
) -> None:
    """Standart rol ile ürün kodu ve ürün adı filtresi doğru kayıtları döndürmelidir."""
    async with mcp_session(envanter_server, standart_token) as session:
        res_kod = await session.call_tool("stok_sorgula", {"urun_kodu": "URN-0001"})
        data_kod = parse_tool_json(res_kod)
        assert data_kod["toplam_bulunan"] == 1
        urun = data_kod["urunler"][0]
        assert urun["urun_kodu"] == "URN-0001"
        for alan in ("urun_adi", "depo", "stok_miktari", "minimum_stok", "son_hareket_tarihi"):
            assert alan in urun

        res_ad = await session.call_tool("stok_sorgula", {"urun_adi": "Monitör", "limit": 5})
        data_ad = parse_tool_json(res_ad)
        assert 1 <= data_ad["toplam_bulunan"] <= 5
        assert all("monitör" in u["urun_adi"].lower() for u in data_ad["urunler"])


async def test_kritik_stok_listele_ve_depo_ozeti(
    envanter_server: FastMCP,
    standart_token: str,
) -> None:
    """kritik_stok_listele yalnızca kritik ürünleri, depo_ozeti tutarlı toplamları döndürmelidir."""
    async with mcp_session(envanter_server, standart_token) as session:
        res_kritik = await session.call_tool("kritik_stok_listele", {"depo": "IST-MERKEZ"})
        data_kritik = parse_tool_json(res_kritik)
        assert data_kritik["depo_filtresi"] == "IST-MERKEZ"
        assert data_kritik["toplam_kritik_urun"] > 0
        for u in data_kritik["kritik_urunler"]:
            assert u["depo"] == "IST-MERKEZ"
            assert u["stok_miktari"] <= u["minimum_stok"]

        res_ozet = await session.call_tool("depo_ozeti", {})
        data_ozet = parse_tool_json(res_ozet)
        assert data_ozet["genel_ozet"]["depo_sayisi"] == 5
        assert data_ozet["genel_ozet"]["toplam_urun_cesidi"] == 240
        assert len(data_ozet["depolar"]) == 5


async def test_stok_hareketi_ekle_standart_rol_reddedilir(
    envanter_server: FastMCP,
    standart_token: str,
) -> None:
    """'yetkili' rolüne sahip olmayan kullanıcı stok_hareketi_ekle çağırdığında hata almalıdır."""
    async with mcp_session(envanter_server, standart_token) as session:
        once = parse_tool_json(await session.call_tool("stok_sorgula", {"urun_kodu": "URN-0001"}))
        onceki_stok = once["urunler"][0]["stok_miktari"]

        res = await session.call_tool(
            "stok_hareketi_ekle",
            {
                "urun_kodu": "URN-0001",
                "hareket_tipi": "giris",
                "miktar": 5,
                "aciklama": "Yetkisiz deneme testi",
            },
        )
        assert res.isError is True
        hata = extract_error_text(res)
        assert "yetkili" in hata.lower()

        sonra = parse_tool_json(await session.call_tool("stok_sorgula", {"urun_kodu": "URN-0001"}))
        assert sonra["urunler"][0]["stok_miktari"] == onceki_stok


async def test_stok_hareketi_ekle_yetkili_rol_giris_ve_cikis_isler(
    envanter_server: FastMCP,
    yetkili_token: str,
) -> None:
    """'yetkili' rolü ile stok girişi ve çıkışı veritabanında kalıcı olarak güncellenmelidir."""
    async with mcp_session(envanter_server, yetkili_token) as session:
        once = parse_tool_json(await session.call_tool("stok_sorgula", {"urun_kodu": "URN-0001"}))
        baslangic_stok = once["urunler"][0]["stok_miktari"]

        res_giris = await session.call_tool(
            "stok_hareketi_ekle",
            {
                "urun_kodu": "URN-0001",
                "hareket_tipi": "giris",
                "miktar": 15,
                "aciklama": "Test irsaliyesi ile mal kabul",
            },
        )
        giris_data = parse_tool_json(res_giris)
        assert giris_data["durum"] == "basarili"
        assert giris_data["hareket"]["onceki_stok"] == baslangic_stok
        assert giris_data["hareket"]["yeni_stok"] == baslangic_stok + 15

        res_cikis = await session.call_tool(
            "stok_hareketi_ekle",
            {
                "urun_kodu": "URN-0001",
                "hareket_tipi": "cikis",
                "miktar": 5,
                "aciklama": "Test sevkiyat çıkışı",
            },
        )
        cikis_data = parse_tool_json(res_cikis)
        assert cikis_data["hareket"]["yeni_stok"] == baslangic_stok + 10

        sonra = parse_tool_json(await session.call_tool("stok_sorgula", {"urun_kodu": "URN-0001"}))
        assert sonra["urunler"][0]["stok_miktari"] == baslangic_stok + 10


async def test_envanter_hatali_girdiler_anlasilir_hata_doner(
    envanter_server: FastMCP,
    yetkili_token: str,
) -> None:
    """Boş filtre, geçersiz depo, olmayan ürün ve yetersiz stok durumları hata üretmelidir."""
    async with mcp_session(envanter_server, yetkili_token) as session:
        res_bos = await session.call_tool("stok_sorgula", {})
        assert res_bos.isError is True
        assert "en az bir" in extract_error_text(res_bos).lower()

        res_depo = await session.call_tool("depo_ozeti", {"depo": "OLMAYAN-DEPO"})
        assert res_depo.isError is True
        assert "geçersiz depo" in extract_error_text(res_depo).lower()

        res_urun = await session.call_tool(
            "stok_hareketi_ekle",
            {
                "urun_kodu": "URN-9999",
                "hareket_tipi": "giris",
                "miktar": 3,
                "aciklama": "Olmayan ürün testi",
            },
        )
        assert res_urun.isError is True
        assert "bulunamadı" in extract_error_text(res_urun).lower()

        res_yetersiz = await session.call_tool(
            "stok_hareketi_ekle",
            {
                "urun_kodu": "URN-0001",
                "hareket_tipi": "cikis",
                "miktar": 99999,
                "aciklama": "Aşırı çıkış testi",
            },
        )
        assert res_yetersiz.isError is True
        assert "yetersiz stok" in extract_error_text(res_yetersiz).lower()

        res_sifir = await session.call_tool(
            "stok_hareketi_ekle",
            {
                "urun_kodu": "URN-0001",
                "hareket_tipi": "giris",
                "miktar": 0,
                "aciklama": "Sıfır miktar testi",
            },
        )
        assert res_sifir.isError is True
