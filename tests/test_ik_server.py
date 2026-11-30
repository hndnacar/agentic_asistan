"""İK MCP sunucusu, izin bakiyesi, izin talebi, rol kontrolü ve hata testleri."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from tests.conftest import extract_error_text, mcp_session, parse_tool_json


async def test_izin_bakiyesi_sorgula_id_ve_isim_ile_calisir(
    ik_server: FastMCP,
    standart_token: str,
) -> None:
    """Standart rol ile sicil no ve ad-soyad üzerinden izin bakiyesi sorgulanabilmelidir."""
    async with mcp_session(ik_server, standart_token) as session:
        res_id = await session.call_tool("izin_bakiyesi_sorgula", {"calisan_id": "EMP-1001"})
        data_id = parse_tool_json(res_id)
        assert data_id["toplam_bulunan"] == 1
        calisan = data_id["calisanlar"][0]
        assert calisan["calisan_id"] == "EMP-1001"
        assert calisan["ad_soyad"] == "Selin Karahan"
        assert calisan["izin_bakiyeleri"]["yillik"]["kalan"] == 14
        assert len(calisan["son_izin_talepleri"]) >= 1

        res_isim = await session.call_tool("izin_bakiyesi_sorgula", {"ad_soyad": "Yalçınkaya"})
        data_isim = parse_tool_json(res_isim)
        assert data_isim["toplam_bulunan"] == 1
        assert data_isim["calisanlar"][0]["calisan_id"] == "EMP-1003"


async def test_izin_talebi_olustur_standart_rol_reddedilir(
    ik_server: FastMCP,
    standart_token: str,
) -> None:
    """'yetkili' rolünde olmayan kullanıcı izin_talebi_olustur çağırdığında reddedilmelidir."""
    async with mcp_session(ik_server, standart_token) as session:
        once = parse_tool_json(
            await session.call_tool("izin_bakiyesi_sorgula", {"calisan_id": "EMP-1001"})
        )
        onceki_kalan = once["calisanlar"][0]["izin_bakiyeleri"]["yillik"]["kalan"]

        res = await session.call_tool(
            "izin_talebi_olustur",
            {
                "calisan_id": "EMP-1001",
                "izin_turu": "yillik",
                "baslangic_tarihi": "2026-12-10",
                "bitis_tarihi": "2026-12-12",
                "aciklama": "Yetkisiz rol ile izin talebi denemesi",
            },
        )
        assert res.isError is True
        hata = extract_error_text(res)
        assert "yetkili" in hata.lower()

        sonra = parse_tool_json(
            await session.call_tool("izin_bakiyesi_sorgula", {"calisan_id": "EMP-1001"})
        )
        assert sonra["calisanlar"][0]["izin_bakiyeleri"]["yillik"]["kalan"] == onceki_kalan


async def test_izin_talebi_olustur_yetkili_rol_bakiyeyi_gunceller(
    ik_server: FastMCP,
    yetkili_token: str,
) -> None:
    """'yetkili' rolü ile izin talebi oluşturulmalı ve kalan bakiye doğru düşülmelidir."""
    async with mcp_session(ik_server, yetkili_token) as session:
        once = parse_tool_json(
            await session.call_tool("izin_bakiyesi_sorgula", {"calisan_id": "EMP-1001"})
        )
        onceki_kalan = once["calisanlar"][0]["izin_bakiyeleri"]["yillik"]["kalan"]

        res = await session.call_tool(
            "izin_talebi_olustur",
            {
                "calisan_id": "EMP-1001",
                "izin_turu": "yillik",
                "baslangic_tarihi": "2026-12-14",
                "bitis_tarihi": "2026-12-16",
                "aciklama": "Yıl sonu planlı izin",
            },
        )
        data = parse_tool_json(res)
        assert data["durum"] == "basarili"
        assert data["talep"]["gun_sayisi"] == 3
        assert data["talep"]["durum"] == "beklemede"
        assert data["talep"]["guncel_bakiye"]["kalan"] == onceki_kalan - 3

        sonra = parse_tool_json(
            await session.call_tool("izin_bakiyesi_sorgula", {"calisan_id": "EMP-1001"})
        )
        assert sonra["calisanlar"][0]["izin_bakiyeleri"]["yillik"]["kalan"] == onceki_kalan - 3

        # Aynı tarihlerle ikinci kez talep açıldığında çakışma hatası dönmeli
        res_cakisma = await session.call_tool(
            "izin_talebi_olustur",
            {
                "calisan_id": "EMP-1001",
                "izin_turu": "yillik",
                "baslangic_tarihi": "2026-12-15",
                "bitis_tarihi": "2026-12-17",
                "aciklama": "Çakışan tarih testi",
            },
        )
        assert res_cakisma.isError is True
        assert "çakışma" in extract_error_text(res_cakisma).lower()


async def test_ik_hatali_girdiler_anlasilir_hata_doner(
    ik_server: FastMCP,
    yetkili_token: str,
) -> None:
    """Boş sorgu, ters tarih aralığı, yetersiz bakiye ve olmayan çalışan hata döndürmelidir."""
    async with mcp_session(ik_server, yetkili_token) as session:
        res_bos = await session.call_tool("izin_bakiyesi_sorgula", {})
        assert res_bos.isError is True

        res_olmayan = await session.call_tool(
            "izin_bakiyesi_sorgula",
            {"calisan_id": "EMP-9999"},
        )
        assert res_olmayan.isError is True
        assert "bulunamadı" in extract_error_text(res_olmayan).lower()

        res_ters_tarih = await session.call_tool(
            "izin_talebi_olustur",
            {
                "calisan_id": "EMP-1002",
                "izin_turu": "yillik",
                "baslangic_tarihi": "2026-12-20",
                "bitis_tarihi": "2026-12-18",
                "aciklama": "Ters tarih testi",
            },
        )
        assert res_ters_tarih.isError is True
        assert "önce olamaz" in extract_error_text(res_ters_tarih).lower()

        # EMP-1014 çalışanının kalan yıllık izni 2 gündür (20 - 18); 5 gün talep edilince reddedilmeli
        res_yetersiz = await session.call_tool(
            "izin_talebi_olustur",
            {
                "calisan_id": "EMP-1014",
                "izin_turu": "yillik",
                "baslangic_tarihi": "2026-12-21",
                "bitis_tarihi": "2026-12-25",
                "aciklama": "Yetersiz bakiye testi",
            },
        )
        assert res_yetersiz.isError is True
        assert "yetersiz" in extract_error_text(res_yetersiz).lower()

        res_format = await session.call_tool(
            "izin_talebi_olustur",
            {
                "calisan_id": "EMP-1002",
                "izin_turu": "yillik",
                "baslangic_tarihi": "10/12/2026",
                "bitis_tarihi": "12/12/2026",
                "aciklama": "Yanlış tarih formatı testi",
            },
        )
        assert res_format.isError is True
