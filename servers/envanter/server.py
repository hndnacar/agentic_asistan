"""Envanter FastMCP Sunucusu.

Sunulan MCP araçları:
- `stok_sorgula` (Okuma — tüm geçerli JWT sahipleri)
- `kritik_stok_listele` (Okuma — tüm geçerli JWT sahipleri)
- `stok_hareketi_ekle` (Yazma — yalnızca 'yetkili' rolü)
- `depo_ozeti` (Okuma — tüm geçerli JWT sahipleri)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse

from servers.common.auth import (
    JWTSettings,
    JWTTokenVerifier,
    build_auth_settings,
    get_current_user,
    load_jwt_settings,
    require_yetkili_role,
)
from servers.common.http_app import run_http_server
from servers.envanter.db import GECERLI_DEPOLAR, EnvanterRepository
from servers.envanter.seed import seed_envanter_db

load_dotenv()


def create_envanter_server(
    *,
    db_path: str | Path | None = None,
    jwt_settings: JWTSettings | None = None,
    host: str = "0.0.0.0",
    port: int = 8001,
    public_url: str | None = None,
    stateless_http: bool = False,
    auto_seed: bool = True,
) -> FastMCP:
    """Envanter FastMCP sunucu örneğini oluşturur ve araçlarını kaydeder."""
    resolved_db = Path(db_path or os.getenv("ENVANTER_DB_PATH", "data/envanter.db"))
    if auto_seed:
        seed_envanter_db(resolved_db, kayit_sayisi=240, force=False)

    repo = EnvanterRepository(resolved_db)
    resolved_jwt = jwt_settings or load_jwt_settings()
    resolved_public_url = public_url or os.getenv("ENVANTER_PUBLIC_URL", f"http://localhost:{port}")

    mcp = FastMCP(
        name="envanter-mcp-sunucusu",
        instructions=(
            "Kurumsal envanter ve depo stok yönetimi MCP sunucusu. "
            "Ürün stok sorgulama, kritik stok takibi, depo özeti alma ve "
            "(yalnızca 'yetkili' rolü için) stok giriş/çıkış hareketi kaydetme "
            "işlemleri için kullanılır."
        ),
        host=host,
        port=port,
        stateless_http=stateless_http,
        token_verifier=JWTTokenVerifier(resolved_jwt),
        auth=build_auth_settings(resolved_public_url),
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    @mcp.custom_route("/health", methods=["GET"])
    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "service": "envanter",
                "kayit_sayisi": repo.kayit_sayisi(),
            }
        )

    @mcp.tool()
    def stok_sorgula(
        urun_kodu: Annotated[
            str | None,
            Field(
                default=None,
                description=(
                    "Tam ürün kodu (büyük/küçük harf duyarsız). "
                    "Örnek: 'URN-0001'. Belirli bir ürün sorulduğunda bu alanı kullanın."
                ),
            ),
        ] = None,
        urun_adi: Annotated[
            str | None,
            Field(
                default=None,
                description=(
                    "Ürün adında geçecek anahtar kelime veya parça (kısmi eşleşme destekler). "
                    "Örnek: 'Monitör', 'Toner', 'KuzeyTek'."
                ),
            ),
        ] = None,
        depo: Annotated[
            str | None,
            Field(
                default=None,
                description=(
                    "Filtrelenecek depo kodu. Geçerli depolar: "
                    "IST-MERKEZ, ANK-LOJISTIK, IZM-EGE, BRS-URETIM, ADN-GUNEY."
                ),
            ),
        ] = None,
        limit: Annotated[
            int,
            Field(
                default=20,
                ge=1,
                le=100,
                description="Döndürülecek en fazla kayıt sayısı (1 ile 100 arasında).",
            ),
        ] = 20,
    ) -> dict[str, Any]:
        """Envanter veritabanında ürün kodu, ürün adı veya depo bazında stok bilgisi sorgular.

        Ne zaman kullanılır:
        - Belirli bir ürünün mevcut stok miktarını, minimum stok eşiğini, bulunduğu depoyu
          ve son hareket tarihini öğrenmek için.
        - Bir anahtar kelimeye veya belirli bir depoya ait ürünleri listelemek için.

        Notlar:
        - En az bir filtre (`urun_kodu`, `urun_adi` veya `depo`) verilmelidir.
        - Tüm geçerli JWT token sahipleri (standart ve yetkili) bu aracı çağırabilir.
        - Yalnızca kritik seviyedeki ürünleri görmek için bunun yerine `kritik_stok_listele`,
          depo bazlı toplam özet için `depo_ozeti` aracını seçin.
        """
        get_current_user()

        if not any(v and v.strip() for v in (urun_kodu, urun_adi, depo)):
            raise ToolError(
                "Geçersiz girdi: En az bir arama filtresi ('urun_kodu', 'urun_adi' veya 'depo') "
                "belirtilmelidir."
            )

        if depo and depo.strip().upper() not in GECERLI_DEPOLAR:
            raise ToolError(
                f"Geçersiz depo kodu: '{depo}'. Geçerli depo kodları: {', '.join(GECERLI_DEPOLAR)}."
            )

        kayitlar = repo.stok_sorgula(
            urun_kodu=urun_kodu,
            urun_adi=urun_adi,
            depo=depo,
            limit=limit,
        )
        return {
            "toplam_bulunan": len(kayitlar),
            "filtreler": {
                "urun_kodu": urun_kodu.strip().upper() if urun_kodu else None,
                "urun_adi": urun_adi.strip() if urun_adi else None,
                "depo": depo.strip().upper() if depo else None,
                "limit": limit,
            },
            "urunler": kayitlar,
        }

    @mcp.tool()
    def kritik_stok_listele(
        depo: Annotated[
            str | None,
            Field(
                default=None,
                description=(
                    "İsteğe bağlı depo kodu filtresi. Boş bırakılırsa tüm depolar taranır. "
                    "Geçerli depolar: IST-MERKEZ, ANK-LOJISTIK, IZM-EGE, BRS-URETIM, ADN-GUNEY."
                ),
            ),
        ] = None,
        sadece_tukenenler: Annotated[
            bool,
            Field(
                default=False,
                description=(
                    "True verilirse yalnızca stoğu tamamen sıfırlanmış (stok_miktari == 0) "
                    "ürünleri listeler; False iken stok_miktari <= minimum_stok olan tüm "
                    "kritik ürünleri döner."
                ),
            ),
        ] = False,
        limit: Annotated[
            int,
            Field(
                default=50,
                ge=1,
                le=200,
                description="Döndürülecek en fazla kritik ürün sayısı (1-200).",
            ),
        ] = 50,
    ) -> dict[str, Any]:
        """Stok miktarı minimum stok seviyesinde veya altında kalan kritik ürünleri listeler.

        Ne zaman kullanılır:
        - Acil sipariş verilmesi gereken, azalan veya tükenen ürünleri tespit etmek için.
        - Sonuçlar eksik miktara (`minimum_stok - stok_miktari`) göre en kritik olandan
          başlayarak sıralanır.

        Yetki:
        - Salt okuma aracıdır; geçerli JWT token'a sahip tüm kullanıcılar çağırabilir.
        """
        get_current_user()

        if depo and depo.strip().upper() not in GECERLI_DEPOLAR:
            raise ToolError(
                f"Geçersiz depo kodu: '{depo}'. Geçerli depo kodları: {', '.join(GECERLI_DEPOLAR)}."
            )

        kritikler = repo.kritik_stok_listele(
            depo=depo,
            sadece_tukenenler=sadece_tukenenler,
            limit=limit,
        )
        return {
            "toplam_kritik_urun": len(kritikler),
            "depo_filtresi": depo.strip().upper() if depo else "TUM_DEPOLAR",
            "sadece_tukenenler": sadece_tukenenler,
            "kritik_urunler": kritikler,
        }

    @mcp.tool()
    def stok_hareketi_ekle(
        urun_kodu: Annotated[
            str,
            Field(
                min_length=3,
                max_length=32,
                description="Stok hareketi eklenecek ürünün kodu. Örnek: 'URN-0001'.",
            ),
        ],
        hareket_tipi: Annotated[
            Literal["giris", "cikis"],
            Field(
                description=(
                    "Stok hareket yönü: depoya mal kabul/ekleme için 'giris', "
                    "depodan sevkiyat/kullanım düşümü için 'cikis'."
                ),
            ),
        ],
        miktar: Annotated[
            int,
            Field(
                ge=1,
                le=100000,
                description="Eklenecek veya düşülecek ürün adedi (pozitif tam sayı, en az 1).",
            ),
        ],
        aciklama: Annotated[
            str,
            Field(
                min_length=3,
                max_length=300,
                description=(
                    "Hareketin gerekçesi veya belge numarası. "
                    "Örnek: 'Tedarikçi irsaliye #IRS-402 ile mal kabul'."
                ),
            ),
        ],
    ) -> dict[str, Any]:
        """Bir ürün için stok girişi ('giris') veya stok çıkışı ('cikis') kaydeder ve stoğu günceller.

        Ne zaman kullanılır:
        - Depoya yeni ürün girişi yapıldığında veya depodan ürün çıkışı/sevkiyatı
          gerçekleştiğinde veritabanındaki stok miktarını kalıcı olarak güncellemek için.

        Yetki Kısıtı (ÖNEMLİ):
        - Bu araç veritabanında değişiklik yapar; YALNIZCA JWT token'ındaki rolü
          'yetkili' olan kullanıcılar tarafından çalıştırılabilir.
        - 'yetkili' olmayan roller için anlaşılır bir yetkisiz işlem hatası döner.

        İş Kuralları:
        - Ürün kodu envanterde kayıtlı olmalıdır.
        - 'cikis' işleminde talep edilen miktar mevcut stoktan fazla olamaz (eksi stok engellenir).
        """
        kullanici = require_yetkili_role("stok_hareketi_ekle")

        try:
            sonuc = repo.stok_hareketi_ekle(
                urun_kodu=urun_kodu,
                hareket_tipi=hareket_tipi,
                miktar=miktar,
                aciklama=aciklama,
                islem_yapan=kullanici["kullanici"],
            )
        except (ValueError, LookupError) as exc:
            raise ToolError(str(exc)) from exc

        return {
            "durum": "basarili",
            "mesaj": (
                f"{sonuc['urun_kodu']} ürünü için {sonuc['miktar']} adet "
                f"'{sonuc['hareket_tipi']}' hareketi işlendi. "
                f"Stok {sonuc['onceki_stok']} -> {sonuc['yeni_stok']} olarak güncellendi."
            ),
            "hareket": sonuc,
        }

    @mcp.tool()
    def depo_ozeti(
        depo: Annotated[
            str | None,
            Field(
                default=None,
                description=(
                    "Özeti istenen depo kodu. Boş bırakılırsa tüm depoların toplu özeti döner. "
                    "Geçerli depolar: IST-MERKEZ, ANK-LOJISTIK, IZM-EGE, BRS-URETIM, ADN-GUNEY."
                ),
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Depo bazında toplam ürün çeşidi, toplam stok adedi, kritik ve tükenen ürün özetini döner.

        Ne zaman kullanılır:
        - Üst düzey depo durumu, doluluk/çeşitlilik karşılaştırması veya hangi depoda
          kaç kritik ürün bulunduğunu tek bakışta görmek için.
        - Tek tek ürün listesi yerine toplulaştırılmış (aggregate) istatistik gerektiğinde.

        Yetki:
        - Salt okuma aracıdır; geçerli JWT token'a sahip tüm kullanıcılar çağırabilir.
        """
        get_current_user()

        if depo and depo.strip().upper() not in GECERLI_DEPOLAR:
            raise ToolError(
                f"Geçersiz depo kodu: '{depo}'. Geçerli depo kodları: {', '.join(GECERLI_DEPOLAR)}."
            )

        ozetler = repo.depo_ozeti(depo=depo)
        genel_toplam = {
            "depo_sayisi": len(ozetler),
            "toplam_urun_cesidi": sum(int(o["toplam_urun_cesidi"]) for o in ozetler),
            "toplam_stok_miktari": sum(int(o["toplam_stok_miktari"]) for o in ozetler),
            "toplam_kritik_urun": sum(int(o["kritik_stok_urun_sayisi"]) for o in ozetler),
            "toplam_tukenen_urun": sum(int(o["tukenen_urun_sayisi"]) for o in ozetler),
        }
        return {
            "genel_ozet": genel_toplam,
            "depolar": ozetler,
        }

    return mcp


def main() -> None:
    host = os.getenv("ENVANTER_HOST", "0.0.0.0")
    port = int(os.getenv("ENVANTER_PORT", "8001"))
    log_level = os.getenv("ENVANTER_LOG_LEVEL", "INFO")

    mcp = create_envanter_server(host=host, port=port, auto_seed=True)
    run_http_server(mcp, host=host, port=port, log_level=log_level)


if __name__ == "__main__":
    main()
