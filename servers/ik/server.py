"""İnsan Kaynakları (İK) FastMCP Sunucusu.

Sunulan MCP araçları:
- `izin_bakiyesi_sorgula` (Okuma — tüm geçerli JWT sahipleri)
- `izin_talebi_olustur` (Yazma — yalnızca 'yetkili' rolü)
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
from servers.ik.db import IKRepository
from servers.ik.seed import seed_ik_db

load_dotenv()


def create_ik_server(
    *,
    db_path: str | Path | None = None,
    jwt_settings: JWTSettings | None = None,
    host: str = "0.0.0.0",
    port: int = 8002,
    public_url: str | None = None,
    stateless_http: bool = False,
    auto_seed: bool = True,
) -> FastMCP:
    """İK FastMCP sunucu örneğini oluşturur ve araçlarını kaydeder."""
    resolved_db = Path(db_path or os.getenv("IK_DB_PATH", "data/ik.db"))
    if auto_seed:
        seed_ik_db(resolved_db, force=False)

    repo = IKRepository(resolved_db)
    resolved_jwt = jwt_settings or load_jwt_settings()
    resolved_public_url = public_url or os.getenv("IK_PUBLIC_URL", f"http://localhost:{port}")

    mcp = FastMCP(
        name="ik-mcp-sunucusu",
        instructions=(
            "Kurumsal İnsan Kaynakları (İK) izin yönetimi MCP sunucusu. "
            "Çalışanların yıllık, mazeret ve hastalık izin bakiyelerini sorgulama "
            "ve (yalnızca 'yetkili' rolü için) yeni izin talebi oluşturma işlemlerini sunar."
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
                "service": "ik",
                "calisan_sayisi": repo.calisan_sayisi(),
            }
        )

    @mcp.tool()
    def izin_bakiyesi_sorgula(
        calisan_id: Annotated[
            str | None,
            Field(
                default=None,
                description=(
                    "Çalışanın benzersiz sicil numarası (büyük/küçük harf duyarsız). "
                    "Örnek: 'EMP-1001'. Sicil numarası biliniyorsa bu alanı tercih edin."
                ),
            ),
        ] = None,
        ad_soyad: Annotated[
            str | None,
            Field(
                default=None,
                description=(
                    "Çalışanın adı veya soyadı (kısmi eşleşme destekler). "
                    "Örnek: 'Selin' veya 'Karahan'. Sicil numarası bilinmiyorsa kullanın."
                ),
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Bir çalışanın yıllık, mazeret ve hastalık izin bakiyeleri ile son izin taleplerini sorgular.

        Ne zaman kullanılır:
        - Çalışanın kaç gün kalan yıllık, mazeret veya hastalık izni olduğunu öğrenmek için.
        - Yeni bir izin talebi oluşturmadan önce yeterli bakiye bulunup bulunmadığını kontrol etmek için.

        Notlar:
        - `calisan_id` veya `ad_soyad` parametrelerinden en az biri verilmelidir.
        - Salt okuma aracıdır; geçerli JWT token'a sahip tüm kullanıcılar çağırabilir.
        """
        get_current_user()

        if not any(v and v.strip() for v in (calisan_id, ad_soyad)):
            raise ToolError(
                "Geçersiz girdi: En az bir arama kriteri ('calisan_id' veya 'ad_soyad') "
                "belirtilmelidir."
            )

        calisanlar = repo.izin_bakiyesi_sorgula(calisan_id=calisan_id, ad_soyad=ad_soyad)
        if not calisanlar:
            raise ToolError(
                "Arama kriterine uyan çalışan kaydı bulunamadı. "
                "Lütfen geçerli bir 'calisan_id' (ör. EMP-1001) veya 'ad_soyad' girin."
            )

        return {
            "toplam_bulunan": len(calisanlar),
            "calisanlar": calisanlar,
        }

    @mcp.tool()
    def izin_talebi_olustur(
        calisan_id: Annotated[
            str,
            Field(
                min_length=3,
                max_length=32,
                description="İzin talebi oluşturulacak çalışanın sicil numarası. Örnek: 'EMP-1001'.",
            ),
        ],
        izin_turu: Annotated[
            Literal["yillik", "mazeret", "hastalik"],
            Field(
                description=(
                    "Talep edilen izin türü: yıllık ücretli izin için 'yillik', "
                    "mazeret izni için 'mazeret', hastalık/rapor izni için 'hastalik'."
                ),
            ),
        ],
        baslangic_tarihi: Annotated[
            str,
            Field(
                pattern=r"^\d{4}-\d{2}-\d{2}$",
                description="İzin başlangıç tarihi, ISO 8601 'YYYY-AA-GG' formatında. Örnek: '2026-12-10'.",
            ),
        ],
        bitis_tarihi: Annotated[
            str,
            Field(
                pattern=r"^\d{4}-\d{2}-\d{2}$",
                description=(
                    "İzin bitiş tarihi (dahil), ISO 8601 'YYYY-AA-GG' formatında. "
                    "Başlangıç tarihine eşit veya daha ileri olmalıdır. Örnek: '2026-12-12'."
                ),
            ),
        ],
        aciklama: Annotated[
            str,
            Field(
                min_length=3,
                max_length=300,
                description="İzin talebinin kısa gerekçesi. Örnek: 'Yıl sonu aile ziyareti'.",
            ),
        ],
    ) -> dict[str, Any]:
        """Belirtilen çalışan adına yeni bir izin talebi kaydeder ve ilgili izin bakiyesini günceller.

        Ne zaman kullanılır:
        - Bir çalışan için belirli tarih aralığında resmi izin talebi açmak ve
          kullanılan izin gününü bakiyeden düşmek için.

        Yetki Kısıtı (ÖNEMLİ):
        - Bu araç veritabanında değişiklik yapar; YALNIZCA JWT token'ındaki rolü
          'yetkili' olan kullanıcılar tarafından çalıştırılabilir.
        - 'yetkili' olmayan roller için anlaşılır bir yetkisiz işlem hatası döner.

        İş Kuralları:
        - Tarihler 'YYYY-AA-GG' biçiminde ve `bitis_tarihi >= baslangic_tarihi` olmalıdır.
        - Çalışanın ilgili izin türünde yeterli kalan günü bulunmalıdır.
        - Aynı çalışanın aktif (beklemede/onaylandi) başka bir izin talebiyle tarih çakışması olamaz.
        """
        kullanici = require_yetkili_role("izin_talebi_olustur")

        try:
            talep = repo.izin_talebi_olustur(
                calisan_id=calisan_id,
                izin_turu=izin_turu,
                baslangic_tarihi=baslangic_tarihi,
                bitis_tarihi=bitis_tarihi,
                aciklama=aciklama,
                olusturan=kullanici["kullanici"],
            )
        except (ValueError, LookupError) as exc:
            raise ToolError(str(exc)) from exc

        return {
            "durum": "basarili",
            "mesaj": (
                f"{talep['ad_soyad']} ({talep['calisan_id']}) için {talep['talep_id']} numaralı "
                f"{talep['gun_sayisi']} günlük '{talep['izin_turu']}' izin talebi oluşturuldu. "
                f"Kalan {talep['izin_turu']} izni: {talep['guncel_bakiye']['kalan']} gün."
            ),
            "talep": talep,
        }

    return mcp


def main() -> None:
    host = os.getenv("IK_HOST", "0.0.0.0")
    port = int(os.getenv("IK_PORT", "8002"))
    log_level = os.getenv("IK_LOG_LEVEL", "INFO")

    mcp = create_ik_server(host=host, port=port, auto_seed=True)
    run_http_server(mcp, host=host, port=port, log_level=log_level)


if __name__ == "__main__":
    main()
