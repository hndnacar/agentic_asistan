"""MCP Inspector ve geliştirme testleri için JWT Bearer token üreten CLI aracı.

Kullanım örnekleri:
    python -m servers.common.token_cli --rol yetkili --sub admin@ornek-kurum.local
    python -m servers.common.token_cli --rol standart --sub izleyici@ornek-kurum.local
"""

from __future__ import annotations

import argparse

from servers.common.auth import create_access_token, load_jwt_settings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kurumsal Agentic Asistan MCP sunucuları için JWT Bearer token üretir."
    )
    parser.add_argument(
        "--sub",
        default="demo.kullanici@ornek-kurum.local",
        help="Kullanıcı kimliği (sub claim). Varsayılan: demo.kullanici@ornek-kurum.local",
    )
    parser.add_argument(
        "--rol",
        default="yetkili",
        help="Kullanıcı rolü ('yetkili' veya 'standart'). Varsayılan: yetkili",
    )
    parser.add_argument(
        "--dakika",
        type=int,
        default=None,
        help="Geçerlilik süresi (dakika). Boş bırakılırsa .env içindeki varsayılan kullanılır.",
    )
    args = parser.parse_args()

    settings = load_jwt_settings()
    token = create_access_token(
        sub=args.sub,
        rol=args.rol,
        settings=settings,
        expires_in_minutes=args.dakika,
    )
    print(token)


if __name__ == "__main__":
    main()
