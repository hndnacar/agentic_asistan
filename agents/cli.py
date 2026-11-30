"""Kurumsal Agentic Asistan FastAPI `/chat` servisi için etkileşimli CLI istemcisi.

Kullanım:
    python -m agents.cli --url http://localhost:8000 --rol yetkili
"""

from __future__ import annotations

import argparse
import uuid

import httpx


def _onay_sor(onay_mesaji: str) -> bool:
    print("\n" + "=" * 60)
    print("[ONAY GEREKİYOR]")
    print(onay_mesaji)
    print("=" * 60)
    while True:
        cevap = input("Bu işlemi onaylıyor musunuz? [E/h]: ").strip().lower()
        if cevap in {"e", "evet", "y", "yes", ""}:
            return True
        if cevap in {"h", "hayir", "hayır", "n", "no"}:
            return False
        print("Lütfen 'E' (evet) veya 'h' (hayır) girin.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kurumsal Agentic Asistan /chat uç noktası için CLI istemcisi."
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Agent FastAPI sunucu adresi. Varsayılan: http://localhost:8000",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Oturum kimliği (boş bırakılırsa otomatik üretilir).",
    )
    parser.add_argument(
        "--rol",
        choices=["standart", "yetkili"],
        default="standart",
        help="MCP çağrılarında kullanılacak rol. Varsayılan: standart",
    )
    parser.add_argument(
        "--kullanici",
        default="cli.kullanici@ornek-kurum.local",
        help="Kurgusal kullanıcı kimliği.",
    )
    args = parser.parse_args()

    session_id = args.session_id or f"cli-{uuid.uuid4().hex[:8]}"
    base_url = args.url.rstrip("/")

    print("=" * 60)
    print("Kurumsal Agentic Asistan — CLI İstemcisi")
    print(f"Sunucu     : {base_url}")
    print(f"Oturum ID  : {session_id}")
    print(f"Rol        : {args.rol}")
    print("Komutlar   : /yeni (yeni oturum), /cikis (çıkış)")
    print("=" * 60)

    with httpx.Client(timeout=180.0) as client:
        try:
            health = client.get(f"{base_url}/health")
            health.raise_for_status()
            h_data = health.json()
            print(
                f"Bağlantı hazır | LLM: {h_data.get('llm_provider')} "
                f"({h_data.get('llm_model')})\n"
            )
        except (httpx.HTTPError, ValueError) as exc:
            print(f"[Uyarı] /health kontrolü başarısız: {exc}\n")

        while True:
            try:
                mesaj = input("Siz > ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nÇıkılıyor...")
                break

            if not mesaj:
                continue
            if mesaj.lower() in {"/cikis", "/çıkış", "exit", "quit"}:
                print("Görüşmek üzere!")
                break
            if mesaj.lower() == "/yeni":
                session_id = f"cli-{uuid.uuid4().hex[:8]}"
                print(f"Yeni oturum başlatıldı: {session_id}\n")
                continue

            payload = {
                "session_id": session_id,
                "message": mesaj,
                "rol": args.rol,
                "kullanici": args.kullanici,
            }
            try:
                resp = client.post(f"{base_url}/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
            except (httpx.HTTPError, ValueError) as exc:
                print(f"[Hata] İstek başarısız: {exc}\n")
                continue

            while data.get("durum") == "onay_bekliyor":
                karar = _onay_sor(data.get("yanit", "İşlem onayı gerekiyor."))
                try:
                    resp = client.post(
                        f"{base_url}/chat",
                        json={
                            "session_id": session_id,
                            "onay": karar,
                            "rol": args.rol,
                            "kullanici": args.kullanici,
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                except (httpx.HTTPError, ValueError) as exc:
                    print(f"[Hata] Onay yanıtı gönderilemedi: {exc}\n")
                    break

            ajan = data.get("secilen_ajan") or "asistan"
            print(f"\nAsistan [{ajan}] > {data.get('yanit', '')}\n")


if __name__ == "__main__":
    main()
