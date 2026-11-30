"""JWT/Bearer kimlik doğrulama ve rol tabanlı yetkilendirme (RBAC) modülü.

Her iki FastMCP sunucusu (envanter ve ik) gelen HTTP isteklerindeki
`Authorization: Bearer <token>` başlığını bu modüldeki `JWTTokenVerifier` ile doğrular.
Veri değiştiren (yazma) tool'lar `require_yetkili_role` çağrısı ile yalnızca
`rol == "yetkili"` yetkisine sahip kullanıcılara izin verir.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from dotenv import load_dotenv
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp.exceptions import ToolError

load_dotenv()

DEFAULT_JWT_SECRET = "gelistirme-icin-guclu-gizli-anahtar-degistiriniz-2026"
DEFAULT_JWT_ALGORITHM = "HS256"
DEFAULT_JWT_ISSUER = "kurumsal-agentic-asistan"
DEFAULT_EXPIRE_MINUTES = 120
YETKILI_ROL = "yetkili"


@dataclass(frozen=True)
class JWTSettings:
    """JWT doğrulama ve üretim yapılandırması."""

    secret_key: str
    algorithm: str = DEFAULT_JWT_ALGORITHM
    issuer: str = DEFAULT_JWT_ISSUER
    default_expire_minutes: int = DEFAULT_EXPIRE_MINUTES


def load_jwt_settings() -> JWTSettings:
    """Ortam değişkenlerinden JWT ayarlarını yükler."""
    return JWTSettings(
        secret_key=os.getenv("JWT_SECRET_KEY", DEFAULT_JWT_SECRET),
        algorithm=os.getenv("JWT_ALGORITHM", DEFAULT_JWT_ALGORITHM),
        issuer=os.getenv("JWT_ISSUER", DEFAULT_JWT_ISSUER),
        default_expire_minutes=int(
            os.getenv("JWT_DEFAULT_EXPIRE_MINUTES", str(DEFAULT_EXPIRE_MINUTES))
        ),
    )


def create_access_token(
    sub: str,
    rol: str = "standart",
    *,
    settings: JWTSettings | None = None,
    expires_in_minutes: int | None = None,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    """Test ve geliştirme amaçlı imzalı bir JWT Bearer token üretir.

    Args:
        sub: Kullanıcı kimliği veya e-posta adresi (ör. "ayse.yilmaz@ornek-kurum.local").
        rol: Kullanıcının yetki rolü. Yazma işlemleri için "yetkili" olmalıdır;
            salt okuma için "standart" veya "izleyici" kullanılabilir.
        settings: Özel JWTSettings; verilmezse ortam değişkenlerinden yüklenir.
        expires_in_minutes: Token geçerlilik süresi (dakika). Negatif değer verilirse
            süresi dolmuş token üretir (test senaryoları için).
        extra_claims: Payload içine eklenecek isteğe bağlı ek alanlar.
    """
    cfg = settings or load_jwt_settings()
    ttl = cfg.default_expire_minutes if expires_in_minutes is None else expires_in_minutes
    now = datetime.now(UTC)
    exp = now + timedelta(minutes=ttl)

    payload: dict[str, Any] = {
        "sub": sub,
        "rol": rol,
        "iss": cfg.issuer,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    if extra_claims:
        payload.update(extra_claims)

    return jwt.encode(payload, cfg.secret_key, algorithm=cfg.algorithm)


class JWTTokenVerifier(TokenVerifier):
    """Official MCP SDK `TokenVerifier` protokolünü uygulayan JWT doğrulayıcı."""

    def __init__(self, settings: JWTSettings | None = None) -> None:
        self.settings = settings or load_jwt_settings()

    async def verify_token(self, token: str) -> AccessToken | None:
        """Bearer JWT token'ı imza, süre, issuer ve rol açısından doğrular.

        Geçersiz veya süresi dolmuş token durumunda `None` döner; bu durumda
        FastMCP `RequireAuthMiddleware` istemciye HTTP 401 Unauthorized yanıtı verir.
        """
        if not token or not token.strip():
            return None

        try:
            payload = jwt.decode(
                token,
                self.settings.secret_key,
                algorithms=[self.settings.algorithm],
                issuer=self.settings.issuer,
                options={"require": ["sub", "exp", "iss"]},
            )
        except jwt.PyJWTError:
            return None

        sub = payload.get("sub")
        rol = payload.get("rol") or payload.get("role")
        if not isinstance(sub, str) or not sub.strip():
            return None
        if not isinstance(rol, str) or not rol.strip():
            return None

        exp_raw = payload.get("exp")
        expires_at = int(exp_raw) if isinstance(exp_raw, (int, float)) else None

        return AccessToken(
            token=token,
            client_id=sub,
            subject=sub,
            scopes=[f"rol:{rol.strip().lower()}"],
            expires_at=expires_at,
            claims=payload,
        )


def build_auth_settings(resource_server_url: str, issuer_url: str | None = None) -> AuthSettings:
    """FastMCP sunucusu için `AuthSettings` yapılandırması oluşturur."""
    resolved_issuer = issuer_url or resource_server_url
    return AuthSettings(
        issuer_url=resolved_issuer,  # type: ignore[arg-type]
        resource_server_url=resource_server_url,  # type: ignore[arg-type]
        validate_token_resource=False,
    )


def get_current_user() -> dict[str, str]:
    """Aktif istek bağlamındaki doğrulanmış kullanıcı bilgisini döndürür."""
    access_token = get_access_token()
    if access_token is None:
        raise ToolError(
            "Kimlik doğrulama bilgisi bulunamadı. Lütfen geçerli bir "
            "'Authorization: Bearer <JWT>' başlığı ile istek gönderin."
        )
    claims = access_token.claims or {}
    rol = str(claims.get("rol") or claims.get("role") or "tanimsiz").strip().lower()
    kullanici = str(access_token.subject or access_token.client_id or "bilinmeyen")
    return {"kullanici": kullanici, "rol": rol}


def require_yetkili_role(tool_adi: str) -> dict[str, str]:
    """Yazma işlemleri için kullanıcının 'yetkili' rolünde olmasını zorunlu kılar.

    Rol 'yetkili' değilse LLM'in ve son kullanıcının açıkça anlayacağı bir
    `ToolError` fırlatır.
    """
    user = get_current_user()
    if user["rol"] != YETKILI_ROL:
        raise ToolError(
            f"Yetkisiz işlem: '{tool_adi}' aracı yalnızca '{YETKILI_ROL}' rolüne sahip "
            f"kullanıcılar tarafından çalıştırılabilir. Mevcut rolünüz: '{user['rol']}'. "
            "Lütfen 'yetkili' rolüne sahip bir JWT token ile tekrar deneyin."
        )
    return user
