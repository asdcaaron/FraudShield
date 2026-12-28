"""Password hashing, JWT issuing/verification, and RBAC dependencies.

- Passwords are hashed with bcrypt via pwdlib; plaintext never leaves the
  request scope and is never logged or persisted.
- Tokens are short-lived signed JWTs (HS256) carrying username, role, and uid.
  The signing secret comes from ``FRAUDSHIELD_JWT_SECRET``; the fallback
  development secret is explicitly insecure and must be overridden for any
  deployment beyond the local demo.
- The simulator/service path may instead present ``X-API-Key`` matching
  ``FRAUDSHIELD_API_KEY`` (checked in constant time), which authorizes
  transaction ingestion only.
"""

from __future__ import annotations

import os
import secrets
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pwdlib import PasswordHash
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import db

_hasher = PasswordHash.recommended()

JWT_ALGORITHM = "HS256"
JWT_ISSUER = "fraudshield"

DEV_SECRET = "dev-insecure-secret-change-me"


def jwt_secret() -> str:
    return os.environ.get("FRAUDSHIELD_JWT_SECRET", DEV_SECRET)


def token_lifetime_minutes() -> int:
    return int(os.environ.get("FRAUDSHIELD_JWT_TTL_MINUTES", "60"))


def api_key() -> str | None:
    return os.environ.get("FRAUDSHIELD_API_KEY") or None


def hash_password(plain: str) -> str:
    return _hasher.hash(plain)


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return _hasher.verify(plain, hashed)
    except Exception:
        return False


def create_token(user: db.User) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "iss": JWT_ISSUER,
        "sub": user.username,
        "role": user.role,
        "uid": user.id,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=token_lifetime_minutes())).timestamp()),
    }
    return jwt.encode(payload, jwt_secret(), algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> dict:
    try:
        payload = jwt.decode(
            token,
            jwt_secret(),
            algorithms=[JWT_ALGORITHM],
            issuer=JWT_ISSUER,
            options={"require": ["exp", "sub", "role", "uid"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "token expired") from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid token") from exc
    return payload


_bearer = HTTPBearer(auto_error=False)


def load_user_from_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> db.User:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = decode_token(credentials.credentials)
    session: Session = db.session_factory()
    try:
        user = session.execute(
            select(db.User).where(db.User.username == payload["sub"])
        ).scalar_one_or_none()
    finally:
        session.close()
    if user is None or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "unknown or inactive user")
    return user


def require_role(*roles: str):
    def dependency(user: db.User = Depends(load_user_from_token)) -> db.User:
        if user.role not in roles:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                f"role '{user.role}' is not allowed to perform this action",
            )
        return user

    return dependency


def service_or_admin(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    x_api_key: str | None = None,
) -> db.User | None:
    """Authorize transaction ingestion: valid service API key OR admin JWT.

    Returns the acting ``User`` (admin) when a JWT was used, or ``None`` for
    the API-key service path so callers know no reviewer identity applies.
    """
    provided = x_api_key or ""
    expected = api_key()
    if expected and provided and secrets.compare_digest(provided, expected):
        return None
    user = load_user_from_token(credentials)
    if user.role != "admin":
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "transaction ingestion requires the admin role or a service API key",
        )
    return user
