"""Seed (or refresh) the two demo accounts for the hardened service.

Credentials default to values safe for a local demo; override through
FRAUDSHIELD_ADMIN_PASSWORD / FRAUDSHIELD_ANALYST_PASSWORD. Passwords are
bcrypt-hashed before storage; this script prints usernames only.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from fraudshield import auth, db  # noqa: E402

ANALYST_USER = "analyst.demo"
ADMIN_USER = "admin"
ANALYST_PASSWORD = os.environ.get("FRAUDSHIELD_ANALYST_PASSWORD", "Analyst_Demo_1")
ADMIN_PASSWORD = os.environ.get("FRAUDSHIELD_ADMIN_PASSWORD", "ChangeMe_Admin_1")


def upsert(session, username: str, password: str, role: str) -> None:
    user = session.execute(
        select(db.User).where(db.User.username == username)
    ).scalar_one_or_none()
    if user is None:
        session.add(
            db.User(
                username=username,
                password_hash=auth.hash_password(password),
                role=role,
                created_at=datetime.now(timezone.utc),
                is_active=True,
            )
        )
        print(f"created {username} ({role})")
    else:
        user.password_hash = auth.hash_password(password)
        user.role = role
        user.is_active = True
        print(f"refreshed {username} ({role})")


def main() -> None:
    db.init_schema()
    session = db.session_factory()
    try:
        upsert(session, ANALYST_USER, ANALYST_PASSWORD, "analyst")
        upsert(session, ADMIN_USER, ADMIN_PASSWORD, "admin")
        session.commit()
    finally:
        session.close()


if __name__ == "__main__":
    main()
