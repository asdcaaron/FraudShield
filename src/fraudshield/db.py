"""Database engine, ORM models, and schema bootstrap for FraudShield.

Five tables per the blueprint: transactions, scores, alerts, users,
audit_logs. Types are written to be portable across PostgreSQL (production
target: JSONB columns, tz-aware timestamps, composite indexes) and SQLite
(testing target: JSON stored as TEXT). The connection is configured solely via
``DATABASE_URL``; the default points at the docker-compose Postgres instance.
"""

from __future__ import annotations

import os

import pandas as pd
from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

DEFAULT_DATABASE_URL = (
    "postgresql+psycopg://fraudshield:fraudshield@localhost:5433/fraudshield"
)


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


class Base(DeclarativeBase):
    pass


def json_type():
    """JSONB on PostgreSQL, plain JSON elsewhere (tests run on SQLite)."""
    return JSONB().with_variant(JSON, "sqlite")


class Transaction(Base):
    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    card_token: Mapped[str] = mapped_column(String(32), nullable=False)
    card_last4: Mapped[str] = mapped_column(String(4), nullable=False)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    merchant: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    merch_latitude: Mapped[float] = mapped_column(Float, nullable=False)
    merch_longitude: Mapped[float] = mapped_column(Float, nullable=False)
    trans_ts: Mapped[pd.Timestamp] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        CheckConstraint("amount > 0", name="ck_transactions_amount_positive"),
        Index("ix_transactions_card_ts", "card_token", "trans_ts"),
    )


class Score(Base):
    __tablename__ = "scores"

    transaction_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("transactions.id"), primary_key=True
    )
    score: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    level: Mapped[str] = mapped_column(String(8), nullable=False)
    reasons: Mapped[dict] = mapped_column(json_type(), nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)

    __table_args__ = (
        CheckConstraint("score BETWEEN 0 AND 100", name="ck_scores_range"),
    )


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    transaction_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("transactions.id"), nullable=False, unique=True
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="Open")
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_by: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=True
    )
    reviewed_at: Mapped[pd.Timestamp | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('Open', 'Fraud', 'False Alarm')",
            name="ck_alerts_status",
        ),
        Index("ix_alerts_status_id", "status", "id"),
    )


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), nullable=False)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    created_at: Mapped[pd.Timestamp] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    __table_args__ = (
        CheckConstraint("role IN ('analyst', 'admin')", name="ck_users_role"),
        UniqueConstraint("username", name="uq_users_username"),
    )


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id"), nullable=True
    )
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    target_type: Mapped[str] = mapped_column(String(32), nullable=False)
    target_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    details: Mapped[dict] = mapped_column(json_type(), nullable=False)
    created_at: Mapped[pd.Timestamp] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    __table_args__ = (
        Index("ix_audit_target_time", "target_id", "created_at"),
    )


_engine = None
_Session = None


def get_engine():
    global _engine, _Session
    if _engine is None:
        url = database_url()
        _engine = create_engine(url, pool_pre_ping=True, future=True)
        _Session = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
    return _engine


def session_factory():
    get_engine()
    return _Session()


def init_schema() -> None:
    """Create all tables if absent (idempotent)."""
    Base.metadata.create_all(get_engine())


def database_alive() -> bool:
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
