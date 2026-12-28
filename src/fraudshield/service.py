"""FastAPI scoring service with JWT authentication and RBAC (Phase 5).

Endpoint authorization matrix (analyst / admin):

- POST   /auth/login     public (audited for success and failure)
- POST   /transactions   admin JWT or service ``X-API-Key`` (analyst: 403)
- GET    /stats          analyst, admin
- GET    /alerts         analyst, admin
- GET    /alerts/{id}    analyst, admin
- PATCH  /alerts/{id}    analyst, admin (writes reviewer identity + audit row)
- POST   /users          admin (audited)
- GET    /users          admin (never returns password hashes)
- GET    /audit          admin

Passwords are bcrypt-hashed (pwdlib). Tokens are short-lived signed JWTs.
Card identifiers are only ever exposed masked; raw card tokens stay in the DB.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import auth, db
from .config import ARTIFACTS_DIR
from .scoring import score_transaction

BUNDLE_PATH = ARTIFACTS_DIR / "scoring_bundle.joblib"

_bundle = None


def get_bundle() -> dict:
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(BUNDLE_PATH)
    return _bundle


def masked_card(last4: str) -> str:
    return f"**** **** **** {last4}"


def audit(session: Session, action: str, target_type: str, target_id: int | None,
          details: dict, user_id: int | None) -> None:
    session.add(
        db.AuditLog(
            user_id=user_id,
            action=action,
            target_type=target_type,
            target_id=target_id,
            details=details,
            created_at=datetime.now(timezone.utc),
        )
    )


# --------------------------------------------------------------------------- #
# Pydantic contracts
# --------------------------------------------------------------------------- #


class TransactionIn(BaseModel):
    trans_ts: datetime
    card_token: str = Field(min_length=8, max_length=32)
    card_last4: str = Field(pattern=r"^\d{4}$")
    amount: float = Field(gt=0, le=1_000_000)
    merchant: str = Field(min_length=1, max_length=255)
    category: str = Field(min_length=1, max_length=64)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    merch_latitude: float = Field(ge=-90, le=90)
    merch_longitude: float = Field(ge=-180, le=180)

    @field_validator("trans_ts")
    @classmethod
    def _ts_must_be_tz_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("trans_ts must carry an explicit timezone (ISO 8601 with offset)")
        return value


class ScoreOut(BaseModel):
    transaction_id: int
    card_id_masked: str
    score: int
    level: str
    alert_created: bool
    alert_id: Optional[int] = None
    model_version: str
    reasons: list[str]
    scoring_latency_ms: float


class AlertListItem(BaseModel):
    alert_id: int
    transaction_id: int
    card_id_masked: str
    amount: float
    merchant: str
    category: str
    score: int
    level: str
    status: str
    trans_ts: datetime
    reviewed_at: Optional[datetime] = None


class AlertDetail(AlertListItem):
    reasons: list[str]
    features: dict
    model_version: str
    notes: Optional[str] = None


class AlertPatch(BaseModel):
    status: Literal["Fraud", "False Alarm"]
    notes: Optional[str] = None


class AlertListOut(BaseModel):
    items: list[AlertListItem]
    limit: int
    offset: int
    total_returned: int


class StatsOut(BaseModel):
    scored_last_24h: int
    open_alerts: int
    confirmed_fraud: int
    false_alarms: int
    false_alarm_rate: float
    window_start: Optional[datetime] = None
    window_end: Optional[datetime] = None


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str
    expires_in_minutes: int


class UserCreateIn(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=10, max_length=128)
    role: Literal["analyst", "admin"]


class UserOut(BaseModel):
    id: int
    username: str
    role: str
    is_active: bool
    created_at: datetime


class AuditOut(BaseModel):
    id: int
    user_id: Optional[int]
    action: str
    target_type: str
    target_id: Optional[int]
    details: dict
    created_at: datetime


# --------------------------------------------------------------------------- #
# App + routes
# --------------------------------------------------------------------------- #


def create_app() -> FastAPI:
    app = FastAPI(
        title="FraudShield Scoring API",
        version="1.0.0",
        description=(
            "Real-time transaction fraud scoring for the simulated Sparkov "
            "environment. JWT-protected; see /docs for the full contract."
        ),
    )

    @app.on_event("startup")
    def _startup() -> None:
        db.init_schema()

    # ----------------------------------------------------------------- auth

    @app.post("/auth/login", response_model=TokenOut)
    def login(payload: LoginIn):
        session: Session = db.session_factory()
        try:
            user = session.execute(
                select(db.User).where(db.User.username == payload.username)
            ).scalar_one_or_none()
            ok = user is not None and user.is_active and auth.verify_password(
                payload.password, user.password_hash
            )
            audit(
                session,
                action="auth.login_succeeded" if ok else "auth.login_failed",
                target_type="user",
                target_id=user.id if user else None,
                details={"username": payload.username},
                user_id=user.id if (ok and user) else None,
            )
            session.commit()
            if not ok:
                raise HTTPException(status_code=401, detail="invalid credentials")
            return TokenOut(
                access_token=auth.create_token(user),
                username=user.username,
                role=user.role,
                expires_in_minutes=auth.token_lifetime_minutes(),
            )
        finally:
            session.close()

    @app.get("/auth/me", response_model=UserOut)
    def whoami(user: db.User = Depends(auth.require_role("analyst", "admin"))):
        return UserOut(
            id=user.id, username=user.username, role=user.role,
            is_active=user.is_active, created_at=user.created_at,
        )

    # ------------------------------------------------------------ ingestion

    @app.post("/transactions", response_model=ScoreOut, status_code=201)
    def ingest_transaction(
        payload: TransactionIn,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
        _: object = Depends(auth.service_or_admin),
    ):
        session: Session = db.session_factory()
        try:
            prior_rows = session.execute(
                select(
                    db.Transaction.trans_ts,
                    db.Transaction.amount,
                    db.Transaction.merch_latitude.label("merch_lat"),
                    db.Transaction.merch_longitude.label("merch_long"),
                )
                .where(db.Transaction.card_token == payload.card_token)
                .where(db.Transaction.trans_ts < payload.trans_ts)
                .order_by(db.Transaction.trans_ts.desc())
                .limit(200)
            ).all()
            prior_df = pd.DataFrame(
                prior_rows, columns=["trans_ts", "amount", "merch_lat", "merch_long"]
            )

            tx = {
                "trans_ts": payload.trans_ts,
                "card_token": payload.card_token,
                "amount": payload.amount,
                "category": payload.category,
                "card_lat": payload.latitude,
                "card_long": payload.longitude,
                "merch_lat": payload.merch_latitude,
                "merch_long": payload.merch_longitude,
            }
            result = score_transaction(tx, prior_df, get_bundle())

            txn = db.Transaction(
                card_token=payload.card_token,
                card_last4=payload.card_last4,
                amount=payload.amount,
                merchant=payload.merchant,
                category=payload.category,
                latitude=payload.latitude,
                longitude=payload.longitude,
                merch_latitude=payload.merch_latitude,
                merch_longitude=payload.merch_longitude,
                trans_ts=payload.trans_ts,
            )
            session.add(txn)
            session.flush()

            session.add(
                db.Score(
                    transaction_id=txn.id,
                    score=result["score"],
                    level=result["level"],
                    reasons={
                        "reasons": result["reasons"],
                        "features": result["features"],
                        "model_probability": result["model_probability"],
                    },
                    model_version=result["model_version"],
                )
            )

            alert_id = None
            if result["alert_created"]:
                alert = db.Alert(transaction_id=txn.id, status="Open")
                session.add(alert)
                session.flush()
                alert_id = alert.id

            session.commit()
            return ScoreOut(
                transaction_id=txn.id,
                card_id_masked=masked_card(payload.card_last4),
                score=result["score"],
                level=result["level"],
                alert_created=result["alert_created"],
                alert_id=alert_id,
                model_version=result["model_version"],
                reasons=result["reasons"],
                scoring_latency_ms=result["scoring_latency_ms"],
            )
        finally:
            session.close()

    # ------------------------------------------------------- investigation

    analyst_or_admin = auth.require_role("analyst", "admin")

    @app.get("/stats", response_model=StatsOut)
    def overview_stats(_: db.User = Depends(analyst_or_admin)):
        session: Session = db.session_factory()
        try:
            latest = session.execute(
                select(db.Transaction.trans_ts).order_by(db.Transaction.trans_ts.desc()).limit(1)
            ).scalar()
            window_end = latest or datetime.now(timezone.utc)
            window_start = window_end - pd.Timedelta(hours=24)
            scored = session.execute(
                select(db.Score.transaction_id).join(
                    db.Transaction, db.Transaction.id == db.Score.transaction_id
                ).where(db.Transaction.trans_ts > window_start)
            ).all()
            open_alerts = len(
                session.execute(
                    select(db.Alert.id).where(db.Alert.status == "Open")
                ).scalars().all()
            )
            statuses = session.execute(
                select(db.Alert.status).where(db.Alert.status != "Open")
            ).scalars().all()
            fraud = sum(1 for s in statuses if s == "Fraud")
            false_alarms = sum(1 for s in statuses if s == "False Alarm")
            resolved = fraud + false_alarms
            return StatsOut(
                scored_last_24h=len(scored),
                open_alerts=open_alerts,
                confirmed_fraud=fraud,
                false_alarms=false_alarms,
                false_alarm_rate=(false_alarms / resolved) if resolved else 0.0,
                window_start=window_start,
                window_end=window_end,
            )
        finally:
            session.close()

    @app.get("/alerts", response_model=AlertListOut)
    def list_alerts(
        status: Optional[Literal["Open", "Fraud", "False Alarm"]] = None,
        min_score: int = Query(default=0, ge=0, le=100),
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        _: db.User = Depends(analyst_or_admin),
    ):
        session: Session = db.session_factory()
        try:
            stmt = (
                select(db.Alert, db.Score, db.Transaction)
                .join(db.Score, db.Score.transaction_id == db.Alert.transaction_id)
                .join(db.Transaction, db.Transaction.id == db.Alert.transaction_id)
                .order_by(db.Alert.id.desc())
                .limit(limit)
                .offset(offset)
            )
            if status is not None:
                stmt = stmt.where(db.Alert.status == status)
            if min_score > 0:
                stmt = stmt.where(db.Score.score >= min_score)
            rows = session.execute(stmt).all()
            items = [
                AlertListItem(
                    alert_id=a.id,
                    transaction_id=t.id,
                    card_id_masked=masked_card(t.card_last4),
                    amount=t.amount,
                    merchant=t.merchant,
                    category=t.category,
                    score=s.score,
                    level=s.level,
                    status=a.status,
                    trans_ts=t.trans_ts,
                    reviewed_at=a.reviewed_at,
                )
                for a, s, t in rows
            ]
            return AlertListOut(
                items=items, limit=limit, offset=offset, total_returned=len(items)
            )
        finally:
            session.close()

    @app.get("/alerts/{alert_id}", response_model=AlertDetail)
    def alert_detail(alert_id: int, _: db.User = Depends(analyst_or_admin)):
        return _load_alert_detail(alert_id)

    @app.patch("/alerts/{alert_id}", response_model=AlertDetail)
    def update_alert(
        alert_id: int,
        patch: AlertPatch,
        reviewer: db.User = Depends(analyst_or_admin),
    ):
        session: Session = db.session_factory()
        try:
            alert = session.get(db.Alert, alert_id)
            if alert is None:
                raise HTTPException(status_code=404, detail="alert not found")
            if alert.status != "Open":
                raise HTTPException(
                    status_code=409,
                    detail=f"alert already resolved as '{alert.status}'",
                )
            before = {"status": alert.status, "notes": alert.notes}
            alert.status = patch.status
            alert.notes = patch.notes
            alert.reviewed_at = datetime.now(timezone.utc)
            alert.reviewed_by = reviewer.id
            audit(
                session,
                action="alert.disposition_updated",
                target_type="alert",
                target_id=alert.id,
                details={
                    "before": before,
                    "after": {"status": patch.status, "notes": patch.notes},
                    "reviewer": reviewer.username,
                },
                user_id=reviewer.id,
            )
            session.commit()
        finally:
            session.close()
        return _load_alert_detail(alert_id)

    # ------------------------------------------------------------ admin

    admin_only = auth.require_role("admin")

    @app.post("/users", response_model=UserOut, status_code=201)
    def create_user(payload: UserCreateIn, admin: db.User = Depends(admin_only)):
        session: Session = db.session_factory()
        try:
            exists = session.execute(
                select(db.User).where(db.User.username == payload.username)
            ).scalar_one_or_none()
            if exists is not None:
                raise HTTPException(status_code=409, detail="username already taken")
            user = db.User(
                username=payload.username,
                password_hash=auth.hash_password(payload.password),
                role=payload.role,
                created_at=datetime.now(timezone.utc),
                is_active=True,
            )
            session.add(user)
            session.flush()
            audit(
                session,
                action="user.created",
                target_type="user",
                target_id=user.id,
                details={"username": user.username, "role": user.role,
                         "created_by": admin.username},
                user_id=admin.id,
            )
            session.commit()
            return UserOut(
                id=user.id, username=user.username, role=user.role,
                is_active=user.is_active, created_at=user.created_at,
            )
        finally:
            session.close()

    @app.get("/users", response_model=list[UserOut])
    def list_users(_: db.User = Depends(admin_only)):
        session: Session = db.session_factory()
        try:
            users = session.execute(select(db.User).order_by(db.User.id)).scalars().all()
            return [
                UserOut(
                    id=u.id, username=u.username, role=u.role,
                    is_active=u.is_active, created_at=u.created_at,
                )
                for u in users
            ]
        finally:
            session.close()

    @app.get("/audit", response_model=list[AuditOut])
    def list_audit(limit: int = Query(default=50, ge=1, le=200),
                   _: db.User = Depends(admin_only)):
        session: Session = db.session_factory()
        try:
            rows = session.execute(
                select(db.AuditLog).order_by(db.AuditLog.id.desc()).limit(limit)
            ).scalars().all()
            return [
                AuditOut(
                    id=r.id, user_id=r.user_id, action=r.action,
                    target_type=r.target_type, target_id=r.target_id,
                    details=r.details, created_at=r.created_at,
                )
                for r in rows
            ]
        finally:
            session.close()

    def _load_alert_detail(alert_id: int) -> AlertDetail:
        session: Session = db.session_factory()
        try:
            row = session.execute(
                select(db.Alert, db.Score, db.Transaction)
                .join(db.Score, db.Score.transaction_id == db.Alert.transaction_id)
                .join(db.Transaction, db.Transaction.id == db.Alert.transaction_id)
                .where(db.Alert.id == alert_id)
            ).first()
            if row is None:
                raise HTTPException(status_code=404, detail="alert not found")
            a, s, t = row
            payload = s.reasons or {}
            return AlertDetail(
                alert_id=a.id,
                transaction_id=t.id,
                card_id_masked=masked_card(t.card_last4),
                amount=t.amount,
                merchant=t.merchant,
                category=t.category,
                score=s.score,
                level=s.level,
                status=a.status,
                trans_ts=t.trans_ts,
                reviewed_at=a.reviewed_at,
                reasons=list(payload.get("reasons", [])),
                features=dict(payload.get("features", {})),
                model_version=s.model_version,
                notes=a.notes,
            )
        finally:
            session.close()

    return app


app = create_app()
