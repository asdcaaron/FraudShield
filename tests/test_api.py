"""Phase 3-5 API integration tests over a throwaway SQLite database.

Covers:
- POST /auth/login: success, bad credentials, audit row
- POST /transactions: auth gate (401 unauth, 403 analyst, 201 admin)
- Scoring end-to-end: cold start + rule-forced spike alert
- GET /stats: KPI counts before and after disposition
- GET /alerts / GET /alerts/{id}: filtering, masking, reason codes
- PATCH /alerts/{id}: Fraud disposition, audit log, 409 re-resolve
- POST /users / GET /users: admin creates user; analyst cannot
- GET /audit: admin only
- Validation errors: 422 on bad amount, naive timestamp, bad coords
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pytest

pytestmark = pytest.mark.skipif(
    not os.path.exists(
        os.path.join(
            os.path.dirname(__file__), os.pardir, "artifacts", "scoring_bundle.joblib"
        )
    ),
    reason="scoring bundle not trained yet",
)

BASE_TS = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
ANALYST_USER = "analyst.test"
ANALYST_PASS = "AnalystPass_1!"
ADMIN_USER = "admin.test"
ADMIN_PASS = "AdminPass_1!"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+pysqlite:///{tmp_path / 'api.db'}")
    monkeypatch.setenv("FRAUDSHIELD_JWT_SECRET", "test-secret-32-bytes-for-testing!")
    import fraudshield.db as db
    import fraudshield.service as service

    db._engine = None
    db._Session = None
    service._bundle = None
    from fastapi.testclient import TestClient

    app = service.create_app()
    with TestClient(app) as c:
        # Seed users directly (bypass the HTTP layer for setup).
        db.init_schema()
        from datetime import timezone as tz
        from fraudshield import auth

        session = db.session_factory()
        try:
            for username, password, role in [
                (ANALYST_USER, ANALYST_PASS, "analyst"),
                (ADMIN_USER, ADMIN_PASS, "admin"),
            ]:
                session.add(
                    db.User(
                        username=username,
                        password_hash=auth.hash_password(password),
                        role=role,
                        created_at=datetime.now(tz.utc),
                        is_active=True,
                    )
                )
            session.commit()
        finally:
            session.close()
        yield c
    db._engine = None
    db._Session = None


def _login(client, username, password):
    resp = client.post("/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]


def _analyst(client):
    return {"Authorization": f"Bearer {_login(client, ANALYST_USER, ANALYST_PASS)}"}


def _admin(client):
    return {"Authorization": f"Bearer {_login(client, ADMIN_USER, ADMIN_PASS)}"}


def tx_payload(ts, amount, token="deadbeefcafe0123", last4="1234"):
    return {
        "trans_ts": ts.isoformat(),
        "card_token": token,
        "card_last4": last4,
        "amount": amount,
        "merchant": "fraud_Shop",
        "category": "shopping_net",
        "latitude": 35.0,
        "longitude": -80.0,
        "merch_latitude": 35.3,
        "merch_longitude": -80.3,
    }


# ---------------------------------------------------------------------- auth

def test_login_success_and_failure(client):
    resp = client.post("/auth/login", json={"username": ANALYST_USER, "password": ANALYST_PASS})
    assert resp.status_code == 200
    body = resp.json()
    assert body["role"] == "analyst" and body["username"] == ANALYST_USER
    assert "access_token" in body

    bad = client.post("/auth/login", json={"username": ANALYST_USER, "password": "wrong!"})
    assert bad.status_code == 401


def test_login_audited(client):
    client.post("/auth/login", json={"username": ANALYST_USER, "password": ANALYST_PASS})
    client.post("/auth/login", json={"username": ANALYST_USER, "password": "bad"})
    import fraudshield.db as db
    session = db.session_factory()
    try:
        logs = session.query(db.AuditLog).all()
        actions = [l.action for l in logs]
        assert "auth.login_succeeded" in actions
        assert "auth.login_failed" in actions
    finally:
        session.close()


def test_whoami(client):
    resp = client.get("/auth/me", headers=_analyst(client))
    assert resp.status_code == 200
    assert resp.json()["role"] == "analyst"


# ------------------------------------------------------------------ RBAC

def test_transactions_require_admin(client):
    # Unauthenticated.
    assert client.post("/transactions", json=tx_payload(BASE_TS, 10.0)).status_code == 401
    # Analyst cannot ingest.
    assert client.post(
        "/transactions", json=tx_payload(BASE_TS, 10.0), headers=_analyst(client)
    ).status_code == 403
    # Admin can ingest.
    assert client.post(
        "/transactions", json=tx_payload(BASE_TS, 10.0), headers=_admin(client)
    ).status_code == 201


def test_investigation_endpoints_require_login(client):
    assert client.get("/alerts").status_code == 401
    assert client.get("/alerts/1").status_code == 401
    assert client.get("/stats").status_code == 401


def test_admin_only_endpoints(client):
    analyst_h = _analyst(client)
    admin_h = _admin(client)
    assert client.get("/users", headers=analyst_h).status_code == 403
    assert client.get("/audit", headers=analyst_h).status_code == 403
    assert client.post(
        "/users",
        json={"username": "new.user", "password": "SecurePass_1!", "role": "analyst"},
        headers=analyst_h,
    ).status_code == 403
    assert client.get("/users", headers=admin_h).status_code == 200
    assert client.get("/audit", headers=admin_h).status_code == 200


# --------------------------------------------------------- scoring & alerts

def test_cold_start_then_spike_rule_alert(client):
    admin_h = _admin(client)
    analyst_h = _analyst(client)

    first = client.post("/transactions", json=tx_payload(BASE_TS, 20.0), headers=admin_h)
    assert first.status_code == 201
    body = first.json()
    assert body["alert_created"] is False and body["alert_id"] is None
    assert body["card_id_masked"] == "**** **** **** 1234"
    assert body["level"] == "Low"
    assert body["model_version"].startswith("rf-v1")

    # Amount 2000 against prior avg 20 is 100x card avg, above $200 floor.
    second = client.post(
        "/transactions",
        json=tx_payload(BASE_TS + timedelta(minutes=10), 2000.0),
        headers=admin_h,
    )
    assert second.status_code == 201
    spiked = second.json()
    assert spiked["score"] >= 70 and spiked["level"] == "High"
    assert spiked["alert_created"] is True
    assert any(
        r.startswith("RULE:") and "x the card's historical average" in r
        for r in spiked["reasons"]
    )

    # KPI stats reflect the new alert.
    stats = client.get("/stats", headers=analyst_h).json()
    assert stats["scored_last_24h"] == 2
    assert stats["open_alerts"] == 1
    assert stats["confirmed_fraud"] == 0

    # Queue shows masked card, no raw token.
    queue = client.get(
        "/alerts", params={"status": "Open", "min_score": 70}, headers=analyst_h
    )
    assert queue.status_code == 200
    items = queue.json()["items"]
    assert len(items) == 1
    assert items[0]["card_id_masked"].endswith("1234")
    assert "card_token" not in items[0]

    # Detail shows reason codes and feature values.
    detail = client.get(f"/alerts/{spiked['alert_id']}", headers=analyst_h)
    assert detail.status_code == 200
    detail_body = detail.json()
    assert detail_body["reasons"]
    assert detail_body["features"]["amount_to_card_avg"] >= 8

    # Analyst can resolve the alert.
    patched = client.patch(
        f"/alerts/{spiked['alert_id']}",
        json={"status": "Fraud", "notes": "confirmed burst"},
        headers=analyst_h,
    )
    assert patched.status_code == 200
    assert patched.json()["status"] == "Fraud"
    assert patched.json()["reviewed_at"] is not None

    # Stats updated.
    stats_after = client.get("/stats", headers=analyst_h).json()
    assert stats_after["confirmed_fraud"] == 1
    assert stats_after["open_alerts"] == 0

    # Audit log has the disposition entry with reviewer name.
    import fraudshield.db as db
    session = db.session_factory()
    try:
        dispositions = [
            l for l in session.query(db.AuditLog).all()
            if l.action == "alert.disposition_updated"
        ]
        assert len(dispositions) == 1
        assert dispositions[0].target_id == spiked["alert_id"]
        assert dispositions[0].details["reviewer"] == ADMIN_USER or \
               dispositions[0].details["reviewer"] == ANALYST_USER
        assert dispositions[0].details["after"]["status"] == "Fraud"
    finally:
        session.close()

    # Re-resolving yields 409.
    assert client.patch(
        f"/alerts/{spiked['alert_id']}",
        json={"status": "False Alarm"},
        headers=analyst_h,
    ).status_code == 409


# --------------------------------------------------------------- user mgmt

def test_admin_creates_user_and_logs_it(client):
    admin_h = _admin(client)
    resp = client.post(
        "/users",
        json={"username": "new.analyst", "password": "SecurePass_99!", "role": "analyst"},
        headers=admin_h,
    )
    assert resp.status_code == 201
    created = resp.json()
    assert created["username"] == "new.analyst" and created["role"] == "analyst"
    assert "password" not in created and "password_hash" not in created

    # Duplicate username yields 409.
    dup = client.post(
        "/users",
        json={"username": "new.analyst", "password": "SecurePass_99!", "role": "analyst"},
        headers=admin_h,
    )
    assert dup.status_code == 409

    # Audit log contains user.created entry.
    import fraudshield.db as db
    session = db.session_factory()
    try:
        logs = [l for l in session.query(db.AuditLog).all() if l.action == "user.created"]
        assert any(l.details["username"] == "new.analyst" for l in logs)
    finally:
        session.close()


# -------------------------------------------------------- validation errors

def test_validation_errors(client):
    admin_h = _admin(client)
    # Negative amount.
    assert client.post("/transactions", json=tx_payload(BASE_TS, -5.0), headers=admin_h).status_code == 422
    # Naive timestamp (no tz).
    p = tx_payload(BASE_TS, 10.0)
    p["trans_ts"] = "2026-01-01T12:00:00"
    assert client.post("/transactions", json=p, headers=admin_h).status_code == 422
    # Out-of-range latitude.
    p2 = tx_payload(BASE_TS, 10.0)
    p2["latitude"] = 120.0
    assert client.post("/transactions", json=p2, headers=admin_h).status_code == 422
    # Disposition with invalid status value.
    assert client.patch("/alerts/9999", json={"status": "Open"}, headers=_analyst(client)).status_code == 422
    # Missing alert.
    assert client.get("/alerts/9999", headers=_analyst(client)).status_code == 404
    assert client.patch("/alerts/9999", json={"status": "Fraud"}, headers=_analyst(client)).status_code == 404
