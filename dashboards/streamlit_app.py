"""FraudShield investigator dashboard - Streamlit prototype (Phase 4A).

Run from the project root:
    streamlit run dashboards/streamlit_app.py

Consumes the FastAPI service (default http://127.0.0.1:8000). Analyst login is
a local stand-in until Phase 5 replaces it with JWT-backed authentication.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

st.set_page_config(page_title="FraudShield", page_icon="🛡️", layout="wide")

LEVEL_COLORS = {"Low": "#2e7d32", "Medium": "#ed6c02", "High": "#c62828"}
STATUS_COLORS = {"Open": "#c62828", "Fraud": "#6a1b9a", "False Alarm": "#2e7d32"}


def api_get(base: str, path: str, params: dict | None = None, token: str | None = None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    resp = httpx.get(f"{base}{path}", params=params or {}, headers=headers, timeout=15.0)
    resp.raise_for_status()
    return resp.json()


def api_patch(base: str, path: str, body: dict, token: str | None = None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    resp = httpx.patch(f"{base}{path}", json=body, headers=headers, timeout=15.0)
    resp.raise_for_status()
    return resp.json()


def api_login(base: str, username: str, password: str) -> dict:
    resp = httpx.post(
        f"{base}/auth/login", json={"username": username, "password": password}, timeout=15.0
    )
    resp.raise_for_status()
    return resp.json()


def badge(text: str, color: str) -> str:
    return (
        f"<span style='background:{color};color:white;padding:2px 10px;"
        f"border-radius:10px;font-size:0.85em'>{text}</span>"
    )


# --------------------------------------------------------------------------- #
# Sidebar: connection + stand-in identity
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.title("🛡️ FraudShield")
    base_url = st.text_input("API base URL", value=st.session_state.get("base_url", "http://127.0.0.1:8000"))
    st.session_state["base_url"] = base_url

    st.subheader("Analyst sign-in")
    username = st.text_input("Username", value=st.session_state.get("username", "analyst.demo"))
    password = st.text_input("Password", type="password", value=st.session_state.get("password", ""))
    if st.button("Sign in"):
        try:
            session = api_login(base_url, username, password)
            st.session_state.update(
                username=username,
                token=session["access_token"],
                role=session["role"],
                sign_in_error=None,
            )
        except httpx.HTTPError as exc:
            st.session_state["sign_in_error"] = f"Sign-in failed: {exc}"
        st.rerun()
    if st.session_state.get("sign_in_error"):
        st.error(st.session_state["sign_in_error"])
    if st.button("Sign out"):
        for key in ("token", "role"):
            st.session_state.pop(key, None)
        st.rerun()

    token = st.session_state.get("token")
    role = st.session_state.get("role", "")
    if token:
        st.caption(f"Signed in as {st.session_state.get('username')} ({role}).")
    else:
        st.caption("Not signed in; the queue requires authentication.")

    auto_refresh = st.checkbox("Auto-refresh queue", value=True)
    interval = st.number_input("Refresh interval (s)", min_value=2, max_value=60, value=5)
    if st.button("Refresh now"):
        st.rerun()

if not token:
    st.info("Enter your analyst credentials in the sidebar to load the investigation queue.")
    st.stop()

try:
    stats = api_get(base_url, "/stats", token=token)
except httpx.HTTPError as exc:
    if getattr(getattr(exc, "response", None), "status_code", None) == 401:
        for key in ("token", "role"):
            st.session_state.pop(key, None)
    st.error(f"Cannot reach the FraudShield API at {base_url}: {exc}")
    st.stop()

# --------------------------------------------------------------------------- #
# KPI bar
# --------------------------------------------------------------------------- #

st.title("Investigation overview")
cols = st.columns(5)
cols[0].metric("Scored (last 24h)", f"{stats['scored_last_24h']:,}")
cols[1].metric("Open high-risk alerts", stats["open_alerts"])
cols[2].metric("Confirmed fraud", stats["confirmed_fraud"])
cols[3].metric("False alarms", stats["false_alarms"])
cols[4].metric(
    "False alarm rate",
    f"{stats['false_alarm_rate']:.1%}",
    help="Resolved alerts marked 'False Alarm' over all resolved alerts.",
)

# --------------------------------------------------------------------------- #
# Alert queue
# --------------------------------------------------------------------------- #

filter_cols = st.columns(4)
status_filter = filter_cols[0].selectbox("Status", ["Open", "Fraud", "False Alarm"], index=0)
min_score = filter_cols[1].slider("Minimum score", 0, 100, 70)
limit = filter_cols[2].number_input("Page size", min_value=5, max_value=100, value=25)
offset = filter_cols[3].number_input("Offset", min_value=0, value=0, step=limit)

queue = api_get(
    base_url,
    "/alerts",
    {"status": status_filter, "min_score": min_score, "limit": limit, "offset": offset},
    token=token,
)
items = queue["items"]

st.subheader(f"Alert queue ({len(items)} shown)")
if not items:
    st.info("No alerts match the current filters.")
else:
    frame = pd.DataFrame(
        [
            {
                "Alert": f"#{i['alert_id']}",
                "Score": i["score"],
                "Level": i["level"],
                "Status": i["status"],
                "Amount": i["amount"],
                "Merchant": i["merchant"],
                "Category": i["category"],
                "Card": i["card_id_masked"],
                "Timestamp (UTC)": str(i["trans_ts"]),
                "Reviewed at": str(i["reviewed_at"]) if i["reviewed_at"] else "-",
            }
            for i in items
        ]
    )
    st.dataframe(frame, use_container_width=True, hide_index=True)

    choice = st.selectbox(
        "Open investigation for",
        options=[i["alert_id"] for i in items],
        format_func=lambda alert_id: next(
            f"#{i['alert_id']} - score {i['score']} - {i['merchant']} - {i['card_id_masked']}"
            for i in items
            if i["alert_id"] == alert_id
        ),
    )

    # ----------------------------------------------------------------------- #
    # Detail panel + disposition
    # ----------------------------------------------------------------------- #
    detail = api_get(base_url, f"/alerts/{choice}", token=token)
    detail_cols = st.columns([2, 1])
    with detail_cols[0]:
        st.markdown(
            f"### Transaction #{detail['transaction_id']} "
            f"{badge(detail['level'], LEVEL_COLORS[detail['level']])} "
            f"{badge(detail['status'], STATUS_COLORS[detail['status']])}",
            unsafe_allow_html=True,
        )
        st.progress(detail["score"] / 100.0, text=f"Risk score {detail['score']} / 100")
        info = pd.DataFrame(
            [
                {"Field": "Card", "Value": detail["card_id_masked"]},
                {"Field": "Amount", "Value": f"${detail['amount']:,.2f}"},
                {"Field": "Merchant", "Value": detail["merchant"]},
                {"Field": "Category", "Value": detail["category"]},
                {"Field": "Timestamp (UTC)", "Value": str(detail["trans_ts"])},
                {"Field": "Model", "Value": detail["model_version"]},
                {"Field": "Reviewed at", "Value": str(detail["reviewed_at"] or "-")},
            ]
        )
        st.table(info)

    with detail_cols[1]:
        st.markdown("#### Trigger reasons")
        for reason in detail["reasons"]:
            is_rule = reason.startswith("RULE:")
            st.markdown(
                ("- 🔴 " if is_rule else "- ") + reason,
                unsafe_allow_html=False,
            )
        with st.expander("Feature values"):
            st.json(detail["features"])

    if detail["status"] == "Open":
        st.markdown("#### Disposition")
        dispo = st.radio("Decision", ["Fraud", "False Alarm"], horizontal=True)
        notes = st.text_area("Investigator notes", value="", height=80)
        if st.button("Submit disposition", type="primary"):
            try:
                api_patch(base_url, f"/alerts/{choice}", {"status": dispo, "notes": notes or None}, token=token)
                st.success(f"Alert #{choice} resolved as {dispo}.")
                st.rerun()
            except httpx.HTTPError as exc:
                st.error(f"Update failed: {exc}")
    else:
        st.info(
            f"Alert #{choice} already resolved as '{detail['status']}'. "
            f"Notes: {detail['notes'] or '(none)'}"
        )

if auto_refresh:
    time.sleep(interval)
    st.rerun()
