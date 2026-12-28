"""Generate the FraudShield comprehensive PDF report.

Covers every phase from start to finish: data exploration, feature engineering,
model training, rules engine, database schema, FastAPI service, dashboards,
security hardening, test results, and known limitations.

Run from the project root:
    python scripts/generate_pdf_report.py
Output: reports/FraudShield_Project_Report.pdf
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from fraudshield.config import FIGURES_DIR, REPORTS_DIR

OUT_PATH = REPORTS_DIR / "FraudShield_Project_Report.pdf"

# ------------------------------------------------------------------ palette
NAVY = colors.HexColor("#16457e")
DARK = colors.HexColor("#1c2430")
MID = colors.HexColor("#5a6b7c")
LIGHT_BG = colors.HexColor("#f4f6f8")
RULE_RED = colors.HexColor("#fdecea")
GREEN = colors.HexColor("#2e7d32")
ORANGE = colors.HexColor("#ed6c02")
RED = colors.HexColor("#c62828")
PURPLE = colors.HexColor("#6a1b9a")
WHITE = colors.white

PAGE_W, PAGE_H = A4
MARGIN = 2.2 * cm


# ------------------------------------------------------------------ styles
def build_styles():
    base = getSampleStyleSheet()

    def S(name, **kw):
        return ParagraphStyle(name, **kw)

    return {
        "cover_title": S("cover_title", fontSize=32, leading=38,
                          textColor=WHITE, alignment=TA_CENTER, fontName="Helvetica-Bold"),
        "cover_sub": S("cover_sub", fontSize=14, leading=20,
                        textColor=colors.HexColor("#b8ccdf"), alignment=TA_CENTER),
        "cover_meta": S("cover_meta", fontSize=10, leading=14,
                         textColor=colors.HexColor("#b8ccdf"), alignment=TA_CENTER),
        "h1": S("h1", fontSize=18, leading=24, textColor=NAVY,
                 fontName="Helvetica-Bold", spaceBefore=18, spaceAfter=6),
        "h2": S("h2", fontSize=13, leading=18, textColor=NAVY,
                 fontName="Helvetica-Bold", spaceBefore=14, spaceAfter=4),
        "h3": S("h3", fontSize=11, leading=15, textColor=DARK,
                 fontName="Helvetica-Bold", spaceBefore=10, spaceAfter=3),
        "body": S("body", fontSize=10, leading=15, textColor=DARK,
                   alignment=TA_JUSTIFY, spaceAfter=6),
        "bullet": S("bullet", fontSize=10, leading=14, textColor=DARK,
                     leftIndent=16, bulletIndent=4, spaceAfter=3),
        "code": S("code", fontSize=8.5, leading=12, textColor=DARK,
                   fontName="Courier", backColor=LIGHT_BG,
                   leftIndent=12, rightIndent=12, spaceAfter=6),
        "caption": S("caption", fontSize=8, leading=11, textColor=MID,
                      alignment=TA_CENTER, spaceAfter=4),
        "toc": S("toc", fontSize=11, leading=18, textColor=DARK),
        "toc_sub": S("toc_sub", fontSize=10, leading=16, textColor=MID, leftIndent=16),
        "small": S("small", fontSize=8.5, leading=12, textColor=MID),
    }


# ------------------------------------------------------------------ helpers
def rule(w=None):
    return HRFlowable(width=w or "100%", thickness=0.5, color=colors.HexColor("#cfd8e0"),
                      spaceAfter=6, spaceBefore=4)


def kv_table(rows, col_widths=None):
    """Two-column key/value table."""
    w = col_widths or [5.5 * cm, PAGE_W - 2 * MARGIN - 5.5 * cm]
    t = Table(rows, colWidths=w)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("LEADING", (0, 0), (-1, -1), 13),
        ("TEXTCOLOR", (0, 0), (-1, -1), DARK),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e0e6ed")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return t


def metrics_table(headers, rows, highlight_col=None):
    data = [headers] + rows
    col_w = (PAGE_W - 2 * MARGIN) / len(headers)
    t = Table(data, colWidths=[col_w] * len(headers))
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("LEADING", (0, 0), (-1, -1), 12),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfd8e0")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_BG]),
    ]
    if highlight_col is not None:
        style.append(("FONTNAME", (highlight_col, 1), (highlight_col, -1), "Helvetica-Bold"))
    t.setStyle(TableStyle(style))
    return t


def badge_para(text, color, style):
    return Paragraph(
        f'<font color="{color.hexval()}"><b>{text}</b></font>', style
    )


def p(text, style):
    return Paragraph(text, style)


def b(text, style):
    items = text if isinstance(text, list) else [text]
    return [Paragraph(f"• {t}", style) for t in items]


# ================================================================== CONTENT
def build_story(S):
    story = []
    avail_w = PAGE_W - 2 * MARGIN

    # ------------------------------------------------------------ COVER PAGE
    story.append(Spacer(1, 3.5 * cm))
    story.append(p("FraudShield", S["cover_title"]))
    story.append(Spacer(1, 0.4 * cm))
    story.append(p("Real-Time Transaction Fraud Detection", S["cover_sub"]))
    story.append(Spacer(1, 0.6 * cm))
    story.append(p("Comprehensive Project Report — All Phases", S["cover_sub"]))
    story.append(Spacer(1, 1.2 * cm))
    story.append(p("Version 1.0  ·  December 2026", S["cover_meta"]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(p("Python 3.13  ·  Scikit-learn  ·  FastAPI  ·  PostgreSQL 16  ·  Streamlit  ·  React / Vite", S["cover_meta"]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(p("Dataset: Sparkov Simulated Credit Card Transactions — 555,719 rows", S["cover_meta"]))
    story.append(Spacer(1, 2.5 * cm))
    story.append(rule())
    story.append(Spacer(1, 0.4 * cm))
    story.append(p(
        "Scope notice: simulated card transaction environment. "
        "Live banking integration, real customer PII, and automated account blocking are out of scope.",
        S["cover_meta"],
    ))
    story.append(PageBreak())

    # ---------------------------------------------------------- EXEC SUMMARY
    story.append(p("Executive Summary", S["h1"]))
    story.append(rule())
    story.append(p(
        "FraudShield is an end-to-end, real-time transaction fraud detection prototype. "
        "It ingests simulated card transactions, scores each one through a hybrid machine-learning "
        "and rule-based engine in under 15 ms, persists results in PostgreSQL, and surfaces "
        "high-risk alerts to analysts through two investigation dashboards — a Streamlit prototype "
        "and a production-style React application. The system was built in five structured phases "
        "over ten weeks, following the blueprint outlined in <i>FraudShield.md</i>.",
        S["body"],
    ))
    story.append(Spacer(1, 0.2 * cm))
    story.append(kv_table([
        ["Phases completed", "5 (Discovery → Hardening & Demo)"],
        ["Total Python source files", "9 modules · 7 scripts · 6 test files · 1 Streamlit app"],
        ["Total test assertions", "33 tests passing (zero failures)"],
        ["Dataset rows", "555,719 transactions  |  2,145 fraud  |  0.39% fraud rate"],
        ["Validation PR-AUC", "0.675  (Random Forest, chronological split)"],
        ["Serving latency (avg)", "8.1 ms full online path  |  4.7 ms model-only"],
        ["Load test", "500 tx at 50 tx/s — avg 9.9 ms, stable DB pool"],
        ["Repository", "https://github.com/asdcaaron/FraudShield"],
    ]))
    story.append(PageBreak())

    # ---------------------------------------------------- TABLE OF CONTENTS
    story.append(p("Table of Contents", S["h1"]))
    story.append(rule())
    toc = [
        ("1", "Project Baseline & Architecture"),
        ("2", "Phase 1 — Data Exploration & Feature Engineering"),
        ("3", "Phase 2 — Model Training, Rules Engine & Risk Scoring"),
        ("4", "Phase 3 — PostgreSQL Schema & FastAPI Scoring Service"),
        ("5", "Phase 4 — Investigation Dashboards"),
        ("6", "Phase 5 — Security Hardening, RBAC & Testing"),
        ("7", "Evaluation Results & Exit Gates"),
        ("8", "Known Limitations"),
        ("9", "Demo Script"),
        ("10", "File Structure & Repository"),
    ]
    for num, title in toc:
        story.append(p(f"<b>{num}.</b>  {title}", S["toc"]))
    story.append(PageBreak())

    # --------------------------------------------------- 1. BASELINE
    story.append(p("1. Project Baseline & Architecture", S["h1"]))
    story.append(rule())
    story.append(p(
        "Financial institutions process thousands of card transactions per minute. "
        "Fraud events are rare (less than 0.5% of volume) and constantly evolving, so static "
        "thresholds and manual review alone miss fraud or generate unmanageable false-positive queues. "
        "FraudShield addresses this by combining four components into one synchronous pipeline:",
        S["body"],
    ))
    story.extend(b([
        "Behavioral feature engineering that reflects each cardholder's strictly prior spending history.",
        "A supervised Random Forest classifier with probability calibration awareness.",
        "A deterministic rules layer for guaranteed escalation of velocity bursts and amount spikes.",
        "An analyst-facing investigation dashboard with full audit logging of every disposition.",
    ], S["bullet"]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(p("Technology Stack", S["h2"]))
    story.append(metrics_table(
        ["Layer", "Tool / Library", "Role"],
        [
            ["Data & Modeling", "Python, Pandas, NumPy, Scikit-learn", "EDA, features, RF, Isolation Forest"],
            ["Serving Path", "fast_rf.py (custom)", "Direct numpy tree traversal, < 10 ms"],
            ["Scoring API", "FastAPI, Pydantic, Uvicorn", "Validated REST endpoints, OpenAPI docs"],
            ["Persistence", "PostgreSQL 16, SQLAlchemy 2, psycopg3", "ACID storage, JSONB, indexed queries"],
            ["Dashboards", "Streamlit + React 18/Vite/TypeScript", "Prototype + production investigator UI"],
            ["Auth & Security", "pwdlib[argon2], PyJWT", "Argon2 hashing, HS256 JWT, RBAC"],
            ["Containerisation", "Docker Compose", "PostgreSQL 16 on localhost:5433"],
        ],
    ))
    story.append(Spacer(1, 0.3 * cm))
    story.append(p("End-to-End Scoring Pipeline", S["h2"]))
    story.append(p(
        "Every transaction flows synchronously through the following steps, each of which "
        "is covered in detail in the phase sections that follow:",
        S["body"],
    ))
    story.append(p(
        '<font color="#16457e"><b>POST /transactions</b></font> → Pydantic validation → '
        'Query prior card history (≤ 200 rows, strictly before current timestamp) → '
        'Build 9 leakage-free features → Fast-forest inference (≈ 5 ms) → '
        'Evaluate deterministic rules → Fuse hybrid 0–100 score → '
        'Persist transaction + score → Open alert if score ≥ 70 → Return JSON',
        S["code"],
    ))
    story.append(PageBreak())

    # --------------------------------------------------- 2. PHASE 1
    story.append(p("2. Phase 1 — Data Exploration & Feature Engineering", S["h1"]))
    story.append(rule())

    story.append(p("2.1  Dataset Acquisition & Quality Audit", S["h2"]))
    story.append(p(
        "The Sparkov simulated credit card transaction dataset was loaded from "
        "<code>fraudTest.csv</code> (555,719 rows). Every row was audited for nulls, "
        "duplicate transaction IDs, non-positive amounts, and out-of-range coordinates. "
        "The dataset passed all checks with zero drops.",
        S["body"],
    ))
    story.append(kv_table([
        ["Total rows", "555,719"],
        ["Fraud rows", "2,145  (0.386%)"],
        ["Legitimate rows", "553,574  (99.614%)"],
        ["Fraud : Legitimate ratio", "1 : 258"],
        ["Trivial all-legitimate accuracy", "99.614%  — why accuracy is excluded as a metric"],
        ["Unique cards", "924"],
        ["Transactions per card (median)", "634  |  max 1,474"],
        ["Cold-start rows (is_first_tx = 1)", "924  (0.166% of rows — one per card)"],
    ]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(p(
        "Card numbers were immediately tokenized on ingest using a 16-character SHA-256 prefix "
        "(<code>card_token</code>). Only the last four digits (<code>card_last4</code>) are "
        "retained for display masking. No raw PAN survives past the ingestion step.",
        S["body"],
    ))

    story.append(p("2.2  Temporal Train / Validation / Test Split", S["h2"]))
    story.append(p(
        "<b>Critical design rule: no random splits.</b> Random splitting on transaction data "
        "leaks future spending behaviour into training features, inflating offline metrics "
        "artificially. All splits are strictly chronological — the frame is sorted ascending "
        "by timestamp and cut at fixed row-count boundaries.",
        S["body"],
    ))
    story.append(metrics_table(
        ["Split", "Rows", "Fraud rows", "Fraud rate", "Window (UTC)", "Cold-start rows"],
        [
            ["Train (70%)", "389,003", "1,776", "0.457%", "2020-06-21 → 2020-11-20", "922"],
            ["Validation (15%)", "83,358", "283", "0.340%", "2020-11-20 → 2020-12-13", "1"],
            ["Test (15%)", "83,358", "86", "0.103%", "2020-12-13 → 2020-12-31", "1"],
        ],
    ))
    story.append(p(
        "The test block's fraud prevalence (0.103%) is well below the training block's (0.457%) "
        "because Sparkov concentrates fraudulent transactions earlier in the simulated year. "
        "This is documented in the model card and kept as-is to preserve honest evaluation.",
        S["body"],
    ))

    story.append(p("2.3  Feature Engineering", S["h2"]))
    story.append(p(
        "Nine features are computed from strictly prior same-card history "
        "(timestamp < current transaction timestamp). The same Python function "
        "(<code>features.py</code>) is called identically by the batch training pipeline "
        "and the FastAPI online scoring path, eliminating training–serving skew.",
        S["body"],
    ))
    story.append(metrics_table(
        ["Feature", "Calculation", "Fraud signal", "Cold-start default"],
        [
            ["amount_to_card_avg", "amount / mean(prior amounts)", "Sudden spend spike", "1.0 (neutral)"],
            ["tx_count_1h", "Same-card tx in (t−60m, t)", "Velocity burst", "0"],
            ["tx_count_24h", "Same-card tx in (t−24h, t)", "Sustained surge", "0"],
            ["tx_count_10m", "Same-card tx in (t−10m, t)", "Rapid card-testing", "0"],
            ["time_since_prev_tx", "Seconds since last tx", "Near-simultaneous repeat", "1×10⁹ (sentinel)"],
            ["is_first_tx", "1 if no prior tx exists", "Cold-start flag", "1"],
            ["hour_of_day", "Hour 0–23 from timestamp", "Late-night anomaly", "always present"],
            ["day_of_week", "0=Mon … 6=Sun", "Weekend patterns", "always present"],
            ["category_code", "Ordinal-encoded category", "Category risk", "unknown bucket"],
            ["dist_card_merchant_km", "Haversine(card home, merchant)", "Impossible distance", "median / 0"],
        ],
    ))

    story.append(p("2.4  Zero-Leakage Proof (Phase 1 Exit Gate)", S["h2"]))
    story.append(p(
        "The exit gate for Phase 1 is an automated unit test "
        "(<code>test_features.py::test_future_rows_never_change_earlier_features</code>). "
        "It computes feature vectors for a base frame, then appends future transactions and "
        "corrupts future amounts, and asserts that every earlier feature value is unchanged "
        "(max delta < 1 × 10⁻⁹). This test runs in every CI pass.",
        S["body"],
    ))

    story.append(p("2.5  EDA Findings", S["h2"]))
    story.append(metrics_table(
        ["Signal", "Finding"],
        [
            ["Peak fraud hour", "22:00 UTC — 1.94% of that hour's transactions are fraud"],
            ["Highest-risk weekday", "Thursday (day 3) — 0.52% fraud rate"],
            ["Top fraud category", "shopping_net — 1.21% fraud rate (41,779 rows)"],
            ["Median fraudulent amount", "$371.94  vs  $47.15 legitimate"],
            ["Amount ratio ≥ 5× card avg", "10,538 rows — 9.91% fraud share (vs 0.39% baseline)"],
            ["tx_count_1h ≥ 3", "2,493 rows in the entire dataset"],
            ["Card-to-merchant distance", "78.6 km median fraud  vs  78.2 km legitimate (not discriminative)"],
        ],
    ))
    story.append(PageBreak())

    # --------------------------------------------------- 3. PHASE 2
    story.append(p("3. Phase 2 — Model Training, Rules Engine & Risk Scoring", S["h1"]))
    story.append(rule())

    story.append(p("3.1  Machine Learning Models", S["h2"]))
    story.append(p("<b>Primary model — Random Forest Classifier</b>", S["h3"]))
    story.append(p(
        "Trained with Scikit-learn's <code>RandomForestClassifier</code> using "
        "<code>class_weight='balanced_subsample'</code> to prevent the 99.6% legitimate majority "
        "from dominating splits. Hyperparameters were selected through TimeSeriesSplit "
        "cross-validation (3 folds) on the first 200,000 chronological training rows, "
        "optimising for PR-AUC (the appropriate metric for rare-event detection).",
        S["body"],
    ))
    story.append(kv_table([
        ["Selected hyperparameters", "max_depth=24, min_samples_leaf=5, n_estimators=300, class_weight=balanced_subsample"],
        ["CV PR-AUC (best config)", "0.431 on the capped subsample"],
        ["Validation block PR-AUC", "0.675"],
        ["Validation F1 at threshold 0.49", "0.638  (Precision 0.617 / Recall 0.661)"],
        ["Calibration gap (max bin)", "0.242 — probabilities are slightly over-confident at the top"],
    ]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(p("<b>Companion model — Isolation Forest</b>", S["h3"]))
    story.append(p(
        "An <code>IsolationForest</code> was trained on legitimate-history features to surface "
        "anomalous behaviour that the labeled Random Forest might miss. It is shipped in the "
        "scoring bundle for offline analysis. CV showed no PR-AUC improvement from including "
        "its decision-function output as an additional model input, and doing so added "
        "~50 ms fixed sklearn validation overhead per request, so it is not used on the serving path.",
        S["body"],
    ))

    story.append(p("3.2  Fast Forest Traversal (latency engineering)", S["h2"]))
    story.append(p(
        "Scikit-learn's <code>predict_proba</code> carries a fixed ~50 ms per-call "
        "validation overhead on Python 3.13 regardless of tree count or input size. "
        "This would breach the 50 ms real-time gate even for a single tree. "
        "<code>fast_rf.py</code> solves this by flattening each fitted "
        "<code>DecisionTreeClassifier</code> into plain numpy arrays at training time (<code>to_fast()</code>) "
        "and traversing them directly at inference time (<code>fast_predict_proba_fraud()</code>). "
        "The leaf termination condition uses <code>left[node] != right[node]</code> rather "
        "than a hardcoded sentinel value, making it robust across sklearn versions.",
        S["body"],
    ))
    story.append(kv_table([
        ["sklearn predict_proba per call", "~50 ms (fixed validation overhead)"],
        ["fast_rf per call (300 trees)", "~5–7 ms"],
        ["Numerical parity", "max delta < 1×10⁻⁹ vs sklearn (pinned by test_fast_rf.py)"],
    ]))

    story.append(p("3.3  Deterministic Rules Layer", S["h2"]))
    story.append(p(
        "Rules run alongside the ML model and guarantee escalation of blatant high-risk "
        "patterns regardless of model probability. Each rule that fires is recorded as a "
        "human-readable reason code and persisted with the score.",
        S["body"],
    ))
    story.append(metrics_table(
        ["Rule", "Trigger condition", "Status", "Rationale"],
        [
            ["Velocity burst", "> 5 same-card tx within 10 minutes", "ENABLED", "Targets card-testing attacks injected by the simulator"],
            ["Amount spike", "≥ 8× card prior avg AND amount ≥ $200", "ENABLED", "Tuned from 5×/$50 — tightening reduced false alarms 3×"],
            ["Impossible travel", "> 800 km/h between consecutive merchants within 6 h", "DISABLED*", "Sparkov random merchant coords produce 100 km median gaps"],
        ],
    ))
    story.append(p(
        "* The impossible-travel logic is fully implemented and unit-tested. Re-enabling it "
        "requires data with faithful merchant geography (setting <code>enabled: true</code> "
        "in <code>RULES_CONFIG</code>).",
        S["small"],
    ))

    story.append(p("3.4  Hybrid Risk Score & Reason Codes", S["h2"]))
    story.append(p(
        "The final 0–100 integer score is computed as:",
        S["body"],
    ))
    story.append(p(
        "score = max(round(p_fraud × 100), 70)   if any rule fires\n"
        "score = round(p_fraud × 100)              otherwise",
        S["code"],
    ))
    story.append(metrics_table(
        ["Score range", "Risk level", "System action"],
        [
            ["0 – 39", "Low", "Record only — no analyst noise"],
            ["40 – 69", "Medium", "Queue for batch review"],
            ["70 – 100", "High", "Immediate alert — reason codes written to DB"],
        ],
        highlight_col=1,
    ))
    story.append(Spacer(1, 0.2 * cm))
    story.append(p(
        "Every scored transaction stores a structured <code>reasons</code> JSON array in the "
        "<code>scores</code> table containing triggered rule descriptions and the top "
        "contributing feature indicators (e.g., \"Amount is 4.7× card historical average\", "
        "\"6 transactions on card within 10 minutes\").",
        S["body"],
    ))

    story.append(p("3.5  Why Accuracy Is Excluded", S["h2"]))
    story.append(p(
        "With 0.39% fraud prevalence, a trivial model predicting 'legitimate' for every "
        "transaction achieves 99.61% accuracy while catching zero fraud. "
        "FraudShield evaluates strictly on fraud-class precision, recall, F1, PR-AUC, "
        "confusion matrix counts, and scoring latency.",
        S["body"],
    ))
    story.append(PageBreak())

    # --------------------------------------------------- 4. PHASE 3
    story.append(p("4. Phase 3 — PostgreSQL Schema & FastAPI Scoring Service", S["h1"]))
    story.append(rule())

    story.append(p("4.1  Relational Database Schema", S["h2"]))
    story.append(p(
        "Five tables were created upfront — including the two security tables "
        "(<code>users</code>, <code>audit_logs</code>) — so Phase 5 authentication "
        "and audit logging could be integrated without destructive migrations.",
        S["body"],
    ))
    story.append(metrics_table(
        ["Table", "Key columns", "Indexes & constraints"],
        [
            ["transactions", "id PK, card_token, amount, merchant, category, lat/lon, trans_ts TIMESTAMPTZ",
             "Composite B-tree on (card_token, trans_ts) for window queries"],
            ["scores", "transaction_id PK/FK, score SMALLINT, level, reasons JSONB, model_version",
             "CHECK score BETWEEN 0 AND 100"],
            ["alerts", "id PK, transaction_id FK, status, notes, reviewed_by FK, reviewed_at",
             "CHECK status IN ('Open','Fraud','False Alarm')  |  Index on (status, id DESC)"],
            ["users", "id PK, username UNIQUE, password_hash, role, is_active",
             "UNIQUE on username  |  CHECK role IN ('analyst','admin')"],
            ["audit_logs", "id PK, user_id FK, action, target_type, target_id, details JSONB, created_at",
             "Index on (target_id, created_at DESC)  |  append-only pattern"],
        ],
    ))

    story.append(p("4.2  FastAPI REST Endpoints", S["h2"]))
    story.append(metrics_table(
        ["Method", "Endpoint", "Auth / Role", "Purpose"],
        [
            ["POST", "/auth/login", "Public", "Issue JWT; audit-logged on success and failure"],
            ["GET", "/auth/me", "Analyst, Admin", "Return current user identity and role"],
            ["POST", "/transactions", "Admin or API Key", "Score, persist, alert; full Pydantic validation"],
            ["GET", "/stats", "Analyst, Admin", "KPI bar: scored last 24h, open alerts, fraud counts"],
            ["GET", "/alerts", "Analyst, Admin", "Paginated queue with status and min-score filters"],
            ["GET", "/alerts/{id}", "Analyst, Admin", "Full detail: reasons, feature values, review history"],
            ["PATCH", "/alerts/{id}", "Analyst, Admin", "Dispose (Fraud/False Alarm) + notes + audit row"],
            ["POST", "/users", "Admin", "Create user with hashed password; audit-logged"],
            ["GET", "/users", "Admin", "List users (never returns password hashes)"],
            ["GET", "/audit", "Admin", "Recent audit log entries"],
        ],
    ))

    story.append(p("4.3  Pydantic Validation Rules", S["h2"]))
    story.extend(b([
        "amount: float, gt=0, le=1,000,000",
        "trans_ts: datetime — validator rejects naive timestamps (no timezone); ISO 8601 with offset required",
        "latitude / merch_latitude: float, ge=−90, le=90",
        "longitude / merch_longitude: float, ge=−180, le=180",
        "card_last4: string matching r'^\\d{4}$'",
        "AlertPatch.status: Literal['Fraud', 'False Alarm'] — 'Open' is rejected with HTTP 422",
        "UserCreateIn.password: min_length=10; username: pattern r'^[A-Za-z0-9_.-]+'",
    ], S["bullet"]))

    story.append(p("4.4  Sample Scoring Response", S["h2"]))
    story.append(p("""{
  "transaction_id": 472380,
  "card_id_masked": "**** **** **** 0915",
  "score": 70,
  "level": "High",
  "alert_created": true,
  "alert_id": 4,
  "model_version": "rf-v1.0.0",
  "reasons": [
    "RULE: 9 transactions on card within 10 minutes (limit 5)",
    "RULE: Amount is 29.3x the card's historical average (>= 8x and >= $200)",
    "Amount is 29.3x card historical average",
    "8 card transactions in the last hour",
    "Only 20s since the card's previous transaction"
  ],
  "scoring_latency_ms": 11.395
}""", S["code"]))

    story.append(p("4.5  Transaction Simulator", S["h2"]))
    story.append(p(
        "<code>simulator.py</code> provides two modes. In replay mode it streams "
        "chronological test-block transactions to <code>POST /transactions</code> at a "
        "configurable rate (default 5 tx/s, up to 50 tx/s for load testing). "
        "In attack mode it injects two synthetic scenarios against one real card: "
        "a card-testing burst (8 micro-transactions 40 seconds apart — exercises the "
        "velocity rule at the 6th transaction) and a high-value amount burst "
        "($2,500 against a card averaging ~$85 — fires the spike rule immediately).",
        S["body"],
    ))
    story.append(PageBreak())

    # --------------------------------------------------- 5. PHASE 4
    story.append(p("5. Phase 4 — Investigation Dashboards", S["h1"]))
    story.append(rule())

    story.append(p("5.1  Stage 4A — Streamlit Prototype", S["h2"]))
    story.append(p(
        "<code>dashboards/streamlit_app.py</code> connects directly to the FastAPI endpoints "
        "and validates the investigation workflow before any front-end build overhead. "
        "It was deliberately kept thin so that every workflow assumption could be tested "
        "quickly against the real API contract.",
        S["body"],
    ))
    story.append(metrics_table(
        ["View", "Key elements", "Analyst value"],
        [
            ["KPI bar", "Scored last 24h, open high-risk alerts, confirmed fraud, false alarms, false alarm rate",
             "Instant system health awareness"],
            ["Alert queue", "Filterable by status and min score, paginated, auto-refresh every N seconds",
             "Fast triage without querying the database"],
            ["Investigation detail", "Risk meter (0–100), masked card, trigger reasons (RULE codes highlighted), feature values",
             "Full context in one screen"],
            ["Disposition form", "Fraud / False Alarm radio, notes textarea, authenticated PATCH call",
             "Closes the alert lifecycle cleanly"],
        ],
    ))

    story.append(p("5.2  Stage 4B — React Production Dashboard", S["h2"]))
    story.append(p(
        "<code>dashboards/react/</code> is a Vite + React 18 + TypeScript single-page application "
        "with the same five views as the Streamlit prototype. The Vite dev server proxies "
        "<code>/api</code> to FastAPI so the browser and API share the same origin, "
        "which eliminates CORS in development. <code>npm run build</code> produces a "
        "~150 KB production bundle.",
        S["body"],
    ))
    story.extend(b([
        "Login component: calls POST /auth/login; JWT stored in module-level JS memory only — never localStorage or a cookie.",
        "AuthError class: any 401 response clears the token and redirects to the login form automatically.",
        "AlertsQueue: status and min-score filters; row click loads the detail panel; auto-refreshes every 5 seconds.",
        "AlertDetailPanel: score meter, Low / Medium / High badges, RULE reasons highlighted in red, feature value grid.",
        "DispositionForm: disabled while request is in flight; surfaces server-side error messages to the analyst.",
    ], S["bullet"]))
    story.append(PageBreak())

    # --------------------------------------------------- 6. PHASE 5
    story.append(p("6. Phase 5 — Security Hardening, RBAC & Testing", S["h1"]))
    story.append(rule())

    story.append(p("6.1  Password Hashing", S["h2"]))
    story.append(p(
        "All passwords are hashed with Argon2 via <code>pwdlib[argon2]</code>. "
        "Plaintext never leaves the request scope: it is verified and immediately discarded. "
        "No password, partial hash, or cleartext credential appears in logs, API responses, "
        "or audit records. The <code>users</code> table stores only the Argon2 hash string.",
        S["body"],
    ))

    story.append(p("6.2  JWT Authentication", S["h2"]))
    story.append(kv_table([
        ["Algorithm", "HS256"],
        ["Signing secret", "FRAUDSHIELD_JWT_SECRET env var (dev fallback is explicitly insecure)"],
        ["Token lifetime", "60 minutes (FRAUDSHIELD_JWT_TTL_MINUTES env var)"],
        ["Claims carried", "sub (username), role, uid, iat, exp, iss=fraudshield"],
        ["Token storage (React)", "Module-level JS variable only — never localStorage or a cookie"],
        ["Expiry handling", "FastAPI returns 401; React client clears token and redirects to login"],
        ["Service path", "X-API-Key header (constant-time compare) — bypasses JWT for simulator ingestion"],
    ]))

    story.append(p("6.3  Role-Based Access Control (RBAC)", S["h2"]))
    story.append(metrics_table(
        ["Capability / Endpoint", "Analyst", "Admin"],
        [
            ["POST /auth/login  (login/logout)", "✓", "✓"],
            ["GET /auth/me", "✓", "✓"],
            ["GET /stats  (KPI bar)", "✓", "✓"],
            ["GET /alerts,  GET /alerts/{id}", "✓", "✓"],
            ["PATCH /alerts/{id}  (disposition)", "✓", "✓"],
            ["POST /transactions  (ingestion)", "403", "✓  (or service API key)"],
            ["POST /users,  GET /users", "403", "✓"],
            ["GET /audit  (audit log)", "403", "✓"],
        ],
    ))

    story.append(p("6.4  Audit Logging", S["h2"]))
    story.append(p(
        "Every security-relevant action writes an immutable row to <code>audit_logs</code> "
        "with <code>user_id</code>, <code>action</code>, <code>target_type</code>, "
        "<code>target_id</code>, a <code>details</code> JSONB payload (including "
        "before/after state and reviewer username), and a UTC timestamp. "
        "The append-only pattern means no existing audit row can be modified through "
        "normal application paths.",
        S["body"],
    ))
    story.append(metrics_table(
        ["Action logged", "details payload"],
        [
            ["auth.login_succeeded", "{ username }"],
            ["auth.login_failed", "{ username }"],
            ["alert.disposition_updated", "{ before: {status, notes}, after: {status, notes}, reviewer }"],
            ["user.created", "{ username, role, created_by }"],
        ],
    ))

    story.append(p("6.5  Additional Security Controls", S["h2"]))
    story.extend(b([
        "SQL injection prevention: SQLAlchemy ORM parameterized queries exclusively — no string interpolation into SQL anywhere in the codebase.",
        "Card masking: card_token (hashed PAN) stored in DB but never returned by any endpoint. card_id_masked (**** **** **** XXXX) is the only card identifier visible in API responses and dashboards.",
        "Input validation: Pydantic enforces all bounds at the FastAPI layer; malformed payloads return HTTP 422 before any business logic runs.",
        "Transport security: the service runs plain HTTP in the local demo. Production deployments must place it behind Nginx or Caddy with a valid TLS certificate.",
        "Re-resolution guard: a PATCH on an already-resolved alert returns HTTP 409 Conflict; the status cannot be changed back to Open through the API.",
    ], S["bullet"]))
    story.append(PageBreak())

    # --------------------------------------------------- 7. RESULTS
    story.append(p("7. Evaluation Results & Exit Gates", S["h1"]))
    story.append(rule())

    story.append(p("7.1  Model Metrics (Test Block)", S["h2"]))
    story.append(metrics_table(
        ["Policy", "Block", "TP", "FP", "FN", "Precision", "Recall", "F1", "PR-AUC"],
        [
            ["Model only  (threshold 0.49)", "Val", "187", "116", "96", "0.617", "0.661", "0.638", "0.675"],
            ["Model only  (threshold 0.49)", "Test", "61", "134", "25", "0.313", "0.709", "0.434", "0.506"],
            ["Hybrid  (score ≥ 70)", "Val", "179", "541", "104", "0.249", "0.633", "0.357", "—"],
            ["Hybrid  (score ≥ 70)", "Test", "54", "613", "32", "0.081", "0.628", "0.143", "—"],
        ],
    ))
    story.append(p(
        "Test-block fraud prevalence (0.103%) is well below training (0.457%), "
        "which suppresses precision. At constant training prevalence, the hybrid policy's "
        "operating precision would be materially higher. The model card documents this "
        "explicitly as a proof-of-concept boundary.",
        S["small"],
    ))

    story.append(p("7.2  Latency Results", S["h2"]))
    story.append(kv_table([
        ["fast_rf single-row inference", "4.7 ms avg  |  well under 50 ms gate"],
        ["Full online scoring (100 test rows)", "8.1 ms avg  |  11.4 ms p95"],
        ["Load test (500 tx at 50 tx/s)", "9.9 ms avg  |  stable DB pool throughout"],
    ]))

    story.append(p("7.3  Security Smoke Test Results", S["h2"]))
    story.append(metrics_table(
        ["Check", "Expected", "Result"],
        [
            ["Unauthenticated /alerts, /stats, POST /transactions", "401 authentication required", "✓ PASS"],
            ["Wrong password POST /auth/login", "401 invalid credentials", "✓ PASS"],
            ["Analyst POST /transactions", "403 admin role required", "✓ PASS"],
            ["Analyst GET /users, GET /audit", "403 role not allowed", "✓ PASS"],
            ["Admin GET /users, GET /audit", "200 OK", "✓ PASS"],
            ["card_token field in GET /alerts response", "Not present", "✓ PASS"],
            ["Tampered JWT on GET /stats", "401 invalid token", "✓ PASS"],
        ],
    ))

    story.append(p("7.4  Test Suite Summary", S["h2"]))
    story.append(metrics_table(
        ["Test file", "Tests", "What it covers"],
        [
            ["test_features.py", "9", "Leakage proof, cold-start defaults, batch/online parity, window counts"],
            ["test_ingestion.py", "3", "Schema mapping, cleaning contract, category unknown bucket"],
            ["test_rules.py", "6", "Velocity, amount-spike, travel (force-enabled), indicator reasons"],
            ["test_fast_rf.py", "2", "Numerical parity vs sklearn, per-call latency < 10 ms"],
            ["test_scoring.py", "4", "Fusion, levels, cold-start end-to-end, rule-forced alert"],
            ["test_api.py", "9", "Auth, RBAC, scoring, stats, audit log, user management, validation errors"],
            ["Total", "33", "All passing — zero failures"],
        ],
    ))

    story.append(p("7.5  Phase Exit Gates", S["h2"]))
    story.append(metrics_table(
        ["Phase", "Exit gate", "Status"],
        [
            ["Phase 1", "Zero future-data leakage verified by automated unit test", "✓ MET"],
            ["Phase 2", "PR-AUC, F1, and avg scoring latency < 50 ms documented", "✓ MET  (8.1 ms avg)"],
            ["Phase 3", "All 4 core endpoints tested end-to-end with DB persistence", "✓ MET"],
            ["Phase 4", "Analyst can view reasons and resolve alerts cleanly", "✓ MET"],
            ["Phase 5", "Auth/RBAC enforced, audit trail populated, demo rehearsed", "✓ MET"],
        ],
    ))
    story.append(PageBreak())

    # --------------------------------------------------- 8. LIMITATIONS
    story.append(p("8. Known Limitations", S["h1"]))
    story.append(rule())
    story.extend(b([
        "Synthetic data: Sparkov transactions cannot replicate real-world adversarial adaptation, "
        "international card behaviours, chargeback lag, or network jitter. All metrics are "
        "proof-of-concept performance, not production guarantees.",

        "Training history: only fraudTest.csv (~5 months, Jun–Dec 2020) was available. "
        "Adding fraudTrain.csv (2019–2020) would roughly double labeled history and likely "
        "improve recall on the test block.",

        "Merchant coordinates: Sparkov assigns merchant lat/lon randomly per transaction, "
        "producing ~100 km median consecutive-merchant distances regardless of cardholder "
        "location. The impossible-travel rule is correctly implemented and unit-tested; "
        "it requires data with faithful merchant geography to be useful in scoring.",

        "Probability calibration: calibration gap 0.24 on the validation block. For "
        "threshold-sensitive downstream consumers, a CalibratedClassifierCV pass "
        "would align the 0–100 score scale more faithfully with true fraud rates.",

        "JWT secret and admin password: the defaults ship as human-readable strings "
        "explicitly marked 'change for production'. Any real deployment must rotate "
        "both before first use.",

        "TLS: the service runs plain HTTP in this demo. Production deployments must place "
        "it behind Nginx or Caddy with a valid certificate.",

        "Analyst role in React: the PATCH /alerts/{id} endpoint allows analysts to dispose "
        "alerts. In a real deployment, the reviewer's identity is verified through the JWT "
        "(user_id is written to the alert and audit row); the front-end currently trusts "
        "whatever role is in the token.",
    ], S["bullet"]))
    story.append(PageBreak())

    # --------------------------------------------------- 9. DEMO
    story.append(p("9. Demo Script (5–7 minutes)", S["h1"]))
    story.append(rule())
    story.append(p(
        "<b>Prerequisites:</b> Docker running (<code>docker compose up -d</code>), "
        "API on port 8000 (<code>uvicorn fraudshield.service:app</code>), "
        "Streamlit on port 8501 (<code>streamlit run dashboards/streamlit_app.py</code>), "
        "demo users seeded (<code>python scripts/seed_users.py</code>).",
        S["body"],
    ))
    steps = [
        ("Architecture (30 s)",
         "Open FraudShield.md. Walk through the synchronous scoring path: "
         "transaction → Pydantic validation → prior-history query → 9 features → "
         "fast-forest inference → rules → hybrid score → persist → alert."),
        ("Sign in as Analyst (30 s)",
         "Open http://localhost:8501. Enter analyst.demo / Analyst_Demo_1. "
         "The KPI bar shows current scored/open/fraud counts. "
         "The queue auto-refreshes every 5 seconds."),
        ("Run the simulator (1 min)",
         "In a terminal: python scripts/simulator.py --limit 10 --rate 2 --attacks\n"
         "Watch the queue refresh and add High-risk alerts. "
         "The velocity alert fires on the 6th card-testing transaction "
         "(5+ tx in 10 minutes); the amount burst fires immediately."),
        ("Investigate an alert (1–2 min)",
         "Click any High-risk alert. Point out: the 0–100 risk meter, "
         "the masked card (**** **** **** XXXX), the RULE reason codes "
         "(velocity burst, amount spike), and the ML feature values "
         "(amount ratio, tx count in last hour, seconds since last tx)."),
        ("Disposition (1 min)",
         "Select 'Mark as Fraud', add a note (e.g. 'simulator card-testing burst'), "
         "submit. The alert disappears from the Open queue. "
         "KPI 'Confirmed fraud' increments."),
        ("Audit trail (30 s)",
         "Open http://localhost:8000/docs. Authenticate as admin. "
         "Call GET /audit. Show the alert.disposition_updated row: "
         "before.status=Open, after.status=Fraud, reviewer username, UTC timestamp."),
        ("Latency close (30 s)",
         "Point to the scoring_latency_ms field in the Swagger response "
         "and the avg_latency line in the simulator summary output "
         "(< 15 ms end-to-end) — well under the 50 ms real-time viability gate."),
    ]
    for i, (title, detail_text) in enumerate(steps, 1):
        story.append(KeepTogether([
            p(f"Step {i}: {title}", S["h3"]),
            p(detail_text, S["body"]),
        ]))
    story.append(PageBreak())

    # --------------------------------------------------- 10. FILE STRUCTURE
    story.append(p("10. File Structure & Repository", S["h1"]))
    story.append(rule())
    story.append(kv_table([
        ["Repository", "https://github.com/asdcaaron/FraudShield"],
        ["Commit", "d250aee — FraudShield v1.0.0"],
        ["Total files committed", "50 files  |  6,970 lines"],
        ["Excluded from repo", ".venv/, data/, artifacts/*.joblib, node_modules/, *.log"],
    ]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(p(
        "fraudshield/\n"
        "├── src/fraudshield/\n"
        "│   ├── __init__.py\n"
        "│   ├── config.py          paths, constants, split ratios\n"
        "│   ├── ingestion.py       raw CSV load, schema normalisation, card tokenisation\n"
        "│   ├── features.py        leakage-free feature engineering (batch + online)\n"
        "│   ├── fast_rf.py         direct numpy tree traversal for < 10 ms inference\n"
        "│   ├── rules.py           deterministic velocity / spike / travel rules\n"
        "│   ├── scoring.py         hybrid 0-100 score fusion, reason codes\n"
        "│   ├── db.py              SQLAlchemy ORM (5 tables), schema bootstrap\n"
        "│   ├── auth.py            Argon2 hashing, JWT, RBAC FastAPI dependencies\n"
        "│   └── service.py         FastAPI app: all endpoints + audit logging\n"
        "├── scripts/\n"
        "│   ├── prepare_data.py    clean CSV → Parquet splits + feature metadata\n"
        "│   ├── run_eda.py         EDA report + figures\n"
        "│   ├── train_model.py     RF + IsoForest → scoring_bundle.joblib\n"
        "│   ├── evaluate_model.py  metrics, PR curve, confusion matrix, model card\n"
        "│   ├── init_db.py         schema creation + history seeding\n"
        "│   ├── seed_users.py      Argon2-hashed demo accounts\n"
        "│   └── simulator.py       replay + card-testing / burst attack modes\n"
        "├── dashboards/\n"
        "│   ├── streamlit_app.py   Phase 4A: Streamlit prototype with JWT auth\n"
        "│   └── react/             Phase 4B: Vite + React 18 + TypeScript\n"
        "│       ├── src/\n"
        "│       │   ├── App.tsx\n"
        "│       │   ├── api.ts     JWT-aware fetch client\n"
        "│       │   ├── types.ts\n"
        "│       │   └── components/  Login, KpiBar, AlertsQueue,\n"
        "│       │                    AlertDetailPanel, DispositionForm\n"
        "│       └── vite.config.ts   /api proxy to FastAPI\n"
        "├── tests/\n"
        "│   ├── test_features.py   leakage, cold-start, batch/online parity\n"
        "│   ├── test_ingestion.py  schema, cleaning, tokenisation\n"
        "│   ├── test_rules.py      velocity, spike, travel, indicators\n"
        "│   ├── test_fast_rf.py    parity vs sklearn, latency\n"
        "│   ├── test_scoring.py    fusion, levels, end-to-end\n"
        "│   └── test_api.py        auth, RBAC, scoring, audit, validation\n"
        "├── reports/\n"
        "│   ├── eda_report.md\n"
        "│   ├── split_summary.md / .json\n"
        "│   ├── model_card.md\n"
        "│   ├── final_report.md\n"
        "│   └── FraudShield_Project_Report.pdf   ← this document\n"
        "├── docker-compose.yml     PostgreSQL 16 on localhost:5433\n"
        "├── pyproject.toml\n"
        "└── requirements.txt",
        S["code"],
    ))
    story.append(Spacer(1, 0.4 * cm))
    story.append(p(
        "To reproduce the full working state from a fresh clone:",
        S["body"],
    ))
    story.append(p(
        "docker compose up -d\n"
        "python -m venv .venv && .venv/Scripts/pip install -r requirements.txt -e .\n"
        "python scripts/prepare_data.py      # clean CSV → Parquet splits\n"
        "python scripts/train_model.py       # RF + fast_rf bundle\n"
        "python scripts/init_db.py --seed-history\n"
        "python scripts/seed_users.py\n"
        "uvicorn fraudshield.service:app     # API on :8000\n"
        "streamlit run dashboards/streamlit_app.py  # dashboard on :8501",
        S["code"],
    ))

    return story


# ================================================================== TEMPLATE
class FraudShieldTemplate(SimpleDocTemplate):
    """Page template with header/footer on all pages except the cover."""

    def __init__(self, path):
        super().__init__(
            str(path),
            pagesize=A4,
            leftMargin=MARGIN,
            rightMargin=MARGIN,
            topMargin=MARGIN + 0.4 * cm,
            bottomMargin=MARGIN + 0.4 * cm,
            title="FraudShield Project Report",
            author="Aaron",
            subject="Real-Time Transaction Fraud Detection — All Phases",
        )
        self._page = 0

    def handle_pageBegin(self):
        super().handle_pageBegin()
        self._page += 1

    def afterPage(self):
        canvas = self.canv
        p_num = self._page
        if p_num == 1:
            # Cover page: solid navy background
            canvas.setFillColor(NAVY)
            canvas.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
            return
        # Header bar
        canvas.setFillColor(NAVY)
        canvas.rect(0, PAGE_H - 1.1 * cm, PAGE_W, 1.1 * cm, fill=1, stroke=0)
        canvas.setFillColor(WHITE)
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawString(MARGIN, PAGE_H - 0.72 * cm, "FraudShield — Project Report")
        canvas.setFont("Helvetica", 9)
        canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 0.72 * cm, "v1.0  ·  December 2026")
        # Footer
        canvas.setFillColor(MID)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(MARGIN, 0.6 * cm, "Simulated data — not for production use")
        canvas.drawRightString(PAGE_W - MARGIN, 0.6 * cm, f"Page {p_num - 1}")
        canvas.setStrokeColor(colors.HexColor("#cfd8e0"))
        canvas.setLineWidth(0.4)
        canvas.line(MARGIN, 0.95 * cm, PAGE_W - MARGIN, 0.95 * cm)


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    S = build_styles()
    doc = FraudShieldTemplate(OUT_PATH)
    story = build_story(S)
    doc.build(story)
    print(f"PDF written → {OUT_PATH}")
    print(f"File size:   {OUT_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
