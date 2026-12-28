# FraudShield — Final Project Report

**Version:** 1.0 · **Completed:** December 2026  
**Stack:** Python 3.13 · Scikit-learn · FastAPI · PostgreSQL 16 · Streamlit · React/Vite  
**Dataset:** Sparkov Simulated Credit Card Transactions (`fraudTest.csv`, 555,719 rows)

---

## 1. Project summary

FraudShield is an end-to-end, real-time transaction fraud detection system built over five structured phases. It ingests simulated card transactions, scores each one through a hybrid machine-learning and rule-based engine in under 15 ms, persists results in a PostgreSQL database, and surfaces high-risk alerts to analysts through a secure investigation dashboard. The system is explicitly scoped to simulated traffic; live banking rails, real customer PII, and automated account blocking are out of scope throughout.

---

## 2. What was built

### Phase 1 — Data exploration & leakage-free features

- Loaded and audited 555,719 Sparkov transactions. Zero quality issues (no nulls, no duplicates, no negative amounts, no out-of-range coordinates). Card numbers are tokenized on ingest (SHA-256 prefix); only `card_last4` is kept for display masking.
- Chronological 70/15/15 split (never random): train ends 2020-11-20, val through 2020-12-13, test through 2020-12-31.
- Nine leakage-free features computed identically for batch training and real-time inference: `amount_to_card_avg`, `tx_count_1h`, `tx_count_24h`, `tx_count_10m`, `time_since_prev_tx` (+`is_first_tx` cold-start flag), `hour_of_day`, `day_of_week`, `category_code`, `dist_card_merchant_km` (Haversine).
- **Exit gate:** automated unit tests confirm that appending or altering future transactions produces zero delta on any earlier transaction's feature vector.

### Phase 2 — Model, rules engine, and risk scoring

- **Random Forest** (`max_depth=24`, `min_samples_leaf=5`, 300 trees, `balanced_subsample`) selected through chronological TimeSeriesSplit CV (3 folds). PR-AUC on the validation block: **0.675**.
- **Isolation Forest** companion trained on legitimate-history features; shipped in the bundle for offline anomaly analysis. CV showed no PR-AUC improvement from feeding its per-request score to the forest, and doing so added ~50 ms per request (sklearn validation overhead), so it is not a model input on the scoring path.
- **Fast forest traversal** (`fast_rf.py`): sklearn's `predict_proba` carries a fixed ~50 ms per-call overhead on this Python 3.13 stack regardless of tree count. `fast_rf.py` flattens each fitted tree into plain numpy arrays and traverses them directly, reducing single-row inference to **~7 ms** while producing results identical to sklearn's (pinned by `test_fast_rf.py` to within 1e-9).
- **Deterministic rules layer:** velocity burst (>5 tx within 10 minutes), amount spike (≥8× card prior average AND amount ≥ $200). The impossible-travel rule is implemented and tested but disabled for scoring: Sparkov assigns merchant coordinates randomly per transaction, producing ~100 km median consecutive-merchant distances and 3,395 spurious travel flags for 11 true frauds on the test block.
- **Hybrid scoring:** `score = max(round(p_fraud × 100), 70)` when any rule fires, else `round(p_fraud × 100)`. Thresholds: Low 0–39 (record only), Medium 40–69 (queue for review), High 70–100 (immediate alert).
- **Model card metrics (test block, 83,358 rows, 86 frauds):**

| Policy | TP | FP | FN | Precision | Recall | F1 | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model only, threshold 0.49 | 61 | 134 | 25 | 0.313 | 0.709 | 0.434 | 0.506 |
| Hybrid, score ≥ 70 alert | 54 | 613 | 32 | 0.081 | 0.628 | 0.143 | — |

The test block's fraud prevalence (0.10%) is well below the training block's (0.46%); precision at constant prevalence would be materially higher than test-block numbers suggest.

- **Latency:** fast-forest single-row inference 4.7 ms avg; full online scoring path (feature build from DB history + rules + inference) 8.1 ms avg, 11.4 ms p95 on 100 sampled test rows.

### Phase 3 — PostgreSQL schema & FastAPI scoring service

- Five-table schema: `transactions`, `scores` (JSONB reasons + features), `alerts`, `users`, `audit_logs`. Check constraints, unique indexes, and a composite B-tree index on `(card_token, trans_ts)` for fast 1h/24h/10m window queries.
- Four core endpoints: `POST /transactions`, `GET /alerts`, `GET /alerts/{id}`, `PATCH /alerts/{id}`. Each is Pydantic-validated (positive amounts, tz-aware timestamps, bounded coordinates, status enum). Raw card numbers never appear in responses; `card_id_masked` is the only card identifier surfaced.
- `simulator.py`: chronological replay at configurable speed + synthetic card-testing (8 rapid micro-transactions) and high-value burst attack modes to exercise velocity and amount-spike rules on demand.
- Docker Compose file brings up PostgreSQL 16 on localhost:5433 with self-contained credentials; `DATABASE_URL` overrides the target for any SQLAlchemy-compatible backend.

### Phase 4 — Investigation dashboards

- **Stage 4A — Streamlit prototype** (`dashboards/streamlit_app.py`): KPI bar (scored last 24h, open alerts, confirmed fraud, false alarms, false alarm rate), filterable alert queue with auto-refresh, investigation detail panel (risk meter, trigger reasons with rule codes visually separated, feature values), Argon2-authenticated disposition form.
- **Stage 4B — React dashboard** (`dashboards/react/`): Vite + React 18 + TypeScript, same five views as Streamlit. Auto-refreshing queue every 5 seconds, color-coded Low/Medium/High badges, full detail panel, disposition form with error handling. Dev server proxies `/api` to FastAPI; `npm run build` produces a ~150 KB production bundle under `dist/`.

### Phase 5 — Security hardening, RBAC, testing & demo

- **Password hashing:** Argon2 via `pwdlib[argon2]`. Plaintext never leaves the request scope; no password is logged or persisted.
- **JWT authentication:** HS256, short-lived (60 min default, `FRAUDSHIELD_JWT_TTL_MINUTES`), signed with `FRAUDSHIELD_JWT_SECRET`. The dev fallback secret is explicitly marked insecure in code and documentation.
- **RBAC matrix enforced at every endpoint:**

| Endpoint | Analyst | Admin |
| --- | --- | --- |
| `POST /auth/login` | ✓ | ✓ |
| `GET /auth/me` | ✓ | ✓ |
| `GET /stats`, `GET /alerts`, `GET /alerts/{id}`, `PATCH /alerts/{id}` | ✓ | ✓ |
| `POST /transactions` | 403 | ✓ (or service `X-API-Key`) |
| `POST /users`, `GET /users`, `GET /audit` | 403 | ✓ |

- **Audit logging:** every login attempt (success and failure), every alert disposition, every user creation written to `audit_logs` with `user_id`, `action`, `target_id`, before/after state, and UTC timestamp.
- **Input validation:** Pydantic enforces positive amounts, tz-aware timestamps, bounded lat/lon, password minimum length (10 chars), username pattern, and status enum values. All malformed payloads yield HTTP 422.
- **SQL injection prevention:** ORM parameterized queries exclusively throughout; no string interpolation into SQL.
- **Card masking:** `card_token` (hashed) is stored in the DB but never exposed in API responses or the dashboard. Only `card_id_masked` (`**** **** **** XXXX`) is visible.

**Security smoke test results (live against the authenticated service):**
- Unauthenticated access to `/alerts`, `/stats`, `POST /transactions` → 401 "authentication required" ✓
- Bad credentials → 401 "invalid credentials" ✓
- Analyst `POST /transactions` → 403 ✓; analyst `GET /users` → 403 ✓; analyst `GET /audit` → 403 ✓
- Admin `GET /users` → 200 ✓; admin `GET /audit` → 200 ✓
- No `card_token` field in alert list responses ✓
- Tampered JWT → 401 "invalid token" ✓

**Load test results (500 sequential transactions streamed via simulator at 50 tx/s):**  
Average scoring latency: **9.9 ms**. Stable DB connection pool throughout. 2 High-risk alerts generated from organic test-block data.

**Full test suite: 33 tests passing** across features (leakage proof, cold-start, batch/online parity), ingestion, rules, fast-RF, scoring, and API (auth, RBAC, end-to-end scoring, audit, validation errors).

---

## 3. Known limitations

- **Synthetic data:** Sparkov transactions cannot replicate real-world adversarial adaptation, international card behaviors, chargeback lag, or network jitter. All metrics are proof-of-concept performance, not production guarantees.
- **Training history:** only `fraudTest.csv` (~5 months) was available. Adding `fraudTrain.csv` (2019–2020) would roughly double labeled history and likely improve recall on the test block.
- **Merchant coordinates:** Sparkov places merchants randomly per transaction, so the impossible-travel rule produces ~100 km median consecutive distances regardless of card location. The rule is correctly implemented and tested; re-enabling it requires data with faithful merchant geography.
- **Probability calibration:** the calibration gap on the validation block is 0.24 (max bin |predicted mean − observed fraud rate|). For threshold-sensitive downstream consumers, a `CalibratedClassifierCV` pass would align the 0–100 score scale more faithfully with true fraud rates.
- **JWT secret and admin password:** the defaults ship as human-readable strings explicitly marked "change for production." Any real deployment must rotate both before first use.
- **TLS:** the service runs plain HTTP in this demo. For any deployment beyond localhost, place it behind Nginx or Caddy with a valid certificate (or use the self-signed certificate path documented in the blueprint).
- **Phase 5 wiring complete:** the React dashboard calls `POST /auth/login` on form submission, stores the returned JWT in module-level memory only (never `localStorage` or a cookie), injects it as a `Bearer` header on every subsequent request, and clears it automatically on 401 responses, redirecting the user back to the sign-in form.

---

## 4. Demo script (5–7 minutes)

**Prerequisite:** Docker running (`docker compose up -d`), API on port 8000, Streamlit on port 8501, demo users seeded (`python scripts/seed_users.py`).

1. **Architecture** (30 s): open `FraudShield.md` overview diagram section; point out the synchronous scoring path — transaction → features from DB → model + rules → persist → alert.

2. **Sign in as Analyst** (30 s): open `http://localhost:8501`. Enter `analyst.demo` / `Analyst_Demo_1`. KPI bar shows current scored/open/fraud counts. The queue auto-refreshes every 5 seconds.

3. **Run the simulator** (1 min): in a terminal:
   ```
   python scripts/simulator.py --limit 10 --rate 2 --attacks
   ```
   Watch the Streamlit queue refresh and add High-risk alerts. Note the velocity alert fires on the 6th card-testing transaction (5+ tx in 10 minutes) and the amount-burst fires immediately.

4. **Investigate an alert** (1–2 min): click any High-risk alert in the queue. Point out the risk meter, masked card (`**** **** **** XXXX`), the RULE reason codes in red (velocity burst, amount spike), and the ML feature values (amount ratio, tx count, distance).

5. **Disposition** (1 min): select "Mark as Fraud", add a note ("simulator card-testing burst"), submit. The alert disappears from the Open queue; KPI "Confirmed fraud" increments.

6. **Audit trail** (30 s): sign in as admin at `/docs` (Swagger UI). Call `GET /audit` with the admin Bearer token. Show the `alert.disposition_updated` row with `before.status=Open`, `after.status=Fraud`, reviewer username, and UTC timestamp.

7. **Close** (30 s): note the < 15 ms end-to-end latency printed in the simulator output and shown in the `scoring_latency_ms` field of the Swagger response — well under the 50 ms gate required for real-time viability.

---

## 5. File structure

```
fraudshield/
├── src/fraudshield/
│   ├── config.py          paths, constants, split ratios
│   ├── ingestion.py       raw CSV load, schema normalization, card tokenization
│   ├── features.py        leakage-free feature engineering (batch + online)
│   ├── fast_rf.py         direct numpy tree traversal for <10 ms inference
│   ├── rules.py           deterministic velocity / spike / travel rules
│   ├── scoring.py         hybrid 0-100 score fusion, reason codes
│   ├── db.py              SQLAlchemy ORM (5 tables), schema bootstrap
│   ├── auth.py            Argon2 hashing, JWT, RBAC FastAPI dependencies
│   └── service.py         FastAPI app: all endpoints + audit logging
├── scripts/
│   ├── prepare_data.py    clean CSV → Parquet splits + feature metadata
│   ├── run_eda.py         EDA report + figures
│   ├── train_model.py     RF + IsoForest → scoring_bundle.joblib
│   ├── evaluate_model.py  metrics, PR curve, confusion matrix, model card
│   ├── init_db.py         schema creation + history seeding
│   ├── seed_users.py      Argon2-hashed demo accounts
│   └── simulator.py       replay + card-testing / burst attack modes
├── dashboards/
│   ├── streamlit_app.py   Phase 4A: Streamlit prototype with JWT auth
│   └── react/             Phase 4B: Vite + React 18 + TypeScript
├── tests/                 33 tests: features, ingestion, rules, fast-RF, API
├── data/processed/        Parquet splits (train / val / test)
├── artifacts/             scoring_bundle.joblib, feature_metadata.json
├── reports/               eda_report.md, split_summary.md, model_card.md
├── docker-compose.yml     PostgreSQL 16 on localhost:5433
└── requirements.txt
```
