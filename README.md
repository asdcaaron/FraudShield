# FraudShield

Real-time transaction fraud detection prototype over the Sparkov simulated credit card
dataset. See `../FraudShield.md` for the full phase-by-phase blueprint.

Phase 1 (this checkout so far):

- `src/fraudshield/ingestion.py` - raw CSV load, schema normalization, quality audit, cleaning.
- `src/fraudshield/features.py` - leakage-free feature engineering shared by training and the
  future FastAPI scoring path (batch + online implementations of one spec).
- `scripts/prepare_data.py` - clean the raw CSV and write chronological train/val/test splits.
- `scripts/run_eda.py` - EDA report + figures under `reports/`.
- `tests/` - leakage, cold-start, batch/online parity, and ingestion tests.

## Quickstart

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt -e .
.venv\Scripts\python scripts\prepare_data.py   # writes data/processed/*.parquet + reports/split_summary.md
.venv\Scripts\python scripts\run_eda.py        # writes reports/eda_report.md + reports/figures/
.venv\Scripts\python scripts\train_model.py    # Phase 2: RF + IsolationForest -> artifacts/scoring_bundle.joblib
.venv\Scripts\python scripts\evaluate_model.py # Phase 2: reports/model_card.md + figures + latency
.venv\Scripts\python -m pytest                 # leakage, rules, scoring, fast-RF, API tests

## Phase 3: database + scoring service + simulator

Docker Compose brings up PostgreSQL on localhost:5433 with self-contained
credentials; override the target with `DATABASE_URL` (any SQLAlchemy URL - the
tests run the same schema on SQLite).

```powershell
docker compose up -d                       # postgres on localhost:5433
.venv\Scripts\python -m pip install -r requirements.txt -e .
.venv\Scripts\python scripts\init_db.py --truncate --seed-history
.venv\Scripts\python -m uvicorn fraudshield.service:app --port 8000
# in a second shell:
.venv\Scripts\python scripts\simulator.py --limit 50 --rate 5 --attacks
```

- API docs: http://127.0.0.1:8000/docs
- `POST /transactions` scores synchronously from strictly prior DB history and
  opens an alert at score >= 70; `GET /alerts`, `GET /alerts/{id}`,
  `PATCH /alerts/{id}` drive the investigation workflow (audit-logged), and
  `GET /stats` backs the dashboard KPI bar.
- Authentication/RBAC, JWT and reviewer identity land in Phase 5.

## Phase 4: dashboards

Stage 4A - Streamlit prototype (KPI bar, filterable alert queue, detail panel
with reason codes and feature values, disposition form):

```powershell
.venv\Scripts\python -m streamlit run dashboards/streamlit_app.py
# open http://localhost:8501
```

Stage 4B - React production-style dashboard (auto-refreshing queue, badges,
detail panel, disposition form; dev server proxies /api to FastAPI):

```powershell
cd dashboards\react
npm install
npm run dev      # http://localhost:5173
npm run build    # static bundle under dashboards/react/dist
```

Both consume the same FastAPI endpoints; analyst sign-in is a local stand-in
until Phase 5 ships JWT authentication and RBAC.
```

Raw CSV location defaults to `../fraudTest.csv/fraudTest.csv` (a folder containing the CSV)
and can be overridden with `FRAUDSHIELD_RAW_CSV`.

## Dataset notes / assumptions

- Sparkov timestamps are naive local strings; they are parsed and localized as UTC
  (`trans_ts` column, tz-aware). Only relative ordering matters for leakage-free splits.
- `lat`/`long` are the cardholder's home coordinates; `merch_lat`/`merch_long` are the
  merchant's. `dist_card_merchant_km` is the Haversine distance between them.
- `cc_num` is never carried forward as-is: ingestion derives a salt-free SHA-256 token
  (`card_token`) plus `card_last4` for masking.
- Only `fraudTest.csv` is present. Splits are chronological *within* that file; adding
  `fraudTrain.csv` upstream of the split just increases training history.
