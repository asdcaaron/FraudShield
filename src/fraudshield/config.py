"""Central paths and constants for the FraudShield Phase 1 pipeline."""

from __future__ import annotations

import os
from pathlib import Path

# src/fraudshield/config.py -> <project>/src/fraudshield/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent

RAW_CSV = Path(
    os.environ.get(
        "FRAUDSHIELD_RAW_CSV",
        str(WORKSPACE_ROOT / "fraudTest.csv" / "fraudTest.csv"),
    )
)

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

for _dir in (PROCESSED_DIR, FIGURES_DIR, ARTIFACTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

PROCESSED_TX = PROCESSED_DIR / "transactions.parquet"
TRAIN_PARQUET = PROCESSED_DIR / "train.parquet"
VAL_PARQUET = PROCESSED_DIR / "val.parquet"
TEST_PARQUET = PROCESSED_DIR / "test.parquet"

# Chronological split ratios (train / val / test). Never random-split this data.
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

# Cold-start sentinel for time_since_prev_tx: "large" so it can never be confused
# with a genuinely short gap; paired with the is_first_tx flag.
FIRST_TX_SENTINEL_SECONDS = 1_000_000_000.0

CATEGORY_UNKNOWN_CODE_TOKEN = "__unknown__"

DATASET_VERSION_TAG = "sparkov-test-v1"
