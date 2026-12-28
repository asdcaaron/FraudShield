"""Phase 1 data preparation: clean the raw CSV, engineer features, split chronologically.

Run from the project root:
    python scripts/prepare_data.py

Outputs
    data/processed/transactions.parquet   full cleaned + feature-enriched timeline
    data/processed/{train,val,test}.parquet chronological 70/15/15 splits
    artifacts/feature_metadata.json       category map, sentinels, feature order
    reports/split_summary.md / .json      split boundaries, sizes, fraud rates
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from fraudshield.config import (  # noqa: E402
    DATASET_VERSION_TAG,
    PROCESSED_TX,
    RAW_CSV,
    REPORTS_DIR,
    TEST_PARQUET,
    TRAIN_PARQUET,
    TRAIN_RATIO,
    VAL_PARQUET,
    VAL_RATIO,
)
from fraudshield.features import (  # noqa: E402
    build_category_map,
    compute_batch_features,
    save_feature_metadata,
)
from fraudshield.ingestion import clean_transactions, load_raw  # noqa: E402


def chronological_splits(df: pd.DataFrame):
    """Cut a time-sorted frame into train/val/test blocks by timestamp boundaries."""
    n = len(df)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))
    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]
    # Guards: never let a boundary split rows sharing the same timestamp across sets.
    for name, block in (("train", train), ("val", val), ("test", test)):
        if block.empty:
            raise RuntimeError(f"empty {name} split; adjust ratios")
    assert train["trans_ts"].max() <= val["trans_ts"].min() <= val["trans_ts"].max() <= test["trans_ts"].min()
    return train, val, test


def main() -> None:
    print(f"raw csv: {RAW_CSV}")
    raw = load_raw(RAW_CSV)
    print(f"raw rows loaded: {len(raw):,}")

    clean, audit = clean_transactions(raw)
    for key, value in audit.items():
        print(f"audit | {key}: {value}")

    category_map = build_category_map(clean["category"].unique())
    meta_path = save_feature_metadata(category_map, DATASET_VERSION_TAG)
    print(f"feature metadata -> {meta_path}")

    enriched = compute_batch_features(clean, category_map=category_map)
    print(f"feature pass rows: {len(enriched):,}")

    PROCESSED_TX.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_parquet(PROCESSED_TX, index=False)
    print(f"processed timeline -> {PROCESSED_TX}")

    train, val, test = chronological_splits(enriched)
    train.to_parquet(TRAIN_PARQUET, index=False)
    val.to_parquet(VAL_PARQUET, index=False)
    test.to_parquet(TEST_PARQUET, index=False)

    def block_stats(block: pd.DataFrame) -> dict:
        return {
            "rows": int(len(block)),
            "fraud_rows": int(block["is_fraud"].sum()),
            "fraud_rate": float(block["is_fraud"].mean()),
            "start": str(block["trans_ts"].min()),
            "end": str(block["trans_ts"].max()),
            "unique_cards": int(block["card_token"].nunique()),
            "cold_start_rows": int(block["is_first_tx"].sum()),
        }

    summary = {
        "dataset_version": DATASET_VERSION_TAG,
        "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": round(1 - TRAIN_RATIO - VAL_RATIO, 4)},
        "quality_audit": audit,
        "train": block_stats(train),
        "val": block_stats(val),
        "test": block_stats(test),
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))

    lines = [
        "# FraudShield Phase 1 - Temporal Split Summary",
        "",
        f"Dataset version: `{DATASET_VERSION_TAG}`",
        "",
        "| Split | Rows | Fraud rows | Fraud rate | Window (UTC) | Unique cards | Cold-start rows |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for name, block in (("train", train), ("val", val), ("test", test)):
        s = block_stats(block)
        lines.append(
            f"| {name} | {s['rows']:,} | {s['fraud_rows']:,} | {s['fraud_rate']:.4%} "
            f"| {s['start']} -> {s['end']} | {s['unique_cards']} | {s['cold_start_rows']} |"
        )
    (REPORTS_DIR / "split_summary.md").write_text("\n".join(lines) + "\n")
    print(f"split summary -> {REPORTS_DIR / 'split_summary.md'}")


if __name__ == "__main__":
    main()
