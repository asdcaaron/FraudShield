"""Create the FraudShield schema and optionally seed historical transactions.

Usage:
    python scripts/init_db.py                     # create tables only
    python scripts/init_db.py --seed-history      # + backfill all transactions
                                                  #   strictly before the test block
    python scripts/init_db.py --truncate          # wipe domain tables first

History seeding loads committed card history so that replaying the test block
(simulator.py) computes realistic online features; history rows carry no
scores - they predate the scoring service.
"""

from __future__ import annotations

import argparse
import sys
from datetime import timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from fraudshield import db  # noqa: E402
from fraudshield.config import PROCESSED_TX, TEST_PARQUET  # noqa: E402

CHUNK = 2_000


def truncate(session) -> None:
    for table in (db.AuditLog, db.Alert, db.Score, db.Transaction, db.User):
        session.query(table).delete()
    session.commit()


def seed_history(session) -> int:
    timeline = pd.read_parquet(PROCESSED_TX, columns=[
        "trans_ts", "card_token", "card_last4", "amount", "merchant",
        "category", "card_lat", "card_long", "merch_lat", "merch_long", "is_fraud",
    ])
    test_start = pd.read_parquet(TEST_PARQUET, columns=["trans_ts"])["trans_ts"].min()
    history = timeline[timeline["trans_ts"] < test_start]
    print(f"seeding {len(history):,} history rows (before {test_start})")

    inserted = 0
    frame = history.reset_index(drop=True)
    for start in range(0, len(frame), CHUNK):
        chunk = frame.iloc[start:start + CHUNK]
        rows = []
        for rec in chunk.to_dict("records"):
            rows.append(
                db.Transaction(
                    card_token=rec["card_token"],
                    card_last4=rec["card_last4"],
                    amount=float(rec["amount"]),
                    merchant=rec["merchant"],
                    category=rec["category"],
                    latitude=float(rec["card_lat"]),
                    longitude=float(rec["card_long"]),
                    merch_latitude=float(rec["merch_lat"]),
                    merch_longitude=float(rec["merch_long"]),
                    trans_ts=rec["trans_ts"].to_pydatetime().replace(tzinfo=timezone.utc),
                )
            )
        session.add_all(rows)
        session.commit()
        inserted += len(rows)
        print(f"  {inserted:,} rows committed", flush=True)
    return inserted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-history", action="store_true")
    parser.add_argument("--truncate", action="store_true")
    args = parser.parse_args()

    db.init_schema()
    session = db.session_factory()
    try:
        if args.truncate:
            truncate(session)
            print("tables truncated")
        if args.seed_history:
            count = seed_history(session)
            print(f"history seeded: {count:,} transactions")
    finally:
        session.close()
    print("schema ready")


if __name__ == "__main__":
    main()
