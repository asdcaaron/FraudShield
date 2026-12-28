"""Chronological transaction replay + synthetic attack scenarios.

Modes:
    python scripts/simulator.py --limit 200 --rate 5        # normal replay
    python scripts/simulator.py --limit 0 --attacks        # attacks only
    python scripts/simulator.py --attacks --card <token>   # target one card

Attacks:
    card_testing  - 8 rapid micro-transactions 40s apart on one card; exercises
                    the velocity rule (>5 tx within 10 minutes).
    amount_burst  - one purchase at 10x the card's seeded historical average;
                    exercises the amount-spike rule.

Timestamps for attacks use the wall clock in UTC, which is strictly after all
seeded 2020 history, so the scorer's prior-window queries see real context.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402
import pandas as pd  # noqa: E402

from fraudshield.config import PROCESSED_TX, TEST_PARQUET  # noqa: E402


def load_replay_source():
    test = pd.read_parquet(TEST_PARQUET)
    timeline = pd.read_parquet(PROCESSED_TX)
    test_start = test["trans_ts"].min()
    history = timeline[timeline["trans_ts"] < test_start]
    replay = test.sort_values("trans_ts")
    return replay, history


def row_payload(row, ts=None):
    return {
        "trans_ts": (ts if ts is not None else row["trans_ts"]).isoformat(),
        "card_token": row["card_token"],
        "card_last4": row["card_last4"],
        "amount": float(row["amount"]),
        "merchant": row["merchant"],
        "category": row["category"],
        "latitude": float(row["card_lat"]),
        "longitude": float(row["card_long"]),
        "merch_latitude": float(row["merch_lat"]),
        "merch_longitude": float(row["merch_long"]),
    }


def pick_card_token(history: pd.DataFrame, requested: str | None) -> tuple[str, str]:
    if requested:
        sub = history[history["card_token"] == requested]
        if sub.empty:
            raise SystemExit(f"card token {requested} has no seeded history")
    else:
        sub = history.groupby("card_token").size().sort_values(ascending=False).head(50)
        sub = history[history["card_token"].isin(sub.index)]
    row = sub.iloc[len(sub) // 2]
    return row["card_token"], row["card_last4"]


def post(client, url, payload, headers=None):
    resp = client.post(f"{url}/transactions", json=payload, headers=headers or {})
    resp.raise_for_status()
    return resp.json()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--limit", type=int, default=50, help="replay rows (0 = none)")
    parser.add_argument("--rate", type=float, default=5.0, help="tx per second")
    parser.add_argument("--attacks", action="store_true", help="run attack scenarios")
    parser.add_argument("--card", default=None, help="card token for attacks")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--password", default=None,
                        help="admin password; defaults to FRAUDSHIELD_ADMIN_PASSWORD "
                             "or the seeded demo value")
    args = parser.parse_args()

    password = args.password or os.environ.get(
        "FRAUDSHIELD_ADMIN_PASSWORD", "ChangeMe_Admin_1"
    )
    replay, history = load_replay_source()
    client = httpx.Client(timeout=30.0)

    token = None
    api_key_header = os.environ.get("FRAUDSHIELD_API_KEY")
    if api_key_header:
        headers = {"X-API-Key": api_key_header}
        probe = client.post(f"{args.url}/transactions", headers=headers, json=None)
        # A malformed body yields 422 only when the key was accepted.
        if probe.status_code == 422:
            print("authorized via service API key")
        else:
            api_key_header = None
    if not api_key_header:
        resp = client.post(
            f"{args.url}/auth/login",
            json={"username": args.username, "password": password},
        )
        if resp.status_code != 200:
            raise SystemExit(
                f"authentication failed ({resp.status_code}); pass --username/--password "
                "or set FRAUDSHIELD_API_KEY"
            )
        token = resp.json()["access_token"]
        print(f"authenticated as {args.username} (role {resp.json()['role']})")

    auth_headers = {"X-API-Key": api_key_header} if api_key_header else (
        {"Authorization": f"Bearer {token}"} if token else {}
    )

    latencies: list[float] = []
    alerts = highs = 0
    sent = 0

    def handle(payload, label):
        nonlocal alerts, highs, sent
        out = post(client, args.url, payload, headers=auth_headers)
        sent += 1
        latencies.append(out["scoring_latency_ms"])
        alerts += int(out["alert_created"])
        highs += int(out["score"] >= 70)
        print(
            f"[{label}] tx={out['transaction_id']} score={out['score']} "
            f"level={out['level']} alert={out['alert_created']} "
            f"latency={out['scoring_latency_ms']}ms"
        )

    if args.limit > 0:
        block = replay.head(args.limit)
        delay = 1.0 / max(args.rate, 0.01)
        for i, (_, row) in enumerate(block.iterrows(), start=1):
            handle(row_payload(row), f"replay {i}/{len(block)}")
            time.sleep(delay)

    if args.attacks:
        attack_token, last4 = pick_card_token(history, args.card)
        now = datetime.now(timezone.utc).replace(microsecond=0)
        print(f"attack card: {attack_token} (**** {last4})")

        for i in range(8):
            payload = {
                "trans_ts": (now + timedelta(seconds=40 * i)).isoformat(),
                "card_token": attack_token,
                "card_last4": last4,
                "amount": 3.5 + i,
                "merchant": "fraud_CardTestingProbe",
                "category": "shopping_net",
                "latitude": 35.0,
                "longitude": -80.0,
                "merch_latitude": 35.4,
                "merch_longitude": -80.4,
            }
            handle(payload, f"card_testing {i + 1}/8")

        burst_payload = {
            "trans_ts": (now + timedelta(minutes=5)).isoformat(),
            "card_token": attack_token,
            "card_last4": last4,
            "amount": 2500.0,
            "merchant": "fraud_HighValueBurst",
            "category": "shopping_net",
            "latitude": 35.0,
            "longitude": -80.0,
            "merch_latitude": 36.8,
            "merch_longitude": -79.2,
        }
        handle(burst_payload, "amount_burst")

    if sent:
        print(
            f"summary: sent={sent} alerts={alerts} high_scores={highs} "
            f"avg_latency={sum(latencies) / len(latencies):.1f}ms"
        )
    else:
        print("nothing sent (use --limit and/or --attacks)")


if __name__ == "__main__":
    main()
