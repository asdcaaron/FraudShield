"""Leakage-free feature engineering.

One spec, two implementations:

- :func:`compute_batch_features` - vectorized per-card pass over a sorted frame
  (training / evaluation).
- :func:`compute_online_features` - single-transaction scoring against the strictly
  prior history of that card (future FastAPI path).

Both define "prior" identically and strictly: rows of the same card whose timestamp is
**less than** the current transaction timestamp. Rows sharing the current timestamp are
never counted as history. The parity between the two implementations is pinned by
``tests/test_features.py``.

Cold-start defaults follow the blueprint: neutral ratio 1.0, window counts 0, and a
large sentinel (plus ``is_first_tx`` flag) for ``time_since_prev_tx``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    ARTIFACTS_DIR,
    CATEGORY_UNKNOWN_CODE_TOKEN,
    FIRST_TX_SENTINEL_SECONDS,
)

FEATURE_COLUMNS = [
    "amount_to_card_avg",
    "tx_count_1h",
    "tx_count_24h",
    "tx_count_10m",
    "time_since_prev_tx",
    "is_first_tx",
    "hour_of_day",
    "day_of_week",
    "category_code",
    "dist_card_merchant_km",
]

FEATURE_METADATA_PATH = ARTIFACTS_DIR / "feature_metadata.json"


def haversine_km(
    lat1, lon1, lat2, lon2
) -> np.ndarray | float:
    """Great-circle distance in kilometers; inputs in degrees."""
    lat1 = np.asarray(lat1, dtype=float)
    lon1 = np.asarray(lon1, dtype=float)
    lat2 = np.asarray(lat2, dtype=float)
    lon2 = np.asarray(lon2, dtype=float)
    rad = np.pi / 180.0
    lat1r, lon1r = lat1 * rad, lon1 * rad
    lat2r, lon2r = lat2 * rad, lon2 * rad
    dlat = lat2r - lat1r
    dlon = lon2r - lon1r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_category_map(categories) -> dict:
    """Stable ordinal encoding: sorted categories -> 0..n-1, unknown bucket -> n."""
    cats = sorted(set(str(c) for c in categories))
    mapping = {c: i for i, c in enumerate(cats)}
    mapping[CATEGORY_UNKNOWN_CODE_TOKEN] = len(cats)
    return mapping


def save_feature_metadata(category_map: dict, dataset_version: str) -> Path:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "feature_columns": FEATURE_COLUMNS,
        "category_map": category_map,
        "unknown_category_code": category_map[CATEGORY_UNKNOWN_CODE_TOKEN],
        "first_tx_sentinel_seconds": FIRST_TX_SENTINEL_SECONDS,
        "cold_start_defaults": {
            "amount_to_card_avg": 1.0,
            "tx_count_1h": 0,
            "tx_count_24h": 0,
            "tx_count_10m": 0,
            "time_since_prev_tx": FIRST_TX_SENTINEL_SECONDS,
        },
        "dataset_version": dataset_version,
    }
    FEATURE_METADATA_PATH.write_text(json.dumps(payload, indent=2))
    return FEATURE_METADATA_PATH


def load_feature_metadata() -> dict:
    return json.loads(FEATURE_METADATA_PATH.read_text())


def _category_code(category_map: dict, category) -> int:
    return int(category_map.get(str(category), category_map[CATEGORY_UNKNOWN_CODE_TOKEN]))


def compute_batch_features(
    df: pd.DataFrame,
    category_map: dict | None = None,
) -> pd.DataFrame:
    """Return a timestamp-sorted copy of ``df`` with feature columns appended.

    ``df`` must carry the canonical ingestion columns (see ``ingestion.py``). The
    output is sorted ascending by ``trans_ts`` so downstream temporal splits are
    trivially correct.
    """
    required = {
        "trans_ts",
        "card_token",
        "amount",
        "category",
        "card_lat",
        "card_long",
        "merch_lat",
        "merch_long",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"feature input missing columns: {sorted(missing)}")

    out = df.sort_values("trans_ts", kind="mergesort").reset_index(drop=True).copy()

    if category_map is None:
        category_map = build_category_map(out["category"].unique())

    out["category_code"] = out["category"].map(
        lambda c: _category_code(category_map, c)
    )
    out["hour_of_day"] = out["trans_ts"].dt.hour.astype(int)
    out["day_of_week"] = out["trans_ts"].dt.day_of_week.astype(int)
    out["dist_card_merchant_km"] = haversine_km(
        out["card_lat"].to_numpy(),
        out["card_long"].to_numpy(),
        out["merch_lat"].to_numpy(),
        out["merch_long"].to_numpy(),
    )

    n = len(out)
    ratio = np.full(n, 1.0)
    c1 = np.zeros(n, dtype=np.int64)
    c24 = np.zeros(n, dtype=np.int64)
    c10 = np.zeros(n, dtype=np.int64)
    tsp = np.full(n, FIRST_TX_SENTINEL_SECONDS)
    first = np.ones(n, dtype=np.int8)

    ts_epoch = (
        (out["trans_ts"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)
    ).to_numpy(dtype=np.int64)
    amounts = out["amount"].to_numpy(dtype=float)

    starts = out.groupby("card_token", sort=False).indices
    # groupby(...).indices returns positional indices into `out`.
    for positions in starts.values():
        pos = np.asarray(positions, dtype=np.int64)
        # Rows are globally time-sorted, so each card's positions are in ts order.
        card_ts = ts_epoch[pos]
        card_amt = amounts[pos]

        # k[i] = number of same-card rows strictly earlier in time (ts < ts[i]).
        k = np.searchsorted(card_ts, card_ts, side="left")
        cumsum = np.concatenate((np.array([0.0]), np.cumsum(card_amt)))

        prior_n = k
        prior_mean = cumsum[k] / np.maximum(prior_n, 1)
        has_prior = prior_n > 0
        ratio[pos] = np.where(has_prior, card_amt / np.where(has_prior, prior_mean, 1.0), 1.0)

        for window, target in ((600, c10), (3600, c1), (86400, c24)):
            lo = np.searchsorted(card_ts, card_ts - window, side="right")
            target[pos] = k - lo

        prev_idx = np.maximum(k - 1, 0)
        prev_ts = np.where(has_prior, card_ts[prev_idx], 0)
        tsp[pos] = np.where(has_prior, card_ts - prev_ts, FIRST_TX_SENTINEL_SECONDS)
        first[pos] = (~has_prior).astype(np.int8)

    out["amount_to_card_avg"] = ratio
    out["tx_count_1h"] = c1
    out["tx_count_24h"] = c24
    out["tx_count_10m"] = c10
    out["time_since_prev_tx"] = tsp
    out["is_first_tx"] = first

    return out


def compute_online_features(
    tx: dict,
    prior_tx_df: pd.DataFrame,
    category_map: dict,
) -> dict:
    """Score-time features for one transaction.

    ``tx`` carries: trans_ts, amount, category, card_lat, card_long, merch_lat,
    merch_long, and optionally card_token. ``prior_tx_df`` holds the card's
    already-committed transactions with columns ``trans_ts`` and ``amount`` (any
    extra columns are ignored). If both ``tx['card_token']`` and a ``card_token``
    column are present, the frame is filtered to that card first; rows with
    ``trans_ts >= tx.trans_ts`` are then discarded defensively, so accidental
    future or foreign-card rows cannot leak in.
    """
    t = pd.Timestamp(tx["trans_ts"])
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    prior = prior_tx_df
    if "card_token" in prior.columns and tx.get("card_token") is not None:
        prior = prior[prior["card_token"] == tx["card_token"]]
    prior = prior[[c for c in ("trans_ts", "amount") if c in prior.columns]].copy()
    # Some drivers (e.g. SQLite tests) hand back naive datetimes for
    # timezone-aware columns; normalize everything to UTC before comparing.
    prior["trans_ts"] = pd.to_datetime(prior["trans_ts"], utc=True)
    prior = prior[prior["trans_ts"] < t]

    n = int(len(prior))
    if n:
        prior_mean = float(prior["amount"].mean())
        ratio = float(tx["amount"]) / prior_mean
        prev_ts = prior["trans_ts"].max()
        time_since_prev = float((t - prev_ts).total_seconds())
        first_flag = 0
    else:
        ratio = 1.0
        time_since_prev = FIRST_TX_SENTINEL_SECONDS
        first_flag = 1

    prior_ts = prior["trans_ts"]
    c10 = int(((prior_ts > t - pd.Timedelta(minutes=10)) & (prior_ts < t)).sum())
    c1 = int(((prior_ts > t - pd.Timedelta(hours=1)) & (prior_ts < t)).sum())
    c24 = int(((prior_ts > t - pd.Timedelta(hours=24)) & (prior_ts < t)).sum())

    return {
        "amount_to_card_avg": float(ratio),
        "tx_count_1h": c1,
        "tx_count_24h": c24,
        "tx_count_10m": c10,
        "time_since_prev_tx": float(time_since_prev),
        "is_first_tx": first_flag,
        "hour_of_day": int(t.hour),
        "day_of_week": int(t.day_of_week),
        "category_code": _category_code(category_map, tx.get("category")),
        "dist_card_merchant_km": float(
            haversine_km(
                tx["card_lat"], tx["card_long"], tx["merch_lat"], tx["merch_long"]
            )
        ),
        "_prior_tx_count": n,
        "_prior_avg_amount": float(prior["amount"].mean()) if n else None,
    }


def feature_vector(feature_row: dict) -> list:
    """Ordered numeric feature vector matching FEATURE_COLUMNS (model input order)."""
    return [feature_row[c] for c in FEATURE_COLUMNS]
