"""Phase 1 exit gate: zero-leakage proof, cold-start defaults, batch/online parity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraudshield.features import (
    FEATURE_COLUMNS,
    FIRST_TX_SENTINEL_SECONDS,
    build_category_map,
    compute_batch_features,
    compute_online_features,
    feature_vector,
    haversine_km,
)

CATS = {"grocery_pos": 0, "shopping_net": 1, "__unknown__": 2}


def base_frame() -> pd.DataFrame:
    ts = pd.Timestamp("2021-01-01 00:00:00", tz="UTC")
    rows = [
        # card A history: escalating amounts, tight clustering later on
        ("A", ts, 10.0, "grocery_pos", 0),
        ("A", ts + pd.Timedelta(minutes=30), 20.0, "grocery_pos", 0),
        ("A", ts + pd.Timedelta(hours=2), 500.0, "shopping_net", 1),
        ("A", ts + pd.Timedelta(hours=2, minutes=5), 12.0, "grocery_pos", 0),
        # card B: single cold-start transaction
        ("B", ts + pd.Timedelta(hours=1), 75.0, "shopping_net", 0),
        # card C: duplicate timestamp with card's own earlier same-ts row
        ("C", ts + pd.Timedelta(days=1), 40.0, "grocery_pos", 0),
        ("C", ts + pd.Timedelta(days=1), 41.0, "grocery_pos", 0),
        ("C", ts + pd.Timedelta(days=1, hours=3), 42.0, "grocery_pos", 0),
    ]
    df = pd.DataFrame(rows, columns=["card_token", "trans_ts", "amount", "category", "is_fraud"])
    rng = np.random.default_rng(7)
    df["card_lat"] = 35.0
    df["card_long"] = -80.0
    df["merch_lat"] = 35.0 + rng.uniform(-0.5, 0.5, len(df))
    df["merch_long"] = -80.0 + rng.uniform(-0.5, 0.5, len(df))
    return df


def test_haversine_sanity():
    assert float(haversine_km(35.0, -80.0, 35.0, -80.0)) == 0.0
    # One degree of latitude is ~111 km.
    d = float(haversine_km(35.0, -80.0, 36.0, -80.0))
    assert 110.0 < d < 112.0
    # ~2/3 of a longitude degree at this latitude ~ 60 km.
    d2 = float(haversine_km(35.0, -80.0, 35.0, -79.33))
    assert 55.0 < d2 < 65.0


def test_cold_start_defaults():
    out = compute_batch_features(base_frame(), category_map=CATS)
    b = out[(out["card_token"] == "B")].iloc[0]
    assert b["amount_to_card_avg"] == 1.0
    assert b["tx_count_1h"] == 0
    assert b["tx_count_24h"] == 0
    assert b["time_since_prev_tx"] == FIRST_TX_SENTINEL_SECONDS
    assert b["is_first_tx"] == 1

    online = compute_online_features(
        {
            "trans_ts": pd.Timestamp("2021-01-01 01:00:00", tz="UTC"),
            "amount": 75.0,
            "category": "shopping_net",
            "card_lat": 35.0,
            "card_long": -80.0,
            "merch_lat": 35.2,
            "merch_long": -79.8,
        },
        pd.DataFrame(columns=["trans_ts", "amount"]),
        CATS,
    )
    assert online["amount_to_card_avg"] == 1.0
    assert online["tx_count_1h"] == 0 and online["tx_count_24h"] == 0
    assert online["time_since_prev_tx"] == FIRST_TX_SENTINEL_SECONDS
    assert online["is_first_tx"] == 1
    assert online["category_code"] == CATS["shopping_net"]


def test_window_counts_and_ratio():
    out = compute_batch_features(base_frame(), category_map=CATS)
    a = out[out["card_token"] == "A"].sort_values("trans_ts").reset_index(drop=True)
    # Row 0: cold start.
    assert a.loc[0, "is_first_tx"] == 1
    # Row 1: prior avg = 10 -> ratio 2.0; 1 tx inside trailing 1h window.
    assert abs(a.loc[1, "amount_to_card_avg"] - 2.0) < 1e-9
    assert a.loc[1, "tx_count_1h"] == 1
    assert a.loc[1, "tx_count_24h"] == 1
    assert abs(a.loc[1, "time_since_prev_tx"] - 1800.0) < 1e-6
    # Row 2: prior avg = (10+20)/2 = 15 -> ratio 500/15.
    assert abs(a.loc[2, "amount_to_card_avg"] - (500.0 / 15.0)) < 1e-9
    assert a.loc[2, "tx_count_1h"] == 0  # 2h since last tx
    assert a.loc[2, "tx_count_24h"] == 2
    # Row 3: 5 minutes after row 2 -> 1h window contains row 2 only? It contains
    # rows within (t-60m, t): rows 1 (2h5m ago, no) and 2 (5m ago, yes).
    assert a.loc[3, "tx_count_1h"] == 1
    assert a.loc[3, "tx_count_24h"] == 3
    assert a.loc[1, "tx_count_10m"] == 0  # prior tx is 30 minutes old
    assert a.loc[2, "tx_count_10m"] == 0  # 2h since the previous tx
    assert a.loc[3, "tx_count_10m"] == 1  # row 2 happened 5 minutes earlier


def test_same_timestamp_rows_are_not_prior_history():
    out = compute_batch_features(base_frame(), category_map=CATS)
    c = out[out["card_token"] == "C"].sort_values("trans_ts").reset_index(drop=True)
    # Both day-1 rows share a timestamp: neither may count the other as prior.
    assert c.loc[0, "is_first_tx"] == 1 and c.loc[1, "is_first_tx"] == 1
    assert c.loc[0, "tx_count_24h"] == 0 and c.loc[1, "tx_count_24h"] == 0
    assert c.loc[0, "amount_to_card_avg"] == 1.0 and c.loc[1, "amount_to_card_avg"] == 1.0
    # The row three hours later legitimately counts both same-ts rows as strictly
    # prior history (their timestamps are strictly less than its own).
    assert c.loc[2, "is_first_tx"] == 0
    assert abs(c.loc[2, "amount_to_card_avg"] - (42.0 / ((40.0 + 41.0) / 2.0))) < 1e-9
    assert c.loc[2, "tx_count_24h"] == 2
    assert c.loc[2, "tx_count_10m"] == 0  # same-ts rows are 3 hours old
    assert abs(c.loc[2, "time_since_prev_tx"] - 3 * 3600.0) < 1e-6


def test_future_rows_never_change_earlier_features():
    """The Phase 1 exit gate: append/alter future rows, earlier feature vectors hold."""
    df = base_frame()
    out1 = compute_batch_features(df, category_map=CATS)
    key_cols = ["card_token", "trans_ts", "amount"]
    before = (
        out1.set_index(key_cols)[FEATURE_COLUMNS].astype(float).sort_index()
    )

    # Mutations: append future transactions (same cards + a brand-new card) and
    # corrupt some future amounts/categories.
    future = pd.concat(
        [
            df,
            pd.DataFrame(
                {
                    "card_token": ["A", "B", "Z"],
                    "trans_ts": [
                        pd.Timestamp("2021-06-01 00:00:00", tz="UTC"),
                        pd.Timestamp("2021-06-02 00:00:00", tz="UTC"),
                        pd.Timestamp("2021-06-03 00:00:00", tz="UTC"),
                    ],
                    "amount": [9999.0, 1234.0, 5.0],
                    "category": ["shopping_net", "shopping_net", "grocery_pos"],
                    "is_fraud": [1, 0, 1],
                    "card_lat": 35.0,
                    "card_long": -80.0,
                    "merch_lat": [35.9, 36.5, 34.5],
                    "merch_long": [-79.1, -79.0, -80.9],
                }
            ),
        ],
        ignore_index=True,
    )
    out2 = compute_batch_features(future, category_map=CATS)
    after = (
        out2.set_index(key_cols)[FEATURE_COLUMNS].astype(float).sort_index()
    )

    # Original rows are exactly the intersection of both keyed frames.
    common = before.index.intersection(after.index)
    assert len(common) == len(before)
    merged = before.loc[common].merge(
        after.loc[common], left_index=True, right_index=True, suffixes=("_b", "_a")
    )
    for col in FEATURE_COLUMNS:
        delta = (merged[f"{col}_b"] - merged[f"{col}_a"]).abs().max()
        assert float(delta) < 1e-9, f"future data changed {col} (max delta {delta})"


def test_batch_online_parity():
    df = base_frame()
    cat_map = CATS
    out = compute_batch_features(df, category_map=cat_map)
    for _, row in out.iterrows():
        prior = df[
            (df["card_token"] == row["card_token"]) & (df["trans_ts"] < row["trans_ts"])
        ][["trans_ts", "amount"]]
        online = compute_online_features(
            {
                "trans_ts": row["trans_ts"],
                "amount": row["amount"],
                "category": row["category"],
                "card_lat": row["card_lat"],
                "card_long": row["card_long"],
                "merch_lat": row["merch_lat"],
                "merch_long": row["merch_long"],
            },
            prior,
            cat_map,
        )
        batch_vec = feature_vector({c: row[c] for c in FEATURE_COLUMNS})
        online_vec = feature_vector(online)
        for name, b, o in zip(FEATURE_COLUMNS, batch_vec, online_vec):
            assert abs(float(b) - float(o)) < 1e-9, (
                f"batch/online mismatch for {name}: {b} vs {o} "
                f"(card {row['card_token']} at {row['trans_ts']})"
            )


def test_online_discards_future_rows_defensively():
    df = base_frame()
    ts = pd.Timestamp("2021-01-01 01:00:00", tz="UTC")
    # Feed a prior frame polluted with same-time and future rows.
    polluted = df.copy()
    online = compute_online_features(
        {
            "trans_ts": ts,
            "card_token": "B",
            "amount": 75.0,
            "category": "shopping_net",
            "card_lat": 35.0,
            "card_long": -80.0,
            "merch_lat": 35.2,
            "merch_long": -79.8,
        },
        polluted,
        CATS,
    )
    # Card B has no strictly-prior rows regardless of the pollution.
    assert online["_prior_tx_count"] == 0
    assert online["amount_to_card_avg"] == 1.0


def test_unknown_category_maps_to_unknown_bucket():
    df = base_frame()
    df.loc[0, "category"] = "totally_new_category"
    out = compute_batch_features(df, category_map=CATS)
    assert int(out.loc[0, "category_code"]) == CATS["__unknown__"]


def test_feature_order_is_stable():
    assert FEATURE_COLUMNS[0] == "amount_to_card_avg"
    assert feature_vector({c: i for i, c in enumerate(FEATURE_COLUMNS)}) == list(
        range(len(FEATURE_COLUMNS))
    )
