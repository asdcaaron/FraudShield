"""Ingestion contract tests on a tiny in-memory Sparkov-shaped frame."""

from __future__ import annotations

import io

import pandas as pd

from fraudshield.features import build_category_map
from fraudshield.ingestion import clean_transactions, load_raw

RAW_CSV = """,trans_date_trans_time,cc_num,merchant,category,amt,first,last,gender,street,city,state,zip,lat,long,city_pop,job,dob,trans_num,unix_time,merch_lat,merch_long,is_fraud
0,2021-01-01 10:00:00,4142869933867244,fraud_TestShop,grocery_pos,12.34,Ann,Lee,F,1 Main St,Town,ST,12345,35.1,-80.2,10000,Job,1980-01-01,abc111,1609500000,35.3,-80.4,0
1,2021-01-01 11:00:00,4142869933867244,fraud_TestShop,shopping_net,432.10,Ann,Lee,F,1 Main St,Town,ST,12345,35.1,-80.2,10000,Job,1980-01-01,abc222,1609503600,35.9,-80.9,1
2,2021-01-01 11:30:00,4042869933867344,fraud_Other,shopping_net,7.77,Bob,Ray,M,2 Oak St,City,ST,67890,36.5,-81.1,20000,Job2,1975-05-05,abc333,1609505400,36.6,-81.2,0
3,2021-01-01 12:00:00,4142869933867244,fraud_TestShop,shopping_net,-5.0,Ann,Lee,F,1 Main St,Town,ST,12345,35.1,-80.2,10000,Job,1980-01-01,abc222,1609507200,35.9,-80.9,1
4,2021-01-01 12:30:00,4142869933867244,fraud_TestShop,shopping_net,88.8,Ann,Lee,F,1 Main St,Town,ST,12345,35.1,-80.2,10000,Job,1980-01-01,abc444,1609509000,35.9,-80.9,0
"""


def _load():
    return load_raw(io.StringIO(RAW_CSV))


def test_load_raw_maps_columns():
    df = _load()
    assert set(df.columns) >= {"trans_ts_raw", "cc_num", "amount", "card_lat", "merch_long"}
    assert len(df) == 5


def test_clean_contract():
    df = _load()
    clean, audit = clean_transactions(df)
    canonical = {
        "trans_ts", "trans_num", "card_token", "card_last4", "amount",
        "merchant", "category", "card_lat", "card_long", "merch_lat",
        "merch_long", "is_fraud",
    }
    assert set(clean.columns) == canonical
    # The negative-amount row is removed first; it was also the duplicate
    # trans_num row, so dedupe afterwards finds nothing further to drop.
    assert len(clean) == 4
    assert audit["dropped_non_positive_amount"] == 1
    assert audit["dropped_duplicate_trans_num"] == 0
    assert audit["rows_after_clean"] == 4
    # Timestamps are tz-aware UTC and sorted ascending.
    assert clean["trans_ts"].dt.tz is not None
    assert clean["trans_ts"].is_monotonic_increasing
    # Card identifiers are tokenized, reversible-free, last4 kept for masking.
    assert "cc_num" not in clean.columns
    assert (clean["card_token"].str.len() == 16).all()
    assert clean["card_last4"].isin(["7244", "7344"]).all()
    assert set(clean["is_fraud"].unique()) <= {0, 1}


def test_category_map_unknown_bucket():
    mapping = build_category_map(["shopping_net", "grocery_pos"])
    assert mapping["__unknown__"] == max(mapping.values())
    assert mapping["__unknown__"] not in {
        mapping["shopping_net"], mapping["grocery_pos"]
    }
