"""Raw Sparkov CSV ingestion: normalize schema, audit quality, clean, tokenize cards.

Canonical column contract produced by :func:`load_raw` / :func:`clean_transactions`:

```
trans_ts            tz-aware UTC timestamp ( pandas Timestamp )
trans_num           original transaction id string
card_token          sha256(cc_num)[:16] - stable, non-reversible card identifier
card_last4          last four digits of cc_num, for display masking only
amount              positive transaction amount ( float )
merchant            merchant name
category            merchant category
card_lat, card_long cardholder home coordinates
merch_lat, merch_long merchant coordinates
is_fraud            0/1 label
```

No raw card number survives ingestion.
"""

from __future__ import annotations

import hashlib

import pandas as pd

COLUMN_MAP = {
    "trans_date_trans_time": "trans_ts_raw",
    "cc_num": "cc_num",
    "merchant": "merchant",
    "category": "category",
    "amt": "amount",
    "lat": "card_lat",
    "long": "card_long",
    "merch_lat": "merch_lat",
    "merch_long": "merch_long",
    "trans_num": "trans_num",
    "is_fraud": "is_fraud",
}

REQUIRED_RAW = set(COLUMN_MAP)

CANONICAL_COLUMNS = [
    "trans_ts",
    "trans_num",
    "card_token",
    "card_last4",
    "amount",
    "merchant",
    "category",
    "card_lat",
    "card_long",
    "merch_lat",
    "merch_long",
    "is_fraud",
]


def _card_token(cc_num: object) -> str:
    return hashlib.sha256(str(cc_num).encode("utf-8")).hexdigest()[:16]


def audit_quality(df: pd.DataFrame) -> dict:
    """Return counts of quality issues in a renamed (post-load_raw) Sparkov frame."""
    issues = {
        "rows_total": int(len(df)),
        "null_critical": int(
            df[
                [
                    "trans_ts_raw",
                    "cc_num",
                    "trans_num",
                    "amount",
                    "category",
                    "card_lat",
                    "card_long",
                    "merch_lat",
                    "merch_long",
                    "is_fraud",
                ]
            ]
            .isna()
            .any(axis=1)
            .sum()
        ),
        "duplicate_trans_num": int(df["trans_num"].duplicated().sum())
        if "trans_num" in df
        else 0,
        "non_positive_amount": int((df["amount"] <= 0).sum())
        if "amount" in df
        else 0,
        "out_of_range_coords": int(
            (
                (df["card_lat"].abs() > 90)
                | (df["card_long"].abs() > 180)
                | (df["merch_lat"].abs() > 90)
                | (df["merch_long"].abs() > 180)
            ).sum()
        )
        if {"card_lat", "card_long", "merch_lat", "merch_long"}.issubset(df.columns)
        else 0,
        "fraud_rows": int(df["is_fraud"].sum())
        if "is_fraud" in df
        else 0,
    }
    issues["fraud_rate"] = (
        issues["fraud_rows"] / issues["rows_total"] if issues["rows_total"] else 0.0
    )
    return issues


def load_raw(path) -> pd.DataFrame:
    """Load the Sparkov CSV and rename to canonical analysis columns."""
    df = pd.read_csv(path)
    missing = REQUIRED_RAW - set(df.columns)
    if missing:
        raise ValueError(f"raw CSV missing expected columns: {sorted(missing)}")
    df = df[list(COLUMN_MAP)].rename(columns=COLUMN_MAP)
    return df


def clean_transactions(df: pd.DataFrame, keep_quality_log: bool = False):
    """Normalize types, drop unusable rows, dedupe, tokenize cards.

    Returns ``(clean_df, audit_dict)``. The audit dict merges pre-clean issue counts
    with how many rows each rule removed, so nothing disappears silently.
    """
    audit = audit_quality(df)

    df = df.copy()
    df["trans_ts"] = pd.to_datetime(df["trans_ts_raw"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    for col in ("card_lat", "card_long", "merch_lat", "merch_long"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce")

    critical = [
        "trans_ts",
        "cc_num",
        "trans_num",
        "amount",
        "category",
        "merchant",
        "card_lat",
        "card_long",
        "merch_lat",
        "merch_long",
        "is_fraud",
    ]
    keep = df[critical].notna().all(axis=1)
    audit["dropped_null_or_unparseable"] = int((~keep).sum())
    df = df[keep]

    # Cardholder home coordinates are constant per card in Sparkov; a row whose home
    # coords are degenerate (0,0) would distort distances. Treat only true nulls as
    # fatal (handled above); keep Sparkov's own coordinate values as-is otherwise.
    good_amount = df["amount"] > 0
    audit["dropped_non_positive_amount"] = int((~good_amount).sum())
    df = df[good_amount]

    df = df.sort_values("trans_ts", kind="mergesort")
    dupe = df["trans_num"].duplicated()
    audit["dropped_duplicate_trans_num"] = int(dupe.sum())
    df = df[~dupe]

    bad_coord = (
        (df["card_lat"].abs() > 90)
        | (df["card_long"].abs() > 180)
        | (df["merch_lat"].abs() > 90)
        | (df["merch_long"].abs() > 180)
    )
    audit["dropped_out_of_range_coords"] = int(bad_coord.sum())
    df = df[~bad_coord]

    df["trans_ts"] = df["trans_ts"].dt.tz_localize("UTC")
    df["card_token"] = df["cc_num"].map(_card_token)
    df["card_last4"] = df["cc_num"].astype(str).str[-4:]
    df["is_fraud"] = df["is_fraud"].astype(int)

    clean = df[CANONICAL_COLUMNS].reset_index(drop=True)
    audit["rows_after_clean"] = int(len(clean))
    audit["fraud_rows_after_clean"] = int(clean["is_fraud"].sum())
    audit["fraud_rate_after_clean"] = (
        audit["fraud_rows_after_clean"] / audit["rows_after_clean"]
        if audit["rows_after_clean"]
        else 0.0
    )
    if keep_quality_log:
        audit["columns_kept"] = CANONICAL_COLUMNS
    return clean, audit
