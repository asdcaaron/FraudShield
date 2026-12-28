"""Hybrid 0-100 risk scoring: model probability + rule override + reason codes.

``score_transaction`` is the single entry point the Phase 3 FastAPI service
calls. It consumes the scoring bundle produced by ``scripts/train_model.py``
(flattened fast forest, category map, thresholds, versions) and the card's
strictly-prior history, and returns everything the API must persist: score,
level, reason codes, model version, and per-transaction features. The model
input is exactly the online feature vector; the Isolation Forest in the bundle
is an offline anomaly companion (Sparkov-era sklearn single-call overhead makes
per-request iso scoring a latency hazard, and it did not earn its keep as a
model input during CV).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .fast_rf import fast_predict_proba_fraud
from .features import (
    FEATURE_COLUMNS,
    compute_online_features,
    feature_vector,
    haversine_km,
)
from .rules import RULES_CONFIG, _prev_merchant, evaluate_rules, indicator_reasons

SCORE_MEDIUM = 40
SCORE_HIGH = 70
MODEL_INPUT_COLUMNS = FEATURE_COLUMNS


def clamp_score(value: float) -> int:
    return int(max(0, min(100, round(value))))


def fuse_score(p_fraud: float, triggered_rules: list[str]) -> int:
    """0-100 hybrid score: model probability, floored at High when rules fire."""
    raw = clamp_score(p_fraud * 100.0)
    if triggered_rules:
        raw = max(raw, SCORE_HIGH)
    return raw


def score_level(score: int) -> str:
    if score >= SCORE_HIGH:
        return "High"
    if score >= SCORE_MEDIUM:
        return "Medium"
    return "Low"


def predict_fraud_probability(bundle: dict, input_vec: list) -> float:
    fast = bundle.get("fast_model")
    if fast is not None:
        return float(fast_predict_proba_fraud(fast, input_vec))
    return float(bundle["model"].predict_proba([input_vec])[0][1])


def score_transaction(tx: dict, prior_tx_df: pd.DataFrame, bundle: dict) -> dict:
    """Score one transaction end-to-end.

    ``tx`` mirrors the ingestion schema plus card_token; ``prior_tx_df`` is the
    card's committed history (trans_ts, amount, optionally merch coords).
    """
    started = time.perf_counter()

    feature_row = compute_online_features(tx, prior_tx_df, bundle["category_map"])
    input_vec = feature_vector(feature_row)
    p_fraud = predict_fraud_probability(bundle, input_vec)

    triggered = evaluate_rules(tx, feature_row, prior_tx_df)
    score = fuse_score(p_fraud, triggered)
    reasons = triggered + [
        r for r in indicator_reasons(feature_row, tx) if r not in triggered
    ]

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "score": score,
        "level": score_level(score),
        "alert_created": score >= SCORE_HIGH,
        "reasons": reasons,
        "model_version": bundle["model_version"],
        "model_probability": p_fraud,
        "features": {k: feature_row[k] for k in FEATURE_COLUMNS},
        "prior_tx_count": feature_row["_prior_tx_count"],
        "scoring_latency_ms": round(elapsed_ms, 3),
    }


def batch_score(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Score a feature-enriched evaluation frame with the hybrid policy.

    ``df`` carries FEATURE_COLUMNS plus amount/trans_ts/merch coords, and
    optionally causally-shifted prev_merch_* / prev_trans_ts columns for the
    travel rule. Probabilities are computed in one batched sklearn call (fast);
    rules and reason codes are evaluated per row.
    """
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    probs = bundle["model"].predict_proba(X)[:, 1]

    iso = bundle.get("iso_model")
    iso_scores = (
        iso.decision_function(X) if iso is not None else np.zeros(len(df))
    )

    scores = np.empty(len(df), dtype=np.int64)
    reasons_lists: list[list[str]] = []
    velocity_max = RULES_CONFIG["velocity"]["max_tx_in_10m"]
    spike = RULES_CONFIG["amount_spike"]
    travel_cfg = RULES_CONFIG["impossible_travel"]
    travel_enabled = bool(travel_cfg.get("enabled", True))

    df_reset = df.reset_index(drop=True)
    for i, row in df_reset.iterrows():
        triggered: list[str] = []
        in_window = int(row["tx_count_10m"]) + 1
        if in_window > velocity_max:
            triggered.append(
                f"RULE: {in_window} transactions on card within 10 minutes "
                f"(limit {velocity_max})"
            )
        ratio = float(row["amount_to_card_avg"])
        amount = float(row["amount"]) if "amount" in row.index else None
        if (
            amount is not None
            and ratio >= spike["ratio_multiple"]
            and amount >= spike["min_amount"]
        ):
            triggered.append(
                f"RULE: Amount is {ratio:.1f}x the card's historical average "
                f"(>= {spike['ratio_multiple']:.0f}x and >= ${spike['min_amount']:.0f})"
            )
        prev_lat = prev_long = prev_ts = None
        if all(
            c in row.index
            for c in ("prev_merch_lat", "prev_merch_long", "prev_trans_ts")
        ) and pd.notna(row.get("prev_merch_lat")):
            prev_lat, prev_long, prev_ts = (
                row["prev_merch_lat"], row["prev_merch_long"], row["prev_trans_ts"],
            )
        if prev_lat is not None and travel_enabled and pd.notna(row.get("merch_lat")):
            gap_hours = (row["trans_ts"] - prev_ts).total_seconds() / 3600.0
            if 0 < gap_hours <= travel_cfg["max_gap_hours"]:
                dist = float(
                    haversine_km(prev_lat, prev_long, row["merch_lat"], row["merch_long"])
                )
                speed = dist / gap_hours if gap_hours > 0 else 0.0
                if speed > travel_cfg["max_speed_kmh"]:
                    triggered.append(
                        f"RULE: Impossible travel - {speed:.0f} km/h implied by "
                        f"consecutive merchant locations {dist:.0f} km apart "
                        f"{gap_hours * 60:.0f} minutes apart"
                    )
        raw = clamp_score(probs[i] * 100.0)
        scores[i] = max(raw, SCORE_HIGH) if triggered else raw
        feature_row = {c: row[c] for c in FEATURE_COLUMNS}
        reasons_lists.append(
            triggered
            + [
                r
                for r in indicator_reasons(feature_row, {"amount": amount or 0.0})
                if r not in triggered
            ]
        )

    return df_reset.assign(
        model_probability=probs,
        iso_anomaly=iso_scores,
        risk_score=scores,
        risk_level=pd.Series(scores).map(score_level),
        reasons=reasons_lists,
    )
