"""Hybrid scoring tests: fusion, levels, end-to-end score_transaction with stubs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraudshield.features import FEATURE_COLUMNS
from fraudshield.rules import RULES_CONFIG
from fraudshield.scoring import (
    MODEL_INPUT_COLUMNS,
    SCORE_HIGH,
    SCORE_MEDIUM,
    clamp_score,
    fuse_score,
    score_level,
    score_transaction,
)

CATS = {"grocery_pos": 0, "shopping_net": 1, "__unknown__": 2}


class StubModel:
    """p_fraud rises with the amount ratio feature so tests can steer outcomes."""

    def predict_proba(self, rows):
        out = []
        for row in rows:
            ratio = row[0]  # FEATURE_COLUMNS[0] == amount_to_card_avg
            p = min(0.99, 0.05 + 0.1 * max(0.0, ratio))
            out.append([1 - p, p])
        return np.array(out)


def bundle():
    return {
        "model": StubModel(),
        "category_map": CATS,
        "thresholds": {"medium": SCORE_MEDIUM, "high": SCORE_HIGH, "model_probability": 0.5},
        "model_version": "stub-v0",
    }


def test_clamp_and_levels():
    assert clamp_score(-3) == 0 and clamp_score(101) == 100 and clamp_score(84.6) == 85
    assert score_level(0) == "Low" and score_level(39) == "Low"
    assert score_level(40) == "Medium" and score_level(69) == "Medium"
    assert score_level(70) == "High" and score_level(100) == "High"


def test_fusion_rule_override():
    assert fuse_score(0.21, []) == 21
    assert fuse_score(0.21, ["RULE: x"]) == SCORE_HIGH
    assert fuse_score(0.95, ["RULE: x"]) == 95
    assert fuse_score(1.7, []) == 100


def test_score_transaction_cold_start_low_risk():
    tx = {
        "trans_ts": pd.Timestamp("2021-01-01 12:00:00", tz="UTC"),
        "card_token": "B",
        "amount": 25.0,
        "category": "grocery_pos",
        "card_lat": 35.0,
        "card_long": -80.0,
        "merch_lat": 35.2,
        "merch_long": -80.2,
    }
    result = score_transaction(tx, pd.DataFrame(columns=["trans_ts", "amount"]), bundle())
    assert result["model_version"] == "stub-v0"
    assert result["features"]["is_first_tx"] == 1
    assert result["level"] == "Low"
    assert result["alert_created"] is False
    assert result["scoring_latency_ms"] >= 0
    assert MODEL_INPUT_COLUMNS == FEATURE_COLUMNS
    assert MODEL_INPUT_COLUMNS[0] == "amount_to_card_avg"


def test_score_transaction_rule_forces_alert():
    limit = RULES_CONFIG["velocity"]["max_tx_in_10m"]
    t = pd.Timestamp("2021-01-01 12:00:00", tz="UTC")
    rows = [
        (t - pd.Timedelta(minutes=i), 10.0 + i, 35.1, -80.1)
        for i in range(limit, 0, -1)
    ]
    prior = pd.DataFrame(
        rows, columns=["trans_ts", "amount", "merch_lat", "merch_long"]
    )
    tx = {
        "trans_ts": t,
        "card_token": "A",
        "amount": 12.0,
        "category": "grocery_pos",
        "card_lat": 35.0,
        "card_long": -80.0,
        "merch_lat": 35.3,
        "merch_long": -80.3,
    }
    result = score_transaction(tx, prior, bundle())
    assert result["score"] >= SCORE_HIGH
    assert result["alert_created"] is True
    assert any("transactions on card within 10 minutes" in r for r in result["reasons"])
    # Prior history was genuinely used: ratio is current amount / prior mean
    # (prior amounts are 11..15, mean 13.0).
    assert abs(result["features"]["amount_to_card_avg"] - 12.0 / 13.0) < 1e-9
    assert result["prior_tx_count"] == limit
