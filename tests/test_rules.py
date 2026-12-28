"""Deterministic rules layer tests: velocity, amount spike, impossible travel."""

from __future__ import annotations

import pandas as pd

from fraudshield.rules import RULES_CONFIG, evaluate_rules, indicator_reasons


def prior_frame(rows):
    return pd.DataFrame(
        rows,
        columns=["trans_ts", "amount", "merch_lat", "merch_long"],
    )


def tx_at(minutes: float, amount: float, merch=(35.5, -80.5)):
    return {
        "trans_ts": pd.Timestamp("2021-01-01 00:00:00", tz="UTC") + pd.Timedelta(minutes=minutes),
        "amount": amount,
        "category": "shopping_net",
        "card_lat": 35.0,
        "card_long": -80.0,
        "merch_lat": merch[0],
        "merch_long": merch[1],
        "card_token": "A",
    }


def feature_row(**overrides):
    base = {
        "amount_to_card_avg": 1.0,
        "tx_count_10m": 0,
        "tx_count_1h": 0,
        "tx_count_24h": 0,
        "time_since_prev_tx": 1e9,
        "is_first_tx": 1,
        "hour_of_day": 12,
        "day_of_week": 2,
        "category_code": 0,
        "dist_card_merchant_km": 55.0,
    }
    base.update(overrides)
    return base


def test_no_rules_on_quiet_transaction():
    prior = prior_frame(
        [(pd.Timestamp("2020-12-01", tz="UTC"), 40.0, 35.1, -80.1)]
    )
    triggered = evaluate_rules(tx_at(0, 30.0), feature_row(amount_to_card_avg=0.8), prior)
    assert triggered == []


def test_velocity_burst_rule():
    limit = RULES_CONFIG["velocity"]["max_tx_in_10m"]
    row = feature_row(tx_count_10m=limit)  # limit prior tx + current = limit + 1
    triggered = evaluate_rules(tx_at(0, 30.0), row, pd.DataFrame(columns=["trans_ts"]))
    assert len(triggered) == 1
    assert "transactions on card within 10 minutes" in triggered[0]
    # Exactly at the limit (prior = limit - 1) must NOT fire.
    assert evaluate_rules(tx_at(0, 30.0), feature_row(tx_count_10m=limit - 1), None) == []


def test_amount_spike_rule_respects_floor_and_ratio():
    cfg = RULES_CONFIG["amount_spike"]
    # Ratio met, amount below floor -> no fire.
    row = feature_row(amount_to_card_avg=cfg["ratio_multiple"] + 1)
    assert evaluate_rules(tx_at(0, cfg["min_amount"] - 1), row, None) == []
    # Ratio met and amount above floor -> fires with a multiple in the text.
    triggered = evaluate_rules(tx_at(0, cfg["min_amount"] + 10), row, None)
    assert len(triggered) == 1
    assert "x the card's historical average" in triggered[0]
    # Amount huge but ratio neutral -> no fire.
    assert evaluate_rules(tx_at(0, 900.0), feature_row(amount_to_card_avg=1.2), None) == []


def test_impossible_travel_rule():
    cfg = RULES_CONFIG["impossible_travel"]
    was_enabled = cfg.get("enabled", True)
    cfg["enabled"] = True  # exercise the logic even though scoring keeps it off
    try:
        t0 = pd.Timestamp("2021-01-01 00:00:00", tz="UTC")
        prior = prior_frame(
            [(t0 - pd.Timedelta(minutes=10), 50.0, 35.0, -80.0)]
        )
        far_tx = tx_at(0, 60.0, merch=(45.0, -70.0))
        triggered = evaluate_rules(far_tx, feature_row(), prior)
        assert len(triggered) == 1
        assert "Impossible travel" in triggered[0]
        # Same distance but many hours apart -> plausible speed, no rule.
        slow_prior = prior_frame(
            [(t0 - pd.Timedelta(hours=5), 50.0, 35.0, -80.0)]
        )
        assert evaluate_rules(far_tx, feature_row(), slow_prior) == []
        # Close merchants -> no rule even minutes apart.
        near_prior = prior_frame(
            [(t0 - pd.Timedelta(minutes=5), 50.0, 35.05, -80.05)]
        )
        assert evaluate_rules(tx_at(0, 60.0), feature_row(), near_prior) == []
    finally:
        cfg["enabled"] = was_enabled


def test_impossible_travel_disabled_by_default_for_scoring():
    t0 = pd.Timestamp("2021-01-01 00:00:00", tz="UTC")
    prior = prior_frame([(t0 - pd.Timedelta(minutes=1), 50.0, 35.0, -80.0)])
    far_tx = tx_at(0, 60.0, merch=(45.0, -70.0))
    assert not RULES_CONFIG["impossible_travel"].get("enabled", True)
    assert evaluate_rules(far_tx, feature_row(), prior) == []


def test_indicator_reasons():
    row = feature_row(
        amount_to_card_avg=4.8,
        tx_count_1h=4,
        time_since_prev_tx=45.0,
        dist_card_merchant_km=620.0,
        hour_of_day=23,
    )
    reasons = indicator_reasons(row, {"amount": 300.0})
    assert any("4.8x card historical average" in r for r in reasons)
    assert any("4 card transactions in the last hour" in r for r in reasons)
    assert any("since the card's previous transaction" in r for r in reasons)
    assert any("Distance from cardholder home: 620 km" in r for r in reasons)
    assert any("Off-hours" in r for r in reasons)
    assert indicator_reasons(feature_row(is_first_tx=1), {"amount": 10.0})[-1] == (
        "First-ever transaction for this card (cold start)"
    )
