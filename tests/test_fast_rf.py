"""Fast forest scorer must reproduce sklearn's predict_proba exactly."""

from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from fraudshield.fast_rf import fast_predict_proba_fraud, to_fast


def _toy_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4))
    y = (X[:, 0] + 2 * X[:, 2] > 0).astype(int)
    return X, y


def test_fast_matches_sklearn_probabilities():
    X, y = _toy_data()
    model = RandomForestClassifier(
        n_estimators=50, random_state=1, class_weight="balanced_subsample"
    ).fit(X, y)
    fast = to_fast(model)
    for row in X[:100]:
        expected = float(model.predict_proba([row])[0][1])
        got = fast_predict_proba_fraud(fast, row)
        assert abs(expected - got) < 1e-9


def test_fast_is_quick():
    X, y = _toy_data()
    model = RandomForestClassifier(
        n_estimators=100, random_state=1, class_weight="balanced_subsample"
    ).fit(X, y)
    fast = to_fast(model)
    t0 = time.perf_counter()
    for row in X:
        fast_predict_proba_fraud(fast, row)
    per_call_ms = (time.perf_counter() - t0) / len(X) * 1000.0
    assert per_call_ms < 10.0
