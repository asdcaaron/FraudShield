"""Fast single-row Random Forest inference.

sklearn's ``predict_proba`` carries a large fixed per-call cost on this stack
(~50 ms regardless of forest size), which would blow the <50 ms real-time
scoring gate even though traversing the same trees costs microseconds. This
module flattens each fitted ``DecisionTreeClassifier`` into plain numpy arrays
once (``to_fast``) and traverses them directly (``fast_predict_proba_fraud``),
returning the same class-1 probability sklearn would, without per-call
validation overhead. ``tests/test_fast_rf.py`` pins numerical parity against
sklearn's own ``predict_proba``.
"""

from __future__ import annotations

import numpy as np

_TREE_SENTINELS = (-1, -2)  # sklearn marks leaves with a negative child id


def _flatten_tree(estimator) -> dict:
    t = estimator.tree_
    counts = np.asarray(t.value[:, 0, :], dtype=float)  # (nodes, classes)
    return {
        "left": np.asarray(t.children_left, dtype=np.int64),
        "right": np.asarray(t.children_right, dtype=np.int64),
        "feature": np.asarray(t.feature, dtype=np.int64),
        "threshold": np.asarray(t.threshold, dtype=float),
        "counts": counts,
    }


def to_fast(model) -> dict:
    """Flatten a fitted RandomForestClassifier for direct traversal."""
    classes = np.asarray(model.classes_)
    target = int(np.flatnonzero(classes == 1)[0])
    return {
        "trees": [_flatten_tree(est) for est in model.estimators_],
        "target": target,
        "n_features": int(model.n_features_in_),
    }


def fast_predict_proba_fraud(fast: dict, row) -> float:
    """Mean class-1 probability across trees for one feature vector."""
    probs = 0.0
    target = fast["target"]
    for tree in fast["trees"]:
        node = 0
        left, right = tree["left"], tree["right"]
        feature, threshold = tree["feature"], tree["threshold"]
        # An internal node always has two distinct children; leaves carry the
        # same negative sentinel on both sides (its exact value differs across
        # sklearn versions).
        while left[node] != right[node]:
            f = feature[node]
            node = left[node] if row[f] <= threshold[node] else right[node]
        counts = tree["counts"][node]
        total = counts.sum()
        probs += counts[target] / total if total > 0 else 0.0
    return probs / len(fast["trees"])
