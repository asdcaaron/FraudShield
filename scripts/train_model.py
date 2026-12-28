"""Phase 2 training: Random Forest scoring bundle (+ offline Isolation Forest).

Run from the project root (after prepare_data.py):
    python scripts/train_model.py

Outputs
    artifacts/scoring_bundle.joblib   model, fast-model, iso companion, maps,
                                      thresholds, versions
    artifacts/training_metrics.json   CV table, val metrics, latency, calibration
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import IsolationForest, RandomForestClassifier  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402

from fraudshield.config import (  # noqa: E402
    ARTIFACTS_DIR,
    DATASET_VERSION_TAG,
    TRAIN_PARQUET,
    VAL_PARQUET,
)
from fraudshield.fast_rf import fast_predict_proba_fraud, to_fast  # noqa: E402
from fraudshield.features import FEATURE_COLUMNS, load_feature_metadata  # noqa: E402
from fraudshield.scoring import MODEL_INPUT_COLUMNS, SCORE_HIGH, SCORE_MEDIUM  # noqa: E402

MODEL_VERSION = "rf-v1.0.0"
CV_N_ESTIMATORS = 200
FINAL_N_ESTIMATORS = 300
PARAM_GRID = [
    {"max_depth": None, "min_samples_leaf": 2},
    {"max_depth": 16, "min_samples_leaf": 2},
    {"max_depth": 24, "min_samples_leaf": 5},
]
CV_SUBSAMPLE_ROWS = 200_000
RANDOM_STATE = 42
LATENCY_GATE_MS = 45.0


def _frame_matrix(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df["is_fraud"].to_numpy(dtype=int)
    return X, y


def _best_f1_threshold(y_true: np.ndarray, probs: np.ndarray):
    best = (0.5, 0.0, 0.0, 0.0)  # threshold, precision, recall, f1
    for thr in np.linspace(0.05, 0.95, 91):
        pred = probs >= thr
        tp = int(np.sum(pred & (y_true == 1)))
        fp = int(np.sum(pred & (y_true == 0)))
        fn = int(np.sum(~pred & (y_true == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best[3]:
            best = (float(thr), precision, recall, f1)
    return best


def _calibration_gap(y_true: np.ndarray, probs: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    gaps = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & ((probs < hi) if hi < 1.0 else (probs <= hi))
        if mask.sum() >= 50:
            gaps.append(abs(float(probs[mask].mean()) - float(y_true[mask].mean())))
    return max(gaps) if gaps else float("nan")


def main() -> None:
    train = pd.read_parquet(TRAIN_PARQUET)
    val = pd.read_parquet(VAL_PARQUET)
    print(f"train rows: {len(train):,} (fraud {train['is_fraud'].sum():,})")
    print(f"val rows:   {len(val):,} (fraud {val['is_fraud'].sum():,})")

    X_train, y_train = _frame_matrix(train)
    X_val, y_val = _frame_matrix(val)
    assert MODEL_INPUT_COLUMNS == FEATURE_COLUMNS

    fraud_rate = float(y_train.mean())
    iso = IsolationForest(
        n_estimators=200,
        contamination=min(0.01, max(2 * fraud_rate, 0.003)),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ).fit(X_train[y_train == 0])

    cap = min(len(train), CV_SUBSAMPLE_ROWS)
    Xs, ys = X_train[:cap], y_train[:cap]
    tscv = TimeSeriesSplit(n_splits=3)
    cv_rows = []
    for params in PARAM_GRID:
        scores = []
        for fit_idx, oof_idx in tscv.split(Xs):
            clf = RandomForestClassifier(
                n_estimators=CV_N_ESTIMATORS,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                **params,
            )
            clf.fit(Xs[fit_idx], ys[fit_idx])
            probs = clf.predict_proba(Xs[oof_idx])[:, 1]
            scores.append(float(average_precision_score(ys[oof_idx], probs)))
        cv_rows.append(
            {"params": params, "pr_auc_folds": scores, "pr_auc_mean": float(np.mean(scores))}
        )
        print(f"cv | {params} -> PR-AUC {np.mean(scores):.4f}")

    best_row = max(cv_rows, key=lambda r: r["pr_auc_mean"])
    best_params = best_row["params"]
    print(f"best cv params: {best_params}")

    # Refit on the full chronological training block, then flatten for the
    # latency-bounded serving path.
    model = RandomForestClassifier(
        n_estimators=FINAL_N_ESTIMATORS,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **best_params,
    ).fit(X_train, y_train)
    fast = to_fast(model)

    idx = np.linspace(0, len(X_train) - 1, 200).astype(int)
    t0 = time.perf_counter()
    for i in idx:
        fast_predict_proba_fraud(fast, X_train[i])
    latency = (time.perf_counter() - t0) / len(idx) * 1000.0
    print(f"serving-path single-row latency: {latency:.2f} ms (gate {LATENCY_GATE_MS} ms)")
    if latency > LATENCY_GATE_MS:
        raise RuntimeError("latency gate exceeded; investigate fast_rf implementation")

    probs_val = model.predict_proba(X_val)[:, 1]
    pr_auc_val = float(average_precision_score(y_val, probs_val))
    thr, prec, rec, f1 = _best_f1_threshold(y_val, probs_val)
    calib_gap = _calibration_gap(y_val, probs_val)
    print(
        f"val | PR-AUC {pr_auc_val:.4f} | tuned thr {thr:.2f} "
        f"(P {prec:.3f} / R {rec:.3f} / F1 {f1:.3f}) | calib gap {calib_gap:.3f}"
    )

    metadata = load_feature_metadata()
    bundle = {
        "model": model,
        "fast_model": fast,
        "iso_model": iso,
        "category_map": metadata["category_map"],
        "feature_columns": FEATURE_COLUMNS,
        "model_input_columns": MODEL_INPUT_COLUMNS,
        "thresholds": {
            "medium": SCORE_MEDIUM,
            "high": SCORE_HIGH,
            "model_probability": thr,
        },
        "model_version": MODEL_VERSION,
        "dataset_version": DATASET_VERSION_TAG,
        "best_params": {**best_params, "n_estimators": FINAL_N_ESTIMATORS,
                        "class_weight": "balanced_subsample"},
        "single_row_latency_ms": latency,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    bundle_path = ARTIFACTS_DIR / "scoring_bundle.joblib"
    joblib.dump(bundle, bundle_path)
    print(f"bundle -> {bundle_path}")

    metrics = {
        "model_version": MODEL_VERSION,
        "dataset_version": DATASET_VERSION_TAG,
        "train_rows": int(len(train)),
        "train_fraud_rows": int(train["is_fraud"].sum()),
        "val_rows": int(len(val)),
        "val_fraud_rows": int(val["is_fraud"].sum()),
        "cv": cv_rows,
        "best_params": bundle["best_params"],
        "single_row_latency_ms": latency,
        "val_pr_auc": pr_auc_val,
        "val_tuned_threshold": {"threshold": thr, "precision": prec, "recall": rec, "f1": f1},
        "val_calibration_gap_max_bin": calib_gap,
        "iso_contamination": min(0.01, max(2 * fraud_rate, 0.003)),
        "trained_at_utc": bundle["trained_at_utc"],
    }
    metrics_path = ARTIFACTS_DIR / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"metrics -> {metrics_path}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"total training wall time: {time.perf_counter() - t0:.1f}s")
