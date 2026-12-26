"""Evaluation metrics for 3-class outcome prediction.

All metrics accept y_true in {0,1,2} and y_prob as an (n,3) array of
probabilities for classes [home, draw, away] (columns may be in class order
0,1,2 -- callers must align).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

CLASS_NAMES = ["home", "draw", "away"]
PROBS = ["p_home", "p_draw", "p_away"]


def _clip(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 1e-15, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def multiclass_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean multiclass Brier score: (1/n) * sum_i sum_k (p_ik - y_ik)^2."""
    y_prob = _clip(y_prob)
    n = len(y_true)
    y_onehot = np.zeros_like(y_prob)
    y_onehot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((y_prob - y_onehot) ** 2, axis=1)))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray,
                               n_bins: int = 10) -> float:
    """ECE over the confidence (max-probability) predictions."""
    y_prob = _clip(y_prob)
    conf = y_prob.max(axis=1)
    pred = y_prob.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def reliability_table(y_true: np.ndarray, y_prob: np.ndarray,
                      n_bins: int = 10) -> pd.DataFrame:
    """Per-bin confidence vs accuracy for reliability diagrams."""
    y_prob = _clip(y_prob)
    conf = y_prob.max(axis=1)
    pred = y_prob.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        rows.append({
            "bin_low": lo, "bin_high": hi, "count": int(mask.sum()),
            "mean_confidence": float(conf[mask].mean()),
            "accuracy": float(correct[mask].mean()),
        })
    return pd.DataFrame(rows)


def full_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                 prefix: str = "") -> dict:
    """Compute the full metric suite for one model on one split."""
    y_prob = _clip(y_prob)
    y_pred = y_prob.argmax(axis=1)
    out = {
        f"{prefix}accuracy": float(accuracy_score(y_true, y_pred)),
        f"{prefix}balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        f"{prefix}macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        f"{prefix}macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        f"{prefix}macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        f"{prefix}log_loss": float(log_loss(y_true, y_prob, labels=[0, 1, 2])),
        f"{prefix}brier": multiclass_brier(y_true, y_prob),
        f"{prefix}ece": expected_calibration_error(y_true, y_prob),
    }
    return out


def confusion_df(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return pd.DataFrame(cm, index=[f"true_{c}" for c in CLASS_NAMES],
                        columns=[f"pred_{c}" for c in CLASS_NAMES])


def match_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    """Per-match log-loss; its mean is the usual log-loss."""
    return -np.log(_clip(y_prob)[np.arange(len(y_true)), y_true])


def classwise_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Mean over the three classes of the binary ECE of that class's probability."""
    bins = np.clip((y_prob * n_bins).astype(int), 0, n_bins - 1)
    total = 0.0
    for k in range(3):
        gap = (y_true == k) - y_prob[:, k]
        total += np.abs(np.bincount(bins[:, k], weights=gap, minlength=n_bins)).sum()
    return float(total / (3 * len(y_true)))
