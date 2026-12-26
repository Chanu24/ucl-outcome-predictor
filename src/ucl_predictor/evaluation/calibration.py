"""Probability calibration and confidence intervals.

Calibration (isotonic, Platt) is fitted on validation data only, never on test.
Confidence intervals use block bootstrap to account for temporal dependence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Callable, Tuple, Dict, Any
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score

__all__ = [
    "calibrate_model_isotonic",
    "calibrate_model_platt",
    "block_bootstrap_metrics",
    "calibration_error_by_bin",
    "expected_calibration_error",
    "paired_block_bootstrap_difference",
]


def calibrate_model_isotonic(
    model: Any,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
) -> Tuple[Any, np.ndarray]:
    """Fit isotonic calibration on validation data, apply to test.

    Parameters
    ----------
    model : fitted model with predict_proba
    X_val, y_val : validation data (used for calibration fitting only)
    X_test : test data (never used in fitting)

    Returns
    -------
    (calibrated_test_probs, calibration_dict)
    """
    from sklearn.isotonic import IsotonicRegression

    # Get validation predictions
    val_probs = model.predict_proba(X_val)

    # Fit isotonic regression per class
    n_classes = val_probs.shape[1]
    calibrators = []
    for k in range(n_classes):
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(val_probs[:, k], (y_val == k).astype(int))
        calibrators.append(iso)

    # Apply to test
    test_probs = model.predict_proba(X_test)
    calibrated_test_probs = np.zeros_like(test_probs)
    for k, iso in enumerate(calibrators):
        calibrated_test_probs[:, k] = iso.predict(test_probs[:, k])

    # Renormalize
    calibrated_test_probs = calibrated_test_probs / calibrated_test_probs.sum(axis=1, keepdims=True)

    return calibrated_test_probs, {"method": "isotonic", "calibrators": calibrators}


def calibrate_model_platt(
    model: Any,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
) -> Tuple[Any, np.ndarray]:
    """Fit Platt scaling (sigmoid) on validation data, apply to test.

    Parameters
    ----------
    model : fitted model with predict_proba
    X_val, y_val : validation data (used for calibration fitting only)
    X_test : test data (never used in fitting)

    Returns
    -------
    (calibrated_test_probs, calibration_dict)
    """
    from sklearn.linear_model import LogisticRegression

    # Get validation predictions for calibration fitting
    val_probs_val = model.predict_proba(X_val)

    # Fit logistic regression to map uncalibrated probs to calibrated probs
    # This is a simple Platt scaling approach
    calibrator = LogisticRegression(max_iter=1000, solver='lbfgs')
    calibrator.fit(val_probs_val, y_val)

    # Apply to test
    test_probs = model.predict_proba(X_test)
    calibrated_test_probs = calibrator.predict_proba(test_probs)

    return calibrated_test_probs, {"method": "platt", "calibrator": calibrator}


def block_bootstrap_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric: Callable,
    n_bootstrap: int = 1000,
    block_size: int = 30,
    random_state: int = 42,
) -> Tuple[np.ndarray, float, float]:
    """Block bootstrap confidence intervals for time-series data.

    Uses moving-block bootstrap to preserve temporal dependence within blocks.
    Block size is the number of consecutive fixtures; for football, 30 ≈ one month.

    Parameters
    ----------
    y_true : true labels
    y_pred_proba : predicted probabilities (n_samples, n_classes)
    metric : scoring function (e.g., log_loss, accuracy_score)
    n_bootstrap : number of bootstrap samples
    block_size : size of temporal blocks
    random_state : random seed

    Returns
    -------
    (bootstrap_scores, lower_ci, upper_ci) where CI is 95% percentile interval
    """
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    scores = []

    for _ in range(n_bootstrap):
        # Sample blocks with replacement
        n_blocks = n // block_size + 1
        block_starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        indices = []
        for start in block_starts:
            block_end = min(start + block_size, n)
            indices.extend(range(start, block_end))
            if len(indices) >= n:
                break
        indices = np.array(indices[:n])

        boot_y_true = y_true[indices]
        boot_y_pred = y_pred_proba[indices]
        score = metric(boot_y_true, boot_y_pred)
        scores.append(score)

    scores = np.array(scores)
    lower = np.percentile(scores, 2.5)
    upper = np.percentile(scores, 97.5)
    return scores, lower, upper


def calibration_error_by_bin(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute calibration error per probability bin.

    Returns the observed frequency vs predicted mean probability for each bin.

    Parameters
    ----------
    y_true : true labels (0, 1, 2)
    y_pred_proba : predicted probabilities (n_samples, n_classes)
    n_bins : number of equal-width bins

    Returns
    -------
    DataFrame with columns: class, bin, prob_mean, freq_mean, count
    """
    n_classes = y_pred_proba.shape[1]
    results = []

    for class_idx in range(n_classes):
        probs = y_pred_proba[:, class_idx]
        true = (y_true == class_idx).astype(int)

        bin_edges = np.linspace(0, 1, n_bins + 1)
        for i in range(n_bins):
            low, high = bin_edges[i], bin_edges[i + 1]
            mask = (probs >= low) & (probs < high)
            if i == n_bins - 1:
                mask = mask | (probs == 1.0)

            if mask.sum() == 0:
                continue

            prob_mean = probs[mask].mean()
            freq_mean = true[mask].mean()
            count = mask.sum()

            results.append({
                "class": class_idx,
                "bin": i,
                "prob_low": low,
                "prob_high": high,
                "prob_mean": prob_mean,
                "freq_mean": freq_mean,
                "count": count
            })

    return pd.DataFrame(results)


def expected_calibration_error(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE).

    ECE = sum over bins of (bin_count / n_samples) * |prob_mean - freq_mean|

    Parameters
    ----------
    y_true : true labels
    y_pred_proba : predicted probabilities
    n_bins : number of bins

    Returns
    -------
    ECE score
    """
    n = len(y_true)
    bin_df = calibration_error_by_bin(y_true, y_pred_proba, n_bins)
    if bin_df.empty:
        return 0.0

    bin_df["weight"] = bin_df["count"] / n
    bin_df["abs_error"] = np.abs(bin_df["prob_mean"] - bin_df["freq_mean"])
    ece = (bin_df["weight"] * bin_df["abs_error"]).sum()
    return ece


def paired_block_bootstrap_difference(
    y_true: np.ndarray,
    y_pred_proba_a: np.ndarray,
    y_pred_proba_b: np.ndarray,
    metric: Callable,
    n_bootstrap: int = 1000,
    block_size: int = 30,
    random_state: int = 42,
) -> Tuple[np.ndarray, float, float]:
    """Paired block bootstrap for difference between two models.

    Uses the same block indices for both models to compute paired differences,
    accounting for temporal dependence while maintaining pairing.

    Parameters
    ----------
    y_true : true labels
    y_pred_proba_a : predicted probabilities from model A (n_samples, n_classes)
    y_pred_proba_b : predicted probabilities from model B (n_samples, n_classes)
    metric : scoring function (e.g., log_loss, accuracy_score)
    n_bootstrap : number of bootstrap samples
    block_size : size of temporal blocks
    random_state : random seed

    Returns
    -------
    (diff_scores, lower_ci, upper_ci) where diff_scores are A - B differences,
    and CI is 95% percentile interval for the difference
    """
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    diffs = []

    for _ in range(n_bootstrap):
        # Sample blocks with replacement (same indices for both models)
        n_blocks = n // block_size + 1
        block_starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        indices = []
        for start in block_starts:
            block_end = min(start + block_size, n)
            indices.extend(range(start, block_end))
            if len(indices) >= n:
                break
        indices = np.array(indices[:n])

        boot_y_true = y_true[indices]
        boot_pred_a = y_pred_proba_a[indices]
        boot_pred_b = y_pred_proba_b[indices]

        score_a = metric(boot_y_true, boot_pred_a)
        score_b = metric(boot_y_true, boot_pred_b)
        diffs.append(score_a - score_b)

    diffs = np.array(diffs)
    lower = np.percentile(diffs, 2.5)
    upper = np.percentile(diffs, 97.5)
    return diffs, lower, upper
