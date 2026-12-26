"""Recalibration of 3-class probabilities and block-bootstrap intervals."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

Calibrator = Callable[[np.ndarray], np.ndarray]


def fit_isotonic(p: np.ndarray, y: np.ndarray) -> Calibrator:
    """One isotonic map per class, then renormalise.

    Outputs stay in [0.01, 0.99]: an unbounded isotonic fit returns exact zeros
    on small samples, and a single miss then dominates log-loss.
    """
    maps = [IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(p[:, k], y == k)
            for k in range(3)]

    def apply(q: np.ndarray) -> np.ndarray:
        out = np.column_stack([m.predict(q[:, k]) for k, m in enumerate(maps)])
        return out / out.sum(axis=1, keepdims=True)

    return apply


def fit_platt(p: np.ndarray, y: np.ndarray) -> Calibrator:
    """Multinomial Platt (matrix) scaling: softmax regression on log-probabilities."""
    model = LogisticRegression(max_iter=2000).fit(np.log(np.clip(p, 1e-12, None)), y)
    return lambda q: model.predict_proba(np.log(np.clip(q, 1e-12, None)))


def block_bootstrap_means(values: np.ndarray, n_boot: int = 5000, block: int = 30,
                          seed: int = 42) -> np.ndarray:
    """Moving-block bootstrap distribution of the column means of ``values``.

    ``values`` is (n_matches, k) in date order. Every column sees the same
    resampled matches, so differences between columns are paired.
    """
    n = len(values)
    if not 1 <= block <= n:
        raise ValueError(f"block must be in 1..{n}")
    starts = np.random.default_rng(seed).integers(0, n - block + 1, (n_boot, -(-n // block)))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    return np.stack([values[i].mean(axis=0) for i in idx])
