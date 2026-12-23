"""Baseline models: outcome frequencies and Elo.

1. FrequencyModel — predicts the empirical class distribution of the training
   period (optionally conditioned on stage category). Represents the
   "no-information" statistical baseline.

2. EloModel — maps the pre-match Elo difference to outcome probabilities via
   the logistic expected-score model in models/elo.py. No fitted parameters
   beyond the Elo constants; included to test how far rating dynamics alone
   go.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ucl_predictor.models.elo import DEFAULT_HOME_ADVANTAGE, elo_probabilities


def outcome_to_idx(outcome: int) -> int:
    return int(outcome)


class FrequencyModel:
    """Empirical outcome frequencies, overall or per stage category."""

    def __init__(self, by_stage: bool = False, smoothing: float = 1.0):
        self.by_stage = by_stage
        self.smoothing = smoothing
        self.global_freq = None
        self.stage_freq = None

    def fit(self, y: np.ndarray, stages: pd.Series | None = None) -> "FrequencyModel":
        y = np.asarray(y)
        counts = np.bincount(y, minlength=3).astype(float) + self.smoothing
        self.global_freq = counts / counts.sum()
        if self.by_stage and stages is not None:
            s = pd.Series(np.asarray(stages)).reset_index(drop=True)
            frame = pd.DataFrame({"stage": s, "y": y})
            self.stage_freq = {}
            for stage, sub in frame.groupby("stage"):
                c = np.bincount(sub["y"].to_numpy(), minlength=3).astype(float) + self.smoothing
                self.stage_freq[stage] = c / c.sum()
        return self

    def predict_proba(self, stages: pd.Series | None = None,
                      n_rows: int | None = None) -> np.ndarray:
        if stages is not None:
            n = len(stages)
        elif n_rows is not None:
            n = n_rows
        else:
            n = 1
        if not self.by_stage or self.stage_freq is None or stages is None:
            return np.tile(self.global_freq, (n, 1))
        return np.array([self.stage_freq.get(s, self.global_freq) for s in stages])


class EloModel:
    """Elo-difference -> outcome probabilities (parameter-free)."""

    def __init__(self, home_advantage: float = DEFAULT_HOME_ADVANTAGE):
        self.home_advantage = home_advantage

    def fit(self, *args, **kwargs) -> "EloModel":
        return self

    def predict_proba(self, elo_diff: np.ndarray) -> np.ndarray:
        probs = [elo_probabilities(d, self.home_advantage) for d in elo_diff]
        return np.array(probs)
