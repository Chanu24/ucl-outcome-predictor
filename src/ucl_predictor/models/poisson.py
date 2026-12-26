"""Poisson goal model with the Dixon-Coles low-score correction.

Home and away goals are Poisson with means lambda_h and lambda_a, each
log-linear in standardised features. The joint scoreline probability is

    P(i, j) = tau(i, j) * Pois(i; lambda_h) * Pois(j; lambda_a)

where tau differs from 1 only for 0-0, 0-1, 1-0 and 1-1 and depends on one
parameter rho (Dixon & Coles, 1997). Home win, draw and away win are the sums
below, on and above the diagonal. Derivation: docs/models.md.

Estimation is two-stage: the regressions are fitted by penalised maximum
likelihood, then rho by maximum likelihood with the means held fixed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MAX_GOALS = 10  # grid truncation; probabilities are renormalised

BASE = [
    "elo_diff", "neutral_site",
    *[f"{side}_{stat}_{w}" for side in ("home", "away") for w in (5, 10)
      for stat in ("ppg", "gf_avg", "ga_avg")],
]
WITH_DOMESTIC = BASE + [
    "xelo_diff",
    *[f"{side}_{stat}" for side in ("home", "away")
      for stat in ("adj_form_10", "dom_ppg_10", "dom_gd_10", "dom_covered")],
]


def _low_score_tau(lh: np.ndarray, la: np.ndarray, rho: float) -> np.ndarray:
    """(n, 2, 2) Dixon-Coles factors for home goals 0-1 by away goals 0-1."""
    tau = np.array([[1 - lh * la * rho, 1 + lh * rho],
                    [1 + la * rho, np.full_like(lh, 1 - rho)]])
    return np.clip(np.moveaxis(tau, 2, 0), 1e-12, None)


class PoissonGoalModel:
    """Two Poisson regressions plus rho -> scoreline and outcome probabilities."""

    def __init__(self, features: list[str], alpha: float = 1e-4):
        self.features = features
        self.alpha = alpha

    def _regressor(self):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             PoissonRegressor(alpha=self.alpha, max_iter=1000))

    def fit(self, X: pd.DataFrame, home_goals: np.ndarray,
            away_goals: np.ndarray) -> PoissonGoalModel:
        hg, ag = np.asarray(home_goals, dtype=int), np.asarray(away_goals, dtype=int)
        self.home_model = self._regressor().fit(X[self.features], hg)
        self.away_model = self._regressor().fit(X[self.features], ag)
        lh, la = self.predict_lambdas(X)
        low = (hg <= 1) & (ag <= 1)  # only these cells depend on rho
        rows = np.arange(low.sum())

        def neg_log_lik(rho: float) -> float:
            return -np.log(_low_score_tau(lh[low], la[low], rho)[rows, hg[low], ag[low]]).sum()

        self.rho = float(minimize_scalar(neg_log_lik, bounds=(-0.5, 0.5), method="bounded").x)
        return self

    def predict_lambdas(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.home_model.predict(X[self.features]), self.away_model.predict(X[self.features])

    def score_grid(self, X: pd.DataFrame) -> np.ndarray:
        """(n, K, K) scoreline probabilities, axis 1 = home goals."""
        return score_grid(*self.predict_lambdas(X), self.rho)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return outcome_probabilities(self.score_grid(X))


def score_grid(lh: np.ndarray, la: np.ndarray, rho: float) -> np.ndarray:
    k = np.arange(MAX_GOALS + 1)
    grid = poisson.pmf(k, lh[:, None])[:, :, None] * poisson.pmf(k, la[:, None])[:, None, :]
    grid[:, :2, :2] *= _low_score_tau(lh, la, rho)
    return grid / grid.sum(axis=(1, 2), keepdims=True)


def outcome_probabilities(grid: np.ndarray) -> np.ndarray:
    """Columns home win, draw, away win."""
    return np.stack([np.tril(grid, -1).sum(axis=(1, 2)),
                     np.trace(grid, axis1=1, axis2=2),
                     np.triu(grid, 1).sum(axis=(1, 2))], axis=1)
