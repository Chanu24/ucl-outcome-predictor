"""Independent Poisson goal model for match outcomes.

Model
-----
Let lambda_h, lambda_a be the expected goals for home and away. Under the
independent-Poisson assumption the scoreline probabilities factorise:

    P(X_h = i, X_a = j) = Pois(i; lambda_h) * Pois(j; lambda_a)

Outcome probabilities are obtained by summing over the scoreline grid:

    P(home win)  = sum_{i>j} P(i,j)
    P(draw)      = sum_i P(i,i)
    P(away win)  = sum_{i<j} P(i,j)

Expected goals are modelled as log-linear in team-strength features via two
independent Poisson regressions (home goals, away goals), fitted by maximum
likelihood (iteratively reweighted least squares, sklearn PoissonRegressor).

Limitations: independence ignores scoreline correlation (game-state effects,
the Dixon-Coles low-score adjustment); documented in docs/models.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor

MAX_GOALS = 10  # scoreline grid truncation; omitted tail mass is negligible

# Default feature sets (column names in the feature matrix).
DEFAULT_HOME_FEATURES = [
    "elo_diff", "home_ppg_5", "home_gf_avg_5", "home_ga_avg_5",
    "home_ppg_10", "home_gf_avg_10", "home_ga_avg_10",
    "away_ppg_5", "away_gf_avg_5", "away_ga_avg_5",
    "away_ppg_10", "away_gf_avg_10", "away_ga_avg_10",
    "neutral_site",
]
DEFAULT_AWAY_FEATURES = [
    "elo_diff", "home_ppg_5", "home_gf_avg_5", "home_ga_avg_5",
    "home_ppg_10", "home_gf_avg_10", "home_ga_avg_10",
    "away_ppg_5", "away_gf_avg_5", "away_ga_avg_5",
    "away_ppg_10", "away_gf_avg_10", "away_ga_avg_10",
    "neutral_site",
]


class PoissonGoalModel:
    """Two independent Poisson regressions -> outcome probabilities."""

    def __init__(self, alpha: float = 1e-4, max_iter: int = 300,
                 home_features: list[str] | None = None,
                 away_features: list[str] | None = None,
                 dixon_coles: bool = True):
        self.alpha = alpha
        self.max_iter = max_iter
        self.home_features = home_features or DEFAULT_HOME_FEATURES
        self.away_features = away_features or DEFAULT_AWAY_FEATURES
        self.imputer = SimpleImputer(strategy="median")
        self._union_cols: list[str] = []
        self._col_pos: dict[str, int] = {}
        self.dixon_coles = dixon_coles
        self.rho: float | None = None
        self.home_model = None
        self.away_model = None

    # Dixon-Coles (1997) low-score adjustment. tau multiplies the independent
    # Poisson cell probabilities for the four scorelines (0,0),(0,1),(1,0),(1,1).
    @staticmethod
    def _tau(h: int, a: int, lh: np.ndarray, la: np.ndarray, rho: float) -> np.ndarray:
        if (h, a) == (0, 0):
            return 1.0 - lh * la * rho
        if (h, a) == (0, 1):
            return 1.0 + lh * rho
        if (h, a) == (1, 0):
            return 1.0 + la * rho
        if (h, a) == (1, 1):
            return 1.0 - rho
        return np.ones_like(lh)

    def _adjusted_cells(self, lh: np.ndarray, la: np.ndarray) -> dict:
        """Return adjusted probability for each of the four DC cells."""
        if self.rho is None:
            return {}
        k = np.array([0.0, 1.0])
        out = {}
        for (h, a) in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            base = (poisson.pmf(h, lh) * poisson.pmf(a, la))
            out[(h, a)] = base * self._tau(h, a, lh, la, self.rho)
        return out

    def _fit_rho(self, X: pd.DataFrame, home_goals: np.ndarray,
                 away_goals: np.ndarray) -> None:
        """Estimate the Dixon-Coles rho by maximum likelihood on train data."""
        lh, la = self.predict_lambdas(X)
        hg = np.asarray(home_goals, dtype=int)
        ag = np.asarray(away_goals, dtype=int)
        # Only the four adjusted cells contribute rho-dependent terms.
        mask = np.isin(hg, [0, 1]) & np.isin(ag, [0, 1])
        if mask.sum() < 20:
            self.rho = 0.0
            return
        lhm, lam = lh[mask], la[mask]
        hgm, agm = hg[mask], ag[mask]

        def neg_ll(rho: float) -> float:
            ll = 0.0
            for (h, a) in [(0, 0), (0, 1), (1, 0), (1, 1)]:
                m = (hgm == h) & (agm == a)
                if not m.any():
                    continue
                base = poisson.pmf(h, lhm[m]) * poisson.pmf(a, lam[m])
                tau = self._tau(h, a, lhm[m], lam[m], rho)
                ll += np.log(np.clip(base * tau, 1e-12, None)).sum()
            return -ll

        res = minimize_scalar(neg_ll, bounds=(-0.5, 0.5), method="bounded",
                              options={"xatol": 1e-4})
        self.rho = float(res.x) if res.success else 0.0

    def _impute_union(self, X: pd.DataFrame) -> np.ndarray:
        return self.imputer.transform(X[self._union_cols].to_numpy(dtype=float))

    def _X(self, U: np.ndarray, cols: list[str]) -> np.ndarray:
        idx = [self._col_pos[c] for c in cols]
        return U[:, idx]

    def fit(self, X: pd.DataFrame, home_goals: np.ndarray,
            away_goals: np.ndarray) -> "PoissonGoalModel":
        self._union_cols = list(dict.fromkeys(self.home_features + self.away_features))
        self._col_pos = {c: i for i, c in enumerate(self._union_cols)}
        self.imputer.fit(X[self._union_cols].to_numpy(dtype=float))
        U = self._impute_union(X)
        self.home_model = PoissonRegressor(alpha=self.alpha, max_iter=self.max_iter)
        self.away_model = PoissonRegressor(alpha=self.alpha, max_iter=self.max_iter)
        self.home_model.fit(self._X(U, self.home_features), home_goals)
        self.away_model.fit(self._X(U, self.away_features), away_goals)
        if self.dixon_coles:
            self._fit_rho(X, home_goals, away_goals)
        return self

    def predict_lambdas(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        U = self._impute_union(X)
        lh = self.home_model.predict(self._X(U, self.home_features))
        la = self.away_model.predict(self._X(U, self.away_features))
        return np.clip(lh, 1e-6, None), np.clip(la, 1e-6, None)

    @staticmethod
    def scoreline_matrix(lh: np.ndarray, la: np.ndarray) -> np.ndarray:
        """(n, K, K) scoreline probability tensor, K = MAX_GOALS + 1."""
        k = np.arange(MAX_GOALS + 1)
        ph = poisson.pmf(k[None, :], lh[:, None])
        pa = poisson.pmf(k[None, :], la[:, None])
        return ph[:, :, None] * pa[:, None, :]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        lh, la = self.predict_lambdas(X)
        P = self.scoreline_matrix(lh, la)
        home_win = np.tril(P, k=-1).sum(axis=(1, 2))
        away_win = np.triu(P, k=1).sum(axis=(1, 2))
        draw = np.trace(P, axis1=1, axis2=2)
        if self.rho is not None:
            # Apply Dixon-Coles adjustment to the four low-score cells.
            # Cell (h,a): h=0 home goals, a=0 away goals (axis order).
            for (h, a), outcome_idx in [((0, 0), 1), ((1, 1), 1),
                                       ((1, 0), 0), ((0, 1), 2)]:
                base = P[:, h, a]
                k_h = np.array(h, dtype=float)
                k_a = np.array(a, dtype=float)
                cell_p = (poisson.pmf(k_h, lh) * poisson.pmf(k_a, la))
                tau = self._tau(h, a, lh, la, self.rho)
                adj = cell_p * tau
                delta = adj - base
                if outcome_idx == 0:
                    home_win = home_win + delta
                elif outcome_idx == 1:
                    draw = draw + delta
                else:
                    away_win = away_win + delta
        probs = np.stack([home_win, draw, away_win], axis=1)
        probs = np.clip(probs, 1e-12, None)
        return probs / probs.sum(axis=1, keepdims=True)
