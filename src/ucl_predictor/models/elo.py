"""Elo rating system implemented from scratch.

Mathematical basis
------------------
Each club i carries a rating R_i. Before a match, the expected score of club i
against club j is

    E_i = 1 / (1 + 10^(-(R_i + H_i - R_j - H_j) / 400))

where H_i is a home-advantage offset applied only to the home club, and only
when the match is not at a neutral venue.
After the match the ratings are updated by

    R_i' = R_i + K * (S_i - E_i)

with S_i in {1, 0.5, 0} the actual result. We use a goal-difference
multiplier on K (ClubElo-style):

    K_eff = K * (1 + min(|GD|, GD_CAP) * GD_WEIGHT)   for decisive results

so that a 4-0 win moves ratings more than a 1-0 win, reflecting the larger
information content of heavy defeats. Draws use base K.

All quantities are computed strictly from matches played before the fixture
being rated: ``elo_before(match)`` uses only prior results, which makes the
output leakage-safe by construction (enforced by tests).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DEFAULT_K = 20.0
DEFAULT_HOME_ADVANTAGE = 65.0  # Elo points, ~ ClubElo's typical home edge
GD_WEIGHT = 0.15  # extra K per goal of margin, capped
GD_CAP = 3
INITIAL_RATING = 1500.0


@dataclass
class EloState:
    """Mutable rating table while iterating chronologically."""

    ratings: dict[str, float] = field(default_factory=dict)
    k: float = DEFAULT_K
    home_advantage: float = DEFAULT_HOME_ADVANTAGE

    def rating(self, club: str) -> float:
        return self.ratings.get(club, INITIAL_RATING)

    @staticmethod
    def _expected(ra: float, rb: float, home_edge_a: float, home_edge_b: float) -> float:
        diff = (ra + home_edge_a) - (rb + home_edge_b)
        return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))

    @staticmethod
    def _k_multiplier(goal_diff: int) -> float:
        if goal_diff == 0:
            return 1.0
        return 1.0 + min(abs(goal_diff), GD_CAP) * GD_WEIGHT

    def update(self, home: str, away: str, home_goals: int, away_goals: int,
               neutral: bool = False) -> float:
        """Apply one finished match; return the home side's score minus expectation."""
        rh, ra = self.rating(home), self.rating(away)
        # Home club gets the home-advantage offset in the expectation only.
        e_home = self._expected(rh, ra, 0.0 if neutral else self.home_advantage, 0.0)
        e_away = 1.0 - e_home
        gd = home_goals - away_goals
        k_eff = self.k * self._k_multiplier(gd)
        if home_goals > away_goals:
            s_home, s_away = 1.0, 0.0
        elif home_goals == away_goals:
            s_home = s_away = 0.5
        else:
            s_home, s_away = 0.0, 1.0
        self.ratings[home] = rh + k_eff * (s_home - e_home)
        self.ratings[away] = ra + k_eff * (s_away - e_away)
        return s_home - e_home


def compute_elo_before(matches: pd.DataFrame) -> pd.DataFrame:
    """Return per-match PRE-match Elo ratings for home and away clubs.

    Parameters
    ----------
    matches : DataFrame with columns
        date, home_club, away_club, reg_home, reg_away, neutral_site
        (already sorted chronologically or sortable by date).

    Returns
    -------
    DataFrame indexed like ``matches`` with columns
    ``elo_home_before``, ``elo_away_before``, ``elo_diff`` (home - away).
    """
    df = matches.sort_values(["date"], kind="stable").reset_index(drop=True)
    state = EloState()
    home_before, away_before = [], []
    for row in df.itertuples(index=False):
        home_before.append(state.rating(row.home_club))
        away_before.append(state.rating(row.away_club))
        state.update(row.home_club, row.away_club, row.reg_home, row.reg_away,
                     row.neutral_site)
    out = pd.DataFrame(
        {
            "elo_home_before": home_before,
            "elo_away_before": away_before,
        },
        index=df.index,
    )
    out["elo_diff"] = out["elo_home_before"] - out["elo_away_before"]
    return out


def elo_probabilities(elo_diff: float, home_advantage: float = DEFAULT_HOME_ADVANTAGE) -> tuple[float, float, float]:
    """Map an Elo difference to (home, draw, away) win probabilities.

    Uses the standard logistic expected-score for the decisive result and a
    draw model based on the total expected goals implied by the rating
    difference (documented approximation; see docs/models.md).
    """
    # Expected score for home including venue edge.
    e_home = 1.0 / (1.0 + 10.0 ** (-((elo_diff + home_advantage) / 400.0)))
    # Draw probability decreases with rating gap; calibrated constant chosen
    # to match the empirical UCL draw rate (~20%).
    draw = 0.22 * np.exp(-abs(elo_diff) / 250.0)
    draw = min(draw, 0.30)
    decisive_home = (1.0 - draw) * e_home
    decisive_away = (1.0 - draw) * (1.0 - e_home)
    return float(decisive_home), float(draw), float(decisive_away)
