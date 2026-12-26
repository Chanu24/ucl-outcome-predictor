"""Checks of the probability models, metrics and statistics against known values."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson as pois

from ucl_predictor.evaluation.calibration import (
    block_bootstrap_means,
    fit_isotonic,
    fit_platt,
)
from ucl_predictor.evaluation.experiments import equal_teams_draw_threshold
from ucl_predictor.evaluation.metrics import (
    classwise_ece,
    full_metrics,
    match_log_loss,
    multiclass_brier,
)
from ucl_predictor.evaluation.walkforward import season_folds
from ucl_predictor.models.elo import EloState, elo_probabilities
from ucl_predictor.models.poisson import (
    PoissonGoalModel,
    outcome_probabilities,
    score_grid,
)


def test_score_grid_matches_dixon_coles_formula():
    lh, la, rho = 1.6, 1.1, -0.1
    g = score_grid(np.array([lh]), np.array([la]), rho)[0]
    p = lambda i, j: pois.pmf(i, lh) * pois.pmf(j, la)
    assert g.sum() == pytest.approx(1)
    assert g[0, 0] == pytest.approx(p(0, 0) * (1 - lh * la * rho), rel=1e-5)
    assert g[0, 1] == pytest.approx(p(0, 1) * (1 + lh * rho), rel=1e-5)
    assert g[1, 0] == pytest.approx(p(1, 0) * (1 + la * rho), rel=1e-5)
    assert g[1, 1] == pytest.approx(p(1, 1) * (1 - rho), rel=1e-5)
    assert g[3, 2] == pytest.approx(p(3, 2), rel=1e-5)


def test_outcomes_are_ordered_home_draw_away():
    h, d, a = outcome_probabilities(score_grid(np.array([3.0]), np.array([0.5]), 0.0))[0]
    assert h > d > a


def test_poisson_model_recovers_means_and_rho():
    rng = np.random.default_rng(0)
    n, rho = 40_000, -0.12
    x = rng.normal(size=n)
    lh, la = np.exp(0.3 + 0.3 * x), np.exp(0.1 - 0.3 * x)
    grid = score_grid(lh, la, rho).reshape(n, -1)
    cell = (grid.cumsum(axis=1) > rng.random((n, 1))).argmax(axis=1)
    model = PoissonGoalModel(["x"]).fit(pd.DataFrame({"x": x}), cell // 11, cell % 11)
    fit_h, fit_a = model.predict_lambdas(pd.DataFrame({"x": [0.0]}))
    assert fit_h[0] == pytest.approx(np.exp(0.3), rel=0.03)
    assert fit_a[0] == pytest.approx(np.exp(0.1), rel=0.03)
    assert model.rho == pytest.approx(rho, abs=0.03)


def test_draw_can_be_the_likeliest_result():
    """Poisson models are not structurally unable to favour a draw."""
    t = equal_teams_draw_threshold()
    assert t == pytest.approx(0.88, abs=0.01)
    low = outcome_probabilities(score_grid(np.array([0.7]), np.array([0.7]), 0.0))[0]
    assert low.argmax() == 1


def test_elo_update_is_zero_sum_and_venue_aware():
    home, neutral = EloState(), EloState()
    over_home = home.update("A", "B", 1, 0)
    over_neutral = neutral.update("A", "B", 1, 0, neutral=True)
    assert sum(home.ratings.values()) == pytest.approx(3000)
    assert over_neutral == pytest.approx(0.5) and over_home < over_neutral
    p = elo_probabilities(0.0, home_advantage=0.0)
    assert p[0] == pytest.approx(p[2]) and sum(p) == pytest.approx(1)


def test_metrics_on_known_values():
    y = np.array([0, 1, 2, 0])
    uniform = np.full((4, 3), 1 / 3)
    assert multiclass_brier(y, uniform) == pytest.approx(2 / 3)
    assert match_log_loss(y, uniform) == pytest.approx(np.log(3))
    assert classwise_ece(y, np.eye(3)[y]) == pytest.approx(0)
    assert full_metrics(y, np.eye(3)[y])["accuracy"] == 1


def test_block_bootstrap_is_paired_and_covers_the_mean():
    rng = np.random.default_rng(1)
    a = rng.normal(size=600)
    boot = block_bootstrap_means(np.column_stack([a, a + 0.5]), n_boot=1000)
    assert np.ptp(boot[:, 1] - boot[:, 0]) < 1e-9  # same resample for both columns
    lo, hi = np.percentile(boot[:, 0], [2.5, 97.5])
    assert lo < a.mean() < hi


def test_calibrators_return_distributions():
    rng = np.random.default_rng(2)
    p = rng.dirichlet([4, 2, 3], size=500)
    y = np.array([rng.choice(3, p=row) for row in p])
    for fit in (fit_isotonic, fit_platt):
        q = fit(p, y)(p)
        assert np.allclose(q.sum(axis=1), 1) and (q > 0).all()


def test_folds_only_train_on_the_past():
    seasons = [f"20{y}-{y + 1}" for y in range(11, 26)]
    for train, val in season_folds(seasons, seasons[5:14]):
        assert max(train) < val
