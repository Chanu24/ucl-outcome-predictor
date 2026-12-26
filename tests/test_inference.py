"""Inference must use the training pipeline and never score training matches."""

import numpy as np
import pandas as pd
import pytest

from ucl_predictor import util
from ucl_predictor.evaluation.walkforward import ALL_FEATURES
from ucl_predictor.inference import predict

if not util.project_path("models", "deployment.joblib").exists():
    pytest.skip("models not trained", allow_module_level=True)

DATE = pd.Timestamp("2027-02-16")


def test_fixture_prediction_is_coherent():
    r = predict.predict_fixture("Arsenal", "Real Madrid", DATE, "round_of_16")
    assert np.allclose(r["probs"].sum(axis=1), 1)
    p = r["probs"].loc["poisson_dom"].to_numpy()
    assert (r["interval"][0] < p).all() and (p < r["interval"][1]).all()
    assert np.tril(r["score_grid"], -1).sum() == pytest.approx(p[0])


def test_historical_features_match_the_training_table():
    """No train/serve skew: rebuilding a past fixture gives its stored features."""
    m = predict.load_table("matches_clean").iloc[1500]
    served = predict.fixture_features(m.home_club, m.away_club, m.date, m.stage_category, m.neutral_site)
    stored = predict.load_table("features").set_index("match_id").loc[[m.match_id]]
    np.testing.assert_allclose(served[ALL_FEATURES].to_numpy(float), stored[ALL_FEATURES].to_numpy(float))


def test_training_period_is_refused():
    with pytest.raises(ValueError, match="trained on this period"):
        predict.predict_fixture("Arsenal", "Real Madrid", pd.Timestamp("2025-10-01"))


def test_unknown_club_is_refused():
    with pytest.raises(ValueError, match="known clubs"):
        predict.predict_fixture("Arsenal", "Atlantis FC", DATE)
