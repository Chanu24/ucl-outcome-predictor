"""Data-leakage tests for the feature pipeline.

Strategy: features for the first N fixtures must be bit-identical whether or
not later fixtures exist. If any feature peeked ahead, truncating the history
would change earlier rows.
"""

import numpy as np
import pandas as pd
import pytest

from ucl_predictor import util
from ucl_predictor.features.build import build_features, feature_columns
from ucl_predictor.models.elo import compute_elo_before


@pytest.fixture(scope="module")
def matches():
    path = util.project_path("data", "processed", "matches_clean.parquet")
    if not path.exists():
        pytest.skip("clean matches not built")
    return pd.read_parquet(path)


@pytest.fixture(scope="module")
def features(matches):
    return build_features(matches)


def test_truncation_invariance(features, matches):
    """Features for early fixtures cannot depend on later results."""
    n = 400
    truncated = build_features(matches.iloc[:n].copy())
    cols = feature_columns(features)
    pd.testing.assert_frame_equal(
        features.iloc[:n][cols].reset_index(drop=True),
        truncated[cols].reset_index(drop=True),
        check_dtype=False,
    )


def test_future_results_do_not_change_past_features(features, matches):
    """Corrupting all scores after match 500 must not alter features <= 500."""
    corrupted = matches.copy()
    mask = corrupted.index > matches.index[500]
    corrupted.loc[mask, "reg_home"] = 9
    corrupted.loc[mask, "reg_away"] = 0
    feats_c = build_features(corrupted)
    cols = feature_columns(features)
    pd.testing.assert_frame_equal(
        features.iloc[:501][cols].reset_index(drop=True),
        feats_c.iloc[:501][cols].reset_index(drop=True),
        check_dtype=False,
    )


def test_first_appearance_has_no_form(matches, features):
    """A club's first-ever UCL match must have NaN form features."""
    first_idx = features.index[0]
    row = features.loc[first_idx]
    assert pd.isna(row["home_ppg_5"]) or features["home_matches_played"].iloc[0] > 0
    # find a genuine first-appearance row: home club with 0 prior matches
    zero_prior = features[features["home_matches_played"] == 0]
    assert len(zero_prior) > 0
    assert zero_prior["home_ppg_5"].isna().all()
    assert zero_prior["home_ppg_10"].isna().all()


def test_elo_is_pre_match(matches):
    """Elo before a club's first match equals the initial rating."""
    elo = compute_elo_before(matches)
    first_home = matches.iloc[0]["home_club"]
    # first match of season 2011-12 matchday 1: both teams at 1500
    assert elo.iloc[0]["elo_home_before"] == 1500.0
    assert elo.iloc[0]["elo_away_before"] == 1500.0


def test_rest_days_nonnegative(features):
    rd = features[["home_rest_days", "away_rest_days"]].dropna()
    assert (rd >= 0).all().all()


def test_no_target_columns_in_features(features):
    """Feature columns must exclude targets and post-match information."""
    # The feature_columns() function now has an explicit allowlist
    fcols = feature_columns(features)
    banned = {"outcome", "reg_home", "reg_away", "season", "stage_category"}
    for col in banned:
        assert col not in fcols, f"Target column {col} found in feature columns"
    # Also ensure identifiers are excluded
    assert "match_id" not in fcols
    assert "date" not in fcols


def test_feature_matrix_shape(features, matches):
    assert len(features) == len(matches)
    assert features["match_id"].is_unique


def test_feature_columns_allowlist():
    """Test that feature_columns() properly excludes all banned columns."""
    from ucl_predictor.features.build import feature_columns
    import pandas as pd

    # Create a test DataFrame with all column types
    test_df = pd.DataFrame({
        "match_id": [1, 2],
        "date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
        "outcome": [0, 1],
        "reg_home": [2, 1],
        "reg_away": [1, 2],
        "season": ["2020-21", "2020-21"],
        "stage_category": ["group_stage", "group_stage"],
        "elo_home": [1500, 1510],
        "elo_away": [1500, 1490],
        "home_ppg_5": [1.5, 1.8],
    })

    fcols = feature_columns(test_df)
    banned = {"match_id", "date", "outcome", "reg_home", "reg_away",
              "season", "stage_category"}
    for col in banned:
        assert col not in fcols, f"Column {col} should be excluded from features"
    # Feature columns should be present
    assert "elo_home" in fcols
    assert "elo_away" in fcols
    assert "home_ppg_5" in fcols
