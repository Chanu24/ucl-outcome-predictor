"""Leakage tests for the feature pipeline.

Strategy: features of early fixtures must be identical whether or not later
results exist, and must not react when later or same-day results are changed.
"""

import numpy as np
import pandas as pd
import pytest

from ucl_predictor import util
from ucl_predictor.data.process import check_chronology, is_neutral_site
from ucl_predictor.features.build import (
    BASE_FEATURES,
    DOMESTIC_FEATURES,
    build_domestic_features,
    build_features,
    feature_columns,
)
from ucl_predictor.models.elo import compute_elo_before


def _processed(name):
    path = util.project_path("data", "processed", name)
    if not path.exists():
        pytest.skip(f"{name} not built")
    return pd.read_parquet(path)


@pytest.fixture(scope="module")
def matches():
    return _processed("matches_clean.parquet")


@pytest.fixture(scope="module")
def domestic():
    return _processed("domestic.parquet")


@pytest.fixture(scope="module")
def features(matches, domestic):
    return build_features(matches, domestic)


def _same(a, b, n):
    cols = BASE_FEATURES + DOMESTIC_FEATURES
    pd.testing.assert_frame_equal(a.iloc[:n][cols].reset_index(drop=True),
                                  b.iloc[:n][cols].reset_index(drop=True), check_dtype=False)


def test_truncation_invariance(features, matches, domestic):
    n = 1100
    cutoff = matches["date"].iloc[n - 1]
    _same(features, build_features(matches.iloc[:n], domestic[domestic["date"] < cutoff]), n)


def test_same_day_and_later_results_do_not_change_features(features, matches, domestic):
    n = 1100
    cutoff = matches["date"].iloc[n - 1]
    first_that_day = int((matches["date"] < cutoff).sum())
    m, d = matches.copy(), domestic.copy()
    m.loc[m["date"] >= cutoff, ["reg_home", "reg_away"]] = [9, 0]
    d.loc[d["date"] >= cutoff, ["reg_home", "reg_away"]] = [9, 0]
    corrupted = build_features(m, d)
    _same(features, corrupted, n)
    assert first_that_day < n  # the cutoff day itself was covered
    # The check has teeth: later features do react to the corruption.
    assert not np.allclose(features["xelo_diff"].iloc[n + 200:], corrupted["xelo_diff"].iloc[n + 200:])


def test_domestic_features_by_hand():
    cols = ["date", "home_club", "away_club", "reg_home", "reg_away"]
    ucl = pd.DataFrame([["2020-01-10", "A", "X", 1, 0]], columns=cols).assign(neutral_site=False)
    dom = pd.DataFrame([["2020-01-01", "A", "B", 2, 0], ["2020-01-05", "B", "A", 1, 1],
                        ["2020-01-10", "A", "B", 0, 9]], columns=cols).assign(league="en.1")
    for frame in (ucl, dom):
        frame["date"] = pd.to_datetime(frame["date"])
    f = build_domestic_features(ucl, dom).iloc[0]
    assert f["home_dom_ppg_10"] == 2.0 and f["home_dom_gd_10"] == 1.0  # same-day 0-9 ignored
    assert f["home_rest_all"] == 5
    assert f["xelo_home"] > 1500 and f["home_adj_form_10"] > 0
    assert f["xelo_away"] == 1500 and f["away_dom_covered"] == 0 and np.isnan(f["away_dom_ppg_10"])


def test_first_appearance_has_no_form(features):
    first = features[features["home_matches_played"] == 0]
    assert len(first) > 0
    assert first[["home_ppg_5", "home_ppg_10"]].isna().all().all()


def test_elo_is_pre_match(matches):
    elo = compute_elo_before(matches)
    assert elo.iloc[0]["elo_home_before"] == elo.iloc[0]["elo_away_before"] == 1500.0


def test_rest_days_nonnegative(features):
    rest = features[["home_rest_days", "away_rest_days", "home_rest_all", "away_rest_all"]]
    assert ((rest >= 0) | rest.isna()).all().all()


def test_feature_allowlist_is_exact(features, matches):
    """Every allowed column is built, and nothing else can become an input."""
    assert feature_columns(features) == BASE_FEATURES + DOMESTIC_FEATURES
    merged = matches.merge(features, on="match_id", suffixes=("_m", ""))
    merged["rogue_post_match_stat"] = 1
    assert feature_columns(merged) == BASE_FEATURES + DOMESTIC_FEATURES
    banned = {"outcome", "reg_home", "reg_away", "ft_home", "ft_away", "ht_home", "ht_away",
              "goal_diff", "total_goals", "went_to_aet", "pen_home", "pen_away", "match_id", "date"}
    assert banned.isdisjoint(BASE_FEATURES + DOMESTIC_FEATURES)


def test_every_registered_model_uses_allowed_columns():
    from ucl_predictor.evaluation.walkforward import MODELS

    allowed = set(BASE_FEATURES + DOMESTIC_FEATURES) | {"stage_category"}
    for name, (_, cols) in MODELS.items():
        assert set(cols) <= allowed, name


def test_no_feature_reproduces_the_outcome(features, matches):
    """A leaked result shows up as an implausibly strong single feature."""
    goal_diff = matches.sort_values(["date", "match_id"])["goal_diff"].reset_index(drop=True)
    assert features[BASE_FEATURES + DOMESTIC_FEATURES].corrwith(goal_diff).abs().max() < 0.7


def test_covid_season_dates_and_venues(matches):
    """Regression: August 2020 knockouts were dated August 2019 in v1."""
    s = matches[matches["season"] == "2019-20"]
    assert s["date"].max() == pd.Timestamp("2020-08-23")
    lisbon = s[s["stage_category"].isin(["quarterfinal", "semifinal", "final"])]
    assert len(lisbon) == 7 and lisbon["neutral_site"].all()
    assert not s[s["stage_category"] == "round_of_16"]["neutral_site"].any()
    assert matches[matches["season"] == "2020-21"]["neutral_site"].sum() == 8  # 7 relocated + final


def test_check_chronology_rejects_misdated_knockout(matches):
    bad = matches.copy()
    row = bad[(bad["season"] == "2019-20") & (bad["stage_category"] == "final")].index
    bad.loc[row, "date"] = pd.Timestamp("2019-08-23")
    with pytest.raises(ValueError):
        check_chronology(bad)


def test_ordinary_match_is_not_neutral():
    row = pd.Series({"season": "2020-21", "stage_category": "semifinal",
                     "home_club": "Chelsea", "away_club": "Real Madrid"})
    assert not is_neutral_site(row)


def test_domestic_club_counts_and_dates(domestic):
    counts = domestic.groupby(["league", "season"])["home_club"].nunique()
    assert counts.isin([18, 20]).all()  # an unmapped alias would add a club
    long = pd.concat([domestic[["date", c]].set_axis(["date", "club"], axis=1)
                      for c in ("home_club", "away_club")])
    assert not long.duplicated().any()
