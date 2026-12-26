"""Predictions for the dashboard.

Upcoming fixtures: a synthetic row is appended to the history and passed
through the same feature builder, then scored by the deployment models.
Past matches: only stored out-of-sample predictions are returned, because the
deployment models were trained on those matches.
"""

from __future__ import annotations

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from ucl_predictor import util
from ucl_predictor.evaluation.walkforward import predict_model
from ucl_predictor.features.build import build_features, club_states

OUTCOMES = ["Home win", "Draw", "Away win"]


@lru_cache
def load_table(name: str) -> pd.DataFrame:
    """A processed table: matches_clean, domestic or features."""
    return pd.read_parquet(util.project_path("data", "processed", f"{name}.parquet"))


@lru_cache
def load_deployment() -> dict:
    return joblib.load(util.project_path("models", "deployment.joblib"))


@lru_cache
def current_club_states() -> pd.DataFrame:
    return club_states(load_table("matches_clean"), load_table("domestic"))


def fixture_features(home: str, away: str, date: pd.Timestamp, stage: str,
                     neutral: bool) -> pd.DataFrame:
    """One-row feature frame using only results before ``date``."""
    date = pd.Timestamp(date)
    matches = load_table("matches_clean")
    known = set(matches["home_club"]) | set(matches["away_club"])
    if home == away or not {home, away} <= known:
        raise ValueError(f"Need two different known clubs, got {home!r} and {away!r}")
    fixture = pd.DataFrame([{
        "match_id": matches["match_id"].max() + 1, "date": date,
        "home_club": home, "away_club": away, "stage_category": stage, "neutral_site": neutral,
        "season_start_year": date.year - (date.month < 7),
        "reg_home": 0, "reg_away": 0,  # replayed after the features are read
    }])
    past = matches.loc[matches["date"] < date, fixture.columns]
    return build_features(pd.concat([past, fixture], ignore_index=True), load_table("domestic")).tail(1)


def predict_fixture(home: str, away: str, date: pd.Timestamp, stage: str = "league_phase",
                    neutral: bool = False) -> dict:
    """Probabilities per model, 90% parameter intervals, expected goals, score grid."""
    bundle = load_deployment()
    if pd.Timestamp(date) <= bundle["trained_through"]:
        raise ValueError("Models were trained on this period; use past_predictions()")
    X = fixture_features(home, away, date, stage, neutral)
    main = bundle["models"]["poisson_dom"]
    lam_home, lam_away = main.predict_lambdas(X)
    boot = np.vstack([m.predict_proba(X) for m in bundle["bootstrap"]])
    return {
        "features": X.iloc[0],
        "probs": pd.DataFrame({name: predict_model(name, m, X)[0]
                               for name, m in bundle["models"].items()}, index=OUTCOMES).T,
        "interval": np.percentile(boot, [5, 95], axis=0),
        "expected_goals": (float(lam_home[0]), float(lam_away[0])),
        "score_grid": main.score_grid(X)[0],
    }


@lru_cache
def past_predictions() -> pd.DataFrame:
    """Every stored out-of-sample prediction with clubs and regulation score."""
    metrics = util.project_path("reports", "metrics")
    preds = pd.concat([pd.read_csv(metrics / f, parse_dates=["date"]) for f in
                       ("walkforward_oof_predictions.csv", "test_predictions.csv")
                       if (metrics / f).exists()])
    return preds.merge(load_table("matches_clean")[
        ["match_id", "home_club", "away_club", "reg_home", "reg_away"]], on="match_id")
