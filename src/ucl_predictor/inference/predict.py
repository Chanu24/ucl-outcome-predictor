"""Inference: predict outcomes for historical or hypothetical fixtures.

The feature pipeline is chronological, so a fixture's features are obtained
by appending a synthetic match row to the history and running the same
leakage-safe builder: the synthetic row is processed last on its date and
therefore sees only prior results.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ucl_predictor import util
from ucl_predictor.features.build import STAGE_CATEGORIES, build_features, feature_columns

MODELS_DIR = util.project_path("models")
CLASS_NAMES = ["Home win", "Draw", "Away win"]

_cache: dict[str, object] = {}


def load_matches() -> pd.DataFrame:
    if "matches" not in _cache:
        _cache["matches"] = pd.read_parquet(
            util.project_path("data", "processed", "matches_clean.parquet"))
    return _cache["matches"]


def load_features() -> pd.DataFrame:
    if "features" not in _cache:
        _cache["features"] = pd.read_parquet(
            util.project_path("data", "processed", "features.parquet"))
    return _cache["features"]


def load_analysis() -> pd.DataFrame:
    """Historical matches joined with features (for lookup/explorer)."""
    if "analysis" not in _cache:
        feats = load_features()
        matches = load_matches()[
            ["match_id", "date", "season", "stage_category", "outcome",
             "reg_home", "reg_away", "home_club", "away_club"]]
        df = matches.merge(feats, on=["match_id", "date"], how="left")
        _cache["analysis"] = df.sort_values(["date", "match_id"]).reset_index(drop=True)
    return _cache["analysis"]


def fixture_feature_row(home_club: str, away_club: str, date: pd.Timestamp,
                        stage_category: str = "league_phase",
                        neutral_site: bool = False) -> pd.Series:
    """Compute the pre-match feature vector for an arbitrary fixture."""
    matches = load_matches()
    max_id = int(matches["match_id"].max())
    synth = pd.DataFrame([{
        "match_id": max_id + 1,
        "season": _season_for_date(date),
        "date": pd.Timestamp(date),
        "home_club": home_club,
        "away_club": away_club,
        "reg_home": 0, "reg_away": 0,   # placeholder; never used as outcome
        "outcome": -1,
        "stage_category": stage_category,
        "neutral_site": int(neutral_site),
        "season_start_year": date.year if date.month >= 8 else date.year - 1,
        # columns required by build_features internals
        "home_team": home_club, "away_team": away_club,
        "stage": stage_category, "stage_round": None,
        "ft_home": 0, "ft_away": 0, "ht_home": 0, "ht_away": 0,
        "went_to_aet": False, "pen_home": np.nan, "pen_away": np.nan,
        "kickoff": "20:00", "home_cc": "", "away_cc": "",
        "source_file": "synthetic", "raw_line": "",
        "parse_warnings": [],
    }])
    hist = matches[matches["date"] < pd.Timestamp(date)].copy()
    combined = pd.concat([hist, synth], ignore_index=True)
    feats = build_features(combined)
    return feats.iloc[-1]


def _season_for_date(date: pd.Timestamp) -> str:
    y = date.year if date.month >= 8 else date.year - 1
    return f"{y}-{str((y + 1) % 100).zfill(2)}"


def predict_fixture(home_club: str, away_club: str, date: pd.Timestamp,
                    stage_category: str = "league_phase",
                    neutral_site: bool = False,
                    model_names: list[str] | None = None) -> dict:
    """Return outcome probabilities per available model plus scorelines."""
    feat = fixture_feature_row(home_club, away_club, date,
                               stage_category, neutral_site)
    fcols = [c for c in feature_columns(load_features()) if c in feat.index]

    out = {"features": feat, "models": {}}

    # Elo baseline
    from ucl_predictor.models.baselines import EloModel, FrequencyModel
    from ucl_predictor.models.elo import elo_probabilities

    elo_diff = float(feat["elo_diff"])
    out["models"]["elo"] = dict(zip(CLASS_NAMES, elo_probabilities(elo_diff)))

    # Trained Poisson model (with Dixon-Coles)
    poisson_path = MODELS_DIR / "poisson.joblib"
    if poisson_path.exists():
        model = joblib.load(poisson_path)
        Xm = _model_X(model, feat, fcols)
        proba = model.predict_proba(Xm)
        lh, la = model.predict_lambdas(Xm)
        out["models"]["poisson_dixon_coles"] = {
            "probs": dict(zip(CLASS_NAMES, proba[0])),
            "lambda_home": float(lh[0]), "lambda_away": float(la[0]),
            "scorelines": _top_scorelines(lh[0], la[0], model.rho),
        }
    return out


def _model_X(model, feat: pd.Series, fcols: list[str]) -> pd.DataFrame:
    """Feature DataFrame aligned to the model's expected columns."""
    cols = getattr(model, "_union_cols", None) or fcols
    row = {c: float(feat.get(c, np.nan)) for c in cols}
    return pd.DataFrame([row])


def _top_scorelines(lh: float, la: float, rho: float | None, top: int = 10) -> list[dict]:
    """Most likely scorelines from the Poisson grid (with DC adjustment)."""
    from scipy.stats import poisson

    from ucl_predictor.models.poisson import MAX_GOALS, PoissonGoalModel

    k = np.arange(MAX_GOALS + 1)
    ph = poisson.pmf(k, lh)
    pa = poisson.pmf(k, la)
    grid = np.outer(ph, pa)
    if rho is not None:
        tmp = PoissonGoalModel()
        tmp.rho = rho
        for (h, a) in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            grid[h, a] *= float(tmp._tau(h, a, np.array(lh), np.array(la), rho))
    flat = [(grid[i, j], i, j) for i in range(MAX_GOALS + 1) for j in range(MAX_GOALS + 1)]
    flat.sort(reverse=True)
    total = grid.sum()
    return [{"score": f"{i}-{j}", "prob": float(p / total)} for p, i, j in flat[:top]]
