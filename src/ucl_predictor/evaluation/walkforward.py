"""Chronological evaluation: model registry, fitting and season folds.

Splits are by season, never random. Each fold trains on every season before
the one it predicts, as in deployment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ucl_predictor.features.build import BASE_FEATURES, DOMESTIC_FEATURES
from ucl_predictor.models import poisson
from ucl_predictor.models.baselines import EloModel, FrequencyModel

ALL_FEATURES = BASE_FEATURES + DOMESTIC_FEATURES

# name -> (kind, features). "_dom" adds the domestic feature group to the same
# learner, so each pair isolates the value of domestic data.
MODELS: dict[str, tuple[str, list[str]]] = {
    "frequency": ("frequency", []),
    "frequency_by_stage": ("frequency_by_stage", ["stage_category"]),
    "elo": ("elo", ["elo_diff", "neutral_site"]),
    "elo_logit": ("logreg", ["elo_diff", "neutral_site"]),
    "xelo_logit": ("logreg", ["xelo_diff", "neutral_site"]),
    "logreg": ("logreg", BASE_FEATURES),
    "logreg_dom": ("logreg", ALL_FEATURES),
    "poisson": ("poisson", poisson.BASE),
    "poisson_dom": ("poisson", poisson.WITH_DOMESTIC),
    "random_forest": ("random_forest", BASE_FEATURES),
    "random_forest_dom": ("random_forest", ALL_FEATURES),
    "xgboost": ("xgboost", BASE_FEATURES),
    "xgboost_dom": ("xgboost", ALL_FEATURES),
}


def _xgb(seed: int, **kwargs):
    from xgboost import XGBClassifier

    return XGBClassifier(max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         objective="multi:softprob", eval_metric="mlogloss",
                         random_state=seed, n_jobs=-1, **kwargs)


def fit_model(name: str, train: pd.DataFrame, seed: int = 42,
              features: list[str] | None = None):
    """Fit a registered model; ``features`` overrides its columns (ablation)."""
    kind, cols = MODELS[name]
    cols = features if features is not None else cols
    y = train["outcome"].to_numpy()
    if kind == "poisson":
        return poisson.PoissonGoalModel(cols).fit(train, train["reg_home"], train["reg_away"])
    if kind == "elo":
        return EloModel()
    if kind.startswith("frequency"):
        by_stage = kind == "frequency_by_stage"
        return FrequencyModel(by_stage).fit(y, train["stage_category"] if by_stage else None)
    if kind == "logreg":
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=2000))
    elif kind == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        # No class weights: reweighting draws would distort the probabilities
        # that log-loss scores.
        model = make_pipeline(SimpleImputer(strategy="median"),
                              RandomForestClassifier(n_estimators=400, max_depth=12,
                                                     min_samples_leaf=5, n_jobs=-1,
                                                     random_state=seed))
    else:
        # The number of trees is chosen on the last training season only.
        inner = train["season"] == train["season"].max()
        probe = _xgb(seed, n_estimators=400, early_stopping_rounds=30)
        probe.fit(train.loc[~inner, cols], y[~inner],
                  eval_set=[(train.loc[inner, cols], y[inner])], verbose=False)
        model = _xgb(seed, n_estimators=probe.best_iteration + 1)
    return model.fit(train[cols], y)


def predict_model(name: str, model, X: pd.DataFrame,
                  features: list[str] | None = None) -> np.ndarray:
    """(n, 3) probabilities for home win, draw, away win."""
    kind, cols = MODELS[name]
    if kind == "elo":
        return model.predict_proba(X["elo_diff"], X["neutral_site"])
    if kind == "frequency":
        return model.predict_proba(n_rows=len(X))
    if kind == "frequency_by_stage":
        return model.predict_proba(X["stage_category"])
    if kind == "poisson":
        return model.predict_proba(X)
    return model.predict_proba(X[features if features is not None else cols])


def season_folds(all_seasons: list[str], val_seasons: list[str],
                 min_train: int = 3) -> list[tuple[list[str], str]]:
    """Expanding-window folds: for each val season, train on all earlier ones."""
    ordered = sorted(set(all_seasons))
    folds = []
    for v in sorted(val_seasons):
        tr = [s for s in ordered if s < v]
        if len(tr) >= min_train:
            folds.append((tr, v))
    return folds


def out_of_fold(name: str, df: pd.DataFrame, val_seasons: list[str], seed: int = 42,
                features: list[str] | None = None) -> pd.DataFrame:
    """Walk-forward predictions of one model, one row per validation match."""
    parts = []
    for train_seasons, val_season in season_folds(list(df["season"]), val_seasons):
        train, val = df[df["season"].isin(train_seasons)], df[df["season"] == val_season]
        proba = predict_model(name, fit_model(name, train, seed, features), val, features)
        parts.append(prediction_frame(name, val, proba))
    return pd.concat(parts, ignore_index=True)


def prediction_frame(name: str, X: pd.DataFrame, proba: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({
        "match_id": X["match_id"].values, "date": X["date"].values,
        "season": X["season"].values, "stage_category": X["stage_category"].values,
        "model": name, "y_true": X["outcome"].values,
        "p_home": proba[:, 0], "p_draw": proba[:, 1], "p_away": proba[:, 2],
    })
