"""Chronological walk-forward evaluation harness.

Splits are by season (never random). Expanding-window folds mimic deployment:
at prediction time only past results are available. The final held-out test
season is evaluated once, after model selection, and never used for tuning.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ucl_predictor.evaluation.metrics import full_metrics


def make_sklearn_model(kind: str, seed: int = 42):
    """Instantiate a tree/linear sklearn-style model pipeline."""
    if kind == "logreg":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=seed),
        )
    if kind == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=400, max_depth=12, min_samples_leaf=5,
                class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
            ),
        )
    if kind == "xgboost":
        from xgboost import XGBClassifier

        return make_pipeline(
            SimpleImputer(strategy="median"),
            XGBClassifier(
                n_estimators=400, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                objective="multi:softprob", num_class=3,
                eval_metric="mlogloss", random_state=seed, n_jobs=-1,
            ),
        )
    raise ValueError(f"Unknown sklearn-style model: {kind}")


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


def predict_proba_model(model_kind: str, model, Xva: pd.DataFrame,
                        feature_cols: list[str]) -> np.ndarray:
    """Unified predict_proba across model families."""
    if model_kind == "poisson":
        return model.predict_proba(Xva[feature_cols])
    if model_kind == "elo":
        from ucl_predictor.models.baselines import EloModel

        return EloModel().predict_proba(Xva["elo_diff"].to_numpy())
    if model_kind.startswith("frequency"):
        if model_kind == "frequency_by_stage":
            return model.predict_proba(Xva["stage_category"])
        return model.predict_proba(n_rows=len(Xva))
    proba = model.predict_proba(Xva[feature_cols])
    return np.asarray(proba)


def fit_model(model_kind: str, Xtr: pd.DataFrame, ytr: np.ndarray,
              feature_cols: list[str], seed: int = 42,
              home_goals: np.ndarray | None = None,
              away_goals: np.ndarray | None = None):
    """Fit any supported model kind; returns a predict_proba-capable object."""
    if model_kind == "poisson":
        from ucl_predictor.models.poisson import PoissonGoalModel

        model = PoissonGoalModel()
        model.fit(Xtr[feature_cols], home_goals, away_goals)
        return model
    if model_kind == "elo":
        from ucl_predictor.models.baselines import EloModel

        return EloModel()
    if model_kind.startswith("frequency"):
        from ucl_predictor.models.baselines import FrequencyModel

        model = FrequencyModel(by_stage=(model_kind == "frequency_by_stage"))
        stages = Xtr["stage_category"] if model_kind == "frequency_by_stage" else None
        model.fit(ytr, stages)
        return model
    model = make_sklearn_model(model_kind, seed=seed)
    model.fit(Xtr[feature_cols], ytr)
    return model


def evaluate_split(model_kind: str, Xtr: pd.DataFrame, ytr: np.ndarray,
                   Xva: pd.DataFrame, yva: np.ndarray,
                   feature_cols: list[str], seed: int = 42,
                   home_goals: np.ndarray | None = None,
                   away_goals: np.ndarray | None = None) -> tuple[dict, np.ndarray]:
    """Fit one model on a split; return (metrics, val probabilities)."""
    model = fit_model(model_kind, Xtr, ytr, feature_cols, seed,
                      home_goals=home_goals, away_goals=away_goals)
    proba = predict_proba_model(model_kind, model, Xva, feature_cols)
    proba = np.asarray(proba, dtype=float)
    if proba.ndim == 1:
        proba = np.eye(3)[proba.astype(int)]
    proba = np.clip(proba, 1e-12, None)
    proba /= proba.sum(axis=1, keepdims=True)
    return full_metrics(np.asarray(yva), proba), proba
