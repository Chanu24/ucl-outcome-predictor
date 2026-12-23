"""Model explainability: SHAP, permutation importance, feature ablation.

This module provides tools to understand which features drive predictions,
quantify feature group contributions, and detect when models rely on specific
information streams (team strength vs form vs context).

Temporal leakage warning: SHAP values computed on a test set are valid for
interpretation but must not be used for feature selection. All feature
selection decisions must be made on walk-forward validation folds only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Callable, Sequence, Dict, List, Tuple, Any
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss, accuracy_score


def permutation_importance_scores(
    model: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    metric: Callable = log_loss,
    n_repeats: int = 10,
    random_state: int = 42,
    greater_is_better: bool = False,
) -> pd.DataFrame:
    """Compute permutation importance for all features.

    Parameters
    ----------
    model : fitted model with predict_proba method
    X : feature DataFrame (no identifiers)
    y : true labels (0=home, 1=draw, 2=away)
    metric : scoring function; defaults to log_loss (lower is better)
    n_repeats : number of permutations per feature
    random_state : random seed
    greater_is_better : if True, higher metric is better; for log_loss use False

    Returns
    -------
    DataFrame with columns: feature, importance, std
    """
    baseline = metric(y, model.predict_proba(X))
    importances = {}
    stds = {}
    rng = np.random.default_rng(random_state)

    for col in X.columns:
        scores = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[col] = rng.permutation(X_perm[col].values)
            perm_score = metric(y, model.predict_proba(X_perm))
            if greater_is_better:
                # importance = drop in score when feature is shuffled
                scores.append(baseline - perm_score)
            else:
                # importance = increase in loss when feature is shuffled
                scores.append(perm_score - baseline)
        importances[col] = np.mean(scores)
        stds[col] = np.std(scores)

    result = pd.DataFrame({
        "feature": list(importances.keys()),
        "importance": list(importances.values()),
        "std": list(stds.values())
    }).sort_values("importance", ascending=False)
    return result


def feature_ablation(
    model_factory: Callable,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    feature_groups: Dict[str, List[str]],
    metric: Callable = log_loss,
) -> pd.DataFrame:
    """Ablation study: train models with feature groups removed one at a time.

    Parameters
    ----------
    model_factory : callable that returns a fresh, unfitted model
    X_train, y_train : training data
    X_val, y_val : validation data
    feature_groups : dict mapping group name to list of feature columns
    metric : evaluation metric (log_loss by default)

    Returns
    -------
    DataFrame with columns: group_removed, metric, delta_from_full
    """
    all_features = list(X_train.columns)
    results = []

    # Full model baseline
    full_model = model_factory()
    full_model.fit(X_train[all_features], y_train)
    full_score = metric(y_val, full_model.predict_proba(X_val[all_features]))
    results.append({"group_removed": "none", "metric": full_score, "delta_from_full": 0.0})

    for group_name, cols in feature_groups.items():
        if not all(c in all_features for c in cols):
            # Some columns may not exist in the dataset
            cols = [c for c in cols if c in all_features]
            if not cols:
                continue

        reduced_features = [c for c in all_features if c not in cols]
        if not reduced_features:
            # All features would be removed; skip
            continue

        model = model_factory()
        model.fit(X_train[reduced_features], y_train)
        score = metric(y_val, model.predict_proba(X_val[reduced_features]))
        delta = score - full_score
        results.append({"group_removed": group_name, "metric": score, "delta_from_full": delta})

    return pd.DataFrame(results).sort_values("delta_from_full", ascending=False)


def shap_values_for_model(
    model: Any,
    X: pd.DataFrame,
    background_sample_size: int = 100,
    random_state: int = 42,
) -> Tuple[Any, np.ndarray]:
    """Compute SHAP values for tree-based models (RF, XGBoost).

    Uses TreeExplainer which is exact for trees and fast.

    Parameters
    ----------
    model : fitted sklearn RandomForest or XGBoost model
    X : feature DataFrame
    background_sample_size : number of background samples for TreeExplainer
    random_state : random seed

    Returns
    -------
    (explainer, shap_values) where shap_values has shape (n_samples, n_features)
    """
    try:
        import shap
    except ImportError:
        raise ImportError("shap is required; install with: pip install shap")

    # Sample background data for TreeExplainer
    if X.shape[0] > background_sample_size:
        background = shap.sample(X, background_sample_size, random_state=random_state)
    else:
        background = X

    explainer = shap.TreeExplainer(model, data=background)
    shap_values = explainer.shap_values(X)
    return explainer, shap_values


def shap_values_linear(
    model: Any,
    X: pd.DataFrame,
) -> Tuple[Any, np.ndarray]:
    """Compute SHAP values for linear models (logistic regression).

    Uses LinearExplainer which is exact for linear models.

    Parameters
    ----------
    model : fitted sklearn linear model (e.g., LogisticRegression)
    X : feature DataFrame

    Returns
    -------
    (explainer, shap_values) where shap_values has shape (n_samples, n_features)
    """
    try:
        import shap
    except ImportError:
        raise ImportError("shap is required; install with: pip install shap")

    explainer = shap.LinearExplainer(model, X)
    shap_values = explainer.shap_values(X)
    return explainer, shap_values


def summarize_shap_by_feature(shap_values: np.ndarray, feature_names: List[str]) -> pd.DataFrame:
    """Summarize SHAP values: mean absolute importance per feature.

    Parameters
    ----------
    shap_values : array of shape (n_samples, n_features) or (n_classes, n_samples, n_features)
    feature_names : list of feature names

    Returns
    -------
    DataFrame with columns: feature, mean_abs_shap, mean_shap
    """
    if shap_values.ndim == 3:
        # Multi-class: average absolute values over classes
        shap_abs = np.abs(shap_values).mean(axis=0)  # (n_samples, n_features)
        mean_abs = shap_abs.mean(axis=0)  # (n_features,)
        mean_raw = shap_values.mean(axis=(0, 1))  # mean over classes and samples (n_features,)
    else:
        shap_abs = np.abs(shap_values)
        mean_abs = shap_abs.mean(axis=0)
        mean_raw = shap_values.mean(axis=0)

    # Ensure shape matches feature count
    if len(mean_abs) != len(feature_names):
        raise ValueError(f"Shape mismatch: mean_abs has {len(mean_abs)} features but {len(feature_names)} names")

    return pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs,
        "mean_shap": mean_raw
    }).sort_values("mean_abs_shap", ascending=False)


# Standard feature groups for ablation studies
STAGE_CATEGORIES = [
    "league_phase", "playoff", "group_stage",
    "round_of_16", "quarterfinal", "semifinal", "final",
]

FEATURE_GROUPS = {
    "elo": ["elo_home", "elo_away", "elo_diff"],
    "career_stats": [
        "home_matches_played", "away_matches_played",
        "home_win_pct_career", "away_win_pct_career"
    ],
    "form_5": [
        "home_ppg_5", "home_gf_avg_5", "home_ga_avg_5",
        "home_win_pct_5", "home_clean_pct_5",
        "away_ppg_5", "away_gf_avg_5", "away_ga_avg_5",
        "away_win_pct_5", "away_clean_pct_5"
    ],
    "form_10": [
        "home_ppg_10", "home_gf_avg_10", "home_ga_avg_10",
        "home_win_pct_10", "home_clean_pct_10",
        "away_ppg_10", "away_gf_avg_10", "away_ga_avg_10",
        "away_win_pct_10", "away_clean_pct_10"
    ],
    "rest_days": ["home_rest_days", "away_rest_days"],
    "head_to_head": ["h2h_home_wins", "h2h_away_wins", "h2h_draws", "h2h_meetings"],
    "stage": [f"stage_{cat}" for cat in STAGE_CATEGORIES],
    "format_flags": ["neutral_site", "is_swiss_era"],
}


def get_feature_groups(columns: Sequence[str]) -> Dict[str, List[str]]:
    """Return feature groups limited to columns present in the dataset."""
    return {
        name: [c for c in cols if c in columns]
        for name, cols in FEATURE_GROUPS.items()
    }
