"""Training and evaluation orchestrator.

Chronological protocol (no random splits anywhere):

1. Walk-forward backtest: expanding-window folds over seasons up to and
   including the validation season -- used for model selection.
2. Validation: train on seasons <= train_end (2023-24), evaluate on the
   validation season (2024-25).
3. Final test: the selected configuration is refit on seasons <= val
   (2024-25) and evaluated ONCE on the held-out test season (2025-26).
   Test results never feed back into model selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ucl_predictor import util
from ucl_predictor.evaluation.metrics import confusion_df, full_metrics
from ucl_predictor.evaluation.walkforward import (
    evaluate_split,
    fit_model,
    predict_proba_model,
    season_folds,
)
from ucl_predictor.features.build import feature_columns

CANDIDATE_MODELS = [
    "frequency",
    "frequency_by_stage",
    "elo",
    "logreg",
    "poisson",
    "random_forest",
    "xgboost",
]

# Seasons used for walk-forward validation (everything before the final test).
WALKFORWARD_VAL_SEASONS = [
    "2016-17", "2017-18", "2018-19", "2019-20",
    "2020-21", "2021-22", "2022-23", "2023-24", "2024-25",
]


def load_analysis_frame(cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    feats = pd.read_parquet(util.project_path(
        cfg["paths"]["processed_dir"], "features.parquet"))
    matches = pd.read_parquet(util.project_path(
        cfg["paths"]["processed_dir"], "matches_clean.parquet"))
    # season_start_year and neutral_site already exist as feature columns;
    # only stage_category is needed from matches for the stage baseline.
    keep = ["match_id", "date", "season", "stage_category",
            "outcome", "reg_home", "reg_away"]
    df = matches[keep].merge(feats, on=["match_id", "date"], how="left",
                             suffixes=("", "_f"))
    # de-duplicate season/neutral columns if both sides carried them
    for c in ["season", "season_start_year", "stage_category", "neutral_site"]:
        if f"{c}_f" in df.columns:
            df[c] = df[c].fillna(df[f"{c}_f"])
            df = df.drop(columns=[f"{c}_f"])
    df = df.sort_values(["date", "match_id"]).reset_index(drop=True)
    fcols = feature_columns(feats)
    return df, fcols


def _season_mask(df: pd.DataFrame, seasons: list[str] | str) -> pd.Series:
    seasons = [seasons] if isinstance(seasons, str) else seasons
    return df["season"].isin(seasons)


def run_walkforward(df: pd.DataFrame, fcols: list[str], seed: int) -> pd.DataFrame:
    """Expanding-window backtest for every candidate model."""
    records = []
    oof_frames = []
    pre_test_seasons = sorted(s for s in df["season"].unique() if s < "2025-26")
    folds = season_folds(pre_test_seasons, WALKFORWARD_VAL_SEASONS, min_train=3)
    for model_kind in CANDIDATE_MODELS:
        fold_metrics = []
        oof_parts = []
        for train_seasons, val_season in folds:
            tr = df[_season_mask(df, train_seasons)]
            va = df[df["season"] == val_season]
            if len(tr) < 50 or len(va) < 10:
                continue
            metrics, proba = evaluate_split(
                model_kind, tr, tr["outcome"].to_numpy(), va,
                va["outcome"].to_numpy(), fcols, seed=seed,
                home_goals=tr["reg_home"].to_numpy(),
                away_goals=tr["reg_away"].to_numpy(),
            )
            metrics["model"] = model_kind
            metrics["val_season"] = val_season
            metrics["n_train"] = len(tr)
            metrics["n_val"] = len(va)
            fold_metrics.append(metrics)
            oof_parts.append(pd.DataFrame({
                "match_id": va["match_id"].values,
                "season": va["season"].values,
                "model": model_kind,
                "y_true": va["outcome"].values,
                "p_home": proba[:, 0], "p_draw": proba[:, 1], "p_away": proba[:, 2],
            }))
        if fold_metrics:
            fm = pd.DataFrame(fold_metrics)
            agg = fm.drop(columns=["model", "val_season"]).mean().to_dict()
            agg.update({
                "model": model_kind,
                "folds": len(fm),
                "log_loss_std": float(fm["log_loss"].std()),
                "accuracy_std": float(fm["accuracy"].std()),
            })
            records.append(agg)
            oof_frames.append(pd.concat(oof_parts, ignore_index=True))
            print(f"[walkforward] {model_kind}: mean log_loss="
                  f"{agg['log_loss']:.4f} acc={agg['accuracy']:.4f} "
                  f"({len(fm)} folds)")
    summary = pd.DataFrame(records).sort_values("log_loss")
    oof = pd.concat(oof_frames, ignore_index=True) if oof_frames else pd.DataFrame()
    return summary, oof


def run_final_evaluation(df: pd.DataFrame, fcols: list[str], cfg: dict,
                         best_model: str, seed: int) -> dict:
    """Train selected model on <=val season, evaluate once on test season."""
    ev = cfg["evaluation"]
    train_end, val_season, test_season = (
        ev["train_end_season"], ev["val_season"], ev["test_season"])
    train_seasons = sorted(s for s in df["season"].unique() if s <= val_season)
    tr = df[_season_mask(df, train_seasons)]
    va = df[df["season"] == val_season]
    te = df[df["season"] == test_season]

    results = {}
    # Validation metrics for the selected model (train <= train_end only)
    tr_pre = df[df["season"] <= train_end]
    m_val, p_val = evaluate_split(
        best_model, tr_pre, tr_pre["outcome"].to_numpy(), va,
        va["outcome"].to_numpy(), fcols, seed=seed,
        home_goals=tr_pre["reg_home"].to_numpy(),
        away_goals=tr_pre["reg_away"].to_numpy())
    results["validation"] = m_val

    # Final: refit through validation season, test once.
    model = fit_model(best_model, tr, tr["outcome"].to_numpy(), fcols, seed,
                      home_goals=tr["reg_home"].to_numpy(),
                      away_goals=tr["reg_away"].to_numpy())
    p_te = predict_proba_model(best_model, model, te, fcols)
    p_te = np.clip(np.asarray(p_te, dtype=float), 1e-12, None)
    p_te /= p_te.sum(axis=1, keepdims=True)
    results["test"] = full_metrics(te["outcome"].to_numpy(), p_te)
    results["_test_frame"] = pd.DataFrame({
        "match_id": te["match_id"].values, "season": te["season"].values,
        "stage_category": te["stage_category"].values,
        "y_true": te["outcome"].values,
        "p_home": p_te[:, 0], "p_draw": p_te[:, 1], "p_away": p_te[:, 2],
    })
    results["_model"] = model
    results["_train_frame"] = tr
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate UCL models")
    parser.add_argument("--config", default=None)
    parser.add_argument("--models", default=None,
                        help="Comma-separated subset of candidates")
    parser.add_argument("--skip-walkforward", action="store_true")
    args = parser.parse_args(argv)

    cfg = util.load_config(args.config)
    seed = int(cfg.get("modeling", {}).get("random_seed", 42))
    df, fcols = load_analysis_frame(cfg)
    print(f"Analysis frame: {df.shape}, {len(fcols)} features")

    metrics_dir = util.project_path(cfg["paths"]["metrics_dir"])
    models_dir = util.project_path(cfg["paths"]["models_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    global CANDIDATE_MODELS
    if args.models:
        CANDIDATE_MODELS = args.models.split(",")

    if not args.skip_walkforward:
        wf_summary, oof = run_walkforward(df, fcols, seed)
        wf_summary.to_csv(metrics_dir / "walkforward_summary.csv", index=False)
        oof.to_csv(metrics_dir / "walkforward_oof_predictions.csv", index=False)
        print("\nWalk-forward summary:")
        print(wf_summary[["model", "log_loss", "accuracy", "macro_f1", "brier"]]
              .to_string(index=False))
        best_model = wf_summary.iloc[0]["model"]
    else:
        best_model = "logreg"

    print(f"\nSelected model (walk-forward log-loss): {best_model}")
    final = run_final_evaluation(df, fcols, cfg, best_model, seed)

    val_df = pd.DataFrame([final["validation"]])
    test_df = pd.DataFrame([final["test"]])
    val_df.to_csv(metrics_dir / "validation_metrics.csv", index=False)
    test_df.to_csv(metrics_dir / "test_metrics.csv", index=False)
    final["_test_frame"].to_csv(metrics_dir / "test_predictions.csv", index=False)

    # Confusion matrix on test
    y_true = final["_test_frame"]["y_true"].to_numpy()
    y_pred = final["_test_frame"][["p_home", "p_draw", "p_away"]].to_numpy().argmax(axis=1)
    cm = confusion_df(y_true, y_pred)
    cm.to_csv(metrics_dir / "test_confusion_matrix.csv")

    # Persist the selected model (sklearn/poisson only; baselines are trivial)
    if best_model not in {"frequency", "frequency_by_stage", "elo"}:
        joblib.dump(final["_model"], models_dir / f"{best_model}.joblib")
        print(f"Saved model -> {models_dir / (best_model + '.joblib')}")

    print("\nValidation metrics:", json.dumps(final["validation"], indent=2))
    print("\nTEST metrics (held-out 2025-26):", json.dumps(final["test"], indent=2))
    print("\nConfusion matrix (test):")
    print(cm.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
