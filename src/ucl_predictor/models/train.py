"""Training and evaluation orchestrator. See docs/protocol.md.

    python -m ucl_predictor.models.train               # walk-forward + deployment fit
    python -m ucl_predictor.models.train --final-test  # also score 2025-26

Development uses walk-forward folds over 2016-17 to 2024-25. The 2025-26
season is scored only with --final-test and never influences selection.
"""

from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from ucl_predictor import util
from ucl_predictor.evaluation.metrics import PROBS, confusion_df, full_metrics
from ucl_predictor.evaluation.walkforward import (
    MODELS,
    fit_model,
    out_of_fold,
    predict_model,
    prediction_frame,
)

N_BOOTSTRAP_FITS = 200


def load_analysis_frame(cfg: dict) -> pd.DataFrame:
    """Matches joined with features, in date order."""
    processed = util.project_path(cfg["paths"]["processed_dir"])
    matches = pd.read_parquet(processed / "matches_clean.parquet")
    keep = ["match_id", "season", "stage_category", "home_club", "away_club",
            "outcome", "reg_home", "reg_away"]
    df = matches[keep].merge(pd.read_parquet(processed / "features.parquet"),
                             on="match_id", validate="one_to_one")
    return df.sort_values(["date", "match_id"]).reset_index(drop=True)


def development_split(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """Every season before the test season, and the walk-forward seasons."""
    ev = cfg["evaluation"]
    dev = df[df["season"] < ev["test_season"]]
    return dev, util.season_range(ev["walkforward_first_season"], ev["val_season"])


def summarise(preds: pd.DataFrame) -> pd.DataFrame:
    """Mean of per-season metrics for each model, best log-loss first."""
    rows = [{"model": m, "season": s, "n": len(g), **full_metrics(g["y_true"].to_numpy(), g[PROBS].to_numpy())}
            for (m, s), g in preds.groupby(["model", "season"])]
    by_season = pd.DataFrame(rows)
    out = by_season.drop(columns="season").groupby("model").mean()
    out["log_loss_std"] = by_season.groupby("model")["log_loss"].std()
    return out.sort_values("log_loss").reset_index()


def fit_deployment(df: pd.DataFrame, seed: int) -> dict:
    """Models for the dashboard, fitted on every completed match.

    ``bootstrap`` holds Poisson models refitted on resampled matches; their
    spread shows parameter uncertainty only, not match randomness.
    """
    names = ["poisson", "poisson_dom", "elo_logit", "xelo_logit", "logreg_dom"]
    rng = np.random.default_rng(seed)
    boot = [fit_model("poisson_dom", df.iloc[rng.integers(0, len(df), len(df))])
            for _ in range(N_BOOTSTRAP_FITS)]
    return {"models": {n: fit_model(n, df, seed) for n in names}, "bootstrap": boot,
            "trained_through": df["date"].max(), "n_matches": len(df)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate UCL models")
    parser.add_argument("--config", default=None)
    parser.add_argument("--final-test", action="store_true",
                        help="Also score the held-out test season")
    args = parser.parse_args(argv)

    cfg = util.load_config(args.config)
    seed = cfg["modeling"]["random_seed"]
    df = load_analysis_frame(cfg)
    dev, val_seasons = development_split(df, cfg)
    metrics_dir = util.project_path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    oof = pd.concat([out_of_fold(m, dev, val_seasons, seed) for m in MODELS], ignore_index=True)
    oof.to_csv(metrics_dir / "walkforward_oof_predictions.csv", index=False, float_format="%.6f")
    summary = summarise(oof)
    summary.to_csv(metrics_dir / "walkforward_summary.csv", index=False, float_format="%.6f")
    print(summary[["model", "log_loss", "log_loss_std", "brier", "accuracy", "macro_f1", "ece"]]
          .round(4).to_string(index=False))
    selected = summary["model"].iloc[0]
    print("Selected by walk-forward log-loss:", selected)

    if args.final_test:
        test = df[df["season"] == cfg["evaluation"]["test_season"]]
        preds = pd.concat([prediction_frame(m, test, predict_model(m, fit_model(m, dev, seed), test))
                           for m in MODELS], ignore_index=True)
        preds.to_csv(metrics_dir / "test_predictions.csv", index=False, float_format="%.6f")
        result = summarise(preds).drop(columns="log_loss_std")
        result["selected"] = result["model"] == selected
        result.to_csv(metrics_dir / "test_metrics.csv", index=False, float_format="%.6f")
        best = preds[preds["model"] == selected]
        cm = confusion_df(best["y_true"].to_numpy(), best[PROBS].to_numpy().argmax(axis=1))
        cm.to_csv(metrics_dir / "test_confusion_matrix.csv")
        print("\nTest season", cfg["evaluation"]["test_season"])
        print(result.round(4).to_string(index=False))
        print(cm.to_string())

    models_dir = util.project_path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fit_deployment(df, seed) | {"selected": selected}, models_dir / "deployment.joblib")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
