"""Statistical analysis of the saved predictions. See docs/protocol.md.

    python -m ucl_predictor.evaluation.experiments

Everything runs on walk-forward predictions (2016-17 to 2024-25). The test
season enters only as a table of paired differences, and only if
``train --final-test`` has written test_predictions.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ucl_predictor import util
from ucl_predictor.evaluation.calibration import (
    block_bootstrap_means,
    fit_isotonic,
    fit_platt,
)
from ucl_predictor.evaluation.metrics import (
    PROBS,
    classwise_ece,
    expected_calibration_error,
    match_log_loss,
)
from ucl_predictor.evaluation.walkforward import (
    ALL_FEATURES,
    MODELS,
    fit_model,
    out_of_fold,
    predict_model,
)
from ucl_predictor.models import poisson
from ucl_predictor.models.train import development_split, load_analysis_frame

REFERENCE = "poisson_dom"  # selected by walk-forward log-loss
# (a, b): is a better than b? Fixed in docs/protocol.md before the test run.
COMPARISONS = [
    ("poisson_dom", "poisson"), ("xelo_logit", "elo_logit"), ("logreg_dom", "logreg"),
    ("random_forest_dom", "random_forest"), ("xgboost_dom", "xgboost"),
    ("poisson_dom", "xelo_logit"), ("poisson_dom", "random_forest_dom"),
    ("poisson_dom", "xgboost_dom"), ("poisson_dom", "elo_logit"),
    ("poisson_dom", "frequency"),
]
FEATURE_GROUPS = {
    "ucl_elo": ["elo_home", "elo_away", "elo_diff"],
    "cross_elo": ["xelo_home", "xelo_away", "xelo_diff"],
    "ucl_form": [c for c in ALL_FEATURES if c.endswith(("_5", "_10", "_career"))
                 and "adj_form" not in c and "_dom_" not in c],
    "domestic_form": [c for c in ALL_FEATURES if "_dom_" in c],
    "adjusted_form": ["home_adj_form_10", "away_adj_form_10"],
    "context": [c for c in ALL_FEATURES if c.startswith(("stage_", "h2h_", "season_", "is_"))
                or c.endswith(("_rest_days", "_rest_all", "_matches_played")) or c == "neutral_site"],
}


def loss_table(preds: pd.DataFrame) -> pd.DataFrame:
    """Per-match log-loss, one column per model, rows in date order."""
    preds = preds.assign(loss=match_log_loss(preds["y_true"].to_numpy(), preds[PROBS].to_numpy()))
    return preds.pivot(index=["date", "match_id"], columns="model", values="loss").sort_index()


def _interval(draws: np.ndarray) -> dict:
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"ci_low": lo, "ci_high": hi}


def model_intervals(losses: pd.DataFrame) -> pd.DataFrame:
    boot = block_bootstrap_means(losses.to_numpy())
    return pd.DataFrame([{"model": m, "log_loss": losses[m].mean(), **_interval(boot[:, i])}
                         for i, m in enumerate(losses.columns)]).sort_values("log_loss")


def paired_differences(losses: pd.DataFrame, blocks: tuple[int, ...] = (30,)) -> pd.DataFrame:
    """Mean log-loss(a) - log-loss(b) with paired intervals; negative favours a."""
    diffs = np.column_stack([losses[a] - losses[b] for a, b in COMPARISONS])
    rows = []
    for block in blocks:
        boot = block_bootstrap_means(diffs, block=block)
        rows += [{"model_a": a, "model_b": b, "block": block, "n": len(losses),
                  "difference": diffs[:, i].mean(), **_interval(boot[:, i])}
                 for i, (a, b) in enumerate(COMPARISONS)]
    return pd.DataFrame(rows)


def calibration_experiment(oof: pd.DataFrame, min_seasons: int = 3) -> pd.DataFrame:
    """Recalibrate each season using only earlier seasons' out-of-fold predictions."""
    rows = []
    seasons = sorted(oof["season"].unique())
    for name in ["elo", "xelo_logit", "logreg_dom", "poisson_dom", "random_forest_dom", "xgboost_dom"]:
        d = oof[oof["model"] == name].sort_values(["date", "match_id"])
        parts: dict[str, list] = {"none": [], "isotonic": [], "platt": []}
        ys = []
        for season in seasons[min_seasons:]:
            past, now = d[d["season"] < season], d[d["season"] == season]
            p, y, q = past[PROBS].to_numpy(), past["y_true"].to_numpy(), now[PROBS].to_numpy()
            parts["none"].append(q)
            parts["isotonic"].append(fit_isotonic(p, y)(q))
            parts["platt"].append(fit_platt(p, y)(q))
            ys.append(now["y_true"].to_numpy())
        y = np.concatenate(ys)
        probs = {k: np.concatenate(v) for k, v in parts.items()}
        losses = np.column_stack([match_log_loss(y, q) for q in probs.values()])
        boot = block_bootstrap_means(losses - losses[:, :1])
        rows += [{"model": name, "calibration": k, "n": len(y), "log_loss": losses[:, i].mean(),
                  "ece_top_label": expected_calibration_error(y, q),
                  "ece_classwise": classwise_ece(y, q),
                  "log_loss_change": (losses[:, i] - losses[:, 0]).mean(), **_interval(boot[:, i])}
                 for i, (k, q) in enumerate(probs.items())]
    return pd.DataFrame(rows)


def ablation(dev: pd.DataFrame, val_seasons: list[str], oof: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Walk-forward log-loss after removing one feature group at a time."""
    rows = []
    for name in ["poisson_dom", "random_forest_dom"]:
        columns = MODELS[name][1]
        full = loss_table(oof[oof["model"] == name])[name]
        for group, members in FEATURE_GROUPS.items():
            kept = [c for c in columns if c not in members]
            if len(kept) == len(columns):
                continue
            without = loss_table(out_of_fold(name, dev, val_seasons, seed, kept))[name]
            diff = (without - full).to_numpy()
            rows.append({"model": name, "removed": group, "n_features": len(columns) - len(kept),
                         "log_loss_increase": diff.mean(),
                         **_interval(block_bootstrap_means(diff[:, None])[:, 0])})
    return pd.DataFrame(rows)


def importances(dev: pd.DataFrame, val_season: str, seed: int, repeats: int = 20) -> pd.DataFrame:
    """Permutation importance and mean |SHAP| on the last walk-forward season."""
    train, val = dev[dev["season"] < val_season], dev[dev["season"] == val_season]
    y = val["outcome"].to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for name in ["poisson_dom", "xgboost_dom"]:
        model, cols = fit_model(name, train, seed), MODELS[name][1]
        base = match_log_loss(y, predict_model(name, model, val)).mean()
        if name == "poisson_dom":
            # Linear predictor: SHAP is coefficient * standardised value (exact
            # for independent features), averaged over log lambda home and away.
            contributions = [np.abs(m[:-1].transform(val[cols]) * m[-1].coef_)
                             for m in (model.home_model, model.away_model)]
            shap = np.mean(contributions, axis=(0, 1))
        else:
            import xgboost as xgb

            # Exact TreeSHAP built into XGBoost: (matches, classes, features + bias).
            contrib = model.get_booster().predict(xgb.DMatrix(val[cols]), pred_contribs=True)
            shap = np.abs(contrib[:, :, :-1]).mean(axis=(0, 1))
        for c, s in zip(cols, shap):
            rises = [match_log_loss(y, predict_model(
                name, model, val.assign(**{c: rng.permutation(val[c].to_numpy())}))).mean() - base
                for _ in range(repeats)]
            rows.append({"model": name, "feature": c, "mean_abs_shap": s,
                         "permutation_importance": np.mean(rises), "permutation_std": np.std(rises)})
    return pd.DataFrame(rows).sort_values(["model", "mean_abs_shap"], ascending=[True, False])


def draw_analysis(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How often, how well calibrated and how discriminating draw forecasts are."""
    summary, bins = [], []
    for name, d in oof.sort_values(["date", "match_id"]).groupby("model"):
        is_draw, p = (d["y_true"] == 1).to_numpy(), d["p_draw"].to_numpy()
        gap = _interval(block_bootstrap_means((p - is_draw)[:, None])[:, 0])
        summary.append({"model": name, "n": len(d), "observed_rate": is_draw.mean(),
                        "mean_p_draw": p.mean(), "bias": (p - is_draw).mean(), **gap,
                        "max_p_draw": p.max(), "auc": roc_auc_score(is_draw, p),
                        "argmax_draws": int((d[PROBS].to_numpy().argmax(axis=1) == 1).sum())})
        if name == REFERENCE:
            for i, idx in enumerate(np.array_split(np.argsort(p), 5)):
                bins.append({"quintile": i + 1, "n": len(idx), "mean_p_draw": p[idx].mean(),
                             "observed_rate": is_draw[idx].mean()})
    return pd.DataFrame(summary), pd.DataFrame(bins)


def segment_errors(oof: pd.DataFrame, dev: pd.DataFrame) -> pd.DataFrame:
    """Log-loss of the main models by season, stage, mismatch and data coverage."""
    losses = loss_table(oof)[["elo_logit", "poisson", "xelo_logit", REFERENCE]].reset_index()
    d = losses.merge(dev[["match_id", "season", "stage_category", "xelo_diff",
                          "home_dom_covered", "away_dom_covered"]], on="match_id")
    d["rating_gap"] = pd.cut(d["xelo_diff"].abs(), [-1, 75, 175, np.inf],
                             labels=["<75", "75-175", ">175"]).astype(str)
    d["clubs_with_domestic_data"] = (d["home_dom_covered"] + d["away_dom_covered"]).astype(str)
    parts = []
    for seg in ["season", "stage_category", "rating_gap", "clubs_with_domestic_data"]:
        g = d.groupby(seg)[["elo_logit", "poisson", "xelo_logit", REFERENCE]].mean()
        g.insert(0, "n", d.groupby(seg).size())
        parts.append(g.rename_axis("value").reset_index().assign(segment=seg))
    return pd.concat(parts)[["segment", "value", "n", "elo_logit", "poisson", "xelo_logit", REFERENCE]]


def equal_teams_draw_threshold(rho: float = 0.0) -> float:
    """Expected goals per team below which a draw is the likeliest result (equal teams)."""
    lam = np.linspace(0.3, 2.0, 1701)
    p = poisson.outcome_probabilities(poisson.score_grid(lam, lam, rho))
    return float(lam[p[:, 1] > p[:, 0]].max())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap, calibration and explainability")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg = util.load_config(args.config)
    seed = cfg["modeling"]["random_seed"]
    out = util.project_path(cfg["paths"]["metrics_dir"])
    dev, val_seasons = development_split(load_analysis_frame(cfg), cfg)
    oof = pd.read_csv(out / "walkforward_oof_predictions.csv", parse_dates=["date"])

    def save(name: str, table: pd.DataFrame) -> None:
        table.to_csv(Path(out) / f"{name}.csv", index=False, float_format="%.6f")
        print(f"\n== {name}\n{table.round(4).to_string(index=False, max_rows=60)}")

    losses = loss_table(oof)
    save("model_intervals", model_intervals(losses))
    save("paired_differences", paired_differences(losses, blocks=(30, 10, 60)))
    save("calibration", calibration_experiment(oof))
    save("ablation", ablation(dev, val_seasons, oof, seed))
    save("importances", importances(dev, val_seasons[-1], seed))
    draws, bins = draw_analysis(oof)
    save("draw_summary", draws)
    save("draw_reliability", bins)
    save("segment_errors", segment_errors(oof, dev))
    print("\nEqual teams: draw is likeliest below", equal_teams_draw_threshold(), "goals per team")
    test_path = out / "test_predictions.csv"
    if test_path.exists():
        save("test_paired_differences",
             paired_differences(loss_table(pd.read_csv(test_path, parse_dates=["date"])),
                                blocks=(30, 10)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
