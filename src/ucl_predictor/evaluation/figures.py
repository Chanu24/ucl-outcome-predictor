"""Report figures, drawn only from the tables in reports/metrics.

    python -m ucl_predictor.evaluation.figures
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ucl_predictor import util
from ucl_predictor.evaluation.experiments import (
    REFERENCE,
    equal_teams_draw_threshold,
    loss_table,
)
from ucl_predictor.evaluation.metrics import CLASS_NAMES, PROBS
from ucl_predictor.models.poisson import outcome_probabilities, score_grid

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
NAMES = {
    "frequency": "Class frequency", "frequency_by_stage": "Class frequency by stage",
    "elo": "Elo, closed form", "elo_logit": "Elo logit", "xelo_logit": "Cross-competition Elo logit",
    "logreg": "Logistic regression", "logreg_dom": "Logistic regression + domestic",
    "poisson": "Poisson-Dixon-Coles", "poisson_dom": "Poisson-Dixon-Coles + domestic",
    "random_forest": "Random forest", "random_forest_dom": "Random forest + domestic",
    "xgboost": "XGBoost", "xgboost_dom": "XGBoost + domestic",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False, "savefig.dpi": 300,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})
DOT = {"ms": 7, "mec": "white", "mew": 1.2}


def _forest(ax, y, mid, lo, hi, color, label=None):
    ax.hlines(y, lo, hi, color=color, lw=2)
    ax.plot(mid, y, "o", color=color, label=label, **DOT)


def model_comparison(t: dict) -> plt.Figure:
    d = t["model_intervals"].sort_values("log_loss", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    y = np.arange(len(d))
    _forest(ax, y, d["log_loss"], d["ci_low"], d["ci_high"], BLUE)
    ax.set_yticks(y, d["model"].map(NAMES), color=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Mean log-loss with 95% block-bootstrap interval (lower is better, n = "
                  f"{int(t['paired_differences']['n'].iloc[0]):,})")
    ax.set_title("Walk-forward log-loss, 2016-17 to 2024-25")
    return fig


def paired(t: dict) -> plt.Figure:
    dev = t["paired_differences"].query("block == 30").iloc[::-1]
    test = t["test_paired_differences"].query("block == 30").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    y = np.arange(len(dev))
    for d, dy, color, label in ((dev, 0.16, BLUE, "Walk-forward"), (test, -0.16, ORANGE, "Test 2025-26")):
        _forest(ax, y + dy, d["difference"], d["ci_low"], d["ci_high"], color,
                f"{label} (n = {int(d['n'].iloc[0]):,})")
    ax.axvline(0, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=0)
    ax.set_yticks(y, [f"{NAMES[a]}\nvs {NAMES[b]}" for a, b in zip(dev["model_a"], dev["model_b"])],
                  color=INK, fontsize=7.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Log-loss difference with paired 95% interval (below zero favours the first model)")
    ax.set_title("Paired model differences")
    ax.legend(loc="upper left")
    return fig


def reliability(t: dict) -> plt.Figure:
    d = t["walkforward_oof_predictions"].query("model == @REFERENCE")
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.3), sharey=True)
    for k, (ax, name) in enumerate(zip(axes, CLASS_NAMES)):
        p, hit = d[PROBS[k]].to_numpy(), (d["y_true"] == k).to_numpy()
        groups = np.array_split(np.argsort(p), 8)
        x = np.array([p[g].mean() for g in groups])
        y = np.array([hit[g].mean() for g in groups])
        half = 1.96 * np.sqrt(y * (1 - y) / [len(g) for g in groups])
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls=(0, (6, 4)))
        ax.vlines(x, y - half, y + half, color=BLUE, lw=2)
        ax.plot(x, y, "o", color=BLUE, **DOT)
        ax.set(title={"home": "Home win", "draw": "Draw", "away": "Away win"}[name],
               xlabel="Predicted probability", xlim=(0, 1), ylim=(0, 1))
    axes[0].set_ylabel("Observed frequency")
    return fig


def draws(t: dict) -> plt.Figure:
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
    lam = np.linspace(0.3, 2.2, 200)
    p = outcome_probabilities(score_grid(lam, lam, 0.0))
    left.plot(lam, p[:, 1], color=BLUE, lw=2)
    left.plot(lam, p[:, 0], color=ORANGE, lw=2)
    left.annotate("Draw", (lam[-1], p[-1, 1]), xytext=(4, 0), textcoords="offset points", va="center")
    left.annotate("Each team\nto win", (lam[-1], p[-1, 0]), xytext=(4, 0),
                  textcoords="offset points", va="center")
    cut = equal_teams_draw_threshold()
    left.axvline(cut, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    left.annotate(f"{cut:.2f} goals", (cut, 0.62), xytext=(5, 0), textcoords="offset points", color=MUTED)
    left.set(title="Theory: two equal teams", xlabel="Expected goals per team", ylabel="Probability", ylim=(0, 0.7))
    b = t["draw_reliability"]
    half = 1.96 * np.sqrt(b["observed_rate"] * (1 - b["observed_rate"]) / b["n"])
    right.plot([0, 0.4], [0, 0.4], color=MUTED, lw=1.5, ls=(0, (6, 4)))
    right.vlines(b["mean_p_draw"], b["observed_rate"] - half, b["observed_rate"] + half, color=BLUE, lw=2)
    right.plot(b["mean_p_draw"], b["observed_rate"], "o", color=BLUE, **DOT)
    right.set(title="Walk-forward draw forecasts by quintile", xlabel="Mean predicted draw probability",
              ylabel="Observed draw rate", xlim=(0, 0.4), ylim=(0, 0.4))
    fig.tight_layout(w_pad=4)
    return fig


def importance(t: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, name in zip(axes, ["poisson_dom", "xgboost_dom"]):
        d = t["importances"].query("model == @name").nlargest(10, "mean_abs_shap").iloc[::-1]
        ax.barh(d["feature"], d["mean_abs_shap"], color=BLUE, height=0.6)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.grid(axis="y", visible=False)
        ax.set(title=NAMES[name], xlabel="Mean |SHAP|, 2024-25 season")
    fig.tight_layout(w_pad=2)
    return fig


def by_season(t: dict) -> plt.Figure:
    preds = pd.concat([t["walkforward_oof_predictions"], t["test_predictions"]])
    seasons = preds.drop_duplicates("match_id").set_index("match_id")["season"]
    losses = loss_table(preds)
    d = losses.groupby(losses.index.get_level_values("match_id").map(seasons))[["poisson", REFERENCE]].mean()
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for name, color in (("poisson", ORANGE), (REFERENCE, BLUE)):
        ax.plot(d.index, d[name], "-o", color=color, lw=2, label=NAMES[name], **DOT)
    ax.axvline(len(d) - 1.5, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax.annotate("test", (len(d) - 1.45, ax.get_ylim()[1]), color=MUTED, va="top")
    ax.set(title="Log-loss by season", ylabel="Mean log-loss")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(loc="upper right", bbox_to_anchor=(0.88, 1))
    return fig


FIGURES = {
    "fig1_model_comparison": model_comparison, "fig2_paired_differences": paired,
    "fig3_reliability": reliability, "fig4_draws": draws,
    "fig5_importance": importance, "fig6_by_season": by_season,
}


def main() -> int:
    cfg = util.load_config()
    metrics, out = (util.project_path(cfg["paths"][k]) for k in ("metrics_dir", "figures_dir"))
    tables = {p.stem: pd.read_csv(p) for p in metrics.glob("*.csv")}
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        fig = draw(tables)
        # No timestamps, so an unchanged rebuild leaves the files unchanged.
        fig.savefig(out / f"{name}.png")
        fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(fig)
        print("Saved", out / f"{name}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
