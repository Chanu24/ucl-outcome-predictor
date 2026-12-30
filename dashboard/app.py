"""Streamlit dashboard. Run from the repo root: streamlit run dashboard/app.py

Every number comes from models/deployment.joblib or the tables in
reports/metrics; nothing is typed in by hand.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ucl_predictor import util  # noqa: E402
from ucl_predictor.data import domestic, fetch  # noqa: E402
from ucl_predictor.evaluation.figures import NAMES  # noqa: E402
from ucl_predictor.evaluation.metrics import PROBS  # noqa: E402
from ucl_predictor.features.build import STAGE_CATEGORIES  # noqa: E402
from ucl_predictor.inference import predict  # noqa: E402

BLUE, ORANGE, AQUA, GRAY = "#338ced", "#e76624", "#00a888", "#9c9c9c"
MAIN = "poisson_dom"
STAGES = {s: s.replace("_", " ").capitalize() for s in STAGE_CATEGORIES}
METRICS = util.project_path("reports", "metrics")

st.set_page_config(page_title="UCL Outcome Predictor", layout="wide")

if not util.project_path("models", "deployment.joblib").exists():
    st.error("No trained models found. Run `python -m ucl_predictor.models.train` first.")
    st.stop()


@st.cache_data
def metric_table(name: str) -> pd.DataFrame:
    return pd.read_csv(METRICS / f"{name}.csv")


@st.cache_data(show_spinner="Building pre-match features")
def fixture(home: str, away: str, day: date, stage: str, neutral: bool) -> dict:
    return predict.predict_fixture(home, away, pd.Timestamp(day), stage, neutral)


def show(fig: go.Figure, height: int, **layout) -> None:
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      font={"color": "#efefef"},
                      legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "traceorder": "normal"}, **layout)
    fig.update_xaxes(gridcolor="#303030", zeroline=False)
    fig.update_yaxes(gridcolor="#303030", zeroline=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def outcome_bar(p: np.ndarray, labels: list[str]) -> None:
    """One stacked bar: home win, draw, away win."""
    fig = go.Figure([go.Bar(x=[v], y=[""], orientation="h", name=label, marker_color=color,
                            marker_line={"color": "#0b0b0b", "width": 2},
                            text=f"{v:.0%}", textposition="inside", insidetextanchor="middle",
                            textfont={"size": 18, "color": "#ffffff"},
                            hovertemplate=f"{label}: %{{x:.1%}}<extra></extra>")
                     for v, label, color in zip(p, labels, (BLUE, "#6b6b6b", ORANGE))])
    show(fig, 130, barmode="stack", xaxis={"visible": False, "range": [0, 1]})


def recent_form(club: str, before: pd.Timestamp, n: int = 6) -> pd.DataFrame:
    """Last results in any covered competition, newest first."""
    ucl = predict.load_table("matches_clean").assign(Competition="UCL")
    dom = predict.load_table("domestic").assign(Competition="League", neutral_site=False)
    cols = ["date", "home_club", "away_club", "reg_home", "reg_away", "neutral_site", "Competition"]
    m = pd.concat([ucl[cols], dom[cols]])
    m = m[(m["date"] < before) & ((m["home_club"] == club) | (m["away_club"] == club))]
    m = m.sort_values("date", ascending=False).head(n)
    at_home = m["home_club"] == club
    scored = m["reg_home"].where(at_home, m["reg_away"])
    conceded = m["reg_away"].where(at_home, m["reg_home"])
    return pd.DataFrame({
        "Date": m["date"].dt.date, "Opponent": m["away_club"].where(at_home, m["home_club"]),
        "Venue": np.where(m["neutral_site"], "Neutral", np.where(at_home, "Home", "Away")),
        "Score": scored.astype(str) + "-" + conceded.astype(str),
        "Result": np.select([scored > conceded, scored == conceded], ["Win", "Draw"], "Loss"),
        "Competition": m["Competition"],
    })


def probability_table(p: pd.DataFrame) -> None:
    p = p.rename(index=NAMES).rename_axis("Model")
    st.dataframe(p.style.format("{:.1%}"), width="stretch", height="content")


def upcoming_tab(bundle: dict) -> None:
    states = predict.current_club_states().set_index("club")
    ucl = predict.load_table("matches_clean")
    clubs = sorted(set(ucl["home_club"]) | set(ucl["away_club"]))
    first_day = bundle["trained_through"].date() + timedelta(days=1)
    c = st.columns([3, 3, 2, 2, 1.4], vertical_alignment="bottom")
    home = c[0].selectbox("Home club", clubs, index=clubs.index("Arsenal"))
    away = c[1].selectbox("Away club", clubs, index=clubs.index("Real Madrid"))
    day = c[2].date_input("Match date", max(date.today(), first_day), min_value=first_day)
    stage = c[3].selectbox("Stage", list(STAGES), format_func=STAGES.get)
    neutral = c[4].checkbox("Neutral venue", value=stage == "final")
    if home == away:
        st.warning("Choose two different clubs.")
        return

    r = fixture(home, away, day, stage, neutral)
    p, (low, high) = r["probs"].loc[MAIN], r["interval"]
    outcome_bar(p.to_numpy(), [f"{home} win", "Draw", f"{away} win"])
    c = st.columns(5)
    for col, label, v, lo, hi in zip(c, [f"{home} win", "Draw", f"{away} win"], p, low, high):
        col.metric(label, f"{v:.0%}")
        col.caption(f"90% interval {lo:.0%} to {hi:.0%}")
    for col, club, goals in zip(c[3:], (home, away), r["expected_goals"]):
        col.metric(f"{club} expected goals", f"{goals:.2f}")
    st.caption("Regulation time only. Intervals show uncertainty in the fitted model "
               "(200 bootstrap refits), not the randomness of a single match.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Scoreline probabilities")
        grid = r["score_grid"][:6, :6]
        show(go.Figure(go.Heatmap(
            z=grid, x=list(range(6)), y=list(range(6)), text=np.vectorize("{:.0%}".format)(grid),
            texttemplate="%{text}", showscale=False, xgap=2, ygap=2,
            colorscale=[[0, "#191919"], [1, "#257de0"]],
            hovertemplate=f"{home} %{{y}}, {away} %{{x}}: %{{z:.1%}}<extra></extra>")),
            360, xaxis={"title": f"{away} goals", "dtick": 1}, yaxis={"title": f"{home} goals", "dtick": 1})
    with right:
        st.subheader("Model comparison")
        probability_table(r["probs"])
        st.caption("Models with “domestic” or “cross-competition” also use league results.")
        st.subheader("Ratings before the match")
        f = r["features"]
        st.dataframe(pd.DataFrame({
            "Cross-competition Elo": [f["xelo_home"], f["xelo_away"]],
            "UCL-only Elo": [f["elo_home"], f["elo_away"]],
            "Form vs expectation": [f["home_adj_form_10"], f["away_adj_form_10"]],
        }, index=[home, away]).style.format("{:.0f}", subset=["Cross-competition Elo", "UCL-only Elo"])
            .format("{:+.2f}", subset=["Form vs expectation"], na_rep="none"), width="stretch")
        st.caption("Form is the mean of result minus Elo expectation over the last 10 matches.")

    for col, club in zip(st.columns(2, gap="large"), (home, away)):
        col.subheader(f"{club}: recent results")
        col.dataframe(recent_form(club, pd.Timestamp(day)), hide_index=True, width="stretch")
        if not states.loc[club, "has_domestic_data"]:
            col.warning(f"No league data for {club}, so its rating rests on UCL matches only.")


def past_tab() -> None:
    preds = predict.past_predictions()
    c = st.columns([1, 3])
    season = c[0].selectbox("Season", sorted(preds["season"].unique(), reverse=True))
    d = preds[preds["season"] == season]
    main = d[d["model"] == MAIN].sort_values(["date", "match_id"], ascending=False)
    labels = {r.match_id: f"{r.date:%Y-%m-%d}  {r.home_club} v {r.away_club}" for r in main.itertuples()}
    match_id = c[1].selectbox("Match", list(labels), format_func=labels.get)
    row = main.set_index("match_id").loc[match_id]
    st.markdown(f"**Result after 90 minutes: {row.home_club} {row.reg_home}-{row.reg_away} {row.away_club}** "
                f"({predict.OUTCOMES[row.y_true].lower()}, given {row[PROBS[row.y_true]]:.0%} by the main model)")
    outcome_bar(row[PROBS].to_numpy(float), [f"{row.home_club} win", "Draw", f"{row.away_club} win"])
    chosen = d[(d["match_id"] == match_id) & d["model"].isin(NAMES)].set_index("model")
    probability_table(chosen[PROBS].set_axis(predict.OUTCOMES, axis=1))
    st.caption("Out-of-sample: each model was trained only on seasons before the one shown.")


def ratings_tab() -> None:
    states = predict.current_club_states()
    ucl, feats = predict.load_table("matches_clean"), predict.load_table("features")
    recent = ucl[ucl["season"] == ucl["season"].max()]
    states = states[states["club"].isin(set(recent["home_club"]) | set(recent["away_club"]))]
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.subheader("Current ratings")
        st.dataframe(pd.DataFrame({
            "Club": states["club"], "Rating": states["rating"].round().astype(int),
            "Form vs expectation": states["adj_form_10"].round(2),
            "Last match": states["last_match"].dt.date,
            "League data": np.where(states["has_domestic_data"], "Yes", "No"),
        }), hide_index=True, width="stretch", height=560)
        st.caption(f"Clubs of the {ucl['season'].max()} competition.")
    with right:
        st.subheader("Rating history at UCL matches")
        picked = st.multiselect("Clubs", sorted(states["club"]), states["club"].head(3).tolist(),
                                max_selections=3)
        f = feats.merge(ucl[["match_id", "home_club", "away_club"]], on="match_id")
        fig = go.Figure()
        for club, color in zip(picked, (BLUE, ORANGE, AQUA)):
            h = pd.concat([f.loc[f[f"{s}_club"] == club, ["date", f"xelo_{s}"]].set_axis(["date", "elo"], axis=1)
                           for s in ("home", "away")]).sort_values("date")
            fig.add_scatter(x=h["date"], y=h["elo"], name=club, line={"color": color, "width": 2})
        show(fig, 440, hovermode="x unified", yaxis={"title": "Cross-competition Elo"})
        st.caption("All leagues start at 1500 and are linked only through UCL results, so strong "
                   "clubs from weaker leagues can be overrated.")


def performance_tab() -> None:
    dev = metric_table("walkforward_summary")
    has_test = (METRICS / "test_metrics.csv").exists()
    st.subheader("Model comparison")
    table = dev.set_index("model")[["log_loss", "brier", "accuracy", "macro_f1"]]
    table.columns = ["Log-loss", "Brier", "Accuracy", "Macro F1"]
    if has_test:
        t = metric_table("test_metrics").set_index("model")
        table["2025-26 log-loss"], table["2025-26 accuracy"] = t["log_loss"], t["accuracy"]
    st.dataframe(table.rename(index=NAMES).rename_axis("Model").style.format("{:.3f}"),
                 width="stretch", height="content")
    st.caption("Mean of nine walk-forward seasons, 2016-17 to 2024-25. 2025-26 is a retrospective check: "
               "version 1 had already been scored on it. "
               "Lower log-loss and Brier are better.")
    if has_test:
        main_test, base_test = (metric_table("test_metrics").set_index("model").loc[m, "log_loss"]
                                for m in (MAIN, "poisson"))
        if main_test > base_test:
            st.warning(f"The selected model did not beat its version without league data in 2025-26 "
                       f"({main_test:.3f} against {base_test:.3f}). The gain seen in development is unconfirmed.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Paired differences")
        fig = go.Figure()
        sources = [("paired_differences", "Walk-forward", BLUE, 0.15)]
        if (METRICS / "test_paired_differences.csv").exists():
            sources.append(("test_paired_differences", "Retrospective 2025-26", ORANGE, -0.15))
        for name, label, color, offset in sources:
            d = metric_table(name).query("block == 30").iloc[:6].iloc[::-1]
            fig.add_scatter(
                x=d["difference"], y=np.arange(len(d)) + offset,
                name=label, mode="markers", marker={"size": 10, "color": color},
                error_x={"array": d["ci_high"] - d["difference"], "arrayminus": d["difference"] - d["ci_low"]},
                hovertemplate="%{x:.3f}<extra>" + label + "</extra>")
        fig.add_vline(0, line={"color": GRAY, "dash": "dash", "width": 1.5})
        show(fig, 460, xaxis={"title": "Log-loss difference, 95% interval"},
             yaxis={"tickvals": list(range(len(d))), "showgrid": False,
                    "ticktext": [f"{NAMES[a]}<br>vs {NAMES[b]}" for a, b in zip(d["model_a"], d["model_b"])]})
        st.caption("Below zero favours the first model. An interval across zero means no clear difference.")
    with right:
        st.subheader("Calibration")
        name = st.selectbox("Model", dev["model"], format_func=NAMES.get)
        d = metric_table("walkforward_oof_predictions").query("model == @name")
        fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", hoverinfo="skip",
                                   line={"color": GRAY, "dash": "dash", "width": 1.5}))
        for k, color in enumerate((BLUE, AQUA, ORANGE)):
            p = d[PROBS[k]].to_numpy()
            groups = np.array_split(np.argsort(p, kind="stable"), 8)
            fig.add_scatter(x=[p[g].mean() for g in groups], mode="lines+markers", name=predict.OUTCOMES[k],
                            y=[(d["y_true"].to_numpy()[g] == k).mean() for g in groups],
                            marker={"size": 9}, line={"color": color, "width": 2},
                            hovertemplate="predicted %{x:.0%}, observed %{y:.0%}<extra></extra>")
        show(fig, 380, xaxis={"title": "Predicted probability", "range": [0, 1]},
             yaxis={"title": "Observed frequency", "range": [0, 1]})
        st.caption("Walk-forward predictions in eight equal groups per outcome.")

    st.subheader("Log-loss by season")
    preds = predict.past_predictions()
    fig = go.Figure()
    for name, color in ((MAIN, BLUE), ("poisson", ORANGE), ("elo_logit", AQUA)):
        d = preds[preds["model"] == name]
        loss = -np.log(d[PROBS].to_numpy()[np.arange(len(d)), d["y_true"]])
        by_season = pd.Series(loss, index=d["season"].to_numpy()).groupby(level=0).mean()
        fig.add_scatter(x=by_season.index, y=by_season, name=NAMES[name], mode="lines+markers",
                        line={"color": color, "width": 2}, marker={"size": 9},
                        hovertemplate="%{y:.3f}<extra>" + NAMES[name] + "</extra>")
    show(fig, 320, yaxis={"title": "Mean log-loss"})


def data_tab(bundle: dict) -> None:
    ucl, dom = predict.load_table("matches_clean"), predict.load_table("domestic")
    st.subheader("Data freshness")
    c = st.columns(4)
    c[0].metric("Last UCL result", f"{ucl['date'].max():%d %b %Y}")
    c[1].metric("Last league result", f"{dom['date'].max():%d %b %Y}")
    c[2].metric("UCL matches", f"{len(ucl):,}")
    c[3].metric("League matches", f"{len(dom):,}")
    age = (pd.Timestamp.today() - dom["date"].max()).days
    if age > 30:
        st.warning(f"The newest result is {age} days old. Predictions do not know about matches since then.")
    st.markdown(f"""
Models trained on {bundle['n_matches']:,} matches through {bundle['trained_through']:%d %b %Y}.
Both sources are CC0 and pinned to a commit:
openfootball/champions-league `{fetch.COMMIT[:7]}` and openfootball/football.json `{domestic.COMMIT[:7]}`.

**What the models cannot see**
- Injuries, lineups, transfers, shots, expected goals or betting odds.
- League results outside England, Germany, Spain, Italy, France, the Netherlands and Portugal.
- Club strength between leagues, except through UCL results.

**Draws** are rarely the single most likely result, but their probabilities are usable: see Calibration.
""")


st.title("Champions League outcome predictor")
deployment = predict.load_deployment()
st.caption(f"Main model: {NAMES[MAIN]}. UCL results through {deployment['trained_through']:%d %b %Y}. "
           "A research project, not betting advice.")
tabs = st.tabs(["Upcoming match", "Past matches", "Team ratings", "Model performance", "Data"])
with tabs[0]:
    upcoming_tab(deployment)
with tabs[1]:
    past_tab()
with tabs[2]:
    ratings_tab()
with tabs[3]:
    performance_tab()
with tabs[4]:
    data_tab(deployment)
