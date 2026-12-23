"""Streamlit dashboard for the UCL outcome predictor.

Run from the repo root:
    streamlit run dashboard/app.py

Design: dark, minimal sports-analytics theme. All predictions come from the
trained Poisson/Dixon-Coles model plus the Elo and frequency baselines;
historical results are clearly separated from hypothetical fixtures.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# --- path setup so `ucl_predictor` imports work when launched directly -------
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ucl_predictor.inference.predict import (  # noqa: E402
    CLASS_NAMES,
    fixture_feature_row,
    load_analysis,
    load_matches,
    predict_fixture,
)
from ucl_predictor.features.build import STAGE_CATEGORIES  # noqa: E402

st.set_page_config(page_title="UCL Outcome Predictor", page_icon="⚽",
                   layout="wide", initial_sidebar_state="expanded")

# --- theme -------------------------------------------------------------------
st.markdown("""
<style>
  .stApp { background: #0b0f14; color: #e6edf3; }
  .block-container { padding-top: 2rem; }
  h1, h2, h3 { color: #e6edf3; }
  .metric-card {
      background: #131a22; border: 1px solid #26303c; border-radius: 10px;
      padding: 0.8rem 1rem; text-align: center;
  }
  .prob-bar { height: 10px; border-radius: 5px; }
</style>
""", unsafe_allow_html=True)

st.title("UEFA Champions League — Outcome Predictor")
st.caption("Regulation-time result prediction · 2011-12 → 2025-26 · "
           "openfootball data (CC0) · research project")

analysis = load_analysis()
matches = load_matches()
clubs = sorted(set(analysis["home_club"]) | set(analysis["away_club"]))
last_date = matches["date"].max()

# --- sidebar -----------------------------------------------------------------
with st.sidebar:
    st.header("Fixture")
    home = st.selectbox("Home club", clubs, index=clubs.index("Liverpool") if "Liverpool" in clubs else 0)
    away = st.selectbox("Away club", [c for c in clubs if c != home],
                        index=0)
    fixture_date = st.date_input("Match date", value=last_date + pd.Timedelta(days=30),
                                 min_value=pd.Timestamp("2011-09-01").date(),
                                 max_value=pd.Timestamp("2027-06-01").date())
    stage = st.selectbox("Stage", STAGE_CATEGORIES,
                         format_func=lambda s: s.replace("_", " ").title())
    neutral = st.checkbox("Neutral venue", value=False)
    st.divider()
    st.header("Model")
    show_models = st.multiselect(
        "Models to display",
        ["poisson_dixon_coles", "elo"],
        default=["poisson_dixon_coles", "elo"],
    )
    st.caption("Frequency baseline hidden by default (no-information benchmark).")

# --- prediction ---------------------------------------------------------------
if home == away:
    st.warning("Home and away club must differ.")
    st.stop()

with st.spinner("Computing pre-match features…"):
    result = predict_fixture(home, away, pd.Timestamp(fixture_date),
                             stage_category=stage, neutral_site=neutral,
                             model_names=show_models)
feat = result["features"]

is_historical = bool((analysis["date"] == pd.Timestamp(fixture_date)).any()
                     and ((analysis["home_club"] == home) & (analysis["away_club"] == away)
                          & (analysis["date"] == pd.Timestamp(fixture_date))).any())

# --- outcome probabilities ----------------------------------------------------
st.subheader(f"{home} vs {away} — {fixture_date}")
if is_historical:
    st.info("This fixture exists in the historical dataset; probabilities below "
            "are the model's *pre-match* estimates for that date.")
else:
    st.info("Hypothetical / future fixture — predictions use only results "
            "played before the selected date.")

cols = st.columns(3)
model_probs = {}
for name, payload in result["models"].items():
    if "probs" in payload:
        model_probs[name] = payload["probs"]
    else:
        model_probs[name] = payload

primary = model_probs.get("poisson_dixon_coles")
if primary:
    for col, (label, p) in zip(cols, primary.items()):
        col.markdown(f"<div class='metric-card'><div style='font-size:2rem;font-weight:700;color:#58a6ff'>{p:.1%}</div><div>{label}</div></div>",
                     unsafe_allow_html=True)

st.markdown("#### Probabilities by model")
prob_rows = []
for mname, probs in model_probs.items():
    for cls, p in probs.items():
        prob_rows.append({"model": mname, "outcome": cls, "probability": float(p)})
prob_df = pd.DataFrame(prob_rows)
pivot = prob_df.pivot(index="model", columns="outcome", values="probability")
pivot = pivot.reindex(columns=CLASS_NAMES)
st.dataframe(pivot.style.format("{:.1%}"), use_container_width=True)

# --- scoreline distribution ----------------------------------------------------
pois = result["models"].get("poisson_dixon_coles")
if pois and pois.get("scorelines"):
    st.markdown("#### Most likely scorelines (Poisson model)")
    sl = pd.DataFrame(pois["scorelines"])
    st.bar_chart(sl.set_index("score")["prob"] * 100)
    st.caption(f"Expected goals — home λ={pois['lambda_home']:.2f}, "
               f"away λ={pois['lambda_away']:.2f}; Dixon-Coles ρ applied.")

# --- team comparison -----------------------------------------------------------
st.markdown("#### Team comparison (pre-match)")
c1, c2 = st.columns(2)
with c1:
    st.markdown(f"**{home}**")
    st.write(f"- Elo: {feat['elo_home']:.0f}")
    st.write(f"- Matches played: {int(feat['home_matches_played'])}")
    st.write(f"- Last-5 PPG: {feat['home_ppg_5']:.2f}" if pd.notna(feat['home_ppg_5']) else "- Last-5 PPG: n/a")
    st.write(f"- Rest days: {feat['home_rest_days']:.0f}" if pd.notna(feat['home_rest_days']) else "- Rest days: season start")
with c2:
    st.markdown(f"**{away}**")
    st.write(f"- Elo: {feat['elo_away']:.0f}")
    st.write(f"- Matches played: {int(feat['away_matches_played'])}")
    st.write(f"- Last-5 PPG: {feat['away_ppg_5']:.2f}" if pd.notna(feat['away_ppg_5']) else "- Last-5 PPG: n/a")
    st.write(f"- Rest days: {feat['away_rest_days']:.0f}" if pd.notna(feat['away_rest_days']) else "- Rest days: season start")
st.write(f"Head-to-head (last meetings): home {int(feat['h2h_home_wins'])}W – "
         f"{int(feat['h2h_draws'])}D – {int(feat['h2h_away_wins'])}L "
         f"({int(feat['h2h_meetings'])} meetings)")

# --- historical performance ------------------------------------------------------
st.divider()
st.subheader("Historical prediction performance")
metrics_dir = ROOT / "reports" / "metrics"
if (metrics_dir / "walkforward_summary.csv").exists():
    wf = pd.read_csv(metrics_dir / "walkforward_summary.csv")
    st.dataframe(wf[["model", "log_loss", "accuracy", "macro_f1", "brier", "folds"]]
                 .sort_values("log_loss").style.format(
                     {"log_loss": "{:.4f}", "accuracy": "{:.3f}",
                      "macro_f1": "{:.3f}", "brier": "{:.3f}"}),
                 use_container_width=True)
    st.caption("Walk-forward backtest, expanding window, 9 folds "
               "(2016-17 → 2024-25). Lower log-loss = better calibrated.")
if (metrics_dir / "test_metrics.csv").exists():
    tm = pd.read_csv(metrics_dir / "test_metrics.csv").iloc[0]
    st.write(f"**Held-out test season 2025-26** (Poisson/Dixon-Coles): "
             f"accuracy {tm['accuracy']:.3f}, log-loss {tm['log_loss']:.4f}, "
             f"Brier {tm['brier']:.4f}, ECE {tm['ece']:.4f}")

# --- limitations ------------------------------------------------------------------
st.divider()
st.subheader("Limitations & data freshness")
st.markdown("""
- **Data window:** results through the 2025-26 season (final: 2026-05-30).
  The 2026-27 season is not yet in the upstream dataset; predictions for it
  use ratings/form frozen at the last available match.
- **No odds/xG/shots:** the public dataset contains results only. Models
  therefore cannot condition on market odds or expected-goals feeds.
- **Neutral venues:** only flagged, not venue-specific (no stadium data).
- **Draws:** the model assigns draw probabilities but rarely argmaxes them;
  see `reports/technical-report.md` for analysis.
- **Calibration:** probabilities are not isotonic/Platt recalibrated in this
  version; ECE is reported for transparency.
""")
