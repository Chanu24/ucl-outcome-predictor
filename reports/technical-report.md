# Technical Report — UEFA Champions League Outcome Predictor

**Author:** Chanujan Sharvananthan
**Repository:** `ucl-outcome-predictor`
**Date:** December 2026

---

## 1. Abstract

We build and evaluate a reproducible machine-learning pipeline that predicts
the regulation-time result (home win / draw / away win) of UEFA Champions
League fixtures from 1,997 historical matches spanning the 2011-12 to
2025-26 seasons. Features are restricted to information available before
kickoff — Elo ratings, rolling form, rest days, head-to-head and competition
context — and leakage is controlled by construction and by automated
invariance tests. Seven model families are compared under chronological
walk-forward validation; a Poisson goal model with a Dixon-Coles low-score
correction achieves the best held-out log-loss (0.935) and accuracy (0.582)
on the untouched 2025-26 season, narrowly ahead of the Elo baseline
(0.964 / 0.568 walk-forward). The results confirm that simple, well-calibrated
statistical models are competitive with gradient-boosted trees on this
dataset size, and that draw prediction remains the dominant source of error.

## 2. Introduction

Forecasting football match outcomes is a canonical applied-ML problem: the
target is a three-class categorical variable, the signal is noisy, and the
data arrive as a time series in which naive random splits leak future
information. The Champions League is a particularly interesting domain —
it combines extreme team-strength heterogeneity, two-legged knockout ties,
a 2024 format change from groups to a Swiss league phase, and a COVID
season (2019-20) truncated at the round of 16.

This project asks whether machine-learning models that incorporate historical
team strength and recent performance can produce *better-calibrated*
predictions than traditional statistical approaches — where calibration, not
raw accuracy, is the operative word.

## 3. Research question

> Can machine learning models incorporating historical team strength and
> recent performance produce better-calibrated UEFA Champions League match
> predictions than traditional statistical approaches?

Sub-questions investigated empirically:

1. Does a structured goal-based model (Poisson + Dixon-Coles) beat
   discriminative classifiers on proper scoring rules?
2. How much predictive value do rolling form features add beyond Elo?
3. Where does every model fail — draws, mismatches, new-era fixtures?

## 4. Related work

- **Maher (1982)** modelled football scores as independent Poisson variables
  and noted the under-prediction of low scores and draws.
- **Dixon & Coles (1997)** introduced the τ-correction for the four lowest
  scorelines, estimated by maximum likelihood — the adjustment we implement.
- **Hvattum & Arntzen (2010)** showed Elo ratings are strong predictors of
  football results, typically outperforming more complex classifiers on
  small datasets — consistent with our Elo baseline results.
- **Chen & Guestrin (2016)** (XGBoost) and **Breiman (2001)** (Random
  Forests) provide the gradient-boosted and bagged tree baselines.
- **Niculescu-Mizil & Caruana (2005)** document that boosted trees tend to be
  overconfident and benefit from calibration — relevant to our XGBoost
  log-loss result.

## 5. Dataset and preprocessing

**Source:** `openfootball/champions-league` (GitHub, CC0 1.0), files `cl.txt`
per season. Alternatives were investigated and rejected: football-data.co.uk
no longer publishes UCL CSVs; the ClubElo CSV API is deprecated; Kaggle/HF
mirrors add no provenance. Full details: `docs/data-sources.md`.

**Coverage:** 1,997 matches, 108 canonical clubs, 15 seasons
(2011-12 → 2025-26). The 2025-26 season is complete (final 2026-05-30);
the 2026-27 season is not yet published upstream.

**Preprocessing** (`src/ucl_predictor/data/`):

- Football.TXT parser recovers regulation scores from `a.e.t.`/`pen.`
  annotations; interpretation verified against UEFA match reports.
- Date headers without years are resolved via season bounds.
- Team names canonicalised through an explicit alias table (136 observed
  spellings → 108 clubs); fuzzy matching was rejected to avoid merging
  distinct clubs (e.g., Sparta Praha vs Slavia Praha).
- Stage categories normalised across the 2024 format change and the 2020-21
  `Gruppe` header typo.
- Neutral-site flags: every final + all 2020-21 knockout matches (single-leg
  Lisbon tournament; final in Porto).
- No rows dropped; no fabricated values. Data-quality report:
  `reports/data_quality_report.md`.

**Target:** `Y ∈ {0,1,2}` = home win / draw / away win at regulation time.
Empirical distribution: 47.6% / 20.5% / 31.9%.

## 6. Mathematical methodology

Full derivations in `docs/models.md`. Summary:

- **Elo (from scratch):** `E_i = 1/(1+10^{-Δ/400)}`, update
  `R' = R + K·g(GD)·(S−E)` with `K=20`, home edge 65 points,
  `g(GD)=1+min(|GD|,3)·0.15`.
- **Poisson + Dixon-Coles:** independent Poisson goals with log-linear λ on
  team-strength features; τ-correction on cells (0,0),(0,1),(1,0),(1,1) with
  ρ fit by 1-D maximum likelihood per fold.
- **Multinomial logistic regression:** softmax over linear scores.
- **Random Forest / XGBoost:** standard implementations, histogram/gradient
  boosting respectively.

## 7. Experimental design

- **Splits (chronological only):** train ≤ 2023-24, validation 2024-25,
  held-out test 2025-26.
- **Model selection:** 9-fold expanding-window walk-forward backtest over
  2016-17 → 2024-25; selection by mean log-loss.
- **Metrics:** accuracy, balanced accuracy, macro P/R/F1, log-loss,
  multiclass Brier, ECE, confusion matrices, per-stage breakdowns.
- **Leakage control:** features use only prior matches; automated tests
  (`tests/test_features.py`) prove truncation invariance; imputers/scalers
  are fit inside each fold; no odds columns exist in this dataset.
- Reproducibility: fixed seeds, manifest-hashed raw data, CI pipeline.

## 8. Results

Walk-forward means (9 folds):

| model | log-loss | accuracy | macro F1 | Brier |
|---|---|---|---|---|
| **Poisson + DC** | **0.944** | **0.569** | 0.416 | **0.555** |
| Random Forest | 0.963 | 0.550 | 0.451 | 0.570 |
| Elo | 0.964 | 0.568 | 0.410 | 0.564 |
| LogReg | 0.992 | 0.557 | 0.435 | 0.581 |
| Frequency | 1.053 | 0.458 | 0.209 | 0.637 |
| XGBoost | 1.140 | 0.520 | 0.427 | 0.647 |

Held-out test (2025-26, Poisson+DC, refit ≤2024-25): accuracy **0.582**,
log-loss **0.935**, Brier **0.551**, ECE **0.036**. Full tables:
`reports/metrics/`.

**Interpretation.** The structured Poisson model is best calibrated — its
goal-based inductive bias regularizes effectively on ~1,800 training
fixtures. XGBoost's poor log-loss despite mid-pack accuracy indicates
overconfidence, consistent with Niculescu-Mizil & Caruana (2005). The Elo
baseline is remarkably strong: rating dynamics alone nearly match the best
ML model, echoing Hvattum & Arntzen (2010).

**Draws.** No model ever argmaxes the draw class (draw recall = 0 on test).
Draw *probabilities* are nonetheless assigned (~0.25 mean for Poisson+DC).
This is structural: decisive classes split probability mass. Reported
honestly rather than tuned away.

## 9. Discussion

- **Calibration > accuracy** for this task: the best model wins on log-loss
  and Brier, not accuracy.
- **Form features add modest value** beyond Elo (correlation analysis in
  `notebooks/01_eda.ipynb`); most signal is team-strength level.
- **Format change:** the 2024 Swiss phase increased fixtures/team; stage
  one-hots absorb some of this, but era effects remain a limitation.
- **Uncertainty sources:** squad turnover between seasons, injuries/lineups
  (unobserved), motivation in dead rubbers, and single-match variance.

## 10. Limitations

1. Results-only data — no shots, xG, possession, or player availability for
   the full window (documented; not silently imputed).
2. No betting-odds benchmark for UCL (unlike domestic leagues on
   football-data.co.uk); market-efficiency comparisons are impossible here.
3. Elo warm-up begins 2011-12 — early-season ratings are prior-dominated.
4. Neutral venues flagged but not distinguished by stadium.
5. Draw argmax failure; calibration is pre-hoc, not isotonic/Platt-refit.
6. Upstream data quality is trusted; spot checks found no errors, but the
   corpus is community-maintained.

## 11. Future research

- Integrate football-data.co.uk domestic-league results for off-UCL form.
- StatsBomb open-data xG/shots where coverage exists.
- Dixon-Coles time-dependence or bivariate Poisson extensions.
- Isotonic/Platt calibration fitted strictly on validation.
- Qualification-progression task as a separate binary problem.
- Live dashboard refresh once 2026-27 upstream data lands.

## 12. References

1. Maher, M. J. (1982). Modelling association football scores. *Statistica
   Neerlandica*, 36(2), 109–118.
2. Dixon, M. J., & Coles, S. G. (1997). Modelling association football scores
   and inefficiencies in the football betting market. *Journal of the Royal
   Statistical Society: Series C*, 46(2), 265–280.
3. Hvattum, L. M., & Arntzen, H. (2010). Using ELO ratings for match result
   prediction in association football. *International Journal of Forecasting*,
   26(3), 460–470.
4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting
   system. *KDD '16*, 785–794.
5. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
6. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities
   with supervised learning. *ICML '05*, 625–632.
7. openfootball. *champions-league* dataset, CC0 1.0.
   https://github.com/openfootball/champions-league
