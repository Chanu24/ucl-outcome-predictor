# Mathematical Methodology

This document records the mathematical foundations of each model, its
assumptions, optimization, and limitations. It is the engineering companion
to `reports/technical-report.md`.

## Notation

For a fixture, let the regulation-time goals be `(X_h, X_a)` and the outcome
`Y ∈ {0, 1, 2}` (home win / draw / away win). All models predict
`P(Y = k | history)` using only information available before kickoff.

## 1. Frequency baseline

`P(Y=k) = (n_k + α) / (n + 3α)`, the Laplace-smoothed empirical class
distribution of the training period (optionally per stage). Represents the
no-information benchmark.

## 2. Elo model (implemented from scratch)

Ratings `R_i` update after each match:

```
E_i = 1 / (1 + 10^(-(R_i + H_i - R_j - H_j)/400))
R_i' = R_i + K·g(GD)·(S_i - E_i)
```

- `H_home = 65` Elo points (home-advantage offset, applied to the home club
  only in the expectation, not stored in the rating).
- `g(GD) = 1 + min(|GD|, 3)·0.15` for decisive results; `1` for draws —
  a goal-difference multiplier in the style of ClubElo.
- `K = 20`, initial rating 1500.

Outcome probabilities map the pre-match Elo difference `Δ = R_h - R_a` through
the logistic expectation plus an empirical draw decay:

```
P(draw) = 0.22·exp(-|Δ|/250), capped at 0.30
P(home) = (1 - P(draw))·σ((Δ + H)/400·ln10-scaled logistic)
```

This draw term is a documented approximation, not a fitted model; the
Poisson/ML models supersede it.

## 3. Multinomial logistic regression

`P(Y=k|x) = exp(w_k·x) / Σ_j exp(w_j·x)`, fit by maximum likelihood (L-BFGS).
Linear in features; assumes log-odds linearity — a deliberately simple
interpretable baseline.

## 4. Poisson goal model (with Dixon-Coles adjustment)

Independent Poisson goals:

```
P(X_h=i, X_a=j) = Pois(i; λ_h)·Pois(j; λ_a)
log λ_h = β_h·x_h,   log λ_a = β_a·x_a     (Poisson GLMs, IRLS)
```

Outcome probabilities sum the scoreline grid. The **Dixon-Coles (1997)**
correction multiplies the four low-score cells by `τ`:

```
τ(0,0) = 1 - λ_h λ_a ρ      τ(0,1) = 1 + λ_h ρ
τ(1,0) = 1 + λ_a ρ          τ(1,1) = 1 - ρ
```

with `ρ` estimated by 1-D maximum likelihood on the training fold
(`scipy.optimize.minimize_scalar`, bounded [-0.5, 0.5]). This corrects the
well-known under-prediction of low-scoring draws by the independent model.

**Limitations:** goal independence ignores correlation (game state, red
cards, score effects); λ is constant over the match; no Dixon-Coles-style
time dependence.

## 5. Random forest / XGBoost

- RandomForest: 400 trees, max_depth 12, min_samples_leaf 5,
  class_weight="balanced_subsample" — handles nonlinearity/interactions but
  probabilities are histogram-based and often poorly calibrated.
- XGBoost: 400 rounds, depth 4, lr 0.05, subsample/colsample 0.8,
  multi:softprob — gradient-boosted trees with second-order gradients.

Both are discriminative models; calibration is applied post-hoc if needed
(isotonic/Platt on validation only).

## 6. Evaluation protocol

- Chronological splits: train ≤ 2023-24, validation 2024-25, test 2025-26.
- Walk-forward expanding-window backtest over 2016-17 → 2024-25 for model
  selection (9 folds).
- Metrics: accuracy, balanced accuracy, macro P/R/F1, log loss, multiclass
  Brier score, ECE, confusion matrices, per-stage/per-season breakdowns.
- The test season is touched exactly once, after selection.

## Leakage control

- Features use only matches strictly before the fixture date.
- Elo ratings are emitted pre-match.
- `tests/test_features.py` proves truncation invariance and that corrupting
  future results cannot change past features.
- Imputers/scalers are fit inside each training fold only.
- Betting-odds columns do not exist in this dataset; where odds appear in
  other sources they are benchmark-only by policy (see config.yaml).
