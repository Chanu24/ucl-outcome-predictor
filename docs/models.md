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

### Independent Poisson goals

The independent Poisson model assumes goals scored by home and away teams
are independent Poisson random variables:

```
P(X_h = i, X_a = j) = Pois(i; λ_h) · Pois(j; λ_a)
```

where `λ_h` and `λ_a` are the expected goals for home and away teams,
modelled as log-linear functions of features:

```
log λ_h = β_h · x_h,   log λ_a = β_a · x_a
```

These are fitted via two separate Poisson generalized linear models (GLMs)
using iteratively reweighted least squares (IRLS) as implemented in
`sklearn.linear_model.PoissonRegressor`.

Outcome probabilities are obtained by summing over the scoreline grid (truncated
at MAX_GOALS = 10, which captures >99.9% of probability mass):

```
P(home win)  = Σ_{i>j} P(i,j)
P(draw)      = Σ_i P(i,i)
P(away win)  = Σ_{i<j} P(i,j)
```

### Dixon-Coles (1997) low-score adjustment

The independence assumption is empirically false: low-scoring draws (0-0, 1-1)
occur more frequently than the product of independent Poisson probabilities would
predict. Dixon and Coles (1997) introduced a correlation adjustment that
multiplies the four low-score cells by a factor `τ`:

```
τ(0,0) = 1 - λ_h λ_a ρ      τ(0,1) = 1 + λ_h ρ
τ(1,0) = 1 + λ_a ρ          τ(1,1) = 1 - ρ
```

The correlation parameter `ρ` is estimated by 1-D maximum likelihood on the
training fold:

```
L(ρ) = Σ_{(h,a) ∈ {0,0,0,1,1,0,1,1}} n_{h,a} · log[τ(h,a) · P_ind(h,a)]
```

where `P_ind(h,a)` is the independent Poisson probability and `n_{h,a}` is the
count of matches with that scoreline. We maximize `L(ρ)` using
`scipy.optimize.minimize_scalar` with bounds `[-0.5, 0.5]`.

**Interpretation of ρ:**
- `ρ > 0`: positive correlation (more low-scoring draws than independence predicts)
- `ρ < 0`: negative correlation (fewer low-scoring draws)
- `ρ ≈ 0`: independence approximately holds

In our data, `ρ ≈ -0.05`, indicating weak negative correlation.

### Full scoreline probability with Dixon-Coles

The adjusted probability for any scoreline `(h,a)` is:

```
P_adj(h,a) = τ(h,a) · P_ind(h,a)  for (h,a) ∈ {(0,0), (0,1), (1,0), (1,1)}
P_adj(h,a) = P_ind(h,a)           otherwise
```

The probabilities are then renormalized to sum to 1 before computing outcome
probabilities.

**Why draws are never argmax in our fitted model:**

The independent Poisson model structure can theoretically predict draws as the
maximum-probability class when teams are evenly matched (λ_h ≈ λ_a). However,
in our fitted model on UCL data, the Elo differences and form features typically
produce unequal λ_h and λ_a values, causing the product P(h)·P(a) to be maximized
when one team scores more than the other.

Empirical evidence from the 2025-26 test set:
- Observed draw frequency: 18.0% (34/189 matches)
- Mean predicted draw probability: 22.0%
- Median predicted draw probability: 23.7%
- Maximum predicted draw probability: 28.2%
- Draws as argmax predictions: 0%

The model actually overpredicts draws on average (22% vs 18% observed), but
the maximum draw probability never exceeds 28.2%, while home/away probabilities
regularly exceed 40-50%. This is a property of our specific data distribution
and fitted parameters, not a fundamental limitation of Poisson models.

In theory, for evenly matched teams (Elo diff ≈ 0, similar form), the Poisson
model could predict draws as argmax. The lack of such predictions in our results
reflects the distribution of UCL fixtures, which typically feature stronger vs
weaker teams rather than perfectly balanced matchups.

**Potential remedies** (not implemented):
- A dedicated draw-vs-non-draw binary classifier could improve draw prediction
- A Bayesian hierarchical model that shares strength across scorelines
- A correlated Poisson model (bivariate Poisson) instead of independent Poisson

**Limitations:**
- Goal independence ignores time-varying game-state effects (red cards,
  tactical substitutions, score effects)
- `λ` is constant over the match; no time decay as in the full Dixon-Coles model
- Only corrects the four lowest scorelines; higher correlations are ignored
- The adjustment is a multiplicative factor, not a full copula or correlated
  Poisson model

## 5. Random forest / XGBoost

- RandomForest: 400 trees, max_depth 12, min_samples_leaf 5,
  class_weight="balanced_subsample" — handles nonlinearity/interactions but
  probabilities are histogram-based and often poorly calibrated.
- XGBoost: 400 rounds, depth 4, lr 0.05, subsample/colsample 0.8,
  multi:softprob — gradient-boosted trees with second-order gradients.

Both are discriminative models; calibration is applied post-hoc if needed
(isotonic/Platt on validation only).

## 6. Statistical vs Machine Learning Approaches

### Statistical models (Elo, Poisson, Logistic Regression)

**Characteristics:**
- **Interpretability**: Parameters have clear mathematical meaning (Elo ratings,
  log-linear coefficients). Elo ratings map directly to win probabilities via
  the logistic formula; Poisson λ parameters map to expected goals.
- **Assumptions**: Explicit probabilistic assumptions (independence in Poisson,
  log-odds linearity in logistic regression). Violations can be diagnosed and
  documented.
- **Data efficiency**: Often perform well with smaller datasets because they
  encode strong domain priors (e.g., football scoring follows approximately
  Poisson distributions).
- **Calibration**: Tend to be better calibrated by construction because they
  directly model probabilities rather than ranking scores.
- **Explainability**: Feature importance derived from coefficient magnitudes
  (logistic regression) or first principles (Elo ratings).

**Limitations:**
- May underfit if true relationships are highly nonlinear or involve complex
  interactions.
- Manual feature engineering required to capture interactions (e.g., Elo × form).
- Limited expressiveness for capturing arbitrary patterns in the data.

### Machine Learning models (Random Forest, XGBoost)

**Characteristics:**
- **Expressiveness**: Can capture arbitrary nonlinearities and interactions
  automatically without manual feature engineering.
- **Performance**: Often achieve better ranking accuracy on complex datasets
  when sufficient data is available.
- **Regularization**: Built-in mechanisms (tree depth, regularization parameters)
  to prevent overfitting.
- **Feature importance**: Built-in measures (Gini importance, SHAP values) for
  understanding which features drive predictions.

**Limitations:**
- **Interpretability**: Decisions are distributed across hundreds of trees;
  individual predictions are harder to explain than a single equation.
- **Calibration**: Often poorly calibrated out-of-the-box; require post-hoc
  calibration (isotonic regression, Platt scaling) which adds complexity.
- **Data requirements**: May require more data to learn complex patterns reliably.
- **Overfitting risk**: Can memorize noise in small datasets; careful tuning
  and validation required.

### Empirical comparison in this project

On the UCL dataset (1,997 matches, 2011-2025):

| Model | Type | Walk-forward log-loss | Test accuracy | Calibration (ECE) |
|-------|------|----------------------|--------------|------------------|
| Poisson + Dixon-Coles | Statistical | 0.944 | 0.582 | 0.036 |
| Logistic Regression | Statistical | 0.992 | 0.557 | 0.081 |
| Random Forest | ML | 0.963 | 0.550 | 0.286 (uncalibrated) |
| XGBoost | ML | 1.140 | 0.520 | 0.112 (uncalibrated) |

**Key observations:**
1. The Poisson model (statistical) achieves the best log-loss, suggesting that
   the goal-scoring process is well-captured by the Poisson assumption with the
   Dixon-Coles correction.
2. ML models do not substantially outperform statistical models on this dataset,
   likely because the feature set (Elo, form) is already highly informative and
   the dataset size is moderate.
3. Calibration is a significant issue for tree-based models; ECE improves from
   0.286 to 0.001 after isotonic calibration on validation data.
4. All models struggle with draw prediction (draw recall ≈ 0), a known hardness
   in football prediction due to the inherent stochasticity of low-scoring
   matches.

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
