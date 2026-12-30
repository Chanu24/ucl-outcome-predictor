# Models and methods

Notation: a match has home goals $X$, away goals $Y$ and outcome
$y \in \{0,1,2\}$ (home win, draw, away win) after 90 minutes.

## 1. Elo ratings

Club $i$ has rating $R_i$, starting at 1500. For a match at $i$'s ground,

$$E_i = \frac{1}{1 + 10^{-(R_i + H - R_j)/400}}, \qquad R_i' = R_i + K\,g(d)\,(S_i - E_i),$$

with $S_i \in \{1, \tfrac12, 0\}$, $K = 20$ and home edge $H = 65$, or $H = 0$ at a
neutral venue. The margin factor is $g(d) = 1 + 0.15\min(|d|, 3)$. Since
$S_j - E_j = -(S_i - E_i)$, each match moves the same number of points in opposite
directions. These constants are conventional values and were not tuned.

**UCL-only Elo** (`elo_*`) sees Champions League matches. **Cross-competition Elo**
(`xelo_*`) is one table updated by both Champions League and league matches.

- A promoted club starts at the mean of the three lowest current ratings in its
  league, not at 1500, which would overrate it.
- Every league starts at 1500, and only Champions League results move points
  between leagues. The table therefore learns differences between leagues slowly,
  and strong clubs from weaker leagues can be overrated.

**From rating to probabilities.** The closed-form baseline `elo` uses
$P(\text{draw}) = 0.22\,e^{-|\Delta|/250}$ and splits the rest by $E_i$. This is a
heuristic whose 0.22 was set by hand near the overall draw rate, not fitted per
fold, and it assigns too few draws (14.6% on average against 20.1% observed).
`elo_logit` and `xelo_logit` instead fit a multinomial logistic regression on the
rating difference and the neutral flag.

## 2. Opposition-adjusted form

$$\text{adj\_form}_i = \frac{1}{m}\sum_{k=1}^{m} (S_{ik} - E_{ik}), \quad m \le 10,$$

over the club's last 10 matches in covered competitions. A draw away to a
stronger side counts as positive; a narrow home win over a weak side counts for
little. This differs from points per game, which ignores the opponent and venue.

## 3. Poisson-Dixon-Coles

$$\log\lambda = \beta_0 + \beta^\top z, \qquad \log\mu = \gamma_0 + \gamma^\top z,$$

for expected home goals $\lambda$ and away goals $\mu$, where $z$ are standardised
features. Dixon and Coles (1997) adjust the four lowest scores:

$$P(X=x, Y=y) = \tau(x,y)\,\frac{\lambda^x e^{-\lambda}}{x!}\,\frac{\mu^y e^{-\mu}}{y!},$$

$$\tau(0,0)=1-\lambda\mu\rho,\quad \tau(0,1)=1+\lambda\rho,\quad \tau(1,0)=1+\mu\rho,\quad \tau(1,1)=1-\rho,$$

and $\tau = 1$ otherwise.

**The adjustment keeps total probability at 1.** With $c = e^{-\lambda-\mu}$ the four
changes are $-c\lambda\mu\rho$, $+c\lambda\mu\rho$, $+c\lambda\mu\rho$ and $-c\lambda\mu\rho$,
which sum to zero. The marginal distributions are unchanged too, because the
changes cancel along each row and column.

**Estimation** has two stages. The regressions are fitted by maximum likelihood
with a small ridge penalty ($10^{-4}$). Then $\rho$ maximises the likelihood with
$\lambda, \mu$ held fixed; only matches with both scores at most 1 affect it. This
is simpler than Dixon and Coles' joint fit with time-decay weights. For the
selected model the fitted value runs from $-0.14$ to $-0.06$ across the evaluation fits and is
$-0.05$ in the deployment fit, a small shift towards 0-0 and 1-1.

Outcome probabilities are sums over the grid of scores up to 10-10, renormalised.

## 4. When is a draw the most likely result?

The first version of this project said Poisson models structurally cannot favour
a draw. That is false. For equal teams, $\lambda = \mu$, with independent goals,

$$P(X=Y) = e^{-2\lambda} I_0(2\lambda), \qquad P(X>Y) = P(X<Y) = \tfrac12\,(1 - P(X=Y)),$$

where $I_0$ is a modified Bessel function. The draw is likeliest when
$P(X=Y) > \tfrac13$, which holds for $\lambda < 0.88$ goals per team. With
$\rho = -0.05$ the threshold is about 0.94. `tests/test_models.py` checks this.

The data average about three goals a match, so two well-matched teams
usually sit above the threshold, and a gap in strength lowers the draw
probability further. Draw recall of zero follows from taking the most likely
class. It is not evidence that the draw *probabilities* are wrong.

## 5. Other models

- **Logistic regression:** multinomial, L2 penalty with $C = 1$, standardised inputs.
- **Random forest:** 400 trees, depth 12, at least 5 matches per leaf. No class
  weights, because reweighting draws distorts the probabilities being scored.
- **XGBoost:** depth 4, learning rate 0.05. The number of trees is set by early
  stopping on the last training season, then the model is refitted on all
  training seasons.
- **Class frequency:** training-period outcome shares, overall or by stage.

Missing values are replaced by training-fold medians, except in XGBoost, which
handles them itself.

## 6. Scoring

- **Log-loss** $-\frac1n\sum_i \log p_{i,y_i}$ is the primary metric. It is strictly
  proper: the expected score is best only when reporting the true probabilities
  (Gneiting and Raftery, 2007).
- **Brier** $\frac1n\sum_i\sum_k (p_{ik} - \mathbb 1[y_i = k])^2$, from 0 to 2.
- **Top-label ECE** compares confidence with accuracy in ten bins. **Classwise
  ECE** averages the same quantity over the three outcomes. Both are biased
  upwards on small samples, so they are computed on pooled predictions, not
  compared season by season.

## 7. Uncertainty

Let $d_i$ be the difference in log-loss between two models on match $i$. A
moving-block bootstrap (Künsch, 1989) resamples blocks of 30 consecutive matches
and recomputes $\bar d$ 5,000 times; the interval is the 2.5th to 97.5th
percentile. Pairing removes the variation from hard and easy matches that both
models share. Blocks allow for dependence between nearby matches. The test season
has only about six blocks of 30, so its intervals are approximate.

## 8. Explanations

- **Ablation** removes a feature group, refits every fold and reports the change
  in log-loss.
- **Permutation importance** shuffles one feature in the 2024-25 fold.
- **SHAP:** exact TreeSHAP for XGBoost (its built-in implementation). For the
  Poisson model the contribution to $\log\lambda$ is $\beta_j z_j$, which is the exact
  SHAP value if features are independent. They are not: Elo and form overlap, so
  credit is shared arbitrarily between them.

None of these is a causal effect.
