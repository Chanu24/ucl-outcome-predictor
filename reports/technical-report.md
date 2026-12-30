# Forecasting Champions League results: do machine learning and league data help?

**Chanujan Sharvananthan** · December 2026 · version 2

The code, analysis and text were produced mainly by AI coding agents. See
[AI_CONTRIBUTIONS.md](../AI_CONTRIBUTIONS.md) for who did what.

## Abstract

We forecast the 90-minute result of UEFA Champions League matches from public
results and ask two questions. Do machine learning models give better
probabilities than structured statistical models? Do domestic league results help?
Using 1,997 Champions League and 30,658 league matches, we compare 13 models over
nine expanding-window seasons (1,183 forecasts) with paired block-bootstrap
intervals. A Poisson-Dixon-Coles model with domestic features has the lowest
log-loss (0.916), but it cannot be distinguished from a random forest or XGBoost
with the same data, or from a logistic regression on cross-competition
Elo difference and venue. In development, domestic data lowered log-loss for the
Poisson model by 0.025 (95% interval 0.007 to 0.044). On the retrospective 2025-26 season the sign
reversed (0.015 worse, interval -0.036 to +0.049), so the benefit remains
unconfirmed. No recalibration gain was statistically clear. We also correct a claim that Poisson
models cannot favour draws.

## 1. Introduction

A football forecast is most useful as a probability, so we judge models by
proper scoring rules, not by accuracy. The Champions League makes this hard: there
are few matches per season, clubs meet from leagues of different strength, and the
format changed in 2024.

**Primary question.** Do features from domestic league results lower log-loss for
the selected model?

**Secondary question.** Do flexible learners give better probabilities than
Elo and Poisson models on the same information?

## 2. Related work

Maher (1982) modelled scores with independent Poisson variables whose means depend
on attack and defence strengths. Dixon and Coles (1997) corrected low scores and
weighted recent matches more. Karlis and Ntzoufras (2003) used a bivariate Poisson
model to allow correlated scores. Hvattum and Arntzen (2010) used Elo rating
differences as covariates in ordered logit models. On calibration,
Niculescu-Mizil and Caruana (2005) compared the predicted probabilities of
supervised learners before and after Platt and isotonic calibration, and Zadrozny and
Elkan (2002) extended such methods to several classes.

## 3. Data

The data come from two public-domain openfootball repositories, pinned to
commits. The target is the result after 90 minutes; extra time and shootouts are
excluded. Home wins make up 47.6% of matches, draws 20.5% and away wins 31.9%.

League data cover England, Germany, Spain, Italy, France, the Netherlands and Portugal
from the first season with continuous file coverage. The v2 snapshot omits the final ten Serie A results for 2024-25 and two interrupted fixtures in May 2026. Missing games can alter later form, rest and Elo. The [separate v2.1 patch](../data/corrections/v2.1/README.md) was excluded from all analyses. Domestic leagues cover 24% of club appearances in
2011-12 and 75% in 2025-26. Details and checks: [data-sources.md](../docs/data-sources.md).

## 4. Method

**Features.** The 56 features use fixture context and results from earlier dates. The 43 base features
use Champions League results only: Elo, form over 5 and 10 matches, career record,
rest, head-to-head and stage. The 13 domestic features are a single Elo table over
all competitions, form relative to Elo expectation, league points and goal
difference over 10 matches, and rest since any match.

**Models.** Class frequencies; closed-form Elo; logistic regression on one Elo
difference; logistic regression, Poisson-Dixon-Coles, random forest and XGBoost, each
with and without domestic features. Derivations: [models.md](../docs/models.md).

**Evaluation.** Within each season, earlier results update the next fixture’s features. Model parameters remain fixed. Each season from 2016-17 to 2024-25 is predicted by models
trained on all earlier seasons. The model with the lowest mean log-loss is
selected. Apart from the number of XGBoost trees, no hyperparameter was tuned.
Paired differences weight each match equally. We use 5,000 paired moving-block bootstrap draws and 95% percentile intervals (Künsch, 1989).

**Protocol.** The comparisons were [written down and committed](../docs/protocol.md)
before version 2 was scored on 2025-26. That season is not a pristine test set, because
version 1 had already been scored on it several times.

**Leakage control.** Only columns on an explicit allowlist can reach a model.
Tests check that features do not change when later or same-day results are altered,
that features served by the dashboard match the training table, and that
dates agree with the competition calendar.

## 5. Results

### 5.1 Walk-forward comparison

![Model comparison](figures/fig1_model_comparison.png)

| Model | Log-loss | Brier | Accuracy | Macro F1 |
|---|---|---|---|---|
| Poisson-Dixon-Coles + domestic | **0.916** | **0.538** | 0.584 | 0.427 |
| Cross-competition Elo logit | 0.923 | 0.541 | 0.585 | 0.427 |
| Random forest + domestic | 0.925 | 0.544 | 0.585 | 0.436 |
| XGBoost + domestic | 0.937 | 0.551 | 0.585 | 0.432 |
| Poisson-Dixon-Coles | 0.940 | 0.552 | 0.576 | 0.421 |
| Random forest | 0.946 | 0.559 | 0.564 | 0.424 |
| Elo logit | 0.954 | 0.559 | 0.574 | 0.420 |
| XGBoost | 0.957 | 0.565 | 0.556 | 0.406 |
| Elo, closed form | 0.963 | 0.563 | 0.571 | 0.414 |
| Logistic regression + domestic | 0.981 | 0.572 | 0.561 | 0.460 |
| Logistic regression | 0.988 | 0.579 | 0.556 | 0.443 |
| Class frequency | 1.053 | 0.637 | 0.458 | 0.209 |
| Class frequency by stage | 1.057 | 0.640 | 0.459 | 0.216 |

*Mean of nine seasons. The figure pools all matches, so its values differ slightly.*

### 5.2 Paired differences

![Paired differences](figures/fig2_paired_differences.png)

| Comparison (first minus second) | Walk-forward, n = 1,183 | Retrospective 2025-26, n = 189 |
|---|---|---|
| **Poisson: with vs without domestic** | **-0.025 [-0.044, -0.007]** | **+0.015 [-0.036, +0.049]** |
| Elo logit: cross-competition vs UCL-only | -0.033 [-0.059, -0.008] | +0.034 [-0.036, +0.070] |
| Logistic regression: with vs without | -0.009 [-0.027, +0.011] | +0.022 [-0.021, +0.050] |
| Random forest: with vs without | -0.021 [-0.032, -0.010] | +0.013 [-0.025, +0.042] |
| XGBoost: with vs without | -0.021 [-0.036, -0.006] | +0.010 [-0.025, +0.036] |
| Selected vs cross-competition Elo logit | -0.007 [-0.019, +0.006] | -0.041 [-0.051, -0.019] |
| Selected vs random forest + domestic | -0.007 [-0.023, +0.011] | +0.005 [-0.021, +0.018] |
| Selected vs XGBoost + domestic | -0.019 [-0.037, +0.003] | -0.007 [-0.023, +0.022] |

*Log-loss; negative favours the first model. Blocks of 30 matches.* Blocks of 10 or 60 change
one walk-forward conclusion: with blocks of 10 the interval against XGBoost just excludes zero.

### 5.3 Retrospective season

The selected model scored 0.950 log-loss, 0.560 Brier and 0.561 accuracy on
2025-26. Its version without domestic features scored 0.935. All five domestic
variants did worse than their base versions, though no interval excludes zero.

**The primary hypothesis is therefore not confirmed.** Two points help interpret this:

- *Power.* The per-match difference has a standard deviation of 0.30, so 189
  independent matches would give a standard error of about 0.022. This approximation ignores temporal dependence. A true gain of 0.025 would often
  be missed.
- *Exploratory interpretation.* Initializing different leagues at a common Elo level may distort comparisons. The observed results do not isolate that mechanism. A future league adjustment needs a prospectively specified evaluation.

![Log-loss by season](figures/fig6_by_season.png)

### 5.4 Calibration

![Reliability](figures/fig3_reliability.png)

The selected model had small aggregate calibration errors
(top-label ECE 0.037, classwise 0.038, on 2019-20 to 2024-25). Each season was then recalibrated using only
earlier out-of-fold forecasts:

| Model | None | Isotonic | Platt |
|---|---|---|---|
| Poisson-Dixon-Coles + domestic | **0.898** | 0.912 | 0.904 |
| Random forest + domestic | **0.908** | 0.922 | 0.918 |
| XGBoost + domestic | **0.910** | 0.929 | 0.925 |
| Cross-competition Elo logit | **0.911** | 0.916 | 0.911 |
| Logistic regression + domestic | 0.941 | 0.930 | 0.930 |
| Elo, closed form | 0.943 | 0.949 | **0.934** |

*Log-loss, n = 808.* No improvement has an interval that excludes zero. Four of
the deteriorations do: isotonic for Poisson and XGBoost, Platt for random forest and XGBoost.
These intervals are descriptive because multiple comparisons were made. The method labelled Platt fits multinomial logistic regression to log probabilities.

### 5.5 Draws

![Draws](figures/fig4_draws.png)

No forecast of the selected model has the draw as its likeliest result, so its draw recall is zero. This
is not a structural limit of Poisson models: for equal independent Poisson means the draw is
likeliest below 0.88 expected goals each ([derivation](../docs/models.md)).
Matches here average three goals in total.

In development, draw probabilities discriminate modestly. They range up to 0.34, they rise with the
observed rate across quintiles (11.8% to 28.8%), and their AUC is 0.60. They are slightly too high:
the mean is 0.226 against an observed rate of 0.201 (difference 0.025, interval 0.003 to
0.050).

### 5.6 What the models use

![Importance](figures/fig5_importance.png)

The cross-competition Elo difference is the most important feature by SHAP and by
permutation in both models examined. Yet removing any single feature group, that one
included, changes walk-forward log-loss by less than 0.006, with every interval including zero.
The groups carry overlapping information about team strength, so importance scores
should not be read as unique contributions.

### 5.7 Where forecasts fail

Log-loss is 1.04 when ratings are within 75 points and 0.71 when they differ by more than
175. Quarterfinals (1.13) are harder than group matches (0.89). Finals and
playoffs have too few matches to compare models.

## 6. Discussion

The development scores do not establish that a more flexible learner would improve predictions. A two-variable logistic regression on cross-competition Elo came
within 0.008 of the best model in development. It was also the worst non-trivial model in
2025-26, which shows how unstable rankings are over 189 matches.

The gap between development and the retrospective season is the main lesson. Nine seasons pointed to
a benefit; the tenth did not. Reporting only the walk-forward result would have overstated the
evidence.

## 7. Limitations

1. The 2025-26 season is a retrospective check, not an untouched test: version 1 had been
   scored on it, and it is small. Figures and file names still label it "test".
2. League data exist for seven leagues only, and coverage grows over time, so the
   value of domestic features is confounded with period and with league.
3. All leagues start with equal Elo ratings.
4. There are no lineups, injuries, shots or betting odds. Without odds we cannot say
   how far these forecasts are from the market.
5. Only 28 matches are at neutral venues, which limits the precision of any estimated venue effect.
   Models also treat the first-named team in a final as the home side.
6. Apart from XGBoost tree count, we did not search hyperparameters. Other settings could change the rankings.
7. Intervals are not corrected for multiple comparisons.
8. The bootstrap reflects variation between matches, not uncertainty from
   refitting the models.

## 8. Corrections to version 1

Version 1 misdated 11 matches of August 2020 by a year, flagged the wrong
season's knockouts as neutral, and compared models trained on different data.
The archived Poisson walk-forward log-loss was 0.944, compared with 0.940 in v2. This comparison does not isolate individual code changes. Its results are [archived](metrics/v1_archive/README.md) unchanged.

## 9. Next steps

1. Freeze the next protocol before inspecting any new UCL outcomes. Use 2026-27 as a prospective test only if it remains unseen.
2. Before that, specify a league-strength adjustment for cross-competition Elo.
3. Compare with bookmaker odds if a source with suitable terms is found.

## References

1. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32. https://doi.org/10.1023/A:1010933404324
2. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD '16*, 785-794. https://doi.org/10.1145/2939672.2939785
3. Dixon, M. J., & Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. *JRSS Series C*, 46(2), 265-280. https://doi.org/10.1111/1467-9876.00065
4. Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*, 102(477), 359-378. https://doi.org/10.1198/016214506000001437
5. Hvattum, L. M., & Arntzen, H. (2010). Using ELO ratings for match result prediction in association football. *International Journal of Forecasting*, 26(3), 460-470. https://doi.org/10.1016/j.ijforecast.2009.10.002
6. Karlis, D., & Ntzoufras, I. (2003). Analysis of sports data by using bivariate Poisson models. *JRSS Series D*, 52(3), 381-393. https://doi.org/10.1111/1467-9884.00366
7. Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics*, 17(3), 1217-1241. https://doi.org/10.1214/aos/1176347265
8. Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56-67. https://doi.org/10.1038/s42256-019-0138-9
9. Maher, M. J. (1982). Modelling association football scores. *Statistica Neerlandica*, 36(3), 109-118. https://doi.org/10.1111/j.1467-9574.1982.tb00782.x
10. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *ICML '05*, 625-632. https://doi.org/10.1145/1102351.1102430
11. Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *KDD '02*, 694-699. https://doi.org/10.1145/775047.775151
