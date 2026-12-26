# Interview preparation

Questions an interviewer could ask, with short answers to understand and then put in
your own words. **Do not claim work you did not do.** AI agents wrote
most of this code; say so, and be ready to explain and defend it.

## Before any interview

Do these yourself. They turn "the AI did it" into "I understand and checked it".

1. Run the pipeline and tests from a fresh clone.
2. Pick five matches with extra time and check their 90-minute scores against
   UEFA's match pages.
3. Check the seven relocated 2020-21 matches in `data/process.py` against a source.
4. Derive the Elo update and the four Dixon-Coles factors on paper.
5. Recompute one number in the report from `reports/metrics/` in your own code.
6. Change one modelling choice, predict what will happen, then test it on the
   walk-forward folds.
7. Fill in "The author" in `AI_CONTRIBUTIONS.md`.

## The project in one minute

I asked whether machine learning or extra league data improves probability forecasts
for Champions League matches. A Poisson goal model did as well as random forests
and XGBoost. League data helped over nine development seasons but not on the
test season, so I report the gain as unconfirmed.

## Method

**Why log-loss and not accuracy?** Accuracy only looks at the likeliest class.
Log-loss scores the whole probability and is strictly proper, so the best expected score
comes from reporting what you believe.

**Why not random cross-validation?** It would train on later matches to predict
earlier ones. Walk-forward folds imitate real use.

**How do you prevent leakage?** Features are read before results are applied, date
by date. Inputs come from an allowlist. Tests alter later and same-day results and
check that features do not move.

**Was there ever a leak?** Yes. Matches from August 2020 were dated August 2019. The
leakage tests passed, because they checked order within the data as dated, and the
dates themselves were wrong. The fix was a check against the competition calendar.
Correcting it, along with the venue flags, slightly improved the scores.

**What does the Dixon-Coles term do?** It shifts probability among 0-0, 1-0, 0-1 and 1-1.
The changes sum to zero, so nothing needs renormalising. Here rho is about -0.05,
which makes 0-0 and 1-1 slightly more likely.

**Why a paired block bootstrap?** Both models face the same matches, so
differencing removes shared difficulty. Blocks allow for dependence between
nearby matches.

## Results

**Your chosen model lost to its simpler version on the test set. Why keep it?**
The selection rule was fixed beforehand. Switching after seeing the test
result would turn the test set into a tuning set. The difference is also well within noise.

**So does league data help?** Unknown. Nine seasons say yes and one says no, with
an interval that covers both. The standard error on 189 matches is about as large
as the expected effect.

**Is the test set clean?** No. Version 1 was scored on it several times. The
first clean test is 2026-27.

**Why did XGBoost not win?** The signal is mostly team strength, which one Elo
difference captures. There are at most about 1,600 training matches in
development, and hyperparameters were not tuned.

**Why does it never predict a draw?** The likeliest class is rarely a draw when teams score
three goals a match. Equal Poisson teams favour a draw only below 0.88 goals each. The draw
probabilities still carry information (AUC 0.60).

**Why did calibration not help?** The models were already close to calibrated,
and a few hundred matches make a noisy calibration set.

**SHAP says Elo matters most, but ablation says removing it costs nothing. Which is
right?** Both. The model uses Elo heavily, but other features carry the same
information and take over when it is removed.

## Harder questions

- How would you put leagues of different strength on one Elo scale?
- What would change if you fitted rho jointly with the regressions?
- Is a 30-match block long enough? How would you decide?
- How would you test the forecasts against betting odds?
- What does the bootstrap interval leave out?
- Coverage of league data grew over time. How does that confound the result?
