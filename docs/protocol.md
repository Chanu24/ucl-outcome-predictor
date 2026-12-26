# Evaluation protocol (v2)

Written and committed **before** the v2 models were scored on 2025-26. The
commit history shows the order.

## Data roles

| Seasons | Role |
|---|---|
| 2011-12 to 2015-16 | training only (Elo warm-up) |
| 2016-17 to 2024-25 | nine expanding-window walk-forward folds; all development and selection |
| 2025-26 | test season, scored by `train --final-test` |

**The test season is not pristine.** v1 of this project scored 2025-26 several
times (final evaluation, calibration comparison, permutation importance, draw
analysis). No v2 decision used it, but v2 was designed by someone who knew the
v1 test numbers. Treat the v2 test result as a consistency check. The first
clean test will be 2026-27, once openfootball publishes it.

## Fixed before the test run

- **Models:** the 13 entries of `MODELS` in `evaluation/walkforward.py`.
  Hyperparameters were not tuned, except the XGBoost tree count, which is
  chosen by early stopping on the last training season of each fold.
- **Domestic features:** window (10), rest cap (30 days), Elo constants and the
  promoted-club rule were set once from convention, not searched.
- **Selection rule:** lowest mean per-season walk-forward log-loss.
  Selected: `poisson_dom`.
- **Primary metric:** log-loss. Brier, ECE and accuracy are secondary.
- **Primary question:** do domestic features lower log-loss for the selected
  learner (`poisson_dom` vs `poisson`)?
- **Secondary comparisons:** the other pairs in `COMPARISONS` in
  `evaluation/experiments.py`.
- **Intervals:** 95% percentile intervals from a paired moving-block bootstrap
  of per-match log-loss differences (5,000 resamples, blocks of 30 consecutive
  matches; 10 and 60 as sensitivity checks). There is no correction for
  multiple comparisons, so secondary intervals are descriptive.

## Reporting rules

- The test table lists every model, not only the selected one.
- A difference whose interval includes zero is reported as not distinguishable.
- v1 numbers stay in `reports/metrics/v1_archive/` and are not edited.
