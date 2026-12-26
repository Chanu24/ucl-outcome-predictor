# v1 results (archived, superseded)

Metrics exactly as produced before the Phase 4 audit. Kept so the historical
record is not rewritten. The walk-forward and test tables were reproduced
bit-for-bit on Python 3.12 before anything was changed.

Do not cite these as current results. Known defects:

1. **Date leakage.** The 11 matches of August 2020 (2019-20 knockouts) were
   dated August 2019, so their results fed the features of the 2019-20 group
   stage.
2. **Wrong neutral-venue flags.** All 2020-21 knockouts were flagged neutral;
   the actual Lisbon single-leg ties (2019-20) were not.
3. **Poisson regression did not converge** (unscaled features, iteration limit).
4. `bootstrap_ci.csv` compares a Poisson model trained through 2024-25 with
   competitors trained only through 2023-24.
5. `calibration_results.csv` uses an ECE summed over three classes, which is
   not comparable to the top-label ECE in `test_metrics.csv`.
6. The 2025-26 test season was used for calibration comparison, permutation
   importance and draw analysis, so it was observed more than once.
7. `figures/11_calibration_by_class.png` compares all three class
   probabilities with the *draw* indicator, so its home and away panels are
   meaningless.
