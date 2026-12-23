# Progress Log

Maintained per project spec. Updated at every milestone commit.

## Milestone status

| # | Milestone | Status |
|---|-----------|--------|
| M1 | Repository scaffold | done |
| M2 | Data acquisition pipeline | done |
| M3 | Cleaning + data quality report | done |
| M4 | EDA notebooks + figures | done |
| M5 | Leakage-safe feature engineering | done |
| M6 | Model suite + walk-forward evaluation | done (first pass) |
| M7 | Evaluation, calibration, explainability | done (Phase 2) |
| M8 | Streamlit dashboard | done (v1) |
| M9 | Test suite + CI | done (v1) |
| M10 | Technical report + README + interview guide | done (v1) |

## Completed work

- **M1 scaffold**: git repo, `pyproject.toml` (src layout), `requirements.txt`,
  `configs/config.yaml`, LICENSE (MIT), PROGRESS.md, `.github/workflows` dir.
- **M2 data acquisition**: `ucl_predictor.data.fetch` downloads
  `cl.txt` for all 15 seasons (2011-12 → 2025-26) from
  `openfootball/champions-league` (CC0), with SHA-256 manifest.
  football-data.co.uk UCL CSVs are 404 (discontinued); ClubElo API deprecated;
  both documented in `docs/data-sources.md`.
- **M3 cleaning**: Football.TXT parser (`data/parse.py`) recovering
  regulation scores from `a.e.t.`/`pen.` notation (verified against
  UEFA/BBC records); year inference for yearless date headers; stage
  normalization across the 2024 format change; canonical team mapping
  (136 spellings → 108 clubs, explicit alias table); neutral-site flags
  (finals + 2020-21 Lisbon knockout); `reports/data_quality_report.md`.
  Result: 1,997 matches, 0 dropped, 0 duplicates.
- **M5 features**: `features/build.py` — Elo (from scratch, `models/elo.py`),
  career win%, last-5/10 form (PPG, GF/GA, win%, clean sheets), rest days,
  head-to-head, stage one-hots, neutral/format flags. All strictly
  pre-match; `tests/test_features.py` proves truncation invariance.
- **M6/M7 models (Phase 1)**: baselines (frequency, Elo), multinomial logistic
  regression, Poisson goal model with Dixon-Coles ρ (ML-estimated),
  RandomForest, XGBoost. Walk-forward backtest (9 expanding folds,
  2016-17→2024-25) + chronological split train ≤2023-24 / val 2024-25 /
  test 2025-26.
- **M7 evaluation (Phase 2)**: Added permutation importance, feature ablation,
  draw prediction analysis, probability calibration (isotonic/Platt on validation),
  bootstrap confidence intervals (block bootstrap, temporal dependence).
  Expanded Dixon-Coles mathematical derivation in `docs/models.md`. Added
  statistical vs ML model comparison. Domestic league data investigated:
  openfootball domestic leagues are CC0-licensed; football-data.co.uk domestic
  CSVs are not suitable (terms prohibit AI/commercial use). Documented in
  `docs/data-sources.md`. SHAP analysis skipped due to compatibility issues
  with current shap version.

## Key experimental results (first pass)

Walk-forward mean log-loss (lower is better):

| model | log_loss | accuracy | macro F1 |
|---|---|---|---|
| poisson (Dixon-Coles) | 0.944 | 0.569 | 0.416 |
| random_forest | 0.963 | 0.550 | 0.451 |
| elo | 0.964 | 0.568 | 0.410 |
| logreg | 0.992 | 0.557 | 0.435 |
| frequency | 1.053 | 0.458 | 0.209 |
| frequency_by_stage | 1.057 | 0.459 | 0.216 |
| xgboost | 1.140 | 0.520 | 0.427 |

Held-out test (2025-26, Poisson): accuracy 0.582, log_loss 0.935,
Brier 0.551, ECE 0.036. **Draws are never the argmax prediction** —
draw probabilities are assigned (~20%) but home/away classes dominate
the max; draw recall = 0. This is a known hardness of 3-way football
prediction and will be analysed, not hidden.

## Data sources

- Primary: openfootball/champions-league `cl.txt`, CC0 1.0 — 1,997 matches.
- Auxiliary files fetched but excluded: clq/el/conf qualifiers.
- football-data.co.uk UCL CSVs: unavailable (404). ClubElo API: deprecated.
  Details in `docs/data-sources.md`.

## Blockers / open questions

- 2026-27 season (current) not yet published upstream; refetch later for
  live predictions/dashboard freshness.
- No shot/xG/possession feed for full window — features limited to
  results-derived statistics (documented limitation).
- Draw argmax problem: consider reporting draw-probability calibration
  separately; possibly a dedicated draw-vs-rest analysis.
- XGBoost underperforms — likely needs calibration/tuning; keep honest
  negative result or justify a variant.
