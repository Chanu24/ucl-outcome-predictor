# Reproducibility

## Baseline v2

Use Python 3.12 in a clean checkout with internet access. The correction CSV is outside the pipeline. Compare incoming bytes with a **pre-run copy** of the tracked manifests, since fetch writes manifests. The [native macOS procedure](docs/macos-test.md) includes a cross-platform Python verification block. Use a disposable directory for reproduction to protect local figures and metrics.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e . --no-deps
python -m ucl_predictor.pipeline
```

## Steps

| Command (`python -m ...`) | Output |
|---|---|
| `ucl_predictor.data.fetch` | `data/raw/openfootball/` |
| `ucl_predictor.data.domestic` | `data/raw/football_json/`, `data/processed/domestic.parquet` |
| `ucl_predictor.data.parse --out data/processed/matches.parquet` | parsed matches |
| `ucl_predictor.data.process` | `matches_clean.parquet`, `reports/data_quality_report.md` |
| `ucl_predictor.features.build` | `features.parquet` (56 features) |
| `ucl_predictor.models.train` | walk-forward metrics, `models/deployment.joblib` |
| `ucl_predictor.models.train --final-test` | the same, plus the 2025-26 tables |
| `ucl_predictor.evaluation.experiments` | bootstrap, calibration, ablation, importance, draw tables |
| `ucl_predictor.evaluation.figures` | `reports/figures/fig*.png` and `.pdf` |

Then `pytest` runs the tests and `streamlit run dashboard/app.py` starts the
dashboard. Tests that need built data or models are skipped until those exist.

Notebooks: `jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb`.

## Why the numbers repeat

Source revisions, a dependency lock and seeds support repeatability. On 30 December 2026 a fresh Windows Python 3.12.16 environment, installed with the commands above, downloaded all 124 source files from GitHub. Every file matched its recorded SHA-256. The run reproduced the 14 CSV tables (ignoring line endings) and the 12 main figure files byte for byte, and all 40 tests passed. The upstream repositories had no commits after the pinned ones. macOS and Linux have not been tested.

Different versions or processors may change the last decimals of the random
forest and XGBoost results.

## Updating the data

Use a fresh raw data directory for each snapshot. Update `KNOWN_LAST_SEASON` in
`data/fetch.py` for a new UCL season. Change `COMMIT` in `data/fetch.py` and `data/domestic.py`, and `LAST_SEASON` in
`data/domestic.py` for a new league season. New club names must be added to
`data/teams.py`; the build stops until they are. When 2026-27 is complete, read
`docs/protocol.md` before scoring it: it is the first unseen test season.
