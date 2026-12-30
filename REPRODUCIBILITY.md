# Reproducibility

## One command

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

Sources are pinned to commits, packages to `requirements-lock.txt`, and random
seeds are fixed at 42. On 2026-12-26 a fresh clone in a new
Python 3.12.16 environment rebuilt every metric table and report figure
byte for byte. Only download times in the manifest differed. The build took
about two minutes on Windows 11 (Dell XPS 15 9510, 16 GB RAM), and training peaked
at 0.33 GB of memory. The tests also pass on Python 3.15.2. Linux and macOS have
not been tested.

Different versions or processors may change the last decimals of the random
forest and XGBoost results.

## Updating the data

Use a fresh raw data directory for each snapshot. Update `KNOWN_LAST_SEASON` in
`data/fetch.py` for a new UCL season. Change `COMMIT` in `data/fetch.py` and `data/domestic.py`, and `LAST_SEASON` in
`data/domestic.py` for a new league season. New club names must be added to
`data/teams.py`; the build stops until they are. When 2026-27 is complete, read
`docs/protocol.md` before scoring it: it is the first unseen test season.
