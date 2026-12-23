# ucl-outcome-predictor

Research-oriented machine learning system for predicting UEFA Champions League
match outcomes (home win / draw / away win) using historical football data.

**Author:** Chanujan Sharvananthan
**Status:** Under active development — see `PROGRESS.md`.

> This repository is a work in progress and is not yet published publicly.

## Overview

This project builds a reproducible ML pipeline covering data acquisition,
preprocessing, leakage-safe feature engineering, model comparison, evaluation,
explainability, and an interactive dashboard. It is developed as part of a
University of Toronto graduate engineering application and documents both the
engineering and the mathematical foundations of each model.

## Methodology (summary)

- Target: regulation-time outcome (0 = home win, 1 = draw, 2 = away win).
- Chronological train/validation/test splits (no random shuffling).
- Walk-forward / rolling-origin backtesting.
- Features computed exclusively from information available before kickoff.
- Betting odds (where present) are used only as an evaluation benchmark, never as model features.

## Repository layout

See the project specification; layout adapts to `src/ucl_predictor/` with
`data/`, `features/`, `models/`, `evaluation/`, `inference/` subpackages,
plus `notebooks/`, `tests/`, `dashboard/`, `docs/`, and `reports/`.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

(Full commands for data acquisition, preprocessing, training, evaluation, and
the dashboard will be documented as milestones complete.)

## Data attribution

Data sources and licenses are documented in `docs/data-sources.md` (pending).
No credentials are required for the planned public sources.

## License

MIT — see `LICENSE`.
