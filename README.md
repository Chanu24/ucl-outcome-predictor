# ucl-outcome-predictor

Research-oriented machine learning system for predicting UEFA Champions League
match outcomes (home win / draw / away win) from historical results.

**Author:** Chanujan Sharvananthan
**Status:** Active development — see `PROGRESS.md`.

> Not yet published publicly.

## Results at a glance

Walk-forward backtest (9 expanding folds, 2016-17 → 2024-25), mean log-loss:

| model | log-loss | accuracy | macro F1 |
|---|---|---|---|
| **Poisson + Dixon-Coles** | **0.944** | **0.569** | 0.416 |
| Random Forest | 0.963 | 0.550 | 0.451 |
| Elo (from scratch) | 0.964 | 0.568 | 0.410 |
| Logistic regression | 0.992 | 0.557 | 0.435 |
| Frequency baseline | 1.053 | 0.458 | 0.209 |
| XGBoost | 1.140 | 0.520 | 0.427 |

Held-out test on the untouched **2025-26 season** (Poisson + Dixon-Coles):
accuracy **0.582**, log-loss **0.935**, Brier **0.551**, ECE **0.036**.

Bootstrap 95% CI (block bootstrap, 500 samples):
- Poisson log-loss: [0.876, 1.000]
- Poisson accuracy: [0.524, 0.630]

**Phase 2 findings:**
- Permutation importance: `elo_diff` is the top feature for RF/XGBoost; form features dominate for logreg
- Feature ablation: Removing Elo causes the largest performance drop (+0.039 log loss)
- Calibration: Isotonic calibration improves ECE modestly (logreg: 0.081 → 0.068, RF: 0.076 → 0.070) but increases log-loss (overfitting risk)
- Draw prediction: Never argmax (0%) in our fitted model; draw prob mean 0.22, max 0.28. This reflects the UCL fixture distribution (typically strong vs weak teams), not a fundamental Poisson limitation. The model overpredicts draws on average (22% vs 18% observed).

![Outcome distribution](reports/figures/01_outcome_distribution.png)
![Home advantage by season](reports/figures/03_home_advantage.png)
![Elo evolution](reports/figures/04_elo_evolution.png)

Full metrics: `reports/metrics/` · Technical report:
`reports/technical-report.md` · Methodology: `docs/models.md`

## Methodology (summary)

- **Data:** 1,997 UCL matches, 2011-12 → 2025-26, 108 clubs —
  openfootball/champions-league (CC0). Parser recovers regulation scores
  from extra-time/penalty notation; explicit team-name canonicalisation;
  neutral-site flags; SHA-256 acquisition manifest.
- **Features:** 43 leakage-safe pre-match features — Elo ratings, career
  win rates, last-5/10 form, rest days, head-to-head, stage/format context.
  Automated tests prove features cannot see future results.
- **Validation:** chronological splits only (train ≤2023-24, val 2024-25,
  test 2025-26) + expanding-window walk-forward backtesting.
- **Models:** frequency & Elo baselines, multinomial logistic regression,
  Poisson goal model with Dixon-Coles correction (ρ by ML), Random Forest,
  XGBoost. The Elo system is implemented from scratch.
- **Honesty:** draws are never argmax predictions; XGBoost's weaker
  calibration is reported, not hidden.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1. Fetch data (openfootball, CC0)
python -c "import sys; sys.path.insert(0, 'src'); from ucl_predictor.data.fetch import main; import sys; sys.exit(main())"

# 2. Parse + clean
python -c "import sys; sys.path.insert(0, 'src'); from ucl_predictor.data.parse import main; import sys; sys.exit(main())"
python -c "import sys; sys.path.insert(0, 'src'); from ucl_predictor.data.process import main; import sys; sys.exit(main())"

# 3. Features (leakage-safe)
python -c "import sys; sys.path.insert(0, 'src'); from ucl_predictor.features.build import main; import sys; sys.exit(main())"

# 4. Train + evaluate (walk-forward, then held-out test)
python -c "import sys; sys.path.insert(0, 'src'); from ucl_predictor.models.train import main; import sys; sys.exit(main())"

# 5. Tests
pytest tests/ -q

# 6. Dashboard
streamlit run dashboard/app.py
```

## Repository layout

```
src/ucl_predictor/{data,features,models,evaluation,inference}
tests/  notebooks/  dashboard/  docs/  configs/
data/{raw,processed}  models/  reports/{figures,metrics}
.github/workflows/ci.yml
```

## Data attribution & licensing

- Match data: openfootball/champions-league, **CC0 1.0** (public domain).
- Code: MIT (see `LICENSE`).
- Evaluated-and-rejected sources documented in `docs/data-sources.md`.
- No credentials required; no personal data published.

## Limitations

Results-only data (no xG/shots/odds for UCL), Elo warm-up from 2011-12,
draw argmax failure, pre-hoc calibration. Full discussion in
`reports/technical-report.md` §10.

## Phase 2 additions

- **Explainability:** Permutation importance for all models; feature ablation
  study showing Elo as the most important feature group
- **Calibration:** Isotonic and Platt scaling experiments on validation data only
- **Bootstrap CIs:** Block bootstrap confidence intervals accounting for temporal dependence
- **Error analysis:** Notebook analyzing confusion matrix, draw prediction behavior, calibration by class
- **Documentation:** Expanded Dixon-Coles mathematical derivation; statistical vs ML model comparison
- **Reproducibility:** Complete step-by-step guide in `REPRODUCIBILITY.md`

See `PROGRESS.md` for detailed milestone tracking.
