# Reproducibility Guide

This document provides step-by-step commands to reproduce the experimental results reported in this project.

## Environment Setup

```bash
# Clone the repository
git clone <repository-url>
cd ucl-outcome-predictor

# Create virtual environment (Python 3.15+)
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

## Data Acquisition

```bash
# Fetch all Champions League seasons from OpenFootball
python -c "import sys; sys.path.insert(0, 'src'); from ucl_predictor.data.fetch import main; import sys; sys.exit(main())"
```

This downloads:
- 15 seasons of `cl.txt` (2011-12 through 2025-26)
- SHA-256 manifest at `data/raw/openfootball/manifest.json`

## Data Processing

```bash
# Parse Football.TXT files
python -c "import sys; sys.path.insert(0, 'src'); from ucl_predictor.data.parse import main; import sys; sys.exit(main())"

# Clean and canonicalize team names
python -c "import sys; sys.path.insert(0, 'src'); from ucl_predictor.data.process import main; import sys; sys.exit(main())"

# Build leakage-safe features
python -c "import sys; sys.path.insert(0, 'src'); from ucl_predictor.features.build import main; import sys; sys.exit(main())"
```

Outputs:
- `data/processed/matches_clean.parquet` (1,997 matches)
- `data/processed/features.parquet` (43 features)

## Model Training and Evaluation

```bash
# Walk-forward evaluation and model selection
python -c "import sys; sys.path.insert(0, 'src'); from ucl_predictor.models.train import main; import sys; sys.exit(main())"
```

This:
- Trains all models on 9 expanding folds (2016-17 → 2024-25)
- Selects the best model by walk-forward log-loss
- Evaluates on held-out 2025-26 test set
- Saves selected model to `models/poisson.joblib`
- Writes metrics to `reports/metrics/`

Outputs:
- `reports/metrics/walkforward_summary.csv`
- `reports/metrics/test_metrics.csv`
- `reports/metrics/test_predictions.csv`
- `reports/metrics/test_confusion_matrix.csv`
- `models/poisson.joblib`

## Explainability and Calibration (Phase 2)

```bash
# Run permutation importance, feature ablation, calibration, bootstrap CI
python -c "import sys; sys.path.insert(0, 'src'); from ucl_predictor.evaluation.run_explainability import main; import sys; sys.exit(main())"
```

Outputs:
- `reports/metrics/perm_importance_*.csv`
- `reports/metrics/feature_ablation.csv`
- `reports/metrics/draw_analysis.csv`
- `reports/metrics/calibration_results.csv`
- `reports/metrics/bootstrap_ci.csv`

## Exploratory Data Analysis

```bash
# Navigate to notebooks directory
cd notebooks

# Run EDA notebook (generates figures)
jupyter nbconvert --to notebook --execute 01_eda.ipynb --output 01_eda_executed.ipynb

# Run error analysis notebook
jupyter nbconvert --to notebook --execute 02_errors.ipynb --output 02_errors_executed.ipynb
```

Figures are saved to `reports/figures/`.

## Dashboard

```bash
# Launch Streamlit dashboard
streamlit run dashboard/app.py
```

The dashboard loads the trained Poisson model and provides:
- Historical match explorer
- Team form comparison
- Probability predictions for hypothetical fixtures
- Model comparison charts

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_features.py -v
```

## Expected Results

### Walk-forward metrics (9 folds)

| Model | Log Loss | Accuracy |
|-------|----------|----------|
| Poisson | 0.944 | 0.569 |
| Random Forest | 0.963 | 0.550 |
| Elo | 0.964 | 0.568 |
| Logistic Regression | 0.992 | 0.557 |
| Frequency | 1.053 | 0.458 |
| XGBoost | 1.140 | 0.520 |

### Test set (2025-26, Poisson)

- Accuracy: 0.582
- Log Loss: 0.935
- Brier Score: 0.551
- ECE: 0.036

### Bootstrap 95% CI (block bootstrap, 500 samples)

- Poisson log-loss: [0.876, 1.000]
- Poisson accuracy: [0.524, 0.630]

## Known Limitations

1. **Draw prediction**: The Poisson model never predicts draw as argmax (draw recall = 0). This is a structural limitation of independent Poisson models documented in the technical report.

2. **SHAP analysis**: Skipped due to compatibility issues with the current shap version and Python 3.15. Permutation importance is provided instead.

3. **Data coverage**: No shot/xG/possession data for the full 2011-26 window. Features are limited to results-derived statistics (Elo, form, head-to-head).

4. **Elo model**: The Elo baseline has compatibility issues with DataFrame input in the explainability pipeline; skipped for bootstrap CI.

## Python Compatibility

- **Development version**: Python 3.15.2
- **Target compatibility**: Python 3.12+
- No Python 3.15-specific features are used
- All dependencies have wheels for Python 3.12+

SHAP 0.54 has compatibility issues with the current codebase (output format differences across versions). Permutation importance is provided as an alternative. Future work may update SHAP integration once compatibility stabilizes.

## Platform Compatibility

All commands tested on:
- Windows 11 (Dell XPS 15 9510, 16 GB RAM, RTX 3050 Ti 4 GB)
- Python 3.15.2 with package wheels available for all dependencies

macOS compatibility should work; no Windows-specific code is used except for path separators in shell commands.
