# UEFA Champions League outcome predictor

Predicts the 90-minute result (home win, draw, away win) of Champions League
matches from public results, and tests whether machine learning or extra league
data beats simple statistical models. Built on 1,997 Champions League matches
(2011-12 to 2025-26) and 30,658 domestic league matches, all public domain.

![Dashboard](docs/dashboard.png)

## Findings

1. **A structured goal model does as well as machine learning.** A
   Poisson-Dixon-Coles model had the lowest walk-forward log-loss (0.916). Random
   forest (0.925) and XGBoost (0.937) were not better; the paired intervals
   against both include zero.
2. **League data helped in development but not on the test season.** Adding
   domestic results lowered log-loss by 0.025 (95% interval 0.007 to 0.044) over
   nine seasons. On 2025-26 it was 0.015 *worse* (interval -0.036 to +0.049,
   where positive is worse). One season is too small to settle it, so the gain
   is unconfirmed.
3. **Recalibration showed no clear log-loss benefit.** Isotonic and Platt recalibration
   did not clearly improve log-loss for any model and made several worse.
4. **Draws are rarely the likeliest result, and that is not a defect.** For two
   equal teams an independent Poisson model favours the draw only below about 0.88 expected
   goals each, which is rare in this competition.

| Model | Walk-forward log-loss | Accuracy | Test log-loss | Test accuracy |
|---|---|---|---|---|
| **Poisson-Dixon-Coles + domestic** (selected) | **0.916** | 0.584 | 0.950 | 0.561 |
| Cross-competition Elo logit | 0.923 | 0.585 | 0.991 | 0.550 |
| Random forest + domestic | 0.925 | 0.585 | 0.945 | 0.556 |
| XGBoost + domestic | 0.937 | 0.585 | 0.957 | 0.550 |
| Poisson-Dixon-Coles | 0.940 | 0.576 | 0.935 | 0.582 |
| Elo logit | 0.954 | 0.574 | 0.957 | 0.529 |
| Class frequency | 1.053 | 0.458 | 1.024 | 0.497 |

Walk-forward is the mean of nine seasons, 2016-17 to 2024-25. The test season is
2025-26 (189 matches). All 13 models are in
[`walkforward_summary.csv`](reports/metrics/walkforward_summary.csv) and
[`test_metrics.csv`](reports/metrics/test_metrics.csv).

![Paired differences](reports/figures/fig2_paired_differences.png)

The [technical report](reports/technical-report.md) has the method, the full
results and the limitations.

## Run it

Needs Python 3.12 or newer. No GPU is used.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e . --no-deps

python -m ucl_predictor.pipeline  # download, train, evaluate, draw figures
streamlit run dashboard/app.py
pytest
```

[REPRODUCIBILITY.md](REPRODUCIBILITY.md) lists each step and its outputs.

## Layout

| Path | Contents |
|---|---|
| `src/ucl_predictor/data` | download, parse and clean both sources |
| `src/ucl_predictor/features` | pre-match features and the feature allowlist |
| `src/ucl_predictor/models` | Elo, Poisson-Dixon-Coles, training |
| `src/ucl_predictor/evaluation` | walk-forward folds, bootstrap, calibration, figures |
| `dashboard/app.py` | Streamlit dashboard |
| `docs/` | [protocol](docs/protocol.md), [model derivations](docs/models.md), [data sources](docs/data-sources.md), [interview guide](docs/interview-guide.md) |
| `reports/` | technical report, metrics, figures |

## How this was made

AI coding agents wrote most of the code and text in this repository: Devin
(first version) and Claude Code (audit, domestic data, second evaluation,
dashboard, documentation). [AI_CONTRIBUTIONS.md](AI_CONTRIBUTIONS.md) says what
each did and which errors were found along the way.

## License

Code: [MIT](LICENSE). Data: [openfootball](https://github.com/openfootball), CC0 1.0.
Not affiliated with UEFA. Not betting advice.
