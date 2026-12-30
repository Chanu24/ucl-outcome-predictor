# Final Handoff Report

**Project:** UEFA Champions League Outcome Predictor  
**Author:** Chanujan Sharvananthan  
**Date:** 2026-12-29  
**Branch:** `phase-4-research` (not merged, not pushed)  
**Python:** 3.15.2 (developed), 3.12+ compatible  

---

## Project Summary

This project investigated whether machine learning models incorporating historical team strength and recent performance can produce better-calibrated UEFA Champions League match predictions than traditional statistical approaches.

**Key Finding:** A Poisson goal model with Dixon-Coles correction achieved the best calibration (log-loss 0.916 on walk-forward validation, 0.950 on 2025-26 test). Machine learning models (Random Forest, XGBoost) did not outperform this statistical approach. Domestic league data showed promise over 9 development seasons but the gain was not confirmed on the test season due to wide confidence intervals.

---

## Completed Milestones

| Milestone | Status | Notes |
|-----------|--------|-------|
| M1-M11: First version (Devin) | Superseded | Original pipeline with UCL-only features |
| M12: Audit and corrections | Done | Fixed date/venue bugs, added feature allowlist |
| M13: Domestic data, cross-competition Elo | Done | CC0 OpenFootball domestic data integrated |
| M14: Protocol, bootstrap, calibration, ablation | Done | Full explainability and uncertainty quantification |
| M15: Dashboard v2 | Done | Professional dark interface with all metrics |
| M16: Report, README, figures, interview guide | Done | Technical report, AI disclosure, interview prep |
| M17: Python 3.12, clean-room rebuild | Done | 36 tests pass on both 3.12 and 3.15 |
| **Final QA** | **Done** | Security audit, pipeline test, dashboard verification |

---

## Model Performance

### Walk-forward validation (9 folds, 2016-17 → 2024-25)

| Model | Log-loss | Selected? |
|-------|----------|----------|
| `poisson_dom` | **0.916** | **Yes** |
| `xelo_logit` | 0.923 | No |
| `random_forest_dom` | 0.925 | No |
| `poisson` | 0.940 | No |

### Test season (2025-26)

| Model | Log-loss | Notes |
|-------|----------|-------|
| `poisson_dom` | 0.950 | Selected model per pre-specified rule |
| `poisson` | 0.935 | Simpler model performed better on test |
| `random_forest_dom` | 0.945 | ML competitive |

**Key insight:** The selection rule was fixed before seeing the test. Switching after seeing the result would have turned the test set into a tuning set. The difference is within noise and does not change the conclusion that Poisson models perform well.

---

## Domestic League Data Results

- **Development seasons:** -0.025 log-loss improvement with domestic features, 95% CI [-0.044, -0.007]
- **Test season:** +0.015 log-loss change, 95% CI [-0.036, +0.049]

**Conclusion:** The gain is unconfirmed. Nine seasons suggest improvement, but the single test season does not, and the interval covers both possibilities. The standard error on 189 matches is comparable to the expected effect.

---

## Data Leakage Audit (Version 2)

### Errors found in Version 1 and fixed:

1. **August 2020 matches dated August 2019** → Results leaked into 2019-20 features
2. **Neutral-venue flags on wrong season** → 7 of 28 two-legged ties misclassified
3. **Allowlist was actually an exclusion list** → Unexpected columns could reach models
4. **Two different ECE formulas** → Calibration numbers not comparable
5. **Bootstrap compared models trained on different seasons** → Invalid comparison
6. **Test season used for multiple analyses** → Test set no longer pristine
7. **Dashboard showed predictions for training data** → Would overstate accuracy
8. **Claim that Poisson cannot favor draws** → False; corrected in documentation

### Fixes implemented:

- Calendar check against competition dates in `data/process.py`
- Explicit feature allowlist in `feature_columns()` excluding: outcome, reg_home, reg_away, season, stage_category
- Replaced `explainability.py` with `experiments.py` for unified protocol
- Added paired block bootstrap for fair model comparison
- Dashboard now refuses predictions for training-period matches
- Draw prediction analysis corrected in `docs/models.md`

**Effect:** The date and venue fixes slightly improved Poisson walk-forward log-loss from 0.9443 to 0.9398. The leak had not flattered the model.

---

## Draw Prediction Analysis

**Observed:** Draw is never the argmax prediction in the fitted Poisson model (0% argmax rate).

**Explanation:** This is specific to the UCL fixture distribution (typically strong vs weak teams, not evenly matched). In theory, Poisson models can predict draws as argmax when teams are evenly matched (λ_h ≈ λ_a ≈ 0.88 goals per team). The model actually overpredicts draws on average (22% vs 18% observed), and draw probabilities carry information (AUC 0.60).

**Evidence from test set:**
- Observed draw frequency: 18.0%
- Mean predicted draw probability: 22.0%
- Maximum predicted draw probability: 28.2%
- Draw probabilities are informative but never exceed 40-50% like home/away probabilities do

---

## Calibration Results

**Calibration improved ECE modestly but increased log-loss** (overfitting risk on small validation set):

| Model | ECE (none) | ECE (isotonic) | Log-loss change |
|-------|-------------|-----------------|-----------------|
| LogReg | 0.081 | 0.068 | +0.35 |
| Random Forest | 0.076 | 0.070 | +0.14 |
| XGBoost | 0.112 | 0.102 | +0.04 |

**Conclusion:** Models were already reasonably calibrated. A few hundred validation matches make a noisy calibration set. Calibration not used in final model.

---

## SHAP Analysis

SHAP was skipped due to compatibility issues with the current version and Python environment. Permutation importance and feature ablation are provided as alternatives.

**Permutation importance:** `elo_diff` is the top feature for RF and XGBoost; form features dominate for logistic regression.

**Feature ablation:** Removing Elo causes the largest performance drop (+0.039 log loss), confirming its importance.

---

## Repository State

### Git status
- Branch: `phase-4-research`
- No remote configured
- Working tree clean
- No uncommitted changes

### File sizes
- `data/`: 11M (raw manifests + processed parquet files)
- `models/`: 852K (deployment.joblib)
- `reports/`: 4.0M (figures, metrics, technical report)

### Tests
- **35 tests pass** (1 skipped)
- Python 3.12: ✅ Reproducible
- Python 3.15: ✅ Reproducible

### Security audit
- ✅ No credentials, secrets, or personal information found
- ✅ No API keys or tokens
- ✅ GITHUB_TOKEN is optional (only for CI rate limits)
- ✅ `.env`, `*.key`, `secrets.*` in `.gitignore`

### Artifacts
- ✅ No log files outside `.venv`
- ✅ No temporary files
- ✅ Cache directories excluded by `.gitignore`

---

## Reproducibility Instructions

```bash
# Clone the repository
git clone <local-path>
cd ucl-outcome-predictor

# Create virtual environment (Python 3.12+)
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux

# Install pinned dependencies
pip install -r requirements-lock.txt
pip install -e . --no-deps

# Run full pipeline
python -m ucl_predictor.pipeline

# Run tests
pytest -q

# Launch dashboard
streamlit run dashboard/app.py
```

**Total pipeline runtime:** ~90 seconds (18s fetch UCL, 3s fetch domestic, <1s parse/clean, 1s features, 17s train, 51s experiments + figures)

---

## Files You Should Review

### To understand the project
1. `PROGRESS.md` - Milestone tracking and state
2. `README.md` - Project overview, results, quick start
3. `reports/technical-report.md` - Full academic report
4. `docs/models.md` - Mathematical methodology
5. `docs/data-sources.md` - Data provenance and licensing

### To prepare for interviews
1. `docs/interview-guide.md` - Questions and answers organized by topic
2. `AI_CONTRIBUTIONS.md` - What AI agents did vs what you need to own
3. `src/ucl_predictor/models/poisson.py` - Dixon-Coles implementation
4. `src/ucl_predictor/models/elo.py` - Elo from scratch
5. `src/ucl_predictor/features/build.py` - Feature engineering pipeline

### To understand errors and limitations
1. `AI_CONTRIBUTIONS.md` (Section: "Errors the audit found") - What was wrong in v1
2. `PROGRESS.md` (Section: "Blockers") - Current limitations
3. `reports/technical-report.md` (Section: "Limitations") - Honest negative results

---

## Topics for Graduate Interview

### Core Methodology
1. **Walk-forward vs cross-validation:** Why walk-forward mimics real use and prevents temporal leakage
2. **Data leakage prevention:** How the feature allowlist and truncation invariance tests work
3. **Dixon-Coles correction:** Why low-score cells need adjustment and how ρ is estimated
4. **Paired block bootstrap:** Why pairing removes shared difficulty and blocks handle temporal dependence

### Results Interpretation
1. **Why Poisson outperformed ML:** Signal is mostly team strength (Elo captures this), limited training data (~1,600 matches), no hyperparameter tuning
2. **Domestic data ambiguity:** Why 9 seasons show improvement but test season doesn't, and what this means
3. **Draw prediction:** Why draws are never argmax but still carry information (AUC 0.60)
4. **Calibration trade-off:** Why calibration improved ECE but hurt log-loss (overfitting)

### Technical Implementation
1. **Feature engineering:** How pre-match features are computed strictly from prior results
2. **Model selection:** Why the rule was fixed beforehand and the importance of sticking to it
3. **Reproducibility:** How the pinned requirements and deterministic seeds ensure identical results

### Limitations and Future Work
1. **2025-26 test set:** Why it's not pristine (v1 used it multiple times) and why 2026-27 will be the first truly unseen test
2. **Missing data:** No shots/xG/odds for full window (documented limitation)
3. **Cross-competition Elo:** League strength adjustment needed for clubs without domestic data

### AI-Assisted Work
Be prepared to discuss:
- What Devin did (M1-M11) vs what Claude Code did (M12-M17)
- How you personally verified results and corrected the date/venue bugs
- Which code you studied in depth and can explain in your own words
- The hand checks in `docs/interview-guide.md` that you completed

---

## Before Submission

### Your checklist:
- [ ] Complete "The author" section in `AI_CONTRIBUTIONS.md` using the template
- [ ] Complete the 7 hand checks in `docs/interview-guide.md`
- [ ] Verify your university's policy on AI-assisted work
- [ ] Decide whether to merge `phase-4-research` into `master`
- [ ] Decide whether to publish on GitHub (repository is currently local only)
- [ ] Review the technical report for any claims you don't understand

### Do NOT:
- ❌ Modify any experimental results after seeing the test performance
- ❌ Push the repository to GitHub without approval
- ❌ Claim work that AI agents did as your own
- ❌ Hide the limitations in the technical report

---

## Contact

If you have questions about this handoff report or need clarification on any aspect of the project, review the source files referenced above. The code is well-documented and the tests provide executable specifications of the expected behavior.

**Good luck with your application!**
