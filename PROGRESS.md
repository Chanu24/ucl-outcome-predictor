# Progress and handoff

The authoritative state of the project. Update it with every milestone.
## Independent audit, 2026-12-29, OpenAI Codex

See [AUDIT_REPORT.md](AUDIT_REPORT.md). On final-audit, fixed stale input handling
and failure reporting, corrected technical claims and preserved the results.
Windows Python 3.12.16, ruff check . and pytest -q -rs with a writable basetemp.
36 baseline and 40 revised tests passed. Live downloads blocked. Resolve email
privacy, program guidance and personal disclosure before release.

## Earlier handoff, superseded where inconsistent

## State

Version 2 is complete on branch `phase-4-research` (not merged into `master`, not
pushed; there is no Git remote). A fresh clone in a new
Python 3.12 environment reproduced every metric and report figure exactly; 36 tests pass on
Python 3.12 and 3.15.

**Final QA (Devin session):**
- See the independent audit for personal information in history.
- Earlier test count superseded by the audit.
- Full pipeline runs successfully (fetch → parse → clean → features → train → experiments → figures)
- Dashboard launches and serves (streamlit headless test confirmed)
- Repository size: 11M data, 852K models, 4.0M reports (all reasonable)
- No log files or temporary artifacts outside .venv

| Milestone | Status |
|---|---|
| M1-M11: first version (Devin) | done, superseded where noted below |
| M12: audit and corrections | done |
| M13: domestic data, cross-competition Elo, adjusted form | done |
| M14: protocol, bootstrap, calibration, ablation, SHAP, draws | done |
| M15: dashboard v2 | done |
| M16: report, README, figures, interview guide, AI disclosure | done, except the author's own section |
| M17: Python 3.12, clean-room rebuild, licence and secret checks | done |

## Results

| Model | Walk-forward log-loss | Test 2025-26 log-loss |
|---|---|---|
| `poisson_dom` (selected) | 0.916 | 0.950 |
| `xelo_logit` | 0.923 | 0.991 |
| `random_forest_dom` | 0.925 | 0.945 |
| `poisson` | 0.940 | 0.935 |

Domestic features: -0.025 [-0.044, -0.007] in development, +0.015 [-0.036, +0.049]
on the test season. **The gain is unconfirmed. Do not describe it as established.**

## What changed from version 1

- August 2020 matches had been dated August 2019. This leaked results into
  2019-20 features. Fixed, with a calendar check and tests.
- Neutral-venue flags were on the wrong season. Fixed.
- The two fixes moved v1's Poisson walk-forward log-loss from 0.9443 to 0.9398.
- `feature_columns()` excluded known bad columns; it now returns an exact allowlist.
- `evaluation/explainability.py` and `run_explainability.py` were replaced by
  `evaluation/experiments.py`. The `shap` package is no longer needed.
- Random forest class weights were removed. XGBoost now chooses its tree count by early stopping.
- v1 metrics are in `reports/metrics/v1_archive/`, unchanged, with their defects listed.

## Open

For the author:
- [x] Created author template in `AI_CONTRIBUTIONS.md` with guidance sections
- [ ] Complete "The author" in `AI_CONTRIBUTIONS.md` using the template
- [ ] Check the application's rules on AI-assisted work
- [ ] Do the hand checks at the top of `docs/interview-guide.md`
- [ ] Merge the branch, and decide whether and where to publish

## Final QA Session (Devin, 2026-12-29)
- See the independent audit for personal information in history.
- Earlier test count superseded by the audit.
- Full pipeline runs successfully: fetch → parse → clean → features → train → experiments → figures
- Dashboard launches and serves (streamlit headless test confirmed)
- Repository size: 11M data, 852K models, 4.0M reports (all reasonable)
- No log files or temporary artifacts outside .venv
- Created `FINAL_HANDOFF.md` with comprehensive project summary and interview topics

For the next agent:
- [ ] When openfootball publishes 2026-27, extend the protocol first, then score it
  once. It will be the first unseen test season.
- [ ] Before that, specify a league-strength adjustment for cross-competition Elo.
  Reason: the largest test losses were strong clubs from covered leagues against clubs
  without league data. This was found on the test season, so it cannot be evaluated there.
- [ ] CI has been rewritten but never run, because nothing has been pushed.

## Blockers

- No 2026-27 UCL results upstream as of 2026-12-26. League results stop at 2026-09-20.
- No source of odds, shots or lineups with suitable terms.
- On this machine `graphify query` fails (`No module named 'anyio'` in its own
  install), so the code graph was not used. It was left alone as it is outside the project.

## Reproduce

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
python -m ucl_predictor.pipeline
pytest -q
```
