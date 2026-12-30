# AI contributions

This file separates what AI agents did from what the author did. The agents'
part can be checked against the Git history.

## AI agents

| Agent | Work |
|---|---|
| Devin | First version: UCL download and parser, UCL-only features, seven models, walk-forward evaluation, first dashboard, first report |
| Claude Code (Claude Opus 5.6) | Audit of the first version, date and venue corrections, domestic data and features, evaluation protocol, bootstrap, calibration, ablation and SHAP analysis, second dashboard, tests, figures, rewritten documentation |

Commits by Claude Code carry a `Co-Authored-By` line. They use the author's
name because they were made from the author's repository. Early commits list Devin as author. The original 13 commits have no Git signatures.

OpenAI Codex performed an independent audit, added ingestion safeguards and
regression tests, corrected documentation, investigated missing league results and
prepared the separate v2.1 data patch.

Claude Code (Claude Opus 5.6) then ran the final release audit: a rebuild from live
downloads, recomputation of the results without the project code, a scan of the Git
history, and wording fixes. Claude Code also wrote version 2, so that audit is not
independent of the work it checks. The Codex audit is.

## Errors the audit found in the first version

| Error | Effect |
|---|---|
| August 2020 matches dated August 2019 | Results leaked into earlier features of 2019-20 |
| Neutral-venue flags on the wrong season | All 28 pre-final knockout legs in 2020-21 flagged neutral (7 were relocated). Six 2019-20 Lisbon games missed |
| "Allowlist" that was a list of exclusions | An unexpected column could reach a model |
| Two different ECE formulas under one name | Calibration numbers not comparable |
| Bootstrap compared models trained on different seasons | Invalid comparison |
| Test season used for several analyses | Test set no longer pristine |
| Home and away calibration plots used the draw label | Plots meaningless |
| Dashboard showed predictions for matches in its training data as pre-match estimates | Would overstate accuracy |
| Claim that Poisson models cannot favour a draw | False; see `docs/models.md` |

Poisson walk-forward log-loss was 0.9443 in the archive and 0.9398 in v2. These values alone cannot isolate the effect of the date correction.

## The author

The author reports contributing to research decisions and doing a limited amount of debugging. The author attributes the remaining work to AI agents. No specific decision, code change, experiment, or independent verification is attributed to the author here. This account is self-reported.
