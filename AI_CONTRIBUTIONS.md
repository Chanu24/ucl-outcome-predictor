# AI contributions

This file separates what AI agents did from what the author did. The agents'
part can be checked against the Git history.

## AI agents

| Agent | Work |
|---|---|
| Devin | First version: UCL download and parser, UCL-only features, seven models, walk-forward evaluation, first dashboard, first report |
| Claude Code (Claude Opus 5.6) | Audit of the first version, date and venue corrections, domestic data and features, evaluation protocol, bootstrap, calibration, ablation and SHAP analysis, second dashboard, tests, figures, rewritten documentation |

Commits by Claude Code carry a `Co-Authored-By` line. They use the author's
name because they were made from the author's repository. Early commits are signed by
the Devin bot.

## Errors the audit found in the first version

| Error | Effect |
|---|---|
| August 2020 matches dated August 2019 | Results leaked into earlier features of 2019-20 |
| Neutral-venue flags on the wrong season | All 28 two-legged ties of 2020-21 flagged neutral (7 were); 6 Lisbon ties of 2019-20 not flagged |
| "Allowlist" that was a list of exclusions | An unexpected column could reach a model |
| Two different ECE formulas under one name | Calibration numbers not comparable |
| Bootstrap compared models trained on different seasons | Invalid comparison |
| Test season used for several analyses | Test set no longer pristine |
| Home and away calibration plots used the draw label | Plots meaningless |
| Dashboard showed predictions for matches in its training data as pre-match estimates | Would overstate accuracy |
| Claim that Poisson models cannot favour a draw | False; see `docs/models.md` |

Correcting the dates and venues changed the first version's Poisson
walk-forward log-loss from 0.9443 to 0.9398. The leak had not flattered it.

## The author

To be completed by the author before this is shared: the research question,
decisions taken, results checked by hand, and code written or changed personally.
