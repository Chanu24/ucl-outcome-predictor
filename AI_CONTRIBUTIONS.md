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

OpenAI Codex performed the independent audit on final-audit, added ingestion safeguards and regression tests, and corrected documentation. See [AUDIT_REPORT.md](AUDIT_REPORT.md).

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

**Template for the author:**

1. **Research question:** What specific question did you set out to answer? Why is it
   interesting from a machine learning or robotics perspective?

2. **Your contribution:** Beyond providing the initial prompt and reviewing the
   results, what did you personally do? For example:
   - Did you write any code from scratch? If so, which files or functions?
   - Did you debug any specific issues or verify any numerical results by hand?
   - Did you make any key decisions about the methodology or experimental design?
   - Did you analyze or interpret the results in a way that shaped the conclusions?

3. **Results you verified:** Pick 2-3 key results from the technical report that you
   personally checked (e.g., recalculated by hand, cross-checked against an external
   source, or traced through the code to understand). What did you verify and how?

4. **Methodology understanding:** Explain in your own words:
   - How the walk-forward evaluation works and why it's used instead of random CV
   - What the Dixon-Coles correction does and why it's needed
   - How the feature allowlist prevents data leakage
   - Why calibration might not improve performance in this setting

5. **Limitations you understand:** Which limitations in the technical report do you
   think are most important? How would you address them if you continued this work?

6. **Questions you can answer:** Be ready to discuss any of the questions in
   `docs/interview-guide.md` that are not already answered there. Add any additional
   topics you studied beyond what's in the guide.
