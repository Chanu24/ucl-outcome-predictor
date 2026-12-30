# Independent final audit | UCL Outcome Predictor

29 December 2026 | OpenAI Codex | reviewed phase-4-research at a5e85b8 | corrections on final-audit

## Executive summary

**NO-GO for public release or application submission today. Overall quality 7/10.**
The prediction experiment is reproducible from the available raw snapshot. The engineering is stronger than the prior handoff suggests in some areas and its claims are weaker in others. The selected model scored 0.916118 in development and 0.950201 retrospectively. The evidence does not establish a durable domestic-data advantage, perfect calibration or superiority to tree models. Release depends primarily on privacy, accurate authorship and the target program's rules.

## Critical release issues

1. **Personal information in history.** Of 13 original commits, six expose a personal Gmail address in both author and committer fields. Seven use a Devin noreply address. An older EDA notebook contains a Windows user path (introduced in 4525029, gone by 8ecc185). The author name also appears intentionally in project metadata and the MIT notice. Decide what may be public before publication. Changing future Git settings cannot remove old metadata. No history was altered.
2. **Authorship unresolved.** The personal section in [AI_CONTRIBUTIONS.md](AI_CONTRIBUTIONS.md) remains a template. Git co-author trailers support agent involvement. None of the 13 commits has a cryptographic signature. Neither Git metadata nor this audit establishes work personally performed by the applicant. Do not attribute fixes, hand checks, design choices or analysis to the applicant without evidence.

## Major findings and corrections

- The UCL fetcher accepted arbitrary cached bytes and returned success after failed downloads. Domestic import could ingest files from other snapshots. Commit b5c5a65 checks UCL cache URLs and digests, rejects missing or unexpected seasons and download failures, and checks domestic file membership against the manifest when present. These are consistency checks. Locally generated manifests cannot authenticate upstream content independently.
- **Domestic coverage is incomplete.** The 2024-25 Serie A file has 370 scored games. All ten fixtures on 23-25 May lack scores, including Napoli and Inter games. France and the Netherlands each have 305 scored games in 2025-26. Nantes-Toulouse and NAC Breda-Heerenveen lack scores. The French and Dutch 2019-20 schedules are shorter and 2026-27 is partial. Missing results can change later ratings, rest and form, including before the 2025 UCL final. Documented these limits without filling values or changing the snapshot. A corrected dataset would require a separately versioned sensitivity analysis.
- **Handoff contradicted outputs.** Corrected the claims of best calibration, skipped SHAP, a +0.039 Elo ablation effect, and test draw maximum of 28.2%. Every reported ablation interval includes zero. The selected model's test draw maximum is 29.85%, mean 22.22%, actual 17.99% and AUC 0.624. Development AUC was 0.601. Native TreeSHAP and linear log-mean contributions are present. Importance describes dependence of the fitted model on features, without establishing causality.
- **Retrospective evaluation.** The protocol was committed in 41be374 before the v2 scoring commit d2303d3. Version 1 had already used 2025-26. Commit order cannot prove what anyone knew. Keep the original selection and use a future, prospectively frozen evaluation for confirmation.

## Verified data and provenance

All 30 UCL-source and 94 league-source files matched their local SHA-256 manifests. The upstream [Champions League](https://github.com/openfootball/champions-league) and [football.json](https://github.com/openfootball/football.json) repositories identify CC0-1.0. Pins are abfaeddc and d2e7f3a1. Code has a matching MIT license and package declaration. Neither badge licenses third-party marks or assets. No external odds source was used.

- **1,997 UCL games** across 15 seasons, with twelve seasons of 125, one of 119 and two of 189. Outcome frequencies are 47.62%, 20.48%, 31.90% in home/draw/away order. A separate extraction from every raw score line agreed with both regulation columns, including all 24 extra-time games. No parse warnings.
- **30,658 domestic results**, 14 August 2010 through 20 September 2026. All 94 league-seasons have 18 or 20 home clubs. Explicit aliases collapse variants such as Inter and Bayern. No duplicate club-days within or across competitions. Domestic membership by club-season covers 24.0% and 75.1% of UCL appearances at the endpoints. These checks cannot certify every real-world club identity or every source result.
- **August 2020 verified.** The [UEFA results](https://www.uefa.com/uefachampionsleague/news/0257-0e99e420ecfb-e0d56f21f69f-1000--champions-league-fixtures-and-results/) agree with four return legs on 7-8 August and seven Lisbon games on 12-15, 18-19 and 23 August. All eleven are in 2020. Only the latter seven are neutral. The full sample has 28 flags, comprising 15 finals, six additional Lisbon ties and the seven below. Neutral is a modelling convention, including Bayern's 2012 home-city final. Displaced home teams and attendance restrictions remain limitations.

### Seven 2020-21 relocations verified against UEFA

| Date in 2021 | Nominal home v away | UEFA confirmation |
|---|---|---|
| 16 Feb | Leipzig v Liverpool | [Budapest](https://www.uefa.com/uefachampionsleague/news/0266-118507f7b277-e0b239dfd239-1000--uefa-champions-league-venue-changes/) |
| 23 Feb | Atletico v Chelsea | [Bucharest](https://www.uefa.com/uefachampionsleague/news/0266-118507f7b277-e0b239dfd239-1000--uefa-champions-league-venue-changes/) |
| 24 Feb | Gladbach v Manchester City | [Budapest](https://www.uefa.com/uefachampionsleague/news/0266-118507f7b277-e0b239dfd239-1000--uefa-champions-league-venue-changes/) |
| 10 Mar | Liverpool v Leipzig | [Budapest](https://www.uefa.com/uefachampionsleague/news/0267-11b72e8770d4-22769388d9ad-1000--liverpool-vs-leipzig-champions-league-round-of-16-second-leg/) |
| 16 Mar | Manchester City v Gladbach | [Budapest](https://www.uefa.com/uefachampionsleague/news/0267-11c3321c2aaa-c74d24504e90-1000--city-vs-gladbach-venue-change/) |
| 7 Apr | Porto v Chelsea | [Seville](https://www.uefa.com/uefachampionsleague/news/0267-11ebb758081c-11eb8228434d-1000--porto-vs-chelsea-ties-moved/) |
| 13 Apr | Chelsea v Porto | [Seville](https://www.uefa.com/uefachampionsleague/news/0267-11ebb758081c-11eb8228434d-1000--porto-vs-chelsea-ties-moved/) |

## Reproduced experimental results

All 14 current metric CSVs matched after normalizing Windows line endings. All six main PNG/PDF pairs matched Git byte for byte. Archived v1 outputs were left intact. Development log-loss averages nine season means. Test columns use 189 matches. Lower loss, Brier score and ECE are preferable.

| Model | Development loss | 2025-26 loss | Accuracy | Brier | Top-label ECE |
|---|---:|---:|---:|---:|---:|
| poisson_dom | 0.916118 | 0.950201 | 0.560847 | 0.559732 | 0.053034 |
| xelo_logit | 0.923124 | 0.991315 | 0.550265 | 0.585351 | 0.064608 |
| random_forest_dom | 0.924776 | 0.945292 | 0.555556 | 0.559356 | 0.064367 |
| xgboost_dom | 0.937438 | 0.956788 | 0.550265 | 0.567504 | 0.102145 |
| poisson | 0.939844 | 0.935491 | 0.582011 | 0.551305 | 0.037414 |
| random_forest | 0.946189 | 0.932567 | 0.560847 | 0.549340 | 0.065697 |
| elo_logit | 0.953923 | 0.956873 | 0.529101 | 0.564142 | 0.095032 |
| xgboost | 0.956772 | 0.946625 | 0.555556 | 0.558953 | 0.041038 |
| elo | 0.962884 | 0.962740 | 0.534392 | 0.564880 | 0.084074 |
| logreg_dom | 0.981176 | 0.958512 | 0.560847 | 0.562159 | 0.095180 |
| logreg | 0.987940 | 0.936697 | 0.582011 | 0.551358 | 0.068736 |
| frequency | 1.052601 | 1.023501 | 0.497354 | 0.617450 | 0.023583 |
| frequency_by_stage | 1.057361 | 1.030454 | 0.497354 | 0.621187 | 0.052158 |

The [paired analysis](reports/metrics/paired_differences.csv) pools matches. Its selected-model loss is 0.916629, explaining the difference from the equal-season selection score. Adding domestic features changed loss by -0.024842 [-0.043618, -0.006820] in development and +0.014710 [-0.036491, +0.048830] in the [retrospective season](reports/metrics/test_paired_differences.csv). The development differences against domestic forest and XGBoost were -0.006686 [-0.023123, +0.011296] and -0.018591 [-0.036734, +0.002687]. Intervals spanning zero leave direction uncertain. They do not prove equivalence.

### Model and leakage review

- Checked the 13 registry entries. Frequency baselines use training counts. Elo adjusts for venue and margin. Logistic models impute and standardize within folds. Forest uses median imputation, 400 trees, depth 12 and minimum leaf 5. XGBoost chooses tree count using only the final training season and refits on the full fold. Poisson fits two penalized log-link regressions and estimates Dixon-Coles rho with fixed means. Its truncated score grid is normalized after low-score correction. Clipping guards extreme factors. The 0.88 equal-rate draw threshold applies to independent Poisson scores and changes with rho.
- The allowlist excludes scores and labels. UCL form, head-to-head and Elo precede the current update. UCL-only processing relies on the verified absence of repeated club-days. Combined replay reads the day's fixtures first. Replacing both competitions' goals from 22 January 2025 onward with 9-8 left the feature table through that day identical. No direct target or future-result leakage found in the audited sample. Source revisions and historical availability times are unobserved.
- Expanding folds train before each season from 2016-17 to 2024-25. Earlier results within a validation season update features. These are sequential pre-match forecasts. All 15,379 development and 2,457 test records had unique model/match keys and correct targets. Probabilities were positive and sums differed from one by at most 0.0000011 after rounding. Independent negative-log-probability averages agreed to rounding. The dashboard uses these stored predictions and guards the deployment cutoff. Model selection used development results, so development performance has selection bias.
- [Calibration](reports/metrics/calibration.csv) uses earlier out-of-fold years to recalibrate six later seasons (808 games). Isotonic mapping is renormalized. The Platt-labelled method uses multinomial logistic regression on log probabilities. For poisson_dom, isotonic improved ECE from 0.0372 to 0.0327 but worsened loss by 0.0139. The logistic change was +0.0057 with an interval crossing zero. This does not certify calibration.
- The paired moving-block bootstrap uses 5,000 draws, shared date-ordered match indices, 30-game blocks and percentile limits. Sensitivity tables use 10 and 60 in development and 10 on test. Only about six full blocks fit in the test season. Boundary weighting, dependence across clubs, season shifts, selection and multiple comparisons limit interpretation. These intervals condition on fitted predictions. Dashboard 90% parameter ranges use separate refits.

## Tests, environment and engineering

- Fresh Windows worktree, CPython 3.12.16, 88 locked packages installed with uv from cache, editable installation and dependency check successful. Before building, 19 passed, 12 skipped and two hit a Windows temporary-directory permission error. Using a writable, dedicated pytest base directory after building yielded **36 passed, zero skipped**. After four new ingestion tests, **40 passed, zero skipped** in 16.25 seconds. Ruff passed.
- The old 35+1 statement has no retained skip trace. Missing Streamlit would skip exactly the dashboard module. Missing models, raw data or parquet files can also cause skips. The exact historical cause is unverified. Use `python -m pytest -q -rs` after the pipeline and retain its output.
- GitHub access from the shell failed with WinError 10013. The first run bypassed downloads and rebuilt from verified raw bytes in 122 seconds with a 449,937,408-byte peak process working set. A second run exercised pipeline orchestration with local listing and response substitutes. Neither verifies live transport. Standard online instructions are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). Use Python 3.12, UTF-8 on Windows and a fresh data directory. Parallel tree fits may use all cores.
- Streamlit AppTest rendered five tabs and seven Plotly charts. Switching home club to Liverpool and history to 2016-17 retained seven charts without exceptions. Inference tests cover score-grid consistency, interval checks, training-period refusal and feature parity. No manual browser or native macOS session was run.
- CI installs the lock, lints, rebuilds and tests on Ubuntu and Windows 3.12 with read-only repository permission. It runs on pull requests and main/master pushes. No remote or hosted run was available. Add macOS coverage before advertising support. The lock lacks hashes and build tools are resolved separately.

## Academic integrity assessment

All eleven DOI/title pairs in the [technical report](reports/technical-report.md#references) were cross-checked against indexed bibliographic records. This verifies reference identity, not every full-text interpretation. The approach adapts Dixon-Coles and uses a fixed-mean second stage. It does not replicate the original paper's full estimation procedure. Negative and uncertain outcomes are important results. Keep the archive clearly marked as superseded.

The [University of Toronto graduate AI task force report, page 5](https://www.utoronto.ca/sites/default/files/2025-06/AI%20Task%20Force_Graduate%20Education.pdf#page=5) identifies admissions materials as an area needing guidance. [SGS](https://www.sgs.utoronto.ca/future-students/how-to-apply/) directs applicants to program requirements. Some units have explicit limits, for example [Social Work](https://socialwork.utoronto.ca/admissions/msw/msw-application/). I found no university-wide authorization specifically covering linked AI-built portfolios. The intended program was unspecified. Check its current rules on external repositories and AI-generated supporting material before attaching or linking this work. Disclosure alone may be insufficient.

## Minor issues and publication checklist

- [x] Scanned all 284 objects reachable from original local refs, including 175 blobs, 96 trees and 13 commits, for common credential formats, email addresses, local paths and phone patterns. Token lookup and image data were false positives. No credible credential found. Pattern scanning cannot rule out arbitrary secrets, encoded content or identifying information inside images.
- [x] Reviewed the README and six report figures. Clear paired intervals and season breakdowns support the main conclusion. Label pooled and equal-season estimates explicitly when presenting. Notebook EDA graphics are separate from the six pipeline figures.
- [ ] Resolve disclosure and email privacy before any public history transfer. Use a verified noreply identity for future personal commits.
- [ ] Confirm target-program rules and document only the applicant's own contributions. Do not submit agent-written prose as personal work.
- [ ] Run a network-enabled clean build and retain CI evidence. Check macOS if support is claimed.
- [ ] Keep internal handoff and interview notes out of the public landing page. Redundant .gitkeep files in populated report directories are harmless. Keep the v1 archive for transparency.
- [ ] Review the six locally modified figure PDFs in the original checkout separately. They differ from committed bytes and were left untouched. No other tracked changes were reported there at intake.

**Final recommendation: NO-GO pending privacy and academic review.** The experimental evidence supports a retrospective research demonstration with explicit limitations. No merge, push, publication, history rewrite or application edit was performed.
