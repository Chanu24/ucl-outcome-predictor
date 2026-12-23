# Graduate Interview Preparation Guide

Companion to the technical report. For every milestone: what was built, why,
the math, design decisions, limitations, likely interview questions, and small
exercises you can do alone. **Be honest about AI assistance** — describe what
the tool generated and what you verified/changed; interviewers probe for
understanding, not authorship.

## M1–M2: Data pipeline

**What:** Fetch + parse + clean openfootball `cl.txt` files into 1,997 matches.

**Why:** football-data.co.uk UCL CSVs are gone (404) and ClubElo's API is
deprecated; openfootball is CC0 and exactly covers 2011-12 → 2025-26.

**Math/concepts:** none heavy — but the *format decoding* is the interesting
part: `a.e.t.`/`pen.` notation encodes four scores (after-ET, end-of-regulation,
half-time, penalties). I verified the interpretation against UEFA match
reports (e.g., Arsenal–Porto 2024: pens 4-2, 1-0 AET, reg 1-0, HT 1-0).

**Design decisions:**
- Explicit team-alias table instead of fuzzy matching — "AC Sparta Praha" and
  "SK Slavia Praha" are different clubs; fuzzy matching would merge them.
- Neutral-site flags derived (finals + 2020-21 Lisbon knockout) because
  `cl.txt` has no venue field.
- Manifest with SHA-256 per file for reproducibility.

**Interview questions:**
- *"How do you know your parser's score interpretation is right?"* → I
  hand-verified against UEFA/BBC match reports for ET/penalty fixtures.
- *"What would you do if two data sources disagreed?"* → keep both, document
  discrepancy, prefer the source with better provenance; cross-validate.
- *"How does the 2024 format change affect your dataset?"* → stage
  categories normalized; league phase has 8 matchdays × 36 teams vs
  6 group games × 32; features like "matchday" are stage-relative.

**Exercises:**
1. Parse `clq.txt` (qualifiers) with the same parser — what breaks?
2. Write a test asserting every `went_to_aet` match has `reg != ft` OR
   aggregate-level ET (research which matches went to ET on aggregate).

## M5: Feature engineering

**What:** 43 pre-match features: Elo, career %, 5/10-match form, rest days,
H2H, stage one-hots.

**Why:** only results data is available, so features must be derivable from
match history alone — this also guarantees leakage safety.

**Math:** Elo expected score `E = 1/(1+10^{-Δ/400})`, update `R' = R + K(S-E)`
with goal-diff multiplier `g(GD) = 1 + min(|GD|,3)·0.15` (ClubElo-style).

**Design decisions:**
- Features look strictly backward: state updated *after* recording each
  fixture's features.
- `tests/test_features.py` proves truncation invariance — features for the
  first N matches are identical whether or not later matches exist.

**Interview questions:**
- *"How do you prevent leakage?"* → chronological ordering, pre-match state,
  automated invariance tests, imputation fit per-fold.
- *"Why is rest_days sometimes NaN?"* → first UCL appearance; imputed by
  median inside each training fold.
- *"What feature would you add with better data?"* → xG rolling averages,
  injuries/lineup strength, travel distance, referee strictness.

**Exercises:**
1. Add "days since last match" as a *ratio* to club's season average.
2. Implement opponent-adjusted form: weight recent results by opponent Elo.

## M6–M7: Models & evaluation

**What:** 7 models compared; Poisson+Dixon-Coles won walk-forward log-loss
(0.944); test-season accuracy 0.582.

**Math:** see `docs/models.md` — Poisson GLMs via IRLS, Dixon-Coles τ
correction with ρ fit by 1-D ML, Elo logistic expectation.

**Design decisions:**
- Walk-forward expanding windows (9 folds) instead of random CV — football
  data is non-stationary.
- Test season touched exactly once.
- XGBoost kept despite worse log-loss — honest negative result; likely
  overconfident probabilities without calibration.

**Interview questions:**
- *"Why did XGBoost lose to Poisson?"* → small data (~2k rows), class
  imbalance, trees produce overconfident probabilities; Poisson's
  structural goal model regularizes better. Calibration (isotonic on val)
  might close the gap.
- *"Draws are never predicted — is the model useless?"* → no: it assigns
  ~20-27% draw probability; argmax just favors decisive outcomes. Proper
  scoring (log-loss/Brier) rewards calibrated draws.
- *"What metric matters most for a betting/forecast product?"* → log-loss
  and calibration (ECE), not accuracy — accuracy ignores confidence.

**Exercises:**
1. Fit isotonic regression on validation predictions and re-score test
   log-loss — does ECE improve?
2. Add a two-stage model: P(decisive) then P(home|decisive).

## Remaining milestones

- **M8 dashboard** — Streamlit; predictions reuse the same feature pipeline.
- **M9 CI** — GitHub Actions runs fetch→parse→process→features→pytest on
  Ubuntu + Windows.
- **M10 report** — `reports/technical-report.md` with verified citations.

## Standing advice

- Never claim a metric you didn't compute; keep `reports/metrics/*.csv`.
- When asked "what would you do with more data?" have a concrete answer:
  odds closing lines as benchmark, xG feeds, lineup/injury data.
- Be ready to derive the Elo update and Poisson likelihood on a whiteboard.
