# Data Sources & Licensing

## Primary dataset: openfootball / champions-league

- **Repository:** https://github.com/openfootball/champions-league
- **License:** CC0 1.0 (public domain dedication)
- **Content:** Football.TXT match files (`cl.txt`) for the UEFA Champions
  League proper, seasons 2011-12 through 2025-26.
- **Coverage:** 1,997 matches across 15 seasons and 108 clubs.
- **Fetched via:** `ucl_predictor.data.fetch` (GitHub raw files), with a
  manifest (`data/raw/openfootball/manifest.json`) recording URL, SHA-256 and
  fetch timestamp for every file.

Auxiliary files also present upstream and fetched for completeness but
**excluded** from the modelling dataset: `clq.txt` (UCL qualifying rounds),
`el*.txt` (Europa League), `conf*.txt` (Conference League). Qualifiers are a
different population (much weaker teams) and mixing them would distort the
target distribution; they are documented here as a possible future extension.

### Format notes

- Match lines: `HH:MM HomeTeam (CCC) v AwayTeam (CCC) FT (HT)`.
- Knockout matches may carry `a.e.t.` / `pen.` annotations; the parser
  recovers the end-of-regulation score, which is the modelling target.
- Date headers omit the year except at season start and year boundaries; the
  parser infers years from the season label.
- 2020-21 group-stage headers contain a typo (`Gruppe G/H`); handled.
- Venue is not recorded in `cl.txt`. Neutral-site flags are derived:
  the final each season, and all 2020-21 knockout matches (single-leg
  tournament in Lisbon; final in Porto).

## Evaluated but not used

| Source | Status | Reason |
|---|---|---|
| football-data.co.uk (`mmz4281/{season}/UCL.csv`) | Unavailable | UCL CSV files return 404 as of Dec 2026; site now pushes a paid API for European data. |
| football-data.co.uk domestic leagues | Not suitable | Domestic CSVs exist but terms explicitly prohibit AI/automated use and commercial redistribution ("NOT intended for commercial or AI data training projects which may involve the use of automated bots/scrapers"). Unsuitable for a public GitHub repository. |
| ClubElo (`api.clubelo.com`) | Deprecated | CSV API moved behind authentication (502 as of Sep 2026). Team ratings are therefore computed in-house (rolling Elo) rather than scraped. |
| StatsBomb Open Data | Partial | Event-level data (shots, xG) exists for select competitions; UCL coverage to be verified in a later milestone. |
| Kaggle / HF mirror datasets | Rejected | Derivative copies of openfootball; adds no new information and weaker provenance. |

## Future extension: domestic league form

OpenFootball provides CC0-licensed domestic league data for major European leagues:
- England: Premier League, Championship, League One, League Two (2000-01 → 2026-27)
- Germany: Bundesliga, 2. Bundesliga, 3. Liga
- Spain: La Liga, Segunda División
- Italy: Serie A, Serie B
- France: Ligue 1, Ligue 2
- And others via `openfootball/england`, `openfootball/deutschland`, `openfootball/espana`, `openfootball/italy`, `openfootball/europe`

**Feasibility assessment (Phase 3):**
- Coverage is excellent (e.g., Premier League 2000-01 → 2026-27, CC0)
- Would require new infrastructure: fetcher for domestic leagues, team-name canonicalization across competitions, temporal alignment of domestic vs European fixtures
- Engineering effort is non-trivial; would require:
  1. Fetching and parsing multiple league-season files
  2. Team-name mapping between UCL and domestic datasets (e.g., "Real Madrid CF" vs "Real Madrid")
  3. Computing separate domestic form metrics (domestic PPG, recent domestic results)
  4. Ensuring strict temporal boundaries (only pre-match domestic results used)
  5. Feature group expansion and re-evaluation

Given the scope and time constraints, domestic league integration is deferred to a future milestone. The current feature set (Elo + all-form PPG/goals) already captures most of the signal, and the primary research question can be answered without domestic-specific features.

## Consequences for the feature set

Because no per-match shot/xG/possession feed is available for the full
2011-26 window, Phase-4 features are restricted to information derivable from
results history: Elo-style ratings, rolling form, rest days, head-to-head,
stage/format indicators. This is a documented limitation, not a silent
substitution.

## Attribution

openfootball data is CC0; attribution is nonetheless provided here and in the
README. football-data.co.uk terms allow personal/research use with credit if
its domestic-league files are added later.
