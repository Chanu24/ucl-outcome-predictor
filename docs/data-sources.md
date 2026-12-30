# Data sources and licensing

Both sources are dedicated to the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Raw files are not
committed. Each source is pinned to a commit, and a manifest records the URL,
size and SHA-256 of every file.

| Source | Used for | Commit |
|---|---|---|
| [openfootball/champions-league](https://github.com/openfootball/champions-league) | 1,997 UCL matches, 2011-12 to 2025-26 | `abfaeddc` |
| [openfootball/football.json](https://github.com/openfootball/football.json) | 30,658 league matches, August 2010 to September 2026 | `d2e7f3a1` |

## Champions League files

- The target is the score after 90 minutes. The parser recovers it from lines such
  as `4-2 pen. 1-0 a.e.t. (1-0, 1-0)`: shootout, after extra time, then 90
  minutes and half-time.
- Most date headers omit the year. September to December belong to the season's
  first year and January to **August** to its second, because the 2019-20
  knockouts ended in August 2020.
- Cleaning stops with an error if a date falls outside its season or a knockout
  match precedes the end of the group phase.
- Venues are not in the data. Neutral venues are flagged from public knowledge: every
  final, the 2019-20 quarterfinals and semifinals in Lisbon, and seven 2020-21
  legs moved to Budapest, Bucharest and Seville. See [the audit](../AUDIT_REPORT.md) for UEFA confirmations.
- The 2012 final is coded neutral despite Bayern playing in Munich. No adjustment for empty stadiums in
  2020-21, and displaced clubs such as Shakhtar Donetsk.
- `clq`, `el` and `conf` files (qualifiers, Europa and Conference League) are
  downloaded but not used.

## Domestic files

File coverage is continuous from the listed starting seasons. Score coverage
is incomplete. The pinned data omit scores for all ten Serie A matches on
23-25 May 2025, Nantes v Toulouse and NAC Breda v Heerenveen in May 2026.
These rows are excluded. The 2019-20 French and Dutch seasons were shortened
and 2026-27 is partial. Missing results can affect later form, rest and Elo.

| League | From |
|---|---|
| England, Germany | 2010-11 |
| Spain | 2012-13 |
| Italy | 2013-14 |
| France | 2014-15 |
| Netherlands, Portugal | 2018-19 |

Other leagues (Belgium, Scotland, Turkey, Greece, Austria and more) have missing
or partial seasons and are left out. League data covers 24% of club appearances
in the 2011-12 Champions League and 75% in 2025-26.

Checks across import, tests and audit (club counts alone cannot prove completeness): 18 or 20 clubs in every league-season, no duplicate fixture, no
club playing twice on one day, and league data present for every UCL club from a
covered league-season. Club names are joined with explicit tables in
`data/teams.py`, never by fuzzy matching.

## Considered and rejected

| Source | Reason |
|---|---|
| football-data.co.uk | UCL files return 404. The first version's review recorded that its terms restrict automated and AI use. |
| ClubElo API | Unavailable when checked, so ratings are computed here |
| StatsBomb open data | Covers only selected matches |
| Kaggle mirrors | Copies with weaker provenance |

The first and third rows, and the ClubElo check, come from the first version of
this project and were not repeated.
