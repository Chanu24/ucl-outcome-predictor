# Data Quality Report

- Rows in: 1997
- Rows out: 1997
- Unique clubs (canonical): 108
- Matches going to extra time: 24
- Matches decided on penalties: 12
- Neutral-site matches: 28
- Duplicate fixtures (date+teams): 0

## Outcome distribution (0=home, 1=draw, 2=away)

- 0: 951
- 1: 409
- 2: 637

## Matches per season

| Season | Matches |
|---|---|
| 2011-12 | 125 |
| 2012-13 | 125 |
| 2013-14 | 125 |
| 2014-15 | 125 |
| 2015-16 | 125 |
| 2016-17 | 125 |
| 2017-18 | 125 |
| 2018-19 | 125 |
| 2019-20 | 119 |
| 2020-21 | 125 |
| 2021-22 | 125 |
| 2022-23 | 125 |
| 2023-24 | 125 |
| 2024-25 | 189 |
| 2025-26 | 189 |

## Preprocessing decisions

- Regulation-time score is the modelling target; extra-time and
  penalty-shootout scores are retained for analysis but excluded from
  the outcome label.
- 2019-20 has 119 matches because its quarterfinals and semifinals were
  single-leg ties in Lisbon in August 2020; all are flagged `neutral_site`.
- Seven relocated 2020-21 knockout legs (Budapest, Bucharest, Seville)
  are flagged `neutral_site`; the other 2020-21 ties were home/away.
- Dates are checked: inside the season, knockouts after the group phase.
- The final of every season is flagged `neutral_site`.
- Team names are canonicalised via an explicit alias table
  (`src/ucl_predictor/data/teams.py`); unknown names raise errors.
- No rows were dropped: every parsed fixture had a valid regulation score.
