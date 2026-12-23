# Progress Log

Maintained per project spec. Updated at every milestone commit.

## Milestone status

| # | Milestone | Status |
|---|-----------|--------|
| M1 | Repository scaffold | in progress |
| M2 | Data acquisition pipeline | pending |
| M3 | Cleaning + data quality report | pending |
| M4 | EDA notebooks + figures | pending |
| M5 | Leakage-safe feature engineering | pending |
| M6 | Model suite + walk-forward evaluation | pending |
| M7 | Evaluation, calibration, explainability | pending |
| M8 | Streamlit dashboard | pending |
| M9 | Test suite + CI | pending |
| M10 | Technical report + README + interview guide | pending |

## Completed work

- (pending)

## Data sources under evaluation

- football-data.co.uk UCL CSVs (`mmz4281/{season}/UCL.csv`) — primary candidate, free, includes closing odds (benchmark only, never a feature).
- ClubElo ratings — candidate secondary source for team-strength features.
- OpenFootball — cross-validation of results only.
- StatsBomb Open Data — partial UCL coverage; evaluate availability.

## Blockers / open questions

- Python 3.15 wheel availability for xgboost/lightgbm — verifying during env setup.
- Coverage of shot/xG statistics in football-data.co.uk UCL files varies by season; document per-season availability.
