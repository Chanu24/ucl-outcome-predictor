"""Cleaning / preprocessing pipeline: raw parsed matches -> modelling table.

Steps:
1. Canonical team mapping (explicit alias table; fails loudly on unknown names).
2. Date parsing and season/stage normalization (handles the 2024 format change
   and the 2020-21 "Gruppe" header typo).
3. Neutral-venue flagging:
   - the final is always at a neutral venue;
   - the 2019-20 quarterfinals and semifinals were single-leg ties in Lisbon;
   - seven 2020-21 knockout legs were relocated by COVID travel rules;
   - all other matches are treated as genuine home/away fixtures.
4. Data-quality report (counts, exclusions, per-season coverage).

Outputs ``data/processed/matches_clean.parquet`` and
``reports/data_quality_report.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ucl_predictor import util
from ucl_predictor.data import teams

# 2020-21 legs moved to a third country (nominal home club, away club).
RELOCATED_2020_21 = {
    ("RB Leipzig", "Liverpool"), ("Liverpool", "RB Leipzig"),          # Budapest
    ("Borussia Mönchengladbach", "Manchester City"),                   # Budapest
    ("Manchester City", "Borussia Mönchengladbach"),                   # Budapest
    ("Atlético Madrid", "Chelsea"),                                    # Bucharest
    ("FC Porto", "Chelsea"), ("Chelsea", "FC Porto"),                  # Seville
}

KNOCKOUT_CATEGORIES = {"playoff", "round_of_16", "quarterfinal", "semifinal", "final"}


_KNOCKOUT_MAP = {
    "Playoffs": "playoff",
    "Round of 16": "round_of_16",
    "Quarterfinals": "quarterfinal",
    "Semifinals": "semifinal",
    "Final": "final",
}


def stage_category(stage: str, stage_round: str | None) -> str:
    """Normalize openfootball stage headers to a modelling category.

    Header shapes observed:
      - 'League' / 'Playoffs'          (top-level, new format)
      - 'Finals, Round of 16' etc.     (nested, new format)
      - 'Group A' .. 'Group H'         (old format; 2020-21 uses 'Gruppe G/H')
      - 'Round of 16' / 'Quarterfinals' / 'Semifinals' / 'Final'  (old format)
    """
    s = stage.strip()
    if s == "League":
        return "league_phase"
    if s.startswith(("Group", "Gruppe")):
        return "group_stage"
    # New format nests knockout rounds under the 'Finals' group header.
    candidate = stage_round.strip() if (s == "Finals" and stage_round) else s
    if candidate in _KNOCKOUT_MAP:
        return _KNOCKOUT_MAP[candidate]
    raise ValueError(f"Unknown stage header: stage={stage!r} round={stage_round!r}")


def is_neutral_site(row: pd.Series) -> bool:
    """Whether the match was played at a neutral venue."""
    if row["stage_category"] == "final":
        return True
    if row["season"] == "2019-20":
        return row["stage_category"] in {"quarterfinal", "semifinal"}
    return (row["season"] == "2020-21"
            and row["stage_category"] in KNOCKOUT_CATEGORIES
            and (row["home_club"], row["away_club"]) in RELOCATED_2020_21)


def check_chronology(df: pd.DataFrame) -> None:
    """Fail loudly if dates contradict the calendar; bad dates leak results."""
    start = pd.to_datetime(df["season"].str[:4] + "-09-01")
    if ((df["date"] < start) | (df["date"] >= start + pd.DateOffset(years=1))).any():
        raise ValueError("Match date outside its season (Sep-Aug)")
    knockout = df["stage_category"].isin(KNOCKOUT_CATEGORIES)
    last_group = df[~knockout].groupby("season")["date"].max()
    first_knockout = df[knockout].groupby("season")["date"].min()
    if (first_knockout <= last_group.reindex(first_knockout.index)).any():
        raise ValueError("Knockout match dated before the group/league phase ended")


def competition_format(stage_category_value: str, season: str) -> str:
    """'league_phase' era starts 2024-25; earlier seasons used groups."""
    if stage_category_value == "league_phase":
        return "swiss_league"
    if stage_category_value == "group_stage":
        return "group_stage"
    return "knockout" if stage_category_value in KNOCKOUT_CATEGORIES else "other"


def load_and_clean(matches_path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(matches_path)
    report: dict = {"rows_in": len(df), "notes": []}

    # 1. Canonical teams -----------------------------------------------------
    all_names = sorted(set(df["home_team"]) | set(df["away_team"]))
    unmapped = teams.unmapped_teams(all_names)
    if unmapped:
        raise ValueError(f"Unmapped team names: {unmapped}")
    df["home_club"] = df["home_team"].map(teams.canonical_team)
    df["away_club"] = df["away_team"].map(teams.canonical_team)

    # 2. Dates / stages -------------------------------------------------------
    df["date"] = pd.to_datetime(df["date"])
    df["season_start_year"] = df["season"].str[:4].astype(int)
    df["stage_category"] = [
        stage_category(s, r) for s, r in zip(df["stage"], df["stage_round"])
    ]
    df["competition_format"] = [
        competition_format(sc, s) for sc, s in zip(df["stage_category"], df["season"])
    ]
    df["neutral_site"] = df.apply(is_neutral_site, axis=1)
    check_chronology(df)

    # 3. Derived outcome ------------------------------------------------------
    # outcome already computed at parse time from regulation scores.
    df["total_goals"] = df["reg_home"] + df["reg_away"]
    df["goal_diff"] = df["reg_home"] - df["reg_away"]

    # 4. Sorting --------------------------------------------------------------
    df = df.sort_values(["date", "kickoff"], kind="stable").reset_index(drop=True)
    df["match_id"] = range(1, len(df) + 1)

    # 5. Quality stats --------------------------------------------------------
    report["rows_out"] = len(df)
    report["seasons"] = {s: int((df["season"] == s).sum()) for s in sorted(df["season"].unique())}
    report["null_counts"] = {c: int(df[c].isna().sum()) for c in df.columns}
    report["duplicate_fixtures"] = int(
        df.duplicated(subset=["date", "home_club", "away_club"]).sum()
    )
    report["et_matches"] = int(df["went_to_aet"].sum())
    report["penalty_matches"] = int(df["pen_home"].notna().sum())
    report["neutral_matches"] = int(df["neutral_site"].sum())
    report["unique_clubs"] = int(pd.concat([df["home_club"], df["away_club"]]).nunique())
    report["outcome_distribution"] = df["outcome"].value_counts().sort_index().to_dict()

    required = ["match_id", "season", "date", "home_club", "away_club", "reg_home",
                "reg_away", "outcome", "stage_category", "neutral_site"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df[required].isna().any().any():
        raise ValueError("Nulls in required columns")

    return df, report


def write_quality_report(report: dict, path: Path) -> None:
    lines = [
        "# Data Quality Report",
        "",
        f"- Rows in: {report['rows_in']}",
        f"- Rows out: {report['rows_out']}",
        f"- Unique clubs (canonical): {report['unique_clubs']}",
        f"- Matches going to extra time: {report['et_matches']}",
        f"- Matches decided on penalties: {report['penalty_matches']}",
        f"- Neutral-site matches: {report['neutral_matches']}",
        f"- Duplicate fixtures (date+teams): {report['duplicate_fixtures']}",
        "",
        "## Outcome distribution (0=home, 1=draw, 2=away)",
        "",
    ]
    for k, v in sorted(report["outcome_distribution"].items()):
        lines.append(f"- {k}: {v}")
    lines += ["", "## Matches per season", "", "| Season | Matches |", "|---|---|"]
    for s, n in report["seasons"].items():
        lines.append(f"| {s} | {n} |")
    lines += ["", "## Preprocessing decisions", ""]
    lines += [
        "- Regulation-time score is the modelling target; extra-time and",
        "  penalty-shootout scores are retained for analysis but excluded from",
        "  the outcome label.",
        "- 2019-20 has 119 matches because its quarterfinals and semifinals were",
        "  single-leg ties in Lisbon in August 2020; all are flagged `neutral_site`.",
        "- Seven relocated 2020-21 knockout legs (Budapest, Bucharest, Seville)",
        "  are flagged `neutral_site`; the other 2020-21 ties were home/away.",
        "- Dates are checked: inside the season, knockouts after the group phase.",
        "- The final of every season is flagged `neutral_site`.",
        "- Team names are canonicalised via an explicit alias table",
        "  (`src/ucl_predictor/data/teams.py`); unknown names raise errors.",
        "- No rows were dropped: every parsed fixture had a valid regulation score.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean parsed UCL matches")
    parser.add_argument("--config", default=None)
    parser.add_argument("--in", dest="in_path", default=None)
    parser.add_argument("--out", dest="out_path", default=None)
    args = parser.parse_args(argv)

    cfg = util.load_config(args.config)
    in_path = Path(args.in_path) if args.in_path else util.project_path(
        cfg["paths"]["processed_dir"], "matches.parquet"
    )
    out_path = Path(args.out_path) if args.out_path else util.project_path(
        cfg["paths"]["processed_dir"], "matches_clean.parquet"
    )

    df, report = load_and_clean(in_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    report_path = util.project_path("reports", "data_quality_report.md")
    write_quality_report(report, report_path)

    print(f"Clean matches: {len(df)} rows -> {out_path}")
    print(f"Quality report -> {report_path}")
    print(f"Unique clubs: {report['unique_clubs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
