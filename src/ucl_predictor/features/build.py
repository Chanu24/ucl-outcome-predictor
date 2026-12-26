"""Leakage-safe feature engineering.

Every feature for a fixture is computed exclusively from matches played
BEFORE that fixture's date. Form windows, Elo ratings, head-to-head and rest
days all look backwards only; nothing derived from the fixture itself (score,
shots, odds) enters the feature matrix.

Feature groups
--------------
Team strength : elo_home/away, elo_diff, career win/draw/loss percentages,
                matches played (experience)
Recent form   : last-5 and last-10 points/game, goals for/against, clean
                sheets, goal difference
Match context : rest days per club, neutral_site, stage category, season,
                competition format era, head-to-head record (last 5 meetings)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ucl_predictor.models.elo import compute_elo_before

FORM_WINDOWS = (5, 10)
H2H_WINDOW = 5

STAGE_CATEGORIES = [
    "league_phase", "playoff", "group_stage",
    "round_of_16", "quarterfinal", "semifinal", "final",
]


def _empty_club_stats() -> dict:
    return {
        "matches": 0, "wins": 0, "draws": 0, "losses": 0,
        "gf": 0, "ga": 0,
        # rolling buffers for form windows
        "last_results": [],   # list of 'W'/'D'/'L' most-recent-first
        "last_points": [],
        "last_gf": [],
        "last_ga": [],
        "last_clean": [],
        "last_date": None,
    }


def _form_features(stats: dict, window: int, prefix: str) -> dict:
    """Compute form features from the club's most recent `window` matches."""
    n = min(window, len(stats["last_points"]))
    if n == 0:
        return {
            f"{prefix}_ppg_{window}": np.nan,
            f"{prefix}_gf_avg_{window}": np.nan,
            f"{prefix}_ga_avg_{window}": np.nan,
            f"{prefix}_win_pct_{window}": np.nan,
            f"{prefix}_clean_pct_{window}": np.nan,
        }
    pts = stats["last_points"][:n]
    gf = stats["last_gf"][:n]
    ga = stats["last_ga"][:n]
    results = stats["last_results"][:n]
    return {
        f"{prefix}_ppg_{window}": float(np.mean(pts)),
        f"{prefix}_gf_avg_{window}": float(np.mean(gf)),
        f"{prefix}_ga_avg_{window}": float(np.mean(ga)),
        f"{prefix}_win_pct_{window}": float(np.mean([r == "W" for r in results])),
        f"{prefix}_clean_pct_{window}": float(np.mean(stats["last_clean"][:n])),
    }


def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Build the leakage-safe feature matrix.

    Parameters
    ----------
    matches : cleaned matches DataFrame (see data/process.py), containing at
        minimum date, home_club, away_club, reg_home, reg_away, outcome,
        stage_category, neutral_site, season.

    Returns
    -------
    DataFrame aligned row-by-row with ``matches`` (same order) containing
    feature columns only -- the target ``outcome`` is NOT included.
    """
    df = matches.sort_values(["date", "match_id"], kind="stable").reset_index(drop=True)

    elo = compute_elo_before(df)
    df = pd.concat([df, elo], axis=1)

    clubs: dict[str, dict] = {}
    # head-to-head: list of results from the home club's perspective? store
    # per unordered pair the sequence of (winner_club) most-recent-first.
    h2h: dict[frozenset, list[str]] = {}

    rows = []
    for row in df.itertuples(index=False):
        home, away = row.home_club, row.away_club
        hs = clubs.get(home) or _empty_club_stats()
        as_ = clubs.get(away) or _empty_club_stats()

        feat = {
            "elo_home": row.elo_home_before,
            "elo_away": row.elo_away_before,
            "elo_diff": row.elo_diff,
            "home_matches_played": hs["matches"],
            "away_matches_played": as_["matches"],
            "home_win_pct_career": hs["wins"] / hs["matches"] if hs["matches"] else np.nan,
            "away_win_pct_career": as_["wins"] / as_["matches"] if as_["matches"] else np.nan,
            "home_rest_days": (row.date - hs["last_date"]).days if hs["last_date"] is not None else np.nan,
            "away_rest_days": (row.date - as_["last_date"]).days if as_["last_date"] is not None else np.nan,
            "neutral_site": int(row.neutral_site),
            "season_start_year": row.season_start_year,
            "is_swiss_era": int(row.stage_category in ("league_phase", "playoff")),
        }
        for w in FORM_WINDOWS:
            feat.update(_form_features(hs, w, "home"))
            feat.update(_form_features(as_, w, "away"))
        # head-to-head: last meetings between the two clubs
        pair = h2h.get(frozenset((home, away)), [])
        last = pair[:H2H_WINDOW]
        feat["h2h_home_wins"] = sum(1 for w in last if w == home)
        feat["h2h_away_wins"] = sum(1 for w in last if w == away)
        feat["h2h_draws"] = sum(1 for w in last if w == "draw")
        feat["h2h_meetings"] = len(last)
        # stage one-hots (fixed category set, unknown -> all zero)
        for cat in STAGE_CATEGORIES:
            feat[f"stage_{cat}"] = int(row.stage_category == cat)
        rows.append(feat)

        # ---- update state AFTER recording features (no leakage) ----
        for club, opp, gf, ga in ((home, away, row.reg_home, row.reg_away),
                                  (away, home, row.reg_away, row.reg_home)):
            st = clubs.setdefault(club, _empty_club_stats())
            if gf > ga:
                res = "W"
            elif gf == ga:
                res = "D"
            else:
                res = "L"
            pts = {"W": 3, "D": 1, "L": 0}[res]
            st["matches"] += 1
            st["wins"] += res == "W"
            st["draws"] += res == "D"
            st["losses"] += res == "L"
            st["gf"] += gf
            st["ga"] += ga
            st["last_results"].insert(0, res)
            st["last_points"].insert(0, pts)
            st["last_gf"].insert(0, gf)
            st["last_ga"].insert(0, ga)
            st["last_clean"].insert(0, int(ga == 0))
            st["last_date"] = row.date
        # h2h record from each club's perspective not needed; store winner club
        if row.reg_home > row.reg_away:
            winner = home
        elif row.reg_home < row.reg_away:
            winner = away
        else:
            winner = "draw"
        h2h.setdefault(frozenset((home, away)), []).insert(0, winner)

    features = pd.DataFrame(rows, index=df.index)
    # Keep row alignment with the caller's frame via match order.
    features.insert(0, "match_id", df["match_id"].values)
    features.insert(1, "date", df["date"].values)
    return features


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All model input columns (identifiers and targets excluded).

    Explicit allowlist: excludes match_id, date, outcome, regulation scores,
    season, stage_category. Only feature columns are returned.
    """
    EXCLUDED = {
        "match_id", "date",
        "outcome",  # target
        "reg_home", "reg_away",  # regulation scores (post-match info)
        "season", "stage_category",  # metadata, not predictive features
    }
    return [c for c in df.columns if c not in EXCLUDED]


def main(argv: list[str] | None = None) -> int:
    import argparse

    from ucl_predictor import util

    parser = argparse.ArgumentParser(description="Build leakage-safe features")
    parser.add_argument("--config", default=None)
    parser.add_argument("--in", dest="in_path", default=None)
    parser.add_argument("--out", dest="out_path", default=None)
    args = parser.parse_args(argv)

    cfg = util.load_config(args.config)
    in_path = Path(args.in_path) if args.in_path else util.project_path(
        cfg["paths"]["processed_dir"], "matches_clean.parquet"
    )
    out_path = Path(args.out_path) if args.out_path else util.project_path(
        cfg["paths"]["processed_dir"], "features.parquet"
    )

    matches = pd.read_parquet(in_path)
    feats = build_features(matches)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out_path, index=False)
    print(f"Features: {feats.shape} -> {out_path}")
    print("Columns:", feature_columns(feats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
