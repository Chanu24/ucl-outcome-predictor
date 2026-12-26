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
Domestic      : xelo_* (one Elo table over UCL and domestic matches),
                adj_form_10 (mean score minus Elo expectation, i.e. form
                adjusted for opponent and venue), domestic points and goal
                difference, days since the last match in any competition
"""

from __future__ import annotations

from collections import defaultdict, deque
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

from ucl_predictor.models.elo import INITIAL_RATING, EloState, compute_elo_before

FORM_WINDOWS = (5, 10)
DOMESTIC_WINDOW = 10
MAX_REST = 30  # days; a longer break carries no further information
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


def build_features(matches: pd.DataFrame, domestic: pd.DataFrame) -> pd.DataFrame:
    """Build the leakage-safe feature matrix.

    Parameters
    ----------
    matches : cleaned matches DataFrame (see data/process.py), containing at
        minimum date, home_club, away_club, reg_home, reg_away, outcome,
        stage_category, neutral_site, season.
    domestic : league results from data/domestic.py.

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
    return pd.concat([features, build_domestic_features(df, domestic)], axis=1)


def build_domestic_features(matches: pd.DataFrame, domestic: pd.DataFrame) -> pd.DataFrame:
    """Features from one Elo table and match log shared by UCL and domestic games."""
    return pd.DataFrame(_replay(matches, domestic)[0], index=matches.index)


def club_states(matches: pd.DataFrame, domestic: pd.DataFrame) -> pd.DataFrame:
    """Rating and last match of every club after all supplied results."""
    _, elo, log = _replay(matches, domestic)
    return pd.DataFrame([{"club": c, "rating": r, "adj_form_10": np.mean(log[c]["over"]),
                          "last_match": log[c]["date"], "has_domestic_data": bool(log[c]["pts"])}
                         for c, r in elo.ratings.items()]).sort_values("rating", ascending=False)


def _replay(matches: pd.DataFrame, domestic: pd.DataFrame) -> tuple[list[dict], EloState, dict]:
    """Walk through all results; return (features per match, ratings, match log).

    Dates are processed in order and every fixture on a date is read before any
    result of that date is applied, so a feature only uses strictly earlier days.
    """
    cols = ["date", "home_club", "away_club", "reg_home", "reg_away"]
    ucl = matches[cols + ["neutral_site"]].assign(row=range(len(matches)), league=None)
    events = pd.concat([ucl, domestic[cols + ["league"]].assign(neutral_site=False, row=-1)],
                       ignore_index=True).sort_values("date", kind="stable")
    elo = EloState()
    last_seen: dict[str, dict[str, pd.Timestamp]] = {}  # league -> club -> last match
    log = defaultdict(lambda: {"over": deque(maxlen=DOMESTIC_WINDOW),
                               "pts": deque(maxlen=DOMESTIC_WINDOW),
                               "gd": deque(maxlen=DOMESTIC_WINDOW), "date": None})
    out: list[dict] = [{}] * len(matches)

    for date, group in groupby(events.itertuples(index=False), key=lambda m: m.date):
        day = list(group)
        for m in day:
            if m.row < 0:
                continue
            feat = {}
            for side, club in (("home", m.home_club), ("away", m.away_club)):
                s = log[club]
                covered = len(s["pts"]) > 0
                feat |= {
                    f"xelo_{side}": elo.rating(club),
                    f"{side}_adj_form_10": np.mean(s["over"]) if s["over"] else np.nan,
                    f"{side}_dom_ppg_10": np.mean(s["pts"]) if covered else np.nan,
                    f"{side}_dom_gd_10": np.mean(s["gd"]) if covered else np.nan,
                    f"{side}_dom_covered": int(covered),
                    f"{side}_rest_all": min((date - s["date"]).days, MAX_REST) if covered else np.nan,
                }
            feat["xelo_diff"] = feat["xelo_home"] - feat["xelo_away"]
            out[m.row] = feat

        for m in day:
            clubs = (m.home_club, m.away_club)
            if m.row < 0:
                seen = last_seen.setdefault(m.league, {})
                for club in clubs:
                    if club not in elo.ratings:
                        elo.ratings[club] = _newcomer_rating(elo, seen, date)
                    seen[club] = date
            over = elo.update(*clubs, m.reg_home, m.reg_away, m.neutral_site)
            gd = m.reg_home - m.reg_away
            for club, sign in zip(clubs, (1, -1)):
                s = log[club]
                s["over"].append(sign * over)
                s["date"] = date
                if m.row < 0:
                    s["pts"].append(3 if sign * gd > 0 else int(gd == 0))
                    s["gd"].append(sign * gd)
    return out, elo, log


def _newcomer_rating(elo: EloState, seen: dict[str, pd.Timestamp], date: pd.Timestamp) -> float:
    """Start a promoted club level with the three weakest clubs of the last year.

    In a league's first weeks nobody has a history, so everyone starts at 1500.
    """
    if not seen or date - min(seen.values()) < pd.Timedelta(days=60):
        return INITIAL_RATING
    current = [elo.rating(c) for c, d in seen.items() if date - d < pd.Timedelta(days=365)]
    return float(np.mean(sorted(current)[:3])) if current else INITIAL_RATING


# The complete list of permitted model inputs. A column that is not named here
# can never reach a model, whatever else is merged into the frame.
BASE_FEATURES = [
    "elo_home", "elo_away", "elo_diff", "home_matches_played", "away_matches_played",
    "home_win_pct_career", "away_win_pct_career", "home_rest_days", "away_rest_days",
    "neutral_site", "season_start_year", "is_swiss_era",
    *[f"{side}_{stat}_{w}" for w in FORM_WINDOWS for side in ("home", "away")
      for stat in ("ppg", "gf_avg", "ga_avg", "win_pct", "clean_pct")],
    "h2h_home_wins", "h2h_away_wins", "h2h_draws", "h2h_meetings",
    *[f"stage_{c}" for c in STAGE_CATEGORIES],
]
DOMESTIC_FEATURES = [
    "xelo_home", "xelo_away", "xelo_diff",
    *[f"{side}_{stat}" for side in ("home", "away")
      for stat in ("adj_form_10", "dom_ppg_10", "dom_gd_10", "dom_covered", "rest_all")],
]


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Allowlisted model inputs present in ``df``."""
    return [c for c in BASE_FEATURES + DOMESTIC_FEATURES if c in df.columns]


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
    domestic = pd.read_parquet(util.project_path(
        cfg["paths"]["processed_dir"], "domestic.parquet"))
    feats = build_features(matches, domestic)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out_path, index=False)
    print(f"Features: {feats.shape} -> {out_path}")
    print("Columns:", feature_columns(feats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
