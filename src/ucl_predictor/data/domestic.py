"""Domestic top-flight results from openfootball/football.json (CC0 1.0).

Only leagues with a source file for every season since their first one are
used, so coverage never depends on how a club performed. First season:
England/Germany 2010-11, Spain 2012-13, Italy 2013-14, France 2014-15,
Netherlands/Portugal 2018-19. Clubs from other leagues have no domestic data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from ucl_predictor import util
from ucl_predictor.data.fetch import USER_AGENT
from ucl_predictor.data.teams import domestic_club

COMMIT = "d2e7f3a19cc33c927bc094a6206e6251475cfa20"  # pinned, see fetch.py
RAW_BASE = f"https://raw.githubusercontent.com/openfootball/football.json/{COMMIT}"
LAST_SEASON = "2026-27"
LEAGUES = {  # league code -> first included season
    "en.1": "2010-11", "de.1": "2010-11", "es.1": "2012-13", "it.1": "2013-14",
    "fr.1": "2014-15", "nl.1": "2018-19", "pt.1": "2018-19",
}


def raw_dir(cfg: dict) -> Path:
    return util.project_path(cfg["paths"]["raw_dir"], "football_json")


def fetch_all(cfg: dict) -> None:
    """Download every league-season file and record its SHA-256."""
    keys = [f"{s}/{lg}.json" for lg, first in LEAGUES.items()
            for s in util.season_range(first, LAST_SEASON)]

    def download(key: str) -> tuple[str, dict]:
        resp = requests.get(f"{RAW_BASE}/{key}", headers={"User-Agent": USER_AGENT}, timeout=60)
        resp.raise_for_status()
        dest = raw_dir(cfg) / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(resp.content)
        return key, {"url": resp.url, "sha256": hashlib.sha256(resp.content).hexdigest(),
                     "bytes": len(resp.content)}

    with ThreadPoolExecutor(8) as pool:
        files = dict(pool.map(download, keys))
    util.write_manifest(raw_dir(cfg) / "manifest.json", {"commit": COMMIT, "files": files})


def _full_time(match: dict) -> list | None:
    """Full-time score; upstream uses {'ft': [h, a]} and, rarely, a bare [h, a]."""
    score = match.get("score")
    return score.get("ft") if isinstance(score, dict) else score


def parse_all(raw: Path) -> pd.DataFrame:
    """All played domestic matches; unplayed or abandoned fixtures are skipped."""
    rows = []
    paths = sorted(raw.glob("*/*.json"))
    manifest = raw / "manifest.json"
    if manifest.exists():
        files = util.read_manifest(manifest)["files"]
        if {p.relative_to(raw).as_posix() for p in paths} != set(files):
            raise ValueError("Domestic files differ from the manifest")
    for path in paths:
        for m in json.loads(path.read_text(encoding="utf-8"))["matches"]:
            ft = _full_time(m)
            if ft:
                rows.append((path.parent.name, path.stem, m["date"],
                             domestic_club(m["team1"]), domestic_club(m["team2"]), *ft))
    df = pd.DataFrame(rows, columns=["season", "league", "date", "home_club",
                                     "away_club", "reg_home", "reg_away"])
    df["date"] = pd.to_datetime(df["date"])
    if df.duplicated(["season", "league", "home_club", "away_club"]).any():
        raise ValueError("Duplicate domestic fixture: check club aliases")
    return df.sort_values(["date", "league", "home_club"]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and parse domestic league results")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    cfg = util.load_config(args.config)
    fetch_all(cfg)
    df = parse_all(raw_dir(cfg))
    out = util.project_path(cfg["paths"]["processed_dir"], "domestic.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Domestic: {len(df)} matches, {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
