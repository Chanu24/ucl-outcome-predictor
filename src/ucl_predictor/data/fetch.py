"""Data acquisition for the UCL outcome predictor.

Primary source: openfootball/champions-league on GitHub
(https://github.com/openfootball/champions-league), licensed CC0 1.0 (public
domain). It publishes Football.TXT match files for the UEFA Champions League
(``cl.txt``) for seasons 2011-12 through 2025-26.

Files are downloaded verbatim into ``data/raw/openfootball/{season}/`` and
every download is tracked in ``manifest.json`` (URL, timestamp, SHA-256, size)
for reproducibility.

Earlier reconnaissance found that football-data.co.uk no longer publishes UCL
CSV files publicly and the ClubElo CSV API (api.clubelo.com) is deprecated
behind authentication; both are documented in docs/data-sources.md.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import requests

from ucl_predictor import util

REPO_API = "https://api.github.com/repos/openfootball/champions-league/contents"
# Pinned so a rebuild years from now yields the same bytes; bump deliberately.
COMMIT = "abfaeddc2ee3d14f99ecc163c9ddb46cb4d67cef"
RAW_BASE = f"https://raw.githubusercontent.com/openfootball/champions-league/{COMMIT}"
USER_AGENT = "ucl-outcome-predictor/0.1 (academic research)"
REQUEST_DELAY_S = 0.5

# Seasons to acquire. The repo covers 2011-12..2025-26; later seasons are added
# automatically if the upstream repo publishes them.
FIRST_SEASON = "2011-12"
KNOWN_LAST_SEASON = "2025-26"
# Files we treat as UCL match data. Qualifier/Conference/Europa files
# (clq.txt, conf.txt, confq.txt, el.txt, elq.txt) are fetched for completeness
# but excluded from the modelling dataset (see docs/data-sources.md).
MAIN_FILE = "cl.txt"
AUXILIARY_FILES = ("clq.txt", "conf.txt", "confq.txt", "el.txt", "elq.txt")


def _api_headers() -> dict:
    """Anonymous by default; a GITHUB_TOKEN avoids shared-IP rate limits in CI."""
    token = os.environ.get("GITHUB_TOKEN")
    return {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json",
            **({"Authorization": f"Bearer {token}"} if token else {})}


def raw_dir(cfg: dict) -> Path:
    return util.project_path(cfg["paths"]["raw_dir"], "openfootball")


def manifest_path(cfg: dict) -> Path:
    return raw_dir(cfg) / "manifest.json"


def list_season_files(season: str) -> list[str]:
    """Return downloadable .txt filenames for a season via the GitHub API."""
    resp = requests.get(
        f"{REPO_API}/{season}",
        headers=_api_headers(),
        params={"ref": COMMIT},
        timeout=60,
    )
    if resp.status_code == 404:
        return []
    resp.raise_for_status()
    return sorted(x["name"] for x in resp.json() if x["name"].endswith(".txt"))


def available_seasons() -> list[str]:
    """Season directory names present in the upstream repo."""
    resp = requests.get(
        REPO_API,
        headers=_api_headers(),
        params={"ref": COMMIT},
        timeout=60,
    )
    resp.raise_for_status()
    seasons = sorted(
        x["name"] for x in resp.json() if x["type"] == "dir" and "-" in x["name"]
    )
    return seasons


def download_file(cfg: dict, season: str, filename: str, *, force: bool = False) -> dict:
    """Download one raw file; returns its manifest entry."""
    out_dir = raw_dir(cfg) / season
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / filename
    manifest = util.read_manifest(manifest_path(cfg))
    key = f"{season}/{filename}"

    url = f"{RAW_BASE}/{season}/{filename}"
    cached = manifest["files"].get(key, {})
    if (dest.exists() and not force and cached.get("status") == "ok"
            and cached.get("url") == url
            and cached.get("sha256") == hashlib.sha256(dest.read_bytes()).hexdigest()):
        return cached

    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
        resp.raise_for_status()
        content = resp.content
    except requests.RequestException as exc:
        entry = {
            "status": "missing",
            "url": url,
            "season": season,
            "file": filename,
            "error": str(exc),
            "fetched_at": util.utc_now_iso(),
        }
        manifest["files"][key] = entry
        util.write_manifest(manifest_path(cfg), manifest)
        return entry

    dest.write_bytes(content)

    entry = {
        "status": "ok",
        "url": url,
        "season": season,
        "file": filename,
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
        "fetched_at": util.utc_now_iso(),
    }
    manifest["files"][key] = entry
    util.write_manifest(manifest_path(cfg), manifest)
    return entry


def fetch_all(cfg: dict, *, force: bool = False) -> list[dict]:
    """Fetch every season the upstream repo publishes (from FIRST_SEASON on)."""
    seasons = [s for s in available_seasons() if s >= FIRST_SEASON]
    records = []
    for season in seasons:
        for filename in list_season_files(season):
            entry = download_file(cfg, season, filename, force=force)
            records.append({"season": season, "file": filename, "status": entry["status"]})
            print(f"{season}/{filename}: {entry['status']}")
            time.sleep(REQUEST_DELAY_S)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch UCL data from openfootball/champions-league")
    parser.add_argument("--config", default=None, help="Path to config YAML")
    parser.add_argument("--season", default=None, help="Single season, e.g. 2024-25")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    args = parser.parse_args(argv)

    cfg = util.load_config(args.config)
    if args.season:
        files = list_season_files(args.season)
        if not files:
            print(f"No files found for season {args.season}")
            return 1
        ok = True
        for filename in files:
            entry = download_file(cfg, args.season, filename, force=args.force)
            print(f"{args.season}/{filename}: {entry['status']}")
            ok &= entry["status"] in {"ok", "cached"}
        return 0 if ok else 1

    records = fetch_all(cfg, force=args.force)
    from collections import Counter

    print("\nSummary:", dict(Counter(r["status"] for r in records)))
    expected = set(util.season_range(FIRST_SEASON, KNOWN_LAST_SEASON))
    found = {r["season"] for r in records if r["file"] == MAIN_FILE}
    local = {p.parent.name for p in raw_dir(cfg).glob("*/cl.txt")}
    if found != expected or local != expected or any(r["status"] != "ok" for r in records):
        print("Incomplete or unexpected download set. Check the manifest and cached seasons.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
