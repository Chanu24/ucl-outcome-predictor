"""Parser for openfootball Football.TXT Champions League files.

Produces a tidy match-level DataFrame. The target variable is the
REGULATION-TIME (90 minute + stoppage) result:

    0 = home win, 1 = draw, 2 = away win

Score notation decoded from the upstream format (verified against UEFA/BBC
records):

- ``N-N (N-N)``                     -> FT score, HT score
- ``N-N a.e.t. (REG, HT)``          -> score after extra time, with the score
                                       at the end of regulation and half-time
- ``N-N pen. N-N a.e.t. (REG, HT)`` -> penalty shootout score first, then the
                                       score after extra time, then
                                       (end-of-regulation, half-time)
- single-value parentheses ``(N-N)`` on an a.e.t. line mean REG == HT.

Knockout ties decided without extra time (pre-2021 away-goals rule) appear as
ordinary matches; only the per-match result is recorded, which is all the
modelling target needs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ucl_predictor import util

# Date headers appear either as "Tue Sep 17 2024" (year included, typically at
# season start and year boundaries) or "Wed Sep 18" (year omitted). The omitted
# year is inferred from the season: Sep-Dec -> start year, Jan-Aug -> end year.
# August is the END year because cl.txt never starts before September, while the
# 2019-20 knockouts finished in August 2020.
DATE_HEADER_RE = re.compile(
    r"^\s*(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Z][a-z]{2})\s+(\d{1,2})(?:\s+(\d{4}))?\s*$"
)
STAGE_HEADER_RE = re.compile(r"^\s*▪\s*(.+?)\s*$")
# Team token: name followed by a 3-letter country code in parentheses.
TEAM_RE = re.compile(r"^(?P<name>.+?)\s*\((?P<cc>[A-Z]{3})\)\s*$")

MONTHS = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
}

SCORE_TOKEN = r"(\d+)-(\d+)"


@dataclass
class ParsedMatch:
    season: str
    stage: str
    stage_group: str
    stage_round: str | None
    date: str
    kickoff: str | None
    home_team: str
    home_cc: str
    away_team: str
    away_cc: str
    ft_home: int          # score after extra time when applicable, else regulation
    ft_away: int
    ht_home: int | None
    ht_away: int | None
    reg_home: int         # end-of-regulation (90') score -- modelling target basis
    reg_away: int
    went_to_aet: bool
    pen_home: int | None  # penalty shootout score (home perspective)
    pen_away: int | None
    source_file: str
    raw_line: str
    parse_warnings: list[str] = field(default_factory=list)


def _split_stage(header: str) -> tuple[str, str | None]:
    """'League, Matchday 1' -> ('League', 'Matchday 1'); 'Group A' -> ('Group A', None)."""
    if "," in header:
        group, _, round_ = header.partition(",")
        return group.strip(), round_.strip()
    return header.strip(), None


def _parse_score_part(part: str, raw: str) -> dict | None:
    """Parse the score/status tail of a match line."""
    part = part.strip()
    warnings: list[str] = []

    def pair(s: str) -> tuple[int, int]:
        a, b = s.split("-")
        return int(a), int(b)

    # Penalties + extra time: "PEN pen. AET a.e.t. (REG, HT)" or "... (X)"
    m = re.fullmatch(
        rf"{SCORE_TOKEN}\s*pen\.\s*{SCORE_TOKEN}\s*a\.e\.t\.\s*\(([^)]+)\)", part
    )
    if m:
        pens = pair(m.group(1) + "-" + m.group(2))
        aet = pair(m.group(3) + "-" + m.group(4))
        inside = [x.strip() for x in m.group(5).split(",")]
        nums = [x for x in inside if re.fullmatch(r"\d+-\d+", x)]
        if len(nums) == 2:
            reg, ht = pair(nums[0]), pair(nums[1])
        elif len(nums) == 1:
            reg = ht = pair(nums[0])
        else:
            return None
        return {
            "ft": aet, "ht": ht, "reg": reg, "aet": True,
            "pen": pens, "warnings": warnings,
        }

    # Extra time without penalties: "AET a.e.t. (REG, HT)"
    m = re.fullmatch(rf"{SCORE_TOKEN}\s*a\.e\.t\.\s*\(([^)]+)\)", part)
    if m:
        aet = pair(m.group(1) + "-" + m.group(2))
        inside = [x.strip() for x in m.group(3).split(",")]
        nums = [x for x in inside if re.fullmatch(r"\d+-\d+", x)]
        if len(nums) == 2:
            reg, ht = pair(nums[0]), pair(nums[1])
        elif len(nums) == 1:
            reg = ht = pair(nums[0])
        else:
            return None
        return {"ft": aet, "ht": ht, "reg": reg, "aet": True, "pen": None, "warnings": warnings}

    # Normal: "FT (HT)" or bare "FT"
    m = re.fullmatch(rf"{SCORE_TOKEN}(?:\s*\(({SCORE_TOKEN})\))?", part)
    if m:
        ft = pair(m.group(1) + "-" + m.group(2))
        ht = pair(m.group(4) + "-" + m.group(5)) if m.group(3) else None
        return {"ft": ft, "ht": ht, "reg": ft, "aet": False, "pen": None, "warnings": warnings}

    warnings.append(f"unparsed score tail: {part!r}")
    return None


def parse_match_line(line: str, season: str, stage: str, stage_round: str | None,
                    current_date: str | None, source_file: str) -> ParsedMatch | None:
    """Parse one match line; returns None for non-match lines."""
    stripped = line.strip()
    if not stripped:
        return None

    # Optional leading kickoff time.
    kickoff = None
    body = stripped
    tm = re.match(r"^(\d{1,2}):(\d{2})\s+(.*)$", stripped)
    if tm:
        kickoff = f"{int(tm.group(1)):02d}:{tm.group(2)}"
        body = tm.group(3)

    # Split on the ' v ' team separator (first occurrence).
    if " v " not in body:
        return None
    left, right = body.split(" v ", 1)

    home_m = re.match(r"^\s*(.+?)\s*\(([A-Z]{3})\)\s*$", left.strip())
    if not home_m:
        return None
    home_name, home_cc = home_m.group(1).strip(), home_m.group(2)

    # Away side: "Name (CCC) <score tail>" -- find the LAST (CCC) before digits.
    away_m = re.match(r"^\s*(.+?)\s*\(([A-Z]{3})\)\s+(.*)$", right.strip())
    if not away_m:
        # Possibly no score tail at all (unplayed fixture) -- still record teams.
        away_only = re.match(r"^\s*(.+?)\s*\(([A-Z]{3})\)\s*$", right.strip())
        if not away_only or current_date is None:
            return None
        away_name, away_cc = away_only.group(1).strip(), away_only.group(2)
        score = _parse_score_part("", line)
        if score is None:
            return None
    else:
        away_name, away_cc = away_m.group(1).strip(), away_m.group(2)
        score = _parse_score_part(away_m.group(3), line)
        if score is None:
            return None

    return ParsedMatch(
        season=season,
        stage=stage,
        stage_group=stage,
        stage_round=stage_round,
        date=current_date or "",
        kickoff=kickoff,
        home_team=home_name,
        home_cc=home_cc,
        away_team=away_name,
        away_cc=away_cc,
        ft_home=score["ft"][0],
        ft_away=score["ft"][1],
        ht_home=score["ht"][0] if score["ht"] else None,
        ht_away=score["ht"][1] if score["ht"] else None,
        reg_home=score["reg"][0],
        reg_away=score["reg"][1],
        went_to_aet=score["aet"],
        pen_home=score["pen"][0] if score["pen"] else None,
        pen_away=score["pen"][1] if score["pen"] else None,
        source_file=source_file,
        raw_line=line.rstrip("\n"),
    )


def _season_years(season: str) -> tuple[int, int]:
    start = int(season[:4])
    return start, start + 1


def parse_season_file(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Parse one cl.txt file. Returns (matches_df, warnings)."""
    season = path.parent.name
    start_year, end_year = _season_years(season)
    stage = ""
    stage_round = None
    current_date = None
    matches: list[ParsedMatch] = []
    warnings: list[str] = []

    text = path.read_text(encoding="utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("#") or not line.strip():
            continue
        dm = DATE_HEADER_RE.match(line)
        if dm:
            mon_name, day = dm.group(1), int(dm.group(2))
            mon = MONTHS[mon_name]
            if dm.group(3):
                year = int(dm.group(3))
            else:
                year = start_year if mon >= 9 else end_year
            current_date = f"{year:04d}-{mon:02d}-{day:02d}"
            continue
        sm = STAGE_HEADER_RE.match(line)
        if sm:
            stage, stage_round = _split_stage(sm.group(1))
            continue
        parsed = parse_match_line(line, season, stage, stage_round, current_date,
                                  path.name)
        if parsed is not None:
            matches.append(parsed)
        elif line.strip() and not line.lstrip().startswith(("=", "#")):
            # Non-empty, non-header line that did not parse as a match.
            if re.search(r"\bv\b", line) and current_date:
                warnings.append(f"{path.name}:{lineno}: possible unparsed match line: {line.strip()[:100]}")

    df = pd.DataFrame([m.__dict__ for m in matches])
    return df, warnings


def parse_all(raw_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Parse every season's cl.txt under raw_dir."""
    frames = []
    warnings: list[str] = []
    for season_dir in sorted(raw_dir.iterdir()):
        cl = season_dir / "cl.txt"
        if cl.exists():
            df, w = parse_season_file(cl)
            frames.append(df)
            warnings.extend(w)
    if not frames:
        return pd.DataFrame(), warnings
    out = pd.concat(frames, ignore_index=True)
    # Regulation-time outcome target: 0 = home win, 1 = draw, 2 = away win.
    diff = out["reg_home"] - out["reg_away"]
    out["outcome"] = (diff > 0).astype(int) * 0 + (diff == 0).astype(int) + (diff < 0).astype(int) * 2
    return out, warnings


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Parse openfootball cl.txt files")
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default=None, help="Output parquet/csv path")
    args = parser.parse_args(argv)

    cfg = util.load_config(args.config)
    raw = util.project_path(cfg["paths"]["raw_dir"], "openfootball")
    df, warnings = parse_all(raw)
    for w in warnings:
        print("WARN:", w)
    print(f"Parsed {len(df)} matches across {df['season'].nunique()} seasons")
    print(df.groupby("season").size().to_string())
    if args.out:
        out = util.PROJECT_ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix == ".parquet":
            df.to_parquet(out, index=False)
        else:
            df.to_csv(out, index=False)
        print("Wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
