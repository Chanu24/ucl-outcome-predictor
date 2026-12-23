"""Tests for the Football.TXT parser."""

import pandas as pd
import pytest

from ucl_predictor.data.parse import parse_match_line, parse_season_file
from ucl_predictor.data.process import load_and_clean, stage_category


def test_normal_match():
    line = "    21:00  FC Barcelona (ESP)      v Real Madrid CF (ESP)     3-1 (0-0)"
    m = parse_match_line(line, "2024-25", "League", "Matchday 1", "2024-09-17", "cl.txt")
    assert m is not None
    assert m.home_team == "FC Barcelona"
    assert m.away_team == "Real Madrid CF"
    assert (m.reg_home, m.reg_away) == (3, 1)
    assert (m.ht_home, m.ht_away) == (0, 0)
    assert not m.went_to_aet
    assert m.pen_home is None


def test_aet_match_regulation_score():
    # Verified vs BBC: regulation 3-0, HT 1-0, ET 5-0 final.
    line = "    21:00  Sporting Clube de Portugal (POR) v FK Bodø/Glimt (NOR)      5-0 a.e.t. (3-0, 1-0)"
    m = parse_match_line(line, "2025-26", "Finals", "Round of 16", "2026-03-17", "cl.txt")
    assert m.went_to_aet
    assert (m.ft_home, m.ft_away) == (5, 0)
    assert (m.reg_home, m.reg_away) == (3, 0)
    assert (m.ht_home, m.ht_away) == (1, 0)


def test_penalty_match():
    # Verified vs UEFA: pens 4-2 Arsenal, 1-0 after ET, reg 1-0, HT 1-0.
    line = "    21:00  Arsenal FC (ENG)        v FC Porto (POR)           4-2 pen. 1-0 a.e.t. (1-0, 1-0)"
    m = parse_match_line(line, "2023-24", "Finals", "Round of 16", "2024-03-12", "cl.txt")
    assert m.went_to_aet
    assert (m.pen_home, m.pen_away) == (4, 2)
    assert (m.reg_home, m.reg_away) == (1, 0)


def test_non_match_line_returns_none():
    assert parse_match_line("▪ League, Matchday 1", "2024-25", "", None, None, "cl.txt") is None
    assert parse_match_line("", "2024-25", "", None, None, "cl.txt") is None


def test_stage_category_new_format():
    assert stage_category("League", "Matchday 1") == "league_phase"
    assert stage_category("Playoffs", "Matchday 1") == "playoff"
    assert stage_category("Finals", "Round of 16") == "round_of_16"
    assert stage_category("Finals", "Quarterfinals") == "quarterfinal"
    assert stage_category("Finals", "Semifinals") == "semifinal"
    assert stage_category("Finals", "Final") == "final"


def test_stage_category_old_format():
    assert stage_category("Group A", None) == "group_stage"
    assert stage_category("Gruppe G", None) == "group_stage"
    assert stage_category("Round of 16", None) == "round_of_16"
    assert stage_category("Quarterfinals", None) == "quarterfinal"
    assert stage_category("Semifinals", None) == "semifinal"
    assert stage_category("Final", None) == "final"


def test_unknown_stage_raises():
    with pytest.raises(ValueError):
        stage_category("Mystery Round", None)


def test_parse_all_seasons_no_warnings_on_real_data(tmp_path):
    """Every cl.txt in data/raw must parse with zero unparsed match lines."""
    from ucl_predictor import util

    raw = util.project_path("data", "raw", "openfootball")
    if not raw.exists():
        pytest.skip("raw data not fetched")
    from ucl_predictor.data.parse import parse_all

    df, warnings = parse_all(raw)
    assert len(df) > 1900
    assert warnings == []
    assert df["outcome"].isin([0, 1, 2]).all()


def test_clean_pipeline_end_to_end(tmp_path):
    from ucl_predictor import util

    raw_parquet = util.project_path("data", "processed", "matches.parquet")
    if not raw_parquet.exists():
        pytest.skip("processed matches not built")
    df, report = load_and_clean(raw_parquet)
    assert len(df) == report["rows_out"]
    assert report["duplicate_fixtures"] == 0
    assert set(df["outcome"].unique()) <= {0, 1, 2}
    # Every club must be canonical (no raw aliases leak through)
    assert df["home_club"].isin(list(__import__("ucl_predictor.data.teams", fromlist=["TEAM_ALIASES"]).TEAM_ALIASES)).all()
