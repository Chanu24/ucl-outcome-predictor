"""Regression checks for reproducible input selection."""

import hashlib
from unittest.mock import Mock

import pytest

from ucl_predictor import util
from ucl_predictor.data import domestic, fetch


@pytest.mark.parametrize("old_pin", [True, False])
def test_stale_or_modified_cache_is_replaced(tmp_path, monkeypatch, old_pin):
    monkeypatch.setattr(fetch, "raw_dir", lambda cfg: tmp_path)
    key = "2020-21/cl.txt"
    path = tmp_path / key
    path.parent.mkdir()
    path.write_bytes(b"stale")
    entry = {"status": "ok", "url": "old" if old_pin else f"{fetch.RAW_BASE}/{key}",
             "sha256": hashlib.sha256(b"stale" if old_pin else b"original").hexdigest()}
    util.write_manifest(tmp_path / "manifest.json", {"files": {key: entry}})
    get = Mock(return_value=Mock(content=b"fresh"))
    monkeypatch.setattr(fetch.requests, "get", get)
    for _ in range(2):
        fetch.download_file({}, "2020-21", "cl.txt")
    assert path.read_bytes() == b"fresh"
    get.assert_called_once()


def test_failed_fetch_stops_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "raw_dir", lambda cfg: tmp_path)
    monkeypatch.setattr(fetch, "KNOWN_LAST_SEASON", fetch.FIRST_SEASON)
    path = tmp_path / fetch.FIRST_SEASON / "cl.txt"
    path.parent.mkdir()
    path.touch()
    records = [{"season": fetch.FIRST_SEASON, "file": "cl.txt", "status": "missing"}]
    monkeypatch.setattr(fetch, "fetch_all", lambda cfg, force: records)
    assert fetch.main([]) == 1


def test_untracked_league_file_rejected(tmp_path):
    util.write_manifest(tmp_path / "manifest.json", {"files": {}})
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "extra.json").touch()
    with pytest.raises(ValueError, match="manifest"):
        domestic.parse_all(tmp_path)
