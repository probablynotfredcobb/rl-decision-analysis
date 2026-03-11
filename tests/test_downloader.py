"""Tests for the Ballchasing API downloader module."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.api.downloader import (
    _get_api_key,
    download_replay,
    download_tier,
    list_replays,
)


@pytest.fixture(autouse=True)
def _set_api_key(monkeypatch):
    monkeypatch.setenv("BALLCHASING_TOKEN", "test-token-123")


@pytest.fixture
def tmp_replays(tmp_path):
    return tmp_path / "replays"


# ---------------------------------------------------------------------------
# _get_api_key
# ---------------------------------------------------------------------------


def test_get_api_key_success(monkeypatch):
    monkeypatch.setenv("BALLCHASING_TOKEN", "my-key")
    assert _get_api_key() == "my-key"


def test_get_api_key_missing(monkeypatch):
    monkeypatch.delenv("BALLCHASING_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="BALLCHASING_TOKEN"):
        _get_api_key()


# ---------------------------------------------------------------------------
# list_replays
# ---------------------------------------------------------------------------


def _mock_response(status=200, json_data=None, headers=None):
    resp = MagicMock()
    resp.status_code = status
    resp.headers = headers or {}
    resp.json.return_value = json_data or {}
    resp.raise_for_status = MagicMock()
    return resp


@patch("src.api.downloader.time.sleep")
@patch("src.api.downloader.requests.get")
def test_list_replays_single_page(mock_get, mock_sleep):
    replays = [{"id": f"r{i}"} for i in range(5)]
    mock_get.return_value = _mock_response(json_data={"list": replays, "next": None})

    result = list_replays("gold-1", "gold-3", count=10, delay=0)

    assert len(result) == 5
    assert result[0]["id"] == "r0"
    mock_get.assert_called_once()


@patch("src.api.downloader.time.sleep")
@patch("src.api.downloader.requests.get")
def test_list_replays_pagination(mock_get, mock_sleep):
    page1 = _mock_response(json_data={
        "list": [{"id": "a"}, {"id": "b"}],
        "next": "https://ballchasing.com/api/replays?after=abc",
    })
    page2 = _mock_response(json_data={
        "list": [{"id": "c"}],
        "next": None,
    })
    mock_get.side_effect = [page1, page2]

    result = list_replays("gold-1", "gold-3", count=10, delay=0)

    assert len(result) == 3
    assert [r["id"] for r in result] == ["a", "b", "c"]
    assert mock_get.call_count == 2


@patch("src.api.downloader.time.sleep")
@patch("src.api.downloader.requests.get")
def test_list_replays_respects_count(mock_get, mock_sleep):
    replays = [{"id": f"r{i}"} for i in range(200)]
    mock_get.return_value = _mock_response(json_data={
        "list": replays,
        "next": "https://ballchasing.com/api/replays?after=xyz",
    })

    result = list_replays("gold-1", "gold-3", count=5, delay=0)

    assert len(result) == 5
    # Should not follow pagination since we already have enough
    mock_get.assert_called_once()


@patch("src.api.downloader.time.sleep")
@patch("src.api.downloader.requests.get")
def test_list_replays_handles_rate_limit(mock_get, mock_sleep):
    rate_limited = _mock_response(status=429, headers={"Retry-After": "2"})
    rate_limited.raise_for_status.side_effect = None  # won't be called
    ok = _mock_response(json_data={"list": [{"id": "x"}], "next": None})
    mock_get.side_effect = [rate_limited, ok]

    result = list_replays("gold-1", "gold-3", count=5, delay=0)

    assert len(result) == 1
    mock_sleep.assert_any_call(2)


# ---------------------------------------------------------------------------
# download_replay
# ---------------------------------------------------------------------------


@patch("src.api.downloader.requests.get")
def test_download_replay_saves_file(mock_get, tmp_replays):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = b"REPLAY_DATA_HERE"
    mock_resp.raise_for_status = MagicMock()
    mock_get.return_value = mock_resp

    path = download_replay("abc123", tmp_replays)

    assert path == tmp_replays / "abc123.replay"
    assert path.read_bytes() == b"REPLAY_DATA_HERE"


@patch("src.api.downloader.requests.get")
def test_download_replay_skips_existing(mock_get, tmp_replays):
    tmp_replays.mkdir(parents=True)
    existing = tmp_replays / "abc123.replay"
    existing.write_bytes(b"OLD_DATA")

    path = download_replay("abc123", tmp_replays)

    assert path == existing
    mock_get.assert_not_called()


# ---------------------------------------------------------------------------
# download_tier
# ---------------------------------------------------------------------------


@patch("src.api.downloader.time.sleep")
@patch("src.api.downloader.download_replay")
@patch("src.api.downloader.list_replays")
def test_download_tier_happy_path(mock_list, mock_dl, mock_sleep, tmp_path):
    mock_list.return_value = [{"id": "r1"}, {"id": "r2"}]
    mock_dl.side_effect = lambda rid, dest: dest / f"{rid}.replay"

    with patch("src.api.downloader.REPLAYS_DIR", tmp_path):
        paths = download_tier("gold", count=2, download_delay=0)

    assert len(paths) == 2
    mock_list.assert_called_once()


def test_download_tier_invalid_tier():
    with pytest.raises(ValueError, match="Unknown tier"):
        download_tier("grandmaster")
