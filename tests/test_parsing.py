"""Tests for the replay parsing pipeline."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.parsing.replay_parser import (
    AERIAL_HEIGHT_THRESHOLD,
    FIELD_HALF_LENGTH,
    GameMeta,
    ParsedReplay,
    _detect_hits,
    _empty_ball_df,
    _extract_metadata,
    _extract_rigid_body,
)
from src.parsing.output import save_parsed_replay


# ── Fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture
def sample_properties():
    """Minimal replay header properties dict."""
    return {
        "Id": "test-replay-001",
        "MapName": "DFH_Stadium",
        "Team0Score": 3,
        "Team1Score": 2,
        "TeamSize": 2,
        "NumFrames": 9000,
        "RecordFPS": 30,
        "Goals": [
            {"frame": 1200, "PlayerName": "Alice", "PlayerTeam": 0},
            {"frame": 3400, "PlayerName": "Bob", "PlayerTeam": 1},
        ],
        "PlayerStats": [
            {"Name": "Alice", "Goals": 2, "Assists": 1, "Saves": 0, "Shots": 5,
             "Score": 450, "Team": 0},
            {"Name": "Bob", "Goals": 1, "Assists": 0, "Saves": 2, "Shots": 3,
             "Score": 300, "Team": 1},
        ],
    }


@pytest.fixture
def sample_ball_df():
    """Ball DataFrame with a clear velocity spike at frame 50."""
    n = 100
    frames = list(range(n))
    times = [f * (1.0 / 30) for f in frames]

    # Steady velocity, then sudden change at frame 50
    vx = [100.0] * n
    vy = [200.0] * n
    vz = [0.0] * n

    # Sharp hit at frame 50
    vx[50] = -800.0
    vy[50] = 900.0
    vz[50] = 300.0

    return pd.DataFrame({
        "frame": frames,
        "time": times,
        "pos_x": [0.0] * n,
        "pos_y": [f * 10.0 for f in frames],
        "pos_z": [50.0] * 50 + [500.0] + [50.0] * 49,  # aerial at frame 50
        "vel_x": vx,
        "vel_y": vy,
        "vel_z": vz,
    })


@pytest.fixture
def sample_player_frames():
    """Two players, one near the ball at frame 50."""
    n = 100
    frames = list(range(n))
    times = [f * (1.0 / 30) for f in frames]

    alice_df = pd.DataFrame({
        "frame": frames,
        "time": times,
        "pos_x": [10.0] * n,  # Very close to ball
        "pos_y": [f * 10.0 for f in frames],
        "pos_z": [17.0] * n,
        "vel_x": [100.0] * n,
        "vel_y": [200.0] * n,
        "vel_z": [0.0] * n,
    })

    bob_df = pd.DataFrame({
        "frame": frames,
        "time": times,
        "pos_x": [5000.0] * n,  # Far from ball
        "pos_y": [0.0] * n,
        "pos_z": [17.0] * n,
        "vel_x": [0.0] * n,
        "vel_y": [0.0] * n,
        "vel_z": [0.0] * n,
    })

    return {"Alice": alice_df, "Bob": bob_df}


# ── Metadata tests ───────────────────────────────────────────────────────

def test_extract_metadata(sample_properties):
    raw = {"properties": sample_properties}
    meta = _extract_metadata(raw)

    assert meta.replay_id == "test-replay-001"
    assert meta.map_name == "DFH_Stadium"
    assert meta.team_0_score == 3
    assert meta.team_1_score == 2
    assert meta.team_size == 2
    assert len(meta.goals) == 2
    assert meta.goals[0]["player"] == "Alice"
    assert len(meta.player_stats) == 2
    assert meta.player_stats[1]["saves"] == 2


def test_extract_metadata_empty():
    meta = _extract_metadata({})
    assert meta.replay_id == ""
    assert meta.goals == []
    assert meta.player_stats == []


# ── RigidBody extraction ────────────────────────────────────────────────

def test_extract_rigid_body_standard():
    attr = {
        "RigidBody": {
            "location": {"x": 100, "y": 200, "z": 300},
            "linear_velocity": {"x": 10, "y": 20, "z": 30},
            "angular_velocity": {"x": 1, "y": 2, "z": 3},
        }
    }
    result = _extract_rigid_body(attr)
    assert result["pos_x"] == 100.0
    assert result["vel_y"] == 20.0


def test_extract_rigid_body_lowercase():
    attr = {
        "rigid_body": {
            "location": {"x": 1, "y": 2, "z": 3},
            "linear_velocity": None,
        }
    }
    result = _extract_rigid_body(attr)
    assert result["pos_x"] == 1.0
    assert result["vel_x"] == 0.0


def test_extract_rigid_body_missing():
    assert _extract_rigid_body({"SomeOtherAttr": 42}) is None


# ── Hit detection ────────────────────────────────────────────────────────

def test_detect_hits_finds_spike(sample_ball_df, sample_player_frames):
    hits = _detect_hits(sample_ball_df, sample_player_frames)

    assert not hits.empty
    # Should find hits near the velocity spike at frame 50
    assert any(abs(f - 50) <= 1 for f in hits["frame"].values)


def test_detect_hits_attributes_nearest_player(sample_ball_df, sample_player_frames):
    hits = _detect_hits(sample_ball_df, sample_player_frames)

    # The hit at/near frame 50 should be attributed to Alice (closer)
    nearby = hits[hits["frame"].between(49, 51)]
    if not nearby.empty:
        assert "Alice" in nearby["player"].values


def test_detect_hits_tags_aerial(sample_ball_df, sample_player_frames):
    hits = _detect_hits(sample_ball_df, sample_player_frames)

    # Ball z=500 at frame 50, above AERIAL_HEIGHT_THRESHOLD
    nearby = hits[hits["frame"].between(49, 51)]
    assert any(nearby["is_aerial"])


def test_detect_hits_empty_ball():
    empty = _empty_ball_df()
    hits = _detect_hits(empty, {})
    assert hits.empty


# ── Output tests ─────────────────────────────────────────────────────────

def test_save_parsed_replay_parquet(tmp_path, sample_ball_df, sample_player_frames):
    parsed = ParsedReplay(
        meta=GameMeta(replay_id="test-001", map_name="DFH_Stadium"),
        ball_df=sample_ball_df,
        player_frames=sample_player_frames,
        hits=pd.DataFrame({"frame": [50], "time": [1.67], "player": ["Alice"],
                           "ball_pos_x": [0], "ball_pos_y": [500], "ball_pos_z": [500],
                           "ball_speed": [1200], "distance_to_goal": [4000],
                           "is_aerial": [True], "is_shot": [True],
                           "is_save": [False], "is_clear": [False]}),
    )

    files = save_parsed_replay(parsed, output_dir=tmp_path, fmt="parquet")

    assert "ball" in files
    assert "hits" in files
    assert "meta" in files
    assert files["ball"].exists()

    # Verify parquet is readable
    loaded = pd.read_parquet(files["ball"])
    assert len(loaded) == 100

    # Verify meta JSON
    meta = json.loads(files["meta"].read_text())
    assert meta["replay_id"] == "test-001"


def test_save_parsed_replay_csv(tmp_path):
    parsed = ParsedReplay(
        meta=GameMeta(replay_id="csv-test"),
        ball_df=pd.DataFrame({"frame": [1, 2], "time": [0.0, 0.033],
                               "pos_x": [0, 1], "pos_y": [0, 1], "pos_z": [0, 1],
                               "vel_x": [0, 1], "vel_y": [0, 1], "vel_z": [0, 1]}),
        player_frames={},
        hits=pd.DataFrame(),
    )

    files = save_parsed_replay(parsed, output_dir=tmp_path, fmt="csv")
    assert files["ball"].suffix == ".csv"
    assert "hits" not in files  # empty hits not saved
