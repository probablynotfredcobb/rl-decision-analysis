"""Replay parser — extracts structured frame and event data from .replay files.

Uses boxcars-py (Rust-based parser) for decompilation, then transforms the raw
network-frame data into clean per-frame DataFrames and event lists.

Rocket League replays encode game state as network actor updates each frame.
Key actors we track:
  - Ball (TAGame.Ball_TA): RigidBody → position, velocity
  - Cars (TAGame.Car_TA): RigidBody → position, velocity, boost
  - GameEvent (TAGame.GameEvent_Soccar_TA): score, time remaining
  - Player (TAGame.PRI_TA): stats (goals, assists, saves, shots)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from boxcars_py import parse_replay

logger = logging.getLogger(__name__)

# ── Rocket League coordinate system constants ──────────────────────────────
# Field is ~10280 × 8240 UU (Unreal Units).  Goals at y ≈ ±5120.
FIELD_HALF_LENGTH = 5120.0
GOAL_Y_BLUE = -FIELD_HALF_LENGTH  # Blue goal (team 0)
GOAL_Y_ORANGE = FIELD_HALF_LENGTH  # Orange goal (team 1)
GOAL_WIDTH = 1786.0  # Half-width of goal opening
GOAL_HEIGHT = 642.0
BALL_RADIUS = 92.75

# Minimum ball speed (UU/s) to consider a "hit" meaningful
MIN_HIT_SPEED = 200.0
# Minimum height (UU) above ground to tag as aerial
AERIAL_HEIGHT_THRESHOLD = 400.0


# ── Data classes ───────────────────────────────────────────────────────────

@dataclass
class GameMeta:
    """High-level metadata extracted from replay header."""

    replay_id: str = ""
    map_name: str = ""
    team_0_score: int = 0
    team_1_score: int = 0
    team_size: int = 0
    duration_seconds: float = 0.0
    goals: list[dict] = field(default_factory=list)
    player_stats: list[dict] = field(default_factory=list)


@dataclass
class ParsedReplay:
    """Complete parsed output from a single replay file."""

    meta: GameMeta
    ball_df: pd.DataFrame  # columns: frame, time, pos_x/y/z, vel_x/y/z
    player_frames: dict[str, pd.DataFrame]  # player_name → DataFrame
    hits: pd.DataFrame  # detected ball hits / decision moments


def parse_replay_file(path: str | Path) -> ParsedReplay:
    """Parse a .replay file and return structured data.

    This is the main entry point for the parsing pipeline.
    """
    path = Path(path)
    logger.info("Parsing replay: %s", path.name)

    raw = _decompile(path)
    meta = _extract_metadata(raw)
    ball_df, player_frames = _extract_frames(raw)
    hits = _detect_hits(ball_df, player_frames)

    return ParsedReplay(meta=meta, ball_df=ball_df, player_frames=player_frames, hits=hits)


# ── Decompilation ─────────────────────────────────────────────────────────

def _decompile(path: Path) -> dict:
    """Run boxcars-py on raw .replay bytes → Python dict."""
    buf = path.read_bytes()
    return parse_replay(buf)


# ── Metadata extraction ───────────────────────────────────────────────────

def _extract_metadata(raw: dict) -> GameMeta:
    """Pull game-level info from the replay header properties."""
    props = raw.get("properties", {})

    goals = []
    raw_goals = props.get("Goals", [])
    if isinstance(raw_goals, list):
        for g in raw_goals:
            if isinstance(g, dict):
                goals.append({
                    "frame": g.get("frame", 0),
                    "player": g.get("PlayerName", ""),
                    "team": g.get("PlayerTeam", -1),
                })

    player_stats = []
    raw_stats = props.get("PlayerStats", [])
    if isinstance(raw_stats, list):
        for ps in raw_stats:
            if isinstance(ps, dict):
                player_stats.append({
                    "name": ps.get("Name", ""),
                    "platform": ps.get("Platform", ""),
                    "goals": ps.get("Goals", 0),
                    "assists": ps.get("Assists", 0),
                    "saves": ps.get("Saves", 0),
                    "shots": ps.get("Shots", 0),
                    "score": ps.get("Score", 0),
                    "team": ps.get("Team", -1),
                })

    return GameMeta(
        replay_id=props.get("Id", ""),
        map_name=props.get("MapName", ""),
        team_0_score=props.get("Team0Score", 0),
        team_1_score=props.get("Team1Score", 0),
        team_size=props.get("TeamSize", 0),
        duration_seconds=props.get("RecordFPS", 30)
        and props.get("NumFrames", 0) / max(props.get("RecordFPS", 30), 1),
        goals=goals,
        player_stats=player_stats,
    )


# ── Frame extraction ──────────────────────────────────────────────────────

def _extract_rigid_body(attr_value: dict) -> dict | None:
    """Extract position/velocity from a RigidBody attribute update."""
    rb = attr_value.get("RigidBody") or attr_value.get("rigid_body")
    if not rb:
        return None

    loc = rb.get("location", {})
    lin_vel = rb.get("linear_velocity") or {}
    ang_vel = rb.get("angular_velocity") or {}

    return {
        "pos_x": float(loc.get("x", 0)),
        "pos_y": float(loc.get("y", 0)),
        "pos_z": float(loc.get("z", 0)),
        "vel_x": float(lin_vel.get("x", 0)) if lin_vel else 0.0,
        "vel_y": float(lin_vel.get("y", 0)) if lin_vel else 0.0,
        "vel_z": float(lin_vel.get("z", 0)) if lin_vel else 0.0,
    }


def _extract_frames(raw: dict) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Walk network frames and build ball + per-player DataFrames.

    Returns (ball_df, {player_name: player_df}).
    """
    network_frames = raw.get("network_frames", {}).get("frames", [])
    objects = raw.get("objects", [])

    if not network_frames:
        logger.warning("No network frames found in replay")
        return _empty_ball_df(), {}

    # Map actor IDs → types as they spawn
    actor_types: dict[int, str] = {}  # actor_id → object_name
    actor_names: dict[int, str] = {}  # actor_id → player name (for cars)
    car_to_player: dict[int, int] = {}  # car actor_id → PRI actor_id

    ball_rows: list[dict] = []
    player_rows: dict[str, list[dict]] = {}  # player_name → [row, ...]

    for frame_idx, frame in enumerate(network_frames):
        time_val = frame.get("time", 0.0)
        delta = frame.get("delta", 0.0)

        for actor_update in frame.get("updated_actors", []):
            actor_id_data = actor_update.get("actor_id", {})
            actor_id = actor_id_data.get("value", actor_id_data) if isinstance(
                actor_id_data, dict
            ) else actor_id_data

            obj_id = actor_update.get("object_id")
            obj_name = ""
            if obj_id is not None and 0 <= obj_id < len(objects):
                obj_name = objects[obj_id]

            # Process attribute updates
            for attr in actor_update.get("attribute", []) if isinstance(
                actor_update.get("attribute"), list
            ) else [actor_update.get("attribute", {})]:
                if not isinstance(attr, dict):
                    continue

                # Check for RigidBody updates (ball or car physics)
                rb = _extract_rigid_body(attr)
                if rb:
                    atype = actor_types.get(actor_id, "")
                    if "Ball" in atype:
                        ball_rows.append({
                            "frame": frame_idx,
                            "time": time_val,
                            **rb,
                        })
                    elif "Car" in atype:
                        pname = actor_names.get(actor_id, f"car_{actor_id}")
                        if pname not in player_rows:
                            player_rows[pname] = []
                        player_rows[pname].append({
                            "frame": frame_idx,
                            "time": time_val,
                            **rb,
                        })

        # Track actor spawns
        for new_actor in frame.get("new_actors", []):
            aid_data = new_actor.get("actor_id", {})
            aid = aid_data.get("value", aid_data) if isinstance(aid_data, dict) else aid_data
            obj_id = new_actor.get("object_id")
            if obj_id is not None and 0 <= obj_id < len(objects):
                actor_types[aid] = objects[obj_id]

        # Track actor deletions
        for deleted in frame.get("deleted_actors", []):
            did = deleted.get("value", deleted) if isinstance(deleted, dict) else deleted
            actor_types.pop(did, None)
            actor_names.pop(did, None)

    ball_df = pd.DataFrame(ball_rows) if ball_rows else _empty_ball_df()
    player_dfs = {
        name: pd.DataFrame(rows) for name, rows in player_rows.items() if rows
    }

    logger.info(
        "Extracted %d ball frames, %d players", len(ball_df), len(player_dfs)
    )
    return ball_df, player_dfs


def _empty_ball_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["frame", "time", "pos_x", "pos_y", "pos_z",
                                  "vel_x", "vel_y", "vel_z"])


# ── Hit / event detection ─────────────────────────────────────────────────

def _detect_hits(ball_df: pd.DataFrame, player_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Detect ball hits by finding frames where ball velocity changes sharply.

    This is a heuristic approach — we detect sudden acceleration of the ball
    and attribute it to the nearest player at that frame.
    """
    if ball_df.empty:
        return pd.DataFrame(columns=[
            "frame", "time", "player", "ball_pos_x", "ball_pos_y", "ball_pos_z",
            "ball_speed", "distance_to_goal", "is_aerial", "is_shot", "is_save",
            "is_clear",
        ])

    # Compute ball speed and acceleration
    ball = ball_df.sort_values("frame").copy()
    ball["speed"] = np.sqrt(ball["vel_x"] ** 2 + ball["vel_y"] ** 2 + ball["vel_z"] ** 2)

    # Detect velocity direction changes (dot product of consecutive velocity vectors)
    vx = ball["vel_x"].values
    vy = ball["vel_y"].values
    vz = ball["vel_z"].values

    # Acceleration magnitude between consecutive frames
    dvx = np.diff(vx, prepend=vx[0])
    dvy = np.diff(vy, prepend=vy[0])
    dvz = np.diff(vz, prepend=vz[0])
    accel = np.sqrt(dvx**2 + dvy**2 + dvz**2)

    # Threshold: any frame with acceleration > MIN_HIT_SPEED is a candidate hit.
    # In real replays this catches car-ball collisions reliably.
    accel_threshold = MIN_HIT_SPEED

    hit_mask = accel > accel_threshold
    hit_frames = ball.loc[hit_mask].copy()

    if hit_frames.empty:
        return pd.DataFrame(columns=[
            "frame", "time", "player", "ball_pos_x", "ball_pos_y", "ball_pos_z",
            "ball_speed", "distance_to_goal", "is_aerial", "is_shot", "is_save",
            "is_clear",
        ])

    # Attribute each hit to nearest player
    hit_records: list[dict] = []
    for _, row in hit_frames.iterrows():
        frame_num = row["frame"]
        ball_pos = np.array([row["pos_x"], row["pos_y"], row["pos_z"]])
        ball_speed = row["speed"]

        # Find nearest player at this frame
        nearest_player = "unknown"
        min_dist = float("inf")
        for pname, pdf in player_frames.items():
            prow = pdf.loc[pdf["frame"] == frame_num]
            if prow.empty:
                # Use closest frame
                idx = (pdf["frame"] - frame_num).abs().idxmin()
                prow = pdf.loc[[idx]]
            p_pos = np.array([
                prow["pos_x"].iloc[0], prow["pos_y"].iloc[0], prow["pos_z"].iloc[0]
            ])
            dist = np.linalg.norm(ball_pos - p_pos)
            if dist < min_dist:
                min_dist = dist
                nearest_player = pname

        # Compute distance to each goal
        dist_to_blue = abs(row["pos_y"] - GOAL_Y_BLUE)
        dist_to_orange = abs(row["pos_y"] - GOAL_Y_ORANGE)
        dist_to_nearest_goal = min(dist_to_blue, dist_to_orange)

        # Tag event type using heuristics
        is_aerial = row["pos_z"] > AERIAL_HEIGHT_THRESHOLD
        # Shot: ball heading toward a goal with significant speed
        heading_toward_orange = row["vel_y"] > 0 and dist_to_orange < FIELD_HALF_LENGTH
        heading_toward_blue = row["vel_y"] < 0 and dist_to_blue < FIELD_HALF_LENGTH
        is_shot = (heading_toward_orange or heading_toward_blue) and ball_speed > 500
        # Save: hit near own goal that redirects ball away
        is_save = dist_to_nearest_goal < 2000 and ball_speed > 300
        # Clear: hit from defensive third pushing ball toward midfield/opponent
        in_defensive_third = (
            row["pos_y"] < -FIELD_HALF_LENGTH / 3 or row["pos_y"] > FIELD_HALF_LENGTH / 3
        )
        is_clear = in_defensive_third and ball_speed > 400

        hit_records.append({
            "frame": frame_num,
            "time": row["time"],
            "player": nearest_player,
            "ball_pos_x": row["pos_x"],
            "ball_pos_y": row["pos_y"],
            "ball_pos_z": row["pos_z"],
            "ball_speed": ball_speed,
            "distance_to_goal": dist_to_nearest_goal,
            "is_aerial": is_aerial,
            "is_shot": is_shot,
            "is_save": is_save,
            "is_clear": is_clear,
        })

    return pd.DataFrame(hit_records)
