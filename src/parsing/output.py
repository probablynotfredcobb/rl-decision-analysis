"""Write parsed replay data to structured Parquet/CSV files."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DIR
from src.parsing.replay_parser import ParsedReplay

logger = logging.getLogger(__name__)


def save_parsed_replay(
    parsed: ParsedReplay,
    output_dir: Path | None = None,
    fmt: str = "parquet",
) -> dict[str, Path]:
    """Save parsed replay data to disk.

    Returns dict of {label: path} for each file written.
    """
    output_dir = output_dir or PROCESSED_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    replay_id = parsed.meta.replay_id or "unknown"
    write_fn = _write_parquet if fmt == "parquet" else _write_csv
    suffix = ".parquet" if fmt == "parquet" else ".csv"

    written: dict[str, Path] = {}

    # Ball frames
    if not parsed.ball_df.empty:
        p = output_dir / f"{replay_id}_ball{suffix}"
        write_fn(parsed.ball_df, p)
        written["ball"] = p

    # Player frames
    for player_name, df in parsed.player_frames.items():
        safe_name = player_name.replace(" ", "_").replace("/", "_")
        p = output_dir / f"{replay_id}_player_{safe_name}{suffix}"
        write_fn(df, p)
        written[f"player_{safe_name}"] = p

    # Hits / decision moments
    if not parsed.hits.empty:
        p = output_dir / f"{replay_id}_hits{suffix}"
        write_fn(parsed.hits, p)
        written["hits"] = p

    # Metadata as JSON
    meta_path = output_dir / f"{replay_id}_meta.json"
    import json
    meta_dict = {
        "replay_id": parsed.meta.replay_id,
        "map_name": parsed.meta.map_name,
        "team_0_score": parsed.meta.team_0_score,
        "team_1_score": parsed.meta.team_1_score,
        "team_size": parsed.meta.team_size,
        "duration_seconds": parsed.meta.duration_seconds,
        "goals": parsed.meta.goals,
        "player_stats": parsed.meta.player_stats,
    }
    meta_path.write_text(json.dumps(meta_dict, indent=2))
    written["meta"] = meta_path

    logger.info("Saved %d files for replay %s → %s", len(written), replay_id, output_dir)
    return written


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    df.to_parquet(path, index=False)


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
