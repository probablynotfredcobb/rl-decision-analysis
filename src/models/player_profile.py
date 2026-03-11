"""Player skill profiler — personal multipliers vs rank baseline.

Given a trained RankBaselineModel and 10-20 replays from a single player,
computes how that player's actual success rates differ from the baseline
prediction for their rank.

Output: a PlayerProfile with multipliers like:
  shot_accuracy_multiplier = P(goal | player shots) / P(goal | rank shots)

If the baseline says a Gold player makes a shot 15% of the time, but this
player makes it 22% of the time, their multiplier is 1.47.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.models.baseline import RankBaselineModel

logger = logging.getLogger(__name__)

# Minimum number of events to compute a reliable multiplier
MIN_EVENTS = 5


@dataclass
class PlayerProfile:
    """Skill profile for a single player relative to their rank baseline."""

    player_name: str
    rank_tier: str
    n_replays: int = 0

    # Multipliers: >1 means better than rank average, <1 means worse
    shot_accuracy_multiplier: float = 1.0
    aerial_multiplier: float = 1.0
    save_success_multiplier: float = 1.0
    clear_success_multiplier: float = 1.0

    # Raw counts for transparency
    total_shots: int = 0
    total_goals: int = 0
    total_aerials: int = 0
    total_saves: int = 0
    total_clears: int = 0

    # Baseline expected values
    expected_goals: float = 0.0
    expected_aerial_goals: float = 0.0

    def adjusted_goal_probability(self, baseline_p: float) -> float:
        """Adjust a baseline P(goal) using this player's shot multiplier.

        P(goal | player) = P(goal | rank) × shot_accuracy_multiplier
        Clamped to [0, 1].
        """
        return min(max(baseline_p * self.shot_accuracy_multiplier, 0.0), 1.0)


def build_player_profile(
    player_name: str,
    rank_tier: str,
    hits_df: pd.DataFrame,
    model: RankBaselineModel,
    n_replays: int = 0,
) -> PlayerProfile:
    """Build a player profile from their hit data and a trained baseline model.

    Args:
        player_name: Name of the player to profile.
        rank_tier: Their rank tier (e.g. "gold").
        hits_df: DataFrame of hits from this player's replays.
            Must have columns: ball_speed, distance_to_goal, ball_pos_z,
            is_aerial, is_shot, is_goal, (optionally) is_save, is_clear.
        model: A trained RankBaselineModel.
        n_replays: Number of replays this data comes from.
    """
    # Filter to this player's hits
    if "player" in hits_df.columns:
        player_hits = hits_df[hits_df["player"] == player_name].copy()
    else:
        player_hits = hits_df.copy()

    if player_hits.empty:
        logger.warning("No hits found for player %s", player_name)
        return PlayerProfile(player_name=player_name, rank_tier=rank_tier, n_replays=n_replays)

    # Ensure rank_tier column exists for baseline predictions
    player_hits["rank_tier"] = rank_tier

    # Get baseline predictions
    baseline_proba = model.predict_proba(player_hits)

    profile = PlayerProfile(player_name=player_name, rank_tier=rank_tier, n_replays=n_replays)

    # ── Shot accuracy multiplier ──────────────────────────────────────
    shots = player_hits[player_hits["is_shot"] == True]  # noqa: E712
    profile.total_shots = len(shots)

    if "is_goal" in player_hits.columns:
        profile.total_goals = int(player_hits["is_goal"].sum())

    if profile.total_shots >= MIN_EVENTS and "is_goal" in shots.columns:
        actual_rate = shots["is_goal"].mean()
        shot_indices = shots.index
        expected_rate = baseline_proba[player_hits.index.get_indexer(shot_indices)].mean()
        if expected_rate > 0:
            profile.shot_accuracy_multiplier = actual_rate / expected_rate
        profile.expected_goals = expected_rate * profile.total_shots

    # ── Aerial multiplier ─────────────────────────────────────────────
    aerials = player_hits[player_hits["is_aerial"] == True]  # noqa: E712
    profile.total_aerials = len(aerials)

    if profile.total_aerials >= MIN_EVENTS and "is_goal" in aerials.columns:
        actual_aerial_rate = aerials["is_goal"].mean()
        aerial_indices = aerials.index
        expected_aerial_rate = baseline_proba[
            player_hits.index.get_indexer(aerial_indices)
        ].mean()
        if expected_aerial_rate > 0:
            profile.aerial_multiplier = actual_aerial_rate / expected_aerial_rate
        profile.expected_aerial_goals = expected_aerial_rate * profile.total_aerials

    # ── Save success multiplier ───────────────────────────────────────
    if "is_save" in player_hits.columns:
        saves = player_hits[player_hits["is_save"] == True]  # noqa: E712
        profile.total_saves = len(saves)
        # For saves, "success" means the ball didn't go in.
        # We use a simple ratio vs rank average save count.
        # More sophisticated: compare save% in dangerous situations.
        if profile.total_saves >= MIN_EVENTS and "save_success" in saves.columns:
            profile.save_success_multiplier = saves["save_success"].mean()

    # ── Clear success multiplier ──────────────────────────────────────
    if "is_clear" in player_hits.columns:
        clears = player_hits[player_hits["is_clear"] == True]  # noqa: E712
        profile.total_clears = len(clears)
        if profile.total_clears >= MIN_EVENTS and "clear_success" in clears.columns:
            profile.clear_success_multiplier = clears["clear_success"].mean()

    logger.info(
        "Player profile for %s (%s): shot_mult=%.2f, aerial_mult=%.2f, "
        "shots=%d, goals=%d",
        player_name, rank_tier, profile.shot_accuracy_multiplier,
        profile.aerial_multiplier, profile.total_shots, profile.total_goals,
    )

    return profile
