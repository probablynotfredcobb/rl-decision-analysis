"""Replay review output — generates structured feedback for a single replay.

Identifies the 5-10 most impactful decision moments and produces:
  1. Structured JSON with all decision data
  2. Human-readable text report with plain English advice
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.analysis.ev_calculator import DecisionMoment, analyze_replay_decisions
from src.models.baseline import RankBaselineModel
from src.models.player_profile import PlayerProfile

logger = logging.getLogger(__name__)

DEFAULT_TOP_N = 10


def generate_review(
    hits_df: pd.DataFrame,
    model: RankBaselineModel,
    profile: PlayerProfile,
    player_name: str | None = None,
    top_n: int = DEFAULT_TOP_N,
) -> ReplayReview:
    """Generate a complete replay review for a player.

    Returns a ReplayReview with the top_n most impactful moments.
    """
    moments = analyze_replay_decisions(hits_df, model, profile, player_name)

    # Take top N by EV delta
    top_moments = moments[:top_n]

    # Compute summary stats
    total_ev_lost = sum(m.ev_delta for m in moments)
    optimal_count = sum(1 for m in moments if m.was_optimal)

    return ReplayReview(
        player_name=profile.player_name,
        rank_tier=profile.rank_tier,
        total_decisions=len(moments),
        optimal_decisions=optimal_count,
        total_ev_lost=total_ev_lost,
        top_moments=top_moments,
        profile=profile,
    )


class ReplayReview:
    """Complete review of a single replay for one player."""

    def __init__(
        self,
        player_name: str,
        rank_tier: str,
        total_decisions: int,
        optimal_decisions: int,
        total_ev_lost: float,
        top_moments: list[DecisionMoment],
        profile: PlayerProfile,
    ):
        self.player_name = player_name
        self.rank_tier = rank_tier
        self.total_decisions = total_decisions
        self.optimal_decisions = optimal_decisions
        self.total_ev_lost = total_ev_lost
        self.top_moments = top_moments
        self.profile = profile

    @property
    def decision_quality_pct(self) -> float:
        """Percentage of decisions that were optimal."""
        if self.total_decisions == 0:
            return 0.0
        return (self.optimal_decisions / self.total_decisions) * 100

    def to_json(self) -> dict:
        """Serialize to a JSON-compatible dict."""
        return {
            "player_name": self.player_name,
            "rank_tier": self.rank_tier,
            "summary": {
                "total_decisions": self.total_decisions,
                "optimal_decisions": self.optimal_decisions,
                "decision_quality_pct": round(self.decision_quality_pct, 1),
                "total_ev_lost": round(self.total_ev_lost, 3),
            },
            "profile": {
                "shot_accuracy_multiplier": round(self.profile.shot_accuracy_multiplier, 2),
                "aerial_multiplier": round(self.profile.aerial_multiplier, 2),
                "total_shots": self.profile.total_shots,
                "total_goals": self.profile.total_goals,
            },
            "moments": [_moment_to_dict(m) for m in self.top_moments],
        }

    def to_text(self) -> str:
        """Generate a human-readable text report."""
        lines: list[str] = []
        lines.append(f"═══ Replay Review: {self.player_name} ({self.rank_tier}) ═══")
        lines.append("")
        lines.append(f"Decisions analyzed: {self.total_decisions}")
        lines.append(f"Optimal decisions:  {self.optimal_decisions}/{self.total_decisions} "
                      f"({self.decision_quality_pct:.0f}%)")
        lines.append(f"Total EV lost:      {self.total_ev_lost:+.3f}")
        lines.append("")
        lines.append(f"Shot accuracy vs rank: {self.profile.shot_accuracy_multiplier:.2f}x")
        lines.append(f"Aerial skill vs rank:  {self.profile.aerial_multiplier:.2f}x")
        lines.append("")

        if not self.top_moments:
            lines.append("No significant decision moments found.")
            return "\n".join(lines)

        lines.append(f"─── Top {len(self.top_moments)} Most Impactful Moments ───")
        lines.append("")

        for i, moment in enumerate(self.top_moments, 1):
            lines.append(f"  {i}. [{_format_time(moment.time)}] {_describe_moment(moment)}")
            lines.append(f"     You chose: {moment.actual_action} "
                          f"(EV = {moment.actual_ev:+.3f})")
            lines.append(f"     Best play: {moment.best_action.action} "
                          f"(EV = {moment.best_action.ev:+.3f})")
            lines.append(f"     EV lost:   {moment.ev_delta:+.3f}")
            lines.append(f"     → {_advice(moment)}")
            lines.append("")

        return "\n".join(lines)

    def save(self, output_dir: str | Path, replay_id: str = "replay") -> dict[str, Path]:
        """Save review as JSON and text files. Returns {format: path}."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        json_path = output_dir / f"{replay_id}_review.json"
        json_path.write_text(json.dumps(self.to_json(), indent=2))

        text_path = output_dir / f"{replay_id}_review.txt"
        text_path.write_text(self.to_text())

        logger.info("Review saved → %s, %s", json_path, text_path)
        return {"json": json_path, "text": text_path}


# ── Helpers ───────────────────────────────────────────────────────────────

def _moment_to_dict(m: DecisionMoment) -> dict:
    return {
        "frame": m.frame,
        "time": round(m.time, 2),
        "player": m.player,
        "ball_speed": round(m.ball_speed, 1),
        "distance_to_goal": round(m.distance_to_goal, 1),
        "is_aerial": m.is_aerial,
        "actual_action": m.actual_action,
        "actual_ev": round(m.actual_ev, 3),
        "best_action": m.best_action.action,
        "best_ev": round(m.best_action.ev, 3),
        "ev_delta": round(m.ev_delta, 3),
        "actions": [
            {"action": a.action, "ev": round(a.ev, 3), "p_success": round(a.p_success, 3)}
            for a in m.actions
        ],
    }


def _format_time(seconds: float) -> str:
    mins = int(seconds) // 60
    secs = int(seconds) % 60
    return f"{mins}:{secs:02d}"


def _describe_moment(m: DecisionMoment) -> str:
    parts = []
    if m.is_aerial:
        parts.append("Aerial")
    parts.append(f"touch at {m.distance_to_goal:.0f}UU from goal")
    parts.append(f"(ball speed: {m.ball_speed:.0f})")
    return " ".join(parts)


def _advice(m: DecisionMoment) -> str:
    """Generate plain English advice for a decision moment."""
    if m.was_optimal:
        return "Good decision! This was the best play available."

    best = m.best_action
    actual = m.actual_action

    if best.action == "shoot" and actual != "shoot":
        return (f"You had a {best.p_success:.0%} chance of scoring here. "
                f"Take the shot — it's worth the risk at your skill level.")

    if best.action == "clear" and actual == "shoot":
        return (f"Low-percentage shot ({m.actions[0].p_success:.0%} if shooting). "
                f"Clearing would have been safer with {best.p_success:.0%} success rate.")

    if best.action == "pass" and actual == "shoot":
        return (f"Shot probability was only {m.actions[0].p_success:.0%}. "
                f"Passing to create a better opportunity had higher EV.")

    if best.action == "hold" and actual == "shoot":
        return (f"No need to force it. Maintaining possession (EV={best.ev:+.3f}) "
                f"beats a {m.actions[0].p_success:.0%} shot attempt.")

    if best.action == "shoot" and actual == "clear":
        return (f"You cleared when you had a {best.p_success:.0%} shot. "
                f"Trust your mechanics — the shot was worth taking.")

    return (f"Consider {best.action} instead of {actual} — "
            f"EV difference of {m.ev_delta:+.3f}.")
