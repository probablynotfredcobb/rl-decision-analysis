"""Decision EV calculator — computes expected value of actions at each decision moment.

For each hit/decision moment, evaluates the EV of possible actions:
  - Shoot: attempt a shot on goal
  - Pass/center: pass to a teammate
  - Clear: clear the ball to safety
  - Hold possession: maintain control / dribble

EV(action) = P(success | player) × value(success) + P(failure | player) × value(failure)

The player's success probabilities come from the baseline model adjusted
by their personal skill multipliers (PlayerProfile).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import VALUES
from src.models.baseline import RankBaselineModel
from src.models.player_profile import PlayerProfile

logger = logging.getLogger(__name__)


@dataclass
class ActionEV:
    """Expected value breakdown for a single action."""

    action: str
    p_success: float
    p_failure: float
    value_success: float
    value_failure: float
    ev: float

    @property
    def description(self) -> str:
        return f"{self.action}: EV={self.ev:+.3f} (P(success)={self.p_success:.1%})"


@dataclass
class DecisionMoment:
    """A single decision point with all action EVs computed."""

    frame: int
    time: float
    player: str
    ball_speed: float
    distance_to_goal: float
    ball_pos_z: float
    is_aerial: bool

    # What the player actually did
    actual_action: str
    actual_ev: float

    # All possible actions ranked by EV
    actions: list[ActionEV]

    @property
    def best_action(self) -> ActionEV:
        return max(self.actions, key=lambda a: a.ev)

    @property
    def ev_delta(self) -> float:
        """EV lost by choosing actual action vs best action."""
        return self.best_action.ev - self.actual_ev

    @property
    def was_optimal(self) -> bool:
        return self.actual_action == self.best_action.action


def compute_decision_ev(
    hit: pd.Series,
    model: RankBaselineModel,
    profile: PlayerProfile,
) -> DecisionMoment:
    """Compute EV of all actions for a single decision moment.

    Args:
        hit: A row from the hits DataFrame with columns:
            frame, time, player, ball_speed, distance_to_goal, ball_pos_z,
            is_aerial, is_shot, is_save, is_clear
        model: Trained rank baseline model.
        profile: Player's skill profile.
    """
    # ── Base probabilities from the model ─────────────────────────────
    baseline_p_goal = model.predict_proba_single(
        ball_speed=hit["ball_speed"],
        distance_to_goal=hit["distance_to_goal"],
        ball_pos_z=hit["ball_pos_z"],
        is_aerial=hit.get("is_aerial", False),
        is_shot=True,  # hypothetical: if they shoot
        rank_tier=profile.rank_tier,
    )

    # Adjust for player skill
    p_goal_player = profile.adjusted_goal_probability(baseline_p_goal)

    # ── Compute EV for each action ────────────────────────────────────

    actions: list[ActionEV] = []

    # 1. Shoot
    shoot_ev = ActionEV(
        action="shoot",
        p_success=p_goal_player,
        p_failure=1 - p_goal_player,
        value_success=VALUES["goal"],
        value_failure=VALUES["lose_possession"],
        ev=p_goal_player * VALUES["goal"] + (1 - p_goal_player) * VALUES["lose_possession"],
    )
    actions.append(shoot_ev)

    # 2. Pass / center
    # Passing success depends less on shot accuracy — use a rank-based estimate.
    # A good pass retains possession; a bad pass loses it.
    p_pass_success = _estimate_pass_success(hit, profile)
    pass_ev = ActionEV(
        action="pass",
        p_success=p_pass_success,
        p_failure=1 - p_pass_success,
        value_success=VALUES["retain_possession"],
        value_failure=VALUES["lose_possession"],
        ev=p_pass_success * VALUES["retain_possession"]
        + (1 - p_pass_success) * VALUES["lose_possession"],
    )
    actions.append(pass_ev)

    # 3. Clear
    # Clearing is more likely to succeed from defensive positions.
    p_clear_success = _estimate_clear_success(hit, profile)
    clear_ev = ActionEV(
        action="clear",
        p_success=p_clear_success,
        p_failure=1 - p_clear_success,
        value_success=VALUES["retain_possession"],
        value_failure=VALUES["concede"],
        ev=p_clear_success * VALUES["retain_possession"]
        + (1 - p_clear_success) * VALUES["concede"],
    )
    actions.append(clear_ev)

    # 4. Hold possession / dribble
    # Holding is low-risk low-reward — high success but no goal.
    p_hold_success = _estimate_hold_success(hit, profile)
    hold_ev = ActionEV(
        action="hold",
        p_success=p_hold_success,
        p_failure=1 - p_hold_success,
        value_success=VALUES["retain_possession"],
        value_failure=VALUES["lose_possession"],
        ev=p_hold_success * VALUES["retain_possession"]
        + (1 - p_hold_success) * VALUES["lose_possession"],
    )
    actions.append(hold_ev)

    # ── Determine what the player actually did ────────────────────────
    actual_action = _infer_actual_action(hit)
    actual_action_ev = next((a for a in actions if a.action == actual_action), actions[0])

    return DecisionMoment(
        frame=int(hit["frame"]),
        time=float(hit["time"]),
        player=str(hit["player"]),
        ball_speed=float(hit["ball_speed"]),
        distance_to_goal=float(hit["distance_to_goal"]),
        ball_pos_z=float(hit["ball_pos_z"]),
        is_aerial=bool(hit.get("is_aerial", False)),
        actual_action=actual_action,
        actual_ev=actual_action_ev.ev,
        actions=sorted(actions, key=lambda a: -a.ev),
    )


def analyze_replay_decisions(
    hits_df: pd.DataFrame,
    model: RankBaselineModel,
    profile: PlayerProfile,
    player_name: str | None = None,
) -> list[DecisionMoment]:
    """Compute decision EVs for all hits in a replay.

    If player_name is given, only analyze that player's hits.
    Returns list of DecisionMoments sorted by EV delta (biggest mistakes first).
    """
    df = hits_df.copy()
    if player_name and "player" in df.columns:
        df = df[df["player"] == player_name]

    moments: list[DecisionMoment] = []
    for _, hit in df.iterrows():
        moment = compute_decision_ev(hit, model, profile)
        moments.append(moment)

    # Sort by biggest EV delta (most impactful mistakes first)
    moments.sort(key=lambda m: -m.ev_delta)
    return moments


# ── Heuristic probability estimators ──────────────────────────────────────

def _estimate_pass_success(hit: pd.Series, profile: PlayerProfile) -> float:
    """Estimate probability of a successful pass.

    Higher from midfield, lower under pressure (near goals), lower for aerials.
    """
    base = 0.55  # baseline pass success
    dist = hit.get("distance_to_goal", 3000)

    # Midfield passes are easier
    if dist > 3000:
        base += 0.1
    elif dist < 1500:
        base -= 0.15

    # Aerials are harder to pass from
    if hit.get("is_aerial", False):
        base -= 0.2

    return np.clip(base, 0.1, 0.9)


def _estimate_clear_success(hit: pd.Series, profile: PlayerProfile) -> float:
    """Estimate probability of a successful clear."""
    base = 0.6
    dist = hit.get("distance_to_goal", 3000)

    # Closer to own goal = more urgent but also more practiced
    if dist < 1500:
        base += 0.1
    # High ball speed makes clearing harder
    speed = hit.get("ball_speed", 500)
    if speed > 1500:
        base -= 0.15

    base *= profile.clear_success_multiplier

    return np.clip(base, 0.1, 0.95)


def _estimate_hold_success(hit: pd.Series, profile: PlayerProfile) -> float:
    """Estimate probability of maintaining possession."""
    base = 0.5
    # Holding is easier at low speeds, harder when ball is fast
    speed = hit.get("ball_speed", 500)
    if speed < 500:
        base += 0.2
    elif speed > 1200:
        base -= 0.2

    # Harder to hold aerials
    if hit.get("is_aerial", False):
        base -= 0.25

    return np.clip(base, 0.1, 0.85)


def _infer_actual_action(hit: pd.Series) -> str:
    """Infer what action the player took from event tags."""
    if hit.get("is_shot", False):
        return "shoot"
    if hit.get("is_save", False) or hit.get("is_clear", False):
        return "clear"
    # Default: if they hit it but it wasn't a shot/save/clear, likely a pass or hold
    if hit.get("ball_speed", 0) > 800:
        return "pass"
    return "hold"
