"""Tests for EV calculator and replay review."""

import json

import numpy as np
import pandas as pd
import pytest

from src.analysis.ev_calculator import (
    ActionEV,
    DecisionMoment,
    analyze_replay_decisions,
    compute_decision_ev,
)
from src.analysis.replay_review import ReplayReview, generate_review
from src.models.baseline import RankBaselineModel
from src.models.player_profile import PlayerProfile


# ── Fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture
def trained_model():
    """Train a model on synthetic data for EV tests."""
    from src.models.baseline import RANK_ORDINAL
    rng = np.random.RandomState(42)
    n = 300
    rank_tiers = rng.choice(list(RANK_ORDINAL.keys()), n)
    rank_ords = np.array([RANK_ORDINAL[r] for r in rank_tiers])
    ball_speed = rng.uniform(200, 2000, n)
    distance_to_goal = rng.uniform(500, 5000, n)
    ball_pos_z = rng.uniform(20, 800, n)
    is_aerial = (ball_pos_z > 400).astype(int)
    is_shot = rng.binomial(1, 0.7, n)
    logit = -2.0 + 0.3 * rank_ords + 0.001 * ball_speed - 0.0005 * distance_to_goal
    is_goal = rng.binomial(1, 1 / (1 + np.exp(-logit)))

    df = pd.DataFrame({
        "ball_speed": ball_speed, "distance_to_goal": distance_to_goal,
        "ball_pos_z": ball_pos_z, "is_aerial": is_aerial, "is_shot": is_shot,
        "rank_tier": rank_tiers, "is_goal": is_goal,
    })
    model = RankBaselineModel(calibrate=False)
    model.train(df)
    return model


@pytest.fixture
def profile():
    return PlayerProfile(
        player_name="TestPlayer",
        rank_tier="gold",
        shot_accuracy_multiplier=1.2,
        aerial_multiplier=0.8,
    )


@pytest.fixture
def sample_hit():
    return pd.Series({
        "frame": 1000,
        "time": 33.3,
        "player": "TestPlayer",
        "ball_speed": 1200.0,
        "distance_to_goal": 2000.0,
        "ball_pos_z": 100.0,
        "is_aerial": False,
        "is_shot": True,
        "is_save": False,
        "is_clear": False,
    })


@pytest.fixture
def sample_hits_df():
    return pd.DataFrame([
        {"frame": 100, "time": 3.3, "player": "TestPlayer", "ball_speed": 1500,
         "distance_to_goal": 1000, "ball_pos_z": 100, "is_aerial": False,
         "is_shot": True, "is_save": False, "is_clear": False},
        {"frame": 500, "time": 16.7, "player": "TestPlayer", "ball_speed": 800,
         "distance_to_goal": 3000, "ball_pos_z": 50, "is_aerial": False,
         "is_shot": False, "is_save": False, "is_clear": True},
        {"frame": 800, "time": 26.7, "player": "TestPlayer", "ball_speed": 600,
         "distance_to_goal": 4000, "ball_pos_z": 600, "is_aerial": True,
         "is_shot": True, "is_save": False, "is_clear": False},
    ])


# ── compute_decision_ev ─────────────────────────────────────────────────

def test_compute_decision_ev_returns_moment(trained_model, profile, sample_hit):
    moment = compute_decision_ev(sample_hit, trained_model, profile)

    assert isinstance(moment, DecisionMoment)
    assert moment.frame == 1000
    assert moment.player == "TestPlayer"
    assert len(moment.actions) == 4  # shoot, pass, clear, hold


def test_decision_moment_has_best_action(trained_model, profile, sample_hit):
    moment = compute_decision_ev(sample_hit, trained_model, profile)
    best = moment.best_action

    assert isinstance(best, ActionEV)
    assert best.action in ("shoot", "pass", "clear", "hold")
    # Best action should have the highest EV
    for a in moment.actions:
        assert best.ev >= a.ev


def test_ev_values_are_bounded(trained_model, profile, sample_hit):
    moment = compute_decision_ev(sample_hit, trained_model, profile)

    for a in moment.actions:
        assert -1.0 <= a.ev <= 1.0
        assert 0.0 <= a.p_success <= 1.0


def test_ev_delta_nonnegative(trained_model, profile, sample_hit):
    moment = compute_decision_ev(sample_hit, trained_model, profile)
    assert moment.ev_delta >= 0


# ── analyze_replay_decisions ─────────────────────────────────────────────

def test_analyze_replay_decisions(trained_model, profile, sample_hits_df):
    moments = analyze_replay_decisions(sample_hits_df, trained_model, profile)

    assert len(moments) == 3
    # Should be sorted by ev_delta descending
    for i in range(len(moments) - 1):
        assert moments[i].ev_delta >= moments[i + 1].ev_delta


def test_analyze_filters_by_player(trained_model, profile, sample_hits_df):
    df = sample_hits_df.copy()
    df.loc[0, "player"] = "OtherPlayer"

    moments = analyze_replay_decisions(df, trained_model, profile, player_name="TestPlayer")
    assert len(moments) == 2


# ── ReplayReview ─────────────────────────────────────────────────────────

def test_generate_review(trained_model, profile, sample_hits_df):
    review = generate_review(sample_hits_df, trained_model, profile, top_n=5)

    assert isinstance(review, ReplayReview)
    assert review.player_name == "TestPlayer"
    assert review.total_decisions == 3
    assert 0 <= review.decision_quality_pct <= 100


def test_review_to_json(trained_model, profile, sample_hits_df):
    review = generate_review(sample_hits_df, trained_model, profile, top_n=5)
    data = review.to_json()

    assert data["player_name"] == "TestPlayer"
    assert "summary" in data
    assert "moments" in data
    assert len(data["moments"]) <= 5
    # Should be valid JSON
    json.dumps(data)


def test_review_to_text(trained_model, profile, sample_hits_df):
    review = generate_review(sample_hits_df, trained_model, profile, top_n=5)
    text = review.to_text()

    assert "TestPlayer" in text
    assert "gold" in text
    assert "EV" in text
    assert len(text) > 100


def test_review_save(trained_model, profile, sample_hits_df, tmp_path):
    review = generate_review(sample_hits_df, trained_model, profile, top_n=5)
    paths = review.save(tmp_path, replay_id="test-replay")

    assert paths["json"].exists()
    assert paths["text"].exists()

    loaded = json.loads(paths["json"].read_text())
    assert loaded["player_name"] == "TestPlayer"

    text = paths["text"].read_text()
    assert "Replay Review" in text
