"""Tests for baseline model and player profiler."""

import numpy as np
import pandas as pd
import pytest

from src.models.baseline import FEATURE_COLS, RANK_ORDINAL, RankBaselineModel, _prepare_features
from src.models.player_profile import PlayerProfile, build_player_profile


# ── Fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_hits():
    """Generate synthetic hit data with known patterns for training.

    Pattern: higher rank + closer to goal + higher speed → more goals.
    """
    rng = np.random.RandomState(42)
    n = 500

    rank_tiers = rng.choice(list(RANK_ORDINAL.keys()), n)
    rank_ords = np.array([RANK_ORDINAL[r] for r in rank_tiers])

    ball_speed = rng.uniform(200, 2000, n)
    distance_to_goal = rng.uniform(500, 5000, n)
    ball_pos_z = rng.uniform(20, 800, n)
    is_aerial = (ball_pos_z > 400).astype(int)
    is_shot = rng.binomial(1, 0.7, n)

    # Goal probability increases with rank, speed, proximity
    logit = (
        -2.0
        + 0.3 * rank_ords
        + 0.001 * ball_speed
        - 0.0005 * distance_to_goal
        + 0.5 * is_shot
    )
    p_goal = 1 / (1 + np.exp(-logit))
    is_goal = rng.binomial(1, p_goal)

    return pd.DataFrame({
        "ball_speed": ball_speed,
        "distance_to_goal": distance_to_goal,
        "ball_pos_z": ball_pos_z,
        "is_aerial": is_aerial,
        "is_shot": is_shot,
        "rank_tier": rank_tiers,
        "is_goal": is_goal,
    })


@pytest.fixture
def trained_model(synthetic_hits):
    model = RankBaselineModel(calibrate=False)
    model.train(synthetic_hits)
    return model


# ── _prepare_features ────────────────────────────────────────────────────

def test_prepare_features_encodes_rank():
    df = pd.DataFrame({"rank_tier": ["gold", "diamond"], "is_aerial": [True, False],
                        "is_shot": [True, True]})
    result = _prepare_features(df)
    assert result["rank_tier"].tolist() == [2, 4]
    assert result["is_aerial"].tolist() == [1, 0]


# ── RankBaselineModel ────────────────────────────────────────────────────

def test_model_train_returns_metrics(synthetic_hits):
    model = RankBaselineModel(calibrate=False)
    metrics = model.train(synthetic_hits)

    assert "auc_roc" in metrics
    assert "brier_score" in metrics
    assert metrics["auc_roc"] > 0.5  # better than random
    assert model.is_fitted


def test_model_predict_proba(trained_model, synthetic_hits):
    proba = trained_model.predict_proba(synthetic_hits.head(10))
    assert len(proba) == 10
    assert all(0 <= p <= 1 for p in proba)


def test_model_predict_single(trained_model):
    p = trained_model.predict_proba_single(
        ball_speed=1500, distance_to_goal=1000, ball_pos_z=100,
        is_aerial=False, is_shot=True, rank_tier="diamond",
    )
    assert 0 <= p <= 1


def test_model_higher_rank_higher_probability(trained_model):
    """Higher rank should generally predict higher goal probability."""
    p_bronze = trained_model.predict_proba_single(
        ball_speed=1000, distance_to_goal=2000, ball_pos_z=100,
        is_aerial=False, is_shot=True, rank_tier="bronze",
    )
    p_champion = trained_model.predict_proba_single(
        ball_speed=1000, distance_to_goal=2000, ball_pos_z=100,
        is_aerial=False, is_shot=True, rank_tier="champion",
    )
    assert p_champion > p_bronze


def test_model_closer_shot_higher_probability(trained_model):
    """Closer to goal should predict higher probability."""
    p_far = trained_model.predict_proba_single(
        ball_speed=1000, distance_to_goal=4500, ball_pos_z=100,
        is_aerial=False, is_shot=True, rank_tier="gold",
    )
    p_close = trained_model.predict_proba_single(
        ball_speed=1000, distance_to_goal=500, ball_pos_z=100,
        is_aerial=False, is_shot=True, rank_tier="gold",
    )
    assert p_close > p_far


def test_model_feature_importance(trained_model):
    imp = trained_model.feature_importance()
    assert set(imp.keys()) == set(FEATURE_COLS)
    assert all(v >= 0 for v in imp.values())


def test_model_save_load(trained_model, tmp_path):
    path = tmp_path / "model.joblib"
    trained_model.save(path)
    loaded = RankBaselineModel.load(path)
    assert loaded.is_fitted

    p_orig = trained_model.predict_proba_single(
        ball_speed=1000, distance_to_goal=2000, ball_pos_z=100,
        is_aerial=False, is_shot=True, rank_tier="gold",
    )
    p_loaded = loaded.predict_proba_single(
        ball_speed=1000, distance_to_goal=2000, ball_pos_z=100,
        is_aerial=False, is_shot=True, rank_tier="gold",
    )
    assert abs(p_orig - p_loaded) < 1e-6


def test_model_not_fitted_raises():
    model = RankBaselineModel()
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict_proba(pd.DataFrame({"ball_speed": [100]}))


# ── PlayerProfile ────────────────────────────────────────────────────────

def test_build_player_profile(trained_model):
    rng = np.random.RandomState(99)
    n = 50
    hits = pd.DataFrame({
        "player": ["TestPlayer"] * n,
        "ball_speed": rng.uniform(500, 2000, n),
        "distance_to_goal": rng.uniform(500, 3000, n),
        "ball_pos_z": rng.uniform(20, 200, n),
        "is_aerial": [False] * n,
        "is_shot": [True] * n,
        "is_goal": rng.binomial(1, 0.3, n),  # 30% conversion
    })

    profile = build_player_profile("TestPlayer", "gold", hits, trained_model, n_replays=5)

    assert profile.player_name == "TestPlayer"
    assert profile.rank_tier == "gold"
    assert profile.total_shots == n
    assert profile.shot_accuracy_multiplier > 0


def test_player_profile_adjusted_probability():
    profile = PlayerProfile(
        player_name="Test", rank_tier="gold", shot_accuracy_multiplier=1.5
    )
    # 20% baseline → 30% adjusted
    assert abs(profile.adjusted_goal_probability(0.2) - 0.3) < 1e-6
    # Clamped to max 1.0
    assert profile.adjusted_goal_probability(0.8) == 1.0


def test_build_profile_empty_hits(trained_model):
    empty = pd.DataFrame(columns=["player", "ball_speed", "distance_to_goal",
                                    "ball_pos_z", "is_aerial", "is_shot", "is_goal"])
    profile = build_player_profile("Nobody", "gold", empty, trained_model)
    assert profile.total_shots == 0
    assert profile.shot_accuracy_multiplier == 1.0
