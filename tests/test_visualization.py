"""Tests for visualization plots."""

import numpy as np
import pandas as pd
import pytest

from src.analysis.ev_calculator import ActionEV, DecisionMoment
from src.analysis.replay_review import ReplayReview
from src.models.player_profile import PlayerProfile
from src.visualization.plots import (
    plot_action_breakdown,
    plot_decision_quality,
    plot_ev_distribution,
    plot_moments_timeline,
    plot_review,
    plot_shot_map,
)


@pytest.fixture
def sample_profile():
    return PlayerProfile(
        player_name="TestPlayer", rank_tier="gold",
        shot_accuracy_multiplier=1.1, aerial_multiplier=0.9,
        total_shots=20, total_goals=5,
    )


@pytest.fixture
def sample_moments():
    def _make_moment(frame, time, action, best, ev_actual, ev_best):
        actions = [
            ActionEV(action=best, p_success=0.4, p_failure=0.6,
                     value_success=1.0, value_failure=-0.2, ev=ev_best),
            ActionEV(action=action, p_success=0.3, p_failure=0.7,
                     value_success=1.0, value_failure=-0.2, ev=ev_actual),
        ]
        return DecisionMoment(
            frame=frame, time=time, player="TestPlayer",
            ball_speed=1000, distance_to_goal=2000, ball_pos_z=100,
            is_aerial=False, actual_action=action, actual_ev=ev_actual,
            actions=sorted(actions, key=lambda a: -a.ev),
        )

    return [
        _make_moment(100, 3.3, "shoot", "shoot", 0.2, 0.2),   # optimal
        _make_moment(300, 10.0, "shoot", "pass", 0.1, 0.3),    # suboptimal
        _make_moment(500, 16.7, "clear", "shoot", -0.1, 0.25), # suboptimal
        _make_moment(700, 23.3, "hold", "hold", 0.15, 0.15),   # optimal
    ]


@pytest.fixture
def sample_review(sample_profile, sample_moments):
    return ReplayReview(
        player_name="TestPlayer", rank_tier="gold",
        total_decisions=4, optimal_decisions=2,
        total_ev_lost=0.45, top_moments=sample_moments,
        profile=sample_profile,
    )


@pytest.fixture
def sample_hits_df():
    rng = np.random.RandomState(42)
    n = 30
    return pd.DataFrame({
        "ball_speed": rng.uniform(500, 2000, n),
        "distance_to_goal": rng.uniform(500, 5000, n),
        "ball_pos_z": rng.uniform(20, 400, n),
        "is_aerial": rng.choice([True, False], n),
        "is_shot": rng.choice([True, False], n, p=[0.6, 0.4]),
        "is_goal": rng.choice([True, False], n, p=[0.2, 0.8]),
    })


def test_plot_decision_quality(sample_review):
    fig = plot_decision_quality(sample_review)
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_ev_distribution(sample_review):
    fig = plot_ev_distribution(sample_review)
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_action_breakdown(sample_review):
    fig = plot_action_breakdown(sample_review)
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_moments_timeline(sample_review):
    fig = plot_moments_timeline(sample_review)
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_shot_map(sample_hits_df):
    fig = plot_shot_map(sample_hits_df)
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_review_saves_files(sample_review, sample_hits_df, tmp_path):
    paths = plot_review(sample_review, sample_hits_df, output_dir=tmp_path, prefix="test")
    assert len(paths) == 5
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 0


def test_plot_empty_review(sample_profile):
    review = ReplayReview(
        player_name="Empty", rank_tier="gold",
        total_decisions=0, optimal_decisions=0,
        total_ev_lost=0, top_moments=[],
        profile=sample_profile,
    )
    fig = plot_decision_quality(review)
    assert fig is not None

    fig2 = plot_ev_distribution(review)
    assert fig2 is not None

    import matplotlib.pyplot as plt
    plt.close("all")
