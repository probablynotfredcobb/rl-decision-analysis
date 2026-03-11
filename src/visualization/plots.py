"""Visualization — shot maps, EV distributions, decision quality charts.

All plots use matplotlib with a dark theme suitable for gaming dashboards.
Each function returns the Figure so callers can display or save as needed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.replay_review import ReplayReview

# Dark theme for gaming aesthetic
DARK_STYLE = {
    "figure.facecolor": "#1a1a2e",
    "axes.facecolor": "#16213e",
    "axes.edgecolor": "#e0e0e0",
    "axes.labelcolor": "#e0e0e0",
    "text.color": "#e0e0e0",
    "xtick.color": "#e0e0e0",
    "ytick.color": "#e0e0e0",
    "grid.color": "#2a2a4a",
    "grid.alpha": 0.5,
}

COLORS = {
    "shoot": "#ff6b6b",
    "pass": "#4ecdc4",
    "clear": "#45b7d1",
    "hold": "#96ceb4",
    "optimal": "#2ecc71",
    "suboptimal": "#e74c3c",
    "neutral": "#95a5a6",
}


def plot_review(
    review: ReplayReview,
    hits_df: pd.DataFrame,
    output_dir: Path | str = ".",
    prefix: str = "review",
) -> list[Path]:
    """Generate all review plots and save to output_dir.

    Returns list of saved file paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    with plt.rc_context(DARK_STYLE):
        # 1. Decision quality pie
        fig = plot_decision_quality(review)
        path = output_dir / f"{prefix}_decision_quality.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)

        # 2. EV distribution
        fig = plot_ev_distribution(review)
        path = output_dir / f"{prefix}_ev_distribution.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)

        # 3. Action breakdown
        fig = plot_action_breakdown(review)
        path = output_dir / f"{prefix}_action_breakdown.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)

        # 4. Top moments timeline
        fig = plot_moments_timeline(review)
        path = output_dir / f"{prefix}_timeline.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)

        # 5. Shot map (distance vs speed)
        if not hits_df.empty:
            fig = plot_shot_map(hits_df)
            path = output_dir / f"{prefix}_shot_map.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            saved.append(path)

    return saved


def plot_decision_quality(review: ReplayReview) -> plt.Figure:
    """Pie chart of optimal vs suboptimal decisions."""
    fig, ax = plt.subplots(figsize=(6, 6))

    optimal = review.optimal_decisions
    suboptimal = review.total_decisions - optimal

    if review.total_decisions == 0:
        ax.text(0.5, 0.5, "No decisions", ha="center", va="center", fontsize=16)
        return fig

    sizes = [optimal, suboptimal]
    labels = [f"Optimal\n({optimal})", f"Improvable\n({suboptimal})"]
    colors = [COLORS["optimal"], COLORS["suboptimal"]]
    explode = (0.05, 0.05)

    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, explode=explode,
        autopct="%1.0f%%", startangle=90, textprops={"fontsize": 12},
    )
    for t in autotexts:
        t.set_fontsize(14)
        t.set_fontweight("bold")

    ax.set_title(f"Decision Quality — {review.player_name}", fontsize=14, fontweight="bold")
    return fig


def plot_ev_distribution(review: ReplayReview) -> plt.Figure:
    """Histogram of EV deltas across all moments."""
    fig, ax = plt.subplots(figsize=(8, 5))

    if not review.top_moments:
        ax.text(0.5, 0.5, "No moments", ha="center", va="center", fontsize=16,
                transform=ax.transAxes)
        return fig

    deltas = [m.ev_delta for m in review.top_moments]

    ax.hist(deltas, bins=max(5, len(deltas) // 2), color=COLORS["suboptimal"],
            edgecolor="#1a1a2e", alpha=0.85)
    ax.axvline(0, color=COLORS["optimal"], linestyle="--", linewidth=2, label="Optimal (0)")
    ax.set_xlabel("EV Lost per Decision", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Distribution of EV Lost", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    return fig


def plot_action_breakdown(review: ReplayReview) -> plt.Figure:
    """Stacked bar: what player did vs what was optimal."""
    fig, ax = plt.subplots(figsize=(8, 5))

    if not review.top_moments:
        ax.text(0.5, 0.5, "No moments", ha="center", va="center", fontsize=16,
                transform=ax.transAxes)
        return fig

    actions = ["shoot", "pass", "clear", "hold"]
    actual_counts = {a: 0 for a in actions}
    best_counts = {a: 0 for a in actions}

    for m in review.top_moments:
        if m.actual_action in actual_counts:
            actual_counts[m.actual_action] += 1
        if m.best_action.action in best_counts:
            best_counts[m.best_action.action] += 1

    x = np.arange(len(actions))
    width = 0.35

    bars1 = ax.bar(x - width / 2, [actual_counts[a] for a in actions], width,
                   label="What you did", color=COLORS["suboptimal"], alpha=0.85)
    bars2 = ax.bar(x + width / 2, [best_counts[a] for a in actions], width,
                   label="Optimal play", color=COLORS["optimal"], alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([a.capitalize() for a in actions], fontsize=11)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Action Choices vs Optimal", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    return fig


def plot_moments_timeline(review: ReplayReview) -> plt.Figure:
    """Timeline of decision moments colored by EV delta."""
    fig, ax = plt.subplots(figsize=(10, 4))

    if not review.top_moments:
        ax.text(0.5, 0.5, "No moments", ha="center", va="center", fontsize=16,
                transform=ax.transAxes)
        return fig

    moments = sorted(review.top_moments, key=lambda m: m.time)
    times = [m.time for m in moments]
    deltas = [m.ev_delta for m in moments]
    colors = [COLORS["optimal"] if m.was_optimal else COLORS["suboptimal"] for m in moments]

    ax.scatter(times, deltas, c=colors, s=80, zorder=3, edgecolors="#1a1a2e", linewidth=0.5)
    ax.axhline(0, color=COLORS["neutral"], linestyle="--", alpha=0.5)

    # Annotate biggest mistakes
    for m in moments[:3]:
        if m.ev_delta > 0:
            ax.annotate(
                f"{m.actual_action}→{m.best_action.action}",
                (m.time, m.ev_delta),
                textcoords="offset points", xytext=(5, 10),
                fontsize=8, color="#e0e0e0", alpha=0.8,
            )

    ax.set_xlabel("Game Time (s)", fontsize=12)
    ax.set_ylabel("EV Lost", fontsize=12)
    ax.set_title("Decision Timeline", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    return fig


def plot_shot_map(hits_df: pd.DataFrame) -> plt.Figure:
    """Scatter plot of shots: distance to goal vs ball speed, colored by outcome."""
    fig, ax = plt.subplots(figsize=(8, 6))

    shots = hits_df[hits_df.get("is_shot", pd.Series(dtype=bool)) == True]  # noqa: E712
    if shots.empty:
        shots = hits_df  # Fall back to all hits

    if "is_goal" in shots.columns:
        goals = shots[shots["is_goal"] == True]  # noqa: E712
        misses = shots[shots["is_goal"] != True]  # noqa: E712

        if not misses.empty:
            ax.scatter(misses["distance_to_goal"], misses["ball_speed"],
                       c=COLORS["neutral"], alpha=0.4, s=30, label="Miss", zorder=2)
        if not goals.empty:
            ax.scatter(goals["distance_to_goal"], goals["ball_speed"],
                       c=COLORS["shoot"], alpha=0.8, s=60, label="Goal",
                       edgecolors="#1a1a2e", linewidth=0.5, zorder=3)
    else:
        ax.scatter(shots["distance_to_goal"], shots["ball_speed"],
                   c=COLORS["neutral"], alpha=0.5, s=40)

    ax.set_xlabel("Distance to Goal (UU)", fontsize=12)
    ax.set_ylabel("Ball Speed (UU/s)", fontsize=12)
    ax.set_title("Shot Map", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    return fig
