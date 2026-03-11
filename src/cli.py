"""CLI entry point — wires the full pipeline together.

Usage:
    rl-analyze download --tier gold --count 50
    rl-analyze parse data/replays/gold/
    rl-analyze train data/processed/hits.parquet --output models/baseline.joblib
    rl-analyze profile --player "PlayerName" --rank gold --model models/baseline.joblib
    rl-analyze review replay.replay --player "PlayerName" --rank gold
    rl-analyze pipeline replay.replay --player "PlayerName" --rank gold
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import typer

from src.config import DATA_DIR, PROCESSED_DIR, REPLAYS_DIR

app = typer.Typer(
    name="rl-analyze",
    help="Rocket League replay decision analyzer — EV-based coaching.",
    no_args_is_help=True,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)


@app.command()
def download(
    tier: str = typer.Option(..., help="Rank tier: bronze/silver/gold/platinum/diamond/champion"),
    count: int = typer.Option(50, help="Number of replays to download"),
    output_dir: Path = typer.Option(REPLAYS_DIR, help="Directory to save replays"),
):
    """Download replays from ballchasing.com for a rank tier."""
    from src.api.downloader import download_tier

    result = download_tier(tier, count=count, output_dir=output_dir)
    typer.echo(f"Downloaded {len(result)} replays to {output_dir / tier}")


@app.command()
def parse(
    replay_path: Path = typer.Argument(..., help="Path to .replay file or directory of replays"),
    output_dir: Path = typer.Option(PROCESSED_DIR, help="Directory for parsed output"),
    fmt: str = typer.Option("parquet", help="Output format: parquet or csv"),
):
    """Parse replay file(s) and extract hit data."""
    from src.parsing.replay_parser import parse_replay
    from src.parsing.output import save_parsed_replay

    import pandas as pd

    if replay_path.is_dir():
        replays = list(replay_path.glob("*.replay"))
        typer.echo(f"Found {len(replays)} replay files")
    else:
        replays = [replay_path]

    all_hits = []
    for rp in replays:
        typer.echo(f"Parsing {rp.name}...")
        try:
            result = parse_replay(rp)
            save_parsed_replay(result, output_dir, fmt=fmt)
            if "hits" in result:
                all_hits.append(result["hits"])
        except Exception as e:
            typer.echo(f"  Error: {e}", err=True)

    if all_hits:
        combined = pd.concat(all_hits, ignore_index=True)
        combined_path = output_dir / f"all_hits.{fmt}"
        if fmt == "parquet":
            combined.to_parquet(combined_path, index=False)
        else:
            combined.to_csv(combined_path, index=False)
        typer.echo(f"Combined {len(combined)} hits → {combined_path}")


@app.command()
def train(
    hits_path: Path = typer.Argument(..., help="Path to hits parquet/csv file"),
    output: Path = typer.Option("models/baseline.joblib", help="Model output path"),
):
    """Train the rank baseline model on parsed hit data."""
    import pandas as pd
    from src.models.baseline import RankBaselineModel

    if hits_path.suffix == ".parquet":
        df = pd.read_parquet(hits_path)
    else:
        df = pd.read_csv(hits_path)

    typer.echo(f"Training on {len(df)} hits...")
    model = RankBaselineModel()
    metrics = model.train(df)

    typer.echo(f"AUC-ROC:     {metrics['auc_roc']:.4f}")
    typer.echo(f"Brier score: {metrics['brier_score']:.4f}")
    typer.echo(f"Log loss:    {metrics['log_loss']:.4f}")

    model.save(output)
    typer.echo(f"Model saved → {output}")


@app.command()
def profile(
    player: str = typer.Option(..., help="Player name to profile"),
    rank: str = typer.Option(..., help="Player's rank tier"),
    hits_path: Path = typer.Option(..., help="Path to player's hits data"),
    model_path: Path = typer.Option("models/baseline.joblib", help="Trained model path"),
):
    """Build a player skill profile from their replay data."""
    import pandas as pd
    from src.models.baseline import RankBaselineModel
    from src.models.player_profile import build_player_profile

    model = RankBaselineModel.load(model_path)
    df = pd.read_parquet(hits_path) if hits_path.suffix == ".parquet" else pd.read_csv(hits_path)

    prof = build_player_profile(player, rank, df, model)

    typer.echo(f"Player:     {prof.player_name} ({prof.rank_tier})")
    typer.echo(f"Shots:      {prof.total_shots}")
    typer.echo(f"Goals:      {prof.total_goals}")
    typer.echo(f"Shot mult:  {prof.shot_accuracy_multiplier:.2f}x")
    typer.echo(f"Aerial mult:{prof.aerial_multiplier:.2f}x")


@app.command()
def review(
    hits_path: Path = typer.Argument(..., help="Path to hits data (parquet/csv)"),
    player: str = typer.Option(..., help="Player name"),
    rank: str = typer.Option(..., help="Player's rank tier"),
    model_path: Path = typer.Option("models/baseline.joblib", help="Trained model path"),
    top_n: int = typer.Option(10, help="Number of top moments to show"),
    output_dir: Path = typer.Option(None, help="Save review to directory (JSON + text)"),
):
    """Generate a decision review for a player's replay."""
    import pandas as pd
    from src.models.baseline import RankBaselineModel
    from src.models.player_profile import build_player_profile
    from src.analysis.replay_review import generate_review

    model = RankBaselineModel.load(model_path)
    df = pd.read_parquet(hits_path) if hits_path.suffix == ".parquet" else pd.read_csv(hits_path)

    prof = build_player_profile(player, rank, df, model)
    rev = generate_review(df, model, prof, player_name=player, top_n=top_n)

    typer.echo(rev.to_text())

    if output_dir:
        paths = rev.save(output_dir)
        typer.echo(f"\nSaved: {paths['json']}, {paths['text']}")


@app.command()
def pipeline(
    replay_path: Path = typer.Argument(..., help="Path to .replay file"),
    player: str = typer.Option(..., help="Player name to analyze"),
    rank: str = typer.Option(..., help="Player's rank tier"),
    model_path: Path = typer.Option("models/baseline.joblib", help="Trained baseline model"),
    top_n: int = typer.Option(10, help="Number of top moments"),
    output_dir: Path = typer.Option(None, help="Save output to directory"),
    plot: bool = typer.Option(False, help="Generate visualization plots"),
):
    """Full pipeline: parse a replay → profile → review → (optional) visualize."""
    import pandas as pd
    from src.parsing.replay_parser import parse_replay
    from src.models.baseline import RankBaselineModel
    from src.models.player_profile import build_player_profile
    from src.analysis.replay_review import generate_review

    # 1. Parse
    typer.echo(f"Parsing {replay_path.name}...")
    result = parse_replay(replay_path)
    hits_df = result["hits"]
    typer.echo(f"  {len(hits_df)} hits detected")

    # 2. Load model
    model = RankBaselineModel.load(model_path)

    # 3. Profile
    hits_df["rank_tier"] = rank
    prof = build_player_profile(player, rank, hits_df, model)

    # 4. Review
    rev = generate_review(hits_df, model, prof, player_name=player, top_n=top_n)
    typer.echo(rev.to_text())

    # 5. Save
    if output_dir:
        paths = rev.save(output_dir, replay_id=replay_path.stem)
        typer.echo(f"\nSaved: {paths['json']}, {paths['text']}")

    # 6. Visualize
    if plot:
        from src.visualization.plots import plot_review
        fig_path = output_dir or Path(".")
        plot_review(rev, hits_df, output_dir=fig_path)
        typer.echo(f"Plots saved → {fig_path}")


if __name__ == "__main__":
    app()
