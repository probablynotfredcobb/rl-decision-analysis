"""Tests for CLI entry point."""

from typer.testing import CliRunner
from src.cli import app

runner = CliRunner()


def test_cli_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "rl-analyze" in result.output or "decision" in result.output.lower()


def test_cli_download_help():
    result = runner.invoke(app, ["download", "--help"])
    assert result.exit_code == 0
    assert "--tier" in result.output


def test_cli_train_help():
    result = runner.invoke(app, ["train", "--help"])
    assert result.exit_code == 0
    assert "hits" in result.output.lower() or "HITS_PATH" in result.output


def test_cli_review_help():
    result = runner.invoke(app, ["review", "--help"])
    assert result.exit_code == 0
    assert "--player" in result.output


def test_cli_pipeline_help():
    result = runner.invoke(app, ["pipeline", "--help"])
    assert result.exit_code == 0
    assert "--rank" in result.output
