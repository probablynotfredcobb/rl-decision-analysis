"""Rank baseline model — predicts P(goal | shot_features, rank).

Trains an XGBoost classifier on hit/shot data labeled with outcomes,
stratified by rank tier.  The model answers: "Given this shot scenario
at this rank, how likely is it to result in a goal?"

Features per hit:
  - ball_speed: ball speed at moment of hit (UU/s)
  - distance_to_goal: distance from ball to nearest goal (UU)
  - ball_pos_z: ball height (aerial indicator)
  - is_aerial: whether the hit is aerial (bool → int)
  - is_shot: whether tagged as a shot attempt
  - rank_tier: ordinal encoding of rank (0=bronze … 5=champion)

Target: is_goal (1 if this hit directly led to a goal, 0 otherwise)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)

RANK_ORDINAL = {
    "bronze": 0,
    "silver": 1,
    "gold": 2,
    "platinum": 3,
    "diamond": 4,
    "champion": 5,
}

FEATURE_COLS = [
    "ball_speed",
    "distance_to_goal",
    "ball_pos_z",
    "is_aerial",
    "is_shot",
    "rank_tier",
]

TARGET_COL = "is_goal"


class RankBaselineModel:
    """XGBoost model predicting P(goal | shot_features, rank)."""

    def __init__(self, calibrate: bool = True):
        self._base = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
        )
        self._calibrate = calibrate
        self._model: XGBClassifier | CalibratedClassifierCV | None = None
        self._metrics: dict = {}

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    @property
    def metrics(self) -> dict:
        return self._metrics

    def train(self, hits_df: pd.DataFrame, test_size: float = 0.2) -> dict:
        """Train the model on labeled hit data.

        The DataFrame must have columns in FEATURE_COLS plus TARGET_COL.
        ``rank_tier`` can be a string (e.g. "gold") or already ordinal-encoded.

        Returns a dict of evaluation metrics on the holdout set.
        """
        df = _prepare_features(hits_df)
        X = df[FEATURE_COLS]
        y = df[TARGET_COL]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y,
        )

        self._base.fit(X_train, y_train)

        if self._calibrate and len(y_test) >= 20:
            self._model = CalibratedClassifierCV(self._base, cv="prefit", method="isotonic")
            self._model.fit(X_test, y_test)
        else:
            self._model = self._base

        # Evaluate on test set
        y_proba = self._model.predict_proba(X_test)[:, 1]
        self._metrics = {
            "auc_roc": roc_auc_score(y_test, y_proba),
            "log_loss": log_loss(y_test, y_proba),
            "brier_score": brier_score_loss(y_test, y_proba),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "goal_rate_train": float(y_train.mean()),
            "goal_rate_test": float(y_test.mean()),
        }

        logger.info("Baseline model trained — AUC: %.3f, Brier: %.4f",
                     self._metrics["auc_roc"], self._metrics["brier_score"])
        return self._metrics

    def predict_proba(self, hits_df: pd.DataFrame) -> np.ndarray:
        """Predict P(goal) for each row. Returns 1-D array of probabilities."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call train() first.")
        df = _prepare_features(hits_df)
        return self._model.predict_proba(df[FEATURE_COLS])[:, 1]

    def predict_proba_single(
        self,
        ball_speed: float,
        distance_to_goal: float,
        ball_pos_z: float,
        is_aerial: bool,
        is_shot: bool,
        rank_tier: str | int,
    ) -> float:
        """Predict P(goal) for a single shot scenario."""
        row = pd.DataFrame([{
            "ball_speed": ball_speed,
            "distance_to_goal": distance_to_goal,
            "ball_pos_z": ball_pos_z,
            "is_aerial": int(is_aerial),
            "is_shot": int(is_shot),
            "rank_tier": RANK_ORDINAL.get(rank_tier, rank_tier) if isinstance(rank_tier, str)
            else rank_tier,
        }])
        return float(self.predict_proba(row)[0])

    def feature_importance(self) -> dict[str, float]:
        """Return feature importance scores from the base XGBoost model."""
        importances = self._base.feature_importances_
        return dict(zip(FEATURE_COLS, importances))

    def save(self, path: str | Path) -> None:
        """Save model to disk."""
        import joblib
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self._model, "base": self._base, "metrics": self._metrics}, path)
        logger.info("Model saved → %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "RankBaselineModel":
        """Load model from disk."""
        import joblib
        data = joblib.load(path)
        obj = cls()
        obj._model = data["model"]
        obj._base = data["base"]
        obj._metrics = data.get("metrics", {})
        return obj


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize feature columns — encode rank strings, cast bools to int."""
    df = df.copy()

    # Encode rank tier if string
    if "rank_tier" in df.columns:
        if df["rank_tier"].dtype == object or pd.api.types.is_string_dtype(df["rank_tier"]):
            df["rank_tier"] = df["rank_tier"].map(RANK_ORDINAL).fillna(0).astype(int)
        else:
            df["rank_tier"] = df["rank_tier"].astype(int)

    # Cast bool columns to int
    for col in ["is_aerial", "is_shot"]:
        if col in df.columns:
            df[col] = df[col].astype(int)

    # Fill any missing target with 0
    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].fillna(0).astype(int)

    return df
