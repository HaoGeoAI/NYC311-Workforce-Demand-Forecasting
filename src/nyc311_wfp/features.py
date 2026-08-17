from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_feature_contract(feature_report: Path) -> tuple[list[str], list[str]]:
    """Load the frozen feature list promoted from notebook 03."""

    features = pd.read_csv(feature_report)
    categorical = features.loc[features["role"].eq("categorical"), "feature"].tolist()
    numeric = features.loc[features["role"].eq("numeric"), "feature"].tolist()
    return categorical, numeric


def load_model_config(config_path: Path) -> dict:
    """Load the selected LightGBM tuning configuration."""

    return json.loads(config_path.read_text(encoding="utf-8"))


def validate_prediction_frame(df: pd.DataFrame, required_features: list[str]) -> None:
    """Fail fast when batch scoring or API input does not match the training contract."""

    missing = [feature for feature in required_features if feature not in df.columns]
    if missing:
        raise ValueError(f"Missing required model features: {missing}")

