from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from nyc311_wfp.features import load_feature_contract, load_model_config, validate_prediction_frame
from nyc311_wfp.metrics import clip_nonnegative, regression_metrics


def build_preprocessor(categorical_features: list[str], numeric_features: list[str]) -> ColumnTransformer:
    """Prepare categorical and numeric fields with stable production behavior."""

    return ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("numeric", SimpleImputer(strategy="median"), numeric_features),
        ]
    )


def build_lightgbm_pipeline(config: dict) -> Pipeline:
    """Build the final LightGBM pipeline using the frozen tuning parameters."""

    categorical_features = config["categorical_features"]
    numeric_features = config["numeric_features"]
    parameters = dict(config["parameters"])
    parameters.update({"random_state": 42, "n_jobs": -1, "verbosity": -1})
    return Pipeline(
        [
            ("preprocess", build_preprocessor(categorical_features, numeric_features)),
            ("model", LGBMRegressor(**parameters)),
        ]
    )


def train_final_lightgbm(
    data_dir: Path,
    config_path: Path,
    artifact_path: Path,
    report_dir: Path,
    evaluate_holdout: bool = True,
) -> dict:
    """Train the selected model, save the artifact, and write model metadata."""

    config = load_model_config(config_path)
    categorical_features = config["categorical_features"]
    numeric_features = config["numeric_features"]
    features = categorical_features + numeric_features
    target = config["target"]

    train = pd.read_csv(data_dir / "train.csv", parse_dates=["created_hour"])
    validation = pd.read_csv(data_dir / "validation.csv", parse_dates=["created_hour"])
    training_frame = pd.concat([train, validation], ignore_index=True)

    model = build_lightgbm_pipeline(config)
    started = time.perf_counter()
    model.fit(training_frame[features], training_frame[target])
    runtime_seconds = time.perf_counter() - started

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        **config,
        "training_rows": int(len(training_frame)),
        "trained_on": "train + validation",
        "artifact": str(artifact_path),
        "runtime_seconds": float(runtime_seconds),
        "production_note": (
            "This artifact is the selected LightGBM model for batch/API scoring. "
            "Peak-hour underforecasting should be monitored before staffing automation."
        ),
    }

    if evaluate_holdout:
        holdout = pd.read_csv(data_dir / "holdout_untouched.csv", parse_dates=["created_hour"])
        holdout_prediction = clip_nonnegative(model.predict(holdout[features]))
        holdout_metrics = regression_metrics(holdout[target], holdout_prediction)
        metadata["holdout_used"] = True
        metadata["final_holdout_metrics"] = holdout_metrics

        holdout_output = holdout[["created_hour", "borough", target]].copy()
        holdout_output["prediction"] = holdout_prediction
        holdout_output["residual"] = holdout_output[target] - holdout_output["prediction"]
        holdout_output["abs_error"] = holdout_output["residual"].abs()
        holdout_output.to_csv(report_dir / "production_holdout_predictions.csv", index=False)
        pd.DataFrame([{ "model": "LightGBM production artifact", **holdout_metrics }]).to_csv(
            report_dir / "production_holdout_metrics.csv", index=False
        )

    joblib.dump({"model": model, "config": metadata}, artifact_path)
    (report_dir / "production_model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def load_artifact(artifact_path: Path) -> dict:
    """Load the saved model artifact."""

    return joblib.load(artifact_path)


def score_frame(model_bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Score a dataframe and append nonnegative demand predictions."""

    config = model_bundle["config"]
    features = config["categorical_features"] + config["numeric_features"]
    validate_prediction_frame(frame, features)
    output = frame.copy()
    output["predicted_request_count"] = clip_nonnegative(model_bundle["model"].predict(frame[features]))
    return output


def load_features_from_report(feature_report: Path) -> list[str]:
    """Convenience helper for batch scoring scripts."""

    categorical, numeric = load_feature_contract(feature_report)
    return categorical + numeric

