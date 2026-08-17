import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2": float(r2_score(actual, predicted)),
        "wape": float(np.abs(actual - predicted).sum() / np.abs(actual).sum()),
    }


def build_preprocessor(categorical_features: list[str], numeric_features: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("numeric", SimpleImputer(strategy="median"), numeric_features),
        ]
    )


def model_candidates(categorical_features: list[str], numeric_features: list[str]) -> dict[str, Pipeline]:
    preprocessor = build_preprocessor(categorical_features, numeric_features)
    return {
        "HistGradientBoosting": Pipeline(
            [
                ("preprocess", preprocessor),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=250,
                        learning_rate=0.08,
                        l2_regularization=0.1,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "LightGBM": Pipeline(
            [
                ("preprocess", build_preprocessor(categorical_features, numeric_features)),
                (
                    "model",
                    LGBMRegressor(
                        n_estimators=500,
                        learning_rate=0.05,
                        num_leaves=63,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        random_state=42,
                        n_jobs=-1,
                        verbosity=-1,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("preprocess", build_preprocessor(categorical_features, numeric_features)),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=450,
                        max_depth=6,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        objective="reg:squarederror",
                        tree_method="hist",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def train_best_model(
    data_dir: Path,
    feature_report: Path,
    report_dir: Path,
    artifact_path: Path,
) -> pd.DataFrame:
    train = pd.read_csv(data_dir / "train.csv", parse_dates=["created_hour"])
    validation = pd.read_csv(data_dir / "validation.csv", parse_dates=["created_hour"])
    features_report = pd.read_csv(feature_report)

    categorical_features = features_report.loc[
        features_report["role"].eq("categorical"), "feature"
    ].tolist()
    numeric_features = features_report.loc[features_report["role"].eq("numeric"), "feature"].tolist()
    features = categorical_features + numeric_features
    target = "request_count"

    X_train = train[features]
    y_train = train[target]
    X_validation = validation[features]
    y_validation = validation[target]

    report_dir.mkdir(parents=True, exist_ok=True)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    predictions = {}
    trained_models = {}
    for name, model in model_candidates(categorical_features, numeric_features).items():
        started = time.perf_counter()
        model.fit(X_train, y_train)
        prediction = model.predict(X_validation)
        metrics = regression_metrics(y_validation, prediction)
        metrics.update({"model": name, "runtime_seconds": time.perf_counter() - started})
        rows.append(metrics)
        predictions[name] = prediction
        trained_models[name] = model

    metrics_table = pd.DataFrame(rows).sort_values("mae")
    metrics_table = metrics_table[["model", "mae", "rmse", "r2", "wape", "runtime_seconds"]]
    metrics_table.to_csv(report_dir / "tree_validation_metrics.csv", index=False)

    best_name = metrics_table.iloc[0]["model"]
    config = {
        "selected_model": best_name,
        "metric": "validation MAE",
        "mae": float(metrics_table.iloc[0]["mae"]),
        "wape": float(metrics_table.iloc[0]["wape"]),
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "target": target,
        "scope": "NYC311 hourly borough demand",
        "holdout_used": False,
    }
    (report_dir / "selected_tree_model.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    best_model = trained_models[best_name]
    joblib.dump({"model": best_model, "config": config}, artifact_path)

    try:
        feature_names = best_model.named_steps["preprocess"].get_feature_names_out()
        estimator = best_model.named_steps["model"]
        if hasattr(estimator, "feature_importances_"):
            importance = pd.DataFrame(
                {"feature": feature_names, "importance": estimator.feature_importances_}
            ).sort_values("importance", ascending=False)
            importance.to_csv(report_dir / "tree_feature_importance.csv", index=False)
    except Exception as exc:
        print(f"Feature importance unavailable: {exc}")

    validation_output = validation[["created_hour", "borough", "request_count"]].copy()
    validation_output["prediction"] = np.clip(predictions[best_name], 0, None)
    validation_output["residual"] = validation_output["request_count"] - validation_output["prediction"]
    validation_output["abs_error"] = validation_output["residual"].abs()
    validation_output.sort_values("abs_error", ascending=False).head(100).to_csv(
        report_dir / "tree_worst_validation_hours.csv", index=False
    )

    print(metrics_table)
    print(f"Saved best model artifact: {artifact_path}")
    print(json.dumps(config, indent=2))
    return metrics_table


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and save the best NYC311 WFP demand model.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "processed" / "nyc311_model")
    parser.add_argument(
        "--feature-report",
        type=Path,
        default=PROJECT_ROOT / "reports" / "nyc311" / "features" / "core_model_features.csv",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "nyc311" / "models",
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "nyc311_wfp_demand_model.joblib",
    )
    args = parser.parse_args()
    train_best_model(args.data_dir, args.feature_report, args.report_dir, args.artifact)


if __name__ == "__main__":
    main()
