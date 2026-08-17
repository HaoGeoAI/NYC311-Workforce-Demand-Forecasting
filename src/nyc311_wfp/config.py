from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PipelinePaths:
    """Central paths used by scripts, Docker, and the API."""

    data_dir: Path = PROJECT_ROOT / "data" / "processed" / "nyc311_model"
    model_report_dir: Path = PROJECT_ROOT / "reports" / "nyc311" / "models"
    feature_report: Path = PROJECT_ROOT / "reports" / "nyc311" / "features" / "core_model_features.csv"
    tuning_config: Path = PROJECT_ROOT / "reports" / "nyc311" / "models" / "best_lightgbm_config.json"
    final_config: Path = PROJECT_ROOT / "reports" / "nyc311" / "models" / "final_lightgbm_config.json"
    artifact: Path = PROJECT_ROOT / "artifacts" / "nyc311_wfp_final_lightgbm_model.joblib"


PATHS = PipelinePaths()

