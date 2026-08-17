import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nyc311_wfp.config import PATHS  # noqa: E402
from nyc311_wfp.modeling import train_final_lightgbm  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the final tuned LightGBM demand model.")
    parser.add_argument("--data-dir", type=Path, default=PATHS.data_dir)
    parser.add_argument("--config", type=Path, default=PATHS.tuning_config)
    parser.add_argument("--artifact", type=Path, default=PATHS.artifact)
    parser.add_argument("--report-dir", type=Path, default=PATHS.model_report_dir)
    parser.add_argument("--skip-holdout-eval", action="store_true")
    args = parser.parse_args()

    metadata = train_final_lightgbm(
        data_dir=args.data_dir,
        config_path=args.config,
        artifact_path=args.artifact,
        report_dir=args.report_dir,
        evaluate_holdout=not args.skip_holdout_eval,
    )
    print(f"Saved final LightGBM artifact: {args.artifact}")
    print(f"Training rows: {metadata['training_rows']:,}")
    if "final_holdout_metrics" in metadata:
        print(f"Holdout metrics: {metadata['final_holdout_metrics']}")


if __name__ == "__main__":
    main()

