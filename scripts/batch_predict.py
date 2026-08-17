import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nyc311_wfp.config import PATHS  # noqa: E402
from nyc311_wfp.modeling import load_artifact, score_frame  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch score NYC311 workforce demand feature rows.")
    parser.add_argument("--input", type=Path, required=True, help="CSV with the production feature contract.")
    parser.add_argument("--output", type=Path, required=True, help="CSV path for scored predictions.")
    parser.add_argument("--artifact", type=Path, default=PATHS.artifact)
    args = parser.parse_args()

    frame = pd.read_csv(args.input, parse_dates=["created_hour"])
    model_bundle = load_artifact(args.artifact)
    scored = score_frame(model_bundle, frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    print(f"Scored {len(scored):,} rows -> {args.output}")


if __name__ == "__main__":
    main()

