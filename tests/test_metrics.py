import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nyc311_wfp.metrics import clip_nonnegative, regression_metrics  # noqa: E402


def test_clip_nonnegative_removes_negative_forecasts():
    prediction = clip_nonnegative([-2, 0, 3])
    assert np.array_equal(prediction, np.array([0.0, 0.0, 3.0]))


def test_regression_metrics_returns_wape():
    metrics = regression_metrics([10, 20], [8, 22])
    assert metrics["mae"] == 2.0
    assert round(metrics["wape"], 4) == 0.1333

