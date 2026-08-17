from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def clip_nonnegative(prediction) -> np.ndarray:
    """Demand forecasts cannot be negative, so all production outputs are clipped at zero."""

    return np.clip(np.asarray(prediction, dtype=float), 0, None)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Return interview-friendly regression metrics for workforce demand forecasting."""

    actual = np.asarray(y_true, dtype=float)
    predicted = clip_nonnegative(y_pred)
    denominator = np.abs(actual).sum()
    wape = np.nan if denominator == 0 else np.abs(actual - predicted).sum() / denominator
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2": float(r2_score(actual, predicted)),
        "wape": float(wape),
    }

