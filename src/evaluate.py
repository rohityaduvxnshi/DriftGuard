"""Regression metrics and the seasonal-naive baseline the model must beat."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """RMSE / MAE / MAPE(%) / R². cnt is always >= 1, so MAPE is division-safe."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0),
        "r2": float(r2_score(y_true, y_pred)),
    }


def seasonal_naive_predictions(df: pd.DataFrame, lag: int = 24) -> np.ndarray:
    """Predict cnt[t] = cnt at the same hour `lag` hours earlier.

    lag=24 -> same hour previous day; lag=168 -> same hour previous week.
    These are exactly the engineered lag columns, so no re-derivation is needed.
    """
    return df[f"lag_{lag}"].to_numpy()


def baseline_report(df: pd.DataFrame) -> dict:
    """Both seasonal-naive baselines + the harder (lower-RMSE) one to beat."""
    naive24 = regression_metrics(df["cnt"], seasonal_naive_predictions(df, 24))
    naive168 = regression_metrics(df["cnt"], seasonal_naive_predictions(df, 168))
    return {
        "naive_prev_day": naive24,
        "naive_prev_week": naive168,
        "best_rmse": min(naive24["rmse"], naive168["rmse"]),
    }
