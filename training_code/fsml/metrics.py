"""Regression metrics, computed in the original units of each soil parameter."""
from __future__ import annotations

import numpy as np

METRICS = ["R2", "RMSE", "MAE", "bias", "RPD", "RPIQ", "CCC"]


def regression_metrics(y_true, y_pred) -> dict:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    err = p - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - float(np.sum(err ** 2)) / sst if sst > 0 else np.nan
    sd = float(np.std(y, ddof=1)) if len(y) > 1 else np.nan
    iqr = float(np.subtract(*np.percentile(y, [75, 25])))
    cov = float(np.mean((y - y.mean()) * (p - p.mean())))
    ccc_den = y.var() + p.var() + (y.mean() - p.mean()) ** 2
    return {
        "R2": r2,
        "RMSE": rmse,
        "MAE": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "RPD": sd / rmse if rmse > 0 else np.nan,
        "RPIQ": iqr / rmse if rmse > 0 else np.nan,
        "CCC": 2 * cov / ccc_den if ccc_den > 0 else np.nan,
    }
