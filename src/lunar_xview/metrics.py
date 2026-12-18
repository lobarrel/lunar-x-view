"""Localization metrics aligned with Kelvins scoring."""

from __future__ import annotations

import numpy as np

from lunar_xview.coords import scoring_penalty


def localization_report(
    x_true: np.ndarray,
    y_true: np.ndarray,
    x_pred: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    d = np.sqrt((x_pred - x_true) ** 2 + (y_pred - y_true) ** 2)
    pen = scoring_penalty(d)
    return {
        "mean_error_m": float(d.mean()),
        "median_error_m": float(np.median(d)),
        "pct_within_5m": float((d <= 5).mean() * 100.0),
        "pct_within_100m": float((d <= 100).mean() * 100.0),
        "mean_penalty": float(pen.mean()),
        "sum_penalty": float(pen.sum()),
    }
