"""Calibration and abstention metrics."""

from __future__ import annotations

import numpy as np


def expected_calibration_error(confidences: list[float], correct: list[bool],
                               n_bins: int = 10) -> float:
    """ECE: weighted gap between confidence and empirical accuracy per bin."""
    if not confidences:
        return 0.0
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    ece = 0.0
    for lo in np.linspace(0, 1, n_bins, endpoint=False):
        mask = (conf >= lo) & (conf < lo + 1 / n_bins)
        if mask.sum():
            ece += mask.mean() * abs(conf[mask].mean() - corr[mask].mean())
    return float(ece)


def brier_score(confidences: list[float], correct: list[bool]) -> float:
    """Mean squared error between confidence and outcome."""
    if not confidences:
        return 0.0
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    return float(np.mean((conf - corr) ** 2))


def precision_recall(predicted: list[bool], actual: list[bool]) -> tuple[float, float]:
    """Precision and recall for a boolean prediction (e.g. abstain)."""
    tp = sum(p and a for p, a in zip(predicted, actual, strict=True))
    fp = sum(p and not a for p, a in zip(predicted, actual, strict=True))
    fn = sum(not p and a for p, a in zip(predicted, actual, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall
