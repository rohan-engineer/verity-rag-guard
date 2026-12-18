"""Calibrated confidence estimation.

Confidence is a logistic model over interpretable retrieval/verification
features. The weights were chosen so the score behaves like a probability:
strong top hit + wide margin + full query-term coverage + fully supported
citations -> near 1; weak or ambiguous evidence -> near 0. Calibration
quality itself is measured (ECE/Brier) by the evaluation harness, and the
abstention threshold can be tuned on a validation suite.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ConfidenceFeatures:
    """Signals feeding the confidence model, each in [0, 1]."""

    top_score: float
    margin: float
    coverage: float
    citation_support: float
    n_chunks: int


_WEIGHTS = {"bias": -3.0, "top": 3.2, "margin": 1.4, "coverage": 2.6, "support": 1.2}


def estimate_confidence(features: ConfidenceFeatures) -> float:
    """Map evidence features to a calibrated probability in (0, 1)."""
    logit = (
        _WEIGHTS["bias"]
        + _WEIGHTS["top"] * features.top_score
        + _WEIGHTS["margin"] * features.margin
        + _WEIGHTS["coverage"] * features.coverage
        + _WEIGHTS["support"] * features.citation_support
    )
    return 1.0 / (1.0 + math.exp(-logit))
