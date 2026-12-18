from verity.confidence import ConfidenceFeatures, estimate_confidence
from verity.metrics import brier_score, expected_calibration_error, precision_recall
from verity.verification import support_ratio, verify_claims


def test_ece_perfect_calibration():
    assert expected_calibration_error([1.0, 0.0], [True, False]) == 0.0


def test_ece_overconfident():
    assert expected_calibration_error([0.95] * 10, [True] * 5 + [False] * 5) > 0.4


def test_brier_bounds():
    assert brier_score([1.0, 0.0], [True, False]) == 0.0
    assert brier_score([0.0], [True]) == 1.0


def test_precision_recall():
    precision, recall = precision_recall([True, True, False], [True, False, True])
    assert precision == 0.5 and recall == 0.5


def test_confidence_monotonic_in_evidence():
    weak = estimate_confidence(ConfidenceFeatures(0.1, 0.0, 0.1, 0.2, 1))
    strong = estimate_confidence(ConfidenceFeatures(0.95, 0.4, 1.0, 1.0, 3))
    assert 0.0 < weak < strong < 1.0


def test_citation_verification():
    assert support_ratio("BM25 ranks documents", "BM25 ranks documents by relevance") == 1.0
    claims = verify_claims(
        [("The moon is cheese", "x#0")], {"x#0": "BM25 ranks documents"}, 0.45
    )
    assert not claims[0].verified
