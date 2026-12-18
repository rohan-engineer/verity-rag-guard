from pathlib import Path

from verity.evaluate import load_eval, run_evaluation

DATA = Path(__file__).resolve().parents[1] / "data"


def test_bundled_suite_quality(gateway):
    report = run_evaluation(gateway, load_eval(DATA / "eval_queries.json"))
    assert report.n == 44
    assert report.accuracy >= 0.75
    assert report.abstention_recall >= 0.8
    assert set(report.per_suite) == {"clean", "typo", "distractor", "unanswerable"}
    assert "ECE" in report.markdown_table()
