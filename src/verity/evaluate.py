"""Evaluation harness: clean / typo / distractor / unanswerable suites.

Each eval item: {query, suite, answerable, expected_doc (optional),
keywords (optional)}. An answered query counts correct when it cites the
expected document (or contains an expected keyword); an unanswerable query
counts correct only when Verity abstains.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from verity.gateway import Decision, VerityGateway
from verity.metrics import brier_score, expected_calibration_error, precision_recall


@dataclass
class EvalReport:
    """Aggregate metrics over an eval suite run."""

    n: int
    accuracy: float
    coverage: float
    answered_accuracy: float
    abstention_precision: float
    abstention_recall: float
    ece: float
    brier: float
    mean_latency_ms: float
    p95_latency_ms: float
    per_suite: dict[str, dict] = field(default_factory=dict)
    rows: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        """JSON-serialisable report."""
        return {
            "n": self.n,
            "accuracy": round(self.accuracy, 4),
            "coverage": round(self.coverage, 4),
            "answered_accuracy": round(self.answered_accuracy, 4),
            "abstention_precision": round(self.abstention_precision, 4),
            "abstention_recall": round(self.abstention_recall, 4),
            "ece": round(self.ece, 4),
            "brier": round(self.brier, 4),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "per_suite": self.per_suite,
        }

    def markdown_table(self) -> str:
        """Benchmark table for the README."""
        lines = [
            "| Metric | Value |",
            "|---|---|",
            f"| Queries | {self.n} |",
            f"| Overall accuracy (answer correct / abstain correct) | {self.accuracy:.1%} |",
            f"| Coverage (answered) | {self.coverage:.1%} |",
            f"| Accuracy when answered | {self.answered_accuracy:.1%} |",
            f"| Abstention precision | {self.abstention_precision:.1%} |",
            f"| Abstention recall | {self.abstention_recall:.1%} |",
            f"| Expected calibration error (ECE) | {self.ece:.3f} |",
            f"| Brier score | {self.brier:.3f} |",
            f"| Mean latency | {self.mean_latency_ms:.1f} ms |",
            f"| p95 latency | {self.p95_latency_ms:.1f} ms |",
            "",
            "| Suite | n | Accuracy | Coverage |",
            "|---|---|---|---|",
        ]
        for suite, stats in sorted(self.per_suite.items()):
            lines.append(
                f"| {suite} | {stats['n']} | {stats['accuracy']:.1%} | "
                f"{stats['coverage']:.1%} |"
            )
        return "\n".join(lines)


def load_eval(path: str | Path) -> list[dict]:
    """Load eval items from JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_evaluation(gateway: VerityGateway, items: list[dict]) -> EvalReport:
    """Run every eval item through the gateway and aggregate metrics."""
    rows: list[dict] = []
    for item in items:
        result = gateway.ask(item["query"])
        answered = result.decision is Decision.ANSWER
        if item["answerable"]:
            cited_docs = {c["doc_id"] for c in result.citations}
            keyword_hit = any(
                kw.lower() in (result.answer or "").lower()
                for kw in item.get("keywords", [])
            )
            correct = answered and (
                item.get("expected_doc") in cited_docs or keyword_hit
            )
        else:
            correct = not answered
        rows.append({
            "query": item["query"], "suite": item["suite"],
            "answerable": item["answerable"], "answered": answered,
            "correct": correct, "confidence": result.confidence,
            "latency_ms": result.latency_ms,
            "abstain_reason": result.abstain_reason.value if result.abstain_reason else None,
        })

    n = len(rows)
    answered_rows = [r for r in rows if r["answered"]]
    abstain_pred = [not r["answered"] for r in rows]
    abstain_true = [not r["answerable"] for r in rows]
    precision, recall = precision_recall(abstain_pred, abstain_true)
    latencies = sorted(r["latency_ms"] for r in rows)
    per_suite: dict[str, dict] = {}
    for suite in {r["suite"] for r in rows}:
        subset = [r for r in rows if r["suite"] == suite]
        per_suite[suite] = {
            "n": len(subset),
            "accuracy": sum(r["correct"] for r in subset) / len(subset),
            "coverage": sum(r["answered"] for r in subset) / len(subset),
        }
    return EvalReport(
        n=n,
        accuracy=sum(r["correct"] for r in rows) / n if n else 0.0,
        coverage=len(answered_rows) / n if n else 0.0,
        answered_accuracy=(
            sum(r["correct"] for r in answered_rows) / len(answered_rows)
            if answered_rows else 0.0
        ),
        abstention_precision=precision,
        abstention_recall=recall,
        # Calibration is measured on answered queries: confidence is the
        # probability that the emitted answer is correct.
        ece=expected_calibration_error(
            [r["confidence"] for r in answered_rows],
            [r["correct"] for r in answered_rows],
        ),
        brier=brier_score(
            [r["confidence"] for r in answered_rows],
            [r["correct"] for r in answered_rows],
        ),
        mean_latency_ms=statistics.mean(latencies) if latencies else 0.0,
        p95_latency_ms=latencies[int(0.95 * (len(latencies) - 1))] if latencies else 0.0,
        per_suite=per_suite,
        rows=rows,
    )
