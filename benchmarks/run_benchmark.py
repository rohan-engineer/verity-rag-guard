"""Run the bundled benchmark and write benchmarks/results.json + a table."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verity.corpus import load_corpus  # noqa: E402
from verity.evaluate import load_eval, run_evaluation  # noqa: E402
from verity.gateway import VerityGateway  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    gateway = VerityGateway(load_corpus(ROOT / "data" / "sample_corpus.json"))
    report = run_evaluation(gateway, load_eval(ROOT / "data" / "eval_queries.json"))
    (ROOT / "benchmarks" / "results.json").write_text(
        json.dumps(report.to_dict(), indent=2), encoding="utf-8"
    )
    print(report.markdown_table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
