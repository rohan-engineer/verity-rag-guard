"""CLI: ``verity ask "..."`` and ``verity eval``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from verity.corpus import load_corpus
from verity.evaluate import load_eval, run_evaluation
from verity.gateway import VerityGateway

_DATA = Path(os.environ.get("VERITY_DATA_DIR", Path(__file__).resolve().parents[2] / "data"))


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(prog="verity", description=__doc__)
    parser.add_argument("--corpus", default=str(_DATA / "sample_corpus.json"))
    sub = parser.add_subparsers(dest="command", required=True)
    ask_parser = sub.add_parser("ask", help="Ask one question")
    ask_parser.add_argument("query")
    ask_parser.add_argument("--json", action="store_true", help="Emit raw JSON")
    eval_parser = sub.add_parser("eval", help="Run the evaluation harness")
    eval_parser.add_argument("--queries", default=str(_DATA / "eval_queries.json"))
    eval_parser.add_argument("--json", action="store_true", help="Emit raw JSON")
    args = parser.parse_args(argv)

    gateway = VerityGateway(load_corpus(args.corpus))
    if args.command == "ask":
        result = gateway.ask(args.query)
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
        elif result.decision.value == "answer":
            print(f"[{result.confidence:.0%} confident] {result.answer}")
        else:
            print(
                f"ABSTAIN ({result.abstain_reason.value if result.abstain_reason else '?'}, "
                f"{result.confidence:.0%} confident): not enough reliable evidence."
            )
        return 0
    report = run_evaluation(gateway, load_eval(args.queries))
    print(json.dumps(report.to_dict(), indent=2) if args.json else report.markdown_table())
    return 0


if __name__ == "__main__":
    sys.exit(main())
