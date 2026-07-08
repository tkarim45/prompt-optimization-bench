"""Command line for the prompt-optimization benchmark.

    prompt-optimization-bench                    # real Claude on Bedrock
    prompt-optimization-bench --k 5 --n-instructions 4
    prompt-optimization-bench --backend anthropic
    prompt-optimization-bench --offline          # deterministic keyword fake, no keys
    prompt-optimization-bench --json results.json

A real run spends calls building the optimized prompts on the dev pool, then scores every strategy on
the held-out test set. Cheap on Claude Haiku, but it does make a few hundred short calls.
"""
from __future__ import annotations

import argparse
import json
import sys

from .benchmark import format_report, run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Do auto-optimized prompts beat a bare/hand-written one?")
    ap.add_argument("--n-dev", type=int, default=15, help="dev/demo budget the optimizers may use")
    ap.add_argument("--k", type=int, default=5, help="few-shot demo count for bootstrap")
    ap.add_argument("--n-candidates", type=int, default=5, help="bootstrap demo-sets to try")
    ap.add_argument("--n-instructions", type=int, default=4, help="candidate instructions to generate")
    ap.add_argument("--backend", default="bedrock", choices=["bedrock", "anthropic"])
    ap.add_argument("--offline", action="store_true", help="deterministic keyword fake, no keys")
    ap.add_argument("--json", metavar="PATH", help="write full results as JSON")
    args = ap.parse_args(argv)

    if args.offline:
        from .fake import FakeCompleter
        client = FakeCompleter()
    else:
        client = __import__("promptopt.llm", fromlist=["build_client"]).build_client(args.backend)
    result = run(client, n_dev=args.n_dev, k=args.k, n_candidates=args.n_candidates,
                 n_instructions=args.n_instructions)

    print(format_report(result))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
