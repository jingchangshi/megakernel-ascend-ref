#!/usr/bin/env python3
"""
Standalone helper to generate a golden baseline for the accuracy monitor.

It re-uses the prompt loading and baseline generation helpers from
accuracy_monitor.py so the two scripts stay in sync.

Usage:
    python generate_golden.py \
        --host 127.0.0.1 --port 18333 \
        --output golden_baseline.json \
        [--prompts-file custom_prompts.json] \
        [--top-k 5]
"""

import argparse
import sys
from pathlib import Path

# Make sure we can import accuracy_monitor.py from the same directory even when
# this script is executed from another cwd.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

# accuracy_monitor.py lives in the same directory; importing it does NOT start the CLI.
from accuracy_monitor import generate_baseline, load_prompts


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a golden baseline from a running sglang server.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--host", default="127.0.0.1", help="sglang server host")
    parser.add_argument("--port", type=int, default=18333, help="sglang server port")
    parser.add_argument(
        "--output",
        default="golden_baseline.json",
        help="Path to write the golden baseline JSON (default: golden_baseline.json)",
    )
    parser.add_argument(
        "--prompts-file",
        default=None,
        help="Custom prompts JSON file (array of strings)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top logprobs to capture per token (default: 5)",
    )
    args = parser.parse_args()

    server_url = f"http://{args.host}:{args.port}"
    output_path = Path(args.output)
    prompts = load_prompts(args.prompts_file)

    print(f"Server: {server_url}")
    print(f"Prompts: {len(prompts)}")
    print(f"Top-k: {args.top_k}")

    try:
        entries = generate_baseline(server_url, prompts, top_k=args.top_k)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"Failed to generate golden baseline: {exc}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        # json import is done inside accuracy_monitor; re-use it here.
        import json

        json.dump(entries, f, indent=2, ensure_ascii=False)

    print(f"Golden baseline written to: {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
