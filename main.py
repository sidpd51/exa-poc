"""CLI entry point: one-shot query or interactive REPL."""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from agent import run_agent


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Exa + Claude agent POC")
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Single query to run. Omit to enter interactive mode.",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Show tool calls")
    parser.add_argument("--model", default="gemini-2.5-flash")
    args = parser.parse_args()

    if args.prompt:
        answer = run_agent(args.prompt, model=args.model, verbose=args.verbose)
        print(answer)
        return 0

    print("Exa agent REPL — type 'exit' or Ctrl-D to quit.")
    while True:
        try:
            prompt = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit"}:
            return 0
        try:
            answer = run_agent(prompt, model=args.model, verbose=args.verbose)
        except Exception as e:
            print(f"[error] {type(e).__name__}: {e}", file=sys.stderr)
            continue
        print(f"\n{answer}")


if __name__ == "__main__":
    raise SystemExit(main())
