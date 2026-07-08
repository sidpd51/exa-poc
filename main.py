"""CLI entry point: one-shot query or interactive REPL."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from dotenv import load_dotenv

from agent import run_agent


def _print_response(response: dict[str, Any]) -> None:
    print(response["text"])
    images = response.get("images") or []
    if images:
        print(f"\n[{len(images)} image(s) available for the voice frontend to render]")
        for url in images:
            print(f"  - {url}")
    else:
        print("\n[no images — agent did not fetch a page via exa_get_contents]")


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Exa + Gemini agent POC")
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Single query to run. Omit to enter interactive mode.",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Show tool calls")
    parser.add_argument("--model", default="gemini-2.5-flash")
    args = parser.parse_args()

    if args.prompt:
        response = run_agent(args.prompt, model=args.model, verbose=args.verbose)
        _print_response(response)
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
            response = run_agent(prompt, model=args.model, verbose=args.verbose)
        except Exception as e:
            print(f"[error] {type(e).__name__}: {e}", file=sys.stderr)
            continue
        print()
        _print_response(response)


if __name__ == "__main__":
    raise SystemExit(main())
