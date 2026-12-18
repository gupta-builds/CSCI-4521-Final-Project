"""Check a running server with one token-id prompt: first token, prompt length, output length and prefix reuse."""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets this script import config and goodput

import config
from goodput.serving.serving import run_smoke


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=f"http://localhost:{config.SERVER_PORT}")
    parser.add_argument("--model", default=config.MODEL_NAME)
    args = parser.parse_args()
    checks = asyncio.run(run_smoke(args.url, args.model))
    for check in checks:
        print(f"{'PASS' if check.passed else 'FAIL'}  {check.name}: {check.detail}")
    sys.exit(0 if all(c.passed for c in checks) else 1)


if __name__ == "__main__":
    main()
