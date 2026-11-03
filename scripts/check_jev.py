"""Check the Jev key and model pin without printing the key.

Step 1 lists the models the key can use (no judgment is made).
Step 2, only with --one-call, judges one RM-Bench pair in both orders
(2 calls, a few thousand input tokens, about a hundredth of a cent) and caches it.

    python scripts/check_jev.py
    python scripts/check_jev.py --one-call
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from typesafe_sdk import TypeSafeClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import data  # noqa: E402
import harness  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one-call", action="store_true")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    key = os.environ.get("TYPESAFE_API_KEY")
    if not key:
        raise SystemExit("TYPESAFE_API_KEY not found. Put it in code/.env as TYPESAFE_API_KEY=...")
    print(f"Key found ({len(key)} characters, ends ...{key[-4:]}).")

    jev = harness.JUDGES["jev"]
    with TypeSafeClient(api_key=key) as client:
        models = client.models.list()
    names = [m.name for m in models.models]
    print("Models available:", ", ".join(names) or models)
    print(f"Pinned model {jev.model}:", "available" if jev.model in names else "NOT listed (check before running)")

    if args.one_call:
        pair = data.rmbench_pairs("original", ["chat/100"])[:1]
        results, spend = asyncio.run(harness.run(pair, jev, max_usd=0.01, concurrency=1, progress=False))
        r = results[0]
        print(f"One pair, both orders: served by {r.get('served_model_cA')}; P(chosen) = "
              f"{r['p_chosen_cA']:.3f} (chosen as A), {r['p_chosen_cB']:.3f} (chosen as B); "
              f"{spend['tokens']} tokens, ${spend['usd']:.5f}")


if __name__ == "__main__":
    main()
