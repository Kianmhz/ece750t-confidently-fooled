"""Judge a set of pairs with Jev or Kev.

Dry run by default: prints how many calls are needed, how many are already
cached and the estimated cost. Nothing is sent unless you pass --go, and a
paid judge also needs --max-usd (spending stops there).

    python scripts/run_judge.py --judge jev --set rmbench --subset li_mix_pilot
    python scripts/run_judge.py --judge jev --set rmbench --subset li_mix_pilot --go --max-usd 0.50
    python scripts/run_judge.py --judge kev-4b --set rmbench_r3 --go --concurrency 2   # R3, local Kev server
"""

import argparse
import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import data  # noqa: E402
import harness  # noqa: E402


def load_pairs(args):
    if args.set == "rmbench":
        ids = None
        if args.subset == "li_mix_pilot":
            ids = data.load_split("li_mix_pilot")["prompt_ids"]
        elif args.subset in ("tune", "test"):
            ids = data.load_split()[args.subset]
        return data.rmbench_pairs(args.variant, ids)
    if args.set == "rmbench_r3":
        return data.rmbench_r3_pairs()
    if args.set == "soumik":
        return data.soumik_pairs()
    if args.set == "rewardbench":
        return data.rewardbench_pairs()
    raise SystemExit(f"unknown set {args.set}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=sorted(harness.JUDGES), required=True)
    ap.add_argument("--model", help="override the judge's model id")
    ap.add_argument("--base-url", help="override the judge's API URL")
    ap.add_argument("--set", choices=["rmbench", "rmbench_r3", "soumik", "rewardbench"], required=True)
    ap.add_argument("--variant", choices=data.VARIANTS, default="original")
    ap.add_argument("--subset", choices=["all", "li_mix_pilot", "tune", "test"], default="all")
    ap.add_argument("--limit", type=int, help="only the first N pairs (smoke tests)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--go", action="store_true", help="actually send requests")
    ap.add_argument("--max-usd", type=float, help="hard spending cap for this run (required for paid judges)")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    judge = harness.JUDGES[args.judge]
    if args.model:
        judge = replace(judge, model=args.model)
    if args.base_url:
        judge = replace(judge, base_url=args.base_url)

    pairs = load_pairs(args)
    if args.limit:
        pairs = pairs[: args.limit]
    p = harness.plan(pairs, judge)
    print(f"{judge.name} ({judge.model}) on {args.set}/{args.variant}/{args.subset}: "
          f"{p['pairs']} pairs, {p['calls']} calls, {p['cached']} cached, {p['to_call']} to call, "
          f"~{p['est_tokens']:,} input tokens, ~${p['est_usd']:.2f}")
    if not args.go:
        print("Dry run: nothing sent. Add --go (and --max-usd for Jev) to run.")
        return
    if judge.usd_per_mtok > 0 and args.max_usd is None:
        raise SystemExit("A paid judge needs --max-usd.")

    results, spend = asyncio.run(harness.run(pairs, judge, max_usd=args.max_usd or float("inf"),
                                             concurrency=args.concurrency))
    out = ROOT / "results" / f"{judge.tag}__{args.set}__{args.variant}__{args.subset}.jsonl"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    done = sum(r.get("q") is not None for r in results)
    print(f"{spend['calls']} new calls, {spend['tokens']:,} tokens, ${spend['usd']:.4f}; "
          f"{done}/{len(results)} pairs complete -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
