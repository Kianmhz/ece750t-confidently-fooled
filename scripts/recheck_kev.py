"""Re-judge a few cached Kev-4B pairs on the live server and compare with the cache.

The cache cannot show which checkpoint answered. This sends pairs whose cached
answers date from each day Kev ran (the Nov 6 pilot and the Nov 10-11 full
runs) to the server that is up now. If all of them come back the same, the
same checkpoint served on every day. Nothing is written to the cache.

Start the server first (see README, "Kev-4B on a 12 GB GPU"), then:

    python scripts/recheck_kev.py                 # 20 pairs, both orders, under a minute
"""

import argparse
import asyncio
import collections
import json
import random
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]), help="repo to read data and cache from")
ap.add_argument("--pairs", type=int, default=20)
ap.add_argument("--seed", type=int, default=1111)
args = ap.parse_args()

ROOT = Path(args.root).expanduser()
sys.path.insert(0, str(ROOT / "src"))
import data  # noqa: E402
import harness  # noqa: E402
from typesafe_sdk import AsyncTypeSafeClient, Choice  # noqa: E402


def pick(pairs, cache, judge, n, rng):
    """n pairs spread over the days in the cache; both orders of a pair must share a day."""
    by_day = collections.defaultdict(list)
    for p in pairs:
        rows = []
        for o in harness.ORDERS:
            state, q = harness.request_for(p, o)
            k = harness.cache_key(judge.tag, state, q)
            if k not in cache.rows:
                break
            rows.append(cache.rows[k])
        if len(rows) == 2 and rows[0]["t"][:10] == rows[1]["t"][:10]:
            by_day[rows[0]["t"][:10]].append(p)
    days = sorted(by_day)
    out = []
    for i, d in enumerate(days):
        k = n // len(days) + (1 if i < n % len(days) else 0)
        out += [(d, p) for p in rng.sample(by_day[d], min(k, len(by_day[d])))]
    return out


async def main():
    judge = harness.JUDGES["kev-4b"]
    cache = harness.Cache(judge.tag)
    rng = random.Random(args.seed)
    chosen = pick(data.rmbench_pairs("original"), cache, judge, args.pairs, rng)
    client = AsyncTypeSafeClient(api_key="local", base_url=judge.base_url, model=judge.model, timeout=120.0)
    print(f"Kev-4B recheck: {len(chosen)} RM-Bench pairs (original inputs), both orders, one call at a time, seed {args.seed}")
    print("cached on    pair_id                          order  cached P(A)  now P(A)  diff")
    diffs, flips, per_day = [], 0, collections.Counter()
    try:
        for day, p in chosen:
            for o in harness.ORDERS:
                state, q = harness.request_for(p, o)
                old = cache.rows[harness.cache_key(judge.tag, state, q)]["response"]["answers"]["verdict"]
                resp = await client.system_one(
                    state=state,
                    questions={"verdict": Choice(instructions=q["verdict"]["instructions"],
                                                 criteria=q["verdict"]["criteria"])})
                new = resp.model_dump(mode="json")["answers"]["verdict"]
                d = new["probabilities"]["A"] - old["probabilities"]["A"]
                diffs.append(abs(d))
                flips += new["choice"] != old["choice"]
                per_day[day] += abs(d) == 0
                print(f"{day}   {p['pair_id']:<32} {o}     {old['probabilities']['A']:.4f}       "
                      f"{new['probabilities']['A']:.4f}    {d:+.4f}")
    finally:
        await client.aclose()
    n = len(diffs)
    print(f"\n{sum(x == 0 for x in diffs)} of {n} calls identical to the cache; largest |diff| in P(A) = {max(diffs):.4f}; "
          f"{flips} of {n} choices changed.")
    for day in sorted({d for d, _ in chosen}):
        total = 2 * sum(1 for d, _ in chosen if d == day)
        print(f"  cached {day}: {per_day[day]} of {total} identical")


asyncio.run(main())
