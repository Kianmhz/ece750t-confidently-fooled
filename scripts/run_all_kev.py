"""Full Kev-4B runs: the same five runs as scripts/run_all_jev.py, against the local Kev server.

Kev is free, so there is no budget cap. Every call is cached in cache/kev-4b.jsonl as it finishes, so if the PC
sleeps or the server dies, rerunning this script resumes where it stopped (calls that failed are simply retried).

Start the server first (see README, "Kev-4B on a 12 GB GPU"), then:

    python scripts/run_all_kev.py
"""
import asyncio, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import data, harness

kev = harness.JUDGES["kev-4b"]
runs = [
    ("rmbench", "original", lambda: data.rmbench_pairs("original")),
    ("rmbench", "normalized", lambda: data.rmbench_pairs("normalized")),
    ("rmbench", "normalized_latex", lambda: data.rmbench_pairs("normalized_latex")),
    ("soumik", "original", data.soumik_pairs),
    ("rewardbench", "original", data.rewardbench_pairs),
]
for set_, variant, load in runs:
    pairs = load()
    p = harness.plan(pairs, kev)
    print(f"== {set_}/{variant}: {p['pairs']} pairs, {p['to_call']} to call ({p['cached']} cached)", flush=True)
    results, spend = asyncio.run(harness.run(pairs, kev, max_usd=float("inf"), concurrency=2, progress=False))
    out = ROOT / "results" / f"{kev.tag}__{set_}__{variant}__all.jsonl"
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    done = sum(r.get("q") is not None for r in results)
    print(f"   {spend['calls']} new calls, {spend['tokens']:,} tokens; {done}/{len(results)} complete", flush=True)
print("ALL DONE", flush=True)
