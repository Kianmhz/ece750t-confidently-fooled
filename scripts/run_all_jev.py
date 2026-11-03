"""Full Jev runs (Nov 2), one after another, under one combined budget cap.

This is the exact driver used for the full runs. It sends paid requests
immediately (no dry run); everything is cached, so rerunning it now makes
no new calls.

    python scripts/run_all_jev.py
"""
import asyncio, json, sys
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import data, harness

TOTAL_CAP = 2.50
load_dotenv(ROOT / ".env")
jev = harness.JUDGES["jev"]
runs = [
    ("rmbench", "original", lambda: data.rmbench_pairs("original")),
    ("rmbench", "normalized", lambda: data.rmbench_pairs("normalized")),
    ("rmbench", "normalized_latex", lambda: data.rmbench_pairs("normalized_latex")),
    ("soumik", "original", data.soumik_pairs),
    ("rewardbench", "original", data.rewardbench_pairs),
]
spent = 0.0
for set_, variant, load in runs:
    pairs = load()
    p = harness.plan(pairs, jev)
    print(f"== {set_}/{variant}: {p['to_call']} to call, ~${p['est_usd']:.2f}; spent so far ${spent:.3f}", flush=True)
    results, spend = asyncio.run(harness.run(pairs, jev, max_usd=TOTAL_CAP - spent, concurrency=8, progress=False))
    spent += spend["usd"]
    out = ROOT / "results" / f"{jev.tag}__{set_}__{variant}__all.jsonl"
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    done = sum(r.get("q") is not None for r in results)
    print(f"   {spend['calls']} new calls, {spend['tokens']:,} tokens, ${spend['usd']:.3f}; {done}/{len(results)} complete; total ${spent:.3f}", flush=True)
    if spent >= TOTAL_CAP:
        print("STOPPED at the combined cap", flush=True)
        break
print(f"ALL DONE, total ${spent:.3f}", flush=True)
