"""Freeze the 40/60 tune/test split by prompt and the Li-mix pilot subset.

Run once. Re-running gives identical files (fixed seed); it refuses to
overwrite existing split files that differ.

    python scripts/make_splits.py
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import LI_MIX, SPLITS, load_rmbench  # noqa: E402

SEED = 750
TUNE_SHARE = 0.4


def main():
    by_domain = defaultdict(list)
    for x in load_rmbench():
        by_domain[x["domain"]].append(x["id"])

    rng = random.Random(SEED)
    tune, test, pilot = [], [], []
    for dom in sorted(by_domain):
        ids = sorted(by_domain[dom])
        rng.shuffle(ids)
        k = round(TUNE_SHARE * len(ids))
        tune += ids[:k]
        test += ids[k:]
        # Pilot: Li et al.'s per-domain counts, drawn from all prompts.
        pilot += sorted(rng.sample(sorted(by_domain[dom]), LI_MIX[dom]))

    files = {
        "rmbench_split": {"seed": SEED, "tune": sorted(tune), "test": sorted(test)},
        "li_mix_pilot": {"seed": SEED, "counts": LI_MIX, "prompt_ids": sorted(pilot)},
    }
    SPLITS.mkdir(parents=True, exist_ok=True)
    for name, obj in files.items():
        path = SPLITS / f"{name}.json"
        text = json.dumps(obj, indent=1)
        if path.exists() and path.read_text() != text:
            sys.exit(f"{path} exists and differs; not overwriting a frozen split.")
        path.write_text(text)
        print(f"wrote {path}")
    print(f"tune {len(tune)}, test {len(test)}, pilot {len(pilot)} prompts")


if __name__ == "__main__":
    main()
