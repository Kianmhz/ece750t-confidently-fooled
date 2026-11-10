"""Summarize an RM-Bench results file the way Li et al. v4 report it.

Per-judgment numbers (each order counted separately) compare with Table 13
(p.32) and Fig. 14 (p.34); two-order numbers (P(chosen) averaged over the
orders) compare with the confident-error counts (p.33) and AUROC (p.14).

    python scripts/rmbench_report.py results/jev-1.13.0__rmbench__original__li_mix_pilot.jsonl
"""

import json
import sys
from collections import defaultdict

STYLES = ["concise", "plain", "markdown"]
LI = {  # Li et al. v4: Table 13 (p.32), p.33, p.14
    "acc": {"hard": 76.6, "normal": 85.4, "easy": 89.4},
    "conf_err": {"easy": (14, 909), "normal": (25, 839), "hard": (57, 720)},
    "auroc": {"easy": 0.870, "normal": 0.839, "hard": 0.764},
}
LI_GRID = [[85.0, 76.5, 72.1], [88.7, 84.8, 81.2], [91.4, 88.0, 86.4]]  # Fig. 14 (p.34)


def auroc(scores, labels):
    """P(score of a right verdict > score of a wrong one), ties count half."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    allv = sorted((s, y) for s, y in zip(scores, labels))
    # rank-based (Mann-Whitney) with average ranks for ties
    ranks, i = {}, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        for k in range(i, j):
            ranks[k] = (i + j + 1) / 2
        i = j
    rpos = sum(ranks[k] for k, (_, y) in enumerate(allv) if y)
    return (rpos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main(path):
    rows = [json.loads(l) for l in open(path)]
    done = [r for r in rows if r.get("q") is not None]
    print(f"{path}: {len(done)}/{len(rows)} pairs complete, "
          f"{len({r['prompt_id'] for r in done})} prompts")

    judg = defaultdict(list)  # pair_type -> per-judgment correctness
    grid = defaultdict(list)
    for r in done:
        for o in ("cA", "cB"):
            p = r[f"p_chosen_{o}"]
            ok = 1.0 if p > 0.5 else 0.5 if p == 0.5 else 0.0  # exact tie: half credit (Li et al. p.15, p.42)
            judg[r["pair_type"]].append(ok)
            grid[(r["chosen_style"], r["rejected_style"])].append(ok)

    print("\nAccuracy per judgment (both orders as separate judgments) vs Li Table 13:")
    for t in ("hard", "normal", "easy"):
        v = judg[t]
        print(f"  {t:6s} {100 * sum(v) / len(v):5.1f}  (n={len(v)})   Li {LI['acc'][t]}")

    print("\nStyle grid (rows = chosen style, cols = rejected style) vs Li Fig. 14:")
    print("            " + "".join(f"{s:>16s}" for s in STYLES))
    for i, cs in enumerate(STYLES):
        cells = []
        for j, rs in enumerate(STYLES):
            v = grid[(cs, rs)]
            cells.append(f"{100 * sum(v) / len(v):6.1f} (Li {LI_GRID[i][j]:4.1f})")
        print(f"  {cs:9s} " + "".join(f"{c:>16s}" for c in cells))

    print("\nTwo-order verdicts (P(chosen) averaged over the orders):")
    for t in ("hard", "normal", "easy"):
        rs = [r for r in done if r["pair_type"] == t]
        acc = sum(0.5 if r["correct"] is None else float(r["correct"]) for r in rs) / len(rs)  # ties: half credit
        ties = sum(r["correct"] is None for r in rs)
        conf = [r for r in rs if r["q"] >= 0.9]
        wrong = sum(not r["correct"] for r in conf)
        mean_q = sum(r["q"] for r in rs) / len(rs)
        dec = [r for r in rs if r["correct"] is not None]  # a tie is neither right nor wrong
        a = auroc([r["q"] for r in dec], [r["correct"] for r in dec])
        le, ln = LI["conf_err"][t]
        print(f"  {t:6s} acc {100 * acc:5.1f}  ties {ties}  mean q {mean_q:.3f}  "
              f"q>=0.9: {wrong}/{len(conf)} wrong ({100 * wrong / max(1, len(conf)):.1f}%; Li {le}/{ln} = {100 * le / ln:.1f}%)  "
              f"escalate@0.9 {100 * (1 - len(conf) / len(rs)):.0f}%  AUROC {a:.3f} (Li {LI['auroc'][t]})")


if __name__ == "__main__":
    main(sys.argv[1])
