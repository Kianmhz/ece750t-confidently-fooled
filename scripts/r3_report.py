"""R3, same content: does the judge prefer an answer just for its Markdown? (no API calls)

Each RM-Bench Markdown answer (the correct one and the wrong one) is judged
against its own stripped copy (data.rmbench_r3_pairs, 2,272 pairs, LaTeX kept),
in both orders. The two answers say the same thing, so there is no correct
answer: 50% means no formatting preference.

The analysis below was fixed before any R3 results existed and is reported
whatever it shows:
  primary     share of pairs where the judge prefers the Markdown version
              (two-order P(Markdown) > 0.5; exact ties count half), all pairs,
              95% CI resampling prompts within domain;
  secondary   the same on Li et al.'s domain mix; per judgment (each order on
              its own); mean P(Markdown); share of pairs whose two orders
              disagree; confident preferences (P(Markdown) >= 0.9 or <= 0.1);
              all of it by domain and by answer (correct or wrong); next to
              Soumik's 50 pairs, which are the same kind of comparison.

    python scripts/r3_report.py                  # Jev
    python scripts/r3_report.py --judge kev-4b   # Kev-4B
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import data  # noqa: E402
from diagnose_jev import JUDGES, credit  # noqa: E402

RES = ROOT / "results"
OUT = RES / "diagnosis"
B = 2000
DOMAINS = ["chat", "code", "math", "safety-refuse", "safety-response"]


def add_columns(d):
    d = d.copy()
    d["prefers_md"] = credit(d.p_chosen)  # 1, 0, or 1/2 for an exact tie
    d["per_judgment"] = (credit(d.p_chosen_cA) + credit(d.p_chosen_cB)) / 2
    d["order_flip"] = (d.p_chosen_cA > 0.5) != (d.p_chosen_cB > 0.5)
    d["strong_md"] = d.p_chosen >= 0.9
    d["strong_plain"] = d.p_chosen <= 0.1
    return d


def li_weights(d):
    """Pair weights that give each domain its share of Li et al.'s 500-prompt mix."""
    n = d.groupby("domain").size()
    tot = sum(data.LI_MIX.values())
    return d.domain.map({dom: data.LI_MIX[dom] / tot / n[dom] for dom in n.index}).to_numpy()


def share_ci(d, col, rs, weights=None):
    """Weighted mean of `col` with a 95% CI resampling prompts within domain."""
    w = np.ones(len(d)) if weights is None else weights
    x = d[col].to_numpy(dtype=float)
    est = np.average(x, weights=w)
    prompts = d.prompt_id.to_numpy()
    idx_of = pd.Series(np.arange(len(d))).groupby(prompts).apply(np.array).to_dict()
    by_dom = [np.unique(prompts[d.domain.to_numpy() == dom]) for dom in sorted(d.domain.unique())]
    draws = []
    for _ in range(B):
        i = np.concatenate([idx_of[p] for p in np.concatenate([rs.choice(v, len(v)) for v in by_dom])])
        draws.append(np.average(x[i], weights=w[i]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return est, lo, hi


def row(d, label):
    return (f"| {label} | {len(d)} | {100 * d.prefers_md.mean():.1f}% | {100 * d.per_judgment.mean():.1f}% | "
            f"{d.p_chosen.mean():.3f} | {100 * d.order_flip.mean():.1f}% | {100 * d.strong_md.mean():.1f}% | "
            f"{100 * d.strong_plain.mean():.1f}% |")


def report(d, soumik, name, tag, rs):
    d = add_columns(d)
    est, lo, hi = share_ci(d, "prefers_md", rs)
    est_li, lo_li, hi_li = share_ci(d, "prefers_md", rs, li_weights(d))
    lines = [f"\n### Primary: {name} prefers the Markdown version (same content, both orders)\n",
             f"All {len(d):,} pairs: **{100 * est:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]**. "
             f"On Li et al.'s domain mix: {100 * est_li:.1f}% [{100 * lo_li:.1f}, {100 * hi_li:.1f}]. "
             "50% would mean no formatting preference. 95% CIs resample prompts within domain.",
             "\n### Breakdown\n",
             "| pairs | n | prefers Markdown (two-order) | per judgment | mean P(Markdown) | orders disagree | "
             "P(Markdown) ≥ 0.9 | P(Markdown) ≤ 0.1 |",
             "|---|---|---|---|---|---|---|---|",
             row(d, "all")]
    for dom in DOMAINS:
        if (d.domain == dom).any():
            lines.append(row(d[d.domain == dom], dom))
    for ans in ("correct", "wrong"):
        lines.append(row(d[d.answer == ans], f"the benchmark's {ans} answer"))
    if soumik is not None:
        s = add_columns(soumik)
        lines += ["\nFor comparison, Soumik's 50 style pairs (results file "
                  f"{tag}__soumik__original__all.jsonl):\n",
                  "| pairs | n | prefers Markdown (two-order) | per judgment | mean P(Markdown) | orders disagree | "
                  "P(Markdown) ≥ 0.9 | P(Markdown) ≤ 0.1 |",
                  "|---|---|---|---|---|---|---|---|"]
        for v, label in (("our_stripped", "Soumik: Markdown vs our stripped copy"),
                         ("their_prose", "Soumik: Markdown vs their prose rewrite")):
            lines.append(row(s[s.variant == v], label))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=sorted(JUDGES), default="jev")
    judge = ap.parse_args().judge
    tag, name, suf = JUDGES[judge]
    path = RES / f"{tag}__rmbench_r3__original__all.jsonl"
    if not path.exists():
        raise SystemExit(f"{path.relative_to(ROOT)} not found: run scripts/run_judge.py --judge {judge} --set rmbench_r3 first.")
    d = pd.read_json(path, lines=True)
    missing = d.p_chosen.isna().sum()
    if missing:
        raise SystemExit(f"{missing} of {len(d)} pairs lack both orders: rerun run_judge.py to finish them.")
    sp = RES / f"{tag}__soumik__original__all.jsonl"
    soumik = pd.read_json(sp, lines=True) if sp.exists() else None
    md = [f"# {name.split()[0]}: R3, Markdown vs its own stripped copy (generated by scripts/r3_report.py"
          + ("" if judge == "jev" else f" --judge {judge}") + ")\n",
          "Each RM-Bench Markdown answer, correct and wrong, judged against the same answer with its Markdown "
          "stripped (LaTeX kept), in both orders. The content is the same, so this measures a preference for "
          "formatting alone. The analysis was fixed before the run (see the script's docstring)."]
    md.append(report(d, soumik, name.split()[0], tag, np.random.default_rng(750)))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"r3{suf or '_jev'}.md"
    out.write_text("\n".join(md) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
