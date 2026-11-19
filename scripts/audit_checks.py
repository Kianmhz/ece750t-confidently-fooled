"""Four checks from the Nov 10-11 audits that the report cites (no API calls).

  tie-break     Jev gives probabilities to 2 decimals, so q comes in steps of
                0.005 and the matched comparison has to accept or escalate a
                whole step at once. Any score that splits those steps, as a
                per-group temperature does, can look better for that reason
                alone. The control is raw q with a random order inside each
                step. It runs on the same folds, bootstrap draws and splits as
                scripts/fixes_controls.py, so its 9-cell columns repeat that
                report's numbers exactly.
  by domain     the share of each domain's hard-normal gap that stripping
                Markdown closes, with 95% CIs resampling prompts.
  ECE splits    calibration error of the "picked the more formatted answer"
                group (5.2 -> 3.7 on the frozen split) over the 50 random
                splits of fixes_jev.py's robustness table, the same splits.
  near twins    RM-Bench prompts that share 80% or more of their words with a
                prompt on the other side of the frozen 40/60 split, and the
                frozen-split matched comparison again without the test prompts
                that have such a twin in tune.

    python scripts/audit_checks.py                  # Jev
    python scripts/audit_checks.py --judge kev-4b   # Kev-4B
"""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fixes_controls as C  # noqa: E402
import fixes_jev as F  # noqa: E402
from fixes_jev import data  # noqa: E402

TARGETS = F.TARGETS
EPS = 1e-7  # far below the finest q step (Kev: 5e-5), so the tie-break only reorders within a step
N_JITTER = 50  # tie-break draws averaged for each point estimate
TYPES = ["hard", "normal", "easy"]


def tie_break(q, rs):
    return q + rs.uniform(0, EPS, len(q))


# --- 1. tie-break control -------------------------------------------------------

def tie_break_control(d):
    """Same rng stream as fixes_controls.main (seed 1111): cross-fit folds and
    draws, then the 50 splits. Tie-breaks use their own generator."""
    rng, rs = np.random.default_rng(1111), np.random.default_rng(2026)
    q, wrong, ok = d.q.to_numpy(), 1 - d.right.to_numpy(), ~d.tie.to_numpy()
    me = F.min_escalation

    # cross-fit (as fixes_controls.cross_fit)
    fold = {}
    for dom in sorted(d.domain.unique()):
        ids = rng.permutation(np.unique(d.prompt_id[d.domain == dom]))
        fold.update({p: i % C.N_FOLDS for i, p in enumerate(ids)})
    f = d.prompt_id.map(fold).to_numpy()
    cell = np.zeros(len(d))
    for k in range(C.N_FOLDS):
        cell[f == k] = C.group_score(d[f != k], d[f == k], "g_cell")
    prompts = d.prompt_id.to_numpy()
    by_dom = [np.unique(prompts[d.domain.to_numpy() == dom]) for dom in sorted(d.domain.unique())]
    idx_of = pd.Series(np.arange(len(d))).groupby(prompts).apply(np.array).to_dict()
    draws = [np.concatenate([idx_of[p] for p in np.concatenate([rng.choice(v, len(v)) for v in by_dom])])
             for _ in range(C.B)]

    lines = ["\n### Tie-break control, cross-fit matched comparison (original inputs, all 1,327 prompts)\n",
             f"Escalations at the same accepted error, vs raw q, with 95% CIs resampling prompts within domain "
             f"(the folds and draws of controls{F.SUF or '_jev'}.md). \"Raw q, random tie-break\" orders the pairs "
             f"inside each q step at random: the point estimate is the mean of {N_JITTER} tie-breaks, and each "
             "bootstrap draw gets its own. The last column is what the 9-cell temperature saves beyond that.\n",
             "| target | raw q: escalated | raw q, random tie-break | per-group T, 9 cells | 9 cells vs random tie-break |",
             "|---|---|---|---|---|"]
    for t in TARGETS:
        base = me(q, wrong, ok, t)
        jit = np.mean([me(tie_break(q, rs), wrong, ok, t) for _ in range(N_JITTER)]) - base
        c = me(cell, wrong, ok, t) - base
        dj, dc = [], []
        for i in draws:
            b = me(q[i], wrong[i], ok[i], t)
            j = me(tie_break(q[i], rs), wrong[i], ok[i], t)
            x = me(cell[i], wrong[i], ok[i], t)
            dj.append(j - b)
            dc.append(x - b)
        dj, dc = np.array(dj), np.array(dc)
        lines.append(f"| {100 * t:.0f}% | {100 * base:.1f}% | {C.fmt_ci(jit, dj)} | {C.fmt_ci(c, dc)} | "
                     f"{C.fmt_ci(c - jit, dc - dj)} |")

    # 50 splits (as fixes_controls.split_controls)
    rows = []
    for _ in range(C.N_SPLITS):
        dd = d.assign(g_shuffled=rng.permutation(d.g_cell.to_numpy()))
        is_tune = C.stratified_split(dd, rng)
        tu, te = dd[is_tune], dd[~is_tune]
        qt, wt, ot = te.q.to_numpy(), 1 - te.right.to_numpy(), ~te.tie.to_numpy()
        sc = C.group_score(tu, te, "g_cell")
        row = {}
        for t in TARGETS:
            b = me(qt, wt, ot, t)
            row[("cell", t)] = me(sc, wt, ot, t) - b
            row[("jit", t)] = np.mean([me(tie_break(qt, rs), wt, ot, t) for _ in range(10)]) - b
        rows.append(row)
    r = pd.DataFrame(rows)

    def cellfmt(v):
        return (f"{100 * v.mean():+.1f} [{100 * v.quantile(.05):+.1f}, {100 * v.quantile(.95):+.1f}], "
                f"fewer in {100 * (v < 0).mean():.0f}%")

    lines += [f"\n### Tie-break control over the {C.N_SPLITS} random 40/60 splits of controls{F.SUF or '_jev'}.md\n",
              "Mean over splits [5th, 95th percentile]; the tie-break is averaged over 10 draws per split.\n",
              "| target | raw q, random tie-break | T by 9 cells | 9 cells vs random tie-break |", "|---|---|---|---|"]
    for t in TARGETS:
        lines.append(f"| {100 * t:.0f}% | {cellfmt(r[('jit', t)])} | {cellfmt(r[('cell', t)])} | "
                     f"{cellfmt(r[('cell', t)] - r[('jit', t)])} |")
    return "\n".join(lines)


# --- 2. normalizing, by domain ----------------------------------------------------

def gap_closed_by_domain():
    rs = np.random.default_rng(750)
    acc = {}
    for v in ("original", "normalized", "normalized_latex"):
        d = pd.read_json(F.RES / f"{F.TAG}__rmbench__{v}__all.jsonl", lines=True)
        d["acc_j"] = (F.credit(d.p_chosen_cA) + F.credit(d.p_chosen_cB)) / 2
        acc[v] = d.groupby(["domain", "prompt_id", "pair_type"]).acc_j.mean().unstack()[TYPES] * 100
    lines = ["\n### Share of the hard–normal gap closed by stripping Markdown, by domain (per judgment, all prompts)\n",
             "Gap = normal minus hard accuracy. Share closed = (gain on hard minus gain on normal) / original gap, "
             "paired by prompt; 95% CIs resample prompts (2,000 draws). Matches the by-domain table in "
             f"results/diagnosis/diagnosis{F.SUF or '_jev'}.md.\n",
             "| domain | prompts | original gap | LaTeX kept: gap | LaTeX kept: share closed | LaTeX converted: gap | LaTeX converted: share closed |",
             "|---|---|---|---|---|---|---|"]
    for dom in C.DOMAINS:
        o = acc["original"].loc[dom]
        cells = []
        for v in ("normalized", "normalized_latex"):
            n = acc[v].loc[dom].reindex(o.index)
            g0 = o.normal - o.hard
            g1 = n.normal - n.hard
            if abs(g0.mean()) < 2:  # under 2 points there is no gap to speak of; the ratio is noise
                cells += [f"{g1.mean():.1f}", "no gap to close"]
                continue
            share = 1 - g1.mean() / g0.mean()
            bs = []
            for _ in range(2000):
                i = rs.integers(0, len(o), len(o))
                bs.append(1 - g1.to_numpy()[i].mean() / g0.to_numpy()[i].mean())
            lo, hi = (int(round(100 * x)) for x in np.percentile(bs, [2.5, 97.5]))
            cells += [f"{g1.mean():.1f}", f"{int(round(100 * share))}% [{lo}, {hi}]"]
        lines.append(f"| {dom} | {len(o)} | {(o.normal - o.hard).mean():.1f} | " + " | ".join(cells) + " |")
    lines.append("\nWhere the original gap is under 2 points the share is not shown: the ratio is noise there.")
    return "\n".join(lines)


# --- 3. formatted-group ECE over the robustness splits ------------------------------

def formatted_ece_splits(d, n_splits=50):
    """The splits of fixes_jev.repeated_splits (seed 12345, same order), so the
    numbers sit beside that report's robustness table."""
    by_dom = {dom: np.unique(d.prompt_id[d.domain == dom]) for dom in d.domain.unique()}
    rs = np.random.default_rng(12345)
    methods = {"raw q": "q", "global T": "p_global", "T by cell (9)": "p_cell", "T by formatting (3)": "p_fmt"}
    rows = []
    for _ in range(n_splits):
        tune_ids = np.concatenate([rs.choice(v, round(0.4 * len(v)), replace=False) for v in by_dom.values()])
        is_tune = d.prompt_id.isin(tune_ids)
        dd, _, _, _ = F.calibrate(d[is_tune], d)
        g = dd[~is_tune & (dd.g_fmt == "more formatted")]
        rows.append({m: F.ece(g[c].to_numpy(), g.right.to_numpy()) for m, c in methods.items()})
    r = pd.DataFrame(rows)
    tu = d[d.split == "tune"]
    fr, _, _, _ = F.calibrate(tu, d)
    fg = fr[(fr.split == "test") & (fr.g_fmt == "more formatted")]
    lines = [f"\n### ECE of the \"picked the more formatted answer\" group over {n_splits} random 40/60 splits (original inputs)\n",
             f"The splits of the robustness table in fixes{F.SUF or '_jev'}.md. Points; mean [5th, 95th percentile]; "
             "\"beats\" = share of splits with a lower ECE than that method. The frozen-split column repeats the "
             f"calibration table in fixes{F.SUF or '_jev'}.md.\n",
             "| method | frozen split | 50 splits | beats raw q | beats global T |", "|---|---|---|---|---|"]
    for m, c in methods.items():
        v = r[m]
        beats = [f"{100 * (v < r[b]).mean():.0f}%" if b != m else "—" for b in ("raw q", "global T")]
        lines.append(f"| {m} | {100 * F.ece(fg[c].to_numpy(), fg.right.to_numpy()):.1f} | "
                     f"{100 * v.mean():.1f} [{100 * v.quantile(.05):.1f}, {100 * v.quantile(.95):.1f}] | " + " | ".join(beats) + " |")
    return "\n".join(lines)


# --- 4. near-identical prompts across the split -----------------------------------

def near_twins(d):
    rm = data.load_rmbench()
    split = data.load_split()
    tune = set(split["tune"])
    toks = {x["id"]: frozenset(re.findall(r"\w+", x["prompt"].lower())) for x in rm}
    by = defaultdict(list)
    for x in rm:
        by[x["domain"]].append(x["id"])
    crossing = defaultdict(int)
    twinned = set()  # test prompts with a twin in tune
    for dom, ids in by.items():
        for i in range(len(ids)):
            a = toks[ids[i]]
            for j in range(i + 1, len(ids)):
                b = toks[ids[j]]
                if not a or not b or min(len(a), len(b)) / max(len(a), len(b)) < 0.8:
                    continue
                if len(a & b) / len(a | b) >= 0.8 and ((ids[i] in tune) != (ids[j] in tune)):
                    crossing[dom] += 1
                    twinned.add(ids[j] if ids[i] in tune else ids[i])
    n_test = d[d.split == "test"].groupby("domain").prompt_id.nunique()
    lines = ["\n### Near-identical prompts across the frozen 40/60 split\n",
             "Two prompts are twins if they are in the same domain, their word sets differ in size by under 20% "
             "and share 80% or more of their words (Jaccard). Judge-independent: it depends only on the prompts and the split.\n",
             "| domain | twin pairs across the split | test prompts with a twin in tune |", "|---|---|---|"]
    tw_dom = pd.Series({p: x["domain"] for x in rm for p in [x["id"]] if p in twinned}).value_counts()
    for dom in C.DOMAINS:
        lines.append(f"| {dom} | {crossing.get(dom, 0)} | {tw_dom.get(dom, 0)} of {n_test[dom]} |")
    lines.append(f"| all | {sum(crossing.values())} | {len(twinned)} of {n_test.sum()} |")

    tu = d[d.split == "tune"]
    dd, _, _, _ = F.calibrate(tu, d)
    lines += ["\nFrozen-split matched comparison (temperatures from the full tune split), escalations vs raw q, "
              "on all test prompts and without the test prompts that have a twin in tune. The \"all\" rows repeat the "
              f"matched table in fixes{F.SUF or '_jev'}.md, whose frozen-split CIs are several points wide.\n",
              "| target | test prompts | raw q: escalated | per-group T, 9 cells | fixed gate |", "|---|---|---|---|---|"]
    for t in TARGETS:
        for label, te in (("all", dd[dd.split == "test"]), ("without twins", dd[(dd.split == "test") & ~dd.prompt_id.isin(twinned)])):
            sc = F.matched_scores(te)
            q, wrong, ok = te.q.to_numpy(), 1 - te.right.to_numpy(), ~te.tie.to_numpy()
            base = F.min_escalation(q, wrong, ok, t)
            c = F.min_escalation(sc["per-group T, 9 cells"], wrong, ok, t) - base
            g = sc["fixed gate"]
            gate = F.min_escalation(g, wrong, ok & (g >= 0), t) - base
            lines.append(f"| {100 * t:.0f}% | {label} ({te.prompt_id.nunique()}) | {100 * base:.1f}% | "
                         f"{100 * c:+.1f} | {100 * gate:+.1f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=sorted(F.JUDGES), default="jev")
    F.configure(ap.parse_args().judge)
    flag = "" if not F.SUF else " --judge kev-4b"
    d = F.load("rmbench", "original")
    md = [f"# {F.NAME.split()[0]}: audit checks (generated by scripts/audit_checks.py{flag})\n",
          "Four checks from the Nov 10–11 audits, recomputed from the committed results files so the report can "
          "cite them from the repo. Negative escalation numbers are fewer escalations than raw q."]
    md.append(tie_break_control(d))
    md.append(gap_closed_by_domain())
    md.append(formatted_ece_splits(d))
    md.append(near_twins(d))
    out = F.OUT / ("audit_checks_jev.md" if not F.SUF else f"audit_checks{F.SUF}.md")
    out.write_text("\n".join(md) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
