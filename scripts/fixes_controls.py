"""Controls for the fixes stage, added after the Nov 11 audit (no API calls).

scripts/fixes_jev.py asks whether style-aware fixes cut escalations. This
script asks whether those results mean what they seem to mean:

  composition   where the accepted verdicts and the confident errors come
                from, by domain (pooled numbers can be one domain's story);
  cross-fit     the matched comparison on all 1,327 prompts instead of one
                frozen 40/60 split: temperatures fitted on 4 folds, applied to
                the 5th, bootstrap CIs resampling prompts within domain;
  domain T      a temperature per domain, which uses no length or formatting
                information: the baseline a style grouping has to beat;
  placebo       the 9-cell grouping with its labels shuffled across pairs:
                what a grouping that carries no information "saves";
  leave one     the 9-cell saving with each domain left out in turn;
  domain out
  RewardBench   its length base rate (how often the correct answer is the
                longer one), and the transfer comparison again with pairs
                reweighted so the correct answer is the longer one as often
                as the shorter one. A rule that distrusts picks of the longer
                answer is rewarded by an imbalance whatever the judge does.

Everything reuses fixes_jev.py's data loading, temperature fit and matched
comparison, so the unweighted numbers agree with results/fixes/fixes_*.md.

    python scripts/fixes_controls.py                  # Jev
    python scripts/fixes_controls.py --judge kev-4b   # Kev-4B: outputs suffixed "_kev-4b"
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fixes_jev as F  # noqa: E402

TARGETS = F.TARGETS
DOMAINS = ["chat", "code", "math", "safety-refuse", "safety-response"]
N_FOLDS = 5
N_SPLITS = 50
N_SHUFFLES = 200  # RewardBench placebo
B = 1000


# --- scores -------------------------------------------------------------------

def group_score(tune, d, col):
    """Per-group temperature on `col`, fitted on `tune`, applied to `d`
    (same rule as fixes_jev.calibrate: small groups use the global temperature)."""
    T_glob = F.fit_T(tune.z.to_numpy(), tune.right.to_numpy())
    Ts = {g: F.fit_T(s.z.to_numpy(), s.right.to_numpy()) if len(s) >= F.MIN_GROUP else T_glob
          for g, s in tune.groupby(col)}
    T = d[col].map(Ts).fillna(T_glob).to_numpy()
    return 1 / (1 + np.exp(-d.z.to_numpy() / T))


def min_escalation_w(score, wrong, ok, weight, target):
    """fixes_jev.min_escalation with pair weights (all weights 1 gives the same number)."""
    s, w, wt = score[ok], wrong[ok], weight[ok]
    order = np.argsort(-s, kind="stable")
    s, w, wt = s[order], w[order], wt[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    k = np.cumsum(wt)[ends]
    err = np.cumsum(w * wt)[ends] / k
    good = k[err <= target]
    return 1 - (good.max() if len(good) else 0) / weight.sum()


def stratified_split(d, rs, share=0.4):
    """A random tune mask: `share` of the prompts of every domain."""
    ids = np.concatenate([rs.choice(v, round(share * len(v)), replace=False)
                          for v in (np.unique(d.prompt_id[d.domain == dom]) for dom in sorted(d.domain.unique()))])
    return d.prompt_id.isin(ids).to_numpy()


def fmt_ci(est, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return f"{100 * est:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


# --- 1. composition -------------------------------------------------------------

def composition(d):
    q, wrong, ok = d.q.to_numpy(), 1 - d.right.to_numpy(), ~d.tie.to_numpy()
    n_dom = d.groupby("domain").size()
    lines = ["\n### Where the accepted verdicts come from (original inputs, all 11,943 pairs, raw q)\n",
             "Threshold = the lowest one that keeps accepted error under the target on these pairs. "
             "\"Share\" = that domain's part of the accepted verdicts; \"accepted\" = the part of the domain's own pairs that is accepted.\n",
             "| target | accepted overall | " + " | ".join(f"{dom}: share / accepted" for dom in DOMAINS) + " |",
             "|---|---|" + "---|" * len(DOMAINS)]
    for t in TARGETS:
        cands = np.unique(q[ok])
        th = min(c for c in cands if wrong[ok & (q >= c)].sum() / (ok & (q >= c)).sum() <= t)
        acc = d[ok & (q >= th)]
        by = acc.groupby("domain").size().reindex(DOMAINS, fill_value=0)
        lines.append(f"| {100 * t:.0f}% | {100 * len(acc) / len(d):.1f}% | "
                     + " | ".join(f"{100 * by[dom] / len(acc):.0f}% / {100 * by[dom] / n_dom[dom]:.0f}%" for dom in DOMAINS) + " |")
    conf = d[(d.q >= 0.9) & ok]
    w = conf[conf.right < 1]
    lines += ["\n### Wrong verdicts at q ≥ 0.9, by domain and by length of the picked answer (original inputs)\n",
              "| domain | q ≥ 0.9 pairs | wrong | picked longer | picked shorter | similar length | prompts holding them |",
              "|---|---|---|---|---|---|---|"]
    for dom in DOMAINS + ["all"]:
        c, x = (conf, w) if dom == "all" else (conf[conf.domain == dom], w[w.domain == dom])
        lines.append(f"| {dom} | {len(c)} | {len(x)} ({100 * len(x) / max(len(c), 1):.1f}%) | "
                     + " | ".join(str((x.g_len == g).sum()) for g in ("longer", "shorter", "similar"))
                     + f" | {x.prompt_id.nunique()} |")
    return "\n".join(lines)


# --- 2. cross-fit ---------------------------------------------------------------

CROSS = {"per-group T, 9 cells": "g_cell", "per-group T, risky vs not (2)": "g_risky",
         "per-domain T (no style feature)": "domain"}


def cross_fit(d, rng):
    """Out-of-fold scores for every pair, then the matched comparison on all pairs."""
    fold = {}
    for dom in sorted(d.domain.unique()):
        ids = rng.permutation(np.unique(d.prompt_id[d.domain == dom]))
        fold.update({p: i % N_FOLDS for i, p in enumerate(ids)})
    f = d.prompt_id.map(fold).to_numpy()
    scores = {name: np.zeros(len(d)) for name in CROSS}
    for k in range(N_FOLDS):
        for name, col in CROSS.items():
            scores[name][f == k] = group_score(d[f != k], d[f == k], col)
    q, wrong, ok = d.q.to_numpy(), 1 - d.right.to_numpy(), ~d.tie.to_numpy()
    prompts = d.prompt_id.to_numpy()
    by_dom = [np.unique(prompts[d.domain.to_numpy() == dom]) for dom in sorted(d.domain.unique())]
    idx_of = pd.Series(np.arange(len(d))).groupby(prompts).apply(np.array).to_dict()
    draws = [np.concatenate([idx_of[p] for p in np.concatenate([rng.choice(v, len(v)) for v in by_dom])])
             for _ in range(B)]
    lines = [f"\n### Cross-fit matched comparison (original inputs, all 1,327 prompts, {N_FOLDS} folds by prompt)\n",
             "Escalations at the same accepted error, vs raw q, with 95% CIs resampling prompts within domain. "
             "Every pair is scored by temperatures fitted on the other folds.\n",
             "| target | raw q: escalated | " + " | ".join(CROSS) + " |", "|---|---|" + "---|" * len(CROSS)]
    for t in TARGETS:
        base = F.min_escalation(q, wrong, ok, t)
        base_d = np.array([F.min_escalation(q[i], wrong[i], ok[i], t) for i in draws])
        cells = []
        for name, sc in scores.items():
            dd = np.array([F.min_escalation(sc[i], wrong[i], ok[i], t) for i in draws]) - base_d
            cells.append(fmt_ci(F.min_escalation(sc, wrong, ok, t) - base, dd))
        lines.append(f"| {100 * t:.0f}% | {100 * base:.1f}% | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --- 3. repeated splits: placebo and leave one domain out -------------------------

def split_controls(d, rng):
    def diffs(dd, cols):
        """Matched escalation vs raw q on the test part of one split, per score."""
        is_tune = stratified_split(dd, rng)
        tu, te = dd[is_tune], dd[~is_tune]
        q, wrong, ok = te.q.to_numpy(), 1 - te.right.to_numpy(), ~te.tie.to_numpy()
        out = {}
        for name, col in cols.items():
            sc = group_score(tu, te, col)
            for t in TARGETS:
                out[(name, t)] = F.min_escalation(sc, wrong, ok, t) - F.min_escalation(q, wrong, ok, t)
        return out

    rows = []
    for _ in range(N_SPLITS):
        dd = d.assign(g_shuffled=rng.permutation(d.g_cell.to_numpy()))
        rows.append(diffs(dd, {"9 cells": "g_cell", "risky vs not": "g_risky", "domain": "domain",
                               "9 cells, labels shuffled (placebo)": "g_shuffled"}))
    r = pd.DataFrame(rows)

    def cell(v):
        return f"{100 * v.mean():+.1f} [{100 * v.quantile(.05):+.1f}, {100 * v.quantile(.95):+.1f}], fewer in {100 * (v < 0).mean():.0f}%"

    names = list(dict.fromkeys(k[0] for k in r.columns))
    lines = [f"\n### {N_SPLITS} random 40/60 prompt splits (original inputs): matched escalation vs raw q\n",
             "Mean over splits [5th, 95th percentile]. The splits reuse the same prompts, so this shows consistency, "
             "not independent replications; the cross-fit CIs above are the uncertainty to quote.\n",
             "| target | " + " | ".join(f"T by {n}" for n in names) + " |", "|---|" + "---|" * len(names)]
    for t in TARGETS:
        lines.append(f"| {100 * t:.0f}% | " + " | ".join(cell(r[(n, t)]) for n in names) + " |")

    lines += [f"\n### Leave one domain out ({N_SPLITS} random splits each, original inputs): per-group T (9 cells) vs raw q\n",
              "| domain left out | prompts left | " + " | ".join(f"{100 * t:.0f}%" for t in TARGETS) + " |",
              "|---|---|" + "---|" * len(TARGETS)]
    for dom in DOMAINS:
        dd = d[d.domain != dom]
        lo = pd.DataFrame([diffs(dd, {"9 cells": "g_cell"}) for _ in range(N_SPLITS)])
        lines.append(f"| {dom} | {dd.prompt_id.nunique()} | " + " | ".join(cell(lo[("9 cells", t)]) for t in TARGETS) + " |")
    return "\n".join(lines)


# --- 4. RewardBench base rate ---------------------------------------------------

def rewardbench(tune, rng):
    rb = F.load("rewardbench", "original")
    rb, _, _, _ = F.calibrate(tune, rb)
    ratio = rb.w_c / np.maximum(rb.w_r, 1)
    truth = np.where(ratio > 1.2, "longer", np.where(ratio < 1 / 1.2, "shorter", "similar"))
    n_long, n_short = (truth == "longer").sum(), (truth == "shorter").sum()
    # Reweight so the correct answer is the longer one as often as the shorter one.
    half = (n_long + n_short) / 2
    w_bal = np.where(truth == "longer", half / n_long, np.where(truth == "shorter", half / n_short, 1.0))
    q, wrong, ok = rb.q.to_numpy(), 1 - rb.right.to_numpy(), ~rb.tie.to_numpy()
    scores = {k: v for k, v in F.matched_scores(rb).items() if not k.startswith("raw")}
    name = F.NAME.split()[0]

    def acc(mask, w):
        return 100 * np.average(rb.right[mask], weights=w[mask])

    ones = np.ones(len(rb))
    longer, shorter = (rb.g_len == "longer").to_numpy(), (rb.g_len == "shorter").to_numpy()
    lines = ["\n### RewardBench: length base rate and a rebalanced comparison\n",
             f"In these {len(rb):,} pairs the correct answer is the longer one (1.2× words) in {100 * n_long / len(rb):.1f}%, "
             f"the shorter one in {100 * n_short / len(rb):.1f}% and of similar length in "
             f"{100 * (1 - (n_long + n_short) / len(rb)):.1f}% (RM-Bench: one third each, by design). "
             f"So a pick of the longer answer is wrong more often here for any imperfect judge.\n",
             f"| pairs weighted | {name} right when it picks the longer answer | when it picks the shorter one |",
             "|---|---|---|",
             f"| as they are | {acc(longer, ones):.1f}% | {acc(shorter, ones):.1f}% |",
             f"| rebalanced (correct answer longer as often as shorter) | {acc(longer, w_bal):.1f}% | {acc(shorter, w_bal):.1f}% |",
             "\nMatched comparison (temperatures from RM-Bench tune), escalations vs raw q with 95% CIs resampling pairs:\n",
             "| target | pairs weighted | raw q: escalated | " + " | ".join(scores) + " |",
             "|---|---|---|" + "---|" * len(scores)]
    draws = [rng.integers(0, len(rb), len(rb)) for _ in range(B)]
    for t in TARGETS:
        for label, w in (("as they are", ones), ("rebalanced", w_bal)):
            base = min_escalation_w(q, wrong, ok, w, t)
            base_d = np.array([min_escalation_w(q[i], wrong[i], ok[i], w[i], t) for i in draws])
            cells = []
            for sc in scores.values():
                ok_s = ok & (sc >= 0)
                dd = np.array([min_escalation_w(sc[i], wrong[i], ok_s[i], w[i], t) for i in draws]) - base_d
                cells.append(fmt_ci(min_escalation_w(sc, wrong, ok_s, w, t) - base, dd))
            lines.append(f"| {100 * t:.0f}% | {label} | {100 * base:.1f}% | " + " | ".join(cells) + " |")

    # Placebo: the 9-cell labels shuffled across RewardBench pairs.
    lines += [f"\nPlacebo (per-group T, 9 cells, labels shuffled across pairs, {N_SHUFFLES} shuffles, pairs as they are):\n",
              "| target | observed | placebo mean | placebo minimum | shuffles at or below observed |", "|---|---|---|---|---|"]
    T_glob = F.fit_T(tune.z.to_numpy(), tune.right.to_numpy())
    Ts = {g: F.fit_T(s.z.to_numpy(), s.right.to_numpy()) if len(s) >= F.MIN_GROUP else T_glob
          for g, s in tune.groupby("g_cell")}
    z, cells_rb = rb.z.to_numpy(), rb.g_cell.map(Ts).fillna(T_glob).to_numpy()
    shuffled = [1 / (1 + np.exp(-z / rng.permutation(cells_rb))) for _ in range(N_SHUFFLES)]
    for t in TARGETS:
        base = F.min_escalation(q, wrong, ok, t)
        obs = F.min_escalation(scores["per-group T, 9 cells"], wrong, ok, t) - base
        pl = np.array([F.min_escalation(s, wrong, ok, t) for s in shuffled]) - base
        lines.append(f"| {100 * t:.0f}% | {100 * obs:+.1f} | {100 * pl.mean():+.1f} | {100 * pl.min():+.1f} | "
                     f"{(pl <= obs).sum()} of {N_SHUFFLES} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=sorted(F.JUDGES), default="jev")
    F.configure(ap.parse_args().judge)
    F.OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1111)
    flag = "" if not F.SUF else " --judge kev-4b"
    d = F.load("rmbench", "original")
    md = [f"# {F.NAME.split()[0]} fixes: controls (generated by scripts/fixes_controls.py{flag})\n",
          "Checks on how to read results/fixes/fixes" + (F.SUF or "_jev") + ".md. Same data, groups, temperature fit and "
          "matched comparison as scripts/fixes_jev.py; negative numbers are fewer escalations than raw q."]
    md.append(composition(d))
    md.append(cross_fit(d, rng))
    md.append(split_controls(d, rng))
    md.append(rewardbench(d[d.split == "tune"], rng))
    out = F.OUT / ("controls_jev.md" if not F.SUF else f"controls{F.SUF}.md")
    out.write_text("\n".join(md) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
