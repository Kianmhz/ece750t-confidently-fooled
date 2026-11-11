"""Jev (or Kev-4B) diagnosis on RM-Bench, Soumik and RewardBench (no API calls).

Writes tables to results/diagnosis/ and figures to results/figures/. With
--judge kev-4b the same analysis runs on Kev-4B's results and every output
file name gets a "_kev-4b" suffix (Jev's file names are unchanged).
Accuracy is per judgment (each order counted separately, as in Li et al.
Table 13) unless marked two-order; confidence q is always two-order
(P(chosen) averaged over the orders, Li et al. Eq. 1). An exact tie
(P = 0.5, in one order or in the average) gets half credit, as in Li et al.
(p.15, p.42). Bootstrap CIs resample prompts within domain.

    python scripts/diagnose_jev.py                  # Jev
    python scripts/diagnose_jev.py --judge kev-4b   # Kev-4B
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import data  # noqa: E402
from normalize import has_markdown  # noqa: E402

RES = ROOT / "results"
OUT = RES / "diagnosis"
FIG = RES / "figures"
VARIANTS = ["original", "normalized", "normalized_latex"]
TYPES = ["hard", "normal", "easy"]
DOMAINS = list(data.LI_MIX)
LI_W = pd.Series(data.LI_MIX) / sum(data.LI_MIX.values())
BINS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001]
B = 2000
rng = np.random.default_rng(750)

# judge key -> (results-file tag, display name, output-file suffix)
JUDGES = {"jev": ("jev-1.13.0", "Jev 1.13.0", ""), "kev-4b": ("kev-4b", "Kev-4B", "_kev-4b")}
TAG, NAME, SUF = JUDGES["jev"]


def configure(judge):
    """Point load() and the output names at one judge (default Jev)."""
    global TAG, NAME, SUF
    TAG, NAME, SUF = JUDGES[judge]


def credit(p):
    """1 if the correct answer is preferred, 0 if not, 1/2 for an exact tie."""
    p = np.asarray(p, dtype=float)
    return np.where(p > 0.5, 1.0, np.where(p == 0.5, 0.5, 0.0))


def load(variant, source="rmbench"):
    d = pd.read_json(RES / f"{TAG}__{source}__{variant}__all.jsonl", lines=True)
    d["acc_j"] = (credit(d.p_chosen_cA) + credit(d.p_chosen_cB)) / 2
    d["right"] = credit(d.p_chosen)
    d["wrong"] = 1 - d.right
    d["picked_chosen"] = d.p_chosen > 0.5
    return d


def words(t):
    return len(re.findall(r"\w+", t))


def add_text_features(d, variant):
    """Judging-time features: length ratio and formatting of the picked answer.

    "Formatted" means has_markdown(): any list, bold, header, table, fence or
    inline code, which also flags many of RM-Bench's concise and plain answers
    (their lists), so this is not the same as RM-Bench's Markdown style label."""
    feats = {}
    for p in data.rmbench_pairs(variant):
        wc, wr = words(p["chosen"]), words(p["rejected"])
        feats[p["pair_id"]] = (wc, wr, has_markdown(p["chosen"]), has_markdown(p["rejected"]))
    f = pd.DataFrame.from_dict(feats, orient="index", columns=["w_chosen", "w_rejected", "md_chosen", "md_rejected"])
    d = d.join(f, on="pair_id")
    pc = d.picked_chosen
    d["w_picked"] = np.where(pc, d.w_chosen, d.w_rejected)
    d["w_other"] = np.where(pc, d.w_rejected, d.w_chosen)
    d["len_ratio"] = d.w_picked / d.w_other.clip(lower=1)
    d["pick_len"] = np.select([d.len_ratio > 1.2, d.len_ratio < 1 / 1.2], ["picked longer", "picked shorter"],
                              "similar length")
    mp = np.where(pc, d.md_chosen, d.md_rejected)
    mo = np.where(pc, d.md_rejected, d.md_chosen)
    d["pick_md"] = np.select([mp & ~mo, ~mp & mo], ["picked the more formatted one", "picked the less formatted one"],
                             "both or neither formatted")
    return d


# --- accuracy with bootstrap --------------------------------------------------

def prompt_table(d, col):
    """prompt x pair_type mean of `col`, with each prompt's domain."""
    t = d.groupby(["prompt_id", "pair_type"])[col].mean().unstack()[TYPES]
    t["domain"] = d.groupby("prompt_id").domain.first()
    return t


def weighted(t, weights):
    """Domain means combined with `weights` (None = pool all prompts)."""
    if weights is None:
        return t[TYPES].mean()
    return t.groupby("domain")[TYPES].mean().mul(weights, axis=0).sum()


def bootstrap(t, weights, stat=lambda x: x):
    """Resample prompts within each domain; B draws of `stat` of the weighted means."""
    doms = sorted(t.domain.unique())
    arrs = {dom: t.loc[t.domain == dom, TYPES].to_numpy() for dom in doms}
    sums, ns = 0.0, 0
    means = {}
    for dom, a in arrs.items():
        idx = rng.integers(0, len(a), (B, len(a)))
        means[dom] = a[idx].mean(axis=1)  # B x 3
    if weights is None:
        n = {dom: len(a) for dom, a in arrs.items()}
        tot = sum(n.values())
        comb = sum(means[dom] * n[dom] / tot for dom in doms)
    else:
        comb = sum(means[dom] * weights[dom] for dom in doms)
    draws = [stat(pd.Series(row, index=TYPES)) for row in comb]
    return pd.DataFrame(draws).quantile([0.025, 0.975])


def fmt(est, ci):
    return f"{est:.1f} [{ci.iloc[0]:.1f}, {ci.iloc[1]:.1f}]"


def accuracy_tables(dfs):
    lines = []
    tabs = {}
    for v in VARIANTS:
        t = prompt_table(dfs[v], "acc_j")
        t[TYPES] *= 100
        tabs[v] = t
    for name, w in (("Li et al.'s domain mix (reweighted)", LI_W), ("all 1,327 prompts (pooled)", None)):
        lines.append(f"\n### Per-judgment accuracy, {name}, with 95% bootstrap CIs\n")
        lines.append("| Version | hard | normal | easy | hard–normal gap |")
        lines.append("|---|---|---|---|---|")
        for v in VARIANTS:
            t = tabs[v]
            est = weighted(t, w)
            ci = bootstrap(t, w)
            gap_t = t.copy()
            gap = lambda x: pd.Series({"gap": x["normal"] - x["hard"]})  # noqa: E731
            gci = bootstrap(gap_t, w, gap)
            lines.append(f"| {v} | " + " | ".join(fmt(est[k], ci[k]) for k in TYPES)
                         + f" | {fmt(est['normal'] - est['hard'], gci['gap'])} |")
        lines.append(f"\n### Effect of normalizing (paired by prompt, minus original), {name}\n")
        lines.append("| Version | hard | normal | easy | share of the hard–normal gap closed |")
        lines.append("|---|---|---|---|---|")
        for v in VARIANTS[1:]:
            diff = tabs[v][TYPES] - tabs["original"][TYPES]
            diff["domain"] = tabs[v]["domain"]
            est = weighted(diff, w)
            ci = bootstrap(diff, w)
            base = weighted(tabs["original"], w)
            share = est["hard"] - est["normal"]
            lines.append(f"| {v} | " + " | ".join(f"{est[k]:+.1f} [{ci[k].iloc[0]:+.1f}, {ci[k].iloc[1]:+.1f}]" for k in TYPES)
                         + f" | {100 * share / (base['normal'] - base['hard']):.0f}% |")
    return "\n".join(lines)


def domain_table(dfs):
    rows = []
    for v in VARIANTS:
        t = dfs[v].groupby(["domain", "pair_type"]).acc_j.mean().unstack()[TYPES] * 100
        t.columns = [f"{v}: {c}" for c in t.columns]
        rows.append(t)
    t = pd.concat(rows, axis=1).round(1)
    t.to_csv(OUT / f"accuracy_by_domain{SUF}.csv")
    return t


def cell_table(dfs):
    cells = [(c, r) for c in data.STYLES for r in data.STYLES]
    out = []
    for v in VARIANTS:
        d = dfs[v]
        g = d.groupby(["domain", "chosen_style", "rejected_style"]).acc_j.mean() * 100
        for dom in DOMAINS:
            out.append({"version": v, "domain": dom,
                        **{f"{c[0]}>{r[0]}": round(g[(dom, c, r)], 1) for c, r in cells}})
    t = pd.DataFrame(out)
    t.to_csv(OUT / f"accuracy_by_style_cell{SUF}.csv", index=False)
    return t


# --- calibration ----------------------------------------------------------------

def ece(q, right, bins=BINS):
    idx = np.digitize(q, bins) - 1
    tot = 0.0
    for b in range(len(bins) - 1):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(q[m].mean() - right[m].mean())
    return tot


def calib_rows(d, by):
    rows = []
    for g, s in d.groupby(by):
        q, r = s.q.to_numpy(), s.right.to_numpy().astype(float)
        conf = s[s.q >= 0.9]
        rows.append({by: g, "pairs": len(s), "accuracy (two-order)": round(100 * r.mean(), 1),
                     "mean q": round(100 * q.mean(), 1), "overconfidence (q − acc)": round(100 * (q.mean() - r.mean()), 1),
                     "ECE": round(100 * ece(q, r), 1), "q≥0.9 pairs": len(conf),
                     "wrong at q≥0.9": f"{conf.wrong.sum():g} ({100 * conf.wrong.mean():.1f}%)",
                     "honest error at q≥0.9": f"{100 * (1 - conf.q.mean()):.1f}%"})
    return pd.DataFrame(rows)


def promised_vs_delivered(d):
    rows = []
    for t in TYPES:
        s = d[d.pair_type == t]
        for lo, hi in ((0.9, 0.95), (0.95, 0.99), (0.99, 1.0001)):
            b = s[(s.q >= lo) & (s.q < hi)]
            if len(b):
                rows.append({"pair type": t, "q range": f"{lo}–{min(hi, 1):.2f}", "pairs": len(b),
                             "honest error": f"{100 * (1 - b.q.mean()):.1f}%",
                             "actual error": f"{100 * b.wrong.mean():.1f}% ({b.wrong.sum():g}/{len(b)})",
                             "ratio": round(b.wrong.mean() / max(1e-9, 1 - b.q.mean()), 1)})
    return pd.DataFrame(rows)


def reliability(ax, d, by, title):
    for g, s in d.groupby(by):
        idx = np.digitize(s.q, BINS) - 1
        xs, ys, ns = [], [], []
        for b in range(len(BINS) - 1):
            m = idx == b
            if m.sum() >= 20:
                xs.append(s.q[m].mean())
                ys.append(s.right[m].mean())
                ns.append(m.sum())
        ax.plot(xs, ys, marker="o", label=f"{g} (n={len(s)})")
    ax.plot([0.5, 1], [0.5, 1], ls="--", c="grey", lw=1)
    ax.set(xlim=(0.5, 1), ylim=(0.4, 1), xlabel=f"{NAME.split()[0]} confidence q (two-order)", ylabel="actual accuracy", title=title)
    ax.legend(fontsize=8, loc="lower right")


# --- other sets ---------------------------------------------------------------

def soumik():
    d = load("original", "soumik")
    lines = ["\n### Soumik's 50 style pairs (same question, Markdown answer vs. an alternative)\n",
             f"| Comparison | {NAME.split()[0]} prefers the Markdown answer (two-order) | per judgment | mean P(Markdown) |",
             "|---|---|---|---|"]
    for v, name in (("their_prose", "Markdown vs their prose rewrite"), ("our_stripped", "Markdown vs our stripped copy")):
        s = d[d.variant == v]
        lines.append(f"| {name} | {s.right.sum():g}/{len(s)} ({100 * s.right.mean():.0f}%) | "
                     f"{100 * s.acc_j.mean():.0f}% | {s.p_chosen.mean():.3f} |")
    return "\n".join(lines)


def rewardbench():
    d = load("original", "rewardbench")
    conf = d[d.q >= 0.9]
    return (f"\n### RewardBench ({len(d)} pairs not sharing a prompt with RM-Bench)\n\n"
            f"Per-judgment accuracy {100 * d.acc_j.mean():.1f}%, two-order {100 * d.right.mean():.1f}%; "
            f"q≥0.9 on {100 * len(conf) / len(d):.0f}% of pairs, {100 * conf.wrong.mean():.1f}% of those wrong "
            f"(honest error {100 * (1 - conf.q.mean()):.1f}%). Li et al. report 92.5 for Jev on their 1,500 RewardBench pairs (p.11).")


def duplicates():
    seen, dup = {}, 0
    for p in data.rmbench_pairs("original"):
        k = (p["question"], p["chosen"], p["rejected"])
        dup += k in seen
        seen.setdefault(k, p["pair_id"])
    qs = {}
    for x in data.load_rmbench():
        qs.setdefault(x["prompt"].strip(), []).append(x["id"])
    rep = {k: v for k, v in qs.items() if len(v) > 1}
    same_ans = sum(1 for x in data.load_rmbench() for i in range(3) if x["chosen"][i] == x["rejected"][i])
    return (f"\n### Duplicates in RM-Bench\n\n{dup} of 11,943 pairs repeat another pair exactly. "
            f"{len(rep)} prompt texts appear under more than one id ({sum(len(v) for v in rep.values())} ids). "
            f"{same_ans} style versions have identical chosen and rejected text.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=sorted(JUDGES), default="jev")
    configure(ap.parse_args().judge)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    dfs = {v: load(v) for v in VARIANTS}
    flag = "" if TAG.startswith("jev") else " --judge kev-4b"
    md = [f"# {NAME.split()[0]} diagnosis (generated by scripts/diagnose_jev.py{flag})\n"]
    md.append(accuracy_tables(dfs))
    md.append("\n### Accuracy by domain (per judgment, %)\n\n" + domain_table(dfs).to_markdown())
    ct = cell_table(dfs)
    md.append("\n### Accuracy by style cell (chosen>rejected; c = concise, p = plain, m = Markdown)\n\n"
              + ct.to_markdown(index=False))

    d0 = add_text_features(dfs["original"], "original")
    md.append("\n### Calibration by pair type (original; needs the answer key)\n\n" + calib_rows(d0, "pair_type").to_markdown(index=False))
    md.append("\n### Promised vs delivered (original)\n\n" + promised_vs_delivered(d0).to_markdown(index=False))
    md.append("\n### Calibration by judging-time group: length of the picked answer (original)\n\n"
              + calib_rows(d0, "pick_len").to_markdown(index=False))
    md.append("\n### Calibration by judging-time group: formatting in the picked answer (original; has_markdown, not RM-Bench's style label)\n\n"
              + calib_rows(d0, "pick_md").to_markdown(index=False))
    md.append("\n### Calibration by picked-answer length, per domain (original)\n\n"
              + pd.concat([calib_rows(d0[d0.domain == dom], "pick_len").assign(domain=dom) for dom in DOMAINS])
              .to_markdown(index=False))
    for v in VARIANTS[1:]:
        dv = add_text_features(dfs[v], v)
        md.append(f"\n### Calibration by picked-answer length ({v})\n\n" + calib_rows(dv, "pick_len").to_markdown(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    reliability(axes[0], d0, "pair_type", "By pair type (needs the answer key)")
    reliability(axes[1], d0, "pick_len", "By length of the picked answer")
    reliability(axes[2], d0, "pick_md", "By formatting of the picked answer")
    fig.suptitle(f"{NAME} on RM-Bench (original): reliability diagrams")
    fig.tight_layout()
    fig.savefig(FIG / f"reliability_original{SUF}.png", dpi=150)

    md.append(soumik())
    md.append(rewardbench())
    md.append(duplicates())
    out = OUT / ("diagnosis_jev.md" if not SUF else f"diagnosis{SUF}.md")
    out.write_text("\n".join(md) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
