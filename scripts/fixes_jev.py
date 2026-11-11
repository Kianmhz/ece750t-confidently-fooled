"""Fixes for Jev's style-dependent confidence (no API calls).

Everything is fitted on the tune split (40% of RM-Bench prompts) and scored on
the test split (60%), all 9 pairs per prompt, two-order q (Li et al. Eq. 1).
Exact ties get half credit and are never accepted.

Routing policies (accept Jev's verdict if its score clears a threshold,
otherwise escalate):
  raw         q itself. A global temperature gives the same ranking, so it
              routes identically; it only changes calibration.
  li_bound    raw q, threshold chosen so the one-sided 95% upper bound of
              the tune accepted error is under the target (Li et al. §8's
              lower-bound rule, adapted to accepted-verdict error).
  group_T     per-group temperature on logit(q). Four judging-time
              groupings: length of the picked answer (3 groups), its
              formatting (3), both crossed (9), and "risky" (picked the longer
              or the more formatted answer) vs the rest (2). The 9-cell grid
              is the main one; the others show how much the choice matters.
  gate_fixed  pre-registered style gate: if Jev picked the longer or the
              more formatted answer, accept only at q >= 0.99; otherwise
              use the tuned threshold.
  gate_tuned  same two groups, both thresholds tuned on the tune split.

Two comparisons at each target accepted-verdict error (2%, 3%, 5%):
  deployable  thresholds chosen on tune, applied to test (achieved error
              varies, because confident errors cluster within prompts);
  matched     each score's fewest escalations that keep the *test* accepted
              error under the target (an oracle threshold for every method
              alike), which compares how well the scores order the pairs.
Bootstrap CIs resample test prompts within domain.

    python scripts/fixes_jev.py                  # Jev
    python scripts/fixes_jev.py --judge kev-4b   # Kev-4B: same analysis, outputs suffixed "_kev-4b"

Kev reports q to 4 decimals (Jev to 2), so for Kev the tuned gate's
two-threshold grid uses an evenly spaced subset of MAX_CANDS observed q values
as candidates (Jev has fewer distinct values, so its grid is unchanged).
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import data  # noqa: E402
from diagnose_jev import BINS, JUDGES, credit, ece, words  # noqa: E402
from normalize import has_markdown  # noqa: E402

RES = ROOT / "results"
OUT = RES / "fixes"
FIG = RES / "figures"
TARGETS = [0.02, 0.03, 0.05]
GATE_Q = 0.99
MIN_GROUP = 200  # tune pairs a group needs for its own temperature
Q_MAX = 0.9975  # q = 1.00 is a rounded value: anything in [0.995, 1]
B = 2000
rng = np.random.default_rng(750)
POLICIES = ["raw", "li_bound", "group_T", "gate_fixed", "gate_tuned"]
MAX_CANDS = 500  # threshold candidates per side for the tuned gate's grid
TAG, NAME, SUF = JUDGES["jev"]


def configure(judge):
    global TAG, NAME, SUF
    TAG, NAME, SUF = JUDGES[judge]


# --- data ---------------------------------------------------------------------

def features(pairs):
    rows = {}
    for p in pairs:
        rows[p["pair_id"]] = (words(p["chosen"]), words(p["rejected"]),
                              has_markdown(p["chosen"]), has_markdown(p["rejected"]))
    return pd.DataFrame.from_dict(rows, orient="index", columns=["w_c", "w_r", "md_c", "md_r"])


def load(source, variant):
    d = pd.read_json(RES / f"{TAG}__{source}__{variant}__all.jsonl", lines=True)
    pairs = {"rmbench": lambda: data.rmbench_pairs(variant), "rewardbench": data.rewardbench_pairs}[source]()
    d = d.join(features(pairs), on="pair_id")
    d["right"] = credit(d.p_chosen)
    d["tie"] = d.p_chosen == 0.5
    pc = d.p_chosen > 0.5
    ratio = np.where(pc, d.w_c, d.w_r) / np.maximum(np.where(pc, d.w_r, d.w_c), 1)
    d["g_len"] = np.select([ratio > 1.2, ratio < 1 / 1.2], ["longer", "shorter"], "similar")
    mp, mo = np.where(pc, d.md_c, d.md_r), np.where(pc, d.md_r, d.md_c)
    d["g_fmt"] = np.select([mp & ~mo, ~mp & mo], ["more formatted", "less formatted"], "same formatting")
    d["g_cell"] = d.g_len + " / " + d.g_fmt
    d["risky"] = (d.g_len == "longer") | (d.g_fmt == "more formatted")
    d["g_risky"] = np.where(d.risky, "risky", "not risky")
    d["z"] = np.log(d.q.clip(0.5, Q_MAX) / (1 - d.q.clip(0.5, Q_MAX)))
    if source == "rmbench":
        split = data.load_split()
        d["split"] = np.where(d.prompt_id.isin(split["tune"]), "tune", "test")
    return d


# --- calibration --------------------------------------------------------------

def fit_T(z, y):
    """Temperature minimising the NLL of `y` (credit for the picked answer)."""
    Ts = np.exp(np.linspace(np.log(0.2), np.log(10), 600))
    s = 1 / (1 + np.exp(-np.outer(1 / Ts, z)))
    s = s.clip(1e-6, 1 - 1e-6)
    nll = -(y * np.log(s) + (1 - y) * np.log(1 - s)).mean(axis=1)
    return float(Ts[nll.argmin()])


GROUPINGS = {"cell": "g_cell", "len": "g_len", "fmt": "g_fmt", "risky": "g_risky"}


def calibrate(tune, d):
    """Global and per-group temperatures fitted on `tune`, applied to `d`.
    Adds p_global and p_<grouping> columns; returns the fitted temperatures."""
    T_glob = fit_T(tune.z.to_numpy(), tune.right.to_numpy())
    d = d.copy()
    d["p_global"] = 1 / (1 + np.exp(-d.z / T_glob))
    fitted = {"global": T_glob}
    for name, col in GROUPINGS.items():
        Ts = {}
        for g, s in tune.groupby(col):
            Ts[g] = fit_T(s.z.to_numpy(), s.right.to_numpy()) if len(s) >= MIN_GROUP else T_glob
        d[f"p_{name}"] = 1 / (1 + np.exp(-d.z / d[col].map(Ts).fillna(T_glob)))
        fitted[name] = Ts
    d["p_group"] = d.p_cell
    return d, T_glob, fitted["cell"], fitted


# --- thresholds -----------------------------------------------------------------

def upper_bound(k, n, z=1.645):
    """One-sided 95% Wilson upper bound for an error rate k/n."""
    if n == 0:
        return 1.0
    p = k / n
    c = (p + z * z / (2 * n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    return c


def best_threshold(score, wrong, accept_ok, target, bound=False):
    """Lowest threshold (most accepted) whose tune accepted error meets `target`."""
    best = np.inf
    for t in np.unique(score[accept_ok]):
        acc = accept_ok & (score >= t)
        n, k = acc.sum(), wrong[acc].sum()
        err = upper_bound(k, n) if bound else (k / n if n else 1.0)
        if n and err <= target:
            best = min(best, t)
    return best


def tune_policies(tu, target):
    """Thresholds for every policy at one target, from the tune split."""
    ok = ~tu.tie.to_numpy()
    wrong = 1 - tu.right.to_numpy()
    q, pg, risky = tu.q.to_numpy(), tu.p_group.to_numpy(), tu.risky.to_numpy()
    th = {"raw": best_threshold(q, wrong, ok, target),
          "li_bound": best_threshold(q, wrong, ok, target, bound=True),
          "group_T": best_threshold(pg, wrong, ok, target)}
    # Fixed gate: risky pairs need q >= 0.99; tune the threshold for the rest.
    gate_ok = ok & (~risky | (q >= GATE_Q))
    th["gate_fixed"] = best_threshold(q, wrong, gate_ok, target)
    # Tuned gate: grid over the two thresholds, most accepted pairs wins.
    cands = np.unique(q[ok])
    if len(cands) > MAX_CANDS:  # Kev (4-decimal q): evenly spaced subset of the observed values; Jev never gets here
        cands = cands[np.linspace(0, len(cands) - 1, MAX_CANDS).round().astype(int)]
    best, arg = -1, (np.inf, np.inf)
    for tr in cands:
        acc_r = ok & risky & (q >= tr)
        for ts in cands:
            acc = acc_r | (ok & ~risky & (q >= ts))
            n = acc.sum()
            if n > best and n and wrong[acc].sum() / n <= target:
                best, arg = n, (tr, ts)
    th["gate_tuned"] = arg
    return th


def accepted(d, policy, th):
    ok = ~d.tie
    if policy in ("raw", "li_bound"):
        return ok & (d.q >= th)
    if policy == "group_T":
        return ok & (d.p_group >= th)
    if policy == "gate_fixed":
        return ok & np.where(d.risky, d.q >= max(GATE_Q, th), d.q >= th)
    tr, ts = th
    return ok & np.where(d.risky, d.q >= tr, d.q >= ts)


def stats(d, acc):
    n = len(d)
    k = acc.sum()
    return {"escalated": 1 - k / n, "accepted error": (1 - d.right[acc]).sum() / max(k, 1)}


def bootstrap_diff(te, acc_a, acc_b):
    """CI for escalation(a) - escalation(b) on test, resampling prompts within domain."""
    t = pd.DataFrame({"prompt": te.prompt_id, "domain": te.domain, "a": acc_a.astype(float), "b": acc_b.astype(float)})
    per = t.groupby("prompt").agg(domain=("domain", "first"), a=("a", "sum"), b=("b", "sum"), n=("a", "size"))
    draws = []
    groups = [g for _, g in per.groupby("domain")]
    arrs = [(g[["a", "b", "n"]].to_numpy()) for g in groups]
    for _ in range(B):
        s = np.vstack([a[rng.integers(0, len(a), len(a))] for a in arrs])
        draws.append((s[:, 2].sum() - s[:, 0].sum()) / s[:, 2].sum() - (s[:, 2].sum() - s[:, 1].sum()) / s[:, 2].sum())
    return np.percentile(draws, [2.5, 97.5])


# --- reporting ------------------------------------------------------------------

def fmt_th(t):
    if isinstance(t, tuple):
        return f"{t[0]:.3f} / {t[1]:.3f}"
    return f"{t:.3f}" if np.isfinite(t) else "none"


def routing_table(tu, te, label):
    """Deployable comparison: thresholds from tune, scored on test."""
    lines = [f"\n### Deployable routing on the test split ({label}): thresholds from tune\n",
             "| target | policy | threshold(s) | test escalated | test accepted error | escalation vs raw [95% CI] |",
             "|---|---|---|---|---|---|"]
    rows = []
    for target in TARGETS:
        th = tune_policies(tu, target)
        acc_raw = accepted(te, "raw", th["raw"])
        for pol in POLICIES:
            acc = accepted(te, pol, th[pol])
            s = stats(te, acc)
            diff = s["escalated"] - stats(te, acc_raw)["escalated"]
            ci = bootstrap_diff(te, acc, acc_raw) if pol != "raw" else (0, 0)
            lines.append(f"| {100 * target:.0f}% | {pol} | {fmt_th(th[pol])} | {100 * s['escalated']:.1f}% | "
                         f"{100 * s['accepted error']:.2f}% | "
                         + ("—" if pol == "raw" else f"{100 * diff:+.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]") + " |")
            rows.append({"variant": label, "comparison": "deployable", "target": target, "policy": pol,
                         "threshold": fmt_th(th[pol]), "test_escalated": s["escalated"],
                         "test_accepted_error": s["accepted error"], "diff_vs_raw": diff, "ci_lo": ci[0], "ci_hi": ci[1]})
    return "\n".join(lines), rows


def min_escalation(score, wrong, ok, target):
    """Fewest escalations (share of all pairs) keeping accepted error <= target,
    accepting pairs from the highest score down, whole score levels at a time."""
    s, w = score[ok], wrong[ok]
    order = np.argsort(-s, kind="stable")
    s, w = s[order], w[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last index of each score level
    k = ends + 1
    err = np.cumsum(w)[ends] / k
    good = k[err <= target]
    return 1 - (good.max() if len(good) else 0) / len(score)


def matched_scores(d):
    """Scores compared at matched test error. The fixed gate never accepts a
    risky pair below q = 0.99, so its gated pairs get a score of -1."""
    q, risky = d.q.to_numpy(), d.risky.to_numpy()
    return {"raw q (= global T, = li_bound)": q,
            "per-group T, 9 cells": d.p_cell.to_numpy(),
            "per-group T, length (3)": d.p_len.to_numpy(),
            "per-group T, formatting (3)": d.p_fmt.to_numpy(),
            "per-group T, risky vs not (2)": d.p_risky.to_numpy(),
            "fixed gate": np.where(risky & (q < GATE_Q), -1.0, q)}


def matched_table(te, label, B_m=1000):
    """Escalations at the same test accepted error, with paired bootstrap CIs."""
    wrong = 1 - te.right.to_numpy()
    ok_all = ~te.tie.to_numpy()
    scores = matched_scores(te)
    prompts = te.prompt_id.to_numpy()
    by_dom = {dom: np.unique(prompts[te.domain.to_numpy() == dom]) for dom in te.domain.unique()}
    idx_of = pd.Series(np.arange(len(te))).groupby(prompts).apply(np.array).to_dict()
    lines = [f"\n### Matched comparison on the test split ({label}): escalations at the same test accepted error\n",
             "| target | score | escalated | vs raw q [95% CI] |", "|---|---|---|---|"]
    rows = []
    draws_idx = []
    for _ in range(B_m):
        pick = np.concatenate([rng.choice(v, len(v)) for v in by_dom.values()])
        draws_idx.append(np.concatenate([idx_of[p] for p in pick]))
    for target in TARGETS:
        base = min_escalation(scores["raw q (= global T, = li_bound)"], wrong, ok_all, target)
        base_draws = np.array([min_escalation(scores["raw q (= global T, = li_bound)"][i], wrong[i], ok_all[i], target)
                               for i in draws_idx])
        for name, sc in scores.items():
            ok = ok_all & (sc >= 0)
            e = min_escalation(sc, wrong, ok, target)
            if name.startswith("raw"):
                lines.append(f"| {100 * target:.0f}% | {name} | {100 * e:.1f}% | — |")
                ci = (0.0, 0.0)
            else:
                dd = np.array([min_escalation(sc[i], wrong[i], ok[i], target) for i in draws_idx]) - base_draws
                ci = np.percentile(dd, [2.5, 97.5])
                lines.append(f"| {100 * target:.0f}% | {name} | {100 * e:.1f}% | "
                             f"{100 * (e - base):+.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}] |")
            rows.append({"variant": label, "comparison": "matched", "target": target, "policy": name,
                         "test_escalated": e, "diff_vs_raw": e - base, "ci_lo": ci[0], "ci_hi": ci[1]})
    return "\n".join(lines), rows


def curve(d, score, ok):
    """Escalation vs accepted error as the threshold sweeps (for figures)."""
    s, w = score[ok], (1 - d.right.to_numpy())[ok]
    order = np.argsort(-s, kind="stable")
    s, w = s[order], w[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    return np.cumsum(w)[ends] / (ends + 1), 1 - (ends + 1) / len(d)


def calibration_table(te, label):
    """Multicalibration-style audit: ECE on every judging-time group of every
    grouping (groups with >= 100 test pairs), for each calibration method."""
    methods = [("raw q", "q"), ("global T", "p_global")] + [(f"T by {g}", f"p_{g}") for g in GROUPINGS]
    lines = [f"\n### Calibration on the test split ({label}): ECE by judging-time group (points)\n",
             "| grouping | group | pairs | accuracy | raw mean q − acc | " + " | ".join(m for m, _ in methods) + " |",
             "|---|---|---|---|---|" + "---|" * len(methods)]
    worst = {m: 0.0 for m, _ in methods}
    for gname, col in GROUPINGS.items():
        for g, s in te.groupby(col):
            if len(s) < 100:
                continue
            y = s.right.to_numpy()
            e = {m: ece(s[c].to_numpy(), y) for m, c in methods}
            worst = {m: max(worst[m], e[m]) for m in worst}
            lines.append(f"| {gname} | {g} | {len(s)} | {100 * y.mean():.1f} | {100 * (s.q.mean() - y.mean()):+.1f} | "
                         + " | ".join(f"{100 * e[m]:.1f}" for m, _ in methods) + " |")
    y = te.right.to_numpy()
    lines.append(f"| all | all pairs | {len(te)} | {100 * y.mean():.1f} | {100 * (te.q.mean() - y.mean()):+.1f} | "
                 + " | ".join(f"{100 * ece(te[c].to_numpy(), y):.1f}" for _, c in methods) + " |")
    lines.append("| **worst group** | | | | | " + " | ".join(f"**{100 * worst[m]:.1f}**" for m, _ in methods) + " |")
    return "\n".join(lines)


def rewardbench_check(tu):
    rb = load("rewardbench", "original")
    rb, _, _, _ = calibrate(tu, rb)
    fired = rb.risky & (rb.q < GATE_Q)
    lines = ["\n### RewardBench check (2,276 pairs not built around style; RM-Bench tune thresholds)\n",
             f"Risky pairs ({NAME.split()[0]} picked the longer or the more formatted answer): {100 * rb.risky.mean():.0f}%. "
             f"The fixed gate fires (risky and q < 0.99) on {100 * fired.mean():.0f}% of pairs; "
             f"{NAME.split()[0]} is right on {100 * rb[fired].right.mean():.1f}% of those "
             f"(vs {100 * rb[~fired].right.mean():.1f}% elsewhere).\n",
             "| target | policy | escalated | accepted error |", "|---|---|---|---|"]
    for target in TARGETS:
        th = tune_policies(tu, target)
        for pol in POLICIES:
            s = stats(rb, accepted(rb, pol, th[pol]))
            lines.append(f"| {100 * target:.0f}% | {pol} | {100 * s['escalated']:.1f}% | {100 * s['accepted error']:.2f}% |")
    rb["domain"] = "rewardbench"  # one stratum; every pair has its own prompt
    text, _ = matched_table(rb, "RewardBench, temperatures from RM-Bench tune")
    return "\n".join(lines) + "\n" + text


def split_check(d):
    """How different tune and test are (confident errors cluster within prompts)."""
    lines = ["\n### Tune vs test (original inputs)\n",
             "| split | prompts | accuracy | wrong at q ≥ 0.9 | code: wrong at q ≥ 0.9 (prompts holding them) |",
             "|---|---|---|---|---|"]
    for sp in ("tune", "test"):
        s = d[d.split == sp]
        c = s[(s.q >= 0.9) & ~s.tie]
        cc = c[c.domain == "code"]
        w = cc[cc.right < 1]
        lines.append(f"| {sp} | {s.prompt_id.nunique()} | {100 * s.right.mean():.1f} | {100 * (1 - c.right).mean():.2f}% "
                     f"({int((1 - c.right).sum())}/{len(c)}) | {100 * (1 - cc.right).mean():.1f}% "
                     f"({len(w)} in {w.prompt_id.nunique()} prompts) |")
    return "\n".join(lines)


def repeated_splits(d, n_splits=50):
    """Robustness check: refit and rescore on n_splits other random 40/60 prompt
    splits (stratified by domain), to see whether the frozen split is typical."""
    by_dom = {dom: np.unique(d.prompt_id[d.domain == dom]) for dom in d.domain.unique()}
    rs = np.random.default_rng(12345)
    methods = {"raw q": "q", "global T": "p_global", "T by cell": "p_cell", "T by risky": "p_risky"}
    rows = []
    for k in range(n_splits):
        tune_ids = np.concatenate([rs.choice(v, round(0.4 * len(v)), replace=False) for v in by_dom.values()])
        is_tune = d.prompt_id.isin(tune_ids)
        dd, _, _, _ = calibrate(d[is_tune], d)
        te = dd[~is_tune]
        y, ok, wrong = te.right.to_numpy(), ~te.tie.to_numpy(), 1 - te.right.to_numpy()
        row = {"split": k, "test_acc": y.mean()}
        for m, c in methods.items():
            row[f"ECE {m}"] = ece(te[c].to_numpy(), y)
            row[f"worst ECE {m}"] = max(ece(s[c].to_numpy(), s.right.to_numpy())
                                         for col in GROUPINGS.values() for _, s in te.groupby(col) if len(s) >= 100)
        sc = matched_scores(te)
        for t in TARGETS:
            for m, key in (("raw q", "raw q (= global T, = li_bound)"), ("T by cell", "per-group T, 9 cells"),
                           ("T by risky", "per-group T, risky vs not (2)"), ("fixed gate", "fixed gate")):
                row[f"esc@{t} {m}"] = min_escalation(sc[key], wrong, ok & (sc[key] >= 0), t)
            tu = dd[is_tune]
            th = best_threshold(tu.q.to_numpy(), 1 - tu.right.to_numpy(), ~tu.tie.to_numpy(), t)
            acc = ok & (te.q.to_numpy() >= th)
            row[f"deployable err@{t}"] = wrong[acc].sum() / max(acc.sum(), 1)
        rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / f"repeated_splits{SUF}.csv", index=False)
    lines = [f"\n### Robustness: {n_splits} other random 40/60 prompt splits (original inputs)\n",
             "Mean over splits [5th, 95th percentile]; \"beats raw\" = share of splits where the method is better than raw q.\n",
             "| measure | raw q | global T | T by cell (9) | T by risky (2) |", "|---|---|---|---|---|"]
    def cell(col, base=None, lower_better=True):
        v = r[col]
        txt = f"{100 * v.mean():.1f} [{100 * v.quantile(.05):.1f}, {100 * v.quantile(.95):.1f}]"
        if base is not None:
            txt += f", beats raw {100 * ((v < r[base]) if lower_better else (v > r[base])).mean():.0f}%"
        return txt
    for meas in ("ECE", "worst ECE"):
        lines.append(f"| {meas} (points) | {cell(meas + ' raw q')} | {cell(meas + ' global T', meas + ' raw q')} | "
                     f"{cell(meas + ' T by cell', meas + ' raw q')} | {cell(meas + ' T by risky', meas + ' raw q')} |")
    lines += ["\n| target | raw q: escalated | T by cell: vs raw | T by risky: vs raw | fixed gate: vs raw | "
              "raw, tune threshold: test accepted error |", "|---|---|---|---|---|---|"]
    for t in TARGETS:
        base = r[f"esc@{t} raw q"]
        diffs = []
        for m in ("T by cell", "T by risky", "fixed gate"):
            dv = r[f"esc@{t} {m}"] - base
            diffs.append(f"{100 * dv.mean():+.1f} [{100 * dv.quantile(.05):+.1f}, {100 * dv.quantile(.95):+.1f}], "
                         f"fewer in {100 * (dv < 0).mean():.0f}%")
        de = r[f"deployable err@{t}"]
        lines.append(f"| {100 * t:.0f}% | {100 * base.mean():.1f}% | " + " | ".join(diffs)
                     + f" | {100 * de.mean():.2f}% [{100 * de.quantile(.05):.2f}, {100 * de.quantile(.95):.2f}], "
                       f"over target in {100 * (de > t).mean():.0f}% |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=sorted(JUDGES), default="jev")
    configure(ap.parse_args().judge)
    OUT.mkdir(parents=True, exist_ok=True)
    flag = "" if not SUF else " --judge kev-4b"
    rounding = ("Jev rounds to 2 decimals, so 18% of pairs sit at 1.00" if not SUF
                else "kept from the Jev analysis; Kev reports 4 decimals")
    md = [f"# {NAME.split()[0]} fixes (generated by scripts/fixes_jev.py{flag})\n",
          f"Tune = 40% of RM-Bench prompts, test = 60% (seed 750), all 9 pairs per prompt, pooled over domains. "
          f"Groups use the picked answer: longer / shorter / similar (1.2× words) and more / less / same formatting "
          f"(has_markdown). Groups with < {MIN_GROUP} tune pairs use the global temperature. "
          f"q = 1.00 is treated as {Q_MAX} for the logit ({rounding})."]
    all_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, variant in zip(axes, ("original", "normalized")):
        d = load("rmbench", variant)
        d, T_glob, _, fitted = calibrate(d[d.split == "tune"], d)
        tu, te = d[d.split == "tune"], d[d.split == "test"]
        md.append(f"\n## {variant} inputs\n\nGlobal temperature {T_glob:.2f}.")
        for name in GROUPINGS:
            md.append(f"Temperatures by {name}: " + "; ".join(
                f"{g} {T:.2f} (n={(tu[GROUPINGS[name]] == g).sum()})" for g, T in sorted(fitted[name].items())) + ".")
        if variant == "original":
            md.append(split_check(d))
            md.append(repeated_splits(load("rmbench", "original")))
        md.append(calibration_table(te, variant))
        text, rows = matched_table(te, variant)
        md.append(text)
        all_rows += rows
        text, rows = routing_table(tu, te, variant)
        md.append(text)
        all_rows += rows
        ok = ~te.tie.to_numpy()
        for name, sc in matched_scores(te).items():
            if name in ("raw q (= global T, = li_bound)", "per-group T, 9 cells", "fixed gate"):
                x, y = curve(te, sc, ok & (sc >= 0))
                ax.plot(100 * x, 100 * y, label=name, ls="--" if name == "fixed gate" else "-")
        for t in TARGETS:
            ax.axvline(100 * t, c="grey", lw=0.5)
        ax.set(xlim=(0, 8), ylim=(0, 100), xlabel="accepted-verdict error on test (%)",
               ylabel="pairs escalated (%)", title=f"RM-Bench test, {variant} inputs")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"fixes_escalation_curves{SUF}.png", dpi=150)
    pd.DataFrame(all_rows).to_csv(OUT / f"routing{SUF}.csv", index=False)
    d0 = load("rmbench", "original")
    tu0 = d0[d0.split == "tune"]
    tu0, _, _, _ = calibrate(tu0, tu0)
    md.append(rewardbench_check(tu0))
    out = OUT / ("fixes_jev.md" if not SUF else f"fixes{SUF}.md")
    out.write_text("\n".join(md) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
