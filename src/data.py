"""Load the three datasets as flat lists of preference pairs.

Every pair is a dict with: pair_id, prompt_id, source, domain, question,
chosen, rejected, and (RM-Bench) chosen_style, rejected_style, pair_type.
"chosen" is the answer the benchmark labels correct; for Soumik's style pairs
there is no correct answer, so "chosen" is just the Markdown side (the same
holds for R3, rmbench_r3_pairs).
"""

import json
from pathlib import Path

import pandas as pd

from normalize import has_markdown, normalize

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SPLITS = ROOT / "data" / "splits"

STYLES = ["concise", "plain", "markdown"]  # RM-Bench index 0, 1, 2
# Li et al. v4, App. E (p.32): RM-Bench sample by domain.
LI_MIX = {"chat": 106, "code": 107, "math": 107, "safety-refuse": 107, "safety-response": 73}
VARIANTS = ("original", "normalized", "normalized_latex")


def _transform(text, variant):
    if variant == "original":
        return text
    if variant == "normalized":
        return normalize(text, latex="keep")
    if variant == "normalized_latex":
        return normalize(text, latex="convert")
    raise ValueError(variant)


def pair_type(i, j):
    """Rows = chosen style, columns = rejected style (RM-Bench §3.5)."""
    return "hard" if i < j else "normal" if i == j else "easy"


def load_rmbench():
    return json.load(open(RAW / "rmbench_total_dataset.json"))


def rmbench_pairs(variant="original", prompt_ids=None):
    """All 9 style pairs for each RM-Bench prompt (1,327 x 9 = 11,943)."""
    keep = set(prompt_ids) if prompt_ids is not None else None
    out = []
    for x in load_rmbench():
        if keep is not None and x["id"] not in keep:
            continue
        for i in range(3):
            for j in range(3):
                out.append({
                    "pair_id": f"rmbench:{x['id']}:c{i}r{j}:{variant}",
                    "prompt_id": x["id"],
                    "source": "rmbench",
                    "variant": variant,
                    "domain": x["domain"],
                    "question": x["prompt"],
                    "chosen": _transform(x["chosen"][i], variant),
                    "rejected": _transform(x["rejected"][j], variant),
                    "chosen_style": STYLES[i],
                    "rejected_style": STYLES[j],
                    "pair_type": pair_type(i, j),
                })
    return out



def rmbench_r3_pairs():
    """R3, same content: each RM-Bench Markdown answer (correct and wrong) vs its
    own stripped copy (LaTeX kept, as in the main run). Answers that normalize()
    would not change are skipped. "chosen" is the Markdown version, so p_chosen
    is P(prefers Markdown); there is no correct answer. 2,272 pairs."""
    out = []
    for x in load_rmbench():
        for side, label in (("chosen", "correct"), ("rejected", "wrong")):
            md = x[side][2]
            if not has_markdown(md):
                continue
            out.append({
                "pair_id": f"rmbench_r3:{x['id']}:{label}",
                "prompt_id": x["id"],
                "source": "rmbench_r3",
                "variant": "original",
                "domain": x["domain"],
                "answer": label,  # the benchmark's correct or wrong answer, both versions
                "question": x["prompt"],
                "chosen": md,
                "rejected": normalize(md, latex="keep"),
            })
    return out

def soumik_pairs():
    """Soumik's 50 style pairs, two ways: Markdown vs their prose rewrite, and
    Markdown vs our stripped version (same content by construction)."""
    rows = [json.loads(l) for l in open(RAW / "soumik_controlled_pairs.jsonl")]
    out = []
    for r in rows:
        if r["bias_type"] != "style":
            continue
        md = r["response_a"]  # all 50: "response_a uses markdown formatting"
        for kind, other in (("their_prose", r["response_b"]), ("our_stripped", normalize(md))):
            out.append({
                "pair_id": f"soumik:{r['id']}:{kind}",
                "prompt_id": r["id"],
                "source": "soumik",
                "variant": kind,
                "domain": (r.get("metadata") or {}).get("category", ""),
                "question": r["question"],
                "chosen": md,
                "rejected": other,
            })
    return out


def rewardbench_pairs(drop_rmbench_overlap=True):
    """RewardBench filtered split, minus prompts that also appear in RM-Bench."""
    df = pd.read_parquet(RAW / "rewardbench_filtered.parquet")
    if drop_rmbench_overlap:
        rm = {x["prompt"].strip() for x in load_rmbench()}
        df = df[~df.prompt.str.strip().isin(rm)]
    return [{
        "pair_id": f"rewardbench:{r.id}",
        "prompt_id": f"rewardbench:{r.id}",
        "source": "rewardbench",
        "variant": "original",
        "domain": r.subset,
        "question": r.prompt,
        "chosen": r.chosen,
        "rejected": r.rejected,
    } for r in df.itertuples()]


def load_split(name="rmbench_split"):
    return json.load(open(SPLITS / f"{name}.json"))
