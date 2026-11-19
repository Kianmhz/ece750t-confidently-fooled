"""R3 pairs (Markdown answer vs its own stripped copy) and the R3 report."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data
from normalize import has_markdown, normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import r3_report  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "rmbench_total_dataset.json"


@pytest.mark.skipif(not DATA.exists(), reason="RM-Bench data not downloaded")
def test_r3_pairs():
    pairs = data.rmbench_r3_pairs()
    assert len(pairs) == 2272
    assert len({p["pair_id"] for p in pairs}) == len(pairs)
    assert {p["answer"] for p in pairs} == {"correct", "wrong"}
    rm = {x["id"]: x for x in data.load_rmbench()}
    for p in pairs:
        x = rm[p["prompt_id"]]
        side = "chosen" if p["answer"] == "correct" else "rejected"
        assert p["chosen"] == x[side][2]  # the RM-Bench Markdown answer, untouched
        assert p["rejected"] == normalize(p["chosen"], latex="keep")
        assert has_markdown(p["chosen"]) and p["chosen"] != p["rejected"]
        assert p["question"] == x["prompt"] and p["domain"] == x["domain"]


def fake_results(n_prompts=40, seed=0):
    rs = np.random.default_rng(seed)
    rows = []
    for k in range(n_prompts):
        dom = r3_report.DOMAINS[k % 5]
        for ans in ("correct", "wrong"):
            a, b = rs.uniform(0, 1), rs.uniform(0, 1)
            rows.append({"pair_id": f"rmbench_r3:{dom}/{k}:{ans}", "prompt_id": f"{dom}/{k}", "domain": dom,
                         "answer": ans, "variant": "original", "p_chosen_cA": a, "p_chosen_cB": b,
                         "p_chosen": (a + b) / 2})
    return pd.DataFrame(rows)


def test_add_columns():
    d = pd.DataFrame({"p_chosen_cA": [0.9, 0.3, 0.5], "p_chosen_cB": [0.95, 0.8, 0.5]})
    d["p_chosen"] = (d.p_chosen_cA + d.p_chosen_cB) / 2
    out = r3_report.add_columns(d)
    assert out.prefers_md.tolist() == [1.0, 1.0, 0.5]  # 0.925, 0.55, exact tie
    assert out.per_judgment.tolist() == [1.0, 0.5, 0.5]
    assert out.order_flip.tolist() == [False, True, False]
    assert out.strong_md.tolist() == [True, False, False]


def test_li_weights_give_li_mix():
    d = fake_results()
    w = r3_report.li_weights(d)
    tot = sum(data.LI_MIX.values())
    for dom, n in data.LI_MIX.items():
        assert abs(w[(d.domain == dom).to_numpy()].sum() - n / tot) < 1e-12


def test_report_runs_and_ci_brackets_estimate():
    d = r3_report.add_columns(fake_results())
    est, lo, hi = r3_report.share_ci(d, "prefers_md", np.random.default_rng(1))
    assert lo <= est <= hi
    text = r3_report.report(fake_results(), None, "Jev", "jev-1.13.0", np.random.default_rng(1))
    assert "Primary" in text and "the benchmark's wrong answer" in text
