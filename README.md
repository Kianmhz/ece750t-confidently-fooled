# Confidently Fooled: code

ECE 750T project code (Kian Haddad Zahmatkesh). Judges RM-Bench, Soumik's style pairs and RewardBench with Jev (TypeSafe API) and Kev (local), in both answer orders, before and after stripping Markdown.

## Setup (Mac or WSL2)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/download_data.sh            # public data into data/raw, checksums verified
cp .env.example .env                # then put TYPESAFE_API_KEY=... in .env (gitignored)
.venv/bin/python -m pytest -q       # normalizer + harness tests, no network
```

## Kev-4B on a 12 GB GPU (Windows PC, WSL2)

Kev's server merges the LoRA adapter at load time, which peaks near 16 GB. Merge it once on the CPU instead and serve the merged, full-weight checkpoint without CUDA graphs:

```bash
git clone https://github.com/jaredpalmer/kev.git ~/ece750/kev && cd ~/ece750/kev && uv sync --extra serve
.venv/bin/python ~/ece750/ece750t-confidently-fooled/scripts/premerge_kev.py \
    --run jaredpalmer/kev-4b@v1.0 --out ~/ece750/models/kev-4b-v1.0-merged-bf16     # ~5 min, 7.9 GB, verified bit for bit
KEV_CUDA_GRAPHS=0 .venv/bin/python -m kev.serve --run ~/ece750/models/kev-4b-v1.0-merged-bf16 --port 8009
```

Measured on the RTX 4070 Ti (Nov 7): ~9.4 GB for the model, peak 11.9 of 12.3 GB on the whole card for the longest pairs (~3k tokens per call), about 1.7 pairs (both orders) per second at `--concurrency 2`. Close GPU-heavy apps (Wallpaper Engine, games) during runs.

## Layout

- `src/normalize.py`: deterministic Markdown stripper. `latex="keep"` (main run) leaves LaTeX as written; `latex="convert"` (sensitivity run) turns it into plain text.
- `src/data.py`: the three datasets as flat pair lists; RM-Bench gives 9 style pairs per prompt (hard / normal / easy).
- `src/harness.py`: one System One client for Jev and Kev, with both orders, q = max label probability averaged over the orders, raw responses cached in `cache/<model>.jsonl` and a hard budget cap.
- `scripts/make_splits.py`: frozen 40/60 tune/test split by prompt (seed 750) and the 500-prompt pilot on Li et al.'s domain mix (`data/splits/`).
- `scripts/run_judge.py`: runs a set of pairs. It's a dry run unless you pass `--go`, and Jev also needs `--max-usd`.
- `scripts/check_jev.py`: checks the key and the model pin (`--one-call` judges one pair).
- `scripts/diagnose_jev.py`, `scripts/fixes_jev.py`: the diagnosis and the fixes analysis from the cached results (no API calls); `--judge kev-4b` for Kev-4B. Reports in `results/diagnosis/` and `results/fixes/`.
- `scripts/fixes_controls.py`: checks on how to read the fixes results (accepted verdicts by domain, cross-fit CIs, a per-domain temperature baseline, a shuffled-group placebo, leave one domain out, RewardBench's length base rate). Writes `results/fixes/controls_*.md`.
- `scripts/audit_checks.py`: four checks from the Nov 10–11 audits (random tie-break control for the fixes, share of the gap closed by domain, formatted-group ECE over the 50 splits, near-identical prompts across the split). Writes `results/fixes/audit_checks_*.md`.
- `scripts/r3_report.py`: R3, each RM-Bench Markdown answer vs its own stripped copy (`--set rmbench_r3` in `run_judge.py`, 2,272 pairs): how often the judge prefers the Markdown version when the content is the same. Analysis fixed before the run. Writes `results/diagnosis/r3_*.md`.
- `scripts/recheck_kev.py`: re-judges 20 cached Kev-4B pairs on the live server and compares them with the cache (same checkpoint on every run day?). Does not write to the cache.
- `scripts/repeat_check.py`: repeated identical requests in the cache (call-to-call non-determinism of Jev and Kev-4B). Writes `results/diagnosis/repeat_check.md`.

The cache is committed on purpose: it's the raw record of every judgment, so no paid call is ever repeated.
