# Confidently Fooled: code

ECE 750T project code (Kian Haddad Zahmatkesh). Judges RM-Bench, Soumik's style pairs and RewardBench with Jev (TypeSafe API) and Kev (local), in both answer orders, before and after stripping Markdown.

## Setup (Mac or WSL2)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/download_data.sh            # public data into data/raw, checksums verified
cp .env.example .env                # then put TYPESAFE_API_KEY=... in .env (gitignored)
.venv/bin/python -m pytest -q       # normalizer + harness tests, no network
```

## Layout

- `src/normalize.py`: deterministic Markdown stripper. `latex="keep"` (main run) leaves LaTeX as written; `latex="convert"` (sensitivity run) turns it into plain text.
- `src/data.py`: the three datasets as flat pair lists; RM-Bench gives 9 style pairs per prompt (hard / normal / easy).
- `src/harness.py`: one System One client for Jev and Kev, with both orders, q = max label probability averaged over the orders, raw responses cached in `cache/<model>.jsonl` and a hard budget cap.
- `scripts/make_splits.py`: frozen 40/60 tune/test split by prompt (seed 750) and the 500-prompt pilot on Li et al.'s domain mix (`data/splits/`).
- `scripts/run_judge.py`: runs a set of pairs. It's a dry run unless you pass `--go`, and Jev also needs `--max-usd`.
- `scripts/check_jev.py`: checks the key and the model pin (`--one-call` judges one pair).

The cache is committed on purpose: it's the raw record of every judgment, so no paid call is ever repeated.
