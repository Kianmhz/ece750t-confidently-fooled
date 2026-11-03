#!/usr/bin/env bash
# Download the three public datasets into data/raw and verify checksums.
set -euo pipefail
cd "$(dirname "$0")/../data/raw"
curl -sSfL -o rmbench_total_dataset.json https://raw.githubusercontent.com/THU-KEG/RM-Bench/main/data/total_dataset.json
curl -sSfL -o soumik_controlled_pairs.jsonl https://raw.githubusercontent.com/sksoumik/judging-the-judges/main/data/custom/controlled_pairs.jsonl
curl -sSfL -o rewardbench_filtered.parquet https://huggingface.co/datasets/allenai/reward-bench/resolve/main/data/filtered-00000-of-00001.parquet
shasum -a 256 -c SHA256SUMS
