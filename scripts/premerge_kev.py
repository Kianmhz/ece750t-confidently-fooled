"""Pre-merge a Kev LoRA checkpoint into a full-weight bf16 checkpoint on the CPU.

Why: kev.serve merges the adapter at load time on the GPU, which peaks near 16 GB for Kev-4B; our card has 12 GB.
Merging once on the CPU and serving the result as a "full" checkpoint (kev.checkpoint's loader rule: config.json +
model*.safetensors + head.pt with weights="full") skips that spike.

The merge goes through Kev's own loader with the options kev.serve uses on CUDA (bf16, merge=True), so the saved weights
are exactly what the server would have built in memory: round_bf16(W + delta), delta in fp32. After saving, every tensor
is read back from disk and compared bit for bit with the in-memory model.

Run with Kev's environment (it imports the kev package):
    cd ~/ece750/kev && .venv/bin/python ~/ece750/ece750t-confidently-fooled/scripts/premerge_kev.py \
        --run jaredpalmer/kev-4b@v1.0 --out ~/ece750/models/kev-4b-v1.0-merged-bf16
"""
import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from kev.checkpoint import Checkpoint, LoadOptions, write_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="jaredpalmer/kev-4b@v1.0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(os.path.expanduser(a.out))
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; remove it first")
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ck = Checkpoint(a.run)
    if ck.full:
        raise SystemExit(f"{a.run} is already a full-weight checkpoint")
    print(f"adapter: {ck.path}\nbase: {ck.meta.base}@{ck.meta.base_revision}", flush=True)
    tok, m = ck.load("cpu", LoadOptions(dtype=torch.bfloat16, merge=True))
    lm = m.lm
    if type(lm).__module__.startswith("peft"):
        raise SystemExit("adapter was not merged (token-trained adapter?); stop")
    print(f"merged on CPU in {time.time() - t0:.0f}s: {type(lm).__name__}, dtype {next(lm.parameters()).dtype}", flush=True)

    lm.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    meta = dataclasses.replace(ck.meta, weights="full", weights_dtype="bf16",
                               extra={**ck.meta.extra, "premerged_from": {"run": a.run, "adapter_dir": ck.path,
                                                                         "adapter_sha256": ck.weights_sha256(),
                                                                         "how": "kev.checkpoint.load(cpu, bf16, merge=True)"}})
    write_meta(out, meta)

    # Bit-for-bit check: what is on disk equals the merged model in memory.
    mem = lm.state_dict()
    seen = set()
    for shard in sorted(out.glob("model*.safetensors")):
        for k, v in load_file(shard).items():
            if k not in mem:
                raise SystemExit(f"unexpected tensor on disk: {k}")
            if v.dtype != mem[k].dtype or not torch.equal(v, mem[k]):
                raise SystemExit(f"mismatch in {k}")
            seen.add(k)
    missing = set(mem) - seen
    # tied weights may be stored once; anything else missing is an error
    if missing:
        raise SystemExit(f"tensors missing on disk: {sorted(missing)[:5]} ... ({len(missing)})")
    cfg = json.loads((out / "config.json").read_text())
    print(f"verified {len(seen)} tensors bit for bit; config dtype {cfg.get('dtype') or cfg.get('torch_dtype')}")

    # The saved directory must load through Kev's loader as a full checkpoint.
    ck2 = Checkpoint(str(out))
    assert ck2.full and ck2.meta.temperature == ck.meta.temperature and ck2.saved_dtype() == "bfloat16"
    print(f"done in {time.time() - t0:.0f}s -> {out} (temperature {ck2.meta.temperature:.3f})")


if __name__ == "__main__":
    main()
