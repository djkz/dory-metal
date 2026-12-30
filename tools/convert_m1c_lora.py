#!/usr/bin/env python3
"""
Convert an M-1b / M-1c GDP-only PyTorch LoRA checkpoint (`lora_m1c_best.pt`)
into a zero-dependency FP32 `.dorylora` v1 binary file with SHA-256 trailer
for `dory-metal` (preserving exact FP32 LoRA precision per Astra Audit §3).

Layout (`DORYLR01`, little-endian):
  [Header: 64 bytes]
    magic:      8B  "DORYLR01"
    version:    u32 = 1
    rank:       u32 (e.g., 8)
    alpha:      f32 (e.g., 16.0 -> scale = alpha / rank = 2.0)
    n_entries:  u32 (e.g., 92 = 23 GDP layers x 4 projs [q,k,v,b])
    reserved:   40B zero
  [For each entry, sorted by (layer_idx, proj_id)]:
    layer_idx:  u32 (0..51)
    proj_id:    u32 (0=q_proj, 1=k_proj, 2=v_proj, 3=b_proj)
    in_dim:     u32 (3072)
    out_dim:    u32 (512 / 1536 / 9216 / 288)
    A:          f32[rank * in_dim]
    B:          f32[out_dim * rank]
  [SHA-256 Trailer: 32 bytes covering Header || Payload]
"""

from __future__ import annotations

import argparse
import hashlib
import struct
from pathlib import Path

import torch

PROJ_MAP = {"q_proj": 0, "k_proj": 1, "v_proj": 2, "b_proj": 3}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    meta = ckpt.get("meta", {})
    sd = ckpt["lora_state_dict"]

    entries: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        # Expected: model.layers.{li}.mixer.{proj}.A or .B
        parts = k.split(".")
        assert parts[0] == "model" and parts[1] == "layers" and parts[3] == "mixer", f"unexpected key {k}"
        li = int(parts[2])
        proj = PROJ_MAP[parts[4]]
        ab = parts[5]
        if ab == "lora_A":
            ab = "A"
        elif ab == "lora_B":
            ab = "B"
        entries.setdefault((li, proj), {})[ab] = v.detach().float().contiguous()

    keys = sorted(entries.keys())
    rank = int(meta.get("r", entries[keys[0]]["A"].shape[0]))
    alpha = float(meta.get("alpha", 2.0 * rank))
    buf = bytearray()
    buf += b"DORYLR01"
    buf += struct.pack("<IIfI", 1, rank, alpha, len(keys))
    buf += b"\x00" * 40
    assert len(buf) == 64

    total_params = 0
    for li, proj in keys:
        A = entries[(li, proj)]["A"]
        B = entries[(li, proj)]["B"]
        assert A.shape[0] == rank and B.shape[1] == rank, f"bad shapes {A.shape} {B.shape}"
        in_dim = int(A.shape[1])
        out_dim = int(B.shape[0])
        buf += struct.pack("<IIII", li, proj, in_dim, out_dim)
        buf += A.numpy().astype("<f4").tobytes()
        buf += B.numpy().astype("<f4").tobytes()
        total_params += A.numel() + B.numel()

    sha = hashlib.sha256(buf).digest()
    buf += sha

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(buf)
    print(f"[OK] Wrote {out} ({len(buf)/1024**2:.2f} MiB, {len(keys)} adapters, {total_params:,} FP32 params, r={rank}, alpha={alpha}, sha256={sha.hex()[:16]}...)")


if __name__ == "__main__":
    main()
