#!/usr/bin/env python3
"""
Convert SimeronAI/Marlin-4B-Dory (HuggingFace safetensors + tokenizer.json)
to a single zero-copy GGUF v3 file for `dory-metal`.

Modes:
  --quant bf16        : 100% exact BF16 weights (~7.68 GiB, Step-1 parity reference)
  --quant q4k_hybrid  : Astra-audited conservative hybrid (~3.16 GiB):
                        - BF16: norms, conv1d, A_log, dt_bias, a_proj, b_proj,
                                loop_conditioner, loop_conditioning.*, loop_seam.*, state_update.*
                        - Q8_0: GDP q_proj/k_proj/v_proj, embed_tokens, lm_head
                        - Q4_K: MLP up_proj/down_proj, GDP z_proj/out_proj, Attention q/k/v/o_proj
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGN = 32

# GGUF value types
VT_UINT32 = 4
VT_INT32 = 5
VT_FLOAT32 = 6
VT_BOOL = 7
VT_STRING = 8
VT_ARRAY = 9
VT_UINT64 = 10

# GGML tensor types
T_F32 = 0
T_F16 = 1
T_Q8_0 = 8
T_Q4_K = 12
T_BF16 = 30


def quantize_q8_0(w_f32: np.ndarray) -> bytes:
    """Exact GGML Q8_0 block encoder (32 elems -> fp16 scale + 32 int8 = 34 B/block)."""
    assert w_f32.shape[-1] % 32 == 0
    orig_rows = int(np.prod(w_f32.shape[:-1]))
    cols = w_f32.shape[-1]
    nb = cols // 32
    x = w_f32.reshape(orig_rows * nb, 32)
    amax = np.max(np.abs(x), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 != 0.0, 1.0 / d_f32, 0.0)[:, None]
    qs = np.clip(np.rint(x * inv_d), -127, 127).astype(np.int8)
    out = np.empty((orig_rows * nb, 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def quantize_q4_k(w_f32: np.ndarray) -> bytes:
    """Exact GGML Q4_K block encoder (256 elems -> 144 B/block: d, dmin, scales[12], qs[128])."""
    assert w_f32.shape[-1] % 256 == 0
    orig_rows = int(np.prod(w_f32.shape[:-1]))
    cols = w_f32.shape[-1]
    nb = cols // 256
    # Reshape to (N_blocks, 8 sub-blocks, 32 elems)
    x = w_f32.reshape(orig_rows * nb, 8, 32)
    xmin = np.minimum(0.0, np.min(x, axis=2))  # <= 0
    xmax = np.max(x, axis=2)
    # Per-subblock exact unsigned scale & positive min = -xmin
    scales = (xmax - xmin) / 15.0              # (N, 8) >= 0
    mins = -xmin                               # (N, 8) >= 0

    max_sc = np.max(scales, axis=1)            # (N,)
    max_mn = np.max(mins, axis=1)              # (N,)
    d = (max_sc / 63.0).astype(np.float16)
    dmin = (max_mn / 63.0).astype(np.float16)
    d_f32 = d.astype(np.float32)[:, None]
    dmin_f32 = dmin.astype(np.float32)[:, None]

    inv_d = np.where(d_f32 != 0.0, 1.0 / d_f32, 0.0)
    inv_dm = np.where(dmin_f32 != 0.0, 1.0 / dmin_f32, 0.0)
    sc_q = np.clip(np.rint(scales * inv_d), 0, 63).astype(np.uint8)   # (N, 8)
    mn_q = np.clip(np.rint(mins * inv_dm), 0, 63).astype(np.uint8)    # (N, 8)

    eff_d = d_f32 * sc_q.astype(np.float32)       # (N, 8)
    eff_m = dmin_f32 * mn_q.astype(np.float32)    # (N, 8)
    inv_eff = np.where(eff_d != 0.0, 1.0 / eff_d, 0.0)[:, :, None]
    q = np.clip(np.rint((x + eff_m[:, :, None]) * inv_eff), 0, 15).astype(np.uint8)  # (N, 8, 32)

    # Pack scales[12] per GGML Q4_K layout (matches qk45_scale_min in Metal!)
    sc_bytes = np.zeros((orig_rows * nb, 12), dtype=np.uint8)
    for j in range(4):
        sc_bytes[:, j] = (sc_q[:, j] & 63) | ((sc_q[:, j + 4] >> 4) << 6)
        sc_bytes[:, j + 4] = (mn_q[:, j] & 63) | ((mn_q[:, j + 4] >> 4) << 6)
        sc_bytes[:, j + 8] = (sc_q[:, j + 4] & 0x0F) | ((mn_q[:, j + 4] & 0x0F) << 4)

    # Pack qs[128]: 4 groups of 32 bytes; group g packs sub 2g in lo nibble, 2g+1 in hi nibble
    qs_bytes = np.empty((orig_rows * nb, 4, 32), dtype=np.uint8)
    for g in range(4):
        qs_bytes[:, g, :] = (q[:, 2 * g, :] & 0x0F) | ((q[:, 2 * g + 1, :] & 0x0F) << 4)

    out = np.empty((orig_rows * nb, 144), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = dmin.view(np.uint8).reshape(-1, 2)
    out[:, 4:16] = sc_bytes
    out[:, 16:144] = qs_bytes.reshape(-1, 128)
    return out.tobytes()


def choose_dtype(name: str, shape: tuple[int, ...], mode: str) -> int:
    if mode == "bf16":
        return T_BF16
    if len(shape) != 2:
        return T_BF16
    cols = shape[-1]
    # Sensitive small/recurrent/loop/gate tensors MUST remain BF16 (Astra Audit §2)
    if (
        "loop_" in name
        or "state_update" in name
        or name.endswith(".a_proj.weight")
        or name.endswith(".b_proj.weight")
    ):
        return T_BF16
    # High-sensitivity Q8_0: embeddings, lm_head, and GDP q/k/v (protects M-1c 0-KV keys & <IDK>)
    if (
        name in ("model.embed_tokens.weight", "lm_head.weight")
        or (".mixer." in name and any(name.endswith(s) for s in (".q_proj.weight", ".k_proj.weight", ".v_proj.weight")))
    ):
        # Note: attention q/k/v have different shapes from GDP q/k/v, check carefully!
        # Full-attention layers are L5, L12, L19, L26, L33, L42 -> Q4_K candidate; GDP -> Q8_0!
        if name in ("model.embed_tokens.weight", "lm_head.weight"):
            return T_Q8_0
        return T_Q8_0 if cols % 32 == 0 else T_BF16
    if cols % 256 == 0:
        return T_Q4_K
    if cols % 32 == 0:
        return T_Q8_0
    return T_BF16


def choose_dtype_exact(name: str, shape: tuple[int, ...], mode: str, layer_types: list[str]) -> int:
    if mode == "bf16":
        return T_BF16
    if len(shape) != 2:
        return T_BF16
    if (
        "loop_" in name
        or "state_update" in name
        or name.endswith(".a_proj.weight")
        or name.endswith(".b_proj.weight")
    ):
        return T_BF16
    if name in ("model.embed_tokens.weight", "lm_head.weight"):
        return T_Q8_0
    if name.startswith("model.layers."):
        parts = name.split(".")
        li = int(parts[2])
        lt = layer_types[li]
        if lt == "linear_attention" and any(name.endswith(s) for s in (".q_proj.weight", ".k_proj.weight", ".v_proj.weight")):
            return T_Q8_0
        if shape[-1] % 256 == 0:
            return T_Q4_K
    return T_Q8_0 if shape[-1] % 32 == 0 else T_BF16


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv_str(k: str, v: str) -> bytes:
    return pack_str(k) + struct.pack("<I", VT_STRING) + pack_str(v)


def pack_kv_u32(k: str, v: int) -> bytes:
    return pack_str(k) + struct.pack("<II", VT_UINT32, v)


def pack_kv_f32(k: str, v: float) -> bytes:
    return pack_str(k) + struct.pack("<If", VT_FLOAT32, v)


def pack_kv_bool(k: str, v: bool) -> bytes:
    return pack_str(k) + struct.pack("<IB", VT_BOOL, 1 if v else 0)


def pack_kv_arr_str(k: str, arr: list[str]) -> bytes:
    parts = [pack_str(k), struct.pack("<IIQ", VT_ARRAY, VT_STRING, len(arr))]
    for s in arr:
        parts.append(pack_str(s))
    return b"".join(parts)


def pack_kv_arr_i32(k: str, arr: list[int]) -> bytes:
    return pack_str(k) + struct.pack("<IIQ", VT_ARRAY, VT_INT32, len(arr)) + struct.pack(f"<{len(arr)}i", *arr)


def pack_kv_arr_u32(k: str, arr: list[int]) -> bytes:
    return pack_str(k) + struct.pack("<IIQ", VT_ARRAY, VT_UINT32, len(arr)) + struct.pack(f"<{len(arr)}I", *arr)


def load_tokenizer_arrays(tok_path: Path, vocab_size: int) -> tuple[list[str], list[int], list[str], str]:
    raw = tok_path.read_bytes()
    tok_sha = hashlib.sha256(raw).hexdigest()
    d = json.loads(raw)
    vocab = d["model"]["vocab"]
    tokens = [""] * vocab_size
    tok_types = [1] * vocab_size  # 1 = normal, 3 = control/special
    for s, idx in vocab.items():
        if idx < vocab_size:
            tokens[idx] = s
    for at in d.get("added_tokens", []):
        idx = at["id"]
        if idx < vocab_size:
            tokens[idx] = at["content"]
            tok_types[idx] = 3
    merges = []
    for m in d["model"]["merges"]:
        if isinstance(m, list):
            merges.append(f"{m[0]} {m[1]}")
        else:
            merges.append(m)
    return tokens, tok_types, merges, tok_sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", choices=["bf16", "q4k_hybrid"], default="bf16")
    args = ap.parse_args()

    t0 = time.perf_counter()
    mdir = Path(args.model_dir)
    cfg = json.loads((mdir / "config.json").read_text())
    layer_types = cfg["layer_types"]
    lt_codes = [{"linear_attention": 0, "full_attention": 1, "mlp": 2}[x] for x in layer_types]
    vocab_size = cfg["vocab_size"]
    tokens, tok_types, merges, tok_sha = load_tokenizer_arrays(mdir / "tokenizer.json", vocab_size)

    cfg_sha = hashlib.sha256((mdir / "config.json").read_bytes()).hexdigest()

    kvs = [
        pack_kv_str("general.architecture", "dory2"),
        pack_kv_str("general.name", "Marlin-4B-Dory"),
        pack_kv_str("dory2.quant_profile", args.quant),
        pack_kv_str("dory2.config_sha256", cfg_sha),
        pack_kv_str("dory2.tokenizer_sha256", tok_sha),
        pack_kv_u32("general.alignment", ALIGN),
        pack_kv_u32("dory2.vocab_size", vocab_size),
        pack_kv_u32("dory2.hidden_size", cfg["hidden_size"]),
        pack_kv_u32("dory2.intermediate_size", cfg["intermediate_size"]),
        pack_kv_u32("dory2.num_hidden_layers", cfg["num_hidden_layers"]),
        pack_kv_u32("dory2.n_input_layers", cfg["n_input_layers"]),
        pack_kv_u32("dory2.n_recurrent_layers", cfg["n_recurrent_layers"]),
        pack_kv_u32("dory2.n_output_layers", cfg["n_output_layers"]),
        pack_kv_u32("dory2.n_recurrent_loops", cfg["n_recurrent_loops"]),
        pack_kv_u32("dory2.num_attention_heads", cfg["num_attention_heads"]),
        pack_kv_u32("dory2.num_key_value_heads", cfg["num_key_value_heads"]),
        pack_kv_u32("dory2.head_dim", cfg["head_dim"]),
        pack_kv_u32("dory2.linear_num_householder", cfg["linear_num_householder"]),
        pack_kv_u32("dory2.linear_num_key_heads", cfg["linear_num_key_heads"]),
        pack_kv_u32("dory2.linear_num_value_heads", cfg["linear_num_value_heads"]),
        pack_kv_u32("dory2.linear_key_head_dim", cfg["linear_key_head_dim"]),
        pack_kv_u32("dory2.linear_value_head_dim", cfg["linear_value_head_dim"]),
        pack_kv_u32("dory2.linear_conv_kernel_dim", cfg["linear_conv_kernel_dim"]),
        pack_kv_u32("dory2.loop_adapter_rank", cfg["loop_adapter_rank"]),
        pack_kv_u32("dory2.loop_conditioning_hidden_size", cfg["loop_conditioning_hidden_size"]),
        pack_kv_u32("dory2.loop_conditioning_max_loops", cfg["loop_conditioning_max_loops"]),
        pack_kv_bool("dory2.loop_input_mixing", bool(cfg.get("loop_input_mixing", True))),
        pack_kv_u32("dory2.max_position_embeddings", cfg["max_position_embeddings"]),
        pack_kv_f32("dory2.rms_norm_eps", float(cfg["rms_norm_eps"])),
        pack_kv_arr_u32("dory2.layer_types", lt_codes),
        pack_kv_u32("tokenizer.ggml.bos_token_id", cfg["bos_token_id"]),
        pack_kv_u32("tokenizer.ggml.eos_token_id", cfg["eos_token_id"]),
        pack_kv_u32("tokenizer.ggml.pad_token_id", cfg["pad_token_id"]),
        pack_kv_arr_str("tokenizer.ggml.tokens", tokens),
        pack_kv_arr_i32("tokenizer.ggml.token_type", tok_types),
        pack_kv_arr_str("tokenizer.ggml.merges", merges),
    ]

    tensor_entries = []
    data_chunks = []
    cur_off = 0
    counts = {T_BF16: 0, T_Q8_0: 0, T_Q4_K: 0}
    byte_totals = {T_BF16: 0, T_Q8_0: 0, T_Q4_K: 0}

    with safe_open(str(mdir / "model.safetensors"), framework="pt", device="cpu") as sf:
        names = sorted(sf.keys())
        for idx, name in enumerate(names):
            t = sf.get_tensor(name).contiguous()
            # Squeeze conv1d (11264, 1, 4) -> (11264, 4) for clean 2D layout
            if name.endswith(".conv1d.weight") and t.ndim == 3 and t.shape[1] == 1:
                t = t.squeeze(1).contiguous()
            shape = tuple(int(x) for x in t.shape)
            ggml_ty = choose_dtype_exact(name, shape, args.quant, layer_types)
            if ggml_ty == T_BF16:
                raw = t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            elif ggml_ty == T_Q8_0:
                raw = quantize_q8_0(t.float().numpy())
            elif ggml_ty == T_Q4_K:
                raw = quantize_q4_k(t.float().numpy())
            else:
                raise ValueError(ggml_ty)

            counts[ggml_ty] += 1
            byte_totals[ggml_ty] += len(raw)

            # GGUF ne[] is innermost-first (ne[0] = cols, ne[1] = rows)
            ne = list(reversed(shape))
            pad = (-cur_off) % ALIGN
            if pad:
                data_chunks.append(b"\x00" * pad)
                cur_off += pad
            tensor_entries.append((name, ne, ggml_ty, cur_off))
            data_chunks.append(raw)
            cur_off += len(raw)

            if (idx + 1) % 150 == 0 or (idx + 1) == len(names):
                print(f"  converted {idx+1}/{len(names)} tensors ({cur_off/1024**3:.2f} GiB)...", flush=True)

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensor_entries), len(kvs))
    for kv in kvs:
        header += kv
    for name, ne, ty, off in tensor_entries:
        header += pack_str(name)
        header += struct.pack("<I", len(ne))
        for d in ne:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", ty, off)
    hpad = (-len(header)) % ALIGN
    header += b"\x00" * hpad

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        for ch in data_chunks:
            f.write(ch)

    total_gib = out_path.stat().st_size / 1024**3
    print(
        f"[OK] Wrote {out_path} ({total_gib:.2f} GiB) in {time.perf_counter()-t0:.1f}s | "
        f"BF16={counts[T_BF16]} ({byte_totals[T_BF16]/1024**2:.1f} MiB), "
        f"Q8_0={counts[T_Q8_0]} ({byte_totals[T_Q8_0]/1024**2:.1f} MiB), "
        f"Q4_K={counts[T_Q4_K]} ({byte_totals[T_Q4_K]/1024**2:.1f} MiB)"
    )


if __name__ == "__main__":
    main()
