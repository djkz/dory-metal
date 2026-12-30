# `dory-metal`

Hand-fused **Rust + Metal 4** inference and native **Fast-Weight Cartridge** runtime for [**SimeronAI/Marlin-4B-Dory**](https://huggingface.co/SimeronAI/Marlin-4B-Dory) (`Dory2ForCausalLM`) on Apple Silicon.

Zero external runtime dependencies beyond `objc2` / `objc2-metal` / `libc` — includes a built-in zero-dependency parallel MSE-optimized HuggingFace `safetensors → GGUF` converter, exact byte-level BPE tokenizer, OpenAI-compatible HTTP server, anti-slop filter (`deslop`), FP32 LoRA **Hard Bypass**, and first-class `.dorycart` v1 zero-KV fast-weight memory cartridges.

---

## Architecture & Metal 4 Optimizations

`Marlin-4B-Dory` is a `4.12B`-parameter dense looped hybrid transformer (`52` layers = `14` input + `24` recurrent looped `K=1..4` times + `14` output; `76` effective layers at default `K=2`) with **23 native Householder-3 Gated DeltaProduct (GDP)** fast-weight layers, **6 NoPE GQA-3** full-attention layers, and **23 ReLU² MLPs**.

`dory-metal` harvests the proven Apple Silicon Metal 4 techniques from our sibling engines (`muse-metal`, `qwen4-metal`, `erisinky`):

- **Precomputed Loop Conditioning & Seams:** All token-independent `LoopConditioner`, per-layer `LoopConditioning` (`gamma`, `beta`, `gate`, `adapter_gate`), and `LoopSeam` vectors for `K=1..4` are precomputed once at load time (`<5 ms`), eliminating `>200` small matmuls per token.
- **Metal 4 Neural Accelerator Prefill:** `mpp::tensor_ops::matmul2d` (`FP16×FP16 → FP32`, `NRA=32`, `NRB=16/64`, `BK=128`, `sa = 8 KiB` threadgroup tile, zero `sb` staging) with `nib4` + `uint4` + `half4` FMA `Q4_K` dequantization and fused FP16 activation writes (`3,072–3,115 tok/s` @ `K=2`, `4,567 tok/s` @ `K=1`).
- **Compile-Time Specialized Zero-Spill Decode Kernels (`k_dory_gemv_spec`):**
  - Separate zero-branch Metal PSOs per `(WTYPE, NR, EPILOGUE)` (`Q4_K`, `Q8_0`, `Q6_K`, `BF16`) with single-pass buffer binding, eliminating register bloat and ~2,400 redundant ObjC `setBuffer` calls per token.
  - Fused `down_proj * adapter_gate` (`-62` barriers/tok), 100%-SIMD `k_dory_up256_add_m1`, fused `up_proj + ReLU²`, fused final-projection `res_gate` (`-76` barriers/tok), fused NoPE `k/v` KV-store (`-10` barriers/tok), and fused GDP `conv1d_m1` + `decay` + `beta` (`-34` barriers/tok on bare path; concurrent LoRA `down` alongside base GEMVs when LoRA is enabled).
  - Vectorized `float4` RMSNorm (`k_dory_rmsnorm_mod`) and `96`-thread `float4` Gated Group RMSNorm (`k_dory_gdp_out_norm`), plus 2-stage deterministic GPU `argmax` inside the same command buffer (eliminating `512 KiB` CPU logit scans on greedy decode).
- **Register-Resident Householder-3 GDP Kernel:** Each `(head, value_row)` holds its entire `64`-dim key row across `32` SIMD lanes (`float2`/lane, zero threadgroup memory), executing decay + all 3 sequential Householder residual updates + query readout completely in registers.
- **Shared-KV NoPE GQA-3 Attention + Lazy Geometric KV Growth:** 16-way Shared-KV GQA-3 Split-K decode SDPA (`k_end > 128`) loads each K/V vector once for all 3 query heads (`3×` less KV DRAM reads → **`78.0 tok/s` at `16K` context**), with automatic `2×` GPU-blitted KV growth starting from `2,048` tokens (zero artificial `--ctx` cap).
- **MSE-Optimized `Q4_K` / `Q6_K` Converter (`v2-mse`):** Parallel neighborhood search over legal 6-bit `(scale, min)` codes cuts `Q4_K` weight reconstruction MSE by `~15.5%` at zero extra storage or decode latency (`3.8–4.0s` conversion on M5 Max).

---

## Verified Benchmarks & Parity (Apple M5 Max, 64 GiB)

All measurements taken directly on an Apple M5 Max (`546 GB/s` nominal DRAM bandwidth, `K=2` default = `76` effective layers, bare LoRA-bypass decode, `512`-tok prefill / `128`-tok greedy decode via GPU argmax):

| Quant Profile | Disk Size | GPU Alloc | `K=2` Active Weights/tok | `512`-tok Prefill | `128`-tok Decode | `K=1` Decode | `K=4` Decode | Hard Bypass Drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bf16`** | `7.67 GiB` | `7.94 GiB` | `10.19 GB` | `2,646 tok/s` | **`46.1 tok/s`** (`21.68 ms`) | `64.7 tok/s` | — | **`0.000000000`** |
| **`q8_0`** *(accuracy ref)* | `4.19 GiB` | `4.45 GiB` | `5.45 GB` | `2,834 tok/s` | **`82.8 tok/s`** (`12.08 ms`) | — | — | **`0.000000000`** |
| **`q4k_fast`** *(balanced)* | **`2.71 GiB`** | **`2.98 GiB`** | `3.19 GB` | **`3,072 tok/s`** | **`122.7 tok/s`** (`8.15 ms`) | **`169.7 tok/s`** | `73.5 tok/s` | **`0.000000000`** |
| **`q4k_turbo`** *(speed)* | **`2.56 GiB`** | **`2.83 GiB`** | `2.99 GB` | **`3,115 tok/s`** | **`127.1 tok/s`** (`7.87 ms`) | **`180.7 tok/s`** | **`79.6 tok/s`** | **`0.000000000`** |

- **Long-context decode (`q4k_fast`, `K=2`, Shared-KV GQA-3 Split-K, lazy geometric KV growth):**
  - `512` tok: **`3,072 tok/s`** prefill (`167 ms`), **`122.7 tok/s`** decode (`2.98 GiB` GPU)
  - `16,384` tok: **`1,562 tok/s`** prefill (`10.5 s`), **`78.0 tok/s`** decode (`4.74 GiB` GPU)
- **Parity vs PyTorch BF16 reference (`dory2_model.py` on RTX 4080):**
  - Tokenizer exact match vs HuggingFace `tokenizers`: **`5/5`**.
  - `q4k_fast` (`v2-mse`) bare greedy parity: **`7/7` at `K=2` AND `7/7` at `K=4`** (`"The capital of France is Paris."`); 34-slot zero-KV cartridge readout `top1_diff = 0.253` (`3/3` `"67 F"`), per-slot Frobenius norm relative diff `<= 0.0180`.
  - Chunked Metal 4 NA (`M=35`) vs Incremental (`M=1`) logit parity: `max_abs_diff = 0.0175`, identical argmax.
  - Independent Base vs LoRA-Bypass (`to_bits()`): **`0 / 131,072` bit mismatches** at both `K=2` and `K=4`.
- **4-Phase Zero-KV `M-1c` Acceptance Suite (`256` cartridges, `38` online updates, `370` blind 0-KV queries via `tools/eval_m1c_manifests.py` against a single persistent `dory-metal serve` instance):**

| Acceptance Metric | PyTorch `M-1c` (RTX 4080, `14m 51s`) | `dory-metal` `q8_0` (`64.9s`) | `dory-metal` `q4k_fast` (`53.2s`) | `dory-metal` `q4k_turbo` (`52.5s`) |
|---|---:|---:|---:|---:|
| Short unseen direct | `34/40 (85.0%)` | **`35/40 (87.5%)`** | `32/40 (80.0%)` | `32/40 (80.0%)` |
| Empty-cartridge leak | `0/40` | **`0/40`** | **`0/40`** | **`0/40`** |
| Zero-confound `<IDK>` | `25/25 (100%)` | **`25/25 (100%)`** | **`25/25 (100%)`** | **`25/25 (100%)`** |
| Zero-confound `<IDK/CONFLICT>` | `25/25 (100%)` | **`25/25 (100%)`** | **`25/25 (100%)`** | **`25/25 (100%)`** |
| Online revision (`new` / `stale`) | `26/30 (86.7%)` / `0/30` | **`26/30 (86.7%)` / `0/30`** | **`27/30 (90.0%)` / `0/30`** | **`26/30 (86.7%)` / `0/30`** |
| Unseen Home Hub | `9/10 (90.0%)` | **`9/10 (90.0%)`** | **`9/10 (90.0%)`** | **`9/10 (90.0%)`** |
| Opposite twin swap (both) | `19/25 (76.0%)` | **`19/25 (76.0%)`** | `18/25 (72.0%)` | `18/25 (72.0%)` |
| 2-hop composition | `17/25 (68.0%)` | **`17/25 (68.0%)`** | **`15/25 (60.0%)`** | **`15/25 (60.0%)`** |
| Long narrative (`512`t / `984`t) | `41.7%` / `20.8%` | **`41.7%` / `20.8%`** | `41.7%` / `16.7%` | `41.7%` / `12.5%` |

- **Quantization profiles (`dory-metal convert --quant ...`):**
  - `q8_0` (`4.19 GiB`, `82.8 tok/s`): Accuracy reference — matches or exceeds PyTorch BF16 across all measured `M-1c` slices (`35/40` vs `34/40` short direct, `17/25` 2-hop, `19/25` twins, `50/50` `<IDK>`, `0/30` stale). Keeps norms, `conv1d`, `A_log`, `dt_bias`, `a_proj`, `b_proj`, and precomputed loop conditioning heads in BF16; quantizes projections and token-dependent adapters to `Q8_0`.
  - `q4k_fast` (`2.71 GiB`, `122.7 tok/s` `K=2` / `169.7 tok/s` `K=1`): Balanced default — keeps `embed_tokens`, loop adapters, `state_update.proj`, and GDP `q_proj`/`k_proj` in `Q8_0`, `lm_head` in `Q6_K`, and remaining projections in MSE-optimized `Q4_K`.
  - `q4k_turbo` (`2.56 GiB`, `127.1 tok/s` `K=2` / `180.7 tok/s` `K=1`): Maximum speed — keeps `embed_tokens` and GDP `q/k/a/b` in `Q8_0`, quantizing `lm_head`, loop adapters, `state_update.proj`, and dense projections to MSE-optimized `Q4_K`.

---

## Native Fast-Weight Cartridges (`.dorycart` v1) & Hard Bypass (`.dorylora` v1)

Unlike KV caches (which grow linearly with token count), a `.dorycart` stores **only** Dory's native Gated DeltaProduct recurrent fast-weight state matrices (`S_slot`, `0` bytes attention KV, `0` bytes conv history):

- **Constant size:** `12 + 11*K` slots × `(96, 64, 32)` BF16 = **`12.75 MiB` at `K=2`** (`21.00 MiB` at `K=4`), regardless of how many tokens were read.
- **Self-verifying binary ABI (`DORYCT01`):** 256-byte header (`num_loops`, `config_sha256`, `tokenizer_sha256`, `lora_sha256`, `lora_rank`, `lora_scale`, `quant_profile`, `model_sha256` GGUF weight-layout fingerprint) → explicit sorted `slot_ids` → BF16 payload → hardware-accelerated macOS CommonCrypto **SHA-256** trailer, with bounded file-size validation and `O_NOFOLLOW` + `O_EXCL` atomic writes.
- **Runtime Hard Bypass:** Loading an FP32 GDP-only LoRA (`m1c_best.dorylora`, `4.39M` params on `q/k/v/b_proj` before conv1d/sigmoid) lets you toggle fast-weight memory mode per request while keeping bare base generation **bit-for-bit identical (`0.000000000` diff)** when bypassed.

---

## Quickstart

### 1. Build (macOS Apple Silicon, Metal 4)
```bash
cargo build --release
```

### 2. Convert HuggingFace `SimeronAI/Marlin-4B-Dory` to GGUF (Zero External Dependencies)
```bash
./target/release/dory-metal convert \
  --model-dir /path/to/Marlin-4B-Dory \
  --out marlin-4b-dory-q4k-fast.gguf \
  --quant q4k_fast   # or bf16 | q8_0 | q4k_hybrid | q4k_turbo
```

### 3. Zero-KV Fast-Weight Cartridge Workflow (Encode → Query → Update → Query)
```bash
# Encode house rules in ~70 ms (1 forward pass, 0 back-prop)
./target/release/dory-metal encode-cart \
  --model marlin-4b-dory-q4k-fast.gguf \
  --lora m1c_best.dorylora \
  --out home_v1.dorycart \
  --text $'Home profile:\nNightThermostat is 67 F.\nCozyLights triggers FloorLamp.\nFloorLamp runs LivingRoomDim25.'

# Query in a brand-new process with 0 bytes of conversation KV
./target/release/dory-metal run \
  --model marlin-4b-dory-q4k-fast.gguf \
  --lora m1c_best.dorylora \
  --cartridge home_v1.dorycart \
  --prompt "From memory only, what is NightThermostat? Reply with just the value or <IDK>."
# -> 67 F

# Online update in ~55 ms (overwrites NightThermostat cleanly without smearing neighbors)
./target/release/dory-metal update-cart \
  --model marlin-4b-dory-q4k-fast.gguf \
  --lora m1c_best.dorylora \
  --in home_v1.dorycart \
  --out home_v2.dorycart \
  --text "Home update: NightThermostat is now 64 F."
```

### 4. Anti-Slop Pipe Filter (`deslop`)
```bash
pbpaste | ./target/release/dory-metal deslop --model marlin-4b-dory-q4k-fast.gguf | pbcopy
```

### 5. OpenAI-Compatible HTTP Server + Cartridge API
```bash
./target/release/dory-metal serve \
  --model marlin-4b-dory-q4k-fast.gguf \
  --lora m1c_best.dorylora \
  --cart-dir ./cartridges \
  --port 8099
```
- `GET /health`
- `POST /v1/chat/completions` — supports `num_loops`, `cartridge` (safe `[A-Za-z0-9_-]{1,64}` ID inside `--cart-dir`), `adapter` (hard bypass), `thinking`, `deslop`, `raw_prompt`, `temperature`, `top_p`, `min_p`, `top_k`, `max_tokens`.
- `POST /v1/cartridge/encode` & `POST /v1/cartridge/update` — encode or revise named `.dorycart` files confined strictly inside `--cart-dir`.

---

## Verification Scripts

- `./target/release/dory-metal parity --model <gguf> --ref dory_parity_ref.json --lora m1c_best.dorylora`
- `./tools/verify_e2e.sh` — end-to-end assertions for zero-KV Home Hub encode/recall/update/`<IDK>` + `deslop`.
- `python3 tools/eval_m1c_manifests.py ...` — 4-phase 370-question zero-KV `M-1c` acceptance benchmark.
- `python3 tools/convert_m1c_lora.py --ckpt lora_m1c_best.pt --out m1c_best.dorylora` — exports PyTorch GDP-only LoRA checkpoints to `.dorylora` v1.

## License

MIT (engine code). `SimeronAI/Marlin-4B-Dory` model weights are subject to their upstream OpenMDW-1.1 license.
