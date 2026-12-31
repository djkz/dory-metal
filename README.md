# `dory-metal`

Hand-fused **Rust + Metal 4** inference, speculative decoding, and native **Fast-Weight Cartridge** runtime for [**SimeronAI/Marlin-4B-Dory**](https://huggingface.co/SimeronAI/Marlin-4B-Dory) (`Dory2ForCausalLM`) on Apple Silicon.

Zero external runtime dependencies beyond `objc2` / `objc2-metal` / `libc` — includes a built-in parallel HuggingFace `safetensors → GGUF` converter, exact byte-level BPE tokenizer, OpenAI-compatible HTTP server, anti-slop filter (`deslop`), FP32 LoRA **Hard Bypass**, 1-slot ping-pong GDP **`rs_replay`** speculative verification (`DualSAM` lookup + `DoryDraftV1` neural block drafter), **`.dorysession` v1** bit-exact NoPE KV prefill mounts, and **`.dorycart` v1** zero-KV fast-weight memory cartridges.

---

## Architecture & Metal 4 Optimizations

`Marlin-4B-Dory` is a `4.12B`-parameter dense looped hybrid transformer (`52` layers = `14` input + `24` recurrent looped `K=1..4` times + `14` output; `76` effective layers at default `K=2`) with **23 native Householder-3 Gated DeltaProduct (GDP)** fast-weight layers, **6 NoPE GQA-3** full-attention layers, and **23 ReLU² MLPs**.

`dory-metal` stacks the proven Apple Silicon Metal 4 techniques from our sibling engines (`muse-metal`, `qwen4-metal`, `erisinky`) without degrading `<IDK>`, `.dorycart` v1, or Hard Bypass:

- **Precomputed Loop Conditioning & Seams:** All token-independent `LoopConditioner`, per-layer `LoopConditioning` (`gamma`, `beta`, `gate`, `adapter_gate`), and `LoopSeam` vectors for `K=1..4` are precomputed once at load time (`<5 ms`), eliminating `>200` small matmuls per token.
- **Metal 4 Neural Accelerator Prefill & Verification:** `mpp::tensor_ops::matmul2d` (`FP16×FP16 → FP32`, `NRA=32`, `NRB=16/64`, `BK=128`, `sa = 8 KiB` threadgroup tile, zero `sb` staging) covering `BF16`, `Q8_0`, `Q6_K`, and `Q4_K` across both layer projections and all-row `M=5..16` `lm_head`.
- **Compile-Time Specialized Zero-Spill Decode Kernels (`k_dory_gemv_spec`):**
  - Separate zero-branch Metal PSOs per `(WTYPE, NR, EPILOGUE)` with single-pass buffer binding and 2-stage deterministic GPU `argmax` inside the same command buffer.
  - Fused `down_proj * adapter_gate`, 100%-SIMD `k_dory_up256_add_m1`, fused `up_proj + ReLU²`, fused final-projection `res_gate`, fused NoPE `k/v` KV-store, and fused GDP `conv1d_m1` + `decay` + `beta` (with concurrent LoRA `down` when LoRA is enabled).
  - High-ILP `M=2..4` FP32-activation GEMV (`dot_bf16_m` / `dot_q8_0_m` / `dot_q6_k_m` / `dot_q4_k_m`): `bf16` `M=4` runs in **`20.87 ms` (`0.95×` of `M=1`)** for 4 full verified tokens!
- **All-Row `M=1..16` Speculative Verifier + 1-Slot Ping-Pong GDP `rs_replay`:**
  - Zero `30 MiB` snapshot copies and zero replay forward passes on partial acceptance; lazy-allocated ping-pong replay buffers (`0 B` when speculation is unused) with fail-closed `flush_pending_gdp()` before cartridge/session export, adapter switch, or reset.
  - **DualSAM Zero-Training Prompt/Output Lookup (`--spec-lookup`):** Suffix-automaton drafter indexing ONLY the current request's formatted prompt and committed outputs (NEVER cartridge source documents), paired with `AdaptiveK`.
  - **Neural `DoryDraftV1` Runtime (`--draft FILE.dorydraft`):** 2-layer, `768`-dim (`12Q/4KV`, `hd=64`, interleaved RoPE `base=100000`, SwiGLU `2048`, `26.75M` params) 8-position causal masked-block drafter tapping post-GDP layers `L11, L37_p0, L37_p1, L50` and sharing target `embed_tokens` + `lm_head` (`1.44 ms/call` on `q8_0`, `1.93 ms/call` on `bf16` for 7 draft tokens). Trained via pure on-policy soft-KL distillation (`A11_final`: `2.17M` supervised / `3.10M` total tokens across `11,600` unique Marlin-4B-Dory rollouts + `15%` mounted 0-KV cartridges, hitting **`CLEAN_MEAN M4 = 1.929` / `M8 = 1.995`**, **`CODE M4 = 2.016` / `M8 = 2.090`**, **`PROSE M4 = 1.842` / `M8 = 1.900`**, **`CART_M8 = 4.265`** on a 100% sealed zero-leakage dev eval).
  - **Precision Note:** `M <= 4` (`--exact-verify`) runs FP32-activation GEMV matching scalar `M=1` precision (`~1e-4` max logit diff); `M = 5..16` uses FP16-input Metal 4 Neural Accelerators (`~1e-2` logit tolerance). Every accepted token is strictly target-verified.
- **Multi-Row Shared-KV NoPE GQA-3 FlashAttention + Lazy Geometric KV Growth:** Loads each K/V vector once for all 3 query heads (`3×` less KV DRAM traffic) across both short-context/prefill and `M=1..16` 16-way Split-K (`pos0 + M > 128`), with automatic `2×` GPU-blitted KV growth starting from `2,048` tokens (zero artificial `--ctx` cap).
- **`.dorysession` v1 (`DORYSN01`) Bit-Exact NoPE KV Prefill Mounts:** Separate from `.dorycart` v1 (`12.75 MiB` 0-KV), saves FP32 GDP (`25.5 MiB`) + FP32 conv (`4.4 MiB`) + FP16 NoPE KV (`36 KiB/tok` @ `K=2`) with SHA-256 verification and strict ABI/hash/NaN checks — reloads `16,384` tokens (`605.9 MiB`) from NVMe in **`293.9 ms` (`35.4×` faster than `10.42s` cold prefill)** with **`0/131,072` bit drift**.

---

## Verified Benchmarks & Parity (Apple M5 Max, 64 GiB)

Primary Studio profiles are **`q8_0`** (default, near-lossless `4.19 GiB`) and **`bf16`** (100% lossless full weights, `7.67 GiB`). `q4k_fast` (`2.71 GiB`) remains available for low-RAM machines (`16 GiB`); lower-accuracy `q4k_turbo` / `q4k_hybrid` profiles have been removed.

| Quant Profile | Disk Size | GPU Alloc (`M=1`) | `M=1` Decode | `M=4` Verify (`4t` peak) | `M=16` Verify (`16t` peak) | Lossless `deslop` (`DualSAM+rs_replay`) | Hard Bypass Drift (`M=1,4,8,16`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`q8_0`** *(Studio default)* | **`4.19 GiB`** | `4.45 GiB` | **`82.4 tok/s`** (`12.1 ms`) | `17.4 ms` (`229.6 t/s`) | `24.5 ms` (`653.4 t/s`) | **`231.1 tok/s`** (`2.83×`, `exact_match=true`) | **`0 / 2,097,152`** |
| **`bf16`** *(lossless ref)* | **`7.67 GiB`** | `7.94 GiB` | **`46.6 tok/s`** (`21.5 ms`) | **`20.9 ms`** (`0.95×` of `M=1`!, `191.6 t/s`) | `30.8 ms` (`519.0 t/s`) | **`157.9 tok/s`** (`3.36×`, `exact_match=true`) | **`0 / 2,097,152`** |
| `q4k_fast` *(compact 16GB)* | `2.71 GiB` | `2.98 GiB` | `123.6 tok/s` (`8.1 ms`) | `13.2 ms` (`303.6 t/s`) | `21.8 ms` (`734.5 t/s`) | `269.4 tok/s` (`2.18×`, `exact_match=true`) | `0 / 2,097,152` |

- **`DoryDraftV1` (`A11_final`) Live Speculative Decode (`K=2`, `exact_match=true` on all runs):**
  - **`q8_0`:** Code **`104.8 tok/s`** (`1.29×`, `E[L]=1.76`), Deslop **`193.6 tok/s`** (`2.38×`, `E[L]=3.63`), 5,018-token mounted `.dorysession` blog decode **`120.0 tok/s`**, full 370-Q 4-phase zero-KV `M-1c` acceptance **`62.8s` (`35.3s` read, `18/18` metrics identical to scalar)**.
  - **`bf16`:** Prose **`54.3 tok/s`** (`1.18×`), Code **`75.4 tok/s`** (`1.60×`, `E[L]=1.76`), Deslop **`141.4 tok/s`** (`3.11×`, `E[L]=3.63`).
- **`.dorysession` v1 Bit-Exact Reload (`K=2`) & Cached HTTP Mount Switching:**
  - `4,096` tokens (`173.9 MiB`): **`77.2 ms`** NVMe reload + mount vs `1,606.2 ms` cold prefill (**`20.8×` faster**, `0/131,072` bit diff).
  - `16,384` tokens (`605.9 MiB`): **`293.9 ms`** NVMe reload + mount vs `10,415.2 ms` cold prefill (**`35.4×` faster**, `0/131,072` bit diff).
  - **In-RAM LRU `MountCache` (`--cart-dir`, `256 MiB` carts / `512 MiB` sessions):** Warm per-request swap takes **`1.83 ms`** (`.dorycart`, `12.75 MiB`) and **`3.23 ms`** (`.dorysession`, `5,018`t / `206.3 MiB`) with bit-exact zero cross-request bleed.
- **4-Phase Zero-KV `M-1c` Acceptance Suite (`256` cartridges, `38` online updates, `370` blind 0-KV queries):**

| Acceptance Metric | PyTorch BF16 `M-1c` (RTX 4080, `14m 51s`) | `dory-metal` `q8_0` (`64.9s`) |
|---|---:|---:|
| Short unseen direct | `34/40 (85.0%)` | **`35/40 (87.5%)`** |
| Empty-cartridge leak | `0/40` | **`0/40`** |
| Zero-confound `<IDK>` | `25/25 (100%)` | **`25/25 (100%)`** |
| Zero-confound `<IDK/CONFLICT>` | `25/25 (100%)` | **`25/25 (100%)`** |
| Online revision (`new` / `stale`) | `26/30 (86.7%)` / `0/30` | **`26/30 (86.7%)` / `0/30`** |
| Unseen Home Hub | `9/10 (90.0%)` | **`9/10 (90.0%)`** |
| Opposite twin swap (both) | `19/25 (76.0%)` | **`19/25 (76.0%)`** |
| 2-hop composition | `17/25 (68.0%)` | **`17/25 (68.0%)`** |
| Long narrative (`512`t / `984`t) | `41.7%` / `20.8%` | **`41.7%` / `20.8%`** |

---

## Native Fast-Weight Cartridges (`.dorycart` v1) & Hard Bypass (`.dorylora` v1)

Unlike KV caches (which grow linearly with token count), a `.dorycart` stores **only** Dory's native Gated DeltaProduct recurrent fast-weight state matrices (`S_slot`, `0` bytes attention KV, `0` bytes conv history):

- **Constant size:** `12 + 11*K` slots × `(96, 64, 32)` BF16 = **`12.75 MiB` at `K=2`** (`21.00 MiB` at `K=4`), regardless of how many tokens were read.
- **Self-verifying binary ABI (`DORYCT01`):** 256-byte header → explicit sorted `slot_ids` → BF16 payload → macOS CommonCrypto **SHA-256** trailer, with bounded file-size validation and `O_NOFOLLOW` + `O_EXCL` atomic writes.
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
  --out marlin-4b-dory-q8_0.gguf \
  --quant q8_0   # Studio default (or bf16 lossless | q4k_fast compact)
```

### 3. Zero-KV Fast-Weight Cartridge Workflow (Encode → Query → Update → Query)
```bash
./target/release/dory-metal encode-cart \
  --model marlin-4b-dory-q8_0.gguf \
  --lora m1c_best.dorylora \
  --out home_v1.dorycart \
  --text $'Home profile:\nNightThermostat is 67 F.\nCozyLights triggers FloorLamp.\nFloorLamp runs LivingRoomDim25.'

./target/release/dory-metal run \
  --model marlin-4b-dory-q8_0.gguf \
  --lora m1c_best.dorylora \
  --cartridge home_v1.dorycart \
  --prompt "From memory only, what is NightThermostat? Reply with just the value or <IDK>."
# -> 67 F
```

### 4. Bit-Exact NoPE KV Session Prefill Mounts (`.dorysession` v1)
```bash
# Prefill a long document bundle once -> save .dorysession
./target/release/dory-metal save-session \
  --model marlin-4b-dory-q8_0.gguf \
  --out repo_bundle.dorysession \
  --file ./bundle.txt

# Mount in ~80-290 ms with 0/131,072 bit drift and query immediately
./target/release/dory-metal run \
  --model marlin-4b-dory-q8_0.gguf \
  --session repo_bundle.dorysession \
  --spec-lookup \
  --prompt "Summarize the key configuration ports in the files above."
```

### 5. Fast Anti-Slop Pipe Filter (`deslop --spec-lookup`)
```bash
pbpaste | ./target/release/dory-metal deslop --model marlin-4b-dory-q8_0.gguf --spec-lookup | pbcopy
```

### 6. OpenAI-Compatible HTTP Server + Fast Per-Request Mount Switching (`<5 ms` cached)
```bash
./target/release/dory-metal serve \
  --model marlin-4b-dory-q8_0.gguf \
  --lora m1c_best.dorylora \
  --draft dory_draft_v1.dorydraft \
  --cart-dir ./cassettes \
  --host 0.0.0.0 \
  --port 8099
```

Mount switching works cleanly from any OpenAI client via `GET /v1/models` and the standard `"model"` field (or explicit `"cartridge"` / `"session"` / `"deslop"` fields; conflicting or empty selectors and duplicate JSON keys return `400 Bad Request`):
- `"model": "Marlin-4B-Dory"` — bare base model (Hard Bypass, `adapter=false`)
- `"model": "dory:deslop"` — anti-slop filter
- `"model": "cart:<name>"` — mounts `<cart-dir>/<name>.dorycart` (0-KV fact cassette, `adapter=true` default, **`~1.8 ms`** warm)
- `"model": "session:<name>"` — mounts `<cart-dir>/<name>.dorysession` (NoPE KV voice/document prefill, `adapter=false` default, **`~3.2 ms`** warm)

Mint mounts over HTTP with `POST /v1/cartridge/encode`, `POST /v1/cartridge/update`, and `POST /v1/session/save` (up to `512 MiB` over HTTP; CLI supports up to `8 GiB`).

---

## Verification Commands

- `./target/release/dory-metal parity --model <gguf> --ref dory_parity_ref.json --lora m1c_best.dorylora`
- `./target/release/dory-metal bench-verify --model <gguf> --lora m1c_best.dorylora --loops 2`
- `./target/release/dory-metal bench-session --model <gguf> --loops 2 --tokens 4096`
- `./tools/verify_e2e.sh` — end-to-end assertions for zero-KV Home Hub encode/recall/update/`<IDK>` + `--spec-lookup` + `deslop`.
- `python3 tools/eval_m1c_manifests.py ...` — 4-phase 370-question zero-KV `M-1c` acceptance benchmark.

## License

MIT (engine code). `SimeronAI/Marlin-4B-Dory` model weights are subject to their upstream OpenMDW-1.1 license.
