#![allow(dead_code)]
//! Hand-fused Metal 4 inference & native fast-weight cartridge engine for SimeronAI/Marlin-4B-Dory.
//!
//! Architecture:
//!   - 52 layers: 14 input + 24 recurrent (looped K=1..4) + 14 output
//!   - 23 Householder-3 Gated DeltaProduct (GDP) fast-weight layers
//!   -  6 NoPE GQA-3 full-attention layers (lazy geometric KV growth, ZERO --ctx cap!)
//!   - 23 Squared-ReLU MLP layers
//!   - Precomputed per-(K, loop, layer) LoopConditioning + LoopSeam vectors
//!   - Optional FP32 M-1c GDP-only LoRA with 100% bit-identical runtime Hard Bypass
//!   - Native `.dorycart` v1 (0-KV, 0-conv BF16 fast-weight cartridges)

use crate::cartridge::{
    bf16_to_f32, f32_to_bf16_rne, parse_hex32, CartridgeMeta, DoryCartridge, DoryLora, DorySession,
    SessionMeta, CART_FLAG_HAS_LORA,
};
use crate::draft::{
    DoryDraftWeights, DraftWeightOffs, DRAFT_BLOCK_LEN, DRAFT_CTX_CAP, DRAFT_DIM, DRAFT_FF,
    DRAFT_HD, DRAFT_LAYERS, DRAFT_NKV, DRAFT_NQ, DRAFT_SLOTS,
};
use crate::gguf::{Gguf, Tensor, Value, T_BF16, T_Q4_K, T_Q8_0};
use crate::metal::{try_wait_ok, Buf, Enc, Gpu, Pso};
use objc2_metal::{MTLBuffer, MTLCommandBuffer};
use std::collections::HashMap;
use std::path::Path;

pub const H: usize = 3072;
pub const FF: usize = 12288;
pub const LOOP_R: usize = 256;
pub const COND_DIM: usize = 256;
pub const N_LAYERS: usize = 52;
pub const N_INPUT: usize = 14;
pub const N_RECURRENT: usize = 24;
pub const MAX_LOOPS: usize = 4;
pub const VOCAB: usize = 131072;

pub const GDP_M: usize = 3;
pub const GDP_HK: usize = 8;
pub const GDP_HV: usize = 96;
pub const GDP_KHD: usize = 64;
pub const GDP_VHD: usize = 32;
pub const GDP_VDIM: usize = 3072;
pub const GDP_KDIM: usize = 512;
pub const GDP_V_CH: usize = 9216;
pub const GDP_K_CH: usize = 1536;
pub const GDP_Q_CH: usize = 512;
pub const GDP_CH: usize = 11264;
pub const GDP_PEND_STRIDE: usize = 11136; // 9216 (v) + 1536 (k) + 96 (decay) + 288 (beta)
pub const GDP_SLOT_ELEMS: usize = GDP_HV * GDP_VHD * GDP_KHD; // 196,608 floats (768 KiB FP32 / 384 KiB BF16)

pub const ATTN_NQ: usize = 24;
pub const ATTN_NKV: usize = 8;
pub const ATTN_HD: usize = 128;
pub const ATTN_KV_STRIDE: usize = ATTN_NKV * ATTN_HD; // 1024 halfs/pos
pub const SPLITS: usize = 16;

pub const MAX_BATCH: usize = 256;
pub const MAX_VERIFY_M: usize = 16;
pub const MAX_GDP_SLOTS: usize = 56; // 12 + 11*4
pub const MAX_ATTN_SLOTS: usize = 15; // 3 + 3*4

const SHADER_SRC: &str = include_str!("dory.metal");

#[repr(C)]
struct EmbedArgs { emb_lo: u32, emb_hi: u32, row_bytes: u32, ty: u32, out_off: u32 }
#[repr(C)]
struct GemmArgs { w_lo: u32, w_hi: u32, row_bytes: u32, ty: u32, in_off: u32, out_off: u32, rows: u32, cols: u32, m_total: u32, add_to_out: u32 }
#[repr(C)]
struct GemvFuseArgs { w_lo: u32, w_hi: u32, row_bytes: u32, ty: u32, in_off: u32, out_off: u32, rows: u32, cols: u32, cond_off: u32, has_cond: u32, epilogue: u32, aux0: u32, aux1: u32, aux2: u32 }
#[repr(C)]
struct NormModArgs { in_off: u32, out_off: u32, out_h_off: u32, w_off: u32, gamma1_off: u32, beta_off: u32, has_cond: u32, eps: f32 }
#[repr(C)]
struct ScaleHalfArgs { buf_off: u32, h_off: u32, cond_off: u32, dim: u32, m_tokens: u32 }
#[repr(C)]
struct AddGateArgs { dst_off: u32, src_off: u32, h_off: u32, gate_off: u32, has_gate: u32, dim: u32, m_tokens: u32 }
#[repr(C)]
struct Relu2Args { buf_off: u32, h_off: u32, n_total: u32 }
#[repr(C)]
struct CopyArgs { src_off: u32, dst_off: u32, n_total: u32 }
#[repr(C)]
struct LoraDownArgs { x_off: u32, tmp_off: u32, a_off: u32, in_dim: u32, rank: u32, m_tokens: u32 }
#[repr(C)]
struct LoraUpArgs { tmp_off: u32, out_off: u32, b_off: u32, out_dim: u32, rank: u32, m_tokens: u32, scale: f32 }
#[repr(C)]
struct GdpConvArgs {
    v_off: u32, k_off: u32, q_off: u32, a_off: u32, b_off: u32,
    conv_out_off: u32, decay_off: u32, beta_off: u32,
    conv_w_off: u32, dt_off: u32, alog_off: u32,
    slot_idx: u32, m_tokens: u32,
}
#[repr(C)]
struct GdpConvSpecArgs {
    v_off: u32, k_off: u32, q_off: u32, a_off: u32, b_off: u32,
    conv_out_off: u32, decay_off: u32, beta_off: u32,
    conv_w_off: u32, dt_off: u32, alog_off: u32,
    slot_idx: u32, m_tokens: u32, replay_n: u32, save_snaps: u32, read_bank: u32, write_bank: u32,
}
#[repr(C)]
struct GdpRecArgs {
    conv_out_off: u32, decay_off: u32, beta_off: u32, out_off: u32,
    slot_idx: u32, m_tokens: u32, replay_n: u32, save_snaps: u32, read_bank: u32,
}
#[repr(C)]
struct GdpOutNormArgs { out_off: u32, z_off: u32, y_off: u32, y_h_off: u32, w_off: u32, eps: f32 }
#[repr(C)]
struct KvStoreArgs { k_off: u32, v_off: u32, kv_off_lo: u32, kv_off_hi: u32, kv_cap: u32, pos0: u32 }
#[repr(C)]
struct SdpaArgs { q_off: u32, out_off: u32, out_h_off: u32, kv_off_lo: u32, kv_off_hi: u32, kv_cap: u32, pos0: u32, scale: f32 }
#[repr(C)]
struct SdpaSplitArgs { q_off: u32, part_off: u32, out_off: u32, out_h_off: u32, kv_off_lo: u32, kv_off_hi: u32, kv_cap: u32, pos0: u32, scale: f32 }
#[repr(C)]
struct SeamEntryArgs {
    state_off: u32, input_h_off: u32, entry_off: u32, entry_h_off: u32, x_off: u32,
    norm_w_off: u32, eg1_off: u32, eb_off: u32, imix_off: u32,
    loop_idx: u32, eps: f32,
}
#[repr(C)]
struct LoopExitArgs {
    state_off: u32, x_off: u32, proj_off: u32,
    proj_bias_off: u32, base_alpha_off: u32, exit_gate_off: u32,
    m_tokens: u32,
}
#[repr(C)]
struct ArgmaxArgs { val_off: u32, idx_off: u32 }
#[repr(C)]
struct ArgmaxRowsArgs { val_off: u32, idx_off: u32, out_tok_off: u32 }
#[repr(C)]
struct TapCapArgs { src_off: u32, dst_off: u32, tap_idx: u32 }
#[repr(C)]
struct DraftGemvArgs {
    w_off: u32, in_off: u32, out_off: u32, out_h_off: u32,
    rows: u32, cols: u32, m_tokens: u32, add_to_out: u32, in_from_a: u32, to_main_a: u32,
}
#[repr(C)]
struct DraftNormArgs { in_off: u32, out_off: u32, w_off: u32, dim: u32, eps: f32 }
#[repr(C)]
struct DraftBlkArgs { anc_off: u32, mask_off: u32, out_off: u32 }
#[repr(C)]
struct DraftRingArgs { src_off: u32, dst_base: u32, write_head: u32, cap: u32, dim: u32 }
#[repr(C)]
struct DraftSwigluArgs { gate_off: u32, up_off: u32, n_total: u32 }
#[repr(C)]
struct DraftSdpaArgs {
    q_off: u32, blk_k_off: u32, blk_v_off: u32, ctx_k_base: u32, ctx_v_base: u32, out_off: u32,
    ctx_head: u32, ctx_len: u32, ctx_cap: u32,
}

struct DraftScratch {
    taps_tmp: u32,   // MAX_BATCH * 4 * H
    ctx_h_tmp: u32,  // 16 * DRAFT_DIM
    ctx_kv_tmp: u32, // 16 * (DRAFT_NKV * DRAFT_HD)
    ctx_k: [u32; DRAFT_LAYERS], // DRAFT_CTX_CAP * (DRAFT_NKV * DRAFT_HD)
    ctx_v: [u32; DRAFT_LAYERS],
    anc_h: u32,      // DRAFT_DIM
    x_blk: u32,      // DRAFT_BLOCK_LEN * DRAFT_DIM
    h_blk: u32,      // DRAFT_BLOCK_LEN * DRAFT_DIM
    q_blk: u32,      // DRAFT_BLOCK_LEN * DRAFT_DIM
    k_blk: u32,      // DRAFT_BLOCK_LEN * (DRAFT_NKV * DRAFT_HD)
    v_blk: u32,      // DRAFT_BLOCK_LEN * (DRAFT_NKV * DRAFT_HD)
    attn_out: u32,   // DRAFT_BLOCK_LEN * DRAFT_DIM
    ff_gate: u32,    // DRAFT_BLOCK_LEN * DRAFT_FF
    ff_up: u32,      // DRAFT_BLOCK_LEN * DRAFT_FF
    total_floats: usize,
}

impl DraftScratch {
    fn new() -> Self {
        let mut p = 0u32;
        let mut alloc = |n: usize| -> u32 {
            p = (p + 15) & !15;
            let o = p;
            p += n as u32;
            o
        };
        let kv_dim = DRAFT_NKV * DRAFT_HD;
        let s = DraftScratch {
            taps_tmp: alloc(MAX_BATCH * 4 * H),
            ctx_h_tmp: alloc(16 * DRAFT_DIM),
            ctx_kv_tmp: alloc(16 * kv_dim),
            ctx_k: [alloc(DRAFT_CTX_CAP * kv_dim), alloc(DRAFT_CTX_CAP * kv_dim)],
            ctx_v: [alloc(DRAFT_CTX_CAP * kv_dim), alloc(DRAFT_CTX_CAP * kv_dim)],
            anc_h: alloc(DRAFT_DIM),
            x_blk: alloc(DRAFT_BLOCK_LEN * DRAFT_DIM),
            h_blk: alloc(DRAFT_BLOCK_LEN * DRAFT_DIM),
            q_blk: alloc(DRAFT_BLOCK_LEN * DRAFT_DIM),
            k_blk: alloc(DRAFT_BLOCK_LEN * kv_dim),
            v_blk: alloc(DRAFT_BLOCK_LEN * kv_dim),
            attn_out: alloc(DRAFT_BLOCK_LEN * DRAFT_DIM),
            ff_gate: alloc(DRAFT_BLOCK_LEN * DRAFT_FF),
            ff_up: alloc(DRAFT_BLOCK_LEN * DRAFT_FF),
            total_floats: 0,
        };
        DraftScratch { total_floats: p as usize + 64, ..s }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LogitMode {
    None,
    LastOnly,
    LastArgmax,
    AllRows { gpu_argmax: bool },
}

/// Exact transactional state snapshot for active GDP + conv slots (Step 1 oracle).
pub struct DoryStateSnapshot {
    pub pos: usize,
    pub num_loops: usize,
    pub dense_slots: Vec<usize>,
    pub gdp_ssm: Vec<f32>,
    pub gdp_conv: Vec<f32>,
}

#[derive(Clone, Copy)]
struct WRef {
    off: u64,
    row_bytes: u32,
    ty: u32,
    rows: u32,
    cols: u32,
}

impl WRef {
    fn from_tensor(t: &Tensor) -> Self {
        WRef {
            off: t.file_off,
            row_bytes: t.row_bytes() as u32,
            ty: t.ty,
            rows: t.ne[1] as u32,
            cols: t.ne[0] as u32,
        }
    }

    fn from_tensor_checked(t: &Tensor, name: &str, exp_rows: usize, exp_cols: usize, allow_q6: bool) -> Self {
        assert_eq!(t.ne.len(), 2, "tensor {name}: expected 2D, got {}D", t.ne.len());
        assert_eq!(t.ne[1] as usize, exp_rows, "tensor {name}: rows {} != {exp_rows}", t.ne[1]);
        assert_eq!(t.ne[0] as usize, exp_cols, "tensor {name}: cols {} != {exp_cols}", t.ne[0]);
        let ok_ty = matches!(t.ty, T_BF16 | T_Q8_0 | T_Q4_K) || (allow_q6 && t.ty == crate::gguf::T_Q6_K);
        assert!(ok_ty, "tensor {name}: unsupported dtype {}", t.ty);
        if t.ty == T_Q8_0 { assert_eq!(exp_cols % 32, 0, "tensor {name}: Q8_0 cols must be /32"); }
        if t.ty == T_Q4_K || t.ty == crate::gguf::T_Q6_K { assert_eq!(exp_cols % 256, 0, "tensor {name}: Q4_K/Q6_K cols must be /256"); }
        Self::from_tensor(t)
    }
}

#[derive(Clone, Copy)]
struct CondOffsets {
    gamma1: u32,
    beta: u32,
    gate1: u32,
    agate: u32,
}

#[derive(Clone, Copy)]
struct SeamCondOffsets {
    eg1: u32,
    eb: u32,
    imix: u32,
    exit_gate: u32,
}

#[derive(Clone, Copy)]
struct LoraSlotGpu {
    a_off: u32, // float offset in LORA buffer
    b_off: u32,
    in_dim: u32,
    out_dim: u32,
}

enum Mixer {
    Gdp {
        z: WRef, v: WRef, k: WRef, q: WRef, b: WRef, a: WRef, out: WRef,
        conv_w_off: u32, dt_off: u32, alog_off: u32, gnorm_w_off: u32,
    },
    Attn {
        q: WRef, k: WRef, v: WRef, o: WRef,
    },
    Mlp {
        up: WRef, down: WRef,
    },
}

struct Layer {
    norm_w_off: u32,
    down_proj: Option<WRef>,
    up_proj: Option<WRef>,
    mixer: Mixer,
}

struct ScratchLayout {
    h: u32,
    input_h: u32,
    state: u32,
    entry: u32,
    entry_h: u32,
    norm: u32,
    norm_h: u32,
    adapt_mid: u32,
    adapt_mid_h: u32,
    mixer_out: u32,
    ff_up: u32,
    ff_up_h: u32,
    gdp_v: u32,
    gdp_k: u32,
    gdp_q: u32,
    gdp_z: u32,
    gdp_a: u32,
    gdp_b: u32,
    gdp_conv_out: u32,
    gdp_decay: u32,
    gdp_beta: u32,
    gdp_rec_out: u32,
    gdp_norm_out: u32,
    gdp_norm_h: u32,
    attn_q: u32,
    attn_k: u32,
    attn_v: u32,
    attn_out: u32,
    attn_out_h: u32,
    attn_part: u32,
    lora_tmp: u32,
    proj_entry: u32,
    argmax_val: u32,
    argmax_idx: u32,
    total_floats: usize,
}

impl ScratchLayout {
    fn new() -> Self {
        let mut p = 0u32;
        let mut alloc = |n: usize| -> u32 {
            // 16-float (64-byte) aligned offset in floats
            p = (p + 15) & !15;
            let o = p;
            p += n as u32;
            o
        };
        let b = MAX_BATCH;
        let s = ScratchLayout {
            h: alloc(b * H),
            input_h: alloc(b * H),
            state: alloc(b * H),
            entry: alloc(b * H),
            entry_h: alloc((b * H + 1) / 2),
            norm: alloc(b * H),
            norm_h: alloc((b * H + 1) / 2),
            adapt_mid: alloc(b * LOOP_R),
            adapt_mid_h: alloc((b * LOOP_R + 1) / 2),
            mixer_out: alloc(b * H),
            ff_up: alloc(b * FF),
            ff_up_h: alloc((b * FF + 1) / 2),
            gdp_v: alloc(b * GDP_V_CH),
            gdp_k: alloc(b * GDP_K_CH),
            gdp_q: alloc(b * GDP_Q_CH),
            gdp_z: alloc(b * GDP_VDIM),
            gdp_a: alloc(b * GDP_HV),
            gdp_b: alloc(b * GDP_M * GDP_HV),
            gdp_conv_out: alloc(b * GDP_CH),
            gdp_decay: alloc(b * GDP_HV),
            gdp_beta: alloc(b * GDP_M * GDP_HV),
            gdp_rec_out: alloc(b * GDP_VDIM),
            gdp_norm_out: alloc(b * GDP_VDIM),
            gdp_norm_h: alloc((b * GDP_VDIM + 1) / 2),
            attn_q: alloc(b * ATTN_NQ * ATTN_HD),
            attn_k: alloc(b * ATTN_NKV * ATTN_HD),
            attn_v: alloc(b * ATTN_NKV * ATTN_HD),
            attn_out: alloc(b * ATTN_NQ * ATTN_HD),
            attn_out_h: alloc((b * ATTN_NQ * ATTN_HD + 1) / 2),
            attn_part: alloc(MAX_VERIFY_M * ATTN_NQ * SPLITS * (ATTN_HD + 4)), // 16 * 24 * 16 * 132 floats = 3.09 MiB!
            lora_tmp: alloc(b * 128), // 4 concurrent LoRA projections (q, k, v, b) x up to rank 32!
            proj_entry: alloc(b * H),
            argmax_val: alloc(MAX_VERIFY_M * 256),
            argmax_idx: alloc(MAX_VERIFY_M * 256),
            total_floats: 0,
        };
        ScratchLayout { total_floats: p as usize + 64, ..s }
    }
}

struct Psos {
    embed: Pso,
    gemv_m: [Pso; 4],
    lm_gemv_m: [Pso; 4],
    gemv_fast_nr1: Pso,
    gemv_fast_nr2: Pso,
    gemv_fast_nr4: Pso,
    up256_add_m1: Pso,
    lm_gemv_fast_nr2: Pso,
    lm_gemv_fast_nr4: Pso,
    q4k_nr4_plain: Pso,
    q4k_nr1_agate: Pso,
    q4k_nr4_res: Pso,
    q4k_nr4_relu2: Pso,
    q4k_nr4_kv: Pso,
    q4k_nr4_conv: Pso,
    q4k_lm_nr4: Pso,
    q8_nr4_plain: Pso,
    q8_nr1_agate: Pso,
    q8_nr4_res: Pso,
    q8_nr4_relu2: Pso,
    q8_nr4_kv: Pso,
    q8_nr4_conv: Pso,
    q8_nr1_decay: Pso,
    q8_nr1_beta: Pso,
    bf16_nr1_plain: Pso,
    bf16_nr1_agate: Pso,
    bf16_nr1_res: Pso,
    bf16_nr1_kv: Pso,
    bf16_nr1_conv: Pso,
    bf16_nr2_plain: Pso,
    bf16_nr2_res: Pso,
    bf16_nr2_relu2: Pso,
    bf16_nr2_conv: Pso,
    bf16_nr1_decay: Pso,
    bf16_nr1_beta: Pso,
    bf16_lm_nr2: Pso,
    q6k_lm_nr2: Pso,
    q8_lm_nr4: Pso,
    argmax_s1: Pso,
    argmax_s2: Pso,
    argmax_rows_s1: Pso,
    argmax_rows_s2: Pso,
    gemm16_bf16: Pso,
    gemm16_q8: Pso,
    gemm16_q4k: Pso,
    gemm64_bf16: Pso,
    gemm64_q8: Pso,
    gemm64_q4k: Pso,
    lm_mt16_bf16: Pso,
    lm_mt16_q8: Pso,
    lm_mt16_q6k: Pso,
    lm_mt16_q4k: Pso,
    rmsnorm_mod: Pso,
    scale_vec: Pso,
    res_gate: Pso,
    relu2: Pso,
    copy_f32: Pso,
    lora_down: Pso,
    lora_up_add: Pso,
    gdp_conv_m1: Pso,
    gdp_conv_prefill: Pso,
    gdp_conv_save: Pso,
    gdp_conv_spec: Pso,
    gdp_rec: Pso,
    gdp_out_norm: Pso,
    kv_store: Pso,
    sdpa: Pso,
    sdpa_splitk: Pso,
    sdpa_reduce: Pso,
    seam_entry: Pso,
    loop_exit: Pso,
    tap_capture: Pso,
    draft_gemv: Pso,
    draft_rmsnorm: Pso,
    draft_build_blk: Pso,
    draft_ring_append: Pso,
    draft_swiglu: Pso,
    draft_sdpa: Pso,
}

fn read_bf16_vec(g: &Gguf, name: &str, exp_elems: usize) -> Vec<f32> {
    let t = g.tensor(name);
    let b = g.bytes(t);
    assert_eq!(t.ty, T_BF16, "expected BF16 for {name}");
    let n = b.len() / 2;
    assert_eq!(n, exp_elems, "BF16 tensor {name}: elems {n} != expected {exp_elems}");
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let u = u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
        out.push(bf16_to_f32(u));
    }
    out
}

fn matvec_f32(w: &[f32], bias: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows];
    for r in 0..rows {
        let mut s = bias[r];
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            s += row[c] * x[c];
        }
        out[r] = s;
    }
    out
}

fn sinusoidal(val: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0f32; dim];
    let log100 = 100.0f32.ln();
    for i in 0..half {
        let freq = (-log100 * (i as f32) / (half as f32)).exp();
        let arg = val * freq * 100.0;
        out[i] = arg.cos();
        out[half + i] = arg.sin();
    }
    out
}

fn silu_vec(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| x / (1.0 + (-x).exp())).collect()
}

pub struct DoryEngine {
    // Field drop order matters (Rust drops top-to-bottom): drop GPU buffers & residency thread BEFORE unmapping `gguf`!
    pub gpu: Gpu,
    psos: Psos,
    w_buf: Buf,
    pb_buf: Buf,
    a_buf: Buf,
    kv_buf: Buf,
    l_buf: Buf,
    toks_buf: Buf,
    cond_buf: Buf,
    gdp_conv_buf: Buf,
    gdp_ssm_buf: Buf,
    gdp_pend_buf: Buf,
    gdp_raw_pend_buf: Buf,
    spec_bufs_allocated: bool,
    lora_buf: Buf,
    draft_a_buf: Buf,
    draft_w_buf: Buf,
    draft_p_buf: Buf,
    dsc: DraftScratch,
    draft_offs: Option<DraftWeightOffs>,
    pub draft_loaded: bool,
    draft_ctx_head: usize,
    draft_ctx_len: usize,
    draft_pending_taps: usize,
    sc: ScratchLayout,

    embed: WRef,
    lm_head: WRef,
    norm_f_off: u32,
    seam_entry_norm_off: u32,
    state_proj: WRef,
    state_proj_bias_off: u32,
    state_base_alpha_off: u32,
    layers: Vec<Layer>,
    eps: f32,

    /// Precomputed conditioning offsets: cond_map[(K, loop_slot, layer_idx)]
    cond_map: HashMap<(usize, usize, usize), CondOffsets>,
    /// Precomputed seam offsets: seam_map[(K, loop_idx)]
    seam_map: HashMap<(usize, usize), SeamCondOffsets>,

    /// Logical slot_id -> dense index (0..56 for GDP, 0..15 for Attn)
    gdp_slot_to_dense: HashMap<u32, u32>,
    attn_slot_to_dense: HashMap<u32, u32>,

    /// Optional FP32 M-1c LoRA map: (layer_idx, proj_id) -> LoraSlotGpu
    lora_slots: HashMap<(usize, u32), LoraSlotGpu>,
    pub lora_rank: u32,
    pub lora_scale: f32,
    pub lora_sha256: [u8; 32],
    pub lora_loaded: bool,
    pub lora_enabled: bool,

    pub config_sha256: [u8; 32],
    pub tokenizer_sha256: [u8; 32],
    pub model_sha256: [u8; 32],
    pub quant_profile: String,

    pub kv_cap: usize,
    pub pos: usize,
    pub active_loops: usize,
    pending_replay_n: usize,
    pending_bank: usize,
    pending_loops: usize,

    // MUST remain LAST field so mmap stays alive until after `w_buf` & `gpu` drop!
    pub gguf: Gguf,
}

impl DoryEngine {
    pub fn load(gguf_path: &str, lora_path: Option<&Path>) -> Self {
        let gguf = Gguf::open(gguf_path).expect("failed to open GGUF");
        let eps = gguf.f("dory2.rms_norm_eps") as f32;
        let config_sha256 = match gguf.kv.get("dory2.config_sha256") {
            Some(Value::S(s)) => parse_hex32(s),
            _ => [0u8; 32],
        };
        let tokenizer_sha256 = match gguf.kv.get("dory2.tokenizer_sha256") {
            Some(Value::S(s)) => parse_hex32(s),
            _ => [0u8; 32],
        };
        let quant_profile = match gguf.kv.get("dory2.quant_profile") {
            Some(Value::S(s)) => s.clone(),
            _ => "unknown".to_string(),
        };
        let conv_rev = match gguf.kv.get("dory2.converter_rev") {
            Some(Value::S(s)) => s.as_str(),
            _ => "v1",
        };
        // Model-weight layout & converter fingerprint (prevents cross-mounting incompatible GGUF layouts!)
        let model_sha256 = {
            let mut h = crate::cartridge::Sha256::new();
            h.update(b"DORY_MODEL_V1:");
            h.update(quant_profile.as_bytes());
            h.update(b":");
            h.update(conv_rev.as_bytes());
            h.update(b":");
            let mut tnames: Vec<&String> = gguf.tensors.keys().collect();
            tnames.sort();
            for tn in tnames {
                let t = &gguf.tensors[tn];
                h.update(tn.as_bytes());
                h.update(&t.ty.to_le_bytes());
                for &d in &t.ne { h.update(&d.to_le_bytes()); }
            }
            h.finalize()
        };

        let kernel_names = [
            "k_dory_embed",
            "k_dory_gemv_m1", "k_dory_gemv_m2", "k_dory_gemv_m3", "k_dory_gemv_m4",
            "k_dory_lm_gemv_m1", "k_dory_lm_gemv_m2", "k_dory_lm_gemv_m3", "k_dory_lm_gemv_m4",
            "k_dory_gemv_fast_nr1", "k_dory_gemv_fast_nr2", "k_dory_gemv_fast_nr4", "k_dory_up256_add_m1",
            "k_dory_lm_gemv_fast_nr2", "k_dory_lm_gemv_fast_nr4",
            "k_q4k_nr4_plain", "k_q4k_nr1_agate", "k_q4k_nr4_res", "k_q4k_nr4_relu2", "k_q4k_nr4_kv", "k_q4k_nr4_conv", "k_q4k_lm_nr4",
            "k_q8_nr4_plain", "k_q8_nr1_agate", "k_q8_nr4_res", "k_q8_nr4_relu2", "k_q8_nr4_kv", "k_q8_nr4_conv", "k_q8_nr1_decay", "k_q8_nr1_beta",
            "k_bf16_nr1_plain", "k_bf16_nr1_agate", "k_bf16_nr1_res", "k_bf16_nr1_kv", "k_bf16_nr1_conv",
            "k_bf16_nr2_plain", "k_bf16_nr2_res", "k_bf16_nr2_relu2", "k_bf16_nr2_conv",
            "k_bf16_nr1_decay", "k_bf16_nr1_beta", "k_bf16_lm_nr2", "k_q6k_lm_nr2", "k_q8_lm_nr4",
            "k_dory_argmax_stage1", "k_dory_argmax_stage2",
            "k_dory_argmax_rows_s1", "k_dory_argmax_rows_s2",
            "k_dory_gemm_mt16_bf16", "k_dory_gemm_mt16_q8_0", "k_dory_gemm_mt16_q4k",
            "k_dory_gemm_mt64_bf16", "k_dory_gemm_mt64_q8_0", "k_dory_gemm_mt64_q4k",
            "k_dory_lm_mt16_bf16", "k_dory_lm_mt16_q8_0", "k_dory_lm_mt16_q6k", "k_dory_lm_mt16_q4k",
            "k_dory_rmsnorm_mod", "k_dory_scale_vec", "k_dory_res_gate", "k_dory_relu2",
            "k_dory_copy_f32",
            "k_dory_lora_down", "k_dory_lora_up_add",
            "k_dory_gdp_conv_m1", "k_dory_gdp_conv_prefill", "k_dory_gdp_conv_save", "k_dory_gdp_conv_spec",
            "k_dory_gdp_recurrence", "k_dory_gdp_out_norm",
            "k_dory_nope_kv_store", "k_dory_nope_sdpa", "k_dory_nope_sdpa_splitk", "k_dory_nope_sdpa_reduce",
            "k_dory_loop_seam_entry", "k_dory_loop_exit_update",
            "k_dory_tap_capture", "k_dory_draft_gemv", "k_dory_draft_rmsnorm",
            "k_dory_draft_build_blk", "k_dory_draft_ring_append", "k_dory_draft_swiglu", "k_dory_draft_sdpa",
        ];
        let gpu = Gpu::new(SHADER_SRC, &kernel_names);
        let psos = Psos {
            embed: gpu.pso("k_dory_embed"),
            gemv_m: [
                gpu.pso("k_dory_gemv_m1"),
                gpu.pso("k_dory_gemv_m2"),
                gpu.pso("k_dory_gemv_m3"),
                gpu.pso("k_dory_gemv_m4"),
            ],
            lm_gemv_m: [
                gpu.pso("k_dory_lm_gemv_m1"),
                gpu.pso("k_dory_lm_gemv_m2"),
                gpu.pso("k_dory_lm_gemv_m3"),
                gpu.pso("k_dory_lm_gemv_m4"),
            ],
            gemv_fast_nr1: gpu.pso("k_dory_gemv_fast_nr1"),
            gemv_fast_nr2: gpu.pso("k_dory_gemv_fast_nr2"),
            gemv_fast_nr4: gpu.pso("k_dory_gemv_fast_nr4"),
            up256_add_m1: gpu.pso("k_dory_up256_add_m1"),
            lm_gemv_fast_nr2: gpu.pso("k_dory_lm_gemv_fast_nr2"),
            lm_gemv_fast_nr4: gpu.pso("k_dory_lm_gemv_fast_nr4"),
            q4k_nr4_plain: gpu.pso("k_q4k_nr4_plain"),
            q4k_nr1_agate: gpu.pso("k_q4k_nr1_agate"),
            q4k_nr4_res: gpu.pso("k_q4k_nr4_res"),
            q4k_nr4_relu2: gpu.pso("k_q4k_nr4_relu2"),
            q4k_nr4_kv: gpu.pso("k_q4k_nr4_kv"),
            q4k_nr4_conv: gpu.pso("k_q4k_nr4_conv"),
            q4k_lm_nr4: gpu.pso("k_q4k_lm_nr4"),
            q8_nr4_plain: gpu.pso("k_q8_nr4_plain"),
            q8_nr1_agate: gpu.pso("k_q8_nr1_agate"),
            q8_nr4_res: gpu.pso("k_q8_nr4_res"),
            q8_nr4_relu2: gpu.pso("k_q8_nr4_relu2"),
            q8_nr4_kv: gpu.pso("k_q8_nr4_kv"),
            q8_nr4_conv: gpu.pso("k_q8_nr4_conv"),
            q8_nr1_decay: gpu.pso("k_q8_nr1_decay"),
            q8_nr1_beta: gpu.pso("k_q8_nr1_beta"),
            bf16_nr1_plain: gpu.pso("k_bf16_nr1_plain"),
            bf16_nr1_agate: gpu.pso("k_bf16_nr1_agate"),
            bf16_nr1_res: gpu.pso("k_bf16_nr1_res"),
            bf16_nr1_kv: gpu.pso("k_bf16_nr1_kv"),
            bf16_nr1_conv: gpu.pso("k_bf16_nr1_conv"),
            bf16_nr2_plain: gpu.pso("k_bf16_nr2_plain"),
            bf16_nr2_res: gpu.pso("k_bf16_nr2_res"),
            bf16_nr2_relu2: gpu.pso("k_bf16_nr2_relu2"),
            bf16_nr2_conv: gpu.pso("k_bf16_nr2_conv"),
            bf16_nr1_decay: gpu.pso("k_bf16_nr1_decay"),
            bf16_nr1_beta: gpu.pso("k_bf16_nr1_beta"),
            bf16_lm_nr2: gpu.pso("k_bf16_lm_nr2"),
            q6k_lm_nr2: gpu.pso("k_q6k_lm_nr2"),
            q8_lm_nr4: gpu.pso("k_q8_lm_nr4"),
            argmax_s1: gpu.pso("k_dory_argmax_stage1"),
            argmax_s2: gpu.pso("k_dory_argmax_stage2"),
            argmax_rows_s1: gpu.pso("k_dory_argmax_rows_s1"),
            argmax_rows_s2: gpu.pso("k_dory_argmax_rows_s2"),
            gemm16_bf16: gpu.pso("k_dory_gemm_mt16_bf16"),
            gemm16_q8: gpu.pso("k_dory_gemm_mt16_q8_0"),
            gemm16_q4k: gpu.pso("k_dory_gemm_mt16_q4k"),
            gemm64_bf16: gpu.pso("k_dory_gemm_mt64_bf16"),
            gemm64_q8: gpu.pso("k_dory_gemm_mt64_q8_0"),
            gemm64_q4k: gpu.pso("k_dory_gemm_mt64_q4k"),
            lm_mt16_bf16: gpu.pso("k_dory_lm_mt16_bf16"),
            lm_mt16_q8: gpu.pso("k_dory_lm_mt16_q8_0"),
            lm_mt16_q6k: gpu.pso("k_dory_lm_mt16_q6k"),
            lm_mt16_q4k: gpu.pso("k_dory_lm_mt16_q4k"),
            rmsnorm_mod: gpu.pso("k_dory_rmsnorm_mod"),
            scale_vec: gpu.pso("k_dory_scale_vec"),
            res_gate: gpu.pso("k_dory_res_gate"),
            relu2: gpu.pso("k_dory_relu2"),
            copy_f32: gpu.pso("k_dory_copy_f32"),
            lora_down: gpu.pso("k_dory_lora_down"),
            lora_up_add: gpu.pso("k_dory_lora_up_add"),
            gdp_conv_m1: gpu.pso("k_dory_gdp_conv_m1"),
            gdp_conv_prefill: gpu.pso("k_dory_gdp_conv_prefill"),
            gdp_conv_save: gpu.pso("k_dory_gdp_conv_save"),
            gdp_conv_spec: gpu.pso("k_dory_gdp_conv_spec"),
            gdp_rec: gpu.pso("k_dory_gdp_recurrence"),
            gdp_out_norm: gpu.pso("k_dory_gdp_out_norm"),
            kv_store: gpu.pso("k_dory_nope_kv_store"),
            sdpa: gpu.pso("k_dory_nope_sdpa"),
            sdpa_splitk: gpu.pso("k_dory_nope_sdpa_splitk"),
            sdpa_reduce: gpu.pso("k_dory_nope_sdpa_reduce"),
            seam_entry: gpu.pso("k_dory_loop_seam_entry"),
            loop_exit: gpu.pso("k_dory_loop_exit_update"),
            tap_capture: gpu.pso("k_dory_tap_capture"),
            draft_gemv: gpu.pso("k_dory_draft_gemv"),
            draft_rmsnorm: gpu.pso("k_dory_draft_rmsnorm"),
            draft_build_blk: gpu.pso("k_dory_draft_build_blk"),
            draft_ring_append: gpu.pso("k_dory_draft_ring_append"),
            draft_swiglu: gpu.pso("k_dory_draft_swiglu"),
            draft_sdpa: gpu.pso("k_dory_draft_sdpa"),
        };

        // Pack small FP32 parameters into PB
        let mut pb: Vec<u8> = Vec::with_capacity(8 * 1024 * 1024);
        let mut push_f32 = |v: &[f32]| -> u32 {
            while pb.len() % 16 != 0 { pb.push(0); }
            let off = pb.len() as u32;
            let bytes: &[u8] = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
            pb.extend_from_slice(bytes);
            off
        };

        let layer_types = gguf.u64_arr("dory2.layer_types");
        assert_eq!(layer_types.len(), N_LAYERS);

        let mut layers = Vec::with_capacity(N_LAYERS);
        for li in 0..N_LAYERS {
            let norm_w_off = push_f32(&read_bf16_vec(&gguf, &format!("model.layers.{li}.norm.weight"), H));
            let (down_proj, up_proj) = if li >= N_INPUT {
                let dn = format!("model.layers.{li}.loop_conditioning.down_proj.weight");
                let un = format!("model.layers.{li}.loop_conditioning.up_proj.weight");
                (
                    Some(WRef::from_tensor_checked(gguf.tensor(&dn), &dn, LOOP_R, H, false)),
                    Some(WRef::from_tensor_checked(gguf.tensor(&un), &un, H, LOOP_R, false)),
                )
            } else {
                (None, None)
            };
            let mixer = match layer_types[li] {
                0 => {
                    let conv_w_off = push_f32(&read_bf16_vec(&gguf, &format!("model.layers.{li}.mixer.conv1d.weight"), GDP_CH * 4));
                    let dt_off = push_f32(&read_bf16_vec(&gguf, &format!("model.layers.{li}.mixer.dt_bias"), GDP_HV));
                    let alog_off = push_f32(&read_bf16_vec(&gguf, &format!("model.layers.{li}.mixer.A_log"), GDP_HV));
                    let gnorm_w_off = push_f32(&read_bf16_vec(&gguf, &format!("model.layers.{li}.mixer.norm.weight"), GDP_VDIM));
                    let zn = format!("model.layers.{li}.mixer.z_proj.weight");
                    let vn = format!("model.layers.{li}.mixer.v_proj.weight");
                    let kn = format!("model.layers.{li}.mixer.k_proj.weight");
                    let qn = format!("model.layers.{li}.mixer.q_proj.weight");
                    let bn = format!("model.layers.{li}.mixer.b_proj.weight");
                    let an = format!("model.layers.{li}.mixer.a_proj.weight");
                    let on = format!("model.layers.{li}.mixer.out_proj.weight");
                    Mixer::Gdp {
                        z: WRef::from_tensor_checked(gguf.tensor(&zn), &zn, GDP_VDIM, H, false),
                        v: WRef::from_tensor_checked(gguf.tensor(&vn), &vn, GDP_V_CH, H, false),
                        k: WRef::from_tensor_checked(gguf.tensor(&kn), &kn, GDP_K_CH, H, false),
                        q: WRef::from_tensor_checked(gguf.tensor(&qn), &qn, GDP_Q_CH, H, false),
                        b: WRef::from_tensor_checked(gguf.tensor(&bn), &bn, GDP_M * GDP_HV, H, false),
                        a: WRef::from_tensor_checked(gguf.tensor(&an), &an, GDP_HV, H, false),
                        out: WRef::from_tensor_checked(gguf.tensor(&on), &on, H, GDP_VDIM, false),
                        conv_w_off, dt_off, alog_off, gnorm_w_off,
                    }
                }
                1 => {
                    let qn = format!("model.layers.{li}.mixer.q_proj.weight");
                    let kn = format!("model.layers.{li}.mixer.k_proj.weight");
                    let vn = format!("model.layers.{li}.mixer.v_proj.weight");
                    let on = format!("model.layers.{li}.mixer.o_proj.weight");
                    Mixer::Attn {
                        q: WRef::from_tensor_checked(gguf.tensor(&qn), &qn, ATTN_NQ * ATTN_HD, H, false),
                        k: WRef::from_tensor_checked(gguf.tensor(&kn), &kn, ATTN_NKV * ATTN_HD, H, false),
                        v: WRef::from_tensor_checked(gguf.tensor(&vn), &vn, ATTN_NKV * ATTN_HD, H, false),
                        o: WRef::from_tensor_checked(gguf.tensor(&on), &on, H, ATTN_NQ * ATTN_HD, false),
                    }
                }
                2 => {
                    let un = format!("model.layers.{li}.mixer.up_proj.weight");
                    let dn = format!("model.layers.{li}.mixer.down_proj.weight");
                    Mixer::Mlp {
                        up: WRef::from_tensor_checked(gguf.tensor(&un), &un, FF, H, false),
                        down: WRef::from_tensor_checked(gguf.tensor(&dn), &dn, H, FF, false),
                    }
                }
                other => panic!("unknown layer_type {other}"),
            };
            layers.push(Layer { norm_w_off, down_proj, up_proj, mixer });
        }

        let norm_f_off = push_f32(&read_bf16_vec(&gguf, "model.norm_f.weight", H));
        let seam_entry_norm_off = push_f32(&read_bf16_vec(&gguf, "model.loop_seam.entry_norm.weight", H));
        let state_proj = WRef::from_tensor_checked(gguf.tensor("model.state_update.proj.weight"), "model.state_update.proj.weight", H, H, false);
        let state_proj_bias_off = push_f32(&read_bf16_vec(&gguf, "model.state_update.proj.bias", H));
        let state_base_alpha_off = push_f32(&read_bf16_vec(&gguf, "model.state_update.base_alpha_raw", H));

        // Precompute ALL token-independent LoopConditioning + LoopSeam vectors for K = 1..=4 on CPU!
        let mut cond_bytes: Vec<u8> = Vec::with_capacity(12 * 1024 * 1024);
        let mut push_cond = |v: &[f32]| -> u32 {
            while cond_bytes.len() % 16 != 0 { cond_bytes.push(0); }
            let off = cond_bytes.len() as u32;
            let bytes: &[u8] = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
            cond_bytes.extend_from_slice(bytes);
            off
        };

        let lc_w0 = read_bf16_vec(&gguf, "model.loop_conditioner.mlp.0.weight", COND_DIM * 2 * COND_DIM);
        let lc_b0 = read_bf16_vec(&gguf, "model.loop_conditioner.mlp.0.bias", COND_DIM);
        let lc_w2 = read_bf16_vec(&gguf, "model.loop_conditioner.mlp.2.weight", COND_DIM * COND_DIM);
        let lc_b2 = read_bf16_vec(&gguf, "model.loop_conditioner.mlp.2.bias", COND_DIM);

        let seam_eg_w = read_bf16_vec(&gguf, "model.loop_seam.entry_gamma.weight", H * COND_DIM);
        let seam_eg_b = read_bf16_vec(&gguf, "model.loop_seam.entry_gamma.bias", H);
        let seam_eb_w = read_bf16_vec(&gguf, "model.loop_seam.entry_beta.weight", H * COND_DIM);
        let seam_eb_b = read_bf16_vec(&gguf, "model.loop_seam.entry_beta.bias", H);
        let seam_im_w = read_bf16_vec(&gguf, "model.loop_seam.input_mix.weight", H * COND_DIM);
        let seam_im_b = read_bf16_vec(&gguf, "model.loop_seam.input_mix.bias", H);
        let seam_ex_w = read_bf16_vec(&gguf, "model.loop_seam.exit_gate.weight", H * COND_DIM);
        let seam_ex_b = read_bf16_vec(&gguf, "model.loop_seam.exit_gate.bias", H);

        // Cache per-layer conditioning weights once while precomputing K=1..=4
        struct LcW { gw: Vec<f32>, gb: Vec<f32>, bw: Vec<f32>, bb: Vec<f32>, tw: Vec<f32>, tb: Vec<f32>, aw: Vec<f32>, ab: Vec<f32> }
        let mut lcw: HashMap<usize, LcW> = HashMap::new();
        for li in N_INPUT..N_LAYERS {
            lcw.insert(li, LcW {
                gw: read_bf16_vec(&gguf, &format!("model.layers.{li}.loop_conditioning.gamma_head.weight"), H * COND_DIM),
                gb: read_bf16_vec(&gguf, &format!("model.layers.{li}.loop_conditioning.gamma_head.bias"), H),
                bw: read_bf16_vec(&gguf, &format!("model.layers.{li}.loop_conditioning.beta_head.weight"), H * COND_DIM),
                bb: read_bf16_vec(&gguf, &format!("model.layers.{li}.loop_conditioning.beta_head.bias"), H),
                tw: read_bf16_vec(&gguf, &format!("model.layers.{li}.loop_conditioning.gate_head.weight"), H * COND_DIM),
                tb: read_bf16_vec(&gguf, &format!("model.layers.{li}.loop_conditioning.gate_head.bias"), H),
                aw: read_bf16_vec(&gguf, &format!("model.layers.{li}.loop_conditioning.adapter_gate.weight"), LOOP_R * COND_DIM),
                ab: read_bf16_vec(&gguf, &format!("model.layers.{li}.loop_conditioning.adapter_gate.bias"), LOOP_R),
            });
        }

        let mut cond_map = HashMap::new();
        let mut seam_map = HashMap::new();
        for k in 1..=MAX_LOOPS {
            let mut conds = Vec::with_capacity(k + 1);
            let budg = (k.min(MAX_LOOPS) as f32) / (MAX_LOOPS as f32);
            for idx in 0..=k {
                let prog = if idx < k { ((idx + 1) as f32) / (k as f32) } else { 1.0 };
                let mut emb = sinusoidal(prog, COND_DIM);
                emb.extend_from_slice(&sinusoidal(budg, COND_DIM));
                let h0 = silu_vec(&matvec_f32(&lc_w0, &lc_b0, &emb, COND_DIM, 2 * COND_DIM));
                let c = matvec_f32(&lc_w2, &lc_b2, &h0, COND_DIM, COND_DIM);
                conds.push(c);
            }
            for lp in 0..k {
                let c = &conds[lp];
                let mut eg1 = matvec_f32(&seam_eg_w, &seam_eg_b, c, H, COND_DIM);
                for x in &mut eg1 { *x += 1.0; }
                let eb = matvec_f32(&seam_eb_w, &seam_eb_b, c, H, COND_DIM);
                let imix = matvec_f32(&seam_im_w, &seam_im_b, c, H, COND_DIM);
                let mut ex = matvec_f32(&seam_ex_w, &seam_ex_b, c, H, COND_DIM);
                if lp == 0 {
                    for x in &mut ex { *x += 1.0; }
                }
                seam_map.insert((k, lp), SeamCondOffsets {
                    eg1: push_cond(&eg1),
                    eb: push_cond(&eb),
                    imix: push_cond(&imix),
                    exit_gate: push_cond(&ex),
                });
            }
            for li in N_INPUT..N_LAYERS {
                let w = &lcw[&li];
                let loop_slots: Vec<usize> = if li < N_INPUT + N_RECURRENT { (0..k).collect() } else { vec![k] };
                for ls in loop_slots {
                    let c = &conds[ls];
                    let mut gamma1 = matvec_f32(&w.gw, &w.gb, c, H, COND_DIM);
                    for x in &mut gamma1 { *x += 1.0; }
                    let beta = matvec_f32(&w.bw, &w.bb, c, H, COND_DIM);
                    let mut gate1 = matvec_f32(&w.tw, &w.tb, c, H, COND_DIM);
                    for x in &mut gate1 { *x += 1.0; }
                    let agate = matvec_f32(&w.aw, &w.ab, c, LOOP_R, COND_DIM);
                    cond_map.insert((k, ls, li), CondOffsets {
                        gamma1: push_cond(&gamma1),
                        beta: push_cond(&beta),
                        gate1: push_cond(&gate1),
                        agate: push_cond(&agate),
                    });
                }
            }
        }

        // Build deterministic logical slot_id -> dense index mappings (covers K=1..=4)
        let mut gdp_slot_to_dense = HashMap::new();
        let mut attn_slot_to_dense = HashMap::new();
        let mut g_idx = 0u32;
        let mut a_idx = 0u32;
        for li in 0..N_INPUT {
            if layer_types[li] == 0 { gdp_slot_to_dense.insert(li as u32, g_idx); g_idx += 1; }
            else if layer_types[li] == 1 { attn_slot_to_dense.insert(li as u32, a_idx); a_idx += 1; }
        }
        for lp in 0..MAX_LOOPS {
            for li in N_INPUT..(N_INPUT + N_RECURRENT) {
                let sid = (li + lp * N_LAYERS) as u32;
                if layer_types[li] == 0 { gdp_slot_to_dense.insert(sid, g_idx); g_idx += 1; }
                else if layer_types[li] == 1 { attn_slot_to_dense.insert(sid, a_idx); a_idx += 1; }
            }
        }
        for li in (N_INPUT + N_RECURRENT)..N_LAYERS {
            if layer_types[li] == 0 { gdp_slot_to_dense.insert(li as u32, g_idx); g_idx += 1; }
            else if layer_types[li] == 1 { attn_slot_to_dense.insert(li as u32, a_idx); a_idx += 1; }
        }
        assert_eq!(g_idx as usize, MAX_GDP_SLOTS);
        assert_eq!(a_idx as usize, MAX_ATTN_SLOTS);

        // Optional FP32 M-1c LoRA upload
        let mut lora_slots = HashMap::new();
        let mut lora_floats: Vec<f32> = Vec::new();
        let (lora_rank, lora_scale, lora_sha256, lora_loaded) = if let Some(lp) = lora_path {
            let lora = DoryLora::load(lp).expect("failed to load .dorylora");
            for e in &lora.entries {
                assert_eq!(layer_types[e.layer_idx as usize], 0, "LoRA targets non-GDP layer {}", e.layer_idx);
                while lora_floats.len() % 4 != 0 { lora_floats.push(0.0); }
                let a_off = lora_floats.len() as u32;
                lora_floats.extend_from_slice(&e.a);
                while lora_floats.len() % 4 != 0 { lora_floats.push(0.0); }
                let b_off = lora_floats.len() as u32;
                lora_floats.extend_from_slice(&e.b);
                lora_slots.insert((e.layer_idx as usize, e.proj_id), LoraSlotGpu {
                    a_off, b_off, in_dim: e.in_dim, out_dim: e.out_dim,
                });
            }
            (lora.rank, lora.scale, lora.sha256, true)
        } else {
            (0, 0.0, [0u8; 32], false)
        };
        if lora_floats.is_empty() { lora_floats.resize(16, 0.0); }

        let sc = ScratchLayout::new();
        let w_buf = gpu.buffer_nocopy(gguf.map, gguf.map_len);
        let pb_buf = gpu.buffer_with(&pb);
        let a_buf = gpu.buffer(sc.total_floats * 4);
        let kv_cap = 2048usize; // Lazy geometric growth (ZERO --ctx cap!)
        let kv_buf = gpu.buffer(MAX_ATTN_SLOTS * 2 * kv_cap * ATTN_KV_STRIDE * 2);
        let l_buf = gpu.buffer(MAX_VERIFY_M * VOCAB * 4); // 8 MiB: supports M=1..16 all-row verification!
        let toks_buf = gpu.buffer(MAX_BATCH * 4);
        let cond_buf = gpu.buffer_with(&cond_bytes);
        let gdp_conv_buf = gpu.buffer(MAX_GDP_SLOTS * 3 * GDP_CH * 4);
        let gdp_ssm_buf = gpu.buffer(MAX_GDP_SLOTS * GDP_SLOT_ELEMS * 4);
        // Lazy-allocated on first speculative verify (-160 MiB when speculation is unused!)
        let gdp_pend_buf = gpu.buffer(64);
        let gdp_raw_pend_buf = gpu.buffer(64);
        let lora_bytes: &[u8] = unsafe { std::slice::from_raw_parts(lora_floats.as_ptr() as *const u8, lora_floats.len() * 4) };
        let lora_buf = gpu.buffer_with(lora_bytes);
        let dsc = DraftScratch::new();
        let draft_a_buf = gpu.buffer(64);
        let draft_w_buf = gpu.buffer(64);
        let draft_p_buf = gpu.buffer(64);

        // Pin ONLY fixed resident buffers (weights + scratch + GDP state; NEVER lazy KV!)
        gpu.set_resident(&[&w_buf, &pb_buf, &a_buf, &l_buf, &toks_buf, &cond_buf, &gdp_conv_buf, &gdp_ssm_buf, &lora_buf]);

        let embed = WRef::from_tensor_checked(gguf.tensor("model.embed_tokens.weight"), "model.embed_tokens.weight", VOCAB, H, false);
        assert!(matches!(embed.ty, T_BF16 | T_Q8_0), "embed_tokens must be BF16 or Q8_0");
        let lm_head = WRef::from_tensor_checked(gguf.tensor("lm_head.weight"), "lm_head.weight", VOCAB, H, true);
        let mut eng = DoryEngine {
            embed, lm_head,
            gpu, psos,
            w_buf, pb_buf, a_buf, kv_buf, l_buf, toks_buf, cond_buf, gdp_conv_buf, gdp_ssm_buf,
            gdp_pend_buf, gdp_raw_pend_buf, spec_bufs_allocated: false, lora_buf,
            draft_a_buf, draft_w_buf, draft_p_buf, dsc, draft_offs: None, draft_loaded: false,
            draft_ctx_head: 0, draft_ctx_len: 0, draft_pending_taps: 0,
            sc, norm_f_off, seam_entry_norm_off, state_proj, state_proj_bias_off, state_base_alpha_off,
            layers, eps, cond_map, seam_map, gdp_slot_to_dense, attn_slot_to_dense,
            lora_slots, lora_rank, lora_scale, lora_sha256, lora_loaded,
            lora_enabled: false, // Default hard bypass OFF until explicitly enabled!
            config_sha256, tokenizer_sha256, model_sha256, quant_profile,
            kv_cap, pos: 0, active_loops: 2,
            pending_replay_n: 0, pending_bank: 0, pending_loops: 2,
            gguf,
        };
        eng.reset_all();
        eng
    }

    fn ensure_spec_bufs(&mut self) -> Result<(), String> {
        if !self.spec_bufs_allocated {
            let pend_bytes = 2 * MAX_GDP_SLOTS * MAX_VERIFY_M * GDP_PEND_STRIDE * 4;
            let raw_bytes = 2 * MAX_GDP_SLOTS * MAX_VERIFY_M * GDP_CH * 4;
            let pend = self.gpu.try_buffer(pend_bytes)
                .ok_or_else(|| format!("GPU OOM allocating gdp_pend_buf ({} MiB)", pend_bytes >> 20))?;
            let raw = self.gpu.try_buffer(raw_bytes)
                .ok_or_else(|| format!("GPU OOM allocating gdp_raw_pend_buf ({} MiB)", raw_bytes >> 20))?;
            self.gdp_pend_buf = pend;
            self.gdp_raw_pend_buf = raw;
            self.spec_bufs_allocated = true;
        }
        Ok(())
    }

    pub fn load_drafter(&mut self, path: &Path) -> Result<[u8; 32], String> {
        let dw = DoryDraftWeights::load(path).map_err(|e| format!("failed to load .dorydraft: {e}"))?;
        let w_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(dw.f16_weights.as_ptr() as *const u8, dw.f16_weights.len() * 2)
        };
        let p_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(dw.f32_params.as_ptr() as *const u8, dw.f32_params.len() * 4)
        };
        self.draft_a_buf = self.gpu.buffer(self.dsc.total_floats * 4);
        self.draft_w_buf = self.gpu.buffer_with(w_bytes);
        self.draft_p_buf = self.gpu.buffer_with(p_bytes);
        self.draft_offs = Some(dw.offs);
        self.draft_loaded = true;
        self.draft_ctx_head = 0;
        self.draft_ctx_len = 0;
        self.draft_pending_taps = 0;
        Ok(dw.sha256)
    }

    pub fn set_lora_enabled(&mut self, enabled: bool) {
        if enabled && !self.lora_loaded {
            panic!("cannot enable LoRA: no .dorylora loaded");
        }
        if enabled != self.lora_enabled {
            self.flush_pending_gdp().expect("flush_pending_gdp failed before LoRA switch");
            self.lora_enabled = enabled;
        }
    }

    /// Commit any deferred `rs_replay` GDP tokens into `gdp_conv_buf` and `gdp_ssm_buf` (<0.1 ms).
    /// Mandatory fail-closed barrier before export, snapshot, session save, adapter switch, or loop-K switch!
    pub fn flush_pending_gdp(&mut self) -> Result<(), String> {
        if self.pending_replay_n == 0 {
            return Ok(());
        }
        let slot_ids = self.gdp_slot_ids_for_loops(self.pending_loops);
        let cb = self.gpu.cmd();
        let enc = Enc::new(&cb);
        self.bind_all_bufs(&enc);
        for &sid in &slot_ids {
            let dense = self.gdp_slot_to_dense[&sid];
            let ca = GdpConvSpecArgs {
                v_off: 0, k_off: 0, q_off: 0, a_off: 0, b_off: 0,
                conv_out_off: 0, decay_off: 0, beta_off: 0,
                conv_w_off: 0, dt_off: 0, alog_off: 0,
                slot_idx: dense,
                m_tokens: 0,
                replay_n: self.pending_replay_n as u32,
                save_snaps: 0,
                read_bank: self.pending_bank as u32,
                write_bank: (1 - self.pending_bank) as u32,
            };
            enc.pso(&self.psos.gdp_conv_spec);
            enc.bytes(&ca, 5);
            enc.dispatch((GDP_CH.div_ceil(256), 1, 1), 256);

            let ra = GdpRecArgs {
                conv_out_off: 0, decay_off: 0, beta_off: 0, out_off: 0,
                slot_idx: dense,
                m_tokens: 0,
                replay_n: self.pending_replay_n as u32,
                save_snaps: 0,
                read_bank: self.pending_bank as u32,
            };
            enc.pso(&self.psos.gdp_rec);
            enc.bytes(&ra, 5);
            enc.dispatch_2d((GDP_VHD / 4, GDP_HV, 1), (32, 4, 1));
        }
        enc.end();
        cb.commit();
        try_wait_ok(&cb, "dory_flush_pending_gdp")?;
        self.pending_replay_n = 0;
        Ok(())
    }

    /// Clear ALL state: attention KV pos, GDP recurrent matrices, and GDP conv history.
    pub fn reset_all(&mut self) {
        self.pos = 0;
        self.pending_replay_n = 0;
        self.draft_ctx_head = 0;
        self.draft_ctx_len = 0;
        self.draft_pending_taps = 0;
        unsafe {
            std::ptr::write_bytes(self.gdp_conv_buf.contents().as_ptr() as *mut u8, 0, self.gdp_conv_buf.length());
            std::ptr::write_bytes(self.gdp_ssm_buf.contents().as_ptr() as *mut u8, 0, self.gdp_ssm_buf.length());
        }
    }

    /// Clear ONLY attention KV & GDP conv history (keeping mounted GDP recurrent states intact!).
    pub fn reset_kv_and_conv(&mut self) {
        self.flush_pending_gdp().expect("flush_pending_gdp failed before reset_kv_and_conv");
        self.pos = 0;
        self.draft_ctx_head = 0;
        self.draft_ctx_len = 0;
        self.draft_pending_taps = 0;
        unsafe {
            std::ptr::write_bytes(self.gdp_conv_buf.contents().as_ptr() as *mut u8, 0, self.gdp_conv_buf.length());
        }
    }

    /// Sorted logical GDP slot IDs for a given `num_loops` (12 + 11*K).
    pub fn gdp_slot_ids_for_loops(&self, num_loops: usize) -> Vec<u32> {
        let mut ids = Vec::with_capacity(12 + 11 * num_loops);
        for (li, l) in self.layers.iter().enumerate() {
            if !matches!(l.mixer, Mixer::Gdp { .. }) { continue; }
            if li < N_INPUT || li >= N_INPUT + N_RECURRENT {
                ids.push(li as u32);
            } else {
                for lp in 0..num_loops {
                    ids.push((li + lp * N_LAYERS) as u32);
                }
            }
        }
        ids.sort_unstable();
        ids
    }

    /// Sorted logical NoPE attention slot IDs for a given `num_loops` (3 + 3*K).
    pub fn attn_slot_ids_for_loops(&self, num_loops: usize) -> Vec<u32> {
        let mut ids = Vec::with_capacity(3 + 3 * num_loops);
        for (li, l) in self.layers.iter().enumerate() {
            if !matches!(l.mixer, Mixer::Attn { .. }) { continue; }
            if li < N_INPUT || li >= N_INPUT + N_RECURRENT {
                ids.push(li as u32);
            } else {
                for lp in 0..num_loops {
                    ids.push((li + lp * N_LAYERS) as u32);
                }
            }
        }
        ids.sort_unstable();
        ids
    }

    /// Fallible export of bit-exact `.dorysession` v1 (checks 8 GiB limit before allocating!).
    pub fn try_export_session(&mut self, num_loops: usize) -> Result<DorySession, String> {
        self.flush_pending_gdp()?;
        let gdp_slot_ids = self.gdp_slot_ids_for_loops(num_loops);
        let attn_slot_ids = self.attn_slot_ids_for_loops(num_loops);
        let pos = self.pos;
        let conv_stride = 3 * GDP_CH;
        let ssm_elems = gdp_slot_ids.len().checked_mul(GDP_SLOT_ELEMS).ok_or_else(|| "ssm overflow".to_string())?;
        let conv_elems = gdp_slot_ids.len().checked_mul(conv_stride).ok_or_else(|| "conv overflow".to_string())?;
        let kv_per_half = pos.checked_mul(ATTN_KV_STRIDE).ok_or_else(|| "kv_per_half overflow".to_string())?;
        let kv_elems = attn_slot_ids.len().checked_mul(2).and_then(|v| v.checked_mul(kv_per_half))
            .ok_or_else(|| "kv_elems overflow".to_string())?;
        let total_bytes = (crate::cartridge::SESS_HEADER_BYTES as u64)
            .checked_add((gdp_slot_ids.len() as u64) * 4)
            .and_then(|v| v.checked_add((attn_slot_ids.len() as u64) * 4))
            .and_then(|v| v.checked_add((ssm_elems as u64) * 4))
            .and_then(|v| v.checked_add((conv_elems as u64) * 4))
            .and_then(|v| v.checked_add((kv_elems as u64) * 2))
            .and_then(|v| v.checked_add(crate::cartridge::SESS_TRAILER_BYTES as u64))
            .ok_or_else(|| "session total_bytes overflow".to_string())?;
        if total_bytes > crate::cartridge::SESS_MAX_FILE_BYTES {
            return Err(format!("session size ({total_bytes} B) exceeds 8 GiB limit"));
        }

        let mut gdp_ssm = Vec::new();
        gdp_ssm.try_reserve_exact(ssm_elems).map_err(|_| "OOM allocating session gdp_ssm".to_string())?;
        gdp_ssm.resize(ssm_elems, 0.0f32);
        let mut gdp_conv = Vec::new();
        gdp_conv.try_reserve_exact(conv_elems).map_err(|_| "OOM allocating session gdp_conv".to_string())?;
        gdp_conv.resize(conv_elems, 0.0f32);
        let ssm_ptr = self.gdp_ssm_buf.contents().as_ptr() as *const f32;
        let conv_ptr = self.gdp_conv_buf.contents().as_ptr() as *const f32;
        for (i, &sid) in gdp_slot_ids.iter().enumerate() {
            let dense = self.gdp_slot_to_dense[&sid] as usize;
            unsafe {
                std::ptr::copy_nonoverlapping(ssm_ptr.add(dense * GDP_SLOT_ELEMS), gdp_ssm.as_mut_ptr().add(i * GDP_SLOT_ELEMS), GDP_SLOT_ELEMS);
                std::ptr::copy_nonoverlapping(conv_ptr.add(dense * conv_stride), gdp_conv.as_mut_ptr().add(i * conv_stride), conv_stride);
            }
        }

        let mut kv_f16 = Vec::new();
        kv_f16.try_reserve_exact(kv_elems).map_err(|_| "OOM allocating session kv_f16".to_string())?;
        kv_f16.resize(kv_elems, 0u16);
        let kv_ptr = self.kv_buf.contents().as_ptr() as *const u16;
        for (i, &sid) in attn_slot_ids.iter().enumerate() {
            let dense = self.attn_slot_to_dense[&sid] as usize;
            let src_k = dense * 2 * self.kv_cap * ATTN_KV_STRIDE;
            let src_v = src_k + self.kv_cap * ATTN_KV_STRIDE;
            let dst_k = i * 2 * kv_per_half;
            let dst_v = dst_k + kv_per_half;
            if kv_per_half > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(kv_ptr.add(src_k), kv_f16.as_mut_ptr().add(dst_k), kv_per_half);
                    std::ptr::copy_nonoverlapping(kv_ptr.add(src_v), kv_f16.as_mut_ptr().add(dst_v), kv_per_half);
                }
            }
        }

        let meta = SessionMeta {
            num_loops: num_loops as u32,
            pos: pos as u32,
            flags: if self.lora_enabled { CART_FLAG_HAS_LORA } else { 0 },
            lora_rank: if self.lora_enabled { self.lora_rank } else { 0 },
            lora_scale: if self.lora_enabled { self.lora_scale } else { 0.0 },
            n_tokens_encoded: pos as u64,
            config_sha256: self.config_sha256,
            tokenizer_sha256: self.tokenizer_sha256,
            lora_sha256: if self.lora_enabled { self.lora_sha256 } else { [0u8; 32] },
            quant_profile: self.quant_profile.clone(),
            model_sha256: self.model_sha256,
        };
        Ok(DorySession { meta, gdp_slot_ids, attn_slot_ids, gdp_ssm, gdp_conv, kv_f16, sha256: [0u8; 32] })
    }

    /// Export full bit-exact `.dorysession` v1 (FP32 GDP + FP32 conv + FP16 NoPE KV).
    pub fn export_session(&mut self, num_loops: usize) -> DorySession {
        self.try_export_session(num_loops).expect("export_session failed")
    }

    /// Shared strict ABI, hash, LoRA, and payload-length validation for `.dorysession` v1.
    fn validate_session_compat(&self, sess: &DorySession, expected_loops: usize, expected_adapter: bool) -> Result<(), String> {
        if !(1..=MAX_LOOPS).contains(&expected_loops) {
            return Err(format!("invalid requested K={expected_loops}"));
        }
        if sess.meta.num_loops as usize != expected_loops {
            return Err(format!("session num_loops={} != requested K={expected_loops}", sess.meta.num_loops));
        }
        let exp_gdp = self.gdp_slot_ids_for_loops(expected_loops);
        let exp_attn = self.attn_slot_ids_for_loops(expected_loops);
        if sess.gdp_slot_ids != exp_gdp {
            return Err("session GDP slot layout mismatch".into());
        }
        if sess.attn_slot_ids != exp_attn {
            return Err("session Attn slot layout mismatch".into());
        }
        if sess.meta.config_sha256 != self.config_sha256 || sess.meta.tokenizer_sha256 != self.tokenizer_sha256 {
            return Err("session config/tokenizer hash mismatch".into());
        }
        if sess.meta.quant_profile != self.quant_profile || sess.meta.model_sha256 != self.model_sha256 {
            return Err("session quant_profile/model_sha256 mismatch".into());
        }
        let has_lora = (sess.meta.flags & CART_FLAG_HAS_LORA) != 0;
        if has_lora != expected_adapter {
            return Err(format!("session adapter flag ({has_lora}) != requested ({expected_adapter})"));
        }
        if has_lora {
            if !self.lora_loaded
                || sess.meta.lora_sha256 != self.lora_sha256
                || sess.meta.lora_rank != self.lora_rank
                || (sess.meta.lora_scale - self.lora_scale).abs() > 1e-6
            {
                return Err("session LoRA hash/rank/scale mismatch".into());
            }
        }
        let pos = sess.meta.pos as usize;
        let exp_ssm = exp_gdp.len().checked_mul(GDP_SLOT_ELEMS).ok_or_else(|| "ssm len overflow".to_string())?;
        let exp_conv = exp_gdp.len().checked_mul(3 * GDP_CH).ok_or_else(|| "conv len overflow".to_string())?;
        let exp_kv = exp_attn
            .len()
            .checked_mul(2)
            .and_then(|v| v.checked_mul(pos))
            .and_then(|v| v.checked_mul(ATTN_KV_STRIDE))
            .ok_or_else(|| "kv len overflow".to_string())?;
        if sess.gdp_ssm.len() != exp_ssm || sess.gdp_conv.len() != exp_conv || sess.kv_f16.len() != exp_kv {
            return Err("session payload vector lengths do not match header dimensions".into());
        }
        Ok(())
    }

    /// Mount a bit-exact `.dorysession` v1 (FP32 GDP + FP32 conv + FP16 NoPE KV) in ~50-290 ms!
    pub fn mount_session(&mut self, sess: &DorySession, expected_loops: usize, expected_adapter: bool) -> Result<(), String> {
        self.validate_session_compat(sess, expected_loops, expected_adapter)?;
        let pos = sess.meta.pos as usize;
        self.reset_all();
        self.try_ensure_kv_cap(pos.max(1))?;
        self.lora_enabled = expected_adapter;
        self.active_loops = expected_loops;
        self.pos = pos;

        let conv_stride = 3 * GDP_CH;
        let ssm_ptr = self.gdp_ssm_buf.contents().as_ptr() as *mut f32;
        let conv_ptr = self.gdp_conv_buf.contents().as_ptr() as *mut f32;
        for (i, &sid) in sess.gdp_slot_ids.iter().enumerate() {
            let dense = self.gdp_slot_to_dense[&sid] as usize;
            unsafe {
                std::ptr::copy_nonoverlapping(sess.gdp_ssm.as_ptr().add(i * GDP_SLOT_ELEMS), ssm_ptr.add(dense * GDP_SLOT_ELEMS), GDP_SLOT_ELEMS);
                std::ptr::copy_nonoverlapping(sess.gdp_conv.as_ptr().add(i * conv_stride), conv_ptr.add(dense * conv_stride), conv_stride);
            }
        }

        let kv_per_half = pos * ATTN_KV_STRIDE;
        let kv_ptr = self.kv_buf.contents().as_ptr() as *mut u16;
        if kv_per_half > 0 {
            for (i, &sid) in sess.attn_slot_ids.iter().enumerate() {
                let dense = self.attn_slot_to_dense[&sid] as usize;
                let dst_k = dense * 2 * self.kv_cap * ATTN_KV_STRIDE;
                let dst_v = dst_k + self.kv_cap * ATTN_KV_STRIDE;
                let src_k = i * 2 * kv_per_half;
                let src_v = src_k + kv_per_half;
                unsafe {
                    std::ptr::copy_nonoverlapping(sess.kv_f16.as_ptr().add(src_k), kv_ptr.add(dst_k), kv_per_half);
                    std::ptr::copy_nonoverlapping(sess.kv_f16.as_ptr().add(src_v), kv_ptr.add(dst_v), kv_per_half);
                }
            }
        }
        Ok(())
    }

    /// Experimental Zero-RoPE Per-File Splice:
    /// Concatenates NoPE KV caches `[S_0 || S_1 || ...]` along sequence axis (zero RoPE rotation needed!)
    /// and composes GDP states via `Delta_Centered` (`S_base + sum_i (S_i - S_base)` or mean if no base),
    /// zeroing conv history at the splice boundary.
    pub fn mount_spliced_sessions(
        &mut self,
        sessions: &[&DorySession],
        base_session: Option<&DorySession>,
        expected_loops: usize,
        expected_adapter: bool,
    ) -> Result<(), String> {
        if sessions.is_empty() {
            return Err("sessions must be non-empty".into());
        }
        let exp_gdp = self.gdp_slot_ids_for_loops(expected_loops);
        let exp_attn = self.attn_slot_ids_for_loops(expected_loops);
        if let Some(base) = base_session {
            self.validate_session_compat(base, expected_loops, expected_adapter)?;
        }
        let mut total_pos = 0usize;
        for s in sessions {
            self.validate_session_compat(s, expected_loops, expected_adapter)?;
            total_pos = total_pos.checked_add(s.meta.pos as usize).ok_or_else(|| "spliced total_pos overflow".to_string())?;
        }
        self.reset_all();
        self.try_ensure_kv_cap(total_pos.max(1))?;
        self.lora_enabled = expected_adapter;
        self.active_loops = expected_loops;
        self.pos = total_pos;

        // 1. Compose GDP states (Delta_Centered if base_session provided, else arithmetic mean)
        let ssm_ptr = self.gdp_ssm_buf.contents().as_ptr() as *mut f32;
        let inv_n = 1.0f32 / (sessions.len() as f32);
        for (i, &sid) in exp_gdp.iter().enumerate() {
            let dense = self.gdp_slot_to_dense[&sid] as usize;
            let dst = unsafe { std::slice::from_raw_parts_mut(ssm_ptr.add(dense * GDP_SLOT_ELEMS), GDP_SLOT_ELEMS) };
            let off = i * GDP_SLOT_ELEMS;
            if let Some(base) = base_session {
                let bs = &base.gdp_ssm[off..off + GDP_SLOT_ELEMS];
                dst.copy_from_slice(bs);
                for s in sessions {
                    let ss = &s.gdp_ssm[off..off + GDP_SLOT_ELEMS];
                    for j in 0..GDP_SLOT_ELEMS {
                        dst[j] += ss[j] - bs[j];
                    }
                }
            } else {
                dst.fill(0.0);
                for s in sessions {
                    let ss = &s.gdp_ssm[off..off + GDP_SLOT_ELEMS];
                    for j in 0..GDP_SLOT_ELEMS {
                        dst[j] += ss[j] * inv_n;
                    }
                }
            }
        }
        // Conv history stays zeroed at splice seam!

        // 2. Concatenate Zero-RoPE NoPE KV caches along sequence axis!
        let kv_ptr = self.kv_buf.contents().as_ptr() as *mut u16;
        let mut cursor = 0usize;
        for s in sessions {
            let spos = s.meta.pos as usize;
            let kv_per_half = spos * ATTN_KV_STRIDE;
            if kv_per_half > 0 {
                for (i, &sid) in exp_attn.iter().enumerate() {
                    let dense = self.attn_slot_to_dense[&sid] as usize;
                    let dst_k = (dense * 2 * self.kv_cap + cursor) * ATTN_KV_STRIDE;
                    let dst_v = (dense * 2 * self.kv_cap + self.kv_cap + cursor) * ATTN_KV_STRIDE;
                    let src_k = i * 2 * kv_per_half;
                    let src_v = src_k + kv_per_half;
                    unsafe {
                        std::ptr::copy_nonoverlapping(s.kv_f16.as_ptr().add(src_k), kv_ptr.add(dst_k), kv_per_half);
                        std::ptr::copy_nonoverlapping(s.kv_f16.as_ptr().add(src_v), kv_ptr.add(dst_v), kv_per_half);
                    }
                }
            }
            cursor += spos;
        }
        Ok(())
    }

    /// Export current GDP fast-weight states into a `.dorycart` v1 (0 B KV, 0 B conv, BF16 RNE, PyTorch [hv, k, v] layout!).
    pub fn export_cartridge(&mut self, num_loops: usize, n_tokens_encoded: u64) -> DoryCartridge {
        self.flush_pending_gdp().expect("flush_pending_gdp failed before export_cartridge");
        let slot_ids = self.gdp_slot_ids_for_loops(num_loops);
        let mut states_bf16 = vec![0u16; slot_ids.len() * GDP_SLOT_ELEMS];
        let ssm_ptr = self.gdp_ssm_buf.contents().as_ptr() as *const f32;

        for (si, &sid) in slot_ids.iter().enumerate() {
            let dense = self.gdp_slot_to_dense[&sid] as usize;
            let src_base = dense * GDP_SLOT_ELEMS;
            let dst_base = si * GDP_SLOT_ELEMS;
            // Transpose GPU [hv, v(32), k(64)] -> canonical PyTorch [hv, k(64), v(32)] BF16 RNE
            for hv in 0..GDP_HV {
                for k in 0..GDP_KHD {
                    for v in 0..GDP_VHD {
                        let val = unsafe { *ssm_ptr.add(src_base + (hv * GDP_VHD + v) * GDP_KHD + k) };
                        states_bf16[dst_base + (hv * GDP_KHD + k) * GDP_VHD + v] = f32_to_bf16_rne(val);
                    }
                }
            }
        }

        let meta = CartridgeMeta {
            num_loops: num_loops as u32,
            n_vh: GDP_HV as u32,
            khd: GDP_KHD as u32,
            vhd: GDP_VHD as u32,
            flags: if self.lora_enabled { CART_FLAG_HAS_LORA } else { 0 },
            lora_rank: if self.lora_enabled { self.lora_rank } else { 0 },
            lora_scale: if self.lora_enabled { self.lora_scale } else { 0.0 },
            n_tokens_encoded,
            config_sha256: self.config_sha256,
            tokenizer_sha256: self.tokenizer_sha256,
            lora_sha256: if self.lora_enabled { self.lora_sha256 } else { [0u8; 32] },
            quant_profile: self.quant_profile.clone(),
            model_sha256: self.model_sha256,
        };
        DoryCartridge { meta, slot_ids, states_bf16, sha256: [0u8; 32] }
    }

    /// Mount a `.dorycart` v1 into live FP32 GDP states with strict ABI & hash checks,
    /// zeroing attention KV and conv history at the cartridge boundary.
    pub fn mount_cartridge(&mut self, cart: &DoryCartridge, expected_loops: usize, expected_adapter: bool) -> Result<(), String> {
        if (cart.meta.n_vh as usize, cart.meta.khd as usize, cart.meta.vhd as usize) != (GDP_HV, GDP_KHD, GDP_VHD) {
            return Err("cartridge GDP dimensions do not match model".into());
        }
        if cart.meta.num_loops as usize != expected_loops {
            return Err(format!("cartridge num_loops={} does not match requested K={expected_loops}", cart.meta.num_loops));
        }
        let expected_slots = self.gdp_slot_ids_for_loops(expected_loops);
        if cart.slot_ids != expected_slots {
            return Err("cartridge slot_ids do not match model GDP slot layout".into());
        }
        if cart.meta.config_sha256 != self.config_sha256 {
            return Err("cartridge config_sha256 mismatch".into());
        }
        if cart.meta.tokenizer_sha256 != self.tokenizer_sha256 {
            return Err("cartridge tokenizer_sha256 mismatch".into());
        }
        if cart.meta.quant_profile != self.quant_profile {
            return Err(format!(
                "cartridge quant_profile '{}' does not match engine '{}'",
                cart.meta.quant_profile, self.quant_profile
            ));
        }
        if cart.meta.model_sha256 != [0u8; 32] && cart.meta.model_sha256 != self.model_sha256 {
            return Err("cartridge model_sha256 fingerprint does not match loaded GGUF layout".into());
        }
        let cart_has_lora = (cart.meta.flags & CART_FLAG_HAS_LORA) != 0;
        if cart_has_lora != expected_adapter {
            return Err(format!("cartridge adapter flag ({cart_has_lora}) does not match request ({expected_adapter})"));
        }
        if cart_has_lora {
            if !self.lora_loaded {
                return Err("cartridge requires LoRA, but no .dorylora is loaded".into());
            }
            if cart.meta.lora_sha256 != self.lora_sha256
                || cart.meta.lora_rank != self.lora_rank
                || (cart.meta.lora_scale - self.lora_scale).abs() > 1e-6
            {
                return Err("cartridge LoRA hash/rank/scale mismatch".into());
            }
        }
        self.reset_all();
        self.lora_enabled = expected_adapter;
        self.active_loops = expected_loops;
        let ssm_ptr = self.gdp_ssm_buf.contents().as_ptr() as *mut f32;
        for (si, &sid) in cart.slot_ids.iter().enumerate() {
            let dense = self.gdp_slot_to_dense[&sid] as usize;
            let dst_base = dense * GDP_SLOT_ELEMS;
            let src_base = si * GDP_SLOT_ELEMS;
            for hv in 0..GDP_HV {
                for v in 0..GDP_VHD {
                    for k in 0..GDP_KHD {
                        let b = cart.states_bf16[src_base + (hv * GDP_KHD + k) * GDP_VHD + v];
                        unsafe {
                            *ssm_ptr.add(dst_base + (hv * GDP_VHD + v) * GDP_KHD + k) = bf16_to_f32(b);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn try_ensure_kv_cap(&mut self, needed: usize) -> Result<(), String> {
        if needed <= self.kv_cap {
            return Ok(());
        }
        let mut new_cap = self.kv_cap;
        while new_cap < needed {
            new_cap = new_cap.checked_mul(2).ok_or_else(|| "KV capacity overflow".to_string())?;
        }
        let new_bytes = MAX_ATTN_SLOTS
            .checked_mul(2)
            .and_then(|v| v.checked_mul(new_cap))
            .and_then(|v| v.checked_mul(ATTN_KV_STRIDE * 2))
            .ok_or_else(|| "KV byte size overflow".to_string())?;
        let new_kv = self.gpu.try_buffer_replacing(new_bytes, self.kv_buf.length())
            .ok_or_else(|| format!("KV cache OOM growing to {new_cap} tokens ({} MiB)", new_bytes >> 20))?;
        if self.pos > 0 {
            let copy_bytes = self.pos * ATTN_KV_STRIDE * 2;
            let mut copies = Vec::with_capacity(MAX_ATTN_SLOTS * 2);
            for s in 0..MAX_ATTN_SLOTS {
                let old_k = s * 2 * self.kv_cap * ATTN_KV_STRIDE * 2;
                let old_v = old_k + self.kv_cap * ATTN_KV_STRIDE * 2;
                let new_k = s * 2 * new_cap * ATTN_KV_STRIDE * 2;
                let new_v = new_k + new_cap * ATTN_KV_STRIDE * 2;
                copies.push((&self.kv_buf, old_k, &new_kv, new_k, copy_bytes));
                copies.push((&self.kv_buf, old_v, &new_kv, new_v, copy_bytes));
            }
            self.gpu.try_blit_copies(&copies, "grow_kv")?;
        }
        self.kv_buf = new_kv;
        self.kv_cap = new_cap;
        Ok(())
    }

    #[inline]
    fn bind_all_bufs(&self, enc: &Enc) {
        enc.buf(&self.w_buf, 0, 0);
        enc.buf(&self.pb_buf, 0, 1);
        enc.buf(&self.a_buf, 0, 2);
        enc.buf(&self.kv_buf, 0, 3);
        enc.buf(&self.l_buf, 0, 4);
        enc.buf(&self.toks_buf, 0, 6);
        enc.buf(&self.cond_buf, 0, 7);
        enc.buf(&self.gdp_conv_buf, 0, 9);
        enc.buf(&self.gdp_ssm_buf, 0, 10);
        enc.buf(&self.lora_buf, 0, 11);
        enc.buf(&self.gdp_pend_buf, 0, 12);
        enc.buf(&self.gdp_raw_pend_buf, 0, 13);
        enc.buf(&self.draft_a_buf, 0, 14);
        enc.buf(&self.draft_w_buf, 0, 15);
        enc.buf(&self.draft_p_buf, 0, 16);
    }

    fn enc_commit_draft_taps(&mut self, enc: &Enc, start_row: usize, count: usize) {
        let Some(offs) = self.draft_offs else { return; };
        let kv_dim = (DRAFT_NKV * DRAFT_HD) as u32;
        let mut off = 0usize;
        while off < count {
            let sub = (count - off).min(16);
            let tap_in = self.dsc.taps_tmp + ((start_row + off) * 4 * H) as u32;
            // 1. tap_proj: (sub, 12288) -> (sub, 768)
            let ga = DraftGemvArgs {
                w_off: offs.tap_proj_f16, in_off: tap_in, out_off: self.dsc.ctx_h_tmp, out_h_off: 0,
                rows: DRAFT_DIM as u32, cols: (4 * H) as u32, m_tokens: sub as u32,
                add_to_out: 0, in_from_a: 0, to_main_a: 0,
            };
            enc.pso(&self.psos.draft_gemv); enc.bytes(&ga, 5); enc.dispatch((DRAFT_DIM.div_ceil(4), 1, 1), 128); enc.barrier();
            // 2. tap_norm in-place
            let na = DraftNormArgs { in_off: self.dsc.ctx_h_tmp, out_off: self.dsc.ctx_h_tmp, w_off: offs.tap_norm_f32, dim: DRAFT_DIM as u32, eps: 1e-6 };
            enc.pso(&self.psos.draft_rmsnorm); enc.bytes(&na, 5); enc.dispatch((sub, 1, 1), 32); enc.barrier();

            let write_head = (self.draft_ctx_head + self.draft_ctx_len) % DRAFT_CTX_CAP;
            for l in 0..DRAFT_LAYERS {
                let lo = offs.layers[l];
                // k_proj -> k_norm -> ring_append
                let gk = DraftGemvArgs {
                    w_off: lo.k_f16, in_off: self.dsc.ctx_h_tmp, out_off: self.dsc.ctx_kv_tmp, out_h_off: 0,
                    rows: kv_dim, cols: DRAFT_DIM as u32, m_tokens: sub as u32,
                    add_to_out: 0, in_from_a: 0, to_main_a: 0,
                };
                enc.pso(&self.psos.draft_gemv); enc.bytes(&gk, 5); enc.dispatch(((kv_dim as usize).div_ceil(4), 1, 1), 128); enc.barrier();
                let kn = DraftNormArgs { in_off: self.dsc.ctx_kv_tmp, out_off: self.dsc.ctx_kv_tmp, w_off: lo.k_norm_f32, dim: DRAFT_HD as u32, eps: 1e-6 };
                enc.pso(&self.psos.draft_rmsnorm); enc.bytes(&kn, 5); enc.dispatch((sub * DRAFT_NKV, 1, 1), 32); enc.barrier();
                let rk = DraftRingArgs { src_off: self.dsc.ctx_kv_tmp, dst_base: self.dsc.ctx_k[l], write_head: write_head as u32, cap: DRAFT_CTX_CAP as u32, dim: kv_dim };
                enc.pso(&self.psos.draft_ring_append); enc.bytes(&rk, 5); enc.dispatch((1, sub, 1), 256); enc.barrier();

                // v_proj -> ring_append
                let gv = DraftGemvArgs {
                    w_off: lo.v_f16, in_off: self.dsc.ctx_h_tmp, out_off: self.dsc.ctx_kv_tmp, out_h_off: 0,
                    rows: kv_dim, cols: DRAFT_DIM as u32, m_tokens: sub as u32,
                    add_to_out: 0, in_from_a: 0, to_main_a: 0,
                };
                enc.pso(&self.psos.draft_gemv); enc.bytes(&gv, 5); enc.dispatch(((kv_dim as usize).div_ceil(4), 1, 1), 128); enc.barrier();
                let rv = DraftRingArgs { src_off: self.dsc.ctx_kv_tmp, dst_base: self.dsc.ctx_v[l], write_head: write_head as u32, cap: DRAFT_CTX_CAP as u32, dim: kv_dim };
                enc.pso(&self.psos.draft_ring_append); enc.bytes(&rv, 5); enc.dispatch((1, sub, 1), 256); enc.barrier();
            }
            // Advance circular ring buffer pointers
            let total = self.draft_ctx_len + sub;
            if total > DRAFT_CTX_CAP {
                let overflow = total - DRAFT_CTX_CAP;
                self.draft_ctx_head = (self.draft_ctx_head + overflow) % DRAFT_CTX_CAP;
                self.draft_ctx_len = DRAFT_CTX_CAP;
            } else {
                self.draft_ctx_len = total;
            }
            off += sub;
        }
    }

    /// Run `DoryDraftV1` in ONE Metal command buffer (committing any pending taps, running the 2-layer
    /// 8-pos masked block drafter + shared target `lm_head` + `argmax_rows`), returning `k` (`1..=7`) draft tokens!
    pub fn draft_propose(&mut self, anchor_tok: u32, k: usize) -> Result<Vec<u32>, String> {
        let Some(offs) = self.draft_offs else { return Ok(Vec::new()); };
        let k = k.clamp(1, DRAFT_SLOTS);
        if (anchor_tok as usize) >= VOCAB {
            return Err("draft anchor token out of range".into());
        }
        unsafe { *(self.toks_buf.contents().as_ptr() as *mut u32) = anchor_tok; }

        let cb = self.gpu.cmd();
        let enc = Enc::new(&cb);
        self.bind_all_bufs(&enc);

        // 0. Commit any newly accepted post-GDP target taps into drafter's circular KV ring!
        if self.draft_pending_taps > 0 {
            let n = self.draft_pending_taps;
            self.draft_pending_taps = 0;
            self.enc_commit_draft_taps(&enc, 0, n);
        }

        // 1. Embed anchor_tok using target's embed_tokens -> A[sc.h], then emb_proj -> DA[anc_h]
        let ea = EmbedArgs {
            emb_lo: self.embed.off as u32, emb_hi: (self.embed.off >> 32) as u32,
            row_bytes: self.embed.row_bytes, ty: self.embed.ty, out_off: self.sc.h,
        };
        enc.pso(&self.psos.embed); enc.bytes(&ea, 5); enc.dispatch((1, 1, 1), 256); enc.barrier();

        let ep = DraftGemvArgs {
            w_off: offs.emb_proj_f16, in_off: self.sc.h, out_off: self.dsc.anc_h, out_h_off: 0,
            rows: DRAFT_DIM as u32, cols: H as u32, m_tokens: 1,
            add_to_out: 0, in_from_a: 1, to_main_a: 0,
        };
        enc.pso(&self.psos.draft_gemv); enc.bytes(&ep, 5); enc.dispatch((DRAFT_DIM.div_ceil(4), 1, 1), 128); enc.barrier();

        // 2. Build x_blk[8, 768] = [anc_h, mask_emb[0..7]]
        let ba = DraftBlkArgs { anc_off: self.dsc.anc_h, mask_off: offs.mask_emb_f32, out_off: self.dsc.x_blk };
        enc.pso(&self.psos.draft_build_blk); enc.bytes(&ba, 5); enc.dispatch((DRAFT_DIM / 256, DRAFT_BLOCK_LEN, 1), 256); enc.barrier();

        // 3. Two DraftBlocks on 8-token block attending to cached context ring
        let kv_dim = (DRAFT_NKV * DRAFT_HD) as u32;
        for l in 0..DRAFT_LAYERS {
            let lo = offs.layers[l];
            let n1 = DraftNormArgs { in_off: self.dsc.x_blk, out_off: self.dsc.h_blk, w_off: lo.norm1_f32, dim: DRAFT_DIM as u32, eps: 1e-6 };
            enc.pso(&self.psos.draft_rmsnorm); enc.bytes(&n1, 5); enc.dispatch((DRAFT_BLOCK_LEN, 1, 1), 32); enc.barrier();

            let gq = DraftGemvArgs { w_off: lo.q_f16, in_off: self.dsc.h_blk, out_off: self.dsc.q_blk, out_h_off: 0, rows: DRAFT_DIM as u32, cols: DRAFT_DIM as u32, m_tokens: DRAFT_BLOCK_LEN as u32, add_to_out: 0, in_from_a: 0, to_main_a: 0 };
            let gk = DraftGemvArgs { w_off: lo.k_f16, in_off: self.dsc.h_blk, out_off: self.dsc.k_blk, out_h_off: 0, rows: kv_dim, cols: DRAFT_DIM as u32, m_tokens: DRAFT_BLOCK_LEN as u32, add_to_out: 0, in_from_a: 0, to_main_a: 0 };
            let gv = DraftGemvArgs { w_off: lo.v_f16, in_off: self.dsc.h_blk, out_off: self.dsc.v_blk, out_h_off: 0, rows: kv_dim, cols: DRAFT_DIM as u32, m_tokens: DRAFT_BLOCK_LEN as u32, add_to_out: 0, in_from_a: 0, to_main_a: 0 };
            enc.pso(&self.psos.draft_gemv);
            enc.bytes(&gq, 5); enc.dispatch((DRAFT_DIM.div_ceil(4), 1, 1), 128);
            enc.bytes(&gk, 5); enc.dispatch(((kv_dim as usize).div_ceil(4), 1, 1), 128);
            enc.bytes(&gv, 5); enc.dispatch(((kv_dim as usize).div_ceil(4), 1, 1), 128);
            enc.barrier();

            let qn = DraftNormArgs { in_off: self.dsc.q_blk, out_off: self.dsc.q_blk, w_off: lo.q_norm_f32, dim: DRAFT_HD as u32, eps: 1e-6 };
            let kn = DraftNormArgs { in_off: self.dsc.k_blk, out_off: self.dsc.k_blk, w_off: lo.k_norm_f32, dim: DRAFT_HD as u32, eps: 1e-6 };
            enc.pso(&self.psos.draft_rmsnorm);
            enc.bytes(&qn, 5); enc.dispatch((DRAFT_BLOCK_LEN * DRAFT_NQ, 1, 1), 32);
            enc.bytes(&kn, 5); enc.dispatch((DRAFT_BLOCK_LEN * DRAFT_NKV, 1, 1), 32);
            enc.barrier();

            let sa = DraftSdpaArgs {
                q_off: self.dsc.q_blk, blk_k_off: self.dsc.k_blk, blk_v_off: self.dsc.v_blk,
                ctx_k_base: self.dsc.ctx_k[l], ctx_v_base: self.dsc.ctx_v[l], out_off: self.dsc.attn_out,
                ctx_head: self.draft_ctx_head as u32, ctx_len: self.draft_ctx_len as u32, ctx_cap: DRAFT_CTX_CAP as u32,
            };
            enc.pso(&self.psos.draft_sdpa); enc.bytes(&sa, 5); enc.dispatch((DRAFT_NQ, DRAFT_BLOCK_LEN, 1), 32); enc.barrier();

            let go = DraftGemvArgs { w_off: lo.o_f16, in_off: self.dsc.attn_out, out_off: self.dsc.x_blk, out_h_off: 0, rows: DRAFT_DIM as u32, cols: DRAFT_DIM as u32, m_tokens: DRAFT_BLOCK_LEN as u32, add_to_out: 1, in_from_a: 0, to_main_a: 0 };
            enc.pso(&self.psos.draft_gemv); enc.bytes(&go, 5); enc.dispatch((DRAFT_DIM.div_ceil(4), 1, 1), 128); enc.barrier();

            let n2 = DraftNormArgs { in_off: self.dsc.x_blk, out_off: self.dsc.h_blk, w_off: lo.norm2_f32, dim: DRAFT_DIM as u32, eps: 1e-6 };
            enc.pso(&self.psos.draft_rmsnorm); enc.bytes(&n2, 5); enc.dispatch((DRAFT_BLOCK_LEN, 1, 1), 32); enc.barrier();

            let gg = DraftGemvArgs { w_off: lo.gate_f16, in_off: self.dsc.h_blk, out_off: self.dsc.ff_gate, out_h_off: 0, rows: DRAFT_FF as u32, cols: DRAFT_DIM as u32, m_tokens: DRAFT_BLOCK_LEN as u32, add_to_out: 0, in_from_a: 0, to_main_a: 0 };
            let gu = DraftGemvArgs { w_off: lo.up_f16, in_off: self.dsc.h_blk, out_off: self.dsc.ff_up, out_h_off: 0, rows: DRAFT_FF as u32, cols: DRAFT_DIM as u32, m_tokens: DRAFT_BLOCK_LEN as u32, add_to_out: 0, in_from_a: 0, to_main_a: 0 };
            enc.pso(&self.psos.draft_gemv);
            enc.bytes(&gg, 5); enc.dispatch((DRAFT_FF.div_ceil(4), 1, 1), 128);
            enc.bytes(&gu, 5); enc.dispatch((DRAFT_FF.div_ceil(4), 1, 1), 128);
            enc.barrier();

            let sw = DraftSwigluArgs { gate_off: self.dsc.ff_gate, up_off: self.dsc.ff_up, n_total: (DRAFT_BLOCK_LEN * DRAFT_FF) as u32 };
            enc.pso(&self.psos.draft_swiglu); enc.bytes(&sw, 5); enc.dispatch(((DRAFT_BLOCK_LEN * DRAFT_FF).div_ceil(256), 1, 1), 256); enc.barrier();

            let gd = DraftGemvArgs { w_off: lo.down_f16, in_off: self.dsc.ff_gate, out_off: self.dsc.x_blk, out_h_off: 0, rows: DRAFT_DIM as u32, cols: DRAFT_FF as u32, m_tokens: DRAFT_BLOCK_LEN as u32, add_to_out: 1, in_from_a: 0, to_main_a: 0 };
            enc.pso(&self.psos.draft_gemv); enc.bytes(&gd, 5); enc.dispatch((DRAFT_DIM.div_ceil(4), 1, 1), 128); enc.barrier();
        }

        // 4. out_norm + out_proj on positions 1..=k -> A[sc.norm] (and A[sc.norm_h] if k >= 5)
        let on = DraftNormArgs { in_off: self.dsc.x_blk + DRAFT_DIM as u32, out_off: self.dsc.h_blk, w_off: offs.out_norm_f32, dim: DRAFT_DIM as u32, eps: 1e-6 };
        enc.pso(&self.psos.draft_rmsnorm); enc.bytes(&on, 5); enc.dispatch((k, 1, 1), 32); enc.barrier();

        let op = DraftGemvArgs {
            w_off: offs.out_proj_f16, in_off: self.dsc.h_blk, out_off: self.sc.norm,
            out_h_off: if k >= 5 { self.sc.norm_h } else { 0 },
            rows: H as u32, cols: DRAFT_DIM as u32, m_tokens: k as u32,
            add_to_out: 0, in_from_a: 0, to_main_a: 1,
        };
        enc.pso(&self.psos.draft_gemv); enc.bytes(&op, 5); enc.dispatch((H.div_ceil(4), 1, 1), 128); enc.barrier();

        // 5. Shared target LM head + multi-row deterministic GPU argmax -> TOKS[16..16+k]!
        self.enc_lm_head_all_rows(&enc, k);
        let ara = ArgmaxRowsArgs { val_off: self.sc.argmax_val, idx_off: self.sc.argmax_idx, out_tok_off: MAX_VERIFY_M as u32 };
        enc.barrier();
        enc.pso(&self.psos.argmax_rows_s1); enc.bytes(&ara, 5); enc.dispatch((256, k, 1), 256); enc.barrier();
        enc.pso(&self.psos.argmax_rows_s2); enc.bytes(&ara, 5); enc.dispatch((1, k, 1), 256);

        enc.end();
        cb.commit();
        try_wait_ok(&cb, "dory_draft_propose")?;

        let mut out = vec![0u32; k];
        unsafe {
            std::ptr::copy_nonoverlapping(
                (self.toks_buf.contents().as_ptr() as *const u32).add(MAX_VERIFY_M),
                out.as_mut_ptr(),
                k,
            );
        }
        Ok(out)
    }

    #[inline]
    fn enc_gemv_m1_aux(&self, enc: &Enc, w: WRef, in_f32: u32, out_f32: u32, cond_off: u32, has_cond: bool, epilogue: u32, to_logits: bool, aux0: u32, aux1: u32, aux2: u32) {
        let fa = GemvFuseArgs {
            w_lo: w.off as u32,
            w_hi: (w.off >> 32) as u32,
            row_bytes: w.row_bytes,
            ty: w.ty,
            in_off: in_f32,
            out_off: out_f32,
            rows: w.rows,
            cols: w.cols,
            cond_off,
            has_cond: if has_cond { 1 } else { 0 },
            epilogue,
            aux0,
            aux1,
            aux2,
        };
        let (pso, rows_per_tg) = if to_logits {
            if w.ty == T_Q4_K {
                (&self.psos.q4k_lm_nr4, 16usize)
            } else if w.ty == crate::gguf::T_Q6_K {
                (&self.psos.q6k_lm_nr2, 8usize)
            } else if w.ty == T_Q8_0 {
                (&self.psos.q8_lm_nr4, 16usize)
            } else if w.ty == T_BF16 {
                (&self.psos.bf16_lm_nr2, 8usize)
            } else {
                (&self.psos.lm_gemv_fast_nr4, 16usize)
            }
        } else if w.ty == T_Q4_K && epilogue == 2 && w.rows < 512 {
            (&self.psos.q4k_nr1_agate, 4usize)
        } else if w.ty == T_Q4_K && w.rows >= 512 {
            match epilogue {
                0 => (&self.psos.q4k_nr4_plain, 16usize),
                3 => (&self.psos.q4k_nr4_res, 16usize),
                4 => (&self.psos.q4k_nr4_relu2, 16usize),
                5 => (&self.psos.q4k_nr4_kv, 16usize),
                6 => (&self.psos.q4k_nr4_conv, 16usize),
                _ => (&self.psos.gemv_fast_nr4, 16usize),
            }
        } else if w.ty == T_Q8_0 && w.rows < 512 {
            match epilogue {
                2 => (&self.psos.q8_nr1_agate, 4usize),
                7 => (&self.psos.q8_nr1_decay, 4usize),
                8 => (&self.psos.q8_nr1_beta, 4usize),
                _ => (&self.psos.gemv_fast_nr1, 4usize),
            }
        } else if w.ty == T_Q8_0 && w.rows >= 512 {
            match epilogue {
                0 => (&self.psos.q8_nr4_plain, 16usize),
                3 => (&self.psos.q8_nr4_res, 16usize),
                4 => (&self.psos.q8_nr4_relu2, 16usize),
                5 => (&self.psos.q8_nr4_kv, 16usize),
                6 => (&self.psos.q8_nr4_conv, 16usize),
                _ => (&self.psos.gemv_fast_nr4, 16usize),
            }
        } else if w.ty == T_BF16 {
            match epilogue {
                2 => (&self.psos.bf16_nr1_agate, 4usize),
                7 => (&self.psos.bf16_nr1_decay, 4usize),
                8 => (&self.psos.bf16_nr1_beta, 4usize),
                5 => (&self.psos.bf16_nr1_kv, 4usize),
                4 => (&self.psos.bf16_nr2_relu2, 8usize),
                0 if w.rows >= 8192 => (&self.psos.bf16_nr2_plain, 8usize),
                0 => (&self.psos.bf16_nr1_plain, 4usize),
                3 if w.rows >= 8192 => (&self.psos.bf16_nr2_res, 8usize),
                3 => (&self.psos.bf16_nr1_res, 4usize),
                6 if w.rows >= 8192 => (&self.psos.bf16_nr2_conv, 8usize),
                6 => (&self.psos.bf16_nr1_conv, 4usize),
                _ if w.rows >= 8192 => (&self.psos.gemv_fast_nr2, 8usize),
                _ => (&self.psos.gemv_fast_nr1, 4usize),
            }
        } else if w.rows >= 512 {
            (&self.psos.gemv_fast_nr4, 16usize)
        } else {
            (&self.psos.gemv_fast_nr1, 4usize)
        };
        enc.pso(pso);
        enc.bytes(&fa, 5);
        enc.dispatch(((w.rows as usize).div_ceil(rows_per_tg), 1, 1), 128);
    }

    #[inline]
    fn enc_gemv_m1_fast(&self, enc: &Enc, w: WRef, in_f32: u32, out_f32: u32, cond_off: u32, has_cond: bool, epilogue: u32, to_logits: bool) {
        self.enc_gemv_m1_aux(enc, w, in_f32, out_f32, cond_off, has_cond, epilogue, to_logits, 0, 0, 0);
    }

    #[inline]
    fn enc_linear(&self, enc: &Enc, w: WRef, in_f32: u32, in_h: u32, out_f32: u32, m: usize, add_to_out: bool) {
        if m == 1 {
            self.enc_gemv_m1_fast(enc, w, in_f32, out_f32, 0, false, if add_to_out { 1 } else { 0 }, false);
            return;
        }
        let use_mt = m >= 5 && !add_to_out && in_h != 0;
        let args = GemmArgs {
            w_lo: w.off as u32,
            w_hi: (w.off >> 32) as u32,
            row_bytes: w.row_bytes,
            ty: w.ty,
            in_off: if use_mt { in_h } else { in_f32 },
            out_off: out_f32,
            rows: w.rows,
            cols: w.cols,
            m_total: m as u32,
            add_to_out: if add_to_out { 1 } else { 0 },
        };
        if use_mt {
            let use64 = m >= 32;
            let pso = match (use64, w.ty) {
                (false, T_BF16) => &self.psos.gemm16_bf16,
                (false, T_Q8_0) => &self.psos.gemm16_q8,
                (false, T_Q4_K) => &self.psos.gemm16_q4k,
                (true, T_BF16) => &self.psos.gemm64_bf16,
                (true, T_Q8_0) => &self.psos.gemm64_q8,
                (true, T_Q4_K) => &self.psos.gemm64_q4k,
                _ => panic!("unsupported weight ty {}", w.ty),
            };
            let nrb = if use64 { 64 } else { 16 };
            enc.pso(pso);
            enc.bytes(&args, 5);
            enc.dispatch(((w.rows as usize).div_ceil(32), m.div_ceil(nrb), 1), 128);
        } else if m <= 4 {
            enc.pso(&self.psos.gemv_m[m - 1]);
            enc.bytes(&args, 5);
            enc.dispatch(((w.rows as usize).div_ceil(4), 1, 1), 128);
        } else {
            let mut off_t = 0usize;
            while off_t < m {
                let chunk = (m - off_t).min(4);
                let ca = GemmArgs {
                    in_off: in_f32 + (off_t * w.cols as usize) as u32,
                    out_off: out_f32 + (off_t * w.rows as usize) as u32,
                    m_total: chunk as u32,
                    ..args
                };
                enc.pso(&self.psos.gemv_m[chunk - 1]);
                enc.bytes(&ca, 5);
                enc.dispatch(((w.rows as usize).div_ceil(4), 1, 1), 128);
                off_t += chunk;
            }
        }
    }

    fn enc_lora_gdp_down_concurrent(&self, enc: &Enc, li: usize, x_off: u32, m: usize) -> bool {
        let targets: [u32; 4] = [0, 1, 2, 3];
        let mut any = false;
        let stride = (m * 32) as u32;
        enc.pso(&self.psos.lora_down);
        for (idx, &proj_id) in targets.iter().enumerate() {
            let Some(&slot) = self.lora_slots.get(&(li, proj_id)) else { continue; };
            any = true;
            let da = LoraDownArgs {
                x_off,
                tmp_off: self.sc.lora_tmp + (idx as u32) * stride,
                a_off: slot.a_off,
                in_dim: slot.in_dim,
                rank: self.lora_rank,
                m_tokens: m as u32,
            };
            enc.bytes(&da, 5);
            enc.dispatch((self.lora_rank as usize, m, 1), 128);
        }
        any
    }

    fn enc_lora_gdp_up_concurrent(&self, enc: &Enc, li: usize, m: usize) {
        let targets: [(u32, u32); 4] = [
            (0, self.sc.gdp_q),
            (1, self.sc.gdp_k),
            (2, self.sc.gdp_v),
            (3, self.sc.gdp_b),
        ];
        let stride = (m * 32) as u32;
        enc.pso(&self.psos.lora_up_add);
        for (idx, &(proj_id, out_off)) in targets.iter().enumerate() {
            let Some(&slot) = self.lora_slots.get(&(li, proj_id)) else { continue; };
            let ua = LoraUpArgs {
                tmp_off: self.sc.lora_tmp + (idx as u32) * stride,
                out_off,
                b_off: slot.b_off,
                out_dim: slot.out_dim,
                rank: self.lora_rank,
                m_tokens: m as u32,
                scale: self.lora_scale,
            };
            enc.bytes(&ua, 5);
            enc.dispatch(((slot.out_dim as usize).div_ceil(256), m, 1), 256);
        }
        enc.barrier();
    }

    fn enc_layer(&self, enc: &Enc, li: usize, loop_slot: Option<usize>, slot_id: u32, x_off: u32, m: usize, pos0: usize, k: usize, replay_n: usize, save_snaps: bool, read_bank: usize, write_bank: usize) {
        let layer = &self.layers[li];
        let use_mt = m >= 5;
        let cond = loop_slot.map(|ls| self.cond_map[&(k, ls, li)]);

        // 1. RMSNorm (+ AdaLN if li >= 14) -> A_NORM (and A_NORM_H if prefill)
        let nma = NormModArgs {
            in_off: x_off,
            out_off: self.sc.norm,
            out_h_off: if use_mt { self.sc.norm_h } else { 0 },
            w_off: layer.norm_w_off,
            gamma1_off: cond.map_or(0, |c| c.gamma1),
            beta_off: cond.map_or(0, |c| c.beta),
            has_cond: if cond.is_some() { 1 } else { 0 },
            eps: self.eps,
        };
        enc.pso(&self.psos.rmsnorm_mod);
        enc.bytes(&nma, 5);
        enc.dispatch((m, 1, 1), 256);
        enc.barrier();

        // 2. Optional rank-256 LoopConditioning adapter: h = h + up_proj(agate * down_proj(h))
        if let (Some(c), Some(dp), Some(up)) = (cond, layer.down_proj, layer.up_proj) {
            if m == 1 {
                self.enc_gemv_m1_fast(enc, dp, self.sc.norm, self.sc.adapt_mid, c.agate, true, 2, false);
                enc.barrier();

                let ua = GemvFuseArgs {
                    w_lo: up.off as u32, w_hi: (up.off >> 32) as u32,
                    row_bytes: up.row_bytes, ty: up.ty,
                    in_off: self.sc.adapt_mid, out_off: self.sc.norm,
                    rows: up.rows, cols: up.cols,
                    cond_off: 0, has_cond: 0, epilogue: 1,
                    aux0: 0, aux1: 0, aux2: 0,
                };
                enc.pso(&self.psos.up256_add_m1);
                enc.bytes(&ua, 5);
                enc.dispatch(((up.rows as usize).div_ceil(16), 1, 1), 128);
                enc.barrier();
            } else {
                self.enc_linear(enc, dp, self.sc.norm, self.sc.norm_h, self.sc.adapt_mid, m, false);
                enc.barrier();

                let sa = ScaleHalfArgs {
                    buf_off: self.sc.adapt_mid,
                    h_off: if use_mt { self.sc.adapt_mid_h } else { 0 },
                    cond_off: c.agate,
                    dim: LOOP_R as u32,
                    m_tokens: m as u32,
                };
                enc.pso(&self.psos.scale_vec);
                enc.bytes(&sa, 5);
                enc.dispatch((1, m, 1), 256);
                enc.barrier();

                if use_mt {
                    self.enc_linear(enc, up, self.sc.adapt_mid, self.sc.adapt_mid_h, self.sc.mixer_out, m, false);
                    enc.barrier();
                    let aa = AddGateArgs {
                        dst_off: self.sc.norm,
                        src_off: self.sc.mixer_out,
                        h_off: self.sc.norm_h,
                        gate_off: 0,
                        has_gate: 0,
                        dim: H as u32,
                        m_tokens: m as u32,
                    };
                    enc.pso(&self.psos.res_gate);
                    enc.bytes(&aa, 5);
                    enc.dispatch((H.div_ceil(256), m, 1), 256);
                    enc.barrier();
                } else {
                    self.enc_linear(enc, up, self.sc.adapt_mid, 0, self.sc.norm, m, true);
                    enc.barrier();
                }
            }
        }

        // 3. Mixer (GDP / NoPE Attn / ReLU^2 MLP) -> A_MIXER_OUT
        match layer.mixer {
            Mixer::Gdp { z, v, k: wk, q, b, a, out, conv_w_off, dt_off, alog_off, gnorm_w_off } => {
                let dense_slot = self.gdp_slot_to_dense[&slot_id];
                let use_spec_conv = save_snaps || replay_n > 0;
                if m == 1 && !self.lora_enabled && !use_spec_conv {
                    // Fused conv1d_m1 + decay + beta directly inside v/k/q/a/b GEMV epilogues (-34 dispatches & -34 barriers/tok!)
                    self.enc_gemv_m1_fast(enc, z, self.sc.norm, self.sc.gdp_z, 0, false, 0, false);
                    self.enc_gemv_m1_aux(enc, v, self.sc.norm, self.sc.gdp_conv_out, 0, false, 6, false, conv_w_off, 0, dense_slot);
                    self.enc_gemv_m1_aux(enc, wk, self.sc.norm, self.sc.gdp_conv_out, 0, false, 6, false, conv_w_off, GDP_V_CH as u32, dense_slot);
                    self.enc_gemv_m1_aux(enc, q, self.sc.norm, self.sc.gdp_conv_out, 0, false, 6, false, conv_w_off, (GDP_V_CH + GDP_K_CH) as u32, dense_slot);
                    self.enc_gemv_m1_aux(enc, a, self.sc.norm, self.sc.gdp_decay, 0, false, 7, false, dt_off, alog_off, 0);
                    self.enc_gemv_m1_aux(enc, b, self.sc.norm, self.sc.gdp_beta, 0, false, 8, false, 0, 0, 0);
                    enc.barrier();
                } else {
                    self.enc_linear(enc, z, self.sc.norm, self.sc.norm_h, self.sc.gdp_z, m, false);
                    self.enc_linear(enc, v, self.sc.norm, self.sc.norm_h, self.sc.gdp_v, m, false);
                    self.enc_linear(enc, wk, self.sc.norm, self.sc.norm_h, self.sc.gdp_k, m, false);
                    self.enc_linear(enc, q, self.sc.norm, self.sc.norm_h, self.sc.gdp_q, m, false);
                    self.enc_linear(enc, b, self.sc.norm, self.sc.norm_h, self.sc.gdp_b, m, false);
                    self.enc_linear(enc, a, self.sc.norm, self.sc.norm_h, self.sc.gdp_a, m, false);
                    // Dispatch LoRA down concurrently with base GEMVs -> saves 34 GPU barriers/tok when LoRA is ON!
                    let has_lora = if self.lora_enabled { self.enc_lora_gdp_down_concurrent(enc, li, self.sc.norm, m) } else { false };
                    enc.barrier();

                    if has_lora {
                        self.enc_lora_gdp_up_concurrent(enc, li, m);
                    }

                    if use_spec_conv {
                        let csa = GdpConvSpecArgs {
                            v_off: self.sc.gdp_v,
                            k_off: self.sc.gdp_k,
                            q_off: self.sc.gdp_q,
                            a_off: self.sc.gdp_a,
                            b_off: self.sc.gdp_b,
                            conv_out_off: self.sc.gdp_conv_out,
                            decay_off: self.sc.gdp_decay,
                            beta_off: self.sc.gdp_beta,
                            conv_w_off, dt_off, alog_off,
                            slot_idx: dense_slot,
                            m_tokens: m as u32,
                            replay_n: replay_n as u32,
                            save_snaps: if save_snaps { 1 } else { 0 },
                            read_bank: read_bank as u32,
                            write_bank: write_bank as u32,
                        };
                        enc.pso(&self.psos.gdp_conv_spec);
                        enc.bytes(&csa, 5);
                        enc.dispatch((GDP_CH.div_ceil(256), 1, 1), 256);
                        enc.barrier();
                    } else {
                        let ca = GdpConvArgs {
                            v_off: self.sc.gdp_v,
                            k_off: self.sc.gdp_k,
                            q_off: self.sc.gdp_q,
                            a_off: self.sc.gdp_a,
                            b_off: self.sc.gdp_b,
                            conv_out_off: self.sc.gdp_conv_out,
                            decay_off: self.sc.gdp_decay,
                            beta_off: self.sc.gdp_beta,
                            conv_w_off, dt_off, alog_off,
                            slot_idx: dense_slot,
                            m_tokens: m as u32,
                        };
                        if m == 1 {
                            enc.pso(&self.psos.gdp_conv_m1);
                            enc.bytes(&ca, 5);
                            enc.dispatch((GDP_CH.div_ceil(256), 1, 1), 256);
                            enc.barrier();
                        } else {
                            enc.pso(&self.psos.gdp_conv_prefill);
                            enc.bytes(&ca, 5);
                            enc.dispatch((GDP_CH.div_ceil(256), m.div_ceil(16), 1), 256);
                            enc.barrier();

                            enc.pso(&self.psos.gdp_conv_save);
                            enc.bytes(&ca, 5);
                            enc.dispatch((GDP_CH.div_ceil(256), 1, 1), 256);
                        }
                    }
                }

                // Register-resident Householder-3 GDP Recurrence (+ 1-slot ping-pong rs_replay!)
                let ra = GdpRecArgs {
                    conv_out_off: self.sc.gdp_conv_out,
                    decay_off: self.sc.gdp_decay,
                    beta_off: self.sc.gdp_beta,
                    out_off: self.sc.gdp_rec_out,
                    slot_idx: dense_slot,
                    m_tokens: m as u32,
                    replay_n: replay_n as u32,
                    save_snaps: if save_snaps { 1 } else { 0 },
                    read_bank: read_bank as u32,
                };
                enc.pso(&self.psos.gdp_rec);
                enc.bytes(&ra, 5);
                enc.dispatch_2d((GDP_VHD / 4, GDP_HV, 1), (32, 4, 1));
                enc.barrier();

                // Exact Gated Group RMSNorm (SiLU(z) BEFORE normalizing 8 groups of 384!)
                let ona = GdpOutNormArgs {
                    out_off: self.sc.gdp_rec_out,
                    z_off: self.sc.gdp_z,
                    y_off: self.sc.gdp_norm_out,
                    y_h_off: if use_mt { self.sc.gdp_norm_h } else { 0 },
                    w_off: gnorm_w_off,
                    eps: self.eps,
                };
                enc.pso(&self.psos.gdp_out_norm);
                enc.bytes(&ona, 5);
                enc.dispatch((GDP_HK, m, 1), 96);
                enc.barrier();

                if m == 1 {
                    self.enc_gemv_m1_fast(enc, out, self.sc.gdp_norm_out, x_off, cond.map_or(0, |c| c.gate1), cond.is_some(), 3, false);
                    enc.barrier();
                } else {
                    self.enc_linear(enc, out, self.sc.gdp_norm_out, self.sc.gdp_norm_h, self.sc.mixer_out, m, false);
                    enc.barrier();
                }
            }
            Mixer::Attn { q, k: wk, v, o } => {
                let dense_slot = self.attn_slot_to_dense[&slot_id] as usize;
                let kv_off_elems = (dense_slot * 2 * self.kv_cap * ATTN_KV_STRIDE) as u64;
                if m == 1 {
                    // Fused NoPE KV store directly inside k/v GEMV epilogues (-10 dispatches & -10 barriers/tok!)
                    let k_dst = kv_off_elems + (pos0 * ATTN_KV_STRIDE) as u64;
                    let v_dst = kv_off_elems + ((self.kv_cap + pos0) * ATTN_KV_STRIDE) as u64;
                    self.enc_gemv_m1_fast(enc, q, self.sc.norm, self.sc.attn_q, 0, false, 0, false);
                    self.enc_gemv_m1_aux(enc, wk, self.sc.norm, 0, 0, false, 5, false, k_dst as u32, (k_dst >> 32) as u32, 0);
                    self.enc_gemv_m1_aux(enc, v, self.sc.norm, 0, 0, false, 5, false, v_dst as u32, (v_dst >> 32) as u32, 0);
                    enc.barrier();
                } else {
                    self.enc_linear(enc, q, self.sc.norm, self.sc.norm_h, self.sc.attn_q, m, false);
                    self.enc_linear(enc, wk, self.sc.norm, self.sc.norm_h, self.sc.attn_k, m, false);
                    self.enc_linear(enc, v, self.sc.norm, self.sc.norm_h, self.sc.attn_v, m, false);
                    enc.barrier();

                    let ksa = KvStoreArgs {
                        k_off: self.sc.attn_k,
                        v_off: self.sc.attn_v,
                        kv_off_lo: kv_off_elems as u32,
                        kv_off_hi: (kv_off_elems >> 32) as u32,
                        kv_cap: self.kv_cap as u32,
                        pos0: pos0 as u32,
                    };
                    enc.pso(&self.psos.kv_store);
                    enc.bytes(&ksa, 5);
                    enc.dispatch((ATTN_NKV, m, 1), ATTN_HD);
                    enc.barrier();
                }

                let scale = 1.0f32 / (ATTN_HD as f32).sqrt();
                if m <= MAX_VERIFY_M && (pos0 + m) > 128 {
                    let ssa = SdpaSplitArgs {
                        q_off: self.sc.attn_q,
                        part_off: self.sc.attn_part,
                        out_off: self.sc.attn_out,
                        out_h_off: if use_mt { self.sc.attn_out_h } else { 0 },
                        kv_off_lo: kv_off_elems as u32,
                        kv_off_hi: (kv_off_elems >> 32) as u32,
                        kv_cap: self.kv_cap as u32,
                        pos0: pos0 as u32,
                        scale,
                    };
                    enc.pso(&self.psos.sdpa_splitk);
                    enc.bytes(&ssa, 5);
                    enc.dispatch((ATTN_NKV, SPLITS, m), 32);
                    enc.barrier();

                    enc.pso(&self.psos.sdpa_reduce);
                    enc.bytes(&ssa, 5);
                    enc.dispatch((ATTN_NQ, m, 1), 32);
                    enc.barrier();
                } else {
                    let sa = SdpaArgs {
                        q_off: self.sc.attn_q,
                        out_off: self.sc.attn_out,
                        out_h_off: if use_mt { self.sc.attn_out_h } else { 0 },
                        kv_off_lo: kv_off_elems as u32,
                        kv_off_hi: (kv_off_elems >> 32) as u32,
                        kv_cap: self.kv_cap as u32,
                        pos0: pos0 as u32,
                        scale,
                    };
                    enc.pso(&self.psos.sdpa);
                    enc.bytes(&sa, 5);
                    enc.dispatch((ATTN_NKV, m, 1), 32);
                    enc.barrier();
                }

                if m == 1 {
                    self.enc_gemv_m1_fast(enc, o, self.sc.attn_out, x_off, cond.map_or(0, |c| c.gate1), cond.is_some(), 3, false);
                    enc.barrier();
                } else {
                    self.enc_linear(enc, o, self.sc.attn_out, self.sc.attn_out_h, self.sc.mixer_out, m, false);
                    enc.barrier();
                }
            }
            Mixer::Mlp { up, down } => {
                if m == 1 {
                    self.enc_gemv_m1_fast(enc, up, self.sc.norm, self.sc.ff_up, 0, false, 4, false);
                    enc.barrier();
                } else {
                    self.enc_linear(enc, up, self.sc.norm, self.sc.norm_h, self.sc.ff_up, m, false);
                    enc.barrier();

                    let ra = Relu2Args {
                        buf_off: self.sc.ff_up,
                        h_off: if use_mt { self.sc.ff_up_h } else { 0 },
                        n_total: (m * FF) as u32,
                    };
                    enc.pso(&self.psos.relu2);
                    enc.bytes(&ra, 5);
                    enc.dispatch(((m * FF).div_ceil(256), 1, 1), 256);
                    enc.barrier();
                }

                if m == 1 {
                    self.enc_gemv_m1_fast(enc, down, self.sc.ff_up, x_off, cond.map_or(0, |c| c.gate1), cond.is_some(), 3, false);
                    enc.barrier();
                } else {
                    self.enc_linear(enc, down, self.sc.ff_up, self.sc.ff_up_h, self.sc.mixer_out, m, false);
                    enc.barrier();
                }
            }
        }

        // 4. Residual add (already fused into final mixer projection for M=1!)
        if m > 1 {
            let rga = AddGateArgs {
                dst_off: x_off,
                src_off: self.sc.mixer_out,
                h_off: 0,
                gate_off: cond.map_or(0, |c| c.gate1),
                has_gate: if cond.is_some() { 1 } else { 0 },
                dim: H as u32,
                m_tokens: m as u32,
            };
            enc.pso(&self.psos.res_gate);
            enc.bytes(&rga, 5);
            enc.dispatch((H.div_ceil(256), m, 1), 256);
            enc.barrier();
        }
    }

    /// Fallible forward pass (used by HTTP server so KV OOM / bad K never aborts the process).
    pub fn try_forward(&mut self, tokens: &[u32], num_loops: usize, compute_logits: bool) -> Result<&[f32], String> {
        if tokens.is_empty() {
            return Err("tokens must be non-empty".into());
        }
        if tokens.iter().any(|&t| (t as usize) >= VOCAB) {
            return Err(format!("token id out of vocab range 0..{VOCAB}"));
        }
        if !(1..=MAX_LOOPS).contains(&num_loops) {
            return Err(format!("num_loops must be 1..={MAX_LOOPS}"));
        }
        if self.pos > 0 && num_loops != self.active_loops {
            return Err(format!("cannot switch num_loops from {} to {num_loops} mid-context (pos={}); call reset_all() first", self.active_loops, self.pos));
        }
        if self.pending_replay_n > 0 && (self.pending_loops != num_loops || tokens.len() > MAX_VERIFY_M) {
            self.flush_pending_gdp()?;
        }
        self.active_loops = num_loops;
        self.try_ensure_kv_cap(self.pos + tokens.len())?;

        let mut idx = 0usize;
        while idx < tokens.len() {
            let chunk = &tokens[idx..(idx + MAX_BATCH).min(tokens.len())];
            let is_last = idx + chunk.len() == tokens.len();
            let mode = if compute_logits && is_last { LogitMode::LastOnly } else { LogitMode::None };
            self.forward_chunk(chunk, num_loops, mode, false, false)?;
            idx += chunk.len();
        }
        Ok(unsafe { std::slice::from_raw_parts(self.l_buf.contents().as_ptr() as *const f32, VOCAB) })
    }

    /// Greedy forward pass with 2-stage deterministic GPU argmax inside the same command buffer
    /// (eliminates 512 KiB CPU logit scan per token!).
    pub fn try_forward_greedy(&mut self, tokens: &[u32], num_loops: usize) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err("tokens must be non-empty".into());
        }
        if tokens.iter().any(|&t| (t as usize) >= VOCAB) {
            return Err(format!("token id out of vocab range 0..{VOCAB}"));
        }
        if !(1..=MAX_LOOPS).contains(&num_loops) {
            return Err(format!("num_loops must be 1..={MAX_LOOPS}"));
        }
        if self.pos > 0 && num_loops != self.active_loops {
            return Err(format!("cannot switch num_loops from {} to {num_loops} mid-context (pos={}); call reset_all() first", self.active_loops, self.pos));
        }
        if self.pending_replay_n > 0 && (self.pending_loops != num_loops || tokens.len() > MAX_VERIFY_M) {
            self.flush_pending_gdp()?;
        }
        self.active_loops = num_loops;
        self.try_ensure_kv_cap(self.pos + tokens.len())?;

        let mut idx = 0usize;
        while idx < tokens.len() {
            let chunk = &tokens[idx..(idx + MAX_BATCH).min(tokens.len())];
            let is_last = idx + chunk.len() == tokens.len();
            let mode = if is_last { LogitMode::LastArgmax } else { LogitMode::None };
            self.forward_chunk(chunk, num_loops, mode, false, false)?;
            idx += chunk.len();
        }
        Ok(unsafe { *(self.toks_buf.contents().as_ptr() as *const u32).add(1) })
    }

    /// All-row M=1..16 target verification pass: computes logits for ALL M rows into `l_buf[0..M*VOCAB]`
    /// and (when `gpu_argmax` is true) returns the M deterministic GPU argmax token IDs.
    pub fn try_verify_chunk(&mut self, tokens: &[u32], num_loops: usize, gpu_argmax: bool) -> Result<Vec<u32>, String> {
        let m = tokens.len();
        if m == 0 || m > MAX_VERIFY_M {
            return Err(format!("verify chunk len {m} must be in 1..={MAX_VERIFY_M}"));
        }
        if tokens.iter().any(|&t| (t as usize) >= VOCAB) {
            return Err(format!("token id out of vocab range 0..{VOCAB}"));
        }
        if !(1..=MAX_LOOPS).contains(&num_loops) {
            return Err(format!("num_loops must be 1..={MAX_LOOPS}"));
        }
        if self.pos > 0 && num_loops != self.active_loops {
            return Err(format!("cannot switch num_loops from {} to {num_loops} mid-context (pos={}); call reset_all() first", self.active_loops, self.pos));
        }
        if self.pending_replay_n > 0 && self.pending_loops != num_loops {
            self.flush_pending_gdp()?;
        }
        self.active_loops = num_loops;
        self.try_ensure_kv_cap(self.pos + m)?;
        self.forward_chunk(tokens, num_loops, LogitMode::AllRows { gpu_argmax }, false, false)?;
        if gpu_argmax {
            let mut out = vec![0u32; m];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (self.toks_buf.contents().as_ptr() as *const u32).add(MAX_VERIFY_M),
                    out.as_mut_ptr(),
                    m,
                );
            }
            Ok(out)
        } else {
            Ok(Vec::new())
        }
    }

    /// Read FP32 logits for row `row` (0..MAX_VERIFY_M) after `try_verify_chunk`.
    pub fn logits_row(&self, row: usize) -> &[f32] {
        assert!(row < MAX_VERIFY_M, "row {row} >= MAX_VERIFY_M");
        unsafe {
            std::slice::from_raw_parts(
                (self.l_buf.contents().as_ptr() as *const f32).add(row * VOCAB),
                VOCAB,
            )
        }
    }

    /// Snapshot ONLY the exact active GDP + conv slots for `num_loops` (handles non-contiguous slots!).
    pub fn snapshot_state(&mut self, num_loops: usize) -> DoryStateSnapshot {
        self.flush_pending_gdp().expect("flush_pending_gdp failed before snapshot_state");
        let slot_ids = self.gdp_slot_ids_for_loops(num_loops);
        let dense_slots: Vec<usize> = slot_ids.iter().map(|sid| self.gdp_slot_to_dense[sid] as usize).collect();
        let n_slots = dense_slots.len();
        let conv_stride = 3 * GDP_CH;
        let mut gdp_ssm = vec![0f32; n_slots * GDP_SLOT_ELEMS];
        let mut gdp_conv = vec![0f32; n_slots * conv_stride];
        let ssm_ptr = self.gdp_ssm_buf.contents().as_ptr() as *const f32;
        let conv_ptr = self.gdp_conv_buf.contents().as_ptr() as *const f32;
        for (i, &dense) in dense_slots.iter().enumerate() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ssm_ptr.add(dense * GDP_SLOT_ELEMS),
                    gdp_ssm.as_mut_ptr().add(i * GDP_SLOT_ELEMS),
                    GDP_SLOT_ELEMS,
                );
                std::ptr::copy_nonoverlapping(
                    conv_ptr.add(dense * conv_stride),
                    gdp_conv.as_mut_ptr().add(i * conv_stride),
                    conv_stride,
                );
            }
        }
        DoryStateSnapshot { pos: self.pos, num_loops, dense_slots, gdp_ssm, gdp_conv }
    }

    /// Restore an exact GDP + conv + KV-pos snapshot.
    pub fn restore_state(&mut self, snap: &DoryStateSnapshot) {
        self.pos = snap.pos;
        self.active_loops = snap.num_loops;
        self.pending_replay_n = 0;
        let conv_stride = 3 * GDP_CH;
        let ssm_ptr = self.gdp_ssm_buf.contents().as_ptr() as *mut f32;
        let conv_ptr = self.gdp_conv_buf.contents().as_ptr() as *mut f32;
        for (i, &dense) in snap.dense_slots.iter().enumerate() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    snap.gdp_ssm.as_ptr().add(i * GDP_SLOT_ELEMS),
                    ssm_ptr.add(dense * GDP_SLOT_ELEMS),
                    GDP_SLOT_ELEMS,
                );
                std::ptr::copy_nonoverlapping(
                    snap.gdp_conv.as_ptr().add(i * conv_stride),
                    conv_ptr.add(dense * conv_stride),
                    conv_stride,
                );
            }
        }
    }

    /// Transactional greedy speculative verification oracle (Step 1: snapshot + exact prefix commit).
    /// Returns `(emitted_tokens, n_accepted_drafts)` where `emitted_tokens.len() == n_accepted_drafts + 1`
    /// and the engine state is cleanly committed at `pos0 + n_accepted_drafts + 1`.
    pub fn verify_greedy_snapshot(&mut self, anchor_tok: u32, draft_toks: &[u32], num_loops: usize) -> Result<(Vec<u32>, usize), String> {
        let k = draft_toks.len();
        let m = 1 + k;
        assert!(m <= MAX_VERIFY_M, "verify block {m} > MAX_VERIFY_M");
        if self.pos > 0 && num_loops != self.active_loops {
            return Err(format!("cannot switch num_loops from {} to {num_loops} mid-context", self.active_loops));
        }
        let snap = self.snapshot_state(num_loops);
        let mut cand = Vec::with_capacity(m);
        cand.push(anchor_tok);
        cand.extend_from_slice(draft_toks);

        // Defer draft-ring ingestion until accepted prefix is known (Astra P1 fix!)
        self.active_loops = num_loops;
        self.try_ensure_kv_cap(self.pos + m)?;
        self.forward_chunk(&cand, num_loops, LogitMode::AllRows { gpu_argmax: true }, false, true)?;
        let mut target_toks = vec![0u32; m];
        unsafe {
            std::ptr::copy_nonoverlapping(
                (self.toks_buf.contents().as_ptr() as *const u32).add(MAX_VERIFY_M),
                target_toks.as_mut_ptr(),
                m,
            );
        }
        let mut accepted = 0usize;
        while accepted < k && draft_toks[accepted] == target_toks[accepted] {
            accepted += 1;
        }
        let emitted = target_toks[..=accepted].to_vec();
        if accepted < k {
            // Partial or zero accept: roll back GDP+conv+pos to pre-verify snapshot and replay ONLY committed prefix!
            self.restore_state(&snap);
            self.forward_chunk(&cand[..=accepted], num_loops, LogitMode::None, false, false)?;
        } else if self.draft_loaded && num_loops == 2 {
            self.draft_pending_taps = m;
        }
        Ok((emitted, accepted))
    }

    /// Zero-snapshot 1-slot ping-pong `rs_replay` greedy speculative verifier (Step 2, harvested from qwen4-metal!).
    /// ZERO 30 MiB snapshot copies, ZERO replay forward pass on partial accept.
    pub fn verify_greedy_rs_replay(&mut self, anchor_tok: u32, draft_toks: &[u32], num_loops: usize) -> Result<(Vec<u32>, usize), String> {
        if draft_toks.is_empty() {
            let nxt = self.try_forward_greedy(&[anchor_tok], num_loops)?;
            return Ok((vec![nxt], 0));
        }
        let k = draft_toks.len();
        let m = 1 + k;
        if m > MAX_VERIFY_M {
            return Err(format!("rs_replay block {m} > MAX_VERIFY_M"));
        }
        if (anchor_tok as usize) >= VOCAB || draft_toks.iter().any(|&t| (t as usize) >= VOCAB) {
            return Err(format!("token id out of vocab range 0..{VOCAB}"));
        }
        if !(1..=MAX_LOOPS).contains(&num_loops) {
            return Err(format!("num_loops must be 1..={MAX_LOOPS}"));
        }
        if self.pos > 0 && num_loops != self.active_loops {
            return Err(format!("cannot switch num_loops from {} to {num_loops} mid-context", self.active_loops));
        }
        self.ensure_spec_bufs()?;
        if self.pending_replay_n > 0 && self.pending_loops != num_loops {
            self.flush_pending_gdp()?;
        }
        self.active_loops = num_loops;
        self.try_ensure_kv_cap(self.pos + m)?;

        let mut cand = Vec::with_capacity(m);
        cand.push(anchor_tok);
        cand.extend_from_slice(draft_toks);

        let write_bank = 1 - self.pending_bank;
        self.forward_chunk(&cand, num_loops, LogitMode::AllRows { gpu_argmax: true }, true, false)?;

        let mut target_toks = vec![0u32; m];
        unsafe {
            std::ptr::copy_nonoverlapping(
                (self.toks_buf.contents().as_ptr() as *const u32).add(MAX_VERIFY_M),
                target_toks.as_mut_ptr(),
                m,
            );
        }

        let mut accepted = 0usize;
        while accepted < k && draft_toks[accepted] == target_toks[accepted] {
            accepted += 1;
        }
        let n_commit = accepted + 1;
        self.pending_bank = write_bank;
        self.pending_replay_n = n_commit;
        self.pending_loops = num_loops;
        self.pos += n_commit;
        if self.draft_loaded && num_loops == 2 {
            self.draft_pending_taps = n_commit;
        }

        Ok((target_toks[..=accepted].to_vec(), accepted))
    }

    #[inline]
    fn enc_lm_head_all_rows(&self, enc: &Enc, m: usize) {
        if m == 1 {
            self.enc_gemv_m1_fast(enc, self.lm_head, self.sc.norm, 0, 0, false, 0, true);
            return;
        }
        let w = self.lm_head;
        let use_mt = m >= 5;
        let args = GemmArgs {
            w_lo: w.off as u32,
            w_hi: (w.off >> 32) as u32,
            row_bytes: w.row_bytes,
            ty: w.ty,
            in_off: if use_mt { self.sc.norm_h } else { self.sc.norm },
            out_off: 0,
            rows: w.rows,
            cols: w.cols,
            m_total: m as u32,
            add_to_out: 0,
        };
        if use_mt {
            let pso = match w.ty {
                T_BF16 => &self.psos.lm_mt16_bf16,
                T_Q8_0 => &self.psos.lm_mt16_q8,
                crate::gguf::T_Q6_K => &self.psos.lm_mt16_q6k,
                T_Q4_K => &self.psos.lm_mt16_q4k,
                _ => panic!("unsupported lm_head ty {}", w.ty),
            };
            enc.pso(pso);
            enc.bytes(&args, 5);
            enc.dispatch(((w.rows as usize).div_ceil(32), m.div_ceil(16), 1), 128);
        } else {
            enc.pso(&self.psos.lm_gemv_m[m - 1]);
            enc.bytes(&args, 5);
            enc.dispatch(((w.rows as usize).div_ceil(4), 1, 1), 128);
        }
    }

    /// Measure true hardware GPU execution time (GPUStartTime..GPUEndTime) vs CPU encoding time!
    pub fn profile_decode(&mut self, num_loops: usize, iters: usize) {
        self.reset_all();
        let _ = self.forward(&[1, 100, 200, 300], num_loops, true);
        let mut t_cpu_enc = 0.0f64;
        let mut t_gpu_hw = 0.0f64;
        let mut t_wall = 0.0f64;
        let mut t_in_gpu = 0.0f64;
        let mut t_rec_gpu = 0.0f64;
        let mut t_out_gpu = 0.0f64;
        let mut t_lm_gpu = 0.0f64;

        for it in 0..iters {
            self.ensure_kv_cap_for_profile();
            let pos0 = self.pos;
            unsafe { *(self.toks_buf.contents().as_ptr() as *mut u32) = 100 + (it as u32 % 500); }

            // Full pipelined CB measurement (CPU encode vs HW GPU time vs total wall)
            let tw0 = std::time::Instant::now();
            let cb = self.gpu.cmd();
            let enc = Enc::new(&cb);
            self.bind_all_bufs(&enc);
            let ea = EmbedArgs { emb_lo: self.embed.off as u32, emb_hi: (self.embed.off >> 32) as u32, row_bytes: self.embed.row_bytes, ty: self.embed.ty, out_off: self.sc.h };
            enc.pso(&self.psos.embed); enc.bytes(&ea, 5); enc.dispatch((1, 1, 1), 256); enc.barrier();
            for li in 0..N_INPUT { self.enc_layer(&enc, li, None, li as u32, self.sc.h, 1, pos0, num_loops, 0, false, 0, 1); }
            let c1 = CopyArgs { src_off: self.sc.h, dst_off: self.sc.input_h, n_total: H as u32 };
            let c2 = CopyArgs { src_off: self.sc.h, dst_off: self.sc.state, n_total: H as u32 };
            enc.pso(&self.psos.copy_f32);
            enc.bytes(&c1, 5); enc.dispatch((H.div_ceil(256), 1, 1), 256);
            enc.bytes(&c2, 5); enc.dispatch((H.div_ceil(256), 1, 1), 256);
            enc.barrier();
            for lp in 0..num_loops {
                let sm = self.seam_map[&(num_loops, lp)];
                let sea = SeamEntryArgs { state_off: self.sc.state, input_h_off: self.sc.input_h, entry_off: self.sc.entry, entry_h_off: 0, x_off: self.sc.h, norm_w_off: self.seam_entry_norm_off, eg1_off: sm.eg1, eb_off: sm.eb, imix_off: sm.imix, loop_idx: lp as u32, eps: self.eps };
                enc.pso(&self.psos.seam_entry); enc.bytes(&sea, 5); enc.dispatch((1, 1, 1), 256); enc.barrier();
                let slot_off = (lp * N_LAYERS) as u32;
                for li in N_INPUT..(N_INPUT + N_RECURRENT) { self.enc_layer(&enc, li, Some(lp), li as u32 + slot_off, self.sc.h, 1, pos0, num_loops, 0, false, 0, 1); }
                self.enc_linear(&enc, self.state_proj, self.sc.entry, 0, self.sc.proj_entry, 1, false); enc.barrier();
                let lea = LoopExitArgs { state_off: self.sc.state, x_off: self.sc.h, proj_off: self.sc.proj_entry, proj_bias_off: self.state_proj_bias_off, base_alpha_off: self.state_base_alpha_off, exit_gate_off: sm.exit_gate, m_tokens: 1 };
                enc.pso(&self.psos.loop_exit); enc.bytes(&lea, 5); enc.dispatch((H.div_ceil(256), 1, 1), 256); enc.barrier();
            }
            for li in (N_INPUT + N_RECURRENT)..N_LAYERS { self.enc_layer(&enc, li, Some(num_loops), li as u32, self.sc.state, 1, pos0, num_loops, 0, false, 0, 1); }
            let nfa = NormModArgs { in_off: self.sc.state, out_off: self.sc.norm, out_h_off: 0, w_off: self.norm_f_off, gamma1_off: 0, beta_off: 0, has_cond: 0, eps: self.eps };
            enc.pso(&self.psos.rmsnorm_mod); enc.bytes(&nfa, 5); enc.dispatch((1, 1, 1), 256); enc.barrier();
            self.enc_gemv_m1_fast(&enc, self.lm_head, self.sc.norm, 0, 0, false, 0, true);
            enc.end();
            t_cpu_enc += tw0.elapsed().as_secs_f64();
            cb.commit();
            let _ = try_wait_ok(&cb, "prof_full");
            t_wall += tw0.elapsed().as_secs_f64();
            t_gpu_hw += cb.GPUEndTime() - cb.GPUStartTime();
            self.pos += 1;
        }

        // Per-stage hardware GPU timestamps (only 4 CBs, zero CPU sync bias!)
        for it in 0..iters {
            self.ensure_kv_cap_for_profile();
            let pos0 = self.pos;
            unsafe { *(self.toks_buf.contents().as_ptr() as *mut u32) = 100 + (it as u32 % 500); }
            // 1. input14
            {
                let cb = self.gpu.cmd(); let enc = Enc::new(&cb); self.bind_all_bufs(&enc);
                let ea = EmbedArgs { emb_lo: self.embed.off as u32, emb_hi: (self.embed.off >> 32) as u32, row_bytes: self.embed.row_bytes, ty: self.embed.ty, out_off: self.sc.h };
                enc.pso(&self.psos.embed); enc.bytes(&ea, 5); enc.dispatch((1, 1, 1), 256); enc.barrier();
                for li in 0..N_INPUT { self.enc_layer(&enc, li, None, li as u32, self.sc.h, 1, pos0, num_loops, 0, false, 0, 1); }
                let c1 = CopyArgs { src_off: self.sc.h, dst_off: self.sc.input_h, n_total: H as u32 };
                let c2 = CopyArgs { src_off: self.sc.h, dst_off: self.sc.state, n_total: H as u32 };
                enc.pso(&self.psos.copy_f32); enc.bytes(&c1, 5); enc.dispatch((H.div_ceil(256), 1, 1), 256); enc.bytes(&c2, 5); enc.dispatch((H.div_ceil(256), 1, 1), 256);
                enc.end(); cb.commit(); let _ = try_wait_ok(&cb, "p_in");
                t_in_gpu += cb.GPUEndTime() - cb.GPUStartTime();
            }
            // 2. recurrent K loops
            {
                let cb = self.gpu.cmd(); let enc = Enc::new(&cb); self.bind_all_bufs(&enc);
                for lp in 0..num_loops {
                    let sm = self.seam_map[&(num_loops, lp)];
                    let sea = SeamEntryArgs { state_off: self.sc.state, input_h_off: self.sc.input_h, entry_off: self.sc.entry, entry_h_off: 0, x_off: self.sc.h, norm_w_off: self.seam_entry_norm_off, eg1_off: sm.eg1, eb_off: sm.eb, imix_off: sm.imix, loop_idx: lp as u32, eps: self.eps };
                    enc.pso(&self.psos.seam_entry); enc.bytes(&sea, 5); enc.dispatch((1, 1, 1), 256); enc.barrier();
                    let slot_off = (lp * N_LAYERS) as u32;
                    for li in N_INPUT..(N_INPUT + N_RECURRENT) { self.enc_layer(&enc, li, Some(lp), li as u32 + slot_off, self.sc.h, 1, pos0, num_loops, 0, false, 0, 1); }
                    self.enc_linear(&enc, self.state_proj, self.sc.entry, 0, self.sc.proj_entry, 1, false); enc.barrier();
                    let lea = LoopExitArgs { state_off: self.sc.state, x_off: self.sc.h, proj_off: self.sc.proj_entry, proj_bias_off: self.state_proj_bias_off, base_alpha_off: self.state_base_alpha_off, exit_gate_off: sm.exit_gate, m_tokens: 1 };
                    enc.pso(&self.psos.loop_exit); enc.bytes(&lea, 5); enc.dispatch((H.div_ceil(256), 1, 1), 256); enc.barrier();
                }
                enc.end(); cb.commit(); let _ = try_wait_ok(&cb, "p_rec");
                t_rec_gpu += cb.GPUEndTime() - cb.GPUStartTime();
            }
            // 3. output14
            {
                let cb = self.gpu.cmd(); let enc = Enc::new(&cb); self.bind_all_bufs(&enc);
                for li in (N_INPUT + N_RECURRENT)..N_LAYERS { self.enc_layer(&enc, li, Some(num_loops), li as u32, self.sc.state, 1, pos0, num_loops, 0, false, 0, 1); }
                enc.end(); cb.commit(); let _ = try_wait_ok(&cb, "p_out");
                t_out_gpu += cb.GPUEndTime() - cb.GPUStartTime();
            }
            // 4. lm_head
            {
                let cb = self.gpu.cmd(); let enc = Enc::new(&cb); self.bind_all_bufs(&enc);
                let nfa = NormModArgs { in_off: self.sc.state, out_off: self.sc.norm, out_h_off: 0, w_off: self.norm_f_off, gamma1_off: 0, beta_off: 0, has_cond: 0, eps: self.eps };
                enc.pso(&self.psos.rmsnorm_mod); enc.bytes(&nfa, 5); enc.dispatch((1, 1, 1), 256); enc.barrier();
                self.enc_gemv_m1_fast(&enc, self.lm_head, self.sc.norm, 0, 0, false, 0, true);
                enc.end(); cb.commit(); let _ = try_wait_ok(&cb, "p_lm");
                t_lm_gpu += cb.GPUEndTime() - cb.GPUStartTime();
            }
            self.pos += 1;
        }
        let f = 1000.0 / (iters as f64);
        println!(
            "[profile K={num_loops}, quant={}] wall={:.2}ms (cpu_enc={:.2}ms, gpu_hw={:.2}ms) | gpu_stages: in14={:.2}ms rec={:.2}ms out14={:.2}ms lm={:.2}ms",
            self.quant_profile, t_wall * f, t_cpu_enc * f, t_gpu_hw * f, t_in_gpu * f, t_rec_gpu * f, t_out_gpu * f, t_lm_gpu * f
        );
    }

    fn ensure_kv_cap_for_profile(&mut self) {
        let _ = self.try_ensure_kv_cap(self.pos + 1);
    }

    /// Run forward pass for `tokens` (any length, auto-chunked into `MAX_BATCH=256` chunks)
    /// and return FP32 logits for the LAST token (`&[f32]` of length 131,072).
    pub fn forward(&mut self, tokens: &[u32], num_loops: usize, compute_logits: bool) -> &[f32] {
        self.try_forward(tokens, num_loops, compute_logits).expect("dory forward failed")
    }

    fn forward_chunk(&mut self, chunk: &[u32], num_loops: usize, logit_mode: LogitMode, save_snaps: bool, skip_tap_commit: bool) -> Result<(), String> {
        let m = chunk.len();
        let pos0 = self.pos;
        let use_mt = m >= 5;
        let replay_n = self.pending_replay_n;
        let read_bank = self.pending_bank;
        let write_bank = 1 - read_bank;

        unsafe {
            std::ptr::copy_nonoverlapping(chunk.as_ptr(), self.toks_buf.contents().as_ptr() as *mut u32, m);
        }

        let cb = self.gpu.cmd();
        let enc = Enc::new(&cb);
        self.bind_all_bufs(&enc);

        // Astra P0 fix: commit ANY pending accepted taps from previous verify BEFORE `taps_tmp` is overwritten!
        if self.draft_loaded && self.draft_pending_taps > 0 {
            let pending = self.draft_pending_taps;
            self.draft_pending_taps = 0;
            self.enc_commit_draft_taps(&enc, 0, pending);
        }

        // 1. Embedding -> A_H
        let ea = EmbedArgs {
            emb_lo: self.embed.off as u32,
            emb_hi: (self.embed.off >> 32) as u32,
            row_bytes: self.embed.row_bytes,
            ty: self.embed.ty,
            out_off: self.sc.h,
        };
        enc.pso(&self.psos.embed);
        enc.bytes(&ea, 5);
        enc.dispatch((m, 1, 1), 256);
        enc.barrier();

        // 2. Input layers 0..14 (in-place on A_H)
        let cap_taps = self.draft_loaded && num_loops == 2;
        for li in 0..N_INPUT {
            self.enc_layer(&enc, li, None, li as u32, self.sc.h, m, pos0, num_loops, replay_n, save_snaps, read_bank, write_bank);
            if cap_taps && li == 11 {
                let tc = TapCapArgs { src_off: self.sc.h, dst_off: self.dsc.taps_tmp, tap_idx: 0 };
                enc.pso(&self.psos.tap_capture); enc.bytes(&tc, 5); enc.dispatch((H / 256, m, 1), 256); enc.barrier();
            }
        }

        // Save input_h = h and state = h
        let c1 = CopyArgs { src_off: self.sc.h, dst_off: self.sc.input_h, n_total: (m * H) as u32 };
        let c2 = CopyArgs { src_off: self.sc.h, dst_off: self.sc.state, n_total: (m * H) as u32 };
        enc.pso(&self.psos.copy_f32);
        enc.bytes(&c1, 5);
        enc.dispatch(((m * H).div_ceil(256), 1, 1), 256);
        enc.bytes(&c2, 5);
        enc.dispatch(((m * H).div_ceil(256), 1, 1), 256);
        enc.barrier();

        // 3. Recurrent layers 14..38 looped K times
        for lp in 0..num_loops {
            let sm = self.seam_map[&(num_loops, lp)];
            let sea = SeamEntryArgs {
                state_off: self.sc.state,
                input_h_off: self.sc.input_h,
                entry_off: self.sc.entry,
                entry_h_off: if use_mt { self.sc.entry_h } else { 0 },
                x_off: self.sc.h,
                norm_w_off: self.seam_entry_norm_off,
                eg1_off: sm.eg1,
                eb_off: sm.eb,
                imix_off: sm.imix,
                loop_idx: lp as u32,
                eps: self.eps,
            };
            enc.pso(&self.psos.seam_entry);
            enc.bytes(&sea, 5);
            enc.dispatch((m, 1, 1), 256);
            enc.barrier();

            let slot_off = (lp * N_LAYERS) as u32;
            for li in N_INPUT..(N_INPUT + N_RECURRENT) {
                self.enc_layer(&enc, li, Some(lp), li as u32 + slot_off, self.sc.h, m, pos0, num_loops, replay_n, save_snaps, read_bank, write_bank);
                if cap_taps && li == 37 && lp < 2 {
                    let tc = TapCapArgs { src_off: self.sc.h, dst_off: self.dsc.taps_tmp, tap_idx: (1 + lp) as u32 };
                    enc.pso(&self.psos.tap_capture); enc.bytes(&tc, 5); enc.dispatch((H / 256, m, 1), 256); enc.barrier();
                }
            }

            // StateUpdate(state, x=A_H, entry=A_ENTRY) + LoopSeam.exit
            self.enc_linear(&enc, self.state_proj, self.sc.entry, self.sc.entry_h, self.sc.proj_entry, m, false);
            enc.barrier();

            let lea = LoopExitArgs {
                state_off: self.sc.state,
                x_off: self.sc.h,
                proj_off: self.sc.proj_entry,
                proj_bias_off: self.state_proj_bias_off,
                base_alpha_off: self.state_base_alpha_off,
                exit_gate_off: sm.exit_gate,
                m_tokens: m as u32,
            };
            enc.pso(&self.psos.loop_exit);
            enc.bytes(&lea, 5);
            enc.dispatch((H.div_ceil(256), m, 1), 256);
            enc.barrier();
        }

        // 4. Output layers 38..52 on A_STATE with conds[K]
        for li in (N_INPUT + N_RECURRENT)..N_LAYERS {
            self.enc_layer(&enc, li, Some(num_loops), li as u32, self.sc.state, m, pos0, num_loops, replay_n, save_snaps, read_bank, write_bank);
            if cap_taps && li == 50 {
                let tc = TapCapArgs { src_off: self.sc.state, dst_off: self.dsc.taps_tmp, tap_idx: 3 };
                enc.pso(&self.psos.tap_capture); enc.bytes(&tc, 5); enc.dispatch((H / 256, m, 1), 256); enc.barrier();
            }
        }

        // 5. Final RMSNorm + LM Head (+ optional GPU Argmax)
        match logit_mode {
            LogitMode::None => {}
            LogitMode::LastOnly | LogitMode::LastArgmax => {
                let last_in = self.sc.state + ((m - 1) * H) as u32;
                let nfa = NormModArgs {
                    in_off: last_in,
                    out_off: self.sc.norm,
                    out_h_off: 0,
                    w_off: self.norm_f_off,
                    gamma1_off: 0,
                    beta_off: 0,
                    has_cond: 0,
                    eps: self.eps,
                };
                enc.pso(&self.psos.rmsnorm_mod);
                enc.bytes(&nfa, 5);
                enc.dispatch((1, 1, 1), 256);
                enc.barrier();

                self.enc_gemv_m1_fast(&enc, self.lm_head, self.sc.norm, 0, 0, false, 0, true);
                if logit_mode == LogitMode::LastArgmax {
                    let aa = ArgmaxArgs { val_off: self.sc.argmax_val, idx_off: self.sc.argmax_idx };
                    enc.barrier();
                    enc.pso(&self.psos.argmax_s1);
                    enc.bytes(&aa, 5);
                    enc.dispatch((256, 1, 1), 256);
                    enc.barrier();
                    enc.pso(&self.psos.argmax_s2);
                    enc.bytes(&aa, 5);
                    enc.dispatch((1, 1, 1), 256);
                }
            }
            LogitMode::AllRows { gpu_argmax } => {
                let nfa = NormModArgs {
                    in_off: self.sc.state,
                    out_off: self.sc.norm,
                    out_h_off: if use_mt { self.sc.norm_h } else { 0 },
                    w_off: self.norm_f_off,
                    gamma1_off: 0,
                    beta_off: 0,
                    has_cond: 0,
                    eps: self.eps,
                };
                enc.pso(&self.psos.rmsnorm_mod);
                enc.bytes(&nfa, 5);
                enc.dispatch((m, 1, 1), 256);
                enc.barrier();

                self.enc_lm_head_all_rows(&enc, m);
                if gpu_argmax {
                    let ara = ArgmaxRowsArgs {
                        val_off: self.sc.argmax_val,
                        idx_off: self.sc.argmax_idx,
                        out_tok_off: MAX_VERIFY_M as u32,
                    };
                    enc.barrier();
                    enc.pso(&self.psos.argmax_rows_s1);
                    enc.bytes(&ara, 5);
                    enc.dispatch((256, m, 1), 256);
                    enc.barrier();
                    enc.pso(&self.psos.argmax_rows_s2);
                    enc.bytes(&ara, 5);
                    enc.dispatch((1, m, 1), 256);
                }
            }
        }

        if cap_taps && !save_snaps && !skip_tap_commit {
            // Immediately ingest committed chunk's post-GDP taps into drafter's circular ring!
            let keep = m.min(DRAFT_CTX_CAP);
            self.enc_commit_draft_taps(&enc, m - keep, keep);
        }

        enc.end();
        cb.commit();
        try_wait_ok(&cb, "dory_forward_chunk")?;
        if !save_snaps {
            self.pending_replay_n = 0;
            self.draft_pending_taps = 0;
            self.pos += m;
        }
        Ok(())
    }
}
