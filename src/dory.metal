#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// ============================================================================
// Marlin-4B-Dory Hand-Fused Metal 4 Engine (Apple M5 Max Neural Accelerators)
//   52 layers: 14 input + 24 recurrent (looped K=1..4) + 14 output
//   23 Householder-3 Gated DeltaProduct (GDP) fast-weight layers
//    6 NoPE Grouped-Query Full-Attention layers (24 Q, 8 KV, hd=128, ZERO RoPE)
//   23 Squared-ReLU MLP layers (3072 -> 12288 -> 3072)
//   Native .dorycart v1 (0-KV GDP fast-weight cartridges) + FP32 M-1c LoRA bypass
// ============================================================================

constant uint H            = 3072;
constant uint FF           = 12288;
constant uint LOOP_R       = 256;
constant uint GDP_M        = 3;
constant uint GDP_HK       = 8;
constant uint GDP_HV       = 96;
constant uint GDP_KHD      = 64;
constant uint GDP_VHD      = 32;
constant uint GDP_K        = 4;
constant uint GDP_VDIM     = 3072;   // 96 * 32
constant uint GDP_KDIM     = 512;    // 8 * 64
constant uint GDP_V_CH     = 9216;   // 3 * 3072
constant uint GDP_K_CH     = 1536;   // 3 * 512
constant uint GDP_Q_CH     = 512;    // 1 * 512
constant uint GDP_CH       = 11264;  // 9216 + 1536 + 512
constant uint GDP_PEND_STRIDE = 11136; // 9216 (v) + 1536 (k) + 96 (decay) + 288 (beta)
constant uint MAX_VERIFY_M = 16;
constant ulong GDP_PEND_SLOT_ELEMS = ulong(MAX_VERIFY_M) * ulong(GDP_PEND_STRIDE);
constant ulong GDP_PEND_BANK_ELEMS = 56ul * GDP_PEND_SLOT_ELEMS;
constant ulong GDP_RAW_SLOT_ELEMS  = ulong(MAX_VERIFY_M) * ulong(GDP_CH);
constant ulong GDP_RAW_BANK_ELEMS  = 56ul * GDP_RAW_SLOT_ELEMS;
constant uint GDP_NORM_GRP = 384;    // 3072 / 8
constant uint ATTN_NQ      = 24;
constant uint ATTN_NKV     = 8;
constant uint ATTN_HD      = 128;
constant uint SPLIT_STRIDE = 132;    // 128 + 2 metadata + 2 pad -> 528 B (16-byte aligned for float4!)
constant uint SPLITS       = 16;

constant uint T_Q8_0       = 8;
constant uint T_Q4_K       = 12;
constant uint T_Q6_K       = 14;
constant uint T_BF16       = 30;

inline float f16_load(device const uchar * p) {
    return float(as_type<half>(ushort(uint(p[0]) | (uint(p[1]) << 8))));
}
inline float bf16_u16(ushort v) {
    return as_type<float>(uint(v) << 16);
}
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float silu_f(float x) { return x / (1.0f + exp(-x)); }
inline float softplus_f(float x) {
    const float ax = fabs(x);
    return max(x, 0.0f) + ((ax > 20.0f) ? 0.0f : log(1.0f + exp(-ax)));
}

inline float tg_sum(float v, threadgroup float * sh, ushort sg, ushort lane, ushort n_sg) {
    v = simd_sum(v);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = (lane < n_sg) ? sh[lane] : 0.0f;
    return simd_sum(s);
}

inline void qk45_scale_min(uint j, device const uchar * sc, thread float & s_out, thread float & m_out, float d, float dmin) {
    uint s, m;
    if (j < 4u) {
        s = sc[j] & 63u;
        m = sc[j + 4u] & 63u;
    } else {
        s = (sc[j + 4u] & 0xFu) | ((sc[j - 4u] >> 6) << 4);
        m = (sc[j + 4u] >> 4)   | ((sc[j]      >> 6) << 4);
    }
    s_out = d * float(s);
    m_out = dmin * float(m);
}

// ---- Quantized Vectorized Dot Products (High-ILP Multi-Token M=1..4 GEMV!) ----

struct block_q8_0 {
    half d;
    int8_t qs[32];
};

struct block_q4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

template <uint M_TOK>
inline void dot_bf16_m(device const uchar * row, device const float * X, uint cols, ushort lane, thread float (&acc)[M_TOK]) {
    for (uint i = uint(lane) * 8u; i < cols; i += 256u) {
        const ushort4 a = *(device const ushort4 *) (row + 2u * i);
        const ushort4 b = *(device const ushort4 *) (row + 2u * i + 8u);
        const float4 wa = float4(bf16_u16(a.x), bf16_u16(a.y), bf16_u16(a.z), bf16_u16(a.w));
        const float4 wb = float4(bf16_u16(b.x), bf16_u16(b.y), bf16_u16(b.z), bf16_u16(b.w));
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) {
            device const float * xt = X + t * cols + i;
            acc[t] += dot(wa, *(device const float4 *) xt) + dot(wb, *(device const float4 *) (xt + 4u));
        }
    }
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) acc[t] = simd_sum(acc[t]);
}

template <uint M_TOK>
inline void dot_q8_0_m(device const uchar * row, device const float * X, uint cols, ushort lane, thread float (&acc)[M_TOK]) {
    const uint nb = cols >> 5;
    for (uint ib = uint(lane); ib < nb; ib += 32u) {
        device const block_q8_0 * b = (device const block_q8_0 *) row + ib;
        const float d = float(b->d);
        device const packed_char4 * qp = (device const packed_char4 *) b->qs;
        packed_char4 qv[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) qv[i] = qp[i];
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) {
            device const float4 * xp = (device const float4 *) (X + t * cols + ib * 32u);
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; i++) s += dot(xp[i], float4(char4(qv[i])));
            acc[t] += s * d;
        }
    }
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) acc[t] = simd_sum(acc[t]);
}

template <uint M_TOK>
inline void dot_q4_k_m(device const uchar * row, device const float * X, uint cols, ushort lane, thread float (&acc)[M_TOK]) {
    const uint nb = cols >> 8;
    const short ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
    for (uint ib = uint(ix); ib < nb; ib += 4u) {
        device const block_q4_K * b = (device const block_q4_K *) row + ib;
        const float d = float(b->d);
        const float dmin = float(b->dmin);
        device const ushort * sc = (device const ushort *) b->scales + iq;
        device const ushort * q1 = (device const ushort *) b->qs + 16 * iq + 4 * ir;
        device const ushort * q2 = q1 + 32;
        ushort sc16[4];
        thread const uchar * sc8 = (thread const uchar *) sc16;
        sc16[0] = sc[0] & 0x3f3f;
        sc16[1] = sc[2] & 0x3f3f;
        sc16[2] = ((sc[4] >> 0) & 0x0f0f) | ((sc[0] & 0xc0c0) >> 2);
        sc16[3] = ((sc[4] >> 4) & 0x0f0f) | ((sc[2] & 0xc0c0) >> 2);
        ushort q1v[4], q2v[4];
        #pragma unroll
        for (short i = 0; i < 4; ++i) { q1v[i] = q1[i]; q2v[i] = q2[i]; }

        const uint x_off = ib * 256u + uint(64 * iq + 8 * ir);
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) {
            device const float * y4 = X + t * cols + x_off;
            float4 acc1 = 0.0f, acc2 = 0.0f, sumy = 0.0f;
            #pragma unroll
            for (short i = 0; i < 4; ++i) {
                const float l0 = y4[2 * i + 0],   l1 = y4[2 * i + 1];
                const float l8 = y4[2 * i + 32],  l9 = y4[2 * i + 33];
                const float h0 = y4[2 * i + 128], h1 = y4[2 * i + 129];
                const float h8 = y4[2 * i + 160], h9 = y4[2 * i + 161];
                sumy[0] += l0 + l1;
                sumy[1] += l8 + l9;
                sumy[2] += h0 + h1;
                sumy[3] += h8 + h9;
                const ushort v1 = q1v[i], v2 = q2v[i];
                acc1[0] += l0 * (v1 & 0x000Fu);
                acc1[1] += l1 * (v1 & 0x0F00u);
                acc1[2] += l8 * (v1 & 0x00F0u);
                acc1[3] += l9 * (v1 & 0xF000u);
                acc2[0] += h0 * (v2 & 0x000Fu);
                acc2[1] += h1 * (v2 & 0x0F00u);
                acc2[2] += h8 * (v2 & 0x00F0u);
                acc2[3] += h9 * (v2 & 0xF000u);
            }
            acc[t] += d * ((acc1[0] + (1.f / 256.f) * acc1[1]) * sc8[0] +
                           (acc1[2] + (1.f / 256.f) * acc1[3]) * sc8[1] * (1.f / 16.f) +
                           (acc2[0] + (1.f / 256.f) * acc2[1]) * sc8[4] +
                           (acc2[2] + (1.f / 256.f) * acc2[3]) * sc8[5] * (1.f / 16.f)) -
                      dmin * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
    }
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) acc[t] = simd_sum(acc[t]);
}

template <uint M_TOK>
inline void dot_q6_k_m(device const uchar * row, device const float * X, uint cols, ushort lane, thread float (&acc)[M_TOK]) {
    const uint nb = cols >> 8;
    const uint half_i = lane >> 4;
    const uint sub = (lane >> 3) & 1u;
    const uint l4 = (lane & 7u) << 2;
    const uint is = l4 >> 4;
    const uint sh_lo = sub * 2u;
    const uint sh_hi = sh_lo + 4u;
    const uint x_lane = half_i * 128u + sub * 32u + l4;
    for (uint ib = 0; ib < nb; ib++) {
        device const uchar * b = row + ib * 210u;
        device const uchar * qlh = b + half_i * 64u;
        device const uchar * qhh = b + 128u + half_i * 32u;
        device const int8_t * sch = (device const int8_t *) (b + 192u + half_i * 8u);
        const float d = f16_load(b + 208u);
        const packed_uchar4 ql4 = *(device const packed_uchar4 *) (qlh + sub * 32u + l4);
        const packed_uchar4 qh4 = *(device const packed_uchar4 *) (qhh + l4);
        const float s_lo = d * float(sch[is + sh_lo]);
        const float s_hi = d * float(sch[is + sh_hi]);
        const float4 wlo = float4(
            int((ql4.x & 0xFu) | (((qh4.x >> sh_lo) & 3u) << 4)) - 32,
            int((ql4.y & 0xFu) | (((qh4.y >> sh_lo) & 3u) << 4)) - 32,
            int((ql4.z & 0xFu) | (((qh4.z >> sh_lo) & 3u) << 4)) - 32,
            int((ql4.w & 0xFu) | (((qh4.w >> sh_lo) & 3u) << 4)) - 32
        ) * s_lo;
        const float4 whi = float4(
            int((ql4.x >> 4) | (((qh4.x >> sh_hi) & 3u) << 4)) - 32,
            int((ql4.y >> 4) | (((qh4.y >> sh_hi) & 3u) << 4)) - 32,
            int((ql4.z >> 4) | (((qh4.z >> sh_hi) & 3u) << 4)) - 32,
            int((ql4.w >> 4) | (((qh4.w >> sh_hi) & 3u) << 4)) - 32
        ) * s_hi;
        const uint base = ib * 256u + x_lane;
        #pragma unroll
        for (uint t = 0; t < M_TOK; t++) {
            device const float * xt = X + t * cols + base;
            acc[t] += dot(wlo, *(device const float4 *) xt) + dot(whi, *(device const float4 *) (xt + 64u));
        }
    }
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) acc[t] = simd_sum(acc[t]);
}

// ---- 1. Batched Embedding Lookup (BF16 or Q8_0 -> FP32) ----
// Grid: (M, 1, 1), TG = 256 (3072 / 256 = 12 elems/thread)
struct EmbedArgs { uint emb_lo, emb_hi, row_bytes, ty, out_off; };

kernel void k_dory_embed(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    constant EmbedArgs & a [[buffer(5)]],
    device const uint * TOKS [[buffer(6)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint tok = TOKS[m];
    const ulong off = ((ulong(a.emb_hi) << 32) | ulong(a.emb_lo)) + ulong(tok) * ulong(a.row_bytes);
    device float * out = A + a.out_off + m * H;
    if (a.ty == T_Q8_0) {
        device const uchar * row = W + off;
        for (uint k = 0; k < 12u; k++) {
            const uint i = uint(tid) + k * 256u;
            device const uchar * b = row + (i >> 5) * 34u;
            const float d = f16_load(b);
            const int8_t q = ((device const int8_t *) (b + 2u))[i & 31u];
            out[i] = d * float(q);
        }
    } else {
        device const ushort * row = (device const ushort *) (W + off);
        for (uint k = 0; k < 12u; k++) {
            const uint i = uint(tid) + k * 256u;
            out[i] = bf16_u16(row[i]);
        }
    }
}

// ---- 2. Multi-M GEMV (M = 1..4, BF16 / Q8_0 / Q4_K, 4 rows/TG) ----
// Grid: (ceil(rows / 4), 1, 1), TG = 128
struct GemmArgs {
    uint w_lo, w_hi, row_bytes, ty;
    uint in_off, out_off, rows, cols, m_total;
    uint add_to_out; // 0 = overwrite, 1 = accumulate (+=) into out_off
};

template <uint M_TOK, bool TO_LOGITS>
kernel void k_dory_gemv_t(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    device float * L [[buffer(4)]],
    constant GemmArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint r = gid * 4u + sg;
    if (r >= a.rows) return;
    const ulong base = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    device const uchar * wrow = W + base + ulong(r) * ulong(a.row_bytes);
    device const float * X = A + a.in_off;
    float acc[M_TOK];
    #pragma unroll
    for (uint t = 0; t < M_TOK; t++) acc[t] = 0.0f;

    if (a.ty == T_Q4_K) dot_q4_k_m<M_TOK>(wrow, X, a.cols, lane, acc);
    else if (a.ty == T_Q8_0) dot_q8_0_m<M_TOK>(wrow, X, a.cols, lane, acc);
    else if (a.ty == T_Q6_K) dot_q6_k_m<M_TOK>(wrow, X, a.cols, lane, acc);
    else dot_bf16_m<M_TOK>(wrow, X, a.cols, lane, acc);

    if (lane == 0) {
        device float * dst = TO_LOGITS ? L : (A + a.out_off);
        if (a.add_to_out != 0u && !TO_LOGITS) {
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) dst[t * a.rows + r] += acc[t];
        } else {
            #pragma unroll
            for (uint t = 0; t < M_TOK; t++) dst[t * a.rows + r] = acc[t];
        }
    }
}
template [[host_name("k_dory_gemv_m1")]]    kernel void k_dory_gemv_t<1u, false>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_dory_gemv_m2")]]    kernel void k_dory_gemv_t<2u, false>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_dory_gemv_m3")]]    kernel void k_dory_gemv_t<3u, false>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_dory_gemv_m4")]]    kernel void k_dory_gemv_t<4u, false>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_dory_lm_gemv_m1")]] kernel void k_dory_gemv_t<1u, true>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_dory_lm_gemv_m2")]] kernel void k_dory_gemv_t<2u, true>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_dory_lm_gemv_m3")]] kernel void k_dory_gemv_t<3u, true>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);
template [[host_name("k_dory_lm_gemv_m4")]] kernel void k_dory_gemv_t<4u, true>(device const uchar *, device float *, device float *, constant GemmArgs &, uint, ushort, ushort);

// ---- Battle-Tested High-Bandwidth M=1 Decode GEMV (harvested from muse-metal v4!) ----
// Uses 1 full Q8_0 block (32 elems) per lane and 4 parallel Q4_K superblocks/SIMD with
// pre-summed x (`sumy`) + shared X registers across NR=2 or NR=4 rows -> ~500 GB/s on M5 Max!

template <int NR>
inline void muse_dot_q8_0(device const uchar * const * w, int cols, device const float * x, ushort lane, thread float * sumf) {
    const int nb = cols >> 5;
    for (int ib = int(lane); ib < nb; ib += 32) {
        device const float4 * xp = (device const float4 *) (x + ib * 32);
        float4 xv[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) xv[i] = xp[i];
        #pragma unroll
        for (short row = 0; row < NR; ++row) {
            device const block_q8_0 * b = (device const block_q8_0 *) w[row] + ib;
            device const packed_char4 * q = (device const packed_char4 *) b->qs;
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; i++) s += dot(xv[i], float4(char4(q[i])));
            sumf[row] += s * float(b->d);
        }
    }
}

template <int NR>
inline void muse_dot_q4k(device const uchar * const * w, int cols, device const float * x, ushort lane, thread float * sumf) {
    const int nb = cols >> 8;
    const short ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
    float yl[16], yh[16];
    for (int ib = ix; ib < nb; ib += 4) {
        device const float * y4 = x + ib * 256 + 64 * iq + 8 * ir;
        float4 sumy = 0.0f;
        #pragma unroll
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i +   0]; sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i +  32]; sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sumy[3] += yh[i + 8];
        }
        #pragma unroll
        for (short row = 0; row < NR; ++row) {
            device const block_q4_K * b = (device const block_q4_K *) w[row] + ib;
            device const ushort * sc = (device const ushort *) b->scales + iq;
            device const ushort * q1 = (device const ushort *) b->qs + 16 * iq + 4 * ir;
            device const ushort * q2 = q1 + 32;
            ushort sc16[4];
            thread const uchar * sc8 = (thread const uchar *) sc16;
            sc16[0] = sc[0] & 0x3f3f;
            sc16[1] = sc[2] & 0x3f3f;
            sc16[2] = ((sc[4] >> 0) & 0x0f0f) | ((sc[0] & 0xc0c0) >> 2);
            sc16[3] = ((sc[4] >> 4) & 0x0f0f) | ((sc[2] & 0xc0c0) >> 2);
            float4 acc1 = 0.0f, acc2 = 0.0f;
            #pragma unroll
            for (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2 * i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2 * i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2 * i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2 * i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2 * i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2 * i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2 * i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2 * i + 9] * (q2[i] & 0xF000);
            }
            sumf[row] += float(b->d) * ((acc1[0] + 1.f / 256.f * acc1[1]) * sc8[0] +
                                        (acc1[2] + 1.f / 256.f * acc1[3]) * sc8[1] * 1.f / 16.f +
                                        (acc2[0] + 1.f / 256.f * acc2[1]) * sc8[4] +
                                        (acc2[2] + 1.f / 256.f * acc2[3]) * sc8[5] * 1.f / 16.f) -
                         float(b->dmin) * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
    }
}

template <int NR>
inline void muse_dot_bf16(device const uchar * const * w, int cols, device const float * x, ushort lane, thread float * sumf) {
    for (int i = int(lane) * 8; i < cols; i += 256) {
        const float4 xa = *(device const float4 *) (x + i);
        const float4 xb = *(device const float4 *) (x + i + 4);
        #pragma unroll
        for (short row = 0; row < NR; ++row) {
            const ushort4 a = *(device const ushort4 *) (w[row] + 2 * i);
            const ushort4 b = *(device const ushort4 *) (w[row] + 2 * i + 8);
            sumf[row] += dot(xa, float4(bf16_u16(a.x), bf16_u16(a.y), bf16_u16(a.z), bf16_u16(a.w))) +
                         dot(xb, float4(bf16_u16(b.x), bf16_u16(b.y), bf16_u16(b.z), bf16_u16(b.w)));
        }
    }
}

// 4x Vectorized Q6_K (harvested from qwen4-metal v4!)
template <int NR>
inline void qwen_dot_q6k(device const uchar * const * w, int cols, device const float * x, ushort lane, thread float * sumf) {
    const uint nb = uint(cols) >> 8;
    const uint half_i = lane >> 4;
    const uint sub = (lane >> 3) & 1u;
    const uint l4 = (lane & 7u) << 2;
    const uint is = l4 >> 4;
    const uint sh_lo = sub * 2u;
    const uint sh_hi = sh_lo + 4u;
    const uint x_lane = half_i * 128u + sub * 32u + l4;
    for (uint ib = 0; ib < nb; ib++) {
        const uint base = ib * 256u + x_lane;
        const float4 xlo = *(device const float4 *) (x + base);
        const float4 xhi = *(device const float4 *) (x + base + 64u);
        #pragma unroll
        for (short row = 0; row < NR; ++row) {
            device const uchar * b = w[row] + ib * 210u;
            device const uchar * qlh = b + half_i * 64u;
            device const uchar * qhh = b + 128u + half_i * 32u;
            device const int8_t * sch = (device const int8_t *) (b + 192u + half_i * 8u);
            const float d = f16_load(b + 208u);
            const packed_uchar4 ql4 = *(device const packed_uchar4 *) (qlh + sub * 32u + l4);
            const packed_uchar4 qh4 = *(device const packed_uchar4 *) (qhh + l4);
            const float s_lo = d * float(sch[is + sh_lo]);
            const float s_hi = d * float(sch[is + sh_hi]);
            const float4 wlo = float4(
                int((ql4.x & 0xFu) | (((qh4.x >> sh_lo) & 3u) << 4)) - 32,
                int((ql4.y & 0xFu) | (((qh4.y >> sh_lo) & 3u) << 4)) - 32,
                int((ql4.z & 0xFu) | (((qh4.z >> sh_lo) & 3u) << 4)) - 32,
                int((ql4.w & 0xFu) | (((qh4.w >> sh_lo) & 3u) << 4)) - 32
            ) * s_lo;
            const float4 whi = float4(
                int((ql4.x >> 4) | (((qh4.x >> sh_hi) & 3u) << 4)) - 32,
                int((ql4.y >> 4) | (((qh4.y >> sh_hi) & 3u) << 4)) - 32,
                int((ql4.z >> 4) | (((qh4.z >> sh_hi) & 3u) << 4)) - 32,
                int((ql4.w >> 4) | (((qh4.w >> sh_hi) & 3u) << 4)) - 32
            ) * s_hi;
            sumf[row] += dot(wlo, xlo) + dot(whi, xhi);
        }
    }
}

struct GemvFuseArgs {
    uint w_lo, w_hi, row_bytes, ty;
    uint in_off, out_off, rows, cols;
    uint cond_off, has_cond, epilogue;
    uint aux0, aux1, aux2; // aux0: conv_w_off / dt_off / kv_lo; aux1: alog_off / kv_hi / conv_ch_off; aux2: gdp_slot
};

// 100%-SIMD-Utilization Specialized M=1 Kernel for cols == 256 (`loop_conditioning.up_proj`: 3072 x 256)!
// 8 lanes per row -> 4 rows per simdgroup -> 16 rows/TG -> ALL 32 SIMD lanes active (4x higher utilization vs 24 idle lanes!)
// Grid: (ceil(rows / 16), 1, 1), TG = 128
kernel void k_dory_up256_add_m1(
    device const uchar * W [[buffer(0)]],
    device float * A [[buffer(2)]],
    constant GemvFuseArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint sub_r = lane >> 3;   // 0..3 (4 rows per simdgroup)
    const uint sub_l = lane & 7u;   // 0..7 (8 blocks of 32 = 256 cols!)
    const uint r = gid * 16u + uint(sg) * 4u + sub_r;
    if (r >= a.rows) return;
    const ulong base = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    device const uchar * wrow = W + base + ulong(r) * ulong(a.row_bytes);
    device const float4 * xp = (device const float4 *) (A + a.in_off + sub_l * 32u);
    float s = 0.0f;
    if (a.ty == T_Q8_0) {
        device const block_q8_0 * b = (device const block_q8_0 *) wrow + sub_l;
        device const packed_char4 * q = (device const packed_char4 *) b->qs;
        #pragma unroll
        for (int i = 0; i < 8; i++) s += dot(xp[i], float4(char4(q[i])));
        s *= float(b->d);
    } else if (a.ty == T_Q4_K) {
        device const block_q4_K * b = (device const block_q4_K *) wrow;
        const float d = float(b->d), dmin = float(b->dmin);
        float d1, m1;
        qk45_scale_min(sub_l, b->scales, d1, m1, d, dmin);
        const uint g = sub_l >> 1;
        const bool hi = (sub_l & 1u) != 0u;
        device const packed_uchar4 * qp = (device const packed_uchar4 *) (b->qs + g * 32u);
        float acc = 0.0f;
        float4 sumx = float4(0.0f);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const packed_uchar4 q4 = qp[i];
            const float4 xv = xp[i];
            const float4 qv = hi
                ? float4(q4.x >> 4, q4.y >> 4, q4.z >> 4, q4.w >> 4)
                : float4(q4.x & 0xFu, q4.y & 0xFu, q4.z & 0xFu, q4.w & 0xFu);
            acc += dot(xv, qv);
            sumx += xv;
        }
        s = d1 * acc - m1 * ((sumx.x + sumx.y) + (sumx.z + sumx.w));
    } else {
        device const ushort4 * wp = (device const ushort4 *) (wrow + sub_l * 64u);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const ushort4 v = wp[i];
            s += dot(xp[i], float4(bf16_u16(v.x), bf16_u16(v.y), bf16_u16(v.z), bf16_u16(v.w)));
        }
    }
    // 8-lane sub-warp reduction (3 shuffles, ZERO barriers!)
    s += simd_shuffle_xor(s, 4);
    s += simd_shuffle_xor(s, 2);
    s += simd_shuffle_xor(s, 1);
    if (sub_l == 0u) {
        A[a.out_off + r] += s;
    }
}

// Compile-time specialized, zero-branch, minimum-register M=1 GEMV kernels!
// EPI: 0=plain, 2=down*agate, 3=res_gate, 4=relu2, 5=kv_store, 6=gdp_conv, 9=lm_head
template <uint WTYPE, int NR, uint EPI>
kernel void k_dory_gemv_spec(
    device const uchar * W [[buffer(0)]],
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    device half * KV [[buffer(3)]],
    device float * L [[buffer(4)]],
    device const uchar * COND [[buffer(7)]],
    device float * GDP_CONV [[buffer(9)]],
    constant GemvFuseArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint r0 = (gid * 4u + uint(sg)) * uint(NR);
    if (r0 >= a.rows) return;
    const ulong base = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    device const uchar * wrows[NR];
    float sumf[NR];
    #pragma unroll
    for (int i = 0; i < NR; i++) {
        const uint ri = min(r0 + uint(i), a.rows - 1u);
        wrows[i] = W + base + ulong(ri) * ulong(a.row_bytes);
        sumf[i] = 0.0f;
    }
    device const float * X = A + a.in_off;
    if constexpr (WTYPE == T_Q4_K)      muse_dot_q4k<NR>(wrows, int(a.cols), X, lane, sumf);
    else if constexpr (WTYPE == T_Q8_0) muse_dot_q8_0<NR>(wrows, int(a.cols), X, lane, sumf);
    else if constexpr (WTYPE == T_Q6_K) qwen_dot_q6k<NR>(wrows, int(a.cols), X, lane, sumf);
    else                                muse_dot_bf16<NR>(wrows, int(a.cols), X, lane, sumf);

    #pragma unroll
    for (int i = 0; i < NR; i++) sumf[i] = simd_sum(sumf[i]);

    if (lane == 0) {
        device float * dst = (EPI == 9u) ? L : (A + a.out_off);
        #pragma unroll
        for (int i = 0; i < NR; i++) {
            const uint r = r0 + uint(i);
            if (r >= a.rows) break;
            const float s = sumf[i];
            if constexpr (EPI == 9u || EPI == 0u) {
                dst[r] = s;
            } else if constexpr (EPI == 4u) {
                dst[r] = (s > 0.0f) ? (s * s) : 0.0f;
            } else if constexpr (EPI == 2u) {
                dst[r] = s * ((device const float *) (COND + a.cond_off))[r];
            } else if constexpr (EPI == 3u) {
                const float g = (a.has_cond != 0u) ? ((device const float *) (COND + a.cond_off))[r] : 1.0f;
                dst[r] += g * s;
            } else if constexpr (EPI == 5u) {
                const ulong kv_dst = ((ulong(a.aux1) << 32) | ulong(a.aux0)) + ulong(r);
                KV[kv_dst] = half(s);
            } else if constexpr (EPI == 6u) {
                const uint c = a.aux1 + r;
                device const float * cw = (device const float *) (PB + a.aux0) + c * 4u;
                device float * st = GDP_CONV + ulong(a.aux2) * (3u * GDP_CH);
                const float h0 = st[0u * GDP_CH + c];
                const float h1 = st[1u * GDP_CH + c];
                const float h2 = st[2u * GDP_CH + c];
                const float y  = cw[0] * h0 + cw[1] * h1 + cw[2] * h2 + cw[3] * s;
                dst[c] = silu_f(y);
                st[0u * GDP_CH + c] = h1;
                st[1u * GDP_CH + c] = h2;
                st[2u * GDP_CH + c] = s;
            } else if constexpr (EPI == 7u) {
                const float dt   = ((device const float *) (PB + a.aux0))[r];
                const float alog = ((device const float *) (PB + a.aux1))[r];
                dst[r] = exp(-exp(alog) * softplus_f(s + dt));
            } else if constexpr (EPI == 8u) {
                dst[r] = sigm(s);
            }
        }
    }
}

// Q4_K specialized PSOs (ZERO register spill!)
template [[host_name("k_q4k_nr4_plain")]] kernel void k_dory_gemv_spec<T_Q4_K, 4, 0u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q4k_nr1_agate")]] kernel void k_dory_gemv_spec<T_Q4_K, 1, 2u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q4k_nr4_res")]]   kernel void k_dory_gemv_spec<T_Q4_K, 4, 3u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q4k_nr4_relu2")]] kernel void k_dory_gemv_spec<T_Q4_K, 4, 4u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q4k_nr4_kv")]]    kernel void k_dory_gemv_spec<T_Q4_K, 4, 5u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q4k_nr4_conv")]]  kernel void k_dory_gemv_spec<T_Q4_K, 4, 6u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q4k_lm_nr4")]]    kernel void k_dory_gemv_spec<T_Q4_K, 4, 9u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);

// Q8_0 specialized PSOs
template [[host_name("k_q8_nr4_plain")]]  kernel void k_dory_gemv_spec<T_Q8_0, 4, 0u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q8_nr1_agate")]]  kernel void k_dory_gemv_spec<T_Q8_0, 1, 2u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q8_nr4_res")]]    kernel void k_dory_gemv_spec<T_Q8_0, 4, 3u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q8_nr4_relu2")]]  kernel void k_dory_gemv_spec<T_Q8_0, 4, 4u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q8_nr4_kv")]]     kernel void k_dory_gemv_spec<T_Q8_0, 4, 5u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q8_nr4_conv")]]   kernel void k_dory_gemv_spec<T_Q8_0, 4, 6u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q8_nr1_decay")]]  kernel void k_dory_gemv_spec<T_Q8_0, 1, 7u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q8_nr1_beta")]]   kernel void k_dory_gemv_spec<T_Q8_0, 1, 8u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);

// BF16 specialized PSOs (NR=1 for rows<=3072 -> high 40-core occupancy; NR=2 for rows>=8192 & lm_head!)
template [[host_name("k_bf16_nr1_plain")]] kernel void k_dory_gemv_spec<T_BF16, 1, 0u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_bf16_nr1_agate")]] kernel void k_dory_gemv_spec<T_BF16, 1, 2u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_bf16_nr1_res")]]   kernel void k_dory_gemv_spec<T_BF16, 1, 3u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_bf16_nr1_kv")]]    kernel void k_dory_gemv_spec<T_BF16, 1, 5u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_bf16_nr1_conv")]]  kernel void k_dory_gemv_spec<T_BF16, 1, 6u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_bf16_nr2_plain")]] kernel void k_dory_gemv_spec<T_BF16, 2, 0u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_bf16_nr2_res")]]   kernel void k_dory_gemv_spec<T_BF16, 2, 3u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_bf16_nr2_relu2")]] kernel void k_dory_gemv_spec<T_BF16, 2, 4u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_bf16_nr2_conv")]]  kernel void k_dory_gemv_spec<T_BF16, 2, 6u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_bf16_nr1_decay")]] kernel void k_dory_gemv_spec<T_BF16, 1, 7u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_bf16_nr1_beta")]]  kernel void k_dory_gemv_spec<T_BF16, 1, 8u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_bf16_lm_nr2")]]    kernel void k_dory_gemv_spec<T_BF16, 2, 9u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q6k_lm_nr2")]]     kernel void k_dory_gemv_spec<T_Q6_K, 2, 9u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_q8_lm_nr4")]]      kernel void k_dory_gemv_spec<T_Q8_0, 4, 9u>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);

// Fast NR-row M=1 Decode GEMV fallback (BF16 & small a_proj/b_proj)
//   epilogue = 0: dst[r] = s
//   epilogue = 1: dst[r] += s
//   epilogue = 2: dst[r] = s * COND[cond_off + r]                         (fused down_proj * agate)
//   epilogue = 3: dst[r] += (has_cond ? COND[cond_off + r] : 1.0f) * s    (fused mixer out + res_gate)
//   epilogue = 4: dst[r] = (s > 0) ? s*s : 0                              (fused up_proj + ReLU^2)
//   epilogue = 5: KV[((ulong(aux1)<<32)|aux0) + r] = half(s)              (fused NoPE k/v store, -10 barriers!)
//   epilogue = 6: fused GDP conv1d_m1 + SiLU at ch = aux1 + r             (fused v/k/q conv, -34 barriers!)
//   epilogue = 7: dst[r] = exp(-exp(PB[aux1][r]) * softplus(s + PB[aux0][r])) (fused GDP decay)
//   epilogue = 8: dst[r] = sigm(s)                                        (fused GDP beta)
// Grid: (ceil(rows / (4 * NR)), 1, 1), TG = 128 (4 simdgroups)
template <int NR, bool TO_LOGITS>
kernel void k_dory_gemv_fast_t(
    device const uchar * W [[buffer(0)]],
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    device half * KV [[buffer(3)]],
    device float * L [[buffer(4)]],
    device const uchar * COND [[buffer(7)]],
    device float * GDP_CONV [[buffer(9)]],
    constant GemvFuseArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint r0 = (gid * 4u + uint(sg)) * uint(NR);
    if (r0 >= a.rows) return;
    const ulong base = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    device const uchar * wrows[NR];
    float sumf[NR];
    #pragma unroll
    for (int i = 0; i < NR; i++) {
        const uint ri = min(r0 + uint(i), a.rows - 1u);
        wrows[i] = W + base + ulong(ri) * ulong(a.row_bytes);
        sumf[i] = 0.0f;
    }
    device const float * X = A + a.in_off;
    if (a.ty == T_Q4_K) muse_dot_q4k<NR>(wrows, int(a.cols), X, lane, sumf);
    else if (a.ty == T_Q8_0) muse_dot_q8_0<NR>(wrows, int(a.cols), X, lane, sumf);
    else if (a.ty == T_Q6_K) qwen_dot_q6k<NR>(wrows, int(a.cols), X, lane, sumf);
    else muse_dot_bf16<NR>(wrows, int(a.cols), X, lane, sumf);

    #pragma unroll
    for (int i = 0; i < NR; i++) sumf[i] = simd_sum(sumf[i]);

    if (lane == 0) {
        device float * dst = TO_LOGITS ? L : (A + a.out_off);
        #pragma unroll
        for (int i = 0; i < NR; i++) {
            const uint r = r0 + uint(i);
            if (r >= a.rows) break;
            float s = sumf[i];
            if constexpr (TO_LOGITS) {
                dst[r] = s;
            } else if (a.epilogue == 4u) {
                dst[r] = (s > 0.0f) ? (s * s) : 0.0f;
            } else if (a.epilogue == 2u) {
                dst[r] = s * ((device const float *) (COND + a.cond_off))[r];
            } else if (a.epilogue == 3u) {
                const float g = (a.has_cond != 0u) ? ((device const float *) (COND + a.cond_off))[r] : 1.0f;
                dst[r] += g * s;
            } else if (a.epilogue == 5u) {
                const ulong kv_dst = ((ulong(a.aux1) << 32) | ulong(a.aux0)) + ulong(r);
                KV[kv_dst] = half(s);
            } else if (a.epilogue == 6u) {
                const uint c = a.aux1 + r;
                device const float * cw = (device const float *) (PB + a.aux0) + c * 4u;
                device float * st = GDP_CONV + ulong(a.aux2) * (3u * GDP_CH);
                const float h0 = st[0u * GDP_CH + c];
                const float h1 = st[1u * GDP_CH + c];
                const float h2 = st[2u * GDP_CH + c];
                const float y  = cw[0] * h0 + cw[1] * h1 + cw[2] * h2 + cw[3] * s;
                dst[c] = silu_f(y);
                st[0u * GDP_CH + c] = h1;
                st[1u * GDP_CH + c] = h2;
                st[2u * GDP_CH + c] = s;
            } else if (a.epilogue == 7u) {
                const float dt   = ((device const float *) (PB + a.aux0))[r];
                const float alog = ((device const float *) (PB + a.aux1))[r];
                dst[r] = exp(-exp(alog) * softplus_f(s + dt));
            } else if (a.epilogue == 8u) {
                dst[r] = sigm(s);
            } else if (a.epilogue == 1u) {
                dst[r] += s;
            } else {
                dst[r] = s;
            }
        }
    }
}

template [[host_name("k_dory_gemv_fast_nr1")]]    kernel void k_dory_gemv_fast_t<1, false>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_dory_gemv_fast_nr2")]]    kernel void k_dory_gemv_fast_t<2, false>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_dory_gemv_fast_nr4")]]    kernel void k_dory_gemv_fast_t<4, false>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_dory_lm_gemv_fast_nr2")]] kernel void k_dory_gemv_fast_t<2, true>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);
template [[host_name("k_dory_lm_gemv_fast_nr4")]] kernel void k_dory_gemv_fast_t<4, true>(device const uchar *, device const uchar *, device float *, device half *, device float *, device const uchar *, device float *, constant GemvFuseArgs &, uint, ushort, ushort);

// ---- 3. Metal 4 Neural Accelerator Batched GEMM (NRA=32, NRB=16/64, BK=128, sa=8 KiB ONLY!) ----
#define MT_NRA 32
#define MT_BK  128

inline half4 dory_nib4(uint u) {
    const uint lo = (u & 0xFFu) | ((u & 0xFF00u) << 8), hi = ((u >> 16) & 0xFFu) | ((u >> 8) & 0xFF0000u);
    return half4(as_type<half2>(lo | 0x64006400u), as_type<half2>(hi | 0x64006400u)) - half4(1024.0h);
}

template <uint WTYPE>
inline void dory_deq32_tg(device const uchar * wrow, uint k, threadgroup half4 * dst, bool valid) {
    if (!valid) {
        for (uint j = 0; j < 8u; j++) dst[j] = half4(0.0h);
        return;
    }
    if constexpr (WTYPE == T_Q8_0) {
        device const uchar * b = wrow + (k >> 5) * 34u;
        const half d = as_type<half>(ushort(uint(b[0]) | (uint(b[1]) << 8)));
        device const packed_char4 * qs = (device const packed_char4 *) (b + 2u);
        for (uint j = 0; j < 8u; j++) dst[j] = half4(qs[j]) * d;
    } else if constexpr (WTYPE == T_Q4_K) {
        const uint ib = k >> 8;
        const uint sub = (k & 255u) >> 5;
        const uint g = sub >> 1;
        const uint sh = (sub & 1u) * 4u;
        device const uchar * b = wrow + ib * 144u;
        const float d = f16_load(b), dmin = f16_load(b + 2u);
        float d1, m1;
        qk45_scale_min(sub, b + 4u, d1, m1, d, dmin);
        const half df = half(d1), mf = half(m1);
        device const uint4 * vp = (device const uint4 *) (b + 16u + g * 32u);
        const uint4 v0 = vp[0], v1 = vp[1];
        dst[0] = fma(dory_nib4((v0.x >> sh) & 0x0F0F0F0Fu), df, -mf);
        dst[1] = fma(dory_nib4((v0.y >> sh) & 0x0F0F0F0Fu), df, -mf);
        dst[2] = fma(dory_nib4((v0.z >> sh) & 0x0F0F0F0Fu), df, -mf);
        dst[3] = fma(dory_nib4((v0.w >> sh) & 0x0F0F0F0Fu), df, -mf);
        dst[4] = fma(dory_nib4((v1.x >> sh) & 0x0F0F0F0Fu), df, -mf);
        dst[5] = fma(dory_nib4((v1.y >> sh) & 0x0F0F0F0Fu), df, -mf);
        dst[6] = fma(dory_nib4((v1.z >> sh) & 0x0F0F0F0Fu), df, -mf);
        dst[7] = fma(dory_nib4((v1.w >> sh) & 0x0F0F0F0Fu), df, -mf);
    } else if constexpr (WTYPE == T_Q6_K) {
        const uint ib = k >> 8;
        const uint off256 = k & 255u;
        const uint half_i = off256 >> 7;
        const uint q_idx = (off256 & 127u) >> 5;
        const uint sub = q_idx & 1u;
        const uint hi = q_idx >> 1;
        const uint sh = q_idx * 2u;
        device const uchar * b = wrow + ib * 210u;
        device const uchar * qlp = b + half_i * 64u + sub * 32u;
        device const uchar * qhp = b + 128u + half_i * 32u;
        device const int8_t * sch = (device const int8_t *) (b + 192u + half_i * 8u);
        const float d = f16_load(b + 208u);
        const half s0 = half(d * float(sch[q_idx * 2u + 0u]));
        const half s1 = half(d * float(sch[q_idx * 2u + 1u]));
        #pragma unroll
        for (uint j = 0; j < 8u; j++) {
            const packed_uchar4 ql4 = ((device const packed_uchar4 *) qlp)[j];
            const packed_uchar4 qh4 = ((device const packed_uchar4 *) qhp)[j];
            const half sc = (j < 4u) ? s0 : s1;
            const half4 qv = hi ? half4(
                int((ql4.x >> 4) | (((qh4.x >> sh) & 3u) << 4)) - 32,
                int((ql4.y >> 4) | (((qh4.y >> sh) & 3u) << 4)) - 32,
                int((ql4.z >> 4) | (((qh4.z >> sh) & 3u) << 4)) - 32,
                int((ql4.w >> 4) | (((qh4.w >> sh) & 3u) << 4)) - 32
            ) : half4(
                int((ql4.x & 0xFu) | (((qh4.x >> sh) & 3u) << 4)) - 32,
                int((ql4.y & 0xFu) | (((qh4.y >> sh) & 3u) << 4)) - 32,
                int((ql4.z & 0xFu) | (((qh4.z >> sh) & 3u) << 4)) - 32,
                int((ql4.w & 0xFu) | (((qh4.w >> sh) & 3u) << 4)) - 32
            );
            dst[j] = qv * sc;
        }
    } else {
        // BF16
        device const ushort * bp = (device const ushort *) (wrow + k * 2u);
        for (uint j = 0; j < 8u; j++) {
            dst[j] = half4(
                bf16_u16(bp[j * 4u + 0u]),
                bf16_u16(bp[j * 4u + 1u]),
                bf16_u16(bp[j * 4u + 2u]),
                bf16_u16(bp[j * 4u + 3u])
            );
        }
    }
}

template <uint WTYPE, int NRB, bool TO_LOGITS>
inline void dory_gemm_mt_impl(
    device const uchar * W,
    device float * A,
    device float * L,
    constant GemmArgs & a,
    threadgroup half * sa,
    uint2 gid,
    ushort tid
) {
    const ulong w_base = (ulong(a.w_hi) << 32) | ulong(a.w_lo);
    const int M = int(a.rows);
    const int N = int(a.m_total);
    const int K = int(a.cols);
    const int ra = int(gid.x) * MT_NRA;
    const int rb = int(gid.y) * NRB;

    const uint wr = uint(tid) >> 2;
    const uint wk = (uint(tid) & 3u) << 5;
    const bool wvalid = (ra + int(wr)) < M;
    device const uchar * wrow = W + w_base + ulong(min(ra + int(wr), M - 1)) * ulong(a.row_bytes);

    auto tA = tensor(sa, dextents<int32_t, 2>(MT_BK, MT_NRA));
    device half * ptrB = (device half *) (A + a.in_off);
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, K}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, MT_NRA, MT_BK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    for (short i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }

    for (int k0 = 0; k0 < K; k0 += MT_BK) {
        dory_deq32_tg<WTYPE>(wrow, uint(k0) + wk, (threadgroup half4 *) (sa + wr * uint(MT_BK) + wk), wvalid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tBv = tensor(ptrB + ulong(rb) * ulong(K) + ulong(k0), dextents<int32_t, 2>(MT_BK, N - rb), array<int, 2>({1, K}));
        mm.run(tBv, tA, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int tileM = min(MT_NRA, M - ra);
    const int tileN = min(NRB, N - rb);
    device float * dst_base = TO_LOGITS ? L : (A + a.out_off);
    auto tC = tensor(dst_base + ulong(rb) * ulong(M) + ulong(ra), dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tC);
}

kernel void k_dory_gemm_mt16_bf16(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK]; dory_gemm_mt_impl<T_BF16, 16, false>(W, A, L, a, sa, gid, tid);
}
kernel void k_dory_gemm_mt16_q8_0(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK]; dory_gemm_mt_impl<T_Q8_0, 16, false>(W, A, L, a, sa, gid, tid);
}
kernel void k_dory_gemm_mt16_q4k(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK]; dory_gemm_mt_impl<T_Q4_K, 16, false>(W, A, L, a, sa, gid, tid);
}
kernel void k_dory_gemm_mt64_bf16(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK]; dory_gemm_mt_impl<T_BF16, 64, false>(W, A, L, a, sa, gid, tid);
}
kernel void k_dory_gemm_mt64_q8_0(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK]; dory_gemm_mt_impl<T_Q8_0, 64, false>(W, A, L, a, sa, gid, tid);
}
kernel void k_dory_gemm_mt64_q4k(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK]; dory_gemm_mt_impl<T_Q4_K, 64, false>(W, A, L, a, sa, gid, tid);
}
kernel void k_dory_lm_mt16_bf16(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK]; dory_gemm_mt_impl<T_BF16, 16, true>(W, A, L, a, sa, gid, tid);
}
kernel void k_dory_lm_mt16_q8_0(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK]; dory_gemm_mt_impl<T_Q8_0, 16, true>(W, A, L, a, sa, gid, tid);
}
kernel void k_dory_lm_mt16_q6k(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK]; dory_gemm_mt_impl<T_Q6_K, 16, true>(W, A, L, a, sa, gid, tid);
}
kernel void k_dory_lm_mt16_q4k(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], device float * L [[buffer(4)]], constant GemmArgs & a [[buffer(5)]], uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sa[MT_NRA * MT_BK]; dory_gemm_mt_impl<T_Q4_K, 16, true>(W, A, L, a, sa, gid, tid);
}

// ---- 4. Fused RMSNorm + Precomputed AdaLN Conditioning (+ optional FP16 write) ----
// Grid: (M, 1, 1), TG = 256 (3072 / 256 = 12 elems/thread)
struct NormModArgs {
    uint in_off, out_off, out_h_off;
    uint w_off;      // byte offset into PB (float[H])
    uint gamma1_off; // byte offset into COND (float[H]), unused if has_cond == 0
    uint beta_off;   // byte offset into COND (float[H])
    uint has_cond;
    float eps;
};

kernel void k_dory_rmsnorm_mod(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    device const uchar * COND [[buffer(7)]],
    constant NormModArgs & a [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    device const float4 * x4 = (device const float4 *) (A + a.in_off + m * H);
    device const float4 * w4 = (device const float4 *) (PB + a.w_off);
    device float4 * y4       = (device float4 *) (A + a.out_off + m * H);

    float4 xv[3];
    float ss = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 3u; k++) {
        const uint i = uint(tid) + k * 256u;
        xv[k] = x4[i];
        ss += dot(xv[k], xv[k]);
    }
    ss = tg_sum(ss, sh, sg, lane, 8);
    const float r = rsqrt(ss / float(H) + a.eps);

    device const float4 * g1 = a.has_cond ? (device const float4 *) (COND + a.gamma1_off) : nullptr;
    device const float4 * bt = a.has_cond ? (device const float4 *) (COND + a.beta_off)   : nullptr;
    device half4 * yh4 = (a.out_h_off != 0u) ? (device half4 *) (((device half *) (A + a.out_h_off)) + m * H) : nullptr;

    #pragma unroll
    for (uint k = 0; k < 3u; k++) {
        const uint i = uint(tid) + k * 256u;
        float4 v = (xv[k] * r) * w4[i];
        if (a.has_cond != 0u) v = g1[i] * v + bt[i];
        y4[i] = v;
        if (yh4 != nullptr) yh4[i] = half4(v);
    }
}

// ---- 5. Elementwise Helpers (Adapter Gate Scale, Residual Add/Gate, ReLU^2, Bias, ToHalf) ----

struct ScaleHalfArgs { uint buf_off, h_off, cond_off, dim, m_tokens; };
kernel void k_dory_scale_vec(
    device float * A [[buffer(2)]],
    device const uchar * COND [[buffer(7)]],
    constant ScaleHalfArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint c = gid.x * 256u + uint(tid);
    const uint m = gid.y;
    if (c >= a.dim || m >= a.m_tokens) return;
    device const float * g = (device const float *) (COND + a.cond_off);
    const float v = A[a.buf_off + m * a.dim + c] * g[c];
    A[a.buf_off + m * a.dim + c] = v;
    if (a.h_off != 0u) {
        ((device half *) (A + a.h_off))[m * a.dim + c] = half(v);
    }
}

struct AddGateArgs { uint dst_off, src_off, h_off, gate_off, has_gate, dim, m_tokens; };
kernel void k_dory_res_gate(
    device float * A [[buffer(2)]],
    device const uchar * COND [[buffer(7)]],
    constant AddGateArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint c = gid.x * 256u + uint(tid);
    const uint m = gid.y;
    if (c >= a.dim || m >= a.m_tokens) return;
    const float s = A[a.src_off + m * a.dim + c];
    const float g = a.has_gate ? ((device const float *) (COND + a.gate_off))[c] : 1.0f;
    const float v = A[a.dst_off + m * a.dim + c] + g * s;
    A[a.dst_off + m * a.dim + c] = v;
    if (a.h_off != 0u) {
        ((device half *) (A + a.h_off))[m * a.dim + c] = half(v);
    }
}

struct Relu2Args { uint buf_off, h_off, n_total; };
kernel void k_dory_relu2(
    device float * A [[buffer(2)]],
    constant Relu2Args & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint idx = gid * 256u + uint(tid);
    if (idx >= a.n_total) return;
    float v = A[a.buf_off + idx];
    v = (v > 0.0f) ? (v * v) : 0.0f;
    A[a.buf_off + idx] = v;
    if (a.h_off != 0u) {
        ((device half *) (A + a.h_off))[idx] = half(v);
    }
}

struct CopyArgs { uint src_off, dst_off, n_total; };
kernel void k_dory_copy_f32(device float * A [[buffer(2)]], constant CopyArgs & a [[buffer(5)]], uint gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint idx = gid * 256u + uint(tid);
    if (idx < a.n_total) A[a.dst_off + idx] = A[a.src_off + idx];
}

kernel void k_dory_to_half(device float * A [[buffer(2)]], constant CopyArgs & a [[buffer(5)]], uint gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint idx = gid * 256u + uint(tid);
    if (idx < a.n_total) ((device half *) (A + a.dst_off))[idx] = half(A[a.src_off + idx]);
}

// ---- 6. FP32 Rank-R GDP LoRA (`y += scale * B @ (A @ x)`) — Skipped 100% When Hard-Bypassed! ----
struct LoraDownArgs { uint x_off, tmp_off, a_off, in_dim, rank, m_tokens; };
// Grid: (rank, M, 1), TG = 128
kernel void k_dory_lora_down(
    device float * A [[buffer(2)]],
    device const float * LORA [[buffer(11)]],
    constant LoraDownArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    const uint r = gid.x;
    const uint m = gid.y;
    device const float * x = A + a.x_off + m * a.in_dim;
    device const float * w = LORA + a.a_off + r * a.in_dim;
    float s = 0.0f;
    for (uint i = uint(tid) * 4u; i < a.in_dim; i += 512u) {
        s += dot(*(device const float4 *) (x + i), *(device const float4 *) (w + i));
    }
    s = tg_sum(s, sh, sg, lane, 4);
    if (tid == 0) A[a.tmp_off + m * a.rank + r] = s;
}

struct LoraUpArgs { uint tmp_off, out_off, b_off, out_dim, rank, m_tokens; float scale; };
// Grid: (ceil(out_dim / 256), M, 1), TG = 256
kernel void k_dory_lora_up_add(
    device float * A [[buffer(2)]],
    device const float * LORA [[buffer(11)]],
    constant LoraUpArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint c = gid.x * 256u + uint(tid);
    const uint m = gid.y;
    if (c >= a.out_dim || m >= a.m_tokens) return;
    device const float * tmp = A + a.tmp_off + m * a.rank;
    device const float * row = LORA + a.b_off + c * a.rank;
    float acc = 0.0f;
    for (uint r = 0; r < a.rank; r++) acc += row[r] * tmp[r];
    A[a.out_off + m * a.out_dim + c] += a.scale * acc;
}

// ---- 7. Householder-3 Gated DeltaProduct (GDP) Conv1D + Decay/Beta + Recurrence + Group RMSNorm ----
struct GdpConvArgs {
    uint v_off, k_off, q_off, a_off, b_off;
    uint conv_out_off, decay_off, beta_off;
    uint conv_w_off, dt_off, alog_off;
    uint slot_idx, m_tokens;
};

inline float gdp_read_mixed(device const float * A, constant GdpConvArgs & a, uint t, uint c) {
    if (c < GDP_V_CH) return A[a.v_off + t * GDP_V_CH + c];
    if (c < GDP_V_CH + GDP_K_CH) return A[a.k_off + t * GDP_K_CH + (c - GDP_V_CH)];
    return A[a.q_off + t * GDP_Q_CH + (c - GDP_V_CH - GDP_K_CH)];
}

// Decode (M = 1): in-place shift conv state + SiLU + decay + beta. Grid: (ceil(11264/256) = 44, 1, 1), TG = 256
kernel void k_dory_gdp_conv_m1(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    device float * GDP_CONV [[buffer(9)]],
    constant GdpConvArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint c = gid * 256u + uint(tid);
    if (c >= GDP_CH) return;

    device const float * w = (device const float *) (PB + a.conv_w_off) + c * 4u;
    device float * st = GDP_CONV + ulong(a.slot_idx) * (3u * GDP_CH);
    const float h0 = st[0u * GDP_CH + c];
    const float h1 = st[1u * GDP_CH + c];
    const float h2 = st[2u * GDP_CH + c];
    const float x  = gdp_read_mixed(A, a, 0u, c);

    const float y = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
    A[a.conv_out_off + c] = silu_f(y);

    st[0u * GDP_CH + c] = h1;
    st[1u * GDP_CH + c] = h2;
    st[2u * GDP_CH + c] = x;

    if (c < GDP_HV) {
        const float dt   = ((device const float *) (PB + a.dt_off))[c];
        const float alog = ((device const float *) (PB + a.alog_off))[c];
        const float araw = A[a.a_off + c];
        A[a.decay_off + c] = exp(-exp(alog) * softplus_f(araw + dt));
    }
    if (c < GDP_M * GDP_HV) {
        A[a.beta_off + c] = sigm(A[a.b_off + c]);
    }
}

// Prefill (M > 1): 2D-tiled parallel causal depthwise conv1d + decay + beta (reads GDP_CONV read-only!).
// Grid: (44, ceil(M / 16), 1), TG = 256
kernel void k_dory_gdp_conv_prefill(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    device const float * GDP_CONV [[buffer(9)]],
    constant GdpConvArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint c  = gid.x * 256u + uint(tid);
    const uint t0 = gid.y * 16u;
    const uint t1 = min(t0 + 16u, a.m_tokens);
    if (c >= GDP_CH || t0 >= a.m_tokens) return;

    device const float * w = (device const float *) (PB + a.conv_w_off) + c * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    device const float * st = GDP_CONV + ulong(a.slot_idx) * (3u * GDP_CH);

    float h0 = (t0 >= 3u) ? gdp_read_mixed(A, a, t0 - 3u, c) : st[t0 * GDP_CH + c];
    float h1 = (t0 >= 2u) ? gdp_read_mixed(A, a, t0 - 2u, c) : st[(t0 + 1u) * GDP_CH + c];
    float h2 = (t0 >= 1u) ? gdp_read_mixed(A, a, t0 - 1u, c) : st[2u * GDP_CH + c];

    for (uint t = t0; t < t1; t++) {
        const float xc = gdp_read_mixed(A, a, t, c);
        const float y  = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xc;
        A[a.conv_out_off + t * GDP_CH + c] = silu_f(y);
        h0 = h1; h1 = h2; h2 = xc;
    }

    if (c < GDP_HV) {
        const float dt   = ((device const float *) (PB + a.dt_off))[c];
        const float alog = ((device const float *) (PB + a.alog_off))[c];
        const float ea   = exp(alog);
        for (uint t = t0; t < t1; t++) {
            const float araw = A[a.a_off + t * GDP_HV + c];
            A[a.decay_off + t * GDP_HV + c] = exp(-ea * softplus_f(araw + dt));
        }
    }
    if (c < GDP_M * GDP_HV) {
        for (uint t = t0; t < t1; t++) {
            A[a.beta_off + t * (GDP_M * GDP_HV) + c] = sigm(A[a.b_off + t * (GDP_M * GDP_HV) + c]);
        }
    }
}

// Race-free post-prefill conv state save (handles ANY M >= 1!). Grid: (44, 1, 1), TG = 256
kernel void k_dory_gdp_conv_save(
    device const float * A [[buffer(2)]],
    device float * GDP_CONV [[buffer(9)]],
    constant GdpConvArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint c = gid * 256u + uint(tid);
    if (c >= GDP_CH) return;
    device float * st = GDP_CONV + ulong(a.slot_idx) * (3u * GDP_CH);
    const uint m = a.m_tokens;
    const float old1 = st[1u * GDP_CH + c];
    const float old2 = st[2u * GDP_CH + c];
    float n0, n1, n2;
    if (m >= 3u) {
        n0 = gdp_read_mixed(A, a, m - 3u, c);
        n1 = gdp_read_mixed(A, a, m - 2u, c);
        n2 = gdp_read_mixed(A, a, m - 1u, c);
    } else if (m == 2u) {
        n0 = old2;
        n1 = gdp_read_mixed(A, a, 0u, c);
        n2 = gdp_read_mixed(A, a, 1u, c);
    } else {
        n0 = old1;
        n1 = old2;
        n2 = gdp_read_mixed(A, a, 0u, c);
    }
    st[0u * GDP_CH + c] = n0;
    st[1u * GDP_CH + c] = n1;
    st[2u * GDP_CH + c] = n2;
}

// Speculative 1-Slot Ping-Pong GDP Conv1D + Pending Replay Stash (ZERO snapshot copies!)
// Handles:
//   - replay_n > 0: commits `replay_n` accepted raw inputs from `read_bank` into `GDP_CONV`
//   - m_tokens > 0, save_snaps != 0: computes causal conv1d + decay + beta in registers without clobbering `GDP_CONV`,
//     stashing raw inputs into `GDP_RAW_PEND[write_bank]` and post-conv (v, k, decay, beta) into `GDP_PEND[write_bank]`
//   - m_tokens > 0, save_snaps == 0: commits both `replay_n` and `m_tokens` into `GDP_CONV` (seamless return to scalar!)
//   - m_tokens == 0, replay_n > 0: pure flush into `GDP_CONV`!
// Grid: (ceil(11264 / 256) = 44, 1, 1), TG = 256
struct GdpConvSpecArgs {
    uint v_off, k_off, q_off, a_off, b_off;
    uint conv_out_off, decay_off, beta_off;
    uint conv_w_off, dt_off, alog_off;
    uint slot_idx, m_tokens, replay_n, save_snaps, read_bank, write_bank;
};

inline float gdp_read_mixed_spec(device const float * A, constant GdpConvSpecArgs & a, uint t, uint c) {
    if (c < GDP_V_CH) return A[a.v_off + t * GDP_V_CH + c];
    if (c < GDP_V_CH + GDP_K_CH) return A[a.k_off + t * GDP_K_CH + (c - GDP_V_CH)];
    return A[a.q_off + t * GDP_Q_CH + (c - GDP_V_CH - GDP_K_CH)];
}

kernel void k_dory_gdp_conv_spec(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    device float * GDP_CONV [[buffer(9)]],
    device float * GDP_PEND [[buffer(12)]],
    device float * GDP_RAW_PEND [[buffer(13)]],
    constant GdpConvSpecArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint c = gid * 256u + uint(tid);
    if (c >= GDP_CH) return;

    device float * st = GDP_CONV + ulong(a.slot_idx) * (3u * GDP_CH);
    float h0 = st[0u * GDP_CH + c];
    float h1 = st[1u * GDP_CH + c];
    float h2 = st[2u * GDP_CH + c];

    // Step 1: Replay `replay_n` committed raw inputs from `read_bank` into committed `GDP_CONV`
    if (a.replay_n > 0u) {
        device const float * raw_r = GDP_RAW_PEND + ulong(a.read_bank) * GDP_RAW_BANK_ELEMS + ulong(a.slot_idx) * GDP_RAW_SLOT_ELEMS;
        for (uint rt = 0; rt < a.replay_n; rt++) {
            const float xc = raw_r[ulong(rt) * GDP_CH + c];
            h0 = h1; h1 = h2; h2 = xc;
        }
        if (a.save_snaps != 0u || a.m_tokens == 0u) {
            st[0u * GDP_CH + c] = h0;
            st[1u * GDP_CH + c] = h1;
            st[2u * GDP_CH + c] = h2;
        }
    }

    if (a.m_tokens == 0u) return;

    device const float * w = (device const float *) (PB + a.conv_w_off) + c * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    device float * raw_w  = GDP_RAW_PEND + ulong(a.write_bank) * GDP_RAW_BANK_ELEMS + ulong(a.slot_idx) * GDP_RAW_SLOT_ELEMS;
    device float * pend_w = GDP_PEND     + ulong(a.write_bank) * GDP_PEND_BANK_ELEMS + ulong(a.slot_idx) * GDP_PEND_SLOT_ELEMS;

    // Step 2: Causal conv1d + SiLU over current `m_tokens`, stashing into `write_bank` when `save_snaps != 0`
    for (uint t = 0; t < a.m_tokens; t++) {
        const float xc = gdp_read_mixed_spec(A, a, t, c);
        if (a.save_snaps != 0u) {
            raw_w[ulong(t) * GDP_CH + c] = xc;
        }
        const float y  = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xc;
        const float sy = silu_f(y);
        A[a.conv_out_off + ulong(t) * GDP_CH + c] = sy;
        if (a.save_snaps != 0u && c < (GDP_V_CH + GDP_K_CH)) {
            pend_w[ulong(t) * GDP_PEND_STRIDE + c] = sy;
        }
        h0 = h1; h1 = h2; h2 = xc;
    }

    if (a.save_snaps == 0u) {
        st[0u * GDP_CH + c] = h0;
        st[1u * GDP_CH + c] = h1;
        st[2u * GDP_CH + c] = h2;
    }

    if (c < GDP_HV) {
        const float dt   = ((device const float *) (PB + a.dt_off))[c];
        const float alog = ((device const float *) (PB + a.alog_off))[c];
        const float ea   = exp(alog);
        for (uint t = 0; t < a.m_tokens; t++) {
            const float araw = A[a.a_off + t * GDP_HV + c];
            const float dec  = exp(-ea * softplus_f(araw + dt));
            A[a.decay_off + t * GDP_HV + c] = dec;
            if (a.save_snaps != 0u) {
                pend_w[ulong(t) * GDP_PEND_STRIDE + (GDP_V_CH + GDP_K_CH) + c] = dec;
            }
        }
    }
    if (c < GDP_M * GDP_HV) {
        for (uint t = 0; t < a.m_tokens; t++) {
            const float bt = sigm(A[a.b_off + t * (GDP_M * GDP_HV) + c]);
            A[a.beta_off + t * (GDP_M * GDP_HV) + c] = bt;
            if (a.save_snaps != 0u) {
                pend_w[ulong(t) * GDP_PEND_STRIDE + (GDP_V_CH + GDP_K_CH + GDP_HV) + c] = bt;
            }
        }
    }
}

// Register-Resident Householder-3 GDP Recurrence + 1-Slot Ping-Pong `rs_replay` (ZERO snapshot writes!)
// State buffer layout: [slot, hv (96), row/v (32), k (64)] FP32 -> 100% coalesced float2/lane across 32 lanes!
// Grid: (GDP_VHD / 4 = 8, GDP_HV = 96, 1), TG = (32, 4, 1) = 128 threads
struct GdpRecArgs {
    uint conv_out_off, decay_off, beta_off, out_off;
    uint slot_idx, m_tokens, replay_n, save_snaps, read_bank;
};

kernel void k_dory_gdp_recurrence(
    device float * A [[buffer(2)]],
    device float * GDP_SSM [[buffer(10)]],
    device const float * GDP_PEND [[buffer(12)]],
    constant GdpRecArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 tpitg [[thread_position_in_threadgroup]]
) {
    const uint tx  = tpitg.x;             // 0..31 (SIMD lane -> k = 2*tx, 2*tx+1)
    const uint ty  = tpitg.y;             // 0..3  (4 value rows per TG)
    const uint row = gid.x * 4u + ty;     // 0..31 (value dim)
    const uint hv  = gid.y;               // 0..95 (value head)
    const uint hk  = hv / 12u;            // repeat_interleave(12): exact match to dory2_model.py!

    const ulong slot_elems = ulong(GDP_HV) * GDP_VHD * GDP_KHD;
    const ulong row_off    = (ulong(hv) * GDP_VHD + ulong(row)) * GDP_KHD;
    device float * s_ptr   = GDP_SSM + ulong(a.slot_idx) * slot_elems + row_off;
    float2 ls = *(device const float2 *) (s_ptr + tx * 2u);

    // Step 1: Replay `replay_n` accepted tokens from previous spec_verify into `ls` & commit ONCE!
    if (a.replay_n > 0u) {
        device const float * pend_slot = GDP_PEND + ulong(a.read_bank) * GDP_PEND_BANK_ELEMS + ulong(a.slot_idx) * GDP_PEND_SLOT_ELEMS;
        for (uint rt = 0; rt < a.replay_n; rt++) {
            device const float * p_t = pend_slot + ulong(rt) * GDP_PEND_STRIDE;
            const float dec = p_t[(GDP_V_CH + GDP_K_CH) + hv];
            ls *= dec;

            #pragma unroll
            for (uint s_i = 0; s_i < GDP_M; s_i++) {
                device const float * k_ptr = p_t + GDP_V_CH + (s_i * GDP_HK + hk) * GDP_KHD;
                float2 kv = *(device const float2 *) (k_ptr + tx * 2u);
                kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
                const float vs = p_t[(s_i * GDP_HV + hv) * GDP_VHD + row];
                const float bs = p_t[(GDP_V_CH + GDP_K_CH + GDP_HV) + s_i * GDP_HV + hv];
                const float s_k = simd_sum(dot(ls, kv));
                ls += kv * (bs * (vs - s_k));
            }
        }
        if (a.save_snaps != 0u || a.m_tokens == 0u) {
            *(device float2 *) (s_ptr + tx * 2u) = ls;
        }
    }

    // Step 2: Advance current `m_tokens` in registers (ZERO SSM writes when save_snaps != 0!)
    for (uint t = 0; t < a.m_tokens; t++) {
        device const float * conv_t = A + a.conv_out_off + ulong(t) * GDP_CH;
        const float dec = A[a.decay_off + t * GDP_HV + hv];
        ls *= dec;

        #pragma unroll
        for (uint s_i = 0; s_i < GDP_M; s_i++) {
            device const float * k_ptr = conv_t + GDP_V_CH + (s_i * GDP_HK + hk) * GDP_KHD;
            float2 kv = *(device const float2 *) (k_ptr + tx * 2u);
            kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            const float vs = conv_t[(s_i * GDP_HV + hv) * GDP_VHD + row];
            const float bs = A[a.beta_off + t * (GDP_M * GDP_HV) + s_i * GDP_HV + hv];
            const float s_k = simd_sum(dot(ls, kv));
            ls += kv * (bs * (vs - s_k));
        }

        device const float * q_ptr = conv_t + GDP_V_CH + GDP_K_CH + hk * GDP_KHD;
        float2 qv = *(device const float2 *) (q_ptr + tx * 2u);
        qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * 0.125f; // 64^-0.5 = 0.125
        const float y = simd_sum(dot(ls, qv));
        if (tx == 0) {
            A[a.out_off + t * GDP_VDIM + hv * GDP_VHD + row] = y;
        }
    }

    if (a.save_snaps == 0u && a.m_tokens > 0u) {
        *(device float2 *) (s_ptr + tx * 2u) = ls;
    }
}

// Exact Gated Group RMSNorm (Astra §1: multiply by SiLU(z) BEFORE normalizing 8 groups of 384 channels!)
// Grid: (GDP_HK = 8, M, 1), TG = 96 (3 simdgroups x 1 float4 = 384 floats coalesced!)
struct GdpOutNormArgs { uint out_off, z_off, y_off, y_h_off, w_off; float eps; };

kernel void k_dory_gdp_out_norm(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    constant GdpOutNormArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    const uint g = gid.x; // 0..7
    const uint m = gid.y;
    const uint base = g * GDP_NORM_GRP;
    const float4 ov = ((device const float4 *) (A + a.out_off + m * GDP_VDIM + base))[tid];
    const float4 zv = ((device const float4 *) (A + a.z_off   + m * GDP_VDIM + base))[tid];
    const float4 wv = ((device const float4 *) ((device const float *) (PB + a.w_off) + base))[tid];

    const float4 gv = ov * float4(silu_f(zv.x), silu_f(zv.y), silu_f(zv.z), silu_f(zv.w));
    const float ss = tg_sum(dot(gv, gv), sh, sg, lane, 3);
    const float r = rsqrt(ss / float(GDP_NORM_GRP) + a.eps);

    const float4 yv = (gv * r) * wv;
    ((device float4 *) (A + a.y_off + m * GDP_VDIM + base))[tid] = yv;
    if (a.y_h_off != 0u) {
        ((device half4 *) (((device half *) (A + a.y_h_off)) + m * GDP_VDIM + base))[tid] = half4(yv);
    }
}

// ---- 8. NoPE GQA-3 Full Attention (24 Q, 8 KV, hd=128, ZERO RoPE, ZERO QK-norm!) ----
struct KvStoreArgs { uint k_off, v_off, kv_off_lo, kv_off_hi, kv_cap, pos0; };
// Grid: (ATTN_NKV = 8, M, 1), TG = 128
kernel void k_dory_nope_kv_store(
    device const float * A [[buffer(2)]],
    device half * KV [[buffer(3)]],
    constant KvStoreArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint hi  = gid.x;
    const uint m   = gid.y;
    const uint pos = a.pos0 + m;
    const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
    const ulong stride  = ulong(ATTN_NKV * ATTN_HD);
    const ulong off     = ulong(pos) * stride + ulong(hi * ATTN_HD + tid);
    KV[kv_base + off] = half(A[a.k_off + m * (ATTN_NKV * ATTN_HD) + hi * ATTN_HD + tid]);
    KV[kv_base + ulong(a.kv_cap) * stride + off] = half(A[a.v_off + m * (ATTN_NKV * ATTN_HD) + hi * ATTN_HD + tid]);
}

// Shared-KV GQA-3 NoPE SDPA (Short-Context & Prefill): loads each K/V vector ONCE for all 3 Q heads!
// Grid: (ATTN_NKV = 8, M, 1), TG = 32 (4 floats/lane = 128 head_dim -> 3x less KV DRAM traffic!)
struct SdpaArgs {
    uint q_off, out_off, out_h_off;
    uint kv_off_lo, kv_off_hi, kv_cap, pos0;
    float scale;
};

kernel void k_dory_nope_sdpa(
    device float * A [[buffer(2)]],
    device const half * KV [[buffer(3)]],
    constant SdpaArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint kvh   = gid.x; // 0..7
    const uint m     = gid.y;
    const uint h0    = kvh * 3u;
    const uint k_end = a.pos0 + m + 1u;

    float4 qv[3];
    float max_s[3] = { -1e30f, -1e30f, -1e30f };
    float sum_e[3] = { 0.0f, 0.0f, 0.0f };
    float4 acc[3]  = { float4(0.0f), float4(0.0f), float4(0.0f) };
    #pragma unroll
    for (uint j = 0; j < 3u; j++) {
        qv[j] = (*(device const float4 *) (A + a.q_off + m * (ATTN_NQ * ATTN_HD) + (h0 + j) * ATTN_HD + lane * 4u)) * a.scale;
    }

    const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
    const ulong stride  = ulong(ATTN_NKV * ATTN_HD);
    const ulong k_slab  = kv_base + ulong(kvh * ATTN_HD + lane * 4u);
    const ulong v_slab  = kv_base + ulong(a.kv_cap) * stride + ulong(kvh * ATTN_HD + lane * 4u);

    for (uint p = 0; p < k_end; p++) {
        const float4 kv = float4(*(device const half4 *) (KV + k_slab + ulong(p) * stride));
        const float4 vv = float4(*(device const half4 *) (KV + v_slab + ulong(p) * stride));
        #pragma unroll
        for (uint j = 0; j < 3u; j++) {
            const float s  = simd_sum(dot(qv[j], kv));
            const float nm = max(max_s[j], s);
            const float eo = exp(max_s[j] - nm);
            const float ec = exp(s - nm);
            acc[j]   = acc[j] * eo + vv * ec;
            sum_e[j] = sum_e[j] * eo + ec;
            max_s[j] = nm;
        }
    }

    #pragma unroll
    for (uint j = 0; j < 3u; j++) {
        const float4 ov = acc[j] * (1.0f / sum_e[j]);
        const uint dst_off = m * (ATTN_NQ * ATTN_HD) + (h0 + j) * ATTN_HD + lane * 4u;
        *(device float4 *) (A + a.out_off + dst_off) = ov;
        if (a.out_h_off != 0u) {
            *(device half4 *) (((device half *) (A + a.out_h_off)) + dst_off) = half4(ov);
        }
    }
}

// Multi-Row Shared-KV GQA-3 Split-K SDPA for long contexts (M = 1..16, pos0 + M > 128):
// Loads each K/V vector ONCE and updates all 3 Q heads sharing that KV head -> 3x less KV DRAM traffic!
// Grid: (ATTN_NKV = 8, SPLITS = 16, M), TG = 32
struct SdpaSplitArgs {
    uint q_off, part_off, out_off, out_h_off;
    uint kv_off_lo, kv_off_hi, kv_cap, pos0;
    float scale;
};

kernel void k_dory_nope_sdpa_splitk(
    device float * A [[buffer(2)]],
    device const half * KV [[buffer(3)]],
    constant SdpaSplitArgs & a [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint kvh   = gid.x;
    const uint s_idx = gid.y;
    const uint m_row = gid.z;
    const uint h0    = kvh * 3u;
    const uint k_end = a.pos0 + m_row + 1u;
    const uint chunk = (k_end + SPLITS - 1u) / SPLITS;
    const uint p0    = s_idx * chunk;
    const uint p1    = min(p0 + chunk, k_end);

    if (p0 >= p1) {
        #pragma unroll
        for (uint j = 0; j < 3u; j++) {
            device float * part = A + a.part_off + ((m_row * ATTN_NQ + h0 + j) * SPLITS + s_idx) * SPLIT_STRIDE;
            if (lane == 0) { part[ATTN_HD] = -1e30f; part[ATTN_HD + 1u] = 0.0f; }
            *(device float4 *) (part + lane * 4u) = float4(0.0f);
        }
        return;
    }

    float4 qv[3];
    float max_s[3] = { -1e30f, -1e30f, -1e30f };
    float sum_e[3] = { 0.0f, 0.0f, 0.0f };
    float4 acc[3]  = { float4(0.0f), float4(0.0f), float4(0.0f) };
    #pragma unroll
    for (uint j = 0; j < 3u; j++) {
        qv[j] = (*(device const float4 *) (A + a.q_off + m_row * (ATTN_NQ * ATTN_HD) + (h0 + j) * ATTN_HD + lane * 4u)) * a.scale;
    }

    const ulong kv_base = (ulong(a.kv_off_hi) << 32) | ulong(a.kv_off_lo);
    const ulong stride  = ulong(ATTN_NKV * ATTN_HD);
    const ulong k_slab  = kv_base + ulong(kvh * ATTN_HD + lane * 4u);
    const ulong v_slab  = kv_base + ulong(a.kv_cap) * stride + ulong(kvh * ATTN_HD + lane * 4u);

    for (uint p = p0; p < p1; p++) {
        const float4 kv = float4(*(device const half4 *) (KV + k_slab + ulong(p) * stride));
        const float4 vv = float4(*(device const half4 *) (KV + v_slab + ulong(p) * stride));
        #pragma unroll
        for (uint j = 0; j < 3u; j++) {
            const float sc = simd_sum(dot(qv[j], kv));
            const float nm = max(max_s[j], sc);
            const float eo = exp(max_s[j] - nm);
            const float ec = exp(sc - nm);
            acc[j]   = acc[j] * eo + vv * ec;
            sum_e[j] = sum_e[j] * eo + ec;
            max_s[j] = nm;
        }
    }
    #pragma unroll
    for (uint j = 0; j < 3u; j++) {
        device float * part = A + a.part_off + ((m_row * ATTN_NQ + h0 + j) * SPLITS + s_idx) * SPLIT_STRIDE;
        *(device float4 *) (part + lane * 4u) = acc[j];
        if (lane == 0) { part[ATTN_HD] = max_s[j]; part[ATTN_HD + 1u] = sum_e[j]; }
    }
}

// Grid: (ATTN_NQ = 24, M, 1), TG = 32
kernel void k_dory_nope_sdpa_reduce(
    device float * A [[buffer(2)]],
    constant SdpaSplitArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint h     = gid.x;
    const uint m_row = gid.y;
    float max_s = -1e30f;
    float sum_e = 0.0f;
    float4 acc  = float4(0.0f);
    for (uint s_idx = 0; s_idx < SPLITS; s_idx++) {
        device const float * part = A + a.part_off + ((m_row * ATTN_NQ + h) * SPLITS + s_idx) * SPLIT_STRIDE;
        const float pm = part[ATTN_HD];
        const float ps = part[ATTN_HD + 1u];
        if (ps <= 0.0f) continue;
        const float4 pv = *(device const float4 *) (part + lane * 4u);
        const float nm = max(max_s, pm);
        const float eo = exp(max_s - nm);
        const float ec = exp(pm - nm);
        acc   = acc * eo + pv * ec;
        sum_e = sum_e * eo + ps * ec;
        max_s = nm;
    }
    const float4 ov = acc * (1.0f / sum_e);
    const uint dst_off = m_row * (ATTN_NQ * ATTN_HD) + h * ATTN_HD + lane * 4u;
    *(device float4 *) (A + a.out_off + dst_off) = ov;
    if (a.out_h_off != 0u) {
        *(device half4 *) (((device half *) (A + a.out_h_off)) + dst_off) = half4(ov);
    }
}

// ---- 9. LoopSeam Entry & StateUpdate + LoopSeam Exit ----
// Entry: entry = state + input_h; if loop == 0: x = entry; else: x = eg1 * rmsnorm(entry) + eb + imix * input_h
// Grid: (M, 1, 1), TG = 256
struct SeamEntryArgs {
    uint state_off, input_h_off, entry_off, entry_h_off, x_off;
    uint norm_w_off, eg1_off, eb_off, imix_off;
    uint loop_idx;
    float eps;
};

kernel void k_dory_loop_seam_entry(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    device const uchar * COND [[buffer(7)]],
    constant SeamEntryArgs & a [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[32];
    device const float * st = A + a.state_off + m * H;
    device const float * ih = A + a.input_h_off + m * H;
    device float * en       = A + a.entry_off + m * H;
    device float * xo       = A + a.x_off + m * H;
    device half * enh       = (a.entry_h_off != 0u) ? (((device half *) (A + a.entry_h_off)) + m * H) : nullptr;

    float ev[12];
    float ss = 0.0f;
    for (uint k = 0; k < 12u; k++) {
        const uint i = uint(tid) + k * 256u;
        const float e = st[i] + ih[i];
        ev[k] = e;
        en[i] = e;
        if (enh != nullptr) enh[i] = half(e);
        if (a.loop_idx > 0u) ss += e * e;
    }

    if (a.loop_idx == 0u) {
        for (uint k = 0; k < 12u; k++) {
            const uint i = uint(tid) + k * 256u;
            xo[i] = ev[k];
        }
        return;
    }

    ss = tg_sum(ss, sh, sg, lane, 8);
    const float r = rsqrt(ss / float(H) + a.eps);
    device const float * nw   = (device const float *) (PB + a.norm_w_off);
    device const float * eg1  = (device const float *) (COND + a.eg1_off);
    device const float * eb   = (device const float *) (COND + a.eb_off);
    device const float * imix = (device const float *) (COND + a.imix_off);

    for (uint k = 0; k < 12u; k++) {
        const uint i = uint(tid) + k * 256u;
        xo[i] = eg1[i] * (ev[k] * r * nw[i]) + eb[i] + imix[i] * ih[i];
    }
}

// StateUpdate + LoopSeam Exit:
//   step = sigmoid(proj_entry + proj_bias) * softplus(base_alpha_raw)
//   new_state = state + step * (x - state)
//   state = state + exit_gate_eff * (new_state - state)
// Grid: (ceil(H / 256) = 12, M, 1), TG = 256
struct LoopExitArgs {
    uint state_off, x_off, proj_off;
    uint proj_bias_off, base_alpha_off, exit_gate_off;
    uint m_tokens;
};

kernel void k_dory_loop_exit_update(
    device const uchar * PB [[buffer(1)]],
    device float * A [[buffer(2)]],
    device const uchar * COND [[buffer(7)]],
    constant LoopExitArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint c = gid.x * 256u + uint(tid);
    const uint m = gid.y;
    if (c >= H || m >= a.m_tokens) return;
    const float pb  = ((device const float *) (PB + a.proj_bias_off))[c];
    const float ba  = ((device const float *) (PB + a.base_alpha_off))[c];
    const float eg  = ((device const float *) (COND + a.exit_gate_off))[c];
    const float st  = A[a.state_off + m * H + c];
    const float xv  = A[a.x_off     + m * H + c];
    const float pr  = A[a.proj_off  + m * H + c] + pb;
    const float step = sigm(pr) * softplus_f(ba);
    const float new_st = st + step * (xv - st);
    A[a.state_off + m * H + c] = st + eg * (new_st - st);
}

// ---- 10. 2-Stage Deterministic GPU Argmax (VOCAB = 131,072 -> eliminates 512 KiB CPU scan!) ----
struct ArgmaxArgs { uint val_off, idx_off; };

inline void argmax_better(thread float & bv, thread uint & bi, float v, uint i) {
    if (!isnan(v) && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
}

inline void argmax_tg_reduce(thread float & bv, thread uint & bi, threadgroup float * sv, threadgroup uint * si, ushort sg, ushort lane) {
    for (ushort d = 16; d > 0; d >>= 1) {
        const float ov = simd_shuffle_xor(bv, d);
        const uint  oi = simd_shuffle_xor(bi, d);
        argmax_better(bv, bi, ov, oi);
    }
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        bv = (lane < 8u) ? sv[lane] : -INFINITY;
        bi = (lane < 8u) ? si[lane] : 0xFFFFFFFFu;
        for (ushort d = 4; d > 0; d >>= 1) {
            const float ov = simd_shuffle_xor(bv, d);
            const uint  oi = simd_shuffle_xor(bi, d);
            argmax_better(bv, bi, ov, oi);
        }
    }
}

// Grid: (256, 1, 1), TG = 256 -> covers 256 * 512 = 131,072 logits!
kernel void k_dory_argmax_stage1(
    device float * A [[buffer(2)]],
    device const float * L [[buffer(4)]],
    constant ArgmaxArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sv[8];
    threadgroup uint  si[8];
    const uint i0 = gid * 512u + uint(tid);
    const uint i1 = i0 + 256u;
    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    argmax_better(bv, bi, L[i0], i0);
    argmax_better(bv, bi, L[i1], i1);
    argmax_tg_reduce(bv, bi, sv, si, sg, lane);
    if (tid == 0) {
        A[a.val_off + gid] = bv;
        ((device uint *) (A + a.idx_off))[gid] = bi;
    }
}

// Grid: (1, 1, 1), TG = 256 -> writes winning token ID to TOKS[1]!
kernel void k_dory_argmax_stage2(
    device const float * A [[buffer(2)]],
    constant ArgmaxArgs & a [[buffer(5)]],
    device uint * TOKS [[buffer(6)]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sv[8];
    threadgroup uint  si[8];
    float bv = A[a.val_off + uint(tid)];
    uint  bi = ((device const uint *) (A + a.idx_off))[uint(tid)];
    argmax_tg_reduce(bv, bi, sv, si, sg, lane);
    if (tid == 0) {
        TOKS[1] = (bi == 0xFFFFFFFFu) ? 0u : bi;
    }
}

// Multi-Row Deterministic GPU Argmax (M = 1..16 verified rows simultaneously!)
struct ArgmaxRowsArgs { uint val_off, idx_off, out_tok_off; };

// Grid: (256, M, 1), TG = 256 -> covers M * 131,072 logits!
kernel void k_dory_argmax_rows_s1(
    device float * A [[buffer(2)]],
    device const float * L [[buffer(4)]],
    constant ArgmaxRowsArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sv[8];
    threadgroup uint  si[8];
    const uint block = gid.x;
    const uint row   = gid.y;
    device const float * lrow = L + ulong(row) * 131072ul;
    const uint i0 = block * 512u + uint(tid);
    const uint i1 = i0 + 256u;
    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    argmax_better(bv, bi, lrow[i0], i0);
    argmax_better(bv, bi, lrow[i1], i1);
    argmax_tg_reduce(bv, bi, sv, si, sg, lane);
    if (tid == 0) {
        A[a.val_off + row * 256u + block] = bv;
        ((device uint *) (A + a.idx_off))[row * 256u + block] = bi;
    }
}

// Grid: (1, M, 1), TG = 256 -> writes M winning token IDs to TOKS[out_tok_off + row]!
kernel void k_dory_argmax_rows_s2(
    device const float * A [[buffer(2)]],
    constant ArgmaxRowsArgs & a [[buffer(5)]],
    device uint * TOKS [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sv[8];
    threadgroup uint  si[8];
    const uint row = gid.y;
    float bv = A[a.val_off + row * 256u + uint(tid)];
    uint  bi = ((device const uint *) (A + a.idx_off))[row * 256u + uint(tid)];
    argmax_tg_reduce(bv, bi, sv, si, sg, lane);
    if (tid == 0) {
        TOKS[a.out_tok_off + row] = (bi == 0xFFFFFFFFu) ? 0u : bi;
    }
}

// ============================================================================
// 11. DoryDraftV1 Metal 4 Kernels (2-Layer, 768-dim, 12Q/4KV, hd=64, 8-pos Block)
// ============================================================================
constant uint DRAFT_DIM = 768;
constant uint DRAFT_NQ  = 12;
constant uint DRAFT_NKV = 4;
constant uint DRAFT_HD  = 64;
constant uint DRAFT_CTX_CAP = 256;

// Capture post-residual hidden state (m, 3072) into TAPS_TMP[row, tap_idx, 3072] (only when drafter loaded!)
// Grid: (H/256 = 12, m, 1), TG = 256
struct TapCapArgs { uint src_off, dst_off, tap_idx; };
kernel void k_dory_tap_capture(
    device const float * A [[buffer(2)]],
    device float * DA [[buffer(14)]],
    constant TapCapArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint c = gid.x * 256u + uint(tid);
    const uint m = gid.y;
    if (c >= H) return;
    DA[a.dst_off + (m * 4u + a.tap_idx) * H + c] = A[a.src_off + m * H + c];
}

// FP16 Weight x FP32 Input Multi-Row GEMV for DoryDraftV1 (m_tokens = 1..16, 4 rows/TG)
// Supports writing to DA (to_main_a == 0) OR main engine A + optional FP16 norm_h (to_main_a == 1)!
// Grid: (ceil(rows / 4), 1, 1), TG = 128
struct DraftGemvArgs {
    uint w_off, in_off, out_off, out_h_off;
    uint rows, cols, m_tokens, add_to_out, in_from_a, to_main_a;
};
kernel void k_dory_draft_gemv(
    device float * A [[buffer(2)]],
    device float * DA [[buffer(14)]],
    device const half * DW [[buffer(15)]],
    constant DraftGemvArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint r = gid * 4u + uint(sg);
    if (r >= a.rows) return;
    device const half * wrow = DW + ulong(a.w_off) + ulong(r) * ulong(a.cols);
    device const float * X = (a.in_from_a != 0u) ? (A + a.in_off) : (DA + a.in_off);
    float acc[16];
    for (uint t = 0; t < a.m_tokens; t++) acc[t] = 0.0f;

    for (uint i = uint(lane) * 8u; i < a.cols; i += 256u) {
        const float4 wa = float4(*(device const half4 *) (wrow + i));
        const float4 wb = float4(*(device const half4 *) (wrow + i + 4u));
        for (uint t = 0; t < a.m_tokens; t++) {
            device const float * xt = X + t * a.cols + i;
            acc[t] += dot(wa, *(device const float4 *) xt) + dot(wb, *(device const float4 *) (xt + 4u));
        }
    }
    for (uint t = 0; t < a.m_tokens; t++) acc[t] = simd_sum(acc[t]);
    if (lane == 0) {
        device float * dst = (a.to_main_a != 0u) ? (A + a.out_off) : (DA + a.out_off);
        device half * dst_h = (a.out_h_off != 0u) ? ((device half *) (A + a.out_h_off)) : nullptr;
        for (uint t = 0; t < a.m_tokens; t++) {
            const uint idx = t * a.rows + r;
            const float v = (a.add_to_out != 0u) ? (dst[idx] + acc[t]) : acc[t];
            dst[idx] = v;
            if (dst_h != nullptr) dst_h[idx] = half(v);
        }
    }
}

// 1-Simdgroup Zero-Shmem RMSNorm for DoryDraftV1 (dim = 64 or 768, eps = 1e-6!)
// Grid: (n_vecs, 1, 1), TG = 32
struct DraftNormArgs { uint in_off, out_off, w_off, dim; float eps; };
kernel void k_dory_draft_rmsnorm(
    device float * DA [[buffer(14)]],
    device const float * DP [[buffer(16)]],
    constant DraftNormArgs & a [[buffer(5)]],
    uint vec_id [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    device const float * x = DA + a.in_off + ulong(vec_id) * ulong(a.dim);
    device float * y       = DA + a.out_off + ulong(vec_id) * ulong(a.dim);
    device const float * w = DP + a.w_off;
    float ss = 0.0f;
    for (uint i = uint(lane) * 2u; i < a.dim; i += 64u) {
        const float2 v = *(device const float2 *) (x + i);
        ss += dot(v, v);
    }
    const float r = rsqrt(simd_sum(ss) / float(a.dim) + a.eps);
    for (uint i = uint(lane) * 2u; i < a.dim; i += 64u) {
        const float2 v = *(device const float2 *) (x + i);
        const float2 wv = *(device const float2 *) (w + i);
        *(device float2 *) (y + i) = (v * r) * wv;
    }
}

// Build 8-token draft block x_blk[0..8, 768]: row 0 = anc_h, rows 1..7 = mask_emb[0..7]
// Grid: (3, 8, 1), TG = 256
struct DraftBlkArgs { uint anc_off, mask_off, out_off; };
kernel void k_dory_draft_build_blk(
    device float * DA [[buffer(14)]],
    device const float * DP [[buffer(16)]],
    constant DraftBlkArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint c = gid.x * 256u + uint(tid);
    const uint m = gid.y;
    if (c >= DRAFT_DIM) return;
    DA[a.out_off + m * DRAFT_DIM + c] = (m == 0u) ? DA[a.anc_off + c] : DP[a.mask_off + (m - 1u) * DRAFT_DIM + c];
}

// Append `n_new` projected K/V rows into circular context ring buffer `ctx_kv[layer, cap=256, 256]`
// Grid: (1, n_new, 1), TG = 256
struct DraftRingArgs { uint src_off, dst_base, write_head, cap, dim; };
kernel void k_dory_draft_ring_append(
    device float * DA [[buffer(14)]],
    constant DraftRingArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint c = gid.x * 256u + uint(tid);
    const uint r = gid.y;
    if (c >= a.dim) return;
    const uint slot = (a.write_head + r) % a.cap;
    DA[a.dst_base + ulong(slot) * ulong(a.dim) + c] = DA[a.src_off + ulong(r) * ulong(a.dim) + c];
}

// SwiGLU activation: gate[i] = silu(gate[i]) * up[i]
// Grid: (ceil(n / 256), 1, 1), TG = 256
struct DraftSwigluArgs { uint gate_off, up_off, n_total; };
kernel void k_dory_draft_swiglu(
    device float * DA [[buffer(14)]],
    constant DraftSwigluArgs & a [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]
) {
    const uint i = gid * 256u + uint(tid);
    if (i >= a.n_total) return;
    DA[a.gate_off + i] = silu_f(DA[a.gate_off + i]) * DA[a.up_off + i];
}

// Exact Interleaved-RoPE (base=100000.0) GQA-3 SDPA for DoryDraftV1 (12Q / 4KV, hd=64)
// Lane l (0..31) holds exact RoPE pair (2*l, 2*l+1) -> ZERO shmem, ZERO RoPE shuffles!
// Grid: (DRAFT_NQ = 12, M_blk = 8, 1), TG = 32
struct DraftSdpaArgs {
    uint q_off, blk_k_off, blk_v_off, ctx_k_base, ctx_v_base, out_off;
    uint ctx_head, ctx_len, ctx_cap;
};
kernel void k_dory_draft_sdpa(
    device float * DA [[buffer(14)]],
    constant DraftSdpaArgs & a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint h   = gid.x; // 0..11
    const uint m   = gid.y; // 0..7
    const uint kvh = h / 3u; // GQA-3 (12Q / 4KV)
    const uint kv_dim = DRAFT_NKV * DRAFT_HD; // 256
    const float inv_freq = pow(100000.0f, -float(uint(lane) * 2u) / float(DRAFT_HD));

    const float2 q_raw = *(device const float2 *) (DA + a.q_off + m * DRAFT_DIM + h * DRAFT_HD + uint(lane) * 2u);
    const float ang_q = float(a.ctx_len + m) * inv_freq;
    const float cq = cos(ang_q), sq = sin(ang_q);
    const float2 q_rot = float2(q_raw.x * cq - q_raw.y * sq, q_raw.x * sq + q_raw.y * cq) * 0.125f; // 64^-0.5

    float max_s = -1e30f;
    float sum_e = 0.0f;
    float2 acc  = float2(0.0f);
    const uint total_k = a.ctx_len + m + 1u;

    for (uint p = 0; p < total_k; p++) {
        float2 k_raw, vv;
        if (p < a.ctx_len) {
            const uint slot = (a.ctx_head + p) % a.ctx_cap;
            k_raw = *(device const float2 *) (DA + a.ctx_k_base + ulong(slot) * kv_dim + kvh * DRAFT_HD + uint(lane) * 2u);
            vv    = *(device const float2 *) (DA + a.ctx_v_base + ulong(slot) * kv_dim + kvh * DRAFT_HD + uint(lane) * 2u);
        } else {
            const uint bm = p - a.ctx_len;
            k_raw = *(device const float2 *) (DA + a.blk_k_off + bm * kv_dim + kvh * DRAFT_HD + uint(lane) * 2u);
            vv    = *(device const float2 *) (DA + a.blk_v_off + bm * kv_dim + kvh * DRAFT_HD + uint(lane) * 2u);
        }
        const float ang_k = float(p) * inv_freq;
        const float ck = cos(ang_k), sk = sin(ang_k);
        const float2 k_rot = float2(k_raw.x * ck - k_raw.y * sk, k_raw.x * sk + k_raw.y * ck);
        const float s  = simd_sum(dot(q_rot, k_rot));
        const float nm = max(max_s, s);
        const float eo = exp(max_s - nm);
        const float ec = exp(s - nm);
        acc   = acc * eo + vv * ec;
        sum_e = sum_e * eo + ec;
        max_s = nm;
    }

    *(device float2 *) (DA + a.out_off + m * DRAFT_DIM + h * DRAFT_HD + uint(lane) * 2u) = acc * (1.0f / sum_e);
}
