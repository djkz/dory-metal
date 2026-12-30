//! `.dorydraft` v1 (`DORYDR01`) loader & GPU layout for `DoryDraftV1`
//! (2-layer, 768-dim, 12Q/4KV, hd=64, SwiGLU 2048, 8-pos causal masked-block drafter
//!  tapping post-GDP layers `L11, L37_p0, L37_p1, L50` and sharing target `embed_tokens` + `lm_head`).

use crate::cartridge::sha256_bytes;
use std::fs::OpenOptions;
use std::io::{BufReader, Read};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

pub const DRAFT_MAGIC: [u8; 8] = *b"DORYDR01";
pub const DRAFT_VERSION: u32 = 1;
pub const DRAFT_HEADER_BYTES: usize = 64;
pub const DRAFT_TRAILER_BYTES: usize = 32;
pub const DRAFT_MAX_FILE_BYTES: u64 = 128 * 1024 * 1024;

pub const DRAFT_DIM: usize = 768;
pub const DRAFT_LAYERS: usize = 2;
pub const DRAFT_NQ: usize = 12;
pub const DRAFT_NKV: usize = 4;
pub const DRAFT_HD: usize = 64;
pub const DRAFT_FF: usize = 2048;
pub const DRAFT_BLOCK_LEN: usize = 8; // 1 anchor + 7 masked slots
pub const DRAFT_SLOTS: usize = DRAFT_BLOCK_LEN - 1; // 7 predicted tokens
pub const DRAFT_CTX_CAP: usize = 256;
pub const DRAFT_TARGET_H: usize = 3072;

#[derive(Clone, Copy)]
pub struct DraftLayerOffs {
    pub norm1_f32: u32, // float offset in draft_f32_buf
    pub q_f16: u32,     // half offset in draft_f16_buf
    pub k_f16: u32,
    pub v_f16: u32,
    pub o_f16: u32,
    pub q_norm_f32: u32,
    pub k_norm_f32: u32,
    pub norm2_f32: u32,
    pub gate_f16: u32,
    pub up_f16: u32,
    pub down_f16: u32,
}

#[derive(Clone, Copy)]
pub struct DraftWeightOffs {
    pub tap_proj_f16: u32, // (768, 12288)
    pub tap_norm_f32: u32, // (768,)
    pub emb_proj_f16: u32, // (768, 3072)
    pub mask_emb_f32: u32, // (7, 768)
    pub layers: [DraftLayerOffs; DRAFT_LAYERS],
    pub out_norm_f32: u32, // (768,)
    pub out_proj_f16: u32, // (3072, 768)
}

pub struct DoryDraftWeights {
    pub f16_weights: Vec<u16>,
    pub f32_params: Vec<f32>,
    pub offs: DraftWeightOffs,
    pub sha256: [u8; 32],
}

impl DoryDraftWeights {
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let f = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)?;
        let md = f.metadata()?;
        if !md.is_file() || md.len() > DRAFT_MAX_FILE_BYTES {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid .dorydraft file size"));
        }
        let mut all = Vec::new();
        all.try_reserve_exact(md.len() as usize)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::OutOfMemory, "OOM reading .dorydraft"))?;
        BufReader::new(f).take(DRAFT_MAX_FILE_BYTES + 1).read_to_end(&mut all)?;
        if all.len() < DRAFT_HEADER_BYTES + DRAFT_TRAILER_BYTES {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, ".dorydraft too short"));
        }
        let body_len = all.len() - DRAFT_TRAILER_BYTES;
        let actual_sha = sha256_bytes(&all[..body_len]);
        if actual_sha.as_slice() != &all[body_len..] {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, ".dorydraft SHA-256 mismatch"));
        }

        let hdr = &all[..DRAFT_HEADER_BYTES];
        if &hdr[0..8] != &DRAFT_MAGIC {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad .dorydraft magic"));
        }
        let u32_at = |o: usize| u32::from_le_bytes(hdr[o..o + 4].try_into().unwrap());
        let ver = u32_at(8);
        if ver != DRAFT_VERSION {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("unsupported .dorydraft version {ver}")));
        }
        let dims = (
            u32_at(12) as usize,
            u32_at(16) as usize,
            u32_at(20) as usize,
            u32_at(24) as usize,
            u32_at(28) as usize,
            u32_at(32) as usize,
            u32_at(36) as usize,
            u32_at(40) as usize,
        );
        if dims != (DRAFT_DIM, DRAFT_LAYERS, DRAFT_NQ, DRAFT_NKV, DRAFT_HD, DRAFT_FF, DRAFT_BLOCK_LEN, DRAFT_TARGET_H) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("incompatible .dorydraft dims {dims:?}")));
        }

        let mut f16_weights: Vec<u16> = Vec::new();
        f16_weights.try_reserve_exact(27_000_000)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::OutOfMemory, "OOM allocating .dorydraft f16 weights"))?;
        let mut f32_params: Vec<f32> = Vec::new();
        f32_params.try_reserve_exact(16_384)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::OutOfMemory, "OOM allocating .dorydraft f32 params"))?;
        let mut p = DRAFT_HEADER_BYTES;

        let read_f16 = |p: &mut usize, dst: &mut Vec<u16>, n: usize| -> std::io::Result<u32> {
            while dst.len() % 8 != 0 { dst.push(0); }
            let off = dst.len() as u32;
            let bytes = n * 2;
            if *p + bytes > body_len {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "truncated .dorydraft f16 tensor"));
            }
            for ch in all[*p..*p + bytes].chunks_exact(2) {
                let h = u16::from_le_bytes([ch[0], ch[1]]);
                if (h & 0x7C00) == 0x7C00 {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "non-finite FP16 .dorydraft weight"));
                }
                dst.push(h);
            }
            *p += bytes;
            Ok(off)
        };
        let read_f32 = |p: &mut usize, dst: &mut Vec<f32>, n: usize| -> std::io::Result<u32> {
            while dst.len() % 4 != 0 { dst.push(0.0); }
            let off = dst.len() as u32;
            let bytes = n * 4;
            if *p + bytes > body_len {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "truncated .dorydraft f32 tensor"));
            }
            for ch in all[*p..*p + bytes].chunks_exact(4) {
                let v = f32::from_le_bytes(ch.try_into().unwrap());
                if !v.is_finite() {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "non-finite .dorydraft f32 param"));
                }
                dst.push(v);
            }
            *p += bytes;
            Ok(off)
        };

        let tap_proj_f16 = read_f16(&mut p, &mut f16_weights, DRAFT_DIM * (4 * DRAFT_TARGET_H))?;
        let tap_norm_f32 = read_f32(&mut p, &mut f32_params, DRAFT_DIM)?;
        let emb_proj_f16 = read_f16(&mut p, &mut f16_weights, DRAFT_DIM * DRAFT_TARGET_H)?;
        let mask_emb_f32 = read_f32(&mut p, &mut f32_params, DRAFT_SLOTS * DRAFT_DIM)?;

        let mut layers_vec = Vec::with_capacity(DRAFT_LAYERS);
        for _ in 0..DRAFT_LAYERS {
            let norm1_f32 = read_f32(&mut p, &mut f32_params, DRAFT_DIM)?;
            let q_f16 = read_f16(&mut p, &mut f16_weights, (DRAFT_NQ * DRAFT_HD) * DRAFT_DIM)?;
            let k_f16 = read_f16(&mut p, &mut f16_weights, (DRAFT_NKV * DRAFT_HD) * DRAFT_DIM)?;
            let v_f16 = read_f16(&mut p, &mut f16_weights, (DRAFT_NKV * DRAFT_HD) * DRAFT_DIM)?;
            let o_f16 = read_f16(&mut p, &mut f16_weights, DRAFT_DIM * (DRAFT_NQ * DRAFT_HD))?;
            let q_norm_f32 = read_f32(&mut p, &mut f32_params, DRAFT_HD)?;
            let k_norm_f32 = read_f32(&mut p, &mut f32_params, DRAFT_HD)?;
            let norm2_f32 = read_f32(&mut p, &mut f32_params, DRAFT_DIM)?;
            let gate_f16 = read_f16(&mut p, &mut f16_weights, DRAFT_FF * DRAFT_DIM)?;
            let up_f16 = read_f16(&mut p, &mut f16_weights, DRAFT_FF * DRAFT_DIM)?;
            let down_f16 = read_f16(&mut p, &mut f16_weights, DRAFT_DIM * DRAFT_FF)?;
            layers_vec.push(DraftLayerOffs {
                norm1_f32, q_f16, k_f16, v_f16, o_f16, q_norm_f32, k_norm_f32, norm2_f32, gate_f16, up_f16, down_f16,
            });
        }
        let out_norm_f32 = read_f32(&mut p, &mut f32_params, DRAFT_DIM)?;
        let out_proj_f16 = read_f16(&mut p, &mut f16_weights, DRAFT_TARGET_H * DRAFT_DIM)?;

        if p != body_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(".dorydraft trailing bytes ({} != {body_len})", p),
            ));
        }

        let offs = DraftWeightOffs {
            tap_proj_f16,
            tap_norm_f32,
            emb_proj_f16,
            mask_emb_f32,
            layers: [layers_vec[0], layers_vec[1]],
            out_norm_f32,
            out_proj_f16,
        };
        Ok(Self { f16_weights, f32_params, offs, sha256: actual_sha })
    }
}
