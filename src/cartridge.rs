#![allow(dead_code)]
//! Native Fast-Weight Cartridge (`.dorycart` v1) & GDP-Only LoRA (`.dorylora` v1)
//! binary formats with hardware-accelerated macOS CommonCrypto SHA-256 verification.
//!
//! `.dorycart` v1 (`DORYCT01`, little-endian, ZERO attention KV, ZERO conv state):
//!   [Header: 256 bytes]
//!     0..8     magic = "DORYCT01"
//!     8..12    version = 1 (u32)
//!     12..16   num_loops (u32: 1..4)
//!     16..20   n_slots (u32: 12 + 11*K -> 34 @ K=2, 56 @ K=4)
//!     20..24   n_vh (u32: 96)
//!     24..28   khd (u32: 64)
//!     28..32   vhd (u32: 32)
//!     32..36   dtype (u32: 30 = BF16)
//!     36..40   flags (u32: bit0 = has_lora)
//!     40..44   lora_rank (u32)
//!     44..48   lora_scale (f32)
//!     48..56   n_tokens_encoded (u64)
//!     56..88   config_sha256 ([u8; 32])
//!     88..120  tokenizer_sha256 ([u8; 32])
//!     120..152 lora_sha256 ([u8; 32], all zeros if base)
//!     152..184 quant_profile ([u8; 32], UTF-8 zero-padded)
//!     184..256 reserved (72 bytes zero)
//!   [Sorted Slot IDs: u32 * n_slots]
//!   [Payload: n_slots * n_vh * khd * vhd * u16 (BF16)]
//!   [SHA-256 Trailer: 32 bytes covering Header || SlotIDs || Payload]

use std::ffi::c_void;
use std::fs::{self, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Validate a safe HTTP mount identifier (`[A-Za-z0-9_-]{1,64}`) and resolve `<name>.<ext>`
/// inside `dir` without allowing path traversal or symlink escape.
fn resolve_safe_named_path(dir: &Path, name: &str, ext: &str) -> Result<PathBuf, String> {
    if name.is_empty() || name.len() > 64 {
        return Err("mount name must be 1..=64 chars ([A-Za-z0-9_-])".into());
    }
    if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
        return Err("mount name may contain only [A-Za-z0-9_-]".into());
    }
    fs::create_dir_all(dir).map_err(|e| format!("failed to prepare mount dir: {e}"))?;
    let canon_dir = fs::canonicalize(dir).map_err(|e| format!("invalid mount dir: {e}"))?;
    let candidate = canon_dir.join(format!("{name}.{ext}"));
    if let Ok(meta) = fs::symlink_metadata(&candidate) {
        if meta.file_type().is_symlink() {
            return Err("refusing to follow symlink mount path".into());
        }
    }
    Ok(candidate)
}

/// Validate a safe HTTP cartridge identifier (`[A-Za-z0-9_-]{1,64}`) and resolve inside `cart_dir`.
pub fn resolve_safe_cart_path(cart_dir: &Path, name: &str) -> Result<PathBuf, String> {
    resolve_safe_named_path(cart_dir, name, "dorycart")
}

/// Validate a safe HTTP session identifier (`[A-Za-z0-9_-]{1,64}`) and resolve inside `cart_dir`.
pub fn resolve_safe_session_path(cart_dir: &Path, name: &str) -> Result<PathBuf, String> {
    resolve_safe_named_path(cart_dir, name, "dorysession")
}

pub const CART_MAGIC: [u8; 8] = *b"DORYCT01";
pub const CART_VERSION: u32 = 1;
pub const CART_HEADER_BYTES: usize = 256;
pub const CART_TRAILER_BYTES: usize = 32;
pub const CART_DTYPE_BF16: u32 = 30;
pub const CART_FLAG_HAS_LORA: u32 = 1 << 0;

pub const LORA_MAGIC: [u8; 8] = *b"DORYLR01";
pub const LORA_VERSION: u32 = 1;
pub const LORA_HEADER_BYTES: usize = 64;

// ---- macOS CommonCrypto SHA-256 (zero external crates) ----

#[repr(C)]
struct CcSha256Ctx {
    count: [u32; 2],
    hash: [u32; 8],
    wbuf: [u32; 16],
}

extern "C" {
    fn CC_SHA256_Init(c: *mut CcSha256Ctx) -> i32;
    fn CC_SHA256_Update(c: *mut CcSha256Ctx, data: *const c_void, len: u32) -> i32;
    fn CC_SHA256_Final(md: *mut u8, c: *mut CcSha256Ctx) -> i32;
}

pub struct Sha256 {
    ctx: CcSha256Ctx,
}

impl Sha256 {
    pub fn new() -> Self {
        let mut ctx = CcSha256Ctx {
            count: [0; 2],
            hash: [0; 8],
            wbuf: [0; 16],
        };
        unsafe { CC_SHA256_Init(&mut ctx); }
        Self { ctx }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        const MAX_CHUNK: usize = 1 << 30;
        while !data.is_empty() {
            let n = data.len().min(MAX_CHUNK);
            unsafe { CC_SHA256_Update(&mut self.ctx, data.as_ptr() as *const c_void, n as u32); }
            data = &data[n..];
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let mut out = [0u8; 32];
        unsafe { CC_SHA256_Final(out.as_mut_ptr(), &mut self.ctx); }
        out
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn hex_digest(d: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in d {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

pub fn parse_hex32(hex: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    let b = hex.as_bytes();
    if b.len() < 64 {
        return out;
    }
    let val = |c: u8| -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => 0,
        }
    };
    for i in 0..32 {
        out[i] = (val(b[2 * i]) << 4) | val(b[2 * i + 1]);
    }
    out
}

/// Round-to-nearest-even FP32 -> BF16 (exact match to PyTorch `torch.bfloat16`!).
#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        // NaN -> quiet NaN
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

pub const CART_MAX_FILE_BYTES: u64 = 22_020_608; // max valid v1 file (K=4: 56 slots)
pub const LORA_MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct CartridgeMeta {
    pub num_loops: u32,
    pub n_vh: u32,
    pub khd: u32,
    pub vhd: u32,
    pub flags: u32,
    pub lora_rank: u32,
    pub lora_scale: f32,
    pub n_tokens_encoded: u64,
    pub config_sha256: [u8; 32],
    pub tokenizer_sha256: [u8; 32],
    pub lora_sha256: [u8; 32],
    pub quant_profile: String,
    /// Model weight layout & converter fingerprint (stored in header bytes 184..216; zeros = legacy v1)
    pub model_sha256: [u8; 32],
}

#[derive(Debug, Clone)]
pub struct DoryCartridge {
    pub meta: CartridgeMeta,
    pub slot_ids: Vec<u32>,
    /// BF16 recurrent states in row-major `[slot, n_vh, khd, vhd]`
    pub states_bf16: Vec<u16>,
    pub sha256: [u8; 32],
}

impl DoryCartridge {
    pub fn elems_per_slot(&self) -> usize {
        self.meta.n_vh as usize * self.meta.khd as usize * self.meta.vhd as usize
    }

    pub fn save(&self, path: &Path) -> std::io::Result<[u8; 32]> {
        let eps = self.elems_per_slot();
        assert_eq!(self.states_bf16.len(), self.slot_ids.len() * eps);

        let mut hdr = [0u8; CART_HEADER_BYTES];
        hdr[0..8].copy_from_slice(&CART_MAGIC);
        hdr[8..12].copy_from_slice(&CART_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&self.meta.num_loops.to_le_bytes());
        hdr[16..20].copy_from_slice(&(self.slot_ids.len() as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&self.meta.n_vh.to_le_bytes());
        hdr[24..28].copy_from_slice(&self.meta.khd.to_le_bytes());
        hdr[28..32].copy_from_slice(&self.meta.vhd.to_le_bytes());
        hdr[32..36].copy_from_slice(&CART_DTYPE_BF16.to_le_bytes());
        hdr[36..40].copy_from_slice(&self.meta.flags.to_le_bytes());
        hdr[40..44].copy_from_slice(&self.meta.lora_rank.to_le_bytes());
        hdr[44..48].copy_from_slice(&self.meta.lora_scale.to_le_bytes());
        hdr[48..56].copy_from_slice(&self.meta.n_tokens_encoded.to_le_bytes());
        hdr[56..88].copy_from_slice(&self.meta.config_sha256);
        hdr[88..120].copy_from_slice(&self.meta.tokenizer_sha256);
        hdr[120..152].copy_from_slice(&self.meta.lora_sha256);
        let qp = self.meta.quant_profile.as_bytes();
        let qn = qp.len().min(32);
        hdr[152..152 + qn].copy_from_slice(&qp[..qn]);
        hdr[184..216].copy_from_slice(&self.meta.model_sha256);

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid target path"))?;
        let tmp = path.with_file_name(format!(".{file_name}.{pid}.{seq}.tmp"));
        let f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(libc::O_NOFOLLOW)
            .mode(0o600)
            .open(&tmp)?;
        let mut w = BufWriter::new(f);
        let mut hasher = Sha256::new();

        w.write_all(&hdr)?;
        hasher.update(&hdr);

        for &sid in &self.slot_ids {
            let b = sid.to_le_bytes();
            w.write_all(&b)?;
            hasher.update(&b);
        }

        let state_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                self.states_bf16.as_ptr() as *const u8,
                self.states_bf16.len() * 2,
            )
        };
        w.write_all(state_bytes)?;
        hasher.update(state_bytes);

        let digest = hasher.finalize();
        w.write_all(&digest)?;
        w.flush()?;
        drop(w);
        fs::rename(&tmp, path)?;
        Ok(digest)
    }

    pub fn load(path: &Path) -> std::io::Result<Self> {
        let f = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)?;
        Self::load_from_file(f)
    }

    pub fn load_from_file(f: fs::File) -> std::io::Result<Self> {
        let md = f.metadata()?;
        if !md.is_file() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "cartridge path is not a regular file"));
        }
        if md.len() > CART_MAX_FILE_BYTES {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "cartridge file exceeds maximum v1 size"));
        }
        let mut r = BufReader::new(f).take(CART_MAX_FILE_BYTES + 1);
        let mut all = Vec::with_capacity(md.len() as usize);
        r.read_to_end(&mut all)?;
        if (all.len() as u64) > CART_MAX_FILE_BYTES {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "cartridge file exceeds maximum v1 size"));
        }
        if all.len() < CART_HEADER_BYTES + CART_TRAILER_BYTES {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "cartridge file too short"));
        }
        let body_len = all.len() - CART_TRAILER_BYTES;
        let expected_sha = &all[body_len..];
        let actual_sha = sha256_bytes(&all[..body_len]);
        if actual_sha.as_slice() != expected_sha {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "cartridge SHA-256 mismatch"));
        }

        let hdr = &all[..CART_HEADER_BYTES];
        if &hdr[0..8] != &CART_MAGIC {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad cartridge magic"));
        }
        let u32_at = |o: usize| u32::from_le_bytes(hdr[o..o + 4].try_into().unwrap());
        let f32_at = |o: usize| f32::from_le_bytes(hdr[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(hdr[o..o + 8].try_into().unwrap());

        let version = u32_at(8);
        if version != CART_VERSION {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("unsupported cartridge version {version}")));
        }
        let num_loops = u32_at(12);
        if !(1..=4).contains(&num_loops) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("invalid num_loops {num_loops}")));
        }
        let n_slots = u32_at(16) as usize;
        let expected_slots = 12 + 11 * (num_loops as usize);
        if n_slots != expected_slots {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("slot count {n_slots} != {expected_slots} for K={num_loops}")));
        }
        let n_vh = u32_at(20);
        let khd = u32_at(24);
        let vhd = u32_at(28);
        if (n_vh, khd, vhd) != (96, 64, 32) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("unexpected GDP dims ({n_vh},{khd},{vhd})")));
        }
        let dtype = u32_at(32);
        if dtype != CART_DTYPE_BF16 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("unsupported cartridge dtype {dtype}")));
        }
        let flags = u32_at(36);
        if (flags & !CART_FLAG_HAS_LORA) != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("unknown cartridge flags 0x{flags:x}")));
        }
        let lora_rank = u32_at(40);
        let lora_scale = f32_at(44);
        if !lora_scale.is_finite() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "non-finite lora_scale"));
        }
        let n_tokens_encoded = u64_at(48);

        let mut config_sha256 = [0u8; 32];
        config_sha256.copy_from_slice(&hdr[56..88]);
        let mut tokenizer_sha256 = [0u8; 32];
        tokenizer_sha256.copy_from_slice(&hdr[88..120]);
        let mut lora_sha256 = [0u8; 32];
        lora_sha256.copy_from_slice(&hdr[120..152]);
        let qp_raw = &hdr[152..184];
        let qp_end = qp_raw.iter().position(|&b| b == 0).unwrap_or(32);
        let quant_profile = String::from_utf8_lossy(&qp_raw[..qp_end]).into_owned();
        let mut model_sha256 = [0u8; 32];
        model_sha256.copy_from_slice(&hdr[184..216]);

        let slots_bytes = n_slots.checked_mul(4).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "slot overflow"))?;
        let states_off = CART_HEADER_BYTES.checked_add(slots_bytes).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "offset overflow"))?;
        let elems = n_slots
            .checked_mul(n_vh as usize)
            .and_then(|v| v.checked_mul(khd as usize))
            .and_then(|v| v.checked_mul(vhd as usize))
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "elems overflow"))?;
        let state_bytes = elems.checked_mul(2).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "bytes overflow"))?;
        if states_off.checked_add(state_bytes) != Some(body_len) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "cartridge payload length mismatch"));
        }

        let mut slot_ids = Vec::with_capacity(n_slots);
        for i in 0..n_slots {
            let o = CART_HEADER_BYTES + i * 4;
            let sid = u32::from_le_bytes(all[o..o + 4].try_into().unwrap());
            if let Some(&prev) = slot_ids.last() {
                if sid <= prev {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "cartridge slot_ids must be strictly sorted"));
                }
            }
            slot_ids.push(sid);
        }
        let mut states_bf16 = vec![0u16; elems];
        unsafe {
            std::ptr::copy_nonoverlapping(
                all.as_ptr().add(states_off),
                states_bf16.as_mut_ptr() as *mut u8,
                elems * 2,
            );
        }

        Ok(DoryCartridge {
            meta: CartridgeMeta {
                num_loops,
                n_vh,
                khd,
                vhd,
                flags,
                lora_rank,
                lora_scale,
                n_tokens_encoded,
                config_sha256,
                tokenizer_sha256,
                lora_sha256,
                quant_profile,
                model_sha256,
            },
            slot_ids,
            states_bf16,
            sha256: actual_sha,
        })
    }
}

// ---- .dorylora v1 (FP32 GDP-only LoRA on q/k/v/b_proj) ----

#[derive(Debug, Clone)]
pub struct LoraEntry {
    pub layer_idx: u32,
    /// 0=q_proj, 1=k_proj, 2=v_proj, 3=b_proj
    pub proj_id: u32,
    pub in_dim: u32,
    pub out_dim: u32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct DoryLora {
    pub rank: u32,
    pub alpha: f32,
    pub scale: f32,
    pub entries: Vec<LoraEntry>,
    pub sha256: [u8; 32],
}

impl DoryLora {
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let f = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)?;
        Self::load_from_file(f)
    }

    pub fn load_from_file(f: fs::File) -> std::io::Result<Self> {
        let md = f.metadata()?;
        if !md.is_file() || md.len() > LORA_MAX_FILE_BYTES {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid or oversized lora file"));
        }
        let mut all = Vec::with_capacity(md.len() as usize);
        BufReader::new(f).take(LORA_MAX_FILE_BYTES + 1).read_to_end(&mut all)?;
        if (all.len() as u64) > LORA_MAX_FILE_BYTES {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "oversized lora file"));
        }
        if all.len() < LORA_HEADER_BYTES + 32 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "lora file too short"));
        }
        let body_len = all.len() - 32;
        let actual_sha = sha256_bytes(&all[..body_len]);
        if actual_sha.as_slice() != &all[body_len..] {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "lora SHA-256 mismatch"));
        }
        if &all[0..8] != &LORA_MAGIC {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad lora magic"));
        }
        let ver = u32::from_le_bytes(all[8..12].try_into().unwrap());
        if ver != LORA_VERSION {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("unsupported lora version {ver}")));
        }
        let rank = u32::from_le_bytes(all[12..16].try_into().unwrap());
        if !(1..=32).contains(&rank) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("unsupported lora rank {rank} (expected 1..=32)")));
        }
        let alpha = f32::from_le_bytes(all[16..20].try_into().unwrap());
        if !alpha.is_finite() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "non-finite lora alpha"));
        }
        let n_entries = u32::from_le_bytes(all[20..24].try_into().unwrap()) as usize;
        if n_entries == 0 || n_entries > 256 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("unexpected lora entry count {n_entries}")));
        }
        let scale = alpha / (rank as f32);

        let mut p = LORA_HEADER_BYTES;
        let mut entries = Vec::with_capacity(n_entries);
        let mut seen = std::collections::HashSet::with_capacity(n_entries);
        for _ in 0..n_entries {
            let hdr_end = p.checked_add(16).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "lora offset overflow"))?;
            if hdr_end > body_len {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "truncated lora entry header"));
            }
            let layer_idx = u32::from_le_bytes(all[p..p + 4].try_into().unwrap());
            let proj_id = u32::from_le_bytes(all[p + 4..p + 8].try_into().unwrap());
            let in_dim = u32::from_le_bytes(all[p + 8..p + 12].try_into().unwrap());
            let out_dim = u32::from_le_bytes(all[p + 12..p + 16].try_into().unwrap());
            p = hdr_end;

            let expected_out = match proj_id {
                0 => 512u32,  // q_proj
                1 => 1536u32, // k_proj
                2 => 9216u32, // v_proj
                3 => 288u32,  // b_proj
                _ => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("invalid lora proj_id {proj_id}"))),
            };
            if layer_idx >= 52 || in_dim != 3072 || out_dim != expected_out {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("invalid lora dims for layer {layer_idx} proj {proj_id}: ({in_dim},{out_dim})"),
                ));
            }
            if !seen.insert((layer_idx, proj_id)) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("duplicate lora entry for layer {layer_idx} proj {proj_id}"),
                ));
            }
            let a_len = (rank as usize).checked_mul(in_dim as usize).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "a_len overflow"))?;
            let b_len = (out_dim as usize).checked_mul(rank as usize).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "b_len overflow"))?;
            let a_bytes = a_len.checked_mul(4).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "a_bytes overflow"))?;
            let b_bytes = b_len.checked_mul(4).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "b_bytes overflow"))?;
            let a_end = p.checked_add(a_bytes).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "a_end overflow"))?;
            let b_end = a_end.checked_add(b_bytes).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "b_end overflow"))?;
            if b_end > body_len {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "truncated lora tensor payload"));
            }
            let mut a = vec![0f32; a_len];
            let mut b = vec![0f32; b_len];
            for (i, ch) in all[p..a_end].chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes(ch.try_into().unwrap());
                if !v.is_finite() {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "non-finite lora A weight"));
                }
                a[i] = v;
            }
            for (i, ch) in all[a_end..b_end].chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes(ch.try_into().unwrap());
                if !v.is_finite() {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "non-finite lora B weight"));
                }
                b[i] = v;
            }
            p = b_end;
            entries.push(LoraEntry { layer_idx, proj_id, in_dim, out_dim, a, b });
        }
        if p != body_len {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "lora payload trailing bytes"));
        }
        Ok(DoryLora { rank, alpha, scale, entries, sha256: actual_sha })
    }
}

// ============================================================================
// `.dorysession` v1 (`DORYSN01`): Bit-Exact NoPE KV + FP32 GDP Prefill Mounts
// Strictly separate from `.dorycart` v1 (`DORYCT01`, which stays 0-KV 12.75 MiB)!
//   - Saves full FP32 GDP recurrent states (25.50 MiB @ K=2)
//   - Saves full FP32 GDP conv history (4.38 MiB @ K=2)
//   - Saves active FP16 NoPE KV cache (36 KiB/tok @ K=2; 576 MiB @ 16K tokens)
//   - Trailer: 32-byte CommonCrypto SHA-256
// ============================================================================

pub const SESS_MAGIC: [u8; 8] = *b"DORYSN01";
pub const SESS_VERSION: u32 = 1;
pub const SESS_HEADER_BYTES: usize = 256;
pub const SESS_TRAILER_BYTES: usize = 32;
pub const SESS_MAX_FILE_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB (>200K tokens)

pub fn estimate_session_file_bytes(num_loops: usize, pos: usize) -> Option<u64> {
    if !(1..=4).contains(&num_loops) {
        return None;
    }
    let n_gdp = 12u64.checked_add(11u64.checked_mul(num_loops as u64)?)?;
    let n_attn = 3u64.checked_add(3u64.checked_mul(num_loops as u64)?)?;
    let ssm_bytes = n_gdp.checked_mul(96 * 32 * 64 * 4)?;
    let conv_bytes = n_gdp.checked_mul(3 * 11264 * 4)?;
    let kv_bytes = n_attn
        .checked_mul(2)?
        .checked_mul(pos as u64)?
        .checked_mul(1024 * 2)?;
    (SESS_HEADER_BYTES as u64)
        .checked_add(n_gdp.checked_mul(4)?)?
        .checked_add(n_attn.checked_mul(4)?)?
        .checked_add(ssm_bytes)?
        .checked_add(conv_bytes)?
        .checked_add(kv_bytes)?
        .checked_add(SESS_TRAILER_BYTES as u64)
}

#[derive(Debug, Clone)]
pub struct SessionMeta {
    pub num_loops: u32,
    pub pos: u32,
    pub flags: u32,
    pub lora_rank: u32,
    pub lora_scale: f32,
    pub n_tokens_encoded: u64,
    pub config_sha256: [u8; 32],
    pub tokenizer_sha256: [u8; 32],
    pub lora_sha256: [u8; 32],
    pub quant_profile: String,
    pub model_sha256: [u8; 32],
}

#[derive(Debug, Clone)]
pub struct DorySession {
    pub meta: SessionMeta,
    pub gdp_slot_ids: Vec<u32>,
    pub attn_slot_ids: Vec<u32>,
    /// FP32 GDP recurrent states in GPU native `[slot, 96, 32, 64]` layout (bit-exact!)
    pub gdp_ssm: Vec<f32>,
    /// FP32 GDP conv histories `[slot, 3, 11264]` (bit-exact!)
    pub gdp_conv: Vec<f32>,
    /// FP16 NoPE KV payload: for each attn slot, `K[pos * 1024]` followed by `V[pos * 1024]` as raw u16 bits
    pub kv_f16: Vec<u16>,
    pub sha256: [u8; 32],
}

impl DorySession {
    pub fn save(&self, path: &Path) -> std::io::Result<[u8; 32]> {
        if !(1..=4).contains(&self.meta.num_loops) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid session num_loops"));
        }
        let exp_gdp = 12usize + 11 * (self.meta.num_loops as usize);
        let exp_attn = 3usize + 3 * (self.meta.num_loops as usize);
        if self.gdp_slot_ids.len() != exp_gdp || self.attn_slot_ids.len() != exp_attn {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "session slot count mismatch"));
        }
        let pos = self.meta.pos as usize;
        let ssm_elems = exp_gdp.checked_mul(96 * 32 * 64).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "ssm overflow"))?;
        let conv_elems = exp_gdp.checked_mul(3 * 11264).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "conv overflow"))?;
        let kv_elems = exp_attn.checked_mul(2).and_then(|v| v.checked_mul(pos)).and_then(|v| v.checked_mul(1024))
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "kv overflow"))?;
        if self.gdp_ssm.len() != ssm_elems || self.gdp_conv.len() != conv_elems || self.kv_f16.len() != kv_elems {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "session payload length mismatch"));
        }
        let total_bytes = estimate_session_file_bytes(self.meta.num_loops as usize, pos)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "session size overflow"))?;
        if total_bytes > SESS_MAX_FILE_BYTES {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "session exceeds 8 GiB limit"));
        }
        if !self.meta.lora_scale.is_finite()
            || self.gdp_ssm.iter().any(|v| !v.is_finite())
            || self.gdp_conv.iter().any(|v| !v.is_finite())
            || self.kv_f16.iter().any(|&h| (h & 0x7C00) == 0x7C00)
        {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "refusing to save session with non-finite FP32/FP16 values"));
        }

        let mut hdr = [0u8; SESS_HEADER_BYTES];
        hdr[0..8].copy_from_slice(&SESS_MAGIC);
        hdr[8..12].copy_from_slice(&SESS_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&self.meta.num_loops.to_le_bytes());
        hdr[16..20].copy_from_slice(&(self.gdp_slot_ids.len() as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&(self.attn_slot_ids.len() as u32).to_le_bytes());
        hdr[24..28].copy_from_slice(&self.meta.pos.to_le_bytes());
        hdr[28..32].copy_from_slice(&self.meta.flags.to_le_bytes());
        hdr[32..36].copy_from_slice(&self.meta.lora_rank.to_le_bytes());
        hdr[36..40].copy_from_slice(&self.meta.lora_scale.to_le_bytes());
        hdr[40..48].copy_from_slice(&self.meta.n_tokens_encoded.to_le_bytes());
        hdr[48..80].copy_from_slice(&self.meta.config_sha256);
        hdr[80..112].copy_from_slice(&self.meta.tokenizer_sha256);
        hdr[112..144].copy_from_slice(&self.meta.lora_sha256);
        let qp = self.meta.quant_profile.as_bytes();
        let qn = qp.len().min(32);
        hdr[144..144 + qn].copy_from_slice(&qp[..qn]);
        hdr[176..208].copy_from_slice(&self.meta.model_sha256);

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid session path"))?;
        let tmp = path.with_file_name(format!(".{file_name}.{pid}.{seq}.tmp"));
        let f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(libc::O_NOFOLLOW)
            .mode(0o600)
            .open(&tmp)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
        let mut hasher = Sha256::new();

        let write_and_hash = |w: &mut BufWriter<fs::File>, h: &mut Sha256, bytes: &[u8]| -> std::io::Result<()> {
            w.write_all(bytes)?;
            h.update(bytes);
            Ok(())
        };

        write_and_hash(&mut w, &mut hasher, &hdr)?;
        for &sid in &self.gdp_slot_ids {
            write_and_hash(&mut w, &mut hasher, &sid.to_le_bytes())?;
        }
        for &sid in &self.attn_slot_ids {
            write_and_hash(&mut w, &mut hasher, &sid.to_le_bytes())?;
        }
        let ssm_b: &[u8] = unsafe { std::slice::from_raw_parts(self.gdp_ssm.as_ptr() as *const u8, self.gdp_ssm.len() * 4) };
        let conv_b: &[u8] = unsafe { std::slice::from_raw_parts(self.gdp_conv.as_ptr() as *const u8, self.gdp_conv.len() * 4) };
        let kv_b: &[u8] = unsafe { std::slice::from_raw_parts(self.kv_f16.as_ptr() as *const u8, self.kv_f16.len() * 2) };
        write_and_hash(&mut w, &mut hasher, ssm_b)?;
        write_and_hash(&mut w, &mut hasher, conv_b)?;
        write_and_hash(&mut w, &mut hasher, kv_b)?;

        let digest = hasher.finalize();
        w.write_all(&digest)?;
        w.flush()?;
        drop(w);
        fs::rename(&tmp, path)?;
        Ok(digest)
    }

    pub fn load(path: &Path) -> std::io::Result<Self> {
        let f = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)?;
        Self::load_from_file(f)
    }

    pub fn load_from_file(f: fs::File) -> std::io::Result<Self> {
        let md = f.metadata()?;
        if !md.is_file() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "session path is not a regular file"));
        }
        let file_len = md.len();
        if file_len < (SESS_HEADER_BYTES + SESS_TRAILER_BYTES) as u64 || file_len > SESS_MAX_FILE_BYTES {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid session file size"));
        }
        let mut r = BufReader::with_capacity(4 * 1024 * 1024, f);
        let mut hdr = [0u8; SESS_HEADER_BYTES];
        r.read_exact(&mut hdr)?;
        if &hdr[0..8] != &SESS_MAGIC {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad .dorysession magic"));
        }
        let u32_at = |o: usize| u32::from_le_bytes(hdr[o..o + 4].try_into().unwrap());
        let f32_at = |o: usize| f32::from_le_bytes(hdr[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(hdr[o..o + 8].try_into().unwrap());

        let version = u32_at(8);
        if version != SESS_VERSION {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("unsupported session version {version}")));
        }
        let num_loops = u32_at(12);
        if !(1..=4).contains(&num_loops) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("invalid num_loops {num_loops}")));
        }
        let n_gdp = u32_at(16) as usize;
        let n_attn = u32_at(20) as usize;
        let exp_gdp = 12usize + 11 * (num_loops as usize);
        let exp_attn = 3usize + 3 * (num_loops as usize);
        if n_gdp != exp_gdp || n_attn != exp_attn {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("session slot counts ({n_gdp},{n_attn}) != expected ({exp_gdp},{exp_attn}) for K={num_loops}"),
            ));
        }
        let pos = u32_at(24);
        let flags = u32_at(28);
        if (flags & !CART_FLAG_HAS_LORA) != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unknown session flags"));
        }
        let lora_rank = u32_at(32);
        let lora_scale = f32_at(36);
        if !lora_scale.is_finite() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "non-finite session lora_scale"));
        }
        let n_tokens_encoded = u64_at(40);

        let mut config_sha256 = [0u8; 32];
        config_sha256.copy_from_slice(&hdr[48..80]);
        let mut tokenizer_sha256 = [0u8; 32];
        tokenizer_sha256.copy_from_slice(&hdr[80..112]);
        let mut lora_sha256 = [0u8; 32];
        lora_sha256.copy_from_slice(&hdr[112..144]);
        let qp_raw = &hdr[144..176];
        let qp_end = qp_raw.iter().position(|&b| b == 0).unwrap_or(32);
        let quant_profile = String::from_utf8_lossy(&qp_raw[..qp_end]).into_owned();
        let mut model_sha256 = [0u8; 32];
        model_sha256.copy_from_slice(&hdr[176..208]);

        let ssm_elems = n_gdp.checked_mul(96 * 32 * 64)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "ssm_elems overflow"))?;
        let conv_elems = n_gdp.checked_mul(3 * 11264)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "conv_elems overflow"))?;
        let kv_elems = n_attn
            .checked_mul(2)
            .and_then(|v| v.checked_mul(pos as usize))
            .and_then(|v| v.checked_mul(1024))
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "kv_elems overflow"))?;
        let expected_len = estimate_session_file_bytes(num_loops as usize, pos as usize)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "session expected_len overflow"))?;
        if expected_len > SESS_MAX_FILE_BYTES || file_len != expected_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("session size {file_len} != expected {expected_len}"),
            ));
        }

        let mut hasher = Sha256::new();
        hasher.update(&hdr);

        let mut gdp_slot_ids = vec![0u32; n_gdp];
        let mut attn_slot_ids = vec![0u32; n_attn];
        let mut tmp4 = [0u8; 4];
        for s in &mut gdp_slot_ids {
            r.read_exact(&mut tmp4)?;
            hasher.update(&tmp4);
            *s = u32::from_le_bytes(tmp4);
        }
        for s in &mut attn_slot_ids {
            r.read_exact(&mut tmp4)?;
            hasher.update(&tmp4);
            *s = u32::from_le_bytes(tmp4);
        }

        let mut gdp_ssm = Vec::new();
        gdp_ssm.try_reserve_exact(ssm_elems).map_err(|_| std::io::Error::new(std::io::ErrorKind::OutOfMemory, "OOM allocating gdp_ssm"))?;
        gdp_ssm.resize(ssm_elems, 0.0f32);
        let mut gdp_conv = Vec::new();
        gdp_conv.try_reserve_exact(conv_elems).map_err(|_| std::io::Error::new(std::io::ErrorKind::OutOfMemory, "OOM allocating gdp_conv"))?;
        gdp_conv.resize(conv_elems, 0.0f32);
        let mut kv_f16 = Vec::new();
        kv_f16.try_reserve_exact(kv_elems).map_err(|_| std::io::Error::new(std::io::ErrorKind::OutOfMemory, "OOM allocating kv_f16"))?;
        kv_f16.resize(kv_elems, 0u16);
        unsafe {
            let ssm_b = std::slice::from_raw_parts_mut(gdp_ssm.as_mut_ptr() as *mut u8, ssm_elems * 4);
            r.read_exact(ssm_b)?;
            hasher.update(ssm_b);
            let conv_b = std::slice::from_raw_parts_mut(gdp_conv.as_mut_ptr() as *mut u8, conv_elems * 4);
            r.read_exact(conv_b)?;
            hasher.update(conv_b);
            let kv_b = std::slice::from_raw_parts_mut(kv_f16.as_mut_ptr() as *mut u8, kv_elems * 2);
            r.read_exact(kv_b)?;
            hasher.update(kv_b);
        }

        let mut expected_sha = [0u8; 32];
        r.read_exact(&mut expected_sha)?;
        let actual_sha = hasher.finalize();
        if actual_sha != expected_sha {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "session SHA-256 mismatch"));
        }
        if gdp_ssm.iter().any(|v| !v.is_finite()) || gdp_conv.iter().any(|v| !v.is_finite()) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "non-finite FP32 value in session GDP/conv"));
        }
        if kv_f16.iter().any(|&h| (h & 0x7C00) == 0x7C00) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "non-finite FP16 value in session KV"));
        }

        Ok(Self {
            meta: SessionMeta {
                num_loops, pos, flags, lora_rank, lora_scale, n_tokens_encoded,
                config_sha256, tokenizer_sha256, lora_sha256, quant_profile, model_sha256,
            },
            gdp_slot_ids,
            attn_slot_ids,
            gdp_ssm,
            gdp_conv,
            kv_f16,
            sha256: actual_sha,
        })
    }
}
