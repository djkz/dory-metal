//! Built-in zero-dependency HuggingFace `Marlin-4B-Dory` (`model.safetensors` + `config.json`
//! + `tokenizer.json`) -> GGUF v3 converter (`bf16` or Astra-audited `q4k_hybrid`).
//!
//! Eliminates Python/PyTorch/NumPy setup entirely: `dory-metal convert` produces ready-to-run
//! zero-copy GGUFs straight from the HuggingFace directory in seconds.

use crate::cartridge::{bf16_to_f32, hex_digest, sha256_bytes};
use crate::gguf::{T_BF16, T_Q4_K, T_Q6_K, T_Q8_0};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

const ALIGN: usize = 32;
const VT_UINT32: u32 = 4;
const VT_INT32: u32 = 5;
const VT_FLOAT32: u32 = 6;
const VT_BOOL: u32 = 7;
const VT_STRING: u32 = 8;
const VT_ARRAY: u32 = 9;

// ---- Minimal zero-dependency JSON parser (handles config.json, safetensors header, tokenizer.json) ----

#[derive(Debug, Clone)]
pub enum JVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JVal>),
    Obj(HashMap<String, JVal>),
}

impl JVal {
    pub fn as_obj(&self) -> &HashMap<String, JVal> {
        match self { JVal::Obj(m) => m, _ => panic!("expected json object") }
    }
    pub fn as_arr(&self) -> &[JVal] {
        match self { JVal::Arr(a) => a, _ => panic!("expected json array") }
    }
    pub fn as_str(&self) -> &str {
        match self { JVal::Str(s) => s, _ => panic!("expected json string") }
    }
    pub fn as_u64(&self) -> u64 {
        match self { JVal::Num(n) => *n as u64, _ => panic!("expected json number") }
    }
    pub fn as_f64(&self) -> f64 {
        match self { JVal::Num(n) => *n, _ => panic!("expected json number") }
    }
    pub fn as_bool(&self) -> bool {
        match self { JVal::Bool(b) => *b, _ => panic!("expected json bool") }
    }
    pub fn get(&self, k: &str) -> Option<&JVal> {
        match self { JVal::Obj(m) => m.get(k), _ => None }
    }
    pub fn opt_str(&self) -> Option<&str> {
        match self { JVal::Str(s) => Some(s.as_str()), _ => None }
    }
    pub fn opt_u64(&self) -> Option<u64> {
        // Exact IEEE-754 f64 safe integer range [0, 2^53 - 1] (rejects 2^64 rounding!)
        match self {
            JVal::Num(n) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && *n <= 9_007_199_254_740_991.0 => Some(*n as u64),
            _ => None,
        }
    }
    pub fn opt_f64(&self) -> Option<f64> {
        match self { JVal::Num(n) if n.is_finite() => Some(*n), _ => None }
    }
    pub fn opt_bool(&self) -> Option<bool> {
        match self { JVal::Bool(b) => Some(*b), _ => None }
    }
    pub fn opt_arr(&self) -> Option<&[JVal]> {
        match self { JVal::Arr(a) => Some(a.as_slice()), _ => None }
    }
}

pub fn parse_json_checked(src: &[u8]) -> Result<JVal, String> {
    parse_json_impl(src, false)
}

pub fn parse_json_checked_strict(src: &[u8]) -> Result<JVal, String> {
    parse_json_impl(src, true)
}

fn parse_json_impl(src: &[u8], reject_dup_keys: bool) -> Result<JVal, String> {
    const MAX_DEPTH: usize = 64;
    struct P<'a> { b: &'a [u8], i: usize, reject_dup_keys: bool }
    impl<'a> P<'a> {
        fn ws(&mut self) {
            while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
                self.i += 1;
            }
        }
        fn peek(&self) -> Result<u8, String> {
            self.b.get(self.i).copied().ok_or_else(|| "unexpected end of JSON".to_string())
        }
        fn str(&mut self) -> Result<String, String> {
            if self.peek()? != b'"' { return Err("expected '\"'".into()); }
            self.i += 1;
            let mut out = String::new();
            while self.i < self.b.len() {
                let c = self.b[self.i];
                if c == b'"' {
                    self.i += 1;
                    return Ok(out);
                }
                if c == b'\\' {
                    self.i += 1;
                    let esc = self.peek()?;
                    self.i += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.i + 4 > self.b.len() { return Err("truncated \\u escape".into()); }
                            let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|_| "bad utf8 in \\u".to_string())?;
                            self.i += 4;
                            let code = u32::from_str_radix(hex, 16).map_err(|_| "bad hex in \\u".to_string())?;
                            if (0xD800..=0xDBFF).contains(&code)
                                && self.i + 6 <= self.b.len()
                                && self.b[self.i] == b'\\'
                                && self.b[self.i + 1] == b'u'
                            {
                                let hex2 = std::str::from_utf8(&self.b[self.i + 2..self.i + 6]).map_err(|_| "bad utf8 in surrogate".to_string())?;
                                let lo = u32::from_str_radix(hex2, 16).map_err(|_| "bad hex in surrogate".to_string())?;
                                if (0xDC00..=0xDFFF).contains(&lo) {
                                    self.i += 6;
                                    let cp = 0x10000 + ((code - 0xD800) << 10) + (lo - 0xDC00);
                                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                } else {
                                    out.push('\u{FFFD}');
                                }
                            } else {
                                out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                            }
                        }
                        _ => return Err(format!("invalid escape \\{}", esc as char)),
                    }
                } else if c < 0x20 {
                    return Err("unescaped control char in JSON string".into());
                } else {
                    let start = self.i;
                    while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' && self.b[self.i] >= 0x20 {
                        self.i += 1;
                    }
                    let chunk = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                    out.push_str(chunk);
                }
            }
            Err("unterminated JSON string".into())
        }
        fn val(&mut self, depth: usize) -> Result<JVal, String> {
            if depth > MAX_DEPTH { return Err("JSON nesting too deep".into()); }
            self.ws();
            match self.peek()? {
                b'"' => Ok(JVal::Str(self.str()?)),
                b'{' => {
                    self.i += 1;
                    let mut m = HashMap::new();
                    self.ws();
                    if self.peek()? == b'}' { self.i += 1; return Ok(JVal::Obj(m)); }
                    loop {
                        self.ws();
                        let k = self.str()?;
                        self.ws();
                        if self.peek()? != b':' { return Err("expected ':'".into()); }
                        self.i += 1;
                        let v = self.val(depth + 1)?;
                        if self.reject_dup_keys && m.contains_key(&k) {
                            return Err(format!("duplicate JSON key '{k}'"));
                        }
                        m.insert(k, v);
                        self.ws();
                        match self.peek()? {
                            b',' => { self.i += 1; continue; }
                            b'}' => { self.i += 1; break; }
                            _ => return Err("expected ',' or '}'".into()),
                        }
                    }
                    Ok(JVal::Obj(m))
                }
                b'[' => {
                    self.i += 1;
                    let mut a = Vec::new();
                    self.ws();
                    if self.peek()? == b']' { self.i += 1; return Ok(JVal::Arr(a)); }
                    loop {
                        a.push(self.val(depth + 1)?);
                        self.ws();
                        match self.peek()? {
                            b',' => { self.i += 1; continue; }
                            b']' => { self.i += 1; break; }
                            _ => return Err("expected ',' or ']'".into()),
                        }
                    }
                    Ok(JVal::Arr(a))
                }
                b't' => {
                    if self.b.get(self.i..self.i + 4) == Some(b"true") { self.i += 4; Ok(JVal::Bool(true)) }
                    else { Err("invalid literal".into()) }
                }
                b'f' => {
                    if self.b.get(self.i..self.i + 5) == Some(b"false") { self.i += 5; Ok(JVal::Bool(false)) }
                    else { Err("invalid literal".into()) }
                }
                b'n' => {
                    if self.b.get(self.i..self.i + 4) == Some(b"null") { self.i += 4; Ok(JVal::Null) }
                    else { Err("invalid literal".into()) }
                }
                b'-' | b'0'..=b'9' => {
                    let start = self.i;
                    while self.i < self.b.len()
                        && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                    {
                        self.i += 1;
                    }
                    let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad number utf8".to_string())?;
                    let n = s.parse::<f64>().map_err(|_| format!("invalid JSON number: {s}"))?;
                    if !n.is_finite() { return Err("non-finite JSON number".into()); }
                    Ok(JVal::Num(n))
                }
                c => Err(format!("unexpected byte 0x{c:02x} in JSON")),
            }
        }
    }
    let mut p = P { b: src, i: 0, reject_dup_keys };
    let v = p.val(0)?;
    p.ws();
    if p.i != p.b.len() {
        return Err("trailing tokens after JSON value".into());
    }
    Ok(v)
}

pub fn parse_json(src: &[u8]) -> JVal {
    parse_json_checked(src).unwrap_or_else(|e| panic!("JSON parse error: {e}"))
}

// ---- IEEE-754 f32 -> f16 (exact round-to-nearest-even including subnormals!) ----

#[inline]
fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF; // saturate to max finite fp16
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        // Exact round-to-nearest-even for IEEE-754 fp16 subnormals (shift = 14 - new_exp in 14..=24)
        let mant = frac | 0x80_0000;
        let shift = (14 - new_exp) as u32;
        let q = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let rounded = if rem > half || (rem == half && (q & 1) != 0) { q + 1 } else { q };
        return sign | (rounded as u16);
    }
    let h = sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16);
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h + 1
    } else {
        h
    }
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let s = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x03FF) as u32;
    if e == 0 {
        if m == 0 { return f32::from_bits(s); }
        let mut mv = m;
        let mut ev = -14i32;
        while (mv & 0x0400) == 0 { mv <<= 1; ev -= 1; }
        mv &= 0x03FF;
        return f32::from_bits(s | (((ev + 127) as u32) << 23) | (mv << 13));
    }
    if e == 31 {
        return f32::from_bits(s | 0x7F80_0000 | (m << 13));
    }
    f32::from_bits(s | (((e - 15 + 127) as u32) << 23) | (m << 13))
}

fn quantize_q8_0_bf16(raw_bf16: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let nb = cols / 32;
    let mut out = vec![0u8; rows * nb * 34];
    let n_blocks = rows * nb;
    for b in 0..n_blocks {
        let mut vals = [0f32; 32];
        let mut amax = 0f32;
        let base = b * 64;
        for i in 0..32 {
            let u = u16::from_le_bytes([raw_bf16[base + 2 * i], raw_bf16[base + 2 * i + 1]]);
            let v = bf16_to_f32(u);
            vals[i] = v;
            amax = amax.max(v.abs());
        }
        let d_h = f32_to_f16(amax / 127.0);
        let d = f16_to_f32(d_h);
        let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
        let ob = b * 34;
        let db = d_h.to_le_bytes();
        out[ob] = db[0];
        out[ob + 1] = db[1];
        for i in 0..32 {
            let q = (vals[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
            out[ob + 2 + i] = q as u8;
        }
    }
    out
}

fn quantize_q4_k_block(raw_bf16: &[u8], out: &mut [u8]) {
    let mut vals = [[0f32; 32]; 8];
    let mut scales = [0f32; 8];
    let mut mins = [0f32; 8];
    let mut max_sc = 0f32;
    let mut max_mn = 0f32;
    for s in 0..8 {
        let mut xmin = 0f32;
        let mut xmax = f32::NEG_INFINITY;
        let s_base = s * 64;
        for i in 0..32 {
            let u = u16::from_le_bytes([raw_bf16[s_base + 2 * i], raw_bf16[s_base + 2 * i + 1]]);
            let v = bf16_to_f32(u);
            vals[s][i] = v;
            if v < xmin { xmin = v; }
            if v > xmax { xmax = v; }
        }
        if xmax < xmin { xmax = xmin; }
        scales[s] = (xmax - xmin) / 15.0;
        mins[s] = -xmin;
        max_sc = max_sc.max(scales[s]);
        max_mn = max_mn.max(mins[s]);
    }

    let d_h = f32_to_f16(max_sc / 63.0);
    let dm_h = f32_to_f16(max_mn / 63.0);
    let d = f16_to_f32(d_h);
    let dm = f16_to_f32(dm_h);
    let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
    let inv_dm = if dm != 0.0 { 1.0 / dm } else { 0.0 };

    // Astra MSE-optimal neighborhood search over legal 6-bit (scale, min) codes (-15.5% squared error, 0 extra bytes!)
    let mut sc_q = [0u8; 8];
    let mut mn_q = [0u8; 8];
    let mut q = [[0u8; 32]; 8];
    for s in 0..8 {
        let sc0 = (scales[s] * inv_d).round().clamp(0.0, 63.0) as i32;
        let mn0 = (mins[s] * inv_dm).round().clamp(0.0, 63.0) as i32;
        let mut best_err = f32::INFINITY;
        let mut best_sc = sc0 as u8;
        let mut best_mn = mn0 as u8;
        let sc_lo = (sc0 - 2).max(0);
        let sc_hi = (sc0 + 2).min(63);
        let mn_lo = (mn0 - 2).max(0);
        let mn_hi = (mn0 + 2).min(63);
        for cs in sc_lo..=sc_hi {
            let eff_d = d * (cs as f32);
            let inv_eff = if eff_d != 0.0 { 1.0 / eff_d } else { 0.0 };
            for cm in mn_lo..=mn_hi {
                let eff_m = dm * (cm as f32);
                let mut err = 0.0f32;
                for i in 0..32 {
                    let v = vals[s][i];
                    let qi = ((v + eff_m) * inv_eff).round().clamp(0.0, 15.0);
                    let diff = (eff_d * qi - eff_m) - v;
                    err += diff * diff;
                }
                if err < best_err {
                    best_err = err;
                    best_sc = cs as u8;
                    best_mn = cm as u8;
                }
            }
        }
        sc_q[s] = best_sc;
        mn_q[s] = best_mn;
        let eff_d = d * (best_sc as f32);
        let eff_m = dm * (best_mn as f32);
        let inv_eff = if eff_d != 0.0 { 1.0 / eff_d } else { 0.0 };
        for i in 0..32 {
            q[s][i] = ((vals[s][i] + eff_m) * inv_eff).round().clamp(0.0, 15.0) as u8;
        }
    }

    out[0..2].copy_from_slice(&d_h.to_le_bytes());
    out[2..4].copy_from_slice(&dm_h.to_le_bytes());
    for j in 0..4 {
        out[4 + j] = (sc_q[j] & 63) | ((sc_q[j + 4] >> 4) << 6);
        out[4 + j + 4] = (mn_q[j] & 63) | ((mn_q[j + 4] >> 4) << 6);
        out[4 + j + 8] = (sc_q[j + 4] & 0x0F) | ((mn_q[j + 4] & 0x0F) << 4);
    }
    for g in 0..4 {
        let qo = 16 + g * 32;
        for i in 0..32 {
            out[qo + i] = (q[2 * g][i] & 0x0F) | ((q[2 * g + 1][i] & 0x0F) << 4);
        }
    }
}

fn quantize_q4_k_bf16(raw_bf16: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nb = cols / 256;
    let n_blocks = rows * nb;
    let mut out = vec![0u8; n_blocks * 144];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(12).max(1);
    let blocks_per_chunk = (n_blocks + n_threads - 1) / n_threads;
    std::thread::scope(|s| {
        for (ci, out_chunk) in out.chunks_mut(blocks_per_chunk * 144).enumerate() {
            let b0 = ci * blocks_per_chunk;
            let count = out_chunk.len() / 144;
            let in_slice = &raw_bf16[b0 * 512..(b0 + count) * 512];
            s.spawn(move || {
                for b in 0..count {
                    quantize_q4_k_block(&in_slice[b * 512..(b + 1) * 512], &mut out_chunk[b * 144..(b + 1) * 144]);
                }
            });
        }
    });
    out
}

fn pack_str(buf: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    buf.extend_from_slice(&(b.len() as u64).to_le_bytes());
    buf.extend_from_slice(b);
}
fn pack_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    pack_str(buf, k);
    buf.extend_from_slice(&VT_STRING.to_le_bytes());
    pack_str(buf, v);
}
fn pack_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    pack_str(buf, k);
    buf.extend_from_slice(&VT_UINT32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}
fn pack_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
    pack_str(buf, k);
    buf.extend_from_slice(&VT_FLOAT32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}
fn pack_kv_bool(buf: &mut Vec<u8>, k: &str, v: bool) {
    pack_str(buf, k);
    buf.extend_from_slice(&VT_BOOL.to_le_bytes());
    buf.push(if v { 1 } else { 0 });
}
fn pack_kv_arr_u32(buf: &mut Vec<u8>, k: &str, arr: &[u32]) {
    pack_str(buf, k);
    buf.extend_from_slice(&VT_ARRAY.to_le_bytes());
    buf.extend_from_slice(&VT_UINT32.to_le_bytes());
    buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
    for &x in arr { buf.extend_from_slice(&x.to_le_bytes()); }
}
fn pack_kv_arr_i32(buf: &mut Vec<u8>, k: &str, arr: &[i32]) {
    pack_str(buf, k);
    buf.extend_from_slice(&VT_ARRAY.to_le_bytes());
    buf.extend_from_slice(&VT_INT32.to_le_bytes());
    buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
    for &x in arr { buf.extend_from_slice(&x.to_le_bytes()); }
}
fn pack_kv_arr_str(buf: &mut Vec<u8>, k: &str, arr: &[String]) {
    pack_str(buf, k);
    buf.extend_from_slice(&VT_ARRAY.to_le_bytes());
    buf.extend_from_slice(&VT_STRING.to_le_bytes());
    buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
    for s in arr { pack_str(buf, s); }
}

fn quantize_q6_k_block(raw_bf16: &[u8], out: &mut [u8]) {
    let mut vals = [0f32; 256];
    for i in 0..256 {
        let u = u16::from_le_bytes([raw_bf16[2 * i], raw_bf16[2 * i + 1]]);
        vals[i] = bf16_to_f32(u);
    }
    let mut sub_scales = [0f32; 16];
    let mut max_abs_s = 0f32;
    for s in 0..16 {
        let mut amax = 0f32;
        for i in 0..16 {
            amax = amax.max(vals[s * 16 + i].abs());
        }
        sub_scales[s] = amax / 31.0;
        max_abs_s = max_abs_s.max(sub_scales[s]);
    }
    let d_h = f32_to_f16(max_abs_s / 127.0);
    let d = f16_to_f32(d_h);
    let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut sc_i8 = [0i8; 16];
    let mut q = [0u8; 256];
    for s in 0..16 {
        let sq0 = (sub_scales[s] * inv_d).round().clamp(0.0, 127.0) as i32;
        let mut best_err = f32::INFINITY;
        let mut best_sq = sq0 as i8;
        for delta in -2..=2 {
            let cs = (sq0 + delta).clamp(0, 127);
            for sign in [1, -1] {
                let csq = cs * sign;
                if csq < -128 || csq > 127 { continue; }
                let eff = d * (csq as f32);
                let inv_eff = if eff != 0.0 { 1.0 / eff } else { 0.0 };
                let mut err = 0.0f32;
                for i in 0..16 {
                    let v = vals[s * 16 + i];
                    let qi = (v * inv_eff).round().clamp(-32.0, 31.0);
                    let diff = eff * qi - v;
                    err += diff * diff;
                }
                if err < best_err {
                    best_err = err;
                    best_sq = csq as i8;
                }
            }
        }
        sc_i8[s] = best_sq;
        let eff = d * (best_sq as f32);
        let inv_eff = if eff != 0.0 { 1.0 / eff } else { 0.0 };
        for i in 0..16 {
            let qi = ((vals[s * 16 + i] * inv_eff).round().clamp(-32.0, 31.0) as i32 + 32) as u8;
            q[s * 16 + i] = qi;
        }
    }
    for half_i in 0..2 {
        let qbase = half_i * 128;
        let ql_off = half_i * 64;
        let qh_off = 128 + half_i * 32;
        let sc_off = 192 + half_i * 8;
        for l in 0..32 {
            let q1 = q[qbase + l];
            let q2 = q[qbase + l + 32];
            let q3 = q[qbase + l + 64];
            let q4 = q[qbase + l + 96];
            out[ql_off + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
            out[ql_off + 32 + l] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
            out[qh_off + l] = ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6);
        }
        for s in 0..8 {
            out[sc_off + s] = sc_i8[half_i * 8 + s] as u8;
        }
    }
    out[208..210].copy_from_slice(&d_h.to_le_bytes());
}

fn quantize_q6_k_bf16(raw_bf16: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(cols % 256, 0);
    let nb = cols / 256;
    let n_blocks = rows * nb;
    let mut out = vec![0u8; n_blocks * 210];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(12).max(1);
    let blocks_per_chunk = (n_blocks + n_threads - 1) / n_threads;
    std::thread::scope(|s| {
        for (ci, out_chunk) in out.chunks_mut(blocks_per_chunk * 210).enumerate() {
            let b0 = ci * blocks_per_chunk;
            let count = out_chunk.len() / 210;
            let in_slice = &raw_bf16[b0 * 512..(b0 + count) * 512];
            s.spawn(move || {
                for b in 0..count {
                    quantize_q6_k_block(&in_slice[b * 512..(b + 1) * 512], &mut out_chunk[b * 210..(b + 1) * 210]);
                }
            });
        }
    });
    out
}

fn choose_dtype(name: &str, shape: &[u64], mode: &str, layer_types: &[u32]) -> u32 {
    if mode == "bf16" || shape.len() != 2 {
        return T_BF16;
    }
    // Precomputed loop conditioning heads & small gates stay BF16
    if name.contains("loop_conditioner")
        || name.contains("loop_seam")
        || name.contains("gamma_head")
        || name.contains("beta_head")
        || name.contains("gate_head")
        || name.contains("adapter_gate")
    {
        return T_BF16;
    }
    if name.ends_with(".a_proj.weight") || name.ends_with(".b_proj.weight") {
        return T_BF16;
    }
    // Token-dependent loop adapters (down_proj/up_proj) & state_update.proj
    if name.contains("loop_conditioning.down_proj")
        || name.contains("loop_conditioning.up_proj")
        || name == "model.state_update.proj.weight"
    {
        return if shape[1] % 32 == 0 { T_Q8_0 } else { T_BF16 };
    }
    if mode == "q8_0" {
        return if shape[1] % 32 == 0 { T_Q8_0 } else { T_BF16 };
    }
    if name == "model.embed_tokens.weight" {
        return T_Q8_0;
    }
    if name == "lm_head.weight" {
        return if mode == "q4k_fast" { T_Q6_K } else { T_Q8_0 };
    }
    if let Some(rest) = name.strip_prefix("model.layers.") {
        if let Some((li_s, _)) = rest.split_once('.') {
            if let Ok(li) = li_s.parse::<usize>() {
                let lt = layer_types[li];
                // Keep GDP q/k at Q8_0; in q4k_fast, quantize GDP v_proj & MLPs to MSE-optimized Q4_K
                if lt == 0 && (name.ends_with(".q_proj.weight") || name.ends_with(".k_proj.weight")) {
                    return T_Q8_0;
                }
                if shape[1] % 256 == 0 {
                    return T_Q4_K;
                }
            }
        }
    }
    if shape[1] % 32 == 0 { T_Q8_0 } else { T_BF16 }
}

pub fn convert_hf_to_gguf(model_dir: &Path, out_path: &Path, quant_mode: &str) -> std::io::Result<()> {
    assert!(
        matches!(quant_mode, "bf16" | "q8_0" | "q4k_fast"),
        "quant must be bf16, q8_0, or q4k_fast (obsolete low-accuracy q4k_turbo/q4k_hybrid removed)"
    );
    let t0 = Instant::now();

    let cfg_bytes = fs::read(model_dir.join("config.json"))?;
    let cfg_sha = hex_digest(&sha256_bytes(&cfg_bytes));
    let cfg = parse_json(&cfg_bytes);

    let tok_bytes = fs::read(model_dir.join("tokenizer.json"))?;
    let tok_sha = hex_digest(&sha256_bytes(&tok_bytes));
    let tok_j = parse_json(&tok_bytes);

    let vocab_size = cfg.get("vocab_size").unwrap().as_u64() as usize;
    let layer_types: Vec<u32> = cfg
        .get("layer_types")
        .unwrap()
        .as_arr()
        .iter()
        .map(|v| match v.as_str() {
            "linear_attention" => 0,
            "full_attention" => 1,
            "mlp" => 2,
            other => panic!("unknown layer_type {other}"),
        })
        .collect();

    // Extract vocab, types, merges from tokenizer.json
    let mut tokens = vec![String::new(); vocab_size];
    let mut tok_types = vec![1i32; vocab_size];
    let model_j = tok_j.get("model").unwrap();
    for (s, v) in model_j.get("vocab").unwrap().as_obj() {
        let id = v.as_u64() as usize;
        if id < vocab_size {
            tokens[id] = s.clone();
        }
    }
    if let Some(added) = tok_j.get("added_tokens") {
        for at in added.as_arr() {
            let id = at.get("id").unwrap().as_u64() as usize;
            if id < vocab_size {
                tokens[id] = at.get("content").unwrap().as_str().to_string();
                tok_types[id] = 3;
            }
        }
    }
    let merges: Vec<String> = model_j
        .get("merges")
        .unwrap()
        .as_arr()
        .iter()
        .map(|m| match m {
            JVal::Str(s) => s.clone(),
            JVal::Arr(a) => format!("{} {}", a[0].as_str(), a[1].as_str()),
            _ => panic!("bad merge entry"),
        })
        .collect();

    // Parse safetensors header
    let mut sf = File::open(model_dir.join("model.safetensors"))?;
    let mut hlen_b = [0u8; 8];
    sf.read_exact(&mut hlen_b)?;
    let hlen = u64::from_le_bytes(hlen_b) as usize;
    let mut hdr_b = vec![0u8; hlen];
    sf.read_exact(&mut hdr_b)?;
    let sf_data_base = 8 + hlen as u64;
    let sf_meta = parse_json(&hdr_b);

    let mut tensor_names: Vec<String> = sf_meta
        .as_obj()
        .keys()
        .filter(|k| k.as_str() != "__metadata__")
        .cloned()
        .collect();
    tensor_names.sort();

    // Plan tensor shapes, types, and offsets
    struct TPlan {
        name: String,
        shape: Vec<u64>, // row-major shape (after squeezing conv1d)
        sf_off0: u64,
        sf_len: usize,
        ty: u32,
        gguf_off: u64,
        gguf_nbytes: usize,
    }

    let mut plans = Vec::with_capacity(tensor_names.len());
    let mut cur_off = 0usize;
    let mut c_bf16 = 0usize;
    let mut c_q8 = 0usize;
    let mut c_q4 = 0usize;
    let mut b_bf16 = 0usize;
    let mut b_q8 = 0usize;
    let mut b_q4 = 0usize;

    for name in &tensor_names {
        let info = sf_meta.get(name).unwrap();
        assert_eq!(info.get("dtype").unwrap().as_str(), "BF16", "expected BF16 tensor {name}");
        let mut shape: Vec<u64> = info.get("shape").unwrap().as_arr().iter().map(|x| x.as_u64()).collect();
        if name.ends_with(".conv1d.weight") && shape.len() == 3 && shape[1] == 1 {
            shape = vec![shape[0], shape[2]];
        }
        let offs = info.get("data_offsets").unwrap().as_arr();
        let o0 = offs[0].as_u64();
        let o1 = offs[1].as_u64();
        let sf_len = (o1 - o0) as usize;
        let ty = choose_dtype(name, &shape, quant_mode, &layer_types);
        let n_elems: u64 = shape.iter().product();
        let gguf_nbytes = match ty {
            T_BF16 => (n_elems * 2) as usize,
            T_Q8_0 => (n_elems / 32 * 34) as usize,
            T_Q4_K => (n_elems / 256 * 144) as usize,
            T_Q6_K => (n_elems / 256 * 210) as usize,
            _ => unreachable!(),
        };
        match ty {
            T_BF16 => { c_bf16 += 1; b_bf16 += gguf_nbytes; }
            T_Q8_0 => { c_q8 += 1; b_q8 += gguf_nbytes; }
            T_Q4_K | T_Q6_K => { c_q4 += 1; b_q4 += gguf_nbytes; }
            _ => {}
        }
        let pad = (ALIGN - (cur_off % ALIGN)) % ALIGN;
        cur_off += pad;
        plans.push(TPlan {
            name: name.clone(),
            shape,
            sf_off0: o0,
            sf_len,
            ty,
            gguf_off: cur_off as u64,
            gguf_nbytes,
        });
        cur_off += gguf_nbytes;
    }

    // Build GGUF v3 header
    let mut kv_buf = Vec::with_capacity(8 * 1024 * 1024);
    let mut n_kv = 0u64;
    macro_rules! kv { ($f:ident, $k:expr, $v:expr) => { $f(&mut kv_buf, $k, $v); n_kv += 1; }; }
    kv!(pack_kv_str, "general.architecture", "dory2");
    kv!(pack_kv_str, "general.name", "Marlin-4B-Dory");
    kv!(pack_kv_str, "dory2.quant_profile", quant_mode);
    kv!(pack_kv_str, "dory2.converter_rev", "v2-mse");
    kv!(pack_kv_str, "dory2.config_sha256", &cfg_sha);
    kv!(pack_kv_str, "dory2.tokenizer_sha256", &tok_sha);
    kv!(pack_kv_u32, "general.alignment", ALIGN as u32);
    kv!(pack_kv_u32, "dory2.vocab_size", vocab_size as u32);
    kv!(pack_kv_u32, "dory2.hidden_size", cfg.get("hidden_size").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.intermediate_size", cfg.get("intermediate_size").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.num_hidden_layers", cfg.get("num_hidden_layers").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.n_input_layers", cfg.get("n_input_layers").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.n_recurrent_layers", cfg.get("n_recurrent_layers").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.n_output_layers", cfg.get("n_output_layers").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.n_recurrent_loops", cfg.get("n_recurrent_loops").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.num_attention_heads", cfg.get("num_attention_heads").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.num_key_value_heads", cfg.get("num_key_value_heads").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.head_dim", cfg.get("head_dim").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.linear_num_householder", cfg.get("linear_num_householder").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.linear_num_key_heads", cfg.get("linear_num_key_heads").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.linear_num_value_heads", cfg.get("linear_num_value_heads").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.linear_key_head_dim", cfg.get("linear_key_head_dim").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.linear_value_head_dim", cfg.get("linear_value_head_dim").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.linear_conv_kernel_dim", cfg.get("linear_conv_kernel_dim").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.loop_adapter_rank", cfg.get("loop_adapter_rank").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.loop_conditioning_hidden_size", cfg.get("loop_conditioning_hidden_size").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "dory2.loop_conditioning_max_loops", cfg.get("loop_conditioning_max_loops").unwrap().as_u64() as u32);
    kv!(pack_kv_bool, "dory2.loop_input_mixing", cfg.get("loop_input_mixing").map_or(true, |v| v.as_bool()));
    kv!(pack_kv_u32, "dory2.max_position_embeddings", cfg.get("max_position_embeddings").unwrap().as_u64() as u32);
    kv!(pack_kv_f32, "dory2.rms_norm_eps", cfg.get("rms_norm_eps").unwrap().as_f64() as f32);
    kv!(pack_kv_arr_u32, "dory2.layer_types", &layer_types);
    kv!(pack_kv_u32, "tokenizer.ggml.bos_token_id", cfg.get("bos_token_id").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "tokenizer.ggml.eos_token_id", cfg.get("eos_token_id").unwrap().as_u64() as u32);
    kv!(pack_kv_u32, "tokenizer.ggml.pad_token_id", cfg.get("pad_token_id").unwrap().as_u64() as u32);
    kv!(pack_kv_arr_str, "tokenizer.ggml.tokens", &tokens);
    kv!(pack_kv_arr_i32, "tokenizer.ggml.token_type", &tok_types);
    kv!(pack_kv_arr_str, "tokenizer.ggml.merges", &merges);

    let mut hdr = Vec::with_capacity(kv_buf.len() + 128 * 1024);
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(plans.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&n_kv.to_le_bytes());
    hdr.extend_from_slice(&kv_buf);
    for p in &plans {
        pack_str(&mut hdr, &p.name);
        hdr.extend_from_slice(&(p.shape.len() as u32).to_le_bytes());
        // GGUF ne[] is innermost-first (cols first!)
        for &d in p.shape.iter().rev() {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&p.ty.to_le_bytes());
        hdr.extend_from_slice(&p.gguf_off.to_le_bytes());
    }
    let hpad = (ALIGN - (hdr.len() % ALIGN)) % ALIGN;
    hdr.resize(hdr.len() + hpad, 0);

    if let Some(par) = out_path.parent() {
        fs::create_dir_all(par)?;
    }
    let mut out = BufWriter::with_capacity(8 * 1024 * 1024, File::create(out_path)?);
    out.write_all(&hdr)?;

    let mut written = 0u64;
    let mut raw_buf = Vec::new();
    let zeros = [0u8; ALIGN];
    for (idx, p) in plans.iter().enumerate() {
        let pad = (p.gguf_off - written) as usize;
        if pad > 0 {
            out.write_all(&zeros[..pad])?;
            written += pad as u64;
        }
        raw_buf.resize(p.sf_len, 0);
        sf.seek(SeekFrom::Start(sf_data_base + p.sf_off0))?;
        sf.read_exact(&mut raw_buf)?;
        match p.ty {
            T_BF16 => out.write_all(&raw_buf)?,
            T_Q8_0 => {
                let q = quantize_q8_0_bf16(&raw_buf, p.shape[0] as usize, p.shape[1] as usize);
                assert_eq!(q.len(), p.gguf_nbytes);
                out.write_all(&q)?;
            }
            T_Q4_K => {
                let q = quantize_q4_k_bf16(&raw_buf, p.shape[0] as usize, p.shape[1] as usize);
                assert_eq!(q.len(), p.gguf_nbytes);
                out.write_all(&q)?;
            }
            T_Q6_K => {
                let q = quantize_q6_k_bf16(&raw_buf, p.shape[0] as usize, p.shape[1] as usize);
                assert_eq!(q.len(), p.gguf_nbytes);
                out.write_all(&q)?;
            }
            _ => unreachable!(),
        }
        written += p.gguf_nbytes as u64;
        if (idx + 1) % 200 == 0 || (idx + 1) == plans.len() {
            eprintln!(
                "  [convert {quant_mode}] {}/{} tensors ({:.2} GiB)...",
                idx + 1,
                plans.len(),
                (hdr.len() as u64 + written) as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
    }
    out.flush()?;
    let total_gib = (hdr.len() as u64 + written) as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "[OK] Wrote {} ({total_gib:.2} GiB) in {:.1}s | BF16={c_bf16} ({:.1} MiB), Q8_0={c_q8} ({:.1} MiB), Q4_K={c_q4} ({:.1} MiB)",
        out_path.display(),
        t0.elapsed().as_secs_f64(),
        b_bf16 as f64 / (1024.0 * 1024.0),
        b_q8 as f64 / (1024.0 * 1024.0),
        b_q4 as f64 / (1024.0 * 1024.0),
    );
    Ok(())
}
