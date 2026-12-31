//! Hardened zero-dependency OpenAI-compatible HTTP/1.1 server + Fast-Weight Cartridge API for `dory-metal`.
//!
//! Security & Robustness (Astra Audit):
//!   - All HTTP cartridge endpoints are strictly confined to `--cart-dir` using validated
//!     `[A-Za-z0-9_-]{1,64}` identifiers (no path traversal, no symlinks, O_EXCL temp writes).
//!   - Fallible depth-limited JSON parsing (`parse_json_checked`) + typed field checks (zero server panics).
//!   - Request header/body limits (`64 KiB` / `4 MiB`), socket timeouts (`30s`), and fallible KV growth.

use crate::cartridge::{
    estimate_session_file_bytes, hex_digest, resolve_safe_cart_path, resolve_safe_session_path,
    DoryCartridge, DorySession,
};
use crate::convert::{parse_json_checked_strict, JVal};
use crate::engine::{DoryEngine, MAX_LOOPS};
use crate::spec::{AdaptiveK, DualSamDrafter};
use crate::tokenizer::Tokenizer;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static REQ_SEED_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_request_seed() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9E37_79B9_7F4A_7C15);
    let seq = REQ_SEED_SEQ.fetch_add(1, Ordering::Relaxed);
    nanos ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn append_chat_msg(out: &mut Vec<u32>, tok: &Tokenizer, role: &str, content: &str) {
    out.extend_from_slice(&tok.encode("<|im_start|>", true));
    out.extend_from_slice(&tok.encode(role, false));
    out.extend_from_slice(&tok.encode("\n", false));
    out.extend_from_slice(&tok.encode(content, false));
    out.extend_from_slice(&tok.encode("<|im_end|>\n", true));
}

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
const DEFAULT_HTTP_MAX_TOKENS: usize = 4096;
const MAX_CART_CACHE: usize = 16;
const MAX_CART_CACHE_BYTES: u64 = 256 * 1024 * 1024;
const MAX_SESS_CACHE: usize = 4;
const MAX_SESS_CACHE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_HTTP_SESSION_BYTES: u64 = MAX_SESS_CACHE_BYTES;

#[derive(Clone, PartialEq, Eq)]
struct FileStamp {
    path: PathBuf,
    dev: u64,
    ino: u64,
    len: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
    ctime_sec: i64,
    ctime_nsec: i64,
}

fn stamp_from_file(path: &Path, f: &fs::File) -> std::io::Result<FileStamp> {
    let md = f.metadata()?;
    if !md.is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "mount path is not a regular file"));
    }
    Ok(FileStamp {
        path: path.to_path_buf(),
        dev: md.dev(),
        ino: md.ino(),
        len: md.len(),
        mtime_sec: md.mtime(),
        mtime_nsec: md.mtime_nsec(),
        ctime_sec: md.ctime(),
        ctime_nsec: md.ctime_nsec(),
    })
}

fn open_nofollow_stamped(path: &Path) -> Result<(fs::File, FileStamp), String> {
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .map_err(|e| e.to_string())?;
    let st = stamp_from_file(path, &f).map_err(|e| e.to_string())?;
    Ok((f, st))
}

struct MountCache {
    carts: Vec<(FileStamp, DoryCartridge)>,
    cart_bytes: u64,
    sessions: Vec<(FileStamp, DorySession)>,
    sess_bytes: u64,
}

impl MountCache {
    fn new() -> Self {
        Self { carts: Vec::new(), cart_bytes: 0, sessions: Vec::new(), sess_bytes: 0 }
    }

    fn mount_cart(&mut self, eng: &mut DoryEngine, path: &Path, num_loops: usize, adapter: bool) -> Result<(), String> {
        let (f, st) = open_nofollow_stamped(path)?;
        if let Some(pos) = self.carts.iter().position(|(k, _)| *k == st) {
            let entry = self.carts.remove(pos);
            self.carts.push(entry);
            return eng.mount_cartridge(&self.carts.last().unwrap().1, num_loops, adapter);
        }
        // Evict stale same-path entry & make room BEFORE loading (bounded RAM!)
        self.evict_cart_path(path);
        let cacheable = st.len <= MAX_CART_CACHE_BYTES;
        if cacheable {
            while !self.carts.is_empty() && (self.carts.len() >= MAX_CART_CACHE || self.cart_bytes.saturating_add(st.len) > MAX_CART_CACHE_BYTES) {
                let (old, _) = self.carts.remove(0);
                self.cart_bytes = self.cart_bytes.saturating_sub(old.len);
            }
        }
        let f_check = f.try_clone().map_err(|e| e.to_string())?;
        let cart = DoryCartridge::load_from_file(f).map_err(|e| e.to_string())?;
        // Validate compatibility via mount BEFORE retaining in cache!
        eng.mount_cartridge(&cart, num_loops, adapter)?;
        if cacheable && stamp_from_file(path, &f_check).ok().as_ref() == Some(&st) {
            self.cart_bytes = self.cart_bytes.saturating_add(st.len);
            self.carts.push((st, cart));
        }
        Ok(())
    }

    fn make_sess_room(&mut self, incoming_bytes: u64) {
        while !self.sessions.is_empty()
            && (self.sessions.len() >= MAX_SESS_CACHE
                || self.sess_bytes.saturating_add(incoming_bytes) > MAX_SESS_CACHE_BYTES)
        {
            let (old, _) = self.sessions.remove(0);
            self.sess_bytes = self.sess_bytes.saturating_sub(old.len);
        }
    }

    fn mount_session(&mut self, eng: &mut DoryEngine, path: &Path, num_loops: usize, adapter: bool) -> Result<(), String> {
        let (f, st) = open_nofollow_stamped(path)?;
        if st.len > MAX_HTTP_SESSION_BYTES {
            return Err(format!(
                "session file size ({} MiB) exceeds HTTP limit ({} MiB)",
                st.len >> 20,
                MAX_HTTP_SESSION_BYTES >> 20
            ));
        }
        if let Some(pos) = self.sessions.iter().position(|(k, _)| *k == st) {
            let entry = self.sessions.remove(pos);
            self.sessions.push(entry);
            return eng.mount_session(&self.sessions.last().unwrap().1, num_loops, adapter);
        }
        // Evict stale same-path entry & make room BEFORE loading (bounded <= 512 MiB RAM!)
        self.evict_sess_path(path);
        self.make_sess_room(st.len);
        let f_check = f.try_clone().map_err(|e| e.to_string())?;
        let sess = DorySession::load_from_file(f).map_err(|e| e.to_string())?;
        // Validate compatibility via mount BEFORE retaining in cache!
        eng.mount_session(&sess, num_loops, adapter)?;
        if stamp_from_file(path, &f_check).ok().as_ref() == Some(&st) {
            self.sess_bytes = self.sess_bytes.saturating_add(st.len);
            self.sessions.push((st, sess));
        }
        Ok(())
    }

    fn evict_cart_path(&mut self, path: &Path) {
        self.carts.retain(|(k, _)| {
            if k.path == path {
                self.cart_bytes = self.cart_bytes.saturating_sub(k.len);
                false
            } else {
                true
            }
        });
    }

    fn evict_sess_path(&mut self, path: &Path) {
        self.sessions.retain(|(k, _)| {
            if k.path == path {
                self.sess_bytes = self.sess_bytes.saturating_sub(k.len);
                false
            } else {
                true
            }
        });
    }

    fn invalidate(&mut self, path: &Path) {
        self.evict_cart_path(path);
        self.evict_sess_path(path);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Route<'a> {
    Bare,
    Deslop,
    Cartridge(&'a str),
    Session(&'a str),
}

fn resolve_route<'a>(
    req_model: Option<&'a str>,
    explicit_deslop: Option<bool>,
    explicit_cart: Option<&'a str>,
    explicit_sess: Option<&'a str>,
) -> Result<Route<'a>, String> {
    let mut alias_deslop = false;
    let mut alias_cart: Option<&'a str> = None;
    let mut alias_sess: Option<&'a str> = None;

    if let Some(m) = req_model {
        if m == "dory:deslop" {
            alias_deslop = true;
        } else if let Some(cn) = m.strip_prefix("cart:") {
            if cn.is_empty() {
                return Err("empty cartridge name in model alias 'cart:'".into());
            }
            alias_cart = Some(cn);
        } else if let Some(sn) = m.strip_prefix("session:") {
            if sn.is_empty() {
                return Err("empty session name in model alias 'session:'".into());
            }
            alias_sess = Some(sn);
        }
    }

    if alias_deslop && explicit_deslop == Some(false) {
        return Err("conflicting selectors: model='dory:deslop' with deslop=false".into());
    }
    let want_deslop = alias_deslop || explicit_deslop == Some(true);

    let cart_name = match (alias_cart, explicit_cart) {
        (Some(a), Some(b)) if a != b => return Err(format!("conflicting cartridge selectors: model='cart:{a}' vs cartridge='{b}'")),
        (Some(a), _) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let sess_name = match (alias_sess, explicit_sess) {
        (Some(a), Some(b)) if a != b => return Err(format!("conflicting session selectors: model='session:{a}' vs session='{b}'")),
        (Some(a), _) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };

    let n_modes = (want_deslop as u8) + (cart_name.is_some() as u8) + (sess_name.is_some() as u8);
    if n_modes > 1 {
        return Err("conflicting selectors: specify at most one of cartridge, session, or deslop".into());
    }
    if want_deslop {
        Ok(Route::Deslop)
    } else if let Some(c) = cart_name {
        Ok(Route::Cartridge(c))
    } else if let Some(s) = sess_name {
        Ok(Route::Session(s))
    } else {
        Ok(Route::Bare)
    }
}

fn list_mounts(dir: &Path, ext: &str) -> Vec<String> {
    let mut names = Vec::new();
    let Ok(rd) = fs::read_dir(dir) else { return names; };
    for entry in rd.flatten() {
        let p = entry.path();
        let Ok(md) = fs::symlink_metadata(&p) else { continue; };
        if md.file_type().is_symlink() || !md.is_file() { continue; }
        if p.extension().and_then(|s| s.to_str()) == Some(ext) {
            if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                if !stem.is_empty() && stem.len() <= 64 && stem.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
                    names.push(stem.to_string());
                }
            }
        }
    }
    names.sort();
    names
}

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

pub fn sample_logits(logits: &[f32], temp: f32, top_k: usize, top_p: f32, min_p: f32, rng: &mut Rng) -> u32 {
    if temp <= 0.0 {
        let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            if v > bv {
                bv = v;
                bi = i;
            }
        }
        return bi as u32;
    }
    let n = logits.len();
    let k = if top_k > 0 && top_k < n { top_k } else { n };
    let mut cands: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
    if k < n {
        cands.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        cands.truncate(k);
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_l = cands[0].1;
    let inv_t = 1.0 / temp.max(1e-6);
    let mut sum = 0.0f32;
    for (_, v) in &mut cands {
        *v = ((*v - max_l) * inv_t).exp();
        sum += *v;
    }
    let inv_s = 1.0 / sum.max(1e-20);
    for (_, v) in &mut cands { *v *= inv_s; }
    if min_p > 0.0 && min_p < 1.0 {
        let thresh = cands[0].1 * min_p;
        let mut keep = 1usize;
        while keep < cands.len() && cands[keep].1 >= thresh { keep += 1; }
        cands.truncate(keep);
        let ns: f32 = cands.iter().map(|&(_, p)| p).sum();
        let inv = 1.0 / ns.max(1e-20);
        for (_, p) in &mut cands { *p *= inv; }
    }
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &cands {
            cum += p;
            keep += 1;
            if cum >= top_p { break; }
        }
        cands.truncate(keep.max(1));
        let ns: f32 = cands.iter().map(|&(_, p)| p).sum();
        let inv = 1.0 / ns.max(1e-20);
        for (_, p) in &mut cands { *p *= inv; }
    }
    let mut u = rng.next_f64();
    for &(tid, p) in &cands {
        u -= p as f64;
        if u < 0.0 { return tid; }
    }
    cands[0].0
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub const DESLOP_SYSTEM: &str =
    "You are a sharp, candid technical editor. Rewrite the user's text into clean, direct, \
     flowing human prose with a dry, clear voice. Preserve every technical fact and number \
     faithfully, and never invent new ones. Strip bold-bullet walls, corporate filler, \
     'delve', 'dive in', 'game-changer', 'testament to', 'smoking gun', and the 'It is not X, it is Y' cadence.";

pub fn try_generate_tokens(
    eng: &mut DoryEngine,
    tok: &Tokenizer,
    prompt_ids: &[u32],
    num_loops: usize,
    max_tokens: Option<usize>,
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    seed: u64,
    stream_stdout: bool,
) -> Result<(Vec<u32>, f64, f64), String> {
    let mut rng = Rng::new(seed);
    let t_pre = Instant::now();
    let mut next_tok = if temp <= 0.0 {
        eng.try_forward_greedy(prompt_ids, num_loops)?
    } else {
        let logits = eng.try_forward(prompt_ids, num_loops, true)?;
        sample_logits(logits, temp, top_k, top_p, min_p, &mut rng)
    };
    let prefill_s = t_pre.elapsed().as_secs_f64();

    let limit = max_tokens.unwrap_or(usize::MAX);
    let mut out = Vec::new();
    let t_dec = Instant::now();
    let mut pending_utf8: Vec<u8> = Vec::new();

    for _ in 0..limit {
        if tok.is_stop(next_tok) {
            break;
        }
        out.push(next_tok);
        if stream_stdout {
            pending_utf8.extend_from_slice(&tok.decode_bytes(next_tok, true));
            loop {
                match std::str::from_utf8(&pending_utf8) {
                    Ok(s) => {
                        if !s.is_empty() {
                            print!("{s}");
                            let _ = std::io::stdout().flush();
                        }
                        pending_utf8.clear();
                        break;
                    }
                    Err(e) => {
                        let valid_up_to = e.valid_up_to();
                        if valid_up_to > 0 {
                            let s = std::str::from_utf8(&pending_utf8[..valid_up_to]).unwrap();
                            print!("{s}");
                            let _ = std::io::stdout().flush();
                            pending_utf8.drain(..valid_up_to);
                        }
                        if let Some(err_len) = e.error_len() {
                            print!("\u{FFFD}");
                            let _ = std::io::stdout().flush();
                            pending_utf8.drain(..err_len);
                        } else {
                            // Incomplete trailing UTF-8 sequence — keep buffered for next token!
                            break;
                        }
                    }
                }
            }
        }
        if out.len() >= limit {
            break;
        }
        next_tok = if temp <= 0.0 {
            eng.try_forward_greedy(&[next_tok], num_loops)?
        } else {
            let logits = eng.try_forward(&[next_tok], num_loops, true)?;
            sample_logits(logits, temp, top_k, top_p, min_p, &mut rng)
        };
    }
    let decode_s = t_dec.elapsed().as_secs_f64();
    if stream_stdout {
        if !pending_utf8.is_empty() {
            print!("{}", String::from_utf8_lossy(&pending_utf8));
        }
        println!();
    }
    Ok((out, prefill_s, decode_s))
}

pub struct SpecStats {
    pub spec_rounds: usize,
    pub scalar_steps: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
}

fn stream_token_utf8(tok: &Tokenizer, tid: u32, pending_utf8: &mut Vec<u8>) {
    pending_utf8.extend_from_slice(&tok.decode_bytes(tid, true));
    loop {
        match std::str::from_utf8(pending_utf8) {
            Ok(s) => {
                if !s.is_empty() {
                    print!("{s}");
                    let _ = std::io::stdout().flush();
                }
                pending_utf8.clear();
                break;
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                if valid_up_to > 0 {
                    let s = std::str::from_utf8(&pending_utf8[..valid_up_to]).unwrap();
                    print!("{s}");
                    let _ = std::io::stdout().flush();
                    pending_utf8.drain(..valid_up_to);
                }
                if let Some(err_len) = e.error_len() {
                    print!("\u{FFFD}");
                    let _ = std::io::stdout().flush();
                    pending_utf8.drain(..err_len);
                } else {
                    break;
                }
            }
        }
    }
}

/// Greedy speculative decode using DualSAM prompt/output lookup + optional neural `DoryDraftV1`
/// + 1-slot ping-pong `rs_replay` target verification.
/// Precision note: `M <= 4` (`max_draft_k <= 3`) uses FP32-activation GEMV matching scalar precision (`~1e-4`),
/// while `M = 5..16` uses FP16-input Metal 4 Neural Accelerators (`~1e-2` logit tolerance).
/// NEVER indexes cartridge source documents (indexes ONLY `prompt_ids` + committed outputs).
pub fn try_generate_tokens_lookup_spec(
    eng: &mut DoryEngine,
    tok: &Tokenizer,
    prompt_ids: &[u32],
    num_loops: usize,
    max_tokens: Option<usize>,
    max_draft_k: usize,
    stream_stdout: bool,
) -> Result<(Vec<u32>, f64, f64, SpecStats), String> {
    let t_pre = Instant::now();
    let mut next_tok = eng.try_forward_greedy(prompt_ids, num_loops)?;
    let prefill_s = t_pre.elapsed().as_secs_f64();

    let mut sam = DualSamDrafter::new(prompt_ids, 2);
    let mut adapt_sam = AdaptiveK::new(3.min(max_draft_k), max_draft_k);
    let mut adapt_neural = AdaptiveK::new(3.min(crate::draft::DRAFT_SLOTS), crate::draft::DRAFT_SLOTS.min(max_draft_k));
    let limit = max_tokens.unwrap_or(usize::MAX);
    let mut out = Vec::new();
    let mut pending_utf8 = Vec::new();
    let mut scalar_steps = 0usize;

    let t_dec = Instant::now();
    while out.len() < limit {
        if tok.is_stop(next_tok) {
            break;
        }
        out.push(next_tok);
        if stream_stdout {
            stream_token_utf8(tok, next_tok, &mut pending_utf8);
        }
        if out.len() >= limit {
            break;
        }

        let rem = limit - out.len();
        let sam_budget = adapt_sam.cur_k.min(rem.saturating_sub(1)).min(max_draft_k);
        let mut drafts = sam.propose(next_tok, sam_budget);
        let mut used_neural = false;
        if drafts.is_empty() && eng.draft_loaded && num_loops == 2 && rem > 1 {
            // Fall back to neural DoryDraftV1 when DualSAM finds no prompt/output suffix match!
            let neural_k = adapt_neural.cur_k.min(rem.saturating_sub(1)).min(crate::draft::DRAFT_SLOTS);
            if neural_k > 0 {
                drafts = eng.draft_propose(next_tok, neural_k)?;
                used_neural = true;
            }
        }
        // Never speculatively propose past a stop token
        if let Some(sp) = drafts.iter().position(|&t| tok.is_stop(t)) {
            drafts.truncate(sp);
        }

        // Observe anchor into SAM right after proposing with it
        sam.observe_committed(next_tok);

        if drafts.is_empty() {
            scalar_steps += 1;
            next_tok = eng.try_forward_greedy(&[next_tok], num_loops)?;
        } else {
            let (emitted, n_acc) = eng.verify_greedy_rs_replay(next_tok, &drafts, num_loops)?;
            if used_neural {
                adapt_neural.record(drafts.len(), n_acc);
            } else {
                adapt_sam.record(drafts.len(), n_acc);
            }
            // `emitted` has length `n_acc + 1`: first `n_acc` matched `drafts[0..n_acc]` (and were already
            // committed into KV/GDP!), while `emitted[n_acc]` is the bonus next token (not yet fed as anchor!).
            let mut stopped = false;
            for &t in &emitted[..n_acc] {
                if tok.is_stop(t) || out.len() >= limit {
                    stopped = true;
                    break;
                }
                out.push(t);
                sam.observe_committed(t);
                if stream_stdout {
                    stream_token_utf8(tok, t, &mut pending_utf8);
                }
            }
            if stopped || out.len() >= limit {
                break;
            }
            next_tok = emitted[n_acc];
        }
    }
    eng.flush_pending_gdp()?;
    let decode_s = t_dec.elapsed().as_secs_f64();
    if stream_stdout {
        if !pending_utf8.is_empty() {
            print!("{}", String::from_utf8_lossy(&pending_utf8));
        }
        println!();
    }
    let stats = SpecStats {
        spec_rounds: adapt_sam.rounds + adapt_neural.rounds,
        scalar_steps,
        total_drafted: adapt_sam.total_drafted + adapt_neural.total_drafted,
        total_accepted: adapt_sam.total_accepted + adapt_neural.total_accepted,
    };
    Ok((out, prefill_s, decode_s, stats))
}

pub fn generate_tokens(
    eng: &mut DoryEngine,
    tok: &Tokenizer,
    prompt_ids: &[u32],
    num_loops: usize,
    max_tokens: Option<usize>,
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    seed: u64,
    stream_stdout: bool,
) -> (Vec<u32>, f64, f64) {
    try_generate_tokens(eng, tok, prompt_ids, num_loops, max_tokens, temp, top_k, top_p, min_p, seed, stream_stdout)
        .expect("generation failed")
}

fn send_json(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn send_err(stream: &mut TcpStream, status: &str, msg: &str) {
    send_json(stream, status, &format!("{{\"error\":{}}}", json_escape(msg)));
}

fn read_line_bounded<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Option<String>, &'static str> {
    let mut buf = Vec::new();
    let n = reader
        .by_ref()
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', &mut buf)
        .map_err(|_| "io error reading header")?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > max_bytes {
        return Err("header line exceeds byte limit");
    }
    let s = String::from_utf8(buf).map_err(|_| "invalid UTF-8 in HTTP header")?;
    Ok(Some(s))
}

pub fn serve(eng: &mut DoryEngine, tok: &Tokenizer, host: &str, port: u16, default_loops: usize, cart_dir: Option<&Path>) {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).expect("failed to bind HTTP server");
    let pinned_dir: Option<PathBuf> = cart_dir.map(|d| {
        fs::create_dir_all(d).expect("failed to prepare --cart-dir");
        fs::canonicalize(d).expect("failed to canonicalize --cart-dir")
    });
    let cart_dir = pinned_dir.as_deref();
    let mut mounts = MountCache::new();
    eprintln!(
        "[dory-metal serve] listening on http://{addr} | quant={} | lora_loaded={} | default_loops={default_loops} | cart_dir={:?}",
        eng.quant_profile, eng.lora_loaded, cart_dir
    );

    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue; };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
        let Ok(cloned) = stream.try_clone() else { continue; };
        let mut reader = BufReader::new(cloned);

        let req_line = match read_line_bounded(&mut reader, 4096) {
            Ok(Some(s)) => s,
            Ok(None) => continue,
            Err(e) => { send_err(&mut stream, "400 Bad Request", e); continue; }
        };
        let parts: Vec<&str> = req_line.split_whitespace().collect();
        if parts.len() < 2 {
            send_err(&mut stream, "400 Bad Request", "malformed request line");
            continue;
        }
        let (method, path) = (parts[0], parts[1]);
        let mut content_len = 0usize;
        let mut hdr_bytes = req_line.len();
        let mut bad_hdr = false;
        loop {
            let rem = MAX_HEADER_BYTES.saturating_sub(hdr_bytes);
            if rem == 0 {
                bad_hdr = true;
                break;
            }
            let line = match read_line_bounded(&mut reader, rem) {
                Ok(Some(s)) => s,
                Ok(None) => break,
                Err(_) => { bad_hdr = true; break; }
            };
            if line == "\r\n" || line == "\n" {
                break;
            }
            hdr_bytes += line.len();
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    match v.trim().parse::<usize>() {
                        Ok(cl) => content_len = cl,
                        Err(_) => { bad_hdr = true; break; }
                    }
                }
            }
        }
        if bad_hdr {
            send_err(&mut stream, "400 Bad Request", "invalid or oversized headers");
            continue;
        }
        if content_len > MAX_BODY_BYTES {
            send_err(&mut stream, "413 Payload Too Large", "request body exceeds 4 MiB limit");
            continue;
        }
        let mut body = vec![0u8; content_len];
        if content_len > 0 && reader.read_exact(&mut body).is_err() {
            send_err(&mut stream, "400 Bad Request", "truncated request body");
            continue;
        }

        if method == "GET" && path == "/health" {
            let resp = format!(
                "{{\"status\":\"ok\",\"model\":\"Marlin-4B-Dory\",\"quant\":{},\"lora_loaded\":{},\"default_loops\":{},\"cartridges_enabled\":{},\"sessions_enabled\":{}}}",
                json_escape(&eng.quant_profile), eng.lora_loaded, default_loops, cart_dir.is_some(), cart_dir.is_some()
            );
            send_json(&mut stream, "200 OK", &resp);
            continue;
        }

        if method == "GET" && path == "/v1/models" {
            let mut ids: Vec<String> = vec!["Marlin-4B-Dory".to_string(), "dory:deslop".to_string()];
            if let Some(cdir) = cart_dir {
                for n in list_mounts(cdir, "dorycart") { ids.push(format!("cart:{n}")); }
                for n in list_mounts(cdir, "dorysession") { ids.push(format!("session:{n}")); }
            }
            let data: Vec<String> = ids
                .iter()
                .map(|id| format!("{{\"id\":{},\"object\":\"model\",\"owned_by\":\"dory-metal\"}}", json_escape(id)))
                .collect();
            let resp = format!("{{\"object\":\"list\",\"data\":[{}]}}", data.join(","));
            send_json(&mut stream, "200 OK", &resp);
            continue;
        }

        if method == "POST" && path == "/v1/session/save" {
            let Some(cdir) = cart_dir else {
                send_err(&mut stream, "403 Forbidden", "session API disabled; start server with --cart-dir DIR");
                continue;
            };
            let j = match parse_json_checked_strict(&body) {
                Ok(v) if matches!(v, JVal::Obj(_)) => v,
                Ok(_) => { send_err(&mut stream, "400 Bad Request", "JSON body must be an object"); continue; }
                Err(e) => { send_err(&mut stream, "400 Bad Request", &e); continue; }
            };
            let Some(text) = j.get("text").and_then(|v| v.opt_str()).filter(|s| !s.is_empty()) else {
                send_err(&mut stream, "400 Bad Request", "non-empty string field 'text' required");
                continue;
            };
            let Some(out_name) = j.get("name").and_then(|v| v.opt_str()) else {
                send_err(&mut stream, "400 Bad Request", "string field 'name' ([A-Za-z0-9_-]{1,64}) required");
                continue;
            };
            let out_path = match resolve_safe_session_path(cdir, out_name) {
                Ok(p) => p,
                Err(e) => { send_err(&mut stream, "400 Bad Request", &e); continue; }
            };
            let num_loops = match j.get("num_loops") {
                None => default_loops,
                Some(v) => match v.opt_u64() {
                    Some(k) if (1..=MAX_LOOPS as u64).contains(&k) => k as usize,
                    _ => { send_err(&mut stream, "400 Bad Request", "num_loops must be integer 1..=4"); continue; }
                },
            };
            let use_adapter = match j.get("adapter") {
                None => false,
                Some(v) => match v.opt_bool() {
                    Some(b) => b,
                    None => { send_err(&mut stream, "400 Bad Request", "adapter must be boolean"); continue; }
                },
            };
            if use_adapter && !eng.lora_loaded {
                send_err(&mut stream, "400 Bad Request", "adapter=true requested but no .dorylora is loaded");
                continue;
            }
            let prompt_ids = tok.encode(text, true);
            let est_bytes = match estimate_session_file_bytes(num_loops, prompt_ids.len()) {
                Some(est) if est <= MAX_HTTP_SESSION_BYTES => est,
                _ => {
                    send_err(&mut stream, "413 Payload Too Large", "projected session size exceeds HTTP 512 MiB limit");
                    continue;
                }
            };
            mounts.evict_sess_path(&out_path);
            mounts.make_sess_room(est_bytes);
            eng.set_lora_enabled(use_adapter);
            eng.reset_all();
            let t0 = Instant::now();
            if let Err(e) = eng.try_forward(&prompt_ids, num_loops, false) {
                send_err(&mut stream, "503 Service Unavailable", &e);
                continue;
            }
            let sess = match eng.try_export_session(num_loops) {
                Ok(s) => s,
                Err(e) => { send_err(&mut stream, "500 Internal Server Error", &e); continue; }
            };
            match sess.save(&out_path) {
                Ok(sha) => {
                    mounts.invalidate(&out_path);
                    let resp = format!(
                        "{{\"status\":\"ok\",\"name\":{},\"tokens\":{},\"elapsed_ms\":{:.1},\"sha256\":{}}}",
                        json_escape(out_name), prompt_ids.len(),
                        t0.elapsed().as_secs_f64() * 1000.0, json_escape(&hex_digest(&sha))
                    );
                    send_json(&mut stream, "200 OK", &resp);
                }
                Err(e) => send_err(&mut stream, "500 Internal Server Error", &e.to_string()),
            }
            continue;
        }

        if method == "POST" && (path == "/v1/cartridge/encode" || path == "/v1/cartridge/update") {
            let Some(cdir) = cart_dir else {
                send_err(&mut stream, "403 Forbidden", "cartridge API disabled; start server with --cart-dir DIR");
                continue;
            };
            let j = match parse_json_checked_strict(&body) {
                Ok(v) if matches!(v, JVal::Obj(_)) => v,
                Ok(_) => { send_err(&mut stream, "400 Bad Request", "JSON body must be an object"); continue; }
                Err(e) => { send_err(&mut stream, "400 Bad Request", &e); continue; }
            };
            let Some(text) = j.get("text").and_then(|v| v.opt_str()).filter(|s| !s.is_empty()) else {
                send_err(&mut stream, "400 Bad Request", "non-empty string field 'text' required");
                continue;
            };
            let Some(out_name) = j.get("name").and_then(|v| v.opt_str()) else {
                send_err(&mut stream, "400 Bad Request", "string field 'name' ([A-Za-z0-9_-]{1,64}) required");
                continue;
            };
            let out_path = match resolve_safe_cart_path(cdir, out_name) {
                Ok(p) => p,
                Err(e) => { send_err(&mut stream, "400 Bad Request", &e); continue; }
            };
            let num_loops = match j.get("num_loops") {
                None => default_loops,
                Some(v) => match v.opt_u64() {
                    Some(k) if (1..=MAX_LOOPS as u64).contains(&k) => k as usize,
                    _ => { send_err(&mut stream, "400 Bad Request", "num_loops must be integer 1..=4"); continue; }
                },
            };
            let use_adapter = match j.get("adapter") {
                None => eng.lora_loaded,
                Some(v) => match v.opt_bool() {
                    Some(b) => b,
                    None => { send_err(&mut stream, "400 Bad Request", "adapter must be boolean"); continue; }
                },
            };
            if use_adapter && !eng.lora_loaded {
                send_err(&mut stream, "400 Bad Request", "adapter=true requested but no .dorylora is loaded");
                continue;
            }
            eng.set_lora_enabled(use_adapter);

            let mut prev_tokens: u64 = 0;
            if path == "/v1/cartridge/update" {
                let in_name = match j.get("in_name") {
                    None | Some(JVal::Null) => out_name,
                    Some(v) => match v.opt_str() {
                        Some(s) => s,
                        None => { send_err(&mut stream, "400 Bad Request", "in_name must be string"); continue; }
                    },
                };
                let in_path = match resolve_safe_cart_path(cdir, in_name) {
                    Ok(p) => p,
                    Err(e) => { send_err(&mut stream, "400 Bad Request", &e); continue; }
                };
                match DoryCartridge::load(&in_path) {
                    Ok(c) => {
                        prev_tokens = c.meta.n_tokens_encoded;
                        if let Err(e) = eng.mount_cartridge(&c, num_loops, use_adapter) {
                            send_err(&mut stream, "400 Bad Request", &e);
                            continue;
                        }
                    }
                    Err(e) => { send_err(&mut stream, "400 Bad Request", &e.to_string()); continue; }
                }
            } else {
                eng.reset_all();
            }

            let raw_mode = match j.get("raw") {
                None | Some(JVal::Null) => false,
                Some(v) => match v.opt_bool() {
                    Some(b) => b,
                    None => { send_err(&mut stream, "400 Bad Request", "raw must be boolean"); continue; }
                },
            };
            let prompt_ids = if raw_mode {
                tok.encode(text, true)
            } else {
                let mut ids = Vec::new();
                append_chat_msg(&mut ids, tok, "user", text);
                ids.extend_from_slice(&tok.encode("<|im_start|>assistant\n<think></think>Stored.<|im_end|>\n", true));
                ids
            };
            let t0 = Instant::now();
            if let Err(e) = eng.try_forward(&prompt_ids, num_loops, false) {
                send_err(&mut stream, "503 Service Unavailable", &e);
                continue;
            }
            let total_tokens = prev_tokens.saturating_add(prompt_ids.len() as u64);
            let cart = eng.export_cartridge(num_loops, total_tokens);
            match cart.save(&out_path) {
                Ok(sha) => {
                    mounts.invalidate(&out_path);
                    let resp = format!(
                        "{{\"status\":\"ok\",\"name\":{},\"slots\":{},\"tokens\":{},\"elapsed_ms\":{:.1},\"sha256\":{}}}",
                        json_escape(out_name), cart.slot_ids.len(), prompt_ids.len(),
                        t0.elapsed().as_secs_f64() * 1000.0, json_escape(&hex_digest(&sha))
                    );
                    send_json(&mut stream, "200 OK", &resp);
                }
                Err(e) => send_err(&mut stream, "500 Internal Server Error", &e.to_string()),
            }
            continue;
        }

        if method == "POST" && path == "/v1/chat/completions" {
            let j = match parse_json_checked_strict(&body) {
                Ok(v) if matches!(v, JVal::Obj(_)) => v,
                Ok(_) => { send_err(&mut stream, "400 Bad Request", "JSON body must be an object"); continue; }
                Err(e) => { send_err(&mut stream, "400 Bad Request", &e); continue; }
            };
            let num_loops = match j.get("num_loops") {
                None => default_loops,
                Some(v) => match v.opt_u64() {
                    Some(k) if (1..=MAX_LOOPS as u64).contains(&k) => k as usize,
                    _ => { send_err(&mut stream, "400 Bad Request", "num_loops must be integer 1..=4"); continue; }
                },
            };
            let temp = match j.get("temperature") {
                None => 0.0f32,
                Some(v) => match v.opt_f64() {
                    Some(x) if x >= 0.0 => x as f32,
                    _ => { send_err(&mut stream, "400 Bad Request", "temperature must be non-negative number"); continue; }
                },
            };
            let top_p = match j.get("top_p") {
                None => 0.95f32,
                Some(v) => match v.opt_f64() {
                    Some(x) if x > 0.0 && x <= 1.0 => x as f32,
                    _ => { send_err(&mut stream, "400 Bad Request", "top_p must be in (0, 1]"); continue; }
                },
            };
            let min_p = match j.get("min_p") {
                None => 0.05f32,
                Some(v) => match v.opt_f64() {
                    Some(x) if x >= 0.0 && x <= 1.0 => x as f32,
                    _ => { send_err(&mut stream, "400 Bad Request", "min_p must be in [0, 1]"); continue; }
                },
            };
            let top_k = match j.get("top_k") {
                None => 40usize,
                Some(v) => match v.opt_u64() {
                    Some(n) => n as usize,
                    None => { send_err(&mut stream, "400 Bad Request", "top_k must be non-negative integer"); continue; }
                },
            };
            let max_tokens = match j.get("max_tokens") {
                None => Some(DEFAULT_HTTP_MAX_TOKENS),
                Some(v) => match v.opt_u64() {
                    Some(n) if n >= 1 => Some(n as usize),
                    _ => { send_err(&mut stream, "400 Bad Request", "max_tokens must be positive integer"); continue; }
                },
            };
            let thinking = match j.get("thinking") {
                None => false,
                Some(v) => match v.opt_bool() {
                    Some(b) => b,
                    None => { send_err(&mut stream, "400 Bad Request", "thinking must be boolean"); continue; }
                },
            };
            let req_model = match j.get("model") {
                None | Some(JVal::Null) => None,
                Some(v) => match v.opt_str() {
                    Some(s) if !s.is_empty() => Some(s),
                    _ => { send_err(&mut stream, "400 Bad Request", "model must be non-empty string"); continue; }
                },
            };
            let explicit_deslop = match j.get("deslop") {
                None => None,
                Some(v) => match v.opt_bool() {
                    Some(b) => Some(b),
                    None => { send_err(&mut stream, "400 Bad Request", "deslop must be boolean"); continue; }
                },
            };
            let explicit_cart = match j.get("cartridge") {
                None => None,
                Some(v) => match v.opt_str() {
                    Some(s) if !s.is_empty() => Some(s),
                    _ => { send_err(&mut stream, "400 Bad Request", "cartridge must be non-empty string"); continue; }
                },
            };
            let explicit_sess = match j.get("session") {
                None => None,
                Some(v) => match v.opt_str() {
                    Some(s) if !s.is_empty() => Some(s),
                    _ => { send_err(&mut stream, "400 Bad Request", "session must be non-empty string"); continue; }
                },
            };
            let route = match resolve_route(req_model, explicit_deslop, explicit_cart, explicit_sess) {
                Ok(r) => r,
                Err(e) => { send_err(&mut stream, "400 Bad Request", &e); continue; }
            };
            let deslop = matches!(route, Route::Deslop);
            let adapter = match j.get("adapter") {
                None => matches!(route, Route::Cartridge(_)) && eng.lora_loaded,
                Some(v) => match v.opt_bool() {
                    Some(b) => b,
                    None => { send_err(&mut stream, "400 Bad Request", "adapter must be boolean"); continue; }
                },
            };
            if adapter && !eng.lora_loaded {
                send_err(&mut stream, "400 Bad Request", "adapter=true requested but no .dorylora is loaded");
                continue;
            }
            let spec_req = match j.get("spec_lookup") {
                None => deslop || eng.draft_loaded,
                Some(v) => match v.opt_bool() {
                    Some(b) => b,
                    None => { send_err(&mut stream, "400 Bad Request", "spec_lookup must be boolean"); continue; }
                },
            };
            let req_seed = match j.get("seed") {
                None | Some(JVal::Null) => next_request_seed(),
                Some(v) => match v.opt_u64() {
                    Some(s) => s,
                    None => { send_err(&mut stream, "400 Bad Request", "seed must be non-negative integer"); continue; }
                },
            };

            // Validate and tokenize prompt BEFORE touching mount cache or GPU state!
            // User/assistant message content is encoded with parse_special=false so literal
            // strings like "<think>" or "<|im_end|>" in prompts are never eaten as control tokens.
            let prompt_ids = if let Some(rp) = j.get("raw_prompt").and_then(|v| v.opt_str()).filter(|s| !s.is_empty()) {
                tok.encode(rp, true)
            } else {
                let Some(msgs) = j.get("messages").and_then(|v| v.opt_arr()) else {
                    send_err(&mut stream, "400 Bad Request", "array field 'messages' or string 'raw_prompt' required");
                    continue;
                };
                let mut parsed_msgs: Vec<(&str, &str)> = Vec::with_capacity(msgs.len());
                let mut has_sys = false;
                let mut bad_msg = false;
                for msg in msgs {
                    let Some(role) = msg.get("role").and_then(|v| v.opt_str()) else { bad_msg = true; break; };
                    let Some(content) = msg.get("content").and_then(|v| v.opt_str()) else { bad_msg = true; break; };
                    if role == "system" { has_sys = true; }
                    parsed_msgs.push((role, content));
                }
                if bad_msg || parsed_msgs.is_empty() {
                    send_err(&mut stream, "400 Bad Request", "each message must have string 'role' and 'content'");
                    continue;
                }
                let mut ids = Vec::new();
                if !has_sys && matches!(route, Route::Bare | Route::Deslop) {
                    let sys = if deslop { DESLOP_SYSTEM } else { "You are a helpful assistant." };
                    append_chat_msg(&mut ids, tok, "system", sys);
                }
                for (role, content) in parsed_msgs {
                    append_chat_msg(&mut ids, tok, role, content);
                }
                ids.extend_from_slice(&tok.encode(
                    if thinking { "<|im_start|>assistant\n<think>\n" } else { "<|im_start|>assistant\n<think></think>" },
                    true,
                ));
                ids
            };

            eng.set_lora_enabled(adapter);

            let t_mount = Instant::now();
            match route {
                Route::Cartridge(cname) => {
                    let Some(cdir) = cart_dir else {
                        send_err(&mut stream, "403 Forbidden", "cartridge API disabled; start server with --cart-dir DIR");
                        continue;
                    };
                    let cpath = match resolve_safe_cart_path(cdir, cname) {
                        Ok(p) => p,
                        Err(e) => { send_err(&mut stream, "400 Bad Request", &e); continue; }
                    };
                    if let Err(e) = mounts.mount_cart(eng, &cpath, num_loops, adapter) {
                        send_err(&mut stream, "400 Bad Request", &e);
                        continue;
                    }
                }
                Route::Session(sname) => {
                    let Some(cdir) = cart_dir else {
                        send_err(&mut stream, "403 Forbidden", "session API disabled; start server with --cart-dir DIR");
                        continue;
                    };
                    let spath = match resolve_safe_session_path(cdir, sname) {
                        Ok(p) => p,
                        Err(e) => { send_err(&mut stream, "400 Bad Request", &e); continue; }
                    };
                    if let Err(e) = mounts.mount_session(eng, &spath, num_loops, adapter) {
                        send_err(&mut stream, "400 Bad Request", &e);
                        continue;
                    }
                }
                Route::Bare | Route::Deslop => {
                    eng.reset_all();
                }
            }
            let mount_ms = t_mount.elapsed().as_secs_f64() * 1000.0;
            let gen_res = if temp <= 0.0 && spec_req {
                try_generate_tokens_lookup_spec(eng, tok, &prompt_ids, num_loops, max_tokens, 15, false)
                    .map(|(g, p, d, _)| (g, p, d))
            } else {
                try_generate_tokens(eng, tok, &prompt_ids, num_loops, max_tokens, temp, top_k, top_p, min_p, req_seed, false)
            };
            match gen_res {
                Ok((gen_ids, pre_s, dec_s)) => {
                    let text = tok.decode(&gen_ids, true).trim().to_string();
                    let tok_s = if dec_s > 0.0 { gen_ids.len() as f64 / dec_s } else { 0.0 };
                    let resp_model = match route {
                        Route::Bare => "Marlin-4B-Dory".to_string(),
                        Route::Deslop => "dory:deslop".to_string(),
                        Route::Cartridge(c) => format!("cart:{c}"),
                        Route::Session(s) => format!("session:{s}"),
                    };
                    let resp = format!(
                        "{{\"id\":\"dory-1\",\"object\":\"chat.completion\",\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"mount_ms\":{:.2},\"prefill_ms\":{:.1},\"decode_tok_s\":{:.1},\"num_loops\":{},\"adapter\":{}}}}}",
                        json_escape(&resp_model), json_escape(&text), prompt_ids.len(), gen_ids.len(), mount_ms, pre_s * 1000.0, tok_s, num_loops, adapter
                    );
                    send_json(&mut stream, "200 OK", &resp);
                }
                Err(e) => send_err(&mut stream, "503 Service Unavailable", &e),
            }
            continue;
        }

        send_err(&mut stream, "404 Not Found", "not found");
    }
}
