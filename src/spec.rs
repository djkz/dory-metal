//! Zero-training DualSAM prompt/output suffix-automaton drafter + AdaptiveK controller
//! for speculative decoding in `dory-metal`.
//!
//! Security & Honesty Invariant (Astra §6.2):
//!   - `DualSamDrafter` indexes ONLY the current request's formatted prompt tokens and committed generated tokens.
//!   - Cartridge source documents are NEVER fed into `DualSamDrafter` (zero 0-KV memory leakage!).
//!   - Every drafted token is strictly verified against the target model's argmax.

use std::collections::HashMap;

struct SamState {
    len: usize,
    link: i32,
    next_pos: usize,      // index immediately following the latest occurrence
    prev_next_pos: usize, // fallback index with guaranteed continuation if `next_pos == tokens.len()`
    trans: HashMap<u32, usize>,
}

/// Linear-time incremental Suffix Automaton over `u32` token IDs.
pub struct TokenSam {
    states: Vec<SamState>,
    last: usize,
    tokens: Vec<u32>,
}

impl TokenSam {
    pub fn new() -> Self {
        Self {
            states: vec![SamState {
                len: 0,
                link: -1,
                next_pos: 0,
                prev_next_pos: usize::MAX,
                trans: HashMap::new(),
            }],
            last: 0,
            tokens: Vec::new(),
        }
    }

    pub fn push(&mut self, tok: u32) {
        let pos = self.tokens.len();
        self.tokens.push(tok);
        let cur = self.states.len();
        self.states.push(SamState {
            len: self.states[self.last].len + 1,
            link: 0,
            next_pos: pos + 1,
            prev_next_pos: usize::MAX,
            trans: HashMap::new(),
        });

        let mut p = self.last as i32;
        while p != -1 && !self.states[p as usize].trans.contains_key(&tok) {
            self.states[p as usize].trans.insert(tok, cur);
            p = self.states[p as usize].link;
        }
        if p == -1 {
            self.states[cur].link = 0;
        } else {
            let q = self.states[p as usize].trans[&tok];
            if self.states[p as usize].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
            } else {
                let clone = self.states.len();
                let q_trans = self.states[q].trans.clone();
                let q_link = self.states[q].link;
                let q_next_pos = self.states[q].next_pos;
                let q_prev_next_pos = self.states[q].prev_next_pos;
                self.states.push(SamState {
                    len: self.states[p as usize].len + 1,
                    link: q_link,
                    next_pos: q_next_pos,
                    prev_next_pos: q_prev_next_pos,
                    trans: q_trans,
                });
                while p != -1 && self.states[p as usize].trans.get(&tok) == Some(&q) {
                    self.states[p as usize].trans.insert(tok, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
        }
        // Propagate latest occurrence position up suffix-link hops, preserving prior valid continuation!
        let mut up = self.states[cur].link;
        let mut hops = 0usize;
        while up > 0 && hops < 8 {
            let st = &mut self.states[up as usize];
            if st.next_pos < pos + 1 {
                st.prev_next_pos = st.next_pos;
            }
            st.next_pos = pos + 1;
            up = st.link;
            hops += 1;
        }
        self.last = cur;
    }

    pub fn extend(&mut self, toks: &[u32]) {
        for &t in toks {
            self.push(t);
        }
    }

    /// Find the longest suffix of `tail` (bounded to last 32 tokens) present in this SAM,
    /// returning `(match_len, continuation_slice)` if `match_len >= min_match` and a continuation exists.
    pub fn match_suffix(&self, tail: &[u32], min_match: usize, max_draft: usize) -> Option<(usize, &[u32])> {
        if tail.len() < min_match || max_draft == 0 || self.tokens.is_empty() {
            return None;
        }
        let start = tail.len().saturating_sub(32);
        let window = &tail[start..];
        let mut cur = 0usize;
        let mut cur_len = 0usize;

        for &tok in window {
            while cur != 0 && !self.states[cur].trans.contains_key(&tok) {
                cur = self.states[cur].link as usize;
                cur_len = self.states[cur].len;
            }
            if let Some(&nxt) = self.states[cur].trans.get(&tok) {
                cur = nxt;
                cur_len += 1;
            } else {
                cur = 0;
                cur_len = 0;
            }
        }

        // Walk suffix links if current state ends right at the end of `tokens` (no continuation yet)
        let mut s = cur;
        let mut mlen = cur_len;
        while s != 0 && mlen >= min_match {
            let np = if self.states[s].next_pos < self.tokens.len() {
                self.states[s].next_pos
            } else {
                self.states[s].prev_next_pos
            };
            if np < self.tokens.len() {
                let end = (np + max_draft).min(self.tokens.len());
                if end > np {
                    return Some((mlen, &self.tokens[np..end]));
                }
            }
            let link = self.states[s].link;
            if link <= 0 {
                break;
            }
            s = link as usize;
            mlen = self.states[s].len;
        }
        None
    }
}

/// Dual Suffix Automaton drafter: indexes user prompt (`prompt_sam`) + committed generation (`gen_sam`).
pub struct DualSamDrafter {
    prompt_sam: TokenSam,
    gen_sam: TokenSam,
    tail: Vec<u32>,
    min_match: usize,
}

impl DualSamDrafter {
    pub fn new(prompt_ids: &[u32], min_match: usize) -> Self {
        let mut prompt_sam = TokenSam::new();
        prompt_sam.extend(prompt_ids);
        let tail_start = prompt_ids.len().saturating_sub(32);
        Self {
            prompt_sam,
            gen_sam: TokenSam::new(),
            tail: prompt_ids[tail_start..].to_vec(),
            min_match: min_match.max(1),
        }
    }

    pub fn observe_committed(&mut self, tok: u32) {
        self.gen_sam.push(tok);
        self.tail.push(tok);
        if self.tail.len() > 64 {
            let drain_n = self.tail.len() - 32;
            self.tail.drain(..drain_n);
        }
    }

    /// Propose up to `max_k` continuation tokens using the longest match across prompt + generated text.
    /// Includes `anchor_tok` at the end of the suffix query without mutating `tail` prematurely.
    pub fn propose(&self, anchor_tok: u32, max_k: usize) -> Vec<u32> {
        if max_k == 0 {
            return Vec::new();
        }
        let mut query = Vec::with_capacity(self.tail.len().min(31) + 1);
        let s = self.tail.len().saturating_sub(31);
        query.extend_from_slice(&self.tail[s..]);
        query.push(anchor_tok);

        let pm = self.prompt_sam.match_suffix(&query, self.min_match, max_k);
        let gm = self.gen_sam.match_suffix(&query, self.min_match, max_k);

        let chosen = match (pm, gm) {
            (Some((pl, ps)), Some((gl, gs))) => {
                // Prefer longer match; on ties prefer prompt (higher fidelity on deslop/edit tasks)
                if pl >= gl { Some(ps) } else { Some(gs) }
            }
            (Some((_, ps)), None) => Some(ps),
            (None, Some((_, gs))) => Some(gs),
            (None, None) => None,
        };
        chosen.map(|s| s.to_vec()).unwrap_or_default()
    }
}

/// Adaptive speculative draft length controller (never modifies target loop depth K!).
pub struct AdaptiveK {
    pub cur_k: usize,
    pub max_k: usize,
    pub ema_accept_rate: f64,
    pub rounds: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
}

impl AdaptiveK {
    pub fn new(init_k: usize, max_k: usize) -> Self {
        let clamped_max = max_k.clamp(1, 15);
        Self {
            cur_k: init_k.clamp(1, clamped_max),
            max_k: clamped_max,
            ema_accept_rate: 0.7,
            rounds: 0,
            total_drafted: 0,
            total_accepted: 0,
        }
    }

    pub fn record(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        self.rounds += 1;
        self.total_drafted += drafted;
        self.total_accepted += accepted;
        let rate = (accepted as f64) / (drafted as f64);
        self.ema_accept_rate = 0.7 * self.ema_accept_rate + 0.3 * rate;

        // Ladder over {1, 3, 7, 15} (corresponding to M = 2, 4, 8, 16!)
        if accepted == drafted && self.cur_k < self.max_k {
            self.cur_k = match self.cur_k {
                1 => 3,
                2..=3 => 7,
                _ => 15,
            }
            .min(self.max_k);
        } else if self.ema_accept_rate < 0.35 && self.cur_k > 1 {
            self.cur_k = match self.cur_k {
                8..=15 => 7,
                4..=7 => 3,
                _ => 1,
            };
        } else if self.ema_accept_rate > 0.75 && self.cur_k < self.max_k {
            self.cur_k = match self.cur_k {
                1 => 3,
                2..=3 => 7,
                _ => 15,
            }
            .min(self.max_k);
        }
    }
}
