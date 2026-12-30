//! `dory-metal`: Hand-fused Rust + Metal 4 inference & native fast-weight cartridge engine
//! for SimeronAI/Marlin-4B-Dory (Apple Silicon).

mod cartridge;
mod convert;
mod draft;
mod engine;
mod gguf;
mod metal;
mod server;
mod spec;
mod tokenizer;
mod unicode_tables;

use cartridge::{hex_digest, DoryCartridge, DorySession};
use convert::{convert_hf_to_gguf, parse_json};
use engine::DoryEngine;
use server::{generate_tokens, serve, try_generate_tokens_lookup_spec, DESLOP_SYSTEM};
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::Instant;
use tokenizer::Tokenizer;

fn usage() {
    eprintln!(
        "dory-metal — Rust + Metal 4 Engine & Native Fast-Weight Cartridge Runtime for Marlin-4B-Dory\n\n\
         COMMANDS:\n\
         \x20 convert --model-dir DIR --out FILE.gguf [--quant bf16|q8_0|q4k_fast]\n\
         \x20 run     --model FILE.gguf [--lora FILE.dorylora] [--draft FILE.dorydraft] [--cartridge FILE.dorycart | --session FILE.dorysession] [--loops K] [--think] [--temp T] [--max-tokens N] [--spec-lookup] [--system S] --prompt TEXT\n\
         \x20 deslop  --model FILE.gguf [--draft FILE.dorydraft] [--loops K] [--spec-lookup] (reads stdin, writes clean prose to stdout)\n\
         \x20 encode-cart --model FILE.gguf [--lora FILE.dorylora] --out FILE.dorycart [--loops K] (--text TEXT | --file PATH)\n\
         \x20 update-cart --model FILE.gguf [--lora FILE.dorylora] --in FILE.dorycart --out FILE.dorycart [--loops K] (--text TEXT | --file PATH)\n\
         \x20 save-session --model FILE.gguf [--lora FILE.dorylora] --out FILE.dorysession [--loops K] (--text TEXT | --file PATH)\n\
         \x20 serve   --model FILE.gguf [--lora FILE.dorylora] [--draft FILE.dorydraft] [--cart-dir DIR] [--host 127.0.0.1] [--port 8099] [--loops K]\n\
         \x20 parity       --model FILE.gguf --ref dory_parity_ref.json [--lora FILE.dorylora]\n\
         \x20 bench        --model FILE.gguf [--lora FILE.dorylora] [--loops K] [--prompt-toks N] [--gen-toks N]\n\
         \x20 bench-verify --model FILE.gguf [--lora FILE.dorylora] [--loops K] [--iters N]\n\
         \x20 bench-session --model FILE.gguf [--loops K] [--tokens N]\n\
         \x20 bench-draft  --model FILE.gguf --draft FILE.dorydraft [--lora FILE.dorylora] [--loops K]"
    );
}

fn arg_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].as_str())
}
fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn run_parity(model_path: &str, ref_path: &str, lora_path: Option<&Path>) {
    let ref_bytes = fs::read(ref_path).expect("failed to read parity ref JSON");
    let ref_j = parse_json(&ref_bytes);

    let mut eng = DoryEngine::load(model_path, lora_path);
    let tok = Tokenizer::load(&eng.gguf);

    println!("=== 1. TOKENIZER PARITY vs HF tokenizers ===");
    let mut tok_ok = 0usize;
    let tok_cases = ref_j.get("tok_ref").unwrap().as_arr();
    for (ci, case) in tok_cases.iter().enumerate() {
        let text = case.get("text").unwrap().as_str();
        let gold: Vec<u32> = case.get("ids").unwrap().as_arr().iter().map(|v| v.as_u64() as u32).collect();
        let got = tok.encode(text, true);
        if got == gold {
            tok_ok += 1;
        } else {
            println!("  [FAIL] tok case {ci}: len got={} gold={} | got={:?} gold={:?}", got.len(), gold.len(), &got[..got.len().min(12)], &gold[..gold.len().min(12)]);
        }
    }
    println!("  Tokenizer exact match: {tok_ok}/{}", tok_cases.len());

    let check_case = |eng: &mut DoryEngine, name: &str, cj: &convert::JVal, cart: Option<&DoryCartridge>| {
        let prompt_ids: Vec<u32> = cj.get("prompt_ids").unwrap().as_arr().iter().map(|v| v.as_u64() as u32).collect();
        let k = cj.get("num_loops").unwrap().as_u64() as usize;
        let gold_top = cj.get("top10").unwrap().as_arr();
        let gold_top1_id = gold_top[0].as_arr()[0].as_u64() as u32;
        let gold_top1_v = gold_top[0].as_arr()[1].as_f64() as f32;
        let gold_gen: Vec<u32> = cj.get("gen_ids").unwrap().as_arr().iter().map(|v| v.as_u64() as u32).collect();

        if let Some(c) = cart {
            eng.mount_cartridge(c, k, eng.lora_enabled).expect("mount_cartridge failed");
        } else {
            eng.reset_all();
        }
        let logits = eng.forward(&prompt_ids, k, true);
        let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            if v > bv { bv = v; bi = i; }
        }
        let top1_diff = (logits[gold_top1_id as usize] - gold_top1_v).abs();
        let mut max_top10_diff = 0f32;
        for entry in gold_top {
            let tid = entry.as_arr()[0].as_u64() as usize;
            let gv = entry.as_arr()[1].as_f64() as f32;
            max_top10_diff = max_top10_diff.max((logits[tid] - gv).abs());
        }

        // Greedy decode match
        let mut gen = Vec::new();
        let mut nxt = bi as u32;
        for _ in 0..gold_gen.len() {
            if tok.is_stop(nxt) { break; }
            gen.push(nxt);
            if gen.len() >= gold_gen.len() { break; }
            let l = eng.forward(&[nxt], k, true);
            let (mut ni, mut nv) = (0usize, f32::NEG_INFINITY);
            for (i, &v) in l.iter().enumerate() { if v > nv { nv = v; ni = i; } }
            nxt = ni as u32;
        }
        let match_toks = gen.iter().zip(gold_gen.iter()).filter(|(a, b)| a == b).count();
        println!(
            "  [{name}] K={k} | top1 got=({bi},{bv:.4}) gold=({gold_top1_id},{gold_top1_v:.4}) | top1_diff={top1_diff:.4} max_top10_diff={max_top10_diff:.4} | greedy={match_toks}/{} | text={:?}",
            gold_gen.len(), tok.decode(&gen, true)
        );
    };

    println!("\n=== 2. BARE BASE PARITY (K=2 & K=4) ===");
    eng.set_lora_enabled(false);
    check_case(&mut eng, "bare_k2", ref_j.get("bare_k2").unwrap(), None);
    check_case(&mut eng, "bare_k4", ref_j.get("bare_k4").unwrap(), None);

    println!("\n=== 3. CHUNKED PREFILL vs M=1 INCREMENTAL PARITY (Astra §4) ===");
    let p_ids: Vec<u32> = ref_j.get("bare_k2").unwrap().get("prompt_ids").unwrap().as_arr().iter().map(|v| v.as_u64() as u32).collect();
    eng.reset_all();
    let l_chunk: Vec<f32> = eng.forward(&p_ids, 2, true).to_vec();
    eng.reset_all();
    let mut l_inc = Vec::new();
    for (idx, &t) in p_ids.iter().enumerate() {
        let is_last = idx + 1 == p_ids.len();
        let l = eng.forward(&[t], 2, is_last);
        if is_last { l_inc = l.to_vec(); }
    }
    let max_ci_diff = l_chunk.iter().zip(l_inc.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let arg_c = l_chunk.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    let arg_i = l_inc.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    println!("  Chunked (M={}) vs Incremental (M=1): max_abs_diff={max_ci_diff:.5} | argmax chunk={arg_c} inc={arg_i}", p_ids.len());

    if eng.lora_loaded {
        println!("\n=== 4. INDEPENDENT HARD LORA BYPASS BITWISE LOGIT PARITY (K=2 & K=4) ===");
        // Compare an independently loaded base engine (ZERO LoRA loaded!) vs LoRA-loaded engine with lora_enabled=false!
        let mut base_eng = DoryEngine::load(model_path, None);
        for &k in &[2usize, 4usize] {
            base_eng.reset_all();
            let l_base: Vec<f32> = base_eng.forward(&p_ids, k, true).to_vec();
            eng.set_lora_enabled(false);
            eng.reset_all();
            let l_bypass: Vec<f32> = eng.forward(&p_ids, k, true).to_vec();
            let bit_mismatches = l_base.iter().zip(l_bypass.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let max_diff = l_base.iter().zip(l_bypass.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("  K={k} independent base vs LoRA-bypass: bit_mismatches={bit_mismatches}/{} max_abs_diff={max_diff:.9}", l_base.len());
            assert_eq!(bit_mismatches, 0, "Hard LoRA bypass is NOT bitwise identical at K={k}!");
        }
        drop(base_eng);

        println!("\n=== 5. SPLIT-K LONG-CONTEXT (>512t) ALIGNMENT & FINITENESS CHECK ===");
        eng.set_lora_enabled(false);
        eng.reset_all();
        let long_ids: Vec<u32> = (0..600).map(|i| 100 + (i as u32 % 500)).collect();
        let l_pre = eng.forward(&long_ids, 2, true).to_vec();
        let l_dec = eng.forward(&[42], 2, true).to_vec(); // k_end = 601 > 512 -> exercises k_dory_nope_sdpa_splitk!
        let all_finite = l_pre.iter().all(|v| v.is_finite()) && l_dec.iter().all(|v| v.is_finite());
        println!("  Split-K (k_end=601) finite={all_finite} | dec_top1={:.4}", l_dec.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
        assert!(all_finite, "Non-finite logits in Split-K decode!");

        println!("\n=== 6. M-1c ZERO-KV CARTRIDGE ENCODE -> SAVE -> RELOAD -> READOUT PARITY ===");
        eng.set_lora_enabled(true);
        eng.reset_all();
        let enc_ids: Vec<u32> = ref_j.get("cart_enc_ids").unwrap().as_arr().iter().map(|v| v.as_u64() as u32).collect();
        let _ = eng.forward(&enc_ids, 2, false);
        let cart = eng.export_cartridge(2, enc_ids.len() as u64);
        let tmp_cart = Path::new("/tmp/dory_parity_test.dorycart");
        let sha = cart.save(tmp_cart).expect("save cart");
        let reloaded = DoryCartridge::load(tmp_cart).expect("reload cart");
        let _ = fs::remove_file(tmp_cart);
        println!("  Saved & verified .dorycart v1 ({} slots, {:.2} MiB, sha256={}...)", reloaded.slot_ids.len(), (reloaded.states_bf16.len() * 2) as f64 / 1048576.0, &hex_digest(&sha)[..16]);

        // Compare slot Frobenius norms vs PyTorch!
        let gold_norms = ref_j.get("cart_slot_norms").unwrap().as_obj();
        let mut max_norm_rel = 0.0f64;
        for (si, &sid) in reloaded.slot_ids.iter().enumerate() {
            let eps = reloaded.elems_per_slot();
            let slice = &reloaded.states_bf16[si * eps..(si + 1) * eps];
            let sum_sq: f64 = slice.iter().map(|&b| { let f = cartridge::bf16_to_f32(b) as f64; f * f }).sum();
            let norm = sum_sq.sqrt();
            if let Some(gn) = gold_norms.get(&sid.to_string()) {
                let g = gn.as_f64();
                let rel = (norm - g).abs() / g.max(1e-6);
                if rel > max_norm_rel { max_norm_rel = rel; }
            }
        }
        println!("  34-slot GDP BF16 state Frobenius max_rel_err vs PyTorch = {max_norm_rel:.5}");
        check_case(&mut eng, "cart_k2_0kv", ref_j.get("cart_k2").unwrap(), Some(&reloaded));
    }
}

fn run_bench(model_path: &str, lora_path: Option<&Path>, loops: usize, prompt_n: usize, gen_n: usize) {
    let mut eng = DoryEngine::load(model_path, lora_path);
    if eng.lora_loaded { eng.set_lora_enabled(false); }
    let prompt: Vec<u32> = (0..prompt_n).map(|i| 100 + (i as u32 % 1000)).collect();

    // Warmup
    eng.reset_all();
    let _ = eng.forward(&prompt[..prompt_n.min(32)], loops, true);
    let _ = eng.forward(&[42], loops, true);

    // Measured prefill
    eng.reset_all();
    let t0 = Instant::now();
    let mut tok_id = eng.try_forward_greedy(&prompt, loops).expect("prefill failed");
    let pre_s = t0.elapsed().as_secs_f64();

    // Measured decode (zero-CPU-scan GPU argmax!)
    let t1 = Instant::now();
    for _ in 0..gen_n {
        tok_id = eng.try_forward_greedy(&[tok_id], loops).expect("decode failed");
    }
    let dec_s = t1.elapsed().as_secs_f64();
    let alloc_gib = eng.gpu.current_allocated_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "[bench] quant={} | K={loops} | prefill({prompt_n}t)={:.1} tok/s ({:.1} ms) | decode({gen_n}t)={:.1} tok/s ({:.2} ms/tok) | gpu_alloc={alloc_gib:.2} GiB",
        eng.quant_profile,
        prompt_n as f64 / pre_s,
        pre_s * 1000.0,
        gen_n as f64 / dec_s,
        dec_s * 1000.0 / gen_n as f64
    );
}

fn run_bench_verify(model_path: &str, lora_path: Option<&Path>, loops: usize, iters: usize) {
    let mut eng = DoryEngine::load(model_path, lora_path);
    if eng.lora_loaded { eng.set_lora_enabled(false); }
    let tok = Tokenizer::load(&eng.gguf);
    let prompt = tok.format_chat("Explain in one crisp paragraph why fast weights differ from KV cache.", "You are a helpful assistant.", false);

    println!("=== 1. ALL-ROW VERIFIER LATENCY (M = 1, 2, 4, 8, 16 | quant={} | K={loops}) ===", eng.quant_profile);
    let mut m1_ms = 0.0f64;
    for &m in &[1usize, 2, 4, 8, 16] {
        eng.reset_all();
        let _ = eng.try_forward(&prompt, loops, false).expect("prefill");
        let block: Vec<u32> = (0..m).map(|i| 100 + i as u32).collect();
        // Warmup
        for _ in 0..3 {
            let _ = eng.try_verify_chunk(&block, loops, true).expect("warmup verify");
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = eng.try_verify_chunk(&block, loops, true).expect("verify");
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        if m == 1 { m1_ms = ms; }
        let ratio = ms / m1_ms.max(1e-6);
        let peak_tps = (m as f64) * 1000.0 / ms;
        let el25_tps = (2.5f64.min(m as f64)) * 1000.0 / ms;
        let el40_tps = (4.0f64.min(m as f64)) * 1000.0 / ms;
        println!(
            "  M={m:2} | {ms:6.2} ms/call ({ratio:.2}x vs M=1) | peak(100%)={peak_tps:6.1} tok/s | E[L]=2.5->{el25_tps:5.1} | E[L]=4.0->{el40_tps:5.1}"
        );
    }

    println!("\n=== 2. ALL-ROW LOGIT & ARGMAX PARITY vs M=1 SCALAR (M = 2, 4, 8, 16) ===");
    eng.reset_all();
    let _ = eng.try_forward(&prompt, loops, false).expect("prefill");
    let snap_base = eng.snapshot_state(loops);
    // Generate 16 ground-truth scalar tokens + logits
    let mut scalar_in = Vec::with_capacity(16);
    let mut scalar_out = Vec::with_capacity(16);
    let mut scalar_logits = Vec::with_capacity(16);
    let mut cur = 279u32;
    for _ in 0..16 {
        scalar_in.push(cur);
        let l = eng.try_forward(&[cur], loops, true).expect("scalar").to_vec();
        let best = l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        scalar_logits.push(l);
        scalar_out.push(best);
        cur = best;
    }
    for &m in &[2usize, 4, 8, 16] {
        eng.restore_state(&snap_base);
        let got = eng.try_verify_chunk(&scalar_in[..m], loops, true).expect("verify parity");
        let mut max_abs = 0.0f32;
        let mut matches = 0usize;
        for r in 0..m {
            if got[r] == scalar_out[r] { matches += 1; }
            let row = eng.logits_row(r);
            for (a, b) in row.iter().zip(scalar_logits[r].iter()) {
                let d = (a - b).abs();
                if d > max_abs { max_abs = d; }
            }
        }
        println!("  M={m:2}: argmax_match={matches}/{m} | max_abs_logit_diff={max_abs:.5}");
        assert_eq!(matches, m, "All-row verify argmax mismatch at M={m}!");
    }

    println!("\n=== 3. TRANSACTIONAL SNAPSHOT ROLLBACK ORACLE vs 1-SLOT PING-PONG rs_replay ===");
    for &accept_k in &[0usize, 1, 2, 4, 7] {
        let mut drafts = scalar_out[..7].to_vec();
        if accept_k < 7 {
            drafts[accept_k] = (drafts[accept_k] + 17) % 10000;
        }
        eng.restore_state(&snap_base);
        let (em_snap, n_acc_s) = eng.verify_greedy_snapshot(scalar_in[0], &drafts, loops).expect("oracle");
        let snap_pre_scalar = eng.snapshot_state(loops);
        let next_snap = eng.try_forward_greedy(&[*em_snap.last().unwrap()], loops).expect("snap next");
        let snap_after = eng.snapshot_state(loops);

        eng.restore_state(&snap_base);
        let (em_rs, n_acc_r) = eng.verify_greedy_rs_replay(scalar_in[0], &drafts, loops).expect("rs_replay");
        // Chain a second rs_replay round with a forced miss, then transition seamlessly to scalar!
        let bad_drafts = [1u32, 2u32, 3u32];
        let (em_rs2, n_acc_r2) = eng.verify_greedy_rs_replay(*em_rs.last().unwrap(), &bad_drafts, loops).expect("rs_replay round2");
        assert_eq!(n_acc_s, accept_k, "oracle expected {accept_k}, got {n_acc_s}");
        assert_eq!(n_acc_r, accept_k, "rs_replay expected {accept_k}, got {n_acc_r}");
        assert_eq!(em_snap, scalar_out[..=accept_k]);
        assert_eq!(em_rs, em_snap, "rs_replay emitted mismatch at accept_k={accept_k}!");
        assert_eq!(em_rs2[0], next_snap, "rs_replay round2 mismatch vs snapshot oracle at accept_k={accept_k}!");
        assert_eq!(next_snap, scalar_out[accept_k + 1]);
        // Explicitly test immediate standalone `flush_pending_gdp()` state BEFORE any follow-on forward!
        eng.restore_state(&snap_base);
        let _ = eng.verify_greedy_rs_replay(scalar_in[0], &drafts, loops).expect("rs_replay flush");
        eng.flush_pending_gdp().expect("standalone flush_pending_gdp");
        let rs_flushed = eng.snapshot_state(loops);
        assert_eq!(rs_flushed.pos, snap_pre_scalar.pos);
        let flush_ssm_bits = snap_pre_scalar.gdp_ssm.iter().zip(rs_flushed.gdp_ssm.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let flush_conv_bits = snap_pre_scalar.gdp_conv.iter().zip(rs_flushed.gdp_conv.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let flush_ssm_max = snap_pre_scalar.gdp_ssm.iter().zip(rs_flushed.gdp_ssm.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let flush_conv_max = snap_pre_scalar.gdp_conv.iter().zip(rs_flushed.gdp_conv.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        if accept_k == 7 || accept_k == 4 {
            assert_eq!(flush_conv_bits, 0, "immediate standalone flush conv_state bit drift at accept_k={accept_k}!");
            assert_eq!(flush_ssm_bits, 0, "immediate standalone flush ssm_state bit drift at accept_k={accept_k}!");
        } else {
            assert!(flush_conv_max < 0.05 && flush_ssm_max < 0.05);
        }

        let next_rs_scalar = eng.try_forward_greedy(&[*em_rs.last().unwrap()], loops).expect("rs->scalar");
        let rs_after = eng.snapshot_state(loops);
        let ssm_max_diff = snap_after.gdp_ssm.iter().zip(rs_after.gdp_ssm.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let conv_max_diff = snap_after.gdp_conv.iter().zip(rs_after.gdp_conv.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let ssm_bit_diff = snap_after.gdp_ssm.iter().zip(rs_after.gdp_ssm.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let conv_bit_diff = snap_after.gdp_conv.iter().zip(rs_after.gdp_conv.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(next_rs_scalar, next_snap);
        if accept_k == 7 || accept_k == 4 {
            assert_eq!(conv_bit_diff, 0, "rs_replay conv_state bit drift vs oracle at accept_k={accept_k}!");
            assert_eq!(ssm_bit_diff, 0, "rs_replay ssm_state bit drift vs oracle at accept_k={accept_k}!");
        } else {
            assert!(conv_max_diff < 0.05, "rs_replay conv_state drifted too far ({conv_max_diff}) at accept_k={accept_k}!");
            assert!(ssm_max_diff < 0.05, "rs_replay ssm_state drifted too far ({ssm_max_diff}) at accept_k={accept_k}!");
        }
        let label = if flush_ssm_bits == 0 && flush_conv_bits == 0 && ssm_bit_diff == 0 && conv_bit_diff == 0 {
            "BIT-EXACT"
        } else {
            "NA-vs-FP32"
        };
        println!(
            "  accept_k={accept_k}/7 -> emitted={} tok | {label} (flush_bits={flush_ssm_bits}/{flush_conv_bits}, round2_acc={n_acc_r2}, ssm_max={ssm_max_diff:.5}, conv_max={conv_max_diff:.5})",
            em_rs.len()
        );
    }

    println!("\n=== 3B. DUALSAM ZERO-TRAINING PROMPT LOOKUP LOSS-LESSNESS & DESLOP SPEEDUP ===");
    let slop_sample = "In today's fast-paced world, let's delve into how our Marlin-4B-Dory architecture achieves 127.1 tok/s on Q4_K_TURBO and 83.4 tok/s on Q8_0 on an Apple M5 Max. It is not just an engine, it is a game-changer and a testament to Householder-3 Gated DeltaProduct fast weights combined with 6 NoPE attention layers and 12.75 MiB zero-KV cartridges that preserve 50/50 IDK abstention and 0/131,072 Hard LoRA Bypass bit drift.";
    let deslop_ids = tok.format_chat(slop_sample, DESLOP_SYSTEM, false);
    eng.reset_all();
    let (base_out, _, base_dec_s) = generate_tokens(&mut eng, &tok, &deslop_ids, loops, Some(128), 0.0, 40, 0.95, 0.05, 42, false);
    eng.reset_all();
    let (spec_out, _, spec_dec_s, st) = try_generate_tokens_lookup_spec(&mut eng, &tok, &deslop_ids, loops, Some(128), 15, false).expect("lookup spec");
    let base_tps = base_out.len() as f64 / base_dec_s.max(1e-6);
    let spec_tps = spec_out.len() as f64 / spec_dec_s.max(1e-6);
    let exact_same = base_out == spec_out;
    println!(
        "  deslop ({}t): base={base_tps:.1} tok/s | DualSAM+rs_replay={spec_tps:.1} tok/s ({:.2}x) | rounds={} scalar={} accepted={}/{} | exact_match={exact_same}",
        base_out.len(),
        spec_tps / base_tps.max(1e-6),
        st.spec_rounds, st.scalar_steps, st.total_accepted, st.total_drafted
    );
    assert!(exact_same, "DualSAM+rs_replay output differed from scalar greedy!");

    println!("\n=== 4. BOUNDARY TESTS: Split-K (128/129) & KV-Grow (2048/2049) AT M=4 & M=8 ===");
    for &boundary in &[126usize, 2045usize] {
        let prefix: Vec<u32> = (0..boundary).map(|i| 100 + (i as u32 % 500)).collect();
        eng.reset_all();
        let _ = eng.try_forward(&prefix, loops, false).expect("prefix");
        let snap_b = eng.snapshot_state(loops);
        let mut gold = Vec::new();
        let mut c = 42u32;
        let mut seq = Vec::new();
        for _ in 0..8 {
            seq.push(c);
            c = eng.try_forward_greedy(&[c], loops).expect("b_scalar");
            gold.push(c);
        }
        eng.restore_state(&snap_b);
        let got = eng.try_verify_chunk(&seq, loops, true).expect("b_verify");
        let ok = got.iter().zip(gold.iter()).filter(|(a, b)| a == b).count();
        println!("  pos={boundary}..{} (M=8 crossing boundary): argmax_match={ok}/8, kv_cap={}", boundary + 8, eng.kv_cap);
        assert_eq!(ok, 8, "boundary verify mismatch at pos={boundary}!");
    }

    if eng.lora_loaded {
        println!("\n=== 5. HARD LORA BYPASS BIT-EXACTNESS AT M=4, 8, 16 ===");
        let mut base_eng = DoryEngine::load(model_path, None);
        eng.set_lora_enabled(false);
        for &m in &[4usize, 8, 16] {
            let block: Vec<u32> = (0..m).map(|i| 200 + i as u32).collect();
            base_eng.reset_all();
            let _ = base_eng.try_verify_chunk(&block, loops, true).expect("base verify");
            eng.reset_all();
            let _ = eng.try_verify_chunk(&block, loops, true).expect("bypass verify");
            let mut bits_bad = 0usize;
            for r in 0..m {
                bits_bad += base_eng.logits_row(r).iter().zip(eng.logits_row(r).iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
            }
            println!("  M={m:2}: hard-bypass bit_mismatches={bits_bad}/{}", m * engine::VOCAB);
            assert_eq!(bits_bad, 0, "Hard bypass bit drift at M={m}!");
        }
    }
}

fn run_bench_session(model_path: &str, loops: usize, n_tokens: usize) {
    let mut eng = DoryEngine::load(model_path, None);
    let tok = Tokenizer::load(&eng.gguf);

    println!("=== 1. .dorysession v1 BIT-EXACT NOPE KV MOUNT ({n_tokens} tokens | quant={} | K={loops}) ===", eng.quant_profile);
    let prefix: Vec<u32> = (0..n_tokens).map(|i| 120 + (i as u32 % 800)).collect();
    eng.reset_all();
    let t_cold = Instant::now();
    let _ = eng.try_forward(&prefix, loops, false).expect("cold prefill");
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    let gold_logits = eng.try_forward(&[42], loops, true).expect("gold next").to_vec();

    // Re-prefill prefix cleanly to save exact pre-query session
    eng.reset_all();
    let _ = eng.try_forward(&prefix, loops, false).expect("prefill for save");
    let tmp_path = Path::new("/tmp/dory_bench_session.dorysession");
    let t_save = Instant::now();
    let sess = eng.export_session(loops);
    let sha = sess.save(tmp_path).expect("save session");
    let save_ms = t_save.elapsed().as_secs_f64() * 1000.0;
    let fsize_mb = fs::metadata(tmp_path).unwrap().len() as f64 / (1024.0 * 1024.0);

    // Reload from NVMe & mount!
    eng.reset_all();
    let t_load = Instant::now();
    let loaded = DorySession::load(tmp_path).expect("load session");
    eng.mount_session(&loaded, loops, false).expect("mount session");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let _ = fs::remove_file(tmp_path);

    let mount_logits = eng.try_forward(&[42], loops, true).expect("mount next").to_vec();
    let bit_diff = gold_logits.iter().zip(mount_logits.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let max_diff = gold_logits.iter().zip(mount_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!(
        "  file={fsize_mb:.1} MiB | cold_prefill={cold_ms:.1} ms | save={save_ms:.1} ms | nvme_reload+mount={load_ms:.1} ms ({:.1}x faster!) | bit_diff={bit_diff}/{} max_diff={max_diff:.9} | sha={}...",
        cold_ms / load_ms.max(1e-6), engine::VOCAB, &hex_digest(&sha)[..12]
    );
    assert_eq!(bit_diff, 0, ".dorysession reload is NOT bit-exact!");

    println!("\n=== 2. 5-MINUTE FALSIFIER: INDEPENDENT PER-FILE ZERO-ROPE KV SPLICE + DELTA-CENTERED GDP ===");
    let file_a = "<|im_start|>system\nAnswer strictly from the provided project files. If a fact is not in the files, reply exactly <IDK>.<|im_end|>\n<|im_start|>user\n[FILE: alpha_config.toml]\nservice_name = \"CobaltRouter\"\napi_port = 8447\nprimary_owner = \"Elena Vance\"\nbackup_region = \"us-west-9\"\n";
    let file_b = "[FILE: beta_topology.toml]\nupstream_host = \"CobaltRouter\"\ncache_engine = \"VortexKV\"\nmax_shards = 19\noncall_pager = \"Devon Park\"\n";

    // Ground truth joint prefill (A + B)
    let joint_str = format!("{file_a}{file_b}");
    let joint_ids = tok.encode(&joint_str, true);
    eng.reset_all();
    let _ = eng.try_forward(&joint_ids, loops, false).expect("joint prefill");
    let sess_joint = eng.export_session(loops);

    // Independent per-file prefills (ZERO cross-file attention!)
    let ids_a = tok.encode(file_a, true);
    let ids_b = tok.encode(file_b, true);
    eng.reset_all();
    let _ = eng.try_forward(&ids_a, loops, false).expect("prefill A");
    let sess_a = eng.export_session(loops);
    eng.reset_all();
    let _ = eng.try_forward(&ids_b, loops, false).expect("prefill B");
    let sess_b = eng.export_session(loops);

    let qa = [
        ("FileA-port", "What is api_port in alpha_config.toml? Reply with just the value.", "8447"),
        ("FileA-owner", "Who is primary_owner in alpha_config.toml? Reply with just the name.", "Elena Vance"),
        ("FileA-region", "What is backup_region in alpha_config.toml? Reply with just the value.", "us-west-9"),
        ("FileB-cache", "What is cache_engine in beta_topology.toml? Reply with just the value.", "VortexKV"),
        ("FileB-shards", "What is max_shards in beta_topology.toml? Reply with just the number.", "19"),
        ("FileB-pager", "Who is oncall_pager in beta_topology.toml? Reply with just the name.", "Devon Park"),
        ("2Hop-AB", "Which port does upstream_host from beta_topology.toml listen on according to alpha_config.toml? Reply with just the number.", "8447"),
        ("IDK-Absent", "What is the redis_password in the project files? If absent, reply exactly <IDK>.", "<IDK>"),
    ];

    let mut run_qa = |label: &str, mode: u8| {
        let mut ok = 0usize;
        for (name, q, gold) in qa {
            if mode == 0 {
                eng.mount_session(&sess_joint, loops, false).expect("mount joint");
            } else {
                eng.mount_spliced_sessions(&[&sess_a, &sess_b], None, loops, false).expect("mount spliced");
            }
            let q_ids = tok.encode(&format!("Question: {q}<|im_end|>\n<|im_start|>assistant\n<think></think>"), true);
            let (gen, _, _) = generate_tokens(&mut eng, &tok, &q_ids, loops, Some(24), 0.0, 40, 0.95, 0.05, 42, false);
            let ans = tok.decode(&gen, true).trim().to_string();
            let hit = ans.contains(gold);
            if hit { ok += 1; }
            println!("  [{label:7}] {name:12}: hit={hit:<5} | ans={ans:?} (gold={gold:?})");
        }
        println!("  ==> [{label}] EXACT SCORE: {ok}/{}\n", qa.len());
    };
    run_qa("JOINT", 0);
    run_qa("SPLICED", 1);
}

fn run_bench_draft(model_path: &str, draft_path: &Path, lora_path: Option<&Path>, loops: usize) {
    let mut eng = DoryEngine::load(model_path, lora_path);
    let dsha = eng.load_drafter(draft_path).expect("load .dorydraft");
    let tok = Tokenizer::load(&eng.gguf);
    println!(
        "=== DORY DRAFT V1 METAL 4 END-TO-END BENCHMARK (quant={} | K={loops} | draft_sha={}...) ===",
        eng.quant_profile, &hex_digest(&dsha)[..12]
    );

    // 1. Raw drafter forward + shared lm_head latency
    eng.reset_all();
    let warm = tok.format_chat("Explain how neural accelerators speed up matrix multiplication.", "You are a helpful assistant.", false);
    let first = eng.try_forward_greedy(&warm, loops).expect("prefill");
    let _ = eng.draft_propose(first, 7).expect("warmup draft");
    let t0 = Instant::now();
    let iters = 30usize;
    for _ in 0..iters {
        let _ = eng.draft_propose(first, 7).expect("draft");
    }
    let draft_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    println!("  Raw DoryDraftV1 (7 tokens + shared lm_head + argmax): {draft_ms:.2} ms/call");

    // 2. End-to-end lossless speedup across 3 diverse bare prompts (zero prompt-copy bias!)
    let prompts = [
        ("Prose", "Explain in two crisp paragraphs why fast-weight linear recurrence complements full attention without RoPE."),
        ("Code", "Write a concise Python function implementing a binary heap priority queue with push, pop, and peek."),
        ("Deslop", "In today's fast-paced world, let's delve into how Marlin-4B-Dory achieves 127 tok/s on Q4_K_TURBO and 83 tok/s on Q8_0 on an Apple M5 Max. It is not just an engine, it is a game-changer and a testament to Householder-3 GDP fast weights and 12.75 MiB zero-KV cartridges."),
    ];
    for (name, p) in prompts {
        let sys = if name == "Deslop" { DESLOP_SYSTEM } else { "You are a helpful assistant." };
        let ids = tok.format_chat(p, sys, false);
        eng.set_lora_enabled(false);
        eng.reset_all();
        let (base_out, _, base_s) = generate_tokens(&mut eng, &tok, &ids, loops, Some(128), 0.0, 40, 0.95, 0.05, 42, false);
        eng.reset_all();
        let (spec_out, _, spec_s, st) = try_generate_tokens_lookup_spec(&mut eng, &tok, &ids, loops, Some(128), 15, false).expect("draft spec");
        let base_tps = base_out.len() as f64 / base_s.max(1e-6);
        let spec_tps = spec_out.len() as f64 / spec_s.max(1e-6);
        let el = if st.spec_rounds > 0 { (st.total_accepted + st.spec_rounds) as f64 / (st.spec_rounds as f64) } else { 1.0 };
        let exact = base_out == spec_out;
        println!(
            "  [{name:6}] ({:3}t): base={base_tps:5.1} tok/s | spec={spec_tps:5.1} tok/s ({:.2}x) | E[L]={el:.2} (acc={}/{} in {}r, scalar={}) | exact_match={exact}",
            base_out.len(), spec_tps / base_tps.max(1e-6), st.total_accepted, st.total_drafted, st.spec_rounds, st.scalar_steps
        );
        assert!(exact, "DoryDraftV1 speculative output differed from scalar greedy on {name}!");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        usage();
        return;
    }
    match args[1].as_str() {
        "convert" => {
            let mdir = arg_val(&args, "--model-dir").expect("--model-dir required");
            let out = arg_val(&args, "--out").expect("--out required");
            let quant = arg_val(&args, "--quant").unwrap_or("q8_0");
            convert_hf_to_gguf(Path::new(mdir), Path::new(out), quant).expect("convert failed");
        }
        "parity" => {
            let model = arg_val(&args, "--model").expect("--model required");
            let rpath = arg_val(&args, "--ref").expect("--ref required");
            let lora = arg_val(&args, "--lora").map(Path::new);
            run_parity(model, rpath, lora);
        }
        "bench" => {
            let model = arg_val(&args, "--model").expect("--model required");
            let lora = arg_val(&args, "--lora").map(Path::new);
            let loops: usize = arg_val(&args, "--loops").and_then(|s| s.parse().ok()).unwrap_or(2);
            let pn: usize = arg_val(&args, "--prompt-toks").and_then(|s| s.parse().ok()).unwrap_or(256);
            let gn: usize = arg_val(&args, "--gen-toks").and_then(|s| s.parse().ok()).unwrap_or(128);
            run_bench(model, lora, loops, pn, gn);
            if has_flag(&args, "--profile") {
                let mut eng = DoryEngine::load(model, lora);
                eng.profile_decode(loops, 16);
            }
        }
        "bench-verify" => {
            let model = arg_val(&args, "--model").expect("--model required");
            let lora = arg_val(&args, "--lora").map(Path::new);
            let loops: usize = arg_val(&args, "--loops").and_then(|s| s.parse().ok()).unwrap_or(2);
            let iters: usize = arg_val(&args, "--iters").and_then(|s| s.parse().ok()).unwrap_or(20);
            run_bench_verify(model, lora, loops, iters);
        }
        "bench-session" => {
            let model = arg_val(&args, "--model").expect("--model required");
            let loops: usize = arg_val(&args, "--loops").and_then(|s| s.parse().ok()).unwrap_or(2);
            let n_toks: usize = arg_val(&args, "--tokens").and_then(|s| s.parse().ok()).unwrap_or(4096);
            run_bench_session(model, loops, n_toks);
        }
        "bench-draft" => {
            let model = arg_val(&args, "--model").expect("--model required");
            let draft = arg_val(&args, "--draft").expect("--draft required");
            let lora = arg_val(&args, "--lora").map(Path::new);
            let loops: usize = arg_val(&args, "--loops").and_then(|s| s.parse().ok()).unwrap_or(2);
            run_bench_draft(model, Path::new(draft), lora, loops);
        }
        "save-session" => {
            let model = arg_val(&args, "--model").expect("--model required");
            let lora = arg_val(&args, "--lora").map(Path::new);
            let out = arg_val(&args, "--out").expect("--out required");
            let loops: usize = arg_val(&args, "--loops").and_then(|s| s.parse().ok()).unwrap_or(2);
            let text = if let Some(t) = arg_val(&args, "--text") {
                t.to_string()
            } else if let Some(fp) = arg_val(&args, "--file") {
                fs::read_to_string(fp).expect("read --file")
            } else {
                let mut s = String::new();
                io::stdin().read_to_string(&mut s).expect("read stdin");
                s
            };
            let mut eng = DoryEngine::load(model, lora);
            let tok = Tokenizer::load(&eng.gguf);
            if eng.lora_loaded { eng.set_lora_enabled(has_flag(&args, "--adapter")); }
            eng.reset_all();
            let ids = tok.encode(&text, true);
            let t0 = Instant::now();
            let _ = eng.forward(&ids, loops, false);
            let sess = eng.export_session(loops);
            let sha = sess.save(Path::new(out)).expect("save session");
            let fsize_mb = fs::metadata(out).unwrap().len() as f64 / (1024.0 * 1024.0);
            eprintln!(
                "[OK] save-session {} ({} tokens, {:.1} MiB, {:.1} ms, sha256={}...)",
                out, ids.len(), fsize_mb, t0.elapsed().as_secs_f64() * 1000.0, &hex_digest(&sha)[..16]
            );
        }
        "encode-cart" | "update-cart" => {
            let model = arg_val(&args, "--model").expect("--model required");
            let lora = arg_val(&args, "--lora").map(Path::new);
            let out = arg_val(&args, "--out").expect("--out required");
            let loops: usize = arg_val(&args, "--loops").and_then(|s| s.parse().ok()).unwrap_or(2);
            let text = if let Some(t) = arg_val(&args, "--text") {
                t.to_string()
            } else if let Some(fp) = arg_val(&args, "--file") {
                fs::read_to_string(fp).expect("read --file")
            } else {
                let mut s = String::new();
                io::stdin().read_to_string(&mut s).expect("read stdin");
                s
            };
            let mut eng = DoryEngine::load(model, lora);
            let tok = Tokenizer::load(&eng.gguf);
            if eng.lora_loaded { eng.set_lora_enabled(true); }
            let mut prev_tokens: u64 = 0;
            if args[1] == "update-cart" {
                let inp = arg_val(&args, "--in").unwrap_or(out);
                let cart = DoryCartridge::load(Path::new(inp)).expect("load --in cartridge");
                prev_tokens = cart.meta.n_tokens_encoded;
                eng.mount_cartridge(&cart, loops, eng.lora_enabled).expect("mount --in cartridge");
            } else {
                eng.reset_all();
            }
            let raw = has_flag(&args, "--raw");
            let ids = if raw {
                tok.encode(&text, true)
            } else {
                let s = format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think></think>Stored.<|im_end|>\n");
                tok.encode(&s, true)
            };
            let t0 = Instant::now();
            let _ = eng.forward(&ids, loops, false);
            let cart = eng.export_cartridge(loops, prev_tokens.saturating_add(ids.len() as u64));
            let sha = cart.save(Path::new(out)).expect("save cartridge");
            eprintln!(
                "[OK] {} {} ({} slots, {} tokens, {:.1} ms, sha256={}...)",
                args[1], out, cart.slot_ids.len(), ids.len(), t0.elapsed().as_secs_f64() * 1000.0, &hex_digest(&sha)[..16]
            );
        }
        "deslop" => {
            let model = arg_val(&args, "--model").expect("--model required");
            let draft_path = arg_val(&args, "--draft").map(Path::new);
            let loops: usize = arg_val(&args, "--loops").and_then(|s| s.parse().ok()).unwrap_or(2);
            let spec_lookup = has_flag(&args, "--spec-lookup") || draft_path.is_some();
            let mut input = String::new();
            io::stdin().read_to_string(&mut input).expect("read stdin");
            let mut eng = DoryEngine::load(model, None);
            if let Some(dp) = draft_path {
                let _ = eng.load_drafter(dp).expect("load .dorydraft");
            }
            let tok = Tokenizer::load(&eng.gguf);
            let ids = tok.format_chat(&input, DESLOP_SYSTEM, false);
            let max_draft_k = if has_flag(&args, "--exact-verify") { 3 } else { 15 };
            if spec_lookup {
                let _ = try_generate_tokens_lookup_spec(&mut eng, &tok, &ids, loops, None, max_draft_k, true).expect("deslop spec");
            } else {
                let _ = generate_tokens(&mut eng, &tok, &ids, loops, None, 0.0, 40, 0.95, 0.05, 42, true);
            }
        }
        "run" => {
            let model = arg_val(&args, "--model").expect("--model required");
            let lora = arg_val(&args, "--lora").map(Path::new);
            let draft_path = arg_val(&args, "--draft").map(Path::new);
            let cart_path = arg_val(&args, "--cartridge").map(Path::new);
            let sess_path = arg_val(&args, "--session").map(Path::new);
            let loops: usize = arg_val(&args, "--loops").and_then(|s| s.parse().ok()).unwrap_or(2);
            let temp: f32 = arg_val(&args, "--temp").and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let max_tokens: Option<usize> = arg_val(&args, "--max-tokens").and_then(|s| s.parse().ok());
            let think = has_flag(&args, "--think");
            let spec_lookup = has_flag(&args, "--spec-lookup") || draft_path.is_some();
            let prompt = arg_val(&args, "--prompt").expect("--prompt required");
            let system = arg_val(&args, "--system").unwrap_or(if cart_path.is_some() {
                "Answer strictly from mounted memory."
            } else {
                "You are a helpful assistant."
            });
            let mut eng = DoryEngine::load(model, lora);
            if let Some(dp) = draft_path {
                let dsha = eng.load_drafter(dp).expect("load .dorydraft");
                eprintln!("[dory-metal] loaded DoryDraftV1 {} (sha256={}...)", dp.display(), &hex_digest(&dsha)[..12]);
            }
            let tok = Tokenizer::load(&eng.gguf);
            if let Some(sp) = sess_path {
                let use_lora = eng.lora_loaded && has_flag(&args, "--adapter");
                eng.set_lora_enabled(use_lora);
                let sess = DorySession::load(sp).expect("load session");
                eng.mount_session(&sess, loops, use_lora).expect("mount session");
            } else if let Some(cp) = cart_path {
                if eng.lora_loaded { eng.set_lora_enabled(true); }
                let cart = DoryCartridge::load(cp).expect("load cartridge");
                eng.mount_cartridge(&cart, loops, eng.lora_enabled).expect("mount cartridge");
            } else {
                eng.set_lora_enabled(false);
            }
            let ids = if has_flag(&args, "--raw") {
                tok.encode(prompt, true)
            } else if sess_path.is_some() || (cart_path.is_some() && arg_val(&args, "--system").is_none()) {
                let think_tag = if think { "<think>\n" } else { "<think></think>" };
                tok.encode(&format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{think_tag}"), true)
            } else {
                tok.format_chat(prompt, system, think)
            };
            let max_draft_k = if has_flag(&args, "--exact-verify") { 3 } else { 15 };
            if spec_lookup && temp <= 0.0 {
                let (gen, pre_s, dec_s, st) = try_generate_tokens_lookup_spec(&mut eng, &tok, &ids, loops, max_tokens, max_draft_k, true).expect("run spec");
                let _ = io::stderr().write_all(format!(
                    "[dory-metal] K={loops} | prompt={}t ({:.1} ms) | gen={}t ({:.1} tok/s | spec_lookup acc={}/{} rounds={})\n",
                    ids.len(), pre_s * 1000.0, gen.len(), gen.len() as f64 / dec_s.max(1e-6),
                    st.total_accepted, st.total_drafted, st.spec_rounds
                ).as_bytes());
            } else {
                let (gen, pre_s, dec_s) = generate_tokens(&mut eng, &tok, &ids, loops, max_tokens, temp, 40, 0.95, 0.05, 42, true);
                let _ = io::stderr().write_all(format!(
                    "[dory-metal] K={loops} | prompt={}t ({:.1} ms) | gen={}t ({:.1} tok/s)\n",
                    ids.len(), pre_s * 1000.0, gen.len(), gen.len() as f64 / dec_s.max(1e-6)
                ).as_bytes());
            }
        }
        "serve" => {
            let model = arg_val(&args, "--model").expect("--model required");
            let lora = arg_val(&args, "--lora").map(Path::new);
            let draft_path = arg_val(&args, "--draft").map(Path::new);
            let cart_dir = arg_val(&args, "--cart-dir").map(Path::new);
            let host = arg_val(&args, "--host").unwrap_or("127.0.0.1");
            let port: u16 = arg_val(&args, "--port").and_then(|s| s.parse().ok()).unwrap_or(8099);
            let loops: usize = arg_val(&args, "--loops").and_then(|s| s.parse().ok()).unwrap_or(2);
            let mut eng = DoryEngine::load(model, lora);
            if let Some(dp) = draft_path {
                let dsha = eng.load_drafter(dp).expect("load .dorydraft");
                eprintln!("[dory-metal serve] loaded DoryDraftV1 {} (sha256={}...)", dp.display(), &hex_digest(&dsha)[..12]);
            }
            let tok = Tokenizer::load(&eng.gguf);
            serve(&mut eng, &tok, host, port, loops, cart_dir);
        }
        _ => usage(),
    }
}
