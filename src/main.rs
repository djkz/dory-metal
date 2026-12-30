//! `dory-metal`: Hand-fused Rust + Metal 4 inference & native fast-weight cartridge engine
//! for SimeronAI/Marlin-4B-Dory (Apple Silicon).

mod cartridge;
mod convert;
mod engine;
mod gguf;
mod metal;
mod server;
mod tokenizer;
mod unicode_tables;

use cartridge::{hex_digest, DoryCartridge};
use convert::{convert_hf_to_gguf, parse_json};
use engine::DoryEngine;
use server::{generate_tokens, serve, DESLOP_SYSTEM};
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::Instant;
use tokenizer::Tokenizer;

fn usage() {
    eprintln!(
        "dory-metal — Rust + Metal 4 Engine & Native Fast-Weight Cartridge Runtime for Marlin-4B-Dory\n\n\
         COMMANDS:\n\
         \x20 convert --model-dir DIR --out FILE.gguf [--quant bf16|q8_0|q4k_hybrid|q4k_fast|q4k_turbo]\n\
         \x20 run     --model FILE.gguf [--lora FILE.dorylora] [--cartridge FILE.dorycart] [--loops K] [--think] [--temp T] [--max-tokens N] [--system S] --prompt TEXT\n\
         \x20 deslop  --model FILE.gguf [--loops K]                  (reads stdin, writes clean prose to stdout)\n\
         \x20 encode-cart --model FILE.gguf [--lora FILE.dorylora] --out FILE.dorycart [--loops K] (--text TEXT | --file PATH)\n\
         \x20 update-cart --model FILE.gguf [--lora FILE.dorylora] --in FILE.dorycart --out FILE.dorycart [--loops K] (--text TEXT | --file PATH)\n\
         \x20 serve   --model FILE.gguf [--lora FILE.dorylora] [--cart-dir DIR] [--host 127.0.0.1] [--port 8099] [--loops K]\n\
         \x20 parity  --model FILE.gguf --ref dory_parity_ref.json [--lora FILE.dorylora]\n\
         \x20 bench   --model FILE.gguf [--lora FILE.dorylora] [--loops K] [--prompt-toks N] [--gen-toks N]"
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
            let quant = arg_val(&args, "--quant").unwrap_or("q4k_fast");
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
            let loops: usize = arg_val(&args, "--loops").and_then(|s| s.parse().ok()).unwrap_or(2);
            let mut input = String::new();
            io::stdin().read_to_string(&mut input).expect("read stdin");
            let mut eng = DoryEngine::load(model, None);
            let tok = Tokenizer::load(&eng.gguf);
            let ids = tok.format_chat(&input, DESLOP_SYSTEM, false);
            let _ = generate_tokens(&mut eng, &tok, &ids, loops, None, 0.0, 40, 0.95, 0.05, 42, true);
        }
        "run" => {
            let model = arg_val(&args, "--model").expect("--model required");
            let lora = arg_val(&args, "--lora").map(Path::new);
            let cart_path = arg_val(&args, "--cartridge").map(Path::new);
            let loops: usize = arg_val(&args, "--loops").and_then(|s| s.parse().ok()).unwrap_or(2);
            let temp: f32 = arg_val(&args, "--temp").and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let max_tokens: Option<usize> = arg_val(&args, "--max-tokens").and_then(|s| s.parse().ok());
            let think = has_flag(&args, "--think");
            let prompt = arg_val(&args, "--prompt").expect("--prompt required");
            let system = arg_val(&args, "--system").unwrap_or(if cart_path.is_some() {
                "Answer strictly from mounted memory."
            } else {
                "You are a helpful assistant."
            });
            let mut eng = DoryEngine::load(model, lora);
            let tok = Tokenizer::load(&eng.gguf);
            if let Some(cp) = cart_path {
                if eng.lora_loaded { eng.set_lora_enabled(true); }
                let cart = DoryCartridge::load(cp).expect("load cartridge");
                eng.mount_cartridge(&cart, loops, eng.lora_enabled).expect("mount cartridge");
            } else {
                eng.set_lora_enabled(false);
            }
            let ids = if has_flag(&args, "--raw") {
                tok.encode(prompt, true)
            } else if cart_path.is_some() && arg_val(&args, "--system").is_none() {
                let think_tag = if think { "<think>\n" } else { "<think></think>" };
                tok.encode(&format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{think_tag}"), true)
            } else {
                tok.format_chat(prompt, system, think)
            };
            let (gen, pre_s, dec_s) = generate_tokens(&mut eng, &tok, &ids, loops, max_tokens, temp, 40, 0.95, 0.05, 42, true);
            let _ = io::stderr().write_all(format!(
                "[dory-metal] K={loops} | prompt={}t ({:.1} ms) | gen={}t ({:.1} tok/s)\n",
                ids.len(), pre_s * 1000.0, gen.len(), gen.len() as f64 / dec_s.max(1e-6)
            ).as_bytes());
        }
        "serve" => {
            let model = arg_val(&args, "--model").expect("--model required");
            let lora = arg_val(&args, "--lora").map(Path::new);
            let cart_dir = arg_val(&args, "--cart-dir").map(Path::new);
            let host = arg_val(&args, "--host").unwrap_or("127.0.0.1");
            let port: u16 = arg_val(&args, "--port").and_then(|s| s.parse().ok()).unwrap_or(8099);
            let loops: usize = arg_val(&args, "--loops").and_then(|s| s.parse().ok()).unwrap_or(2);
            let mut eng = DoryEngine::load(model, lora);
            let tok = Tokenizer::load(&eng.gguf);
            serve(&mut eng, &tok, host, port, loops, cart_dir);
        }
        _ => usage(),
    }
}
