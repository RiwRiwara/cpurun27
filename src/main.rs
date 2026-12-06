//! cpurun27 — a small LLM inference engine for Apple Silicon (and Linux, arm64 and x86-64).
//!
//! Usage: cpurun27 <model> [options]
//!   <model>     llama2.c .bin file, or a Hugging Face model directory (config.json + model.safetensors)
//!   -q <f32|q8|q4> weight format (default f32; q4 keeps the output classifier at q8)
//!   -a <i8|i16|mix> Q8 activation precision (default mix = int16 for the FFN gate/up input, int8 elsewhere)
//!   -m <mode>   gen (default) | check: Q8 vs f32 logits | golden: compare with HF reference (<dir>/golden.*)
//!               | prefill: batched vs token-by-token prompt processing (same numbers? how much faster?)
//!               | serve: OpenAI-compatible HTTP server (see src/server.rs)
//!   -H <host>   serve: listen address (default 127.0.0.1)
//!   -P <port>   serve: port (default 8080)
//!   -t <float>  temperature (default 1.0, 0 = greedy)
//!   -p <float>  top-p (default 0.9)
//!   -n <int>    max steps incl. prompt (default 256, 0 = seq_len)
//!   -i <str>    prompt
//!   -z <path>   llama2.c tokenizer (default tokenizer.bin; HF models use <dir>/tokenizer.json)
//!   -s <int>    random seed
//!   -j <int>    threads (default: RAYON_NUM_THREADS, else all non-efficiency cores on macOS)
//!   -d <model>  draft model for speculative decoding (same tokenizer, e.g. qwen3-0.6b for qwen3-1.7b; needs -t 0)
//!   -k <int>    tokens the draft guesses per round (default 4)
//!   -c <int>    context length for GGUF models (default 32768)
//!   -m spec     speculative vs plain greedy: same tokens? how much faster? (needs -d)
//!   -m eval     KL(HF || ours) and top-1 agreement over ~1k tokens (<dir>/golden_eval.bin from scripts/eval_qwen.py)
//!   -m calib    record activation statistics on built-in text -> <dir>/imatrix.bin (used by -q q4)
// Much of the code is aarch64 kernels and their helpers; other targets build the portable paths.
#![cfg_attr(not(target_arch = "aarch64"), allow(dead_code, unused_variables, unreachable_code))]

mod b1;
mod hub;
mod calib_text;
mod gguf;
mod qwen35;
mod tl;
mod tlmm;
mod kernels;
mod model;
mod quant;
mod sampler;
mod server;
mod spec;
mod spin;
mod text;
mod tokenizer;

use std::io::Write;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// KV-cache length cap for HF models (their max_position_embeddings can be 40k+).
const MAX_SEQ: usize = 2048;

/// Context length for GGUF models (-c; default 32768: int8 K/V of the 16 attention layers is 34 KB
/// per token, ~1.1 GB when full; memory is only used as the context fills).
static Q35_CTX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

fn usage() -> ! {
    eprintln!("usage: cpurun27 <model.bin | hf-dir> [-q f32|q8|q4] [-a i8|i16|mix] [-m gen|check|golden|prefill|serve] [-H host] [-P port] [-t temp] [-p topp] [-n steps] [-i prompt] [-z tokenizer.bin] [-s seed] [-j threads] [-d draft-model] [-k draft-len]");
    std::process::exit(1);
}

/// Thread count: RAYON_NUM_THREADS if set, else the number of non-efficiency cores.
fn default_threads() -> usize {
    if let Some(n) = std::env::var("RAYON_NUM_THREADS").ok().and_then(|v| v.parse().ok()) {
        return n;
    }
    // Apple chips list core tiers as hw.perflevel0..N-1, fastest first, efficiency cores last.
    // M6 has three tiers (Super 2, Performance 4, Efficiency 6), so use every tier but the last.
    #[cfg(target_os = "macos")]
    {
        let sysctl = |key: &str| -> Option<usize> {
            let o = std::process::Command::new("sysctl").args(["-n", key]).output().ok()?;
            String::from_utf8_lossy(&o.stdout).trim().parse().ok()
        };
        if let Some(levels) = sysctl("hw.nperflevels") {
            if levels >= 2 {
                let n: usize = (0..levels - 1)
                    .filter_map(|i| sysctl(&format!("hw.perflevel{i}.physicalcpu")))
                    .sum();
                if n > 0 {
                    return n;
                }
            }
        }
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

fn fmt_label(fmt: quant::WFmt, act: quant::Act) -> String {
    match fmt {
        quant::WFmt::F32 => "f32".into(),
        f => format!("{} ({} act)", f.name(), match act { quant::Act::I8 => "i8", quant::Act::I16 => "i16", quant::Act::Mix => "mix" }),
    }
}

/// Peak resident memory of this process so far, in MB.
fn peak_rss_mb() -> f64 {
    // SAFETY: getrusage only writes into the struct we pass.
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    let v = u.ru_maxrss as f64;
    if cfg!(target_os = "macos") {
        v / 1e6 // bytes on macOS
    } else {
        v / 1e3 // kilobytes on Linux
    }
}

/// Anything that maps (token, position) to next-token logits.
trait Lm {
    fn fwd(&mut self, tok: usize, pos: usize) -> &[f32];
    /// Logits of every position of a document at once (token-major), if the model does batches.
    fn doc_logits(&mut self, _ids: &[usize]) -> Option<Vec<f32>> {
        None
    }
}
impl Lm for model::Transformer {
    fn fwd(&mut self, tok: usize, pos: usize) -> &[f32] {
        self.forward(tok, pos)
    }
}
impl Lm for qwen35::Qwen35 {
    fn fwd(&mut self, tok: usize, pos: usize) -> &[f32] {
        self.forward(tok, pos)
    }
    /// CPURUN_EVAL_BATCH=n: run the document in batches of n tokens (the prefill path) instead of
    /// one token at a time.
    fn doc_logits(&mut self, ids: &[usize]) -> Option<Vec<f32>> {
        let n: usize = std::env::var("CPURUN_EVAL_BATCH").ok()?.parse().ok().filter(|&n| n > 0)?;
        let v = self.cfg.vocab;
        let mut all = Vec::with_capacity(ids.len() * v);
        let mut p = 0;
        for ch in ids.chunks(n) {
            self.forward_batch(ch, p, false, true);
            all.extend_from_slice(&self.batch_logits()[..ch.len() * v]);
            p += ch.len();
        }
        Some(all)
    }
}

fn is_gguf(path: &str) -> bool {
    path.ends_with(".gguf")
}

fn open_q35(path: &str) -> qwen35::Qwen35 {
    let t = Instant::now();
    let ctx = *Q35_CTX.get().unwrap_or(&32768);
    let m = qwen35::Qwen35::open(Path::new(path), ctx).unwrap_or_else(|e| {
        eprintln!("failed to load {path}: {e}");
        std::process::exit(1)
    });
    let c = &m.cfg;
    eprintln!(
        "model: qwen35 (GGUF) dim={} hidden={} layers={} ({} full attn) heads={}/{} hd={} gdn k{}x{} v{}x{} vocab={} | {:.0} MB | ctx {} (K/V {} {:.0} MB max, recurrent {:.0} MB) | loaded in {:.0} ms | RSS {:.0} MB | threads={}",
        c.dim, c.hidden, c.n_layers, c.n_layers / c.interval, c.n_heads, c.n_kv_heads, c.head_dim, c.nk, c.dk, c.nv, c.dv, c.vocab,
        m.weight_bytes() as f64 / 1e6, c.seq_len, if qwen35::kv_q8() { "int8" } else { "f16" }, m.state_bytes().0 as f64 / 1e6, m.state_bytes().1 as f64 / 1e6,
        t.elapsed().as_secs_f64() * 1e3, peak_rss_mb(), rayon::current_num_threads()
    );
    m
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0
}

fn open_model(path: &str, fmt: quant::WFmt, act: quant::Act) -> model::Transformer {
    model::Transformer::open(path, fmt, act, MAX_SEQ).unwrap_or_else(|e| {
        eprintln!("failed to load model {path}: {e}");
        std::process::exit(1)
    })
}

fn open_codec(path: &str, tok_path: &str, vocab_size: usize) -> text::Codec {
    let r = if Path::new(path).is_dir() {
        text::Codec::hf(path)
    } else {
        text::Codec::llama2(tok_path, vocab_size).map_err(|e| e.to_string())
    };
    r.unwrap_or_else(|e| {
        eprintln!("failed to load tokenizer: {e}");
        std::process::exit(1)
    })
}

fn main() {
    let mut args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        println!("{}", hub::HELP);
        std::process::exit(1);
    }
    if let Some(a) = hub::command(&args) {
        args = a;
    }
    let checkpoint = &args[1];
    let mut tok_path = "tokenizer.bin".to_string();
    let mut temperature = 1.0f32;
    let mut topp = 0.9f32;
    let mut steps = 256usize;
    let mut prompt = String::new();
    let mut seed = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64;
    let mut threads = 0usize;
    let mut fmt = quant::WFmt::F32;
    let mut mode = "gen".to_string();
    let mut act = quant::Act::Mix;
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let mut draft_path: Option<String> = None;
    let mut spec_k = 0usize; // drafts per round; 0 = adaptive (GGUF MTP) / 4 (HF draft model)

    let mut i = 2;
    while i < args.len() {
        let val = args.get(i + 1).unwrap_or_else(|| usage());
        match args[i].as_str() {
            "-t" => temperature = val.parse().unwrap_or_else(|_| usage()),
            "-p" => topp = val.parse().unwrap_or_else(|_| usage()),
            "-n" => steps = val.parse().unwrap_or_else(|_| usage()),
            "-i" => prompt = val.clone(),
            "-z" => tok_path = val.clone(),
            "-s" => seed = val.parse().unwrap_or_else(|_| usage()),
            "-j" => threads = val.parse().unwrap_or_else(|_| usage()),
            "-q" => {
                fmt = match val.as_str() {
                    "q4" => quant::WFmt::Q4,
                    "q8" => quant::WFmt::Q8,
                    "f32" => quant::WFmt::F32,
                    _ => usage(),
                }
            }
            "-m" => mode = val.clone(),
            "-d" => draft_path = Some(val.clone()),
            "-k" => spec_k = val.parse().unwrap_or_else(|_| usage()),
            "-c" => {
                let _ = Q35_CTX.set(val.parse().unwrap_or_else(|_| usage()));
            }
            "-H" => host = val.clone(),
            "-P" => port = val.parse().unwrap_or_else(|_| usage()),
            "-a" => {
                act = match val.as_str() {
                    "i8" => quant::Act::I8,
                    "i16" => quant::Act::I16,
                    "mix" => quant::Act::Mix,
                    _ => usage(),
                }
            }
            _ => usage(),
        }
        i += 2;
    }
    if threads == 0 {
        // the ternary GGUF kernel is compute-bound: every core helps (efficiency cores too)
        threads = if is_gguf(checkpoint) { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4) } else { default_threads() };
    }
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().expect("thread pool");

    match mode.as_str() {
        "gen" if is_gguf(checkpoint) => return gen_q35(checkpoint, &prompt, steps, draft_path.as_deref(), spec_k),
        "run" if is_gguf(checkpoint) => return run_q35(checkpoint, &prompt, steps),
        "batch" if is_gguf(checkpoint) => return check_q35_batch(checkpoint, &prompt),
        "bspeed" if is_gguf(checkpoint) => return batch_speed(checkpoint),
        "multi" if is_gguf(checkpoint) => return check_multi(checkpoint),
        "specbench" if is_gguf(checkpoint) => return spec_bench(checkpoint, draft_path.as_deref()),
        "template" => {
            // debug: render a chat request (JSON in -i) with the Qwen3.5 template
            let body: serde_json::Value = serde_json::from_str(&prompt).expect("-i must be a JSON chat request");
            let msgs = body["messages"].as_array().cloned().unwrap_or_default();
            let tools = body["tools"].as_array().cloned().unwrap_or_default();
            let thinking = body["enable_thinking"].as_bool().unwrap_or(false);
            let effort = body["reasoning_effort"].as_str().unwrap_or("xhigh");
            print!("{}", server::Engine::chat_prompt_q35(&msgs, thinking, &tools, effort).unwrap());
            return;
        }
        "tok" if is_gguf(checkpoint) => {
            let g = gguf::Gguf::open(Path::new(checkpoint)).unwrap();
            let t = Instant::now();
            let c = text::Codec::gguf(&g).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(1) });
            let ids = c.encode(&prompt.replace("\\n", "\n"));
            eprintln!("tokenizer built in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
            println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(","));
            return;
        }
        "tensor" if is_gguf(checkpoint) => {
            // debug: dequantized values of one tensor (compare with gguf-py)
            let g = gguf::Gguf::open(Path::new(checkpoint)).unwrap();
            let v = g.f32(&prompt).unwrap();
            let n = v.len().min(65536);
            println!("{prompt}: {} values | first {:?} | sum|x| first {n} = {:.6}", v.len(), &v[..6], v[..n].iter().map(|x| x.abs() as f64).sum::<f64>());
            return;
        }
        "gen" => {}
        "check" => return check_quant(checkpoint, &tok_path, &prompt, steps, fmt, act),
        "golden" => return golden(checkpoint, fmt, act),
        "prefill" => return check_prefill(checkpoint, &tok_path, &prompt, fmt, act),
        "calib" => return calibrate(checkpoint, act),
        "eval" => return eval_kl(checkpoint, fmt, act),
        "spec" if is_gguf(checkpoint) => {
            let d = draft_path.unwrap_or_else(|| usage());
            return check_q35_spec(checkpoint, &d, &prompt, steps, spec_k);
        }
        "spec" => {
            let d = draft_path.unwrap_or_else(|| usage());
            return check_spec(checkpoint, &d, &prompt, steps, if spec_k == 0 { 4 } else { spec_k }, fmt, act);
        }
        "serve" if is_gguf(checkpoint) => {
            let m = open_q35(checkpoint);
            let codec = text::Codec::gguf(&m.gguf).unwrap_or_else(|e| {
                eprintln!("tokenizer: {e}");
                std::process::exit(1)
            });
            let id = Path::new(checkpoint).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            eprintln!("serving {id} | context {} | RSS {:.0} MB | threads {}", m.cfg.seq_len, peak_rss_mb(), rayon::current_num_threads());
            qwen35::warm_weights();
            let mut m = m;
            // MTP head for speculative decoding (greedy requests): -d <mtp.gguf>, or the model's own
            // head when the file has one (Bonsai 2.5 "-mtp.gguf"; CPURUN_MTP=0 turns that off)
            let own_head = draft_path.is_none()
                && std::env::var("CPURUN_MTP").map_or(true, |v| v != "0")
                && gguf::Gguf::open(Path::new(checkpoint)).is_ok_and(|g| g.u("qwen35.nextn_predict_layers").unwrap_or(0) > 0);
            let draft_path = if own_head { Some(checkpoint.to_string()) } else { draft_path };
            if let Some(d) = draft_path.as_deref() {
                match m.load_mtp(Path::new(d)) {
                    Ok(()) => eprintln!("MTP head: {d} (speculative decoding for temperature-0 requests, {}) | RSS {:.0} MB", m.mtp.as_ref().unwrap().fmt.name(), peak_rss_mb()),
                    Err(e) => eprintln!("MTP head {d}: {e} (continuing without)"),
                }
            }
            eprintln!("{}", m.mem_report());
            let engine = server::Engine::new(server::Lm::Q35(Box::new(m)), codec, id, true);
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .unwrap()
                .block_on(server::serve(engine, &host, port));
            return;
        }
        "serve" => {
            let tf = open_model(checkpoint, fmt, act);
            let codec = open_codec(checkpoint, &tok_path, tf.config.vocab_size);
            let is_hf = Path::new(checkpoint).is_dir();
            let id = Path::new(checkpoint).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let id = if fmt != quant::WFmt::F32 { format!("{id}-{}", fmt.name()) } else { id };
            eprintln!(
                "model: {} | {} weights {:.0} MB | context {} | RSS {:.0} MB | threads {}",
                tf.config.arch, fmt.name(), tf.weight_bytes() as f64 / 1e6, tf.config.seq_len, peak_rss_mb(), rayon::current_num_threads()
            );
            let engine = server::Engine::new(server::Lm::Std(tf), codec, id, is_hf);
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2) // HTTP only; the model runs on the rayon pool
                .enable_all()
                .build()
                .unwrap()
                .block_on(server::serve(engine, &host, port));
            return;
        }
        _ => usage(),
    }

    let t_load = Instant::now();
    let mut tf = open_model(checkpoint, fmt, act);
    let cfg = tf.config.clone();
    let mut codec = open_codec(checkpoint, &tok_path, cfg.vocab_size);
    eprintln!(
        "model: {} dim={} hidden={} layers={} heads={}/{} head_dim={} vocab={} seq={} | {} weights {:.0} MB | loaded in {:.0} ms | RSS {:.0} MB | threads={}",
        cfg.arch, cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim,
        cfg.vocab_size, cfg.seq_len,
        fmt_label(fmt, act),
        tf.weight_bytes() as f64 / 1e6,
        t_load.elapsed().as_secs_f64() * 1e3,
        peak_rss_mb(),
        rayon::current_num_threads()
    );
    if fmt == quant::WFmt::Q4 {
        eprintln!("formats: {}", tf.format_summary());
    }
    let mut draft = draft_path.as_ref().map(|d| {
        if temperature != 0.0 {
            eprintln!("speculative decoding is greedy only: use -t 0");
            std::process::exit(1);
        }
        let dm = open_model(d, fmt, act);
        if dm.config.vocab_size != cfg.vocab_size {
            eprintln!("draft vocab {} != target vocab {}", dm.config.vocab_size, cfg.vocab_size);
            std::process::exit(1);
        }
        if spec_k == 0 {
            spec_k = 4;
        }
        eprintln!("draft: {d} | {:.0} MB | k={spec_k} | RSS {:.0} MB", dm.weight_bytes() as f64 / 1e6, peak_rss_mb());
        dm
    });

    if steps == 0 || steps > cfg.seq_len {
        steps = cfg.seq_len;
    }
    let mut sampler = sampler::Sampler::new(temperature, topp, seed);
    let prompt_tokens = codec.encode(&prompt);
    let n_prompt = prompt_tokens.len();

    let mut out = std::io::stdout().lock();
    let t_start = Instant::now();
    // echo the prompt
    out.write_all(&codec.start(prompt_tokens[0])).unwrap();
    for &t in &prompt_tokens[1..] {
        emit(&mut out, &codec.push(t));
    }
    let steps = steps.max(n_prompt);

    // prefill: the whole prompt in batches (CPURUN_SEQ_PREFILL=1: one token at a time, for comparison)
    let seq_prefill = std::env::var("CPURUN_SEQ_PREFILL").is_ok_and(|v| v == "1");
    let t_pre = Instant::now();
    let logits = if seq_prefill {
        for (i, &t) in prompt_tokens[..n_prompt - 1].iter().enumerate() {
            tf.forward(t, i);
        }
        tf.forward(prompt_tokens[n_prompt - 1], n_prompt - 1)
    } else {
        tf.prefill(&prompt_tokens, 0)
    };
    let mut next = sampler.sample(logits);
    if let Some(dm) = draft.as_mut() {
        dm.prefill(&prompt_tokens, 0);
    }
    let prefill_s = t_pre.elapsed().as_secs_f64();

    // decode: one token at a time (stats exclude prefill and the cold start)
    tf.profile = model::Profile::default();
    let t_first = Instant::now();
    let mut generated = 1usize;
    let mut pos = n_prompt;
    let mut spec_stats = None;
    if let Some(dm) = draft.as_mut() {
        if !codec.is_stop(next) {
            emit(&mut out, &codec.push(next));
            let st = spec::generate(&mut tf, dm, next, pos, steps + 1, spec_k, |t| {
                if codec.is_stop(t) {
                    return false;
                }
                emit(&mut out, &codec.push(t));
                generated += 1;
                true
            });
            spec_stats = Some(st);
        }
    } else {
        loop {
            if codec.is_stop(next) {
                break;
            }
            emit(&mut out, &codec.push(next));
            if pos >= steps {
                break;
            }
            next = sampler.sample(tf.forward(next, pos));
            pos += 1;
            generated += 1;
        }
    }
    out.write_all(b"\n").unwrap();
    out.flush().unwrap();

    let total = t_start.elapsed().as_secs_f64();
    let decode_tps = if generated > 1 { (generated - 1) as f64 / t_first.elapsed().as_secs_f64() } else { 0.0 };
    eprintln!(
        "---\nprompt: {} tok | prefill {:.1} tok/s ({}) | generated: {} tok | total {:.2}s | decode {:.1} tok/s",
        n_prompt,
        n_prompt as f64 / prefill_s,
        if seq_prefill { "sequential" } else { "batched" },
        generated,
        total,
        decode_tps
    );
    match spec_stats {
        Some(st) => eprintln!("{} | peak RSS {:.0} MB", st.summary(), peak_rss_mb()),
        None => eprintln!("{} | peak RSS {:.0} MB", tf.profile.summary(), peak_rss_mb()),
    }
}

/// Speculative decoding must give exactly the target's greedy tokens. Generates `n` tokens
/// both ways (ignoring stop tokens so the runs are the same length) and compares tokens and speed.
fn check_spec(checkpoint: &str, draft_path: &str, prompt: &str, n: usize, k: usize, fmt: quant::WFmt, act: quant::Act) {
    let mut tf = open_model(checkpoint, fmt, act);
    let mut dm = open_model(draft_path, fmt, act);
    assert_eq!(tf.config.vocab_size, dm.config.vocab_size, "draft and target must share the vocabulary");
    let codec = open_codec(checkpoint, "", tf.config.vocab_size);
    let default_prompt = "Explain step by step how a CPU cache works and why it makes programs faster.";
    let tokens = codec.encode(if prompt.is_empty() { default_prompt } else { prompt });
    let np = tokens.len();
    let n = n.clamp(2, tf.config.seq_len - np - 1);

    // warm-up: touch all weights once (and the batch buffers) so neither timing pays the cold start
    tf.prefill(&tokens, 0);
    tf.verify(&tokens[..np.min(k + 1)], 0);
    dm.prefill(&tokens, 0);
    if std::env::var("CPURUN_VBENCH").is_ok() {
        for _ in 0..3 { tf.forward(tokens[0], np); }
        let t = Instant::now();
        for _ in 0..20 { tf.forward(tokens[0], np); }
        eprintln!("forward x1: {:.2} ms", t.elapsed().as_secs_f64() * 50.0);
        for nt in 1..=6 {
            tf.verify(&tokens[..nt], np);
            let t = Instant::now();
            for _ in 0..20 { tf.verify(&tokens[..nt], np); }
            eprintln!("verify x{nt}: {:.2} ms", t.elapsed().as_secs_f64() * 50.0);
        }
    }

    // plain greedy
    let t = Instant::now();
    let mut plain = vec![argmax(tf.prefill(&tokens, 0))];
    let t_dec = Instant::now();
    while plain.len() < n {
        let nx = argmax(tf.forward(*plain.last().unwrap(), np + plain.len() - 1));
        plain.push(nx);
    }
    let plain_dec = t_dec.elapsed().as_secs_f64();
    let plain_s = t.elapsed().as_secs_f64();

    // speculative
    let t = Instant::now();
    let first = argmax(tf.prefill(&tokens, 0));
    dm.prefill(&tokens, 0);
    let mut spec_ids = vec![first];
    let t_dec = Instant::now();
    let seq = tf.config.seq_len;
    let st = spec::generate(&mut tf, &mut dm, first, np, seq, k, |tk| {
        spec_ids.push(tk);
        spec_ids.len() < n
    });
    let spec_dec = t_dec.elapsed().as_secs_f64();
    let spec_s = t.elapsed().as_secs_f64();

    let same = plain.iter().zip(&spec_ids).take_while(|(a, b)| a == b).count();
    println!("spec check: target {checkpoint} | draft {draft_path} | {} | prompt {np} tok | {n} new tok | k={k}", fmt_label(fmt, act));
    println!("  plain decode {:.1} tok/s | speculative decode {:.1} tok/s | speed-up {:.2}x (total incl. prefill {:.2}s vs {:.2}s)",
        (n - 1) as f64 / plain_dec, (spec_ids.len() - 1) as f64 / spec_dec, plain_dec / spec_dec * (spec_ids.len() - 1) as f64 / (n - 1) as f64, plain_s, spec_s);
    println!("  {}", st.summary());
    println!("  tokens identical {same}/{n}");
    let pass = same == n && spec_ids.len() == n;
    println!("{}", if pass { "PASS" } else { "FAIL" });
    if !pass {
        std::process::exit(1);
    }
}

/// Write generated text, skipping stray control bytes (keeps whitespace and UTF-8).
fn emit(out: &mut impl Write, piece: &[u8]) {
    if !(piece.len() == 1 && piece[0] < 0x20 && !piece[0].is_ascii_whitespace()) {
        out.write_all(piece).unwrap();
        out.flush().unwrap();
    }
}

/// Batched prefill must give the same numbers as feeding the prompt token by token.
/// Runs both on the same model (the second run overwrites the same KV-cache rows) and
/// compares the last logits, a greedy continuation, and the speed.
fn check_prefill(checkpoint: &str, tok_path: &str, prompt: &str, fmt: quant::WFmt, act: quant::Act) {
    let mut tf = open_model(checkpoint, fmt, act);
    let codec = open_codec(checkpoint, tok_path, tf.config.vocab_size);
    let default_prompt = "The history of computing is a story of people who wanted machines to think faster than they could. ".repeat(10);
    let tokens = codec.encode(if prompt.is_empty() { &default_prompt } else { prompt });
    let n = tokens.len();
    assert!(n >= 2 && n + 16 <= tf.config.seq_len, "prompt must have 2..seq_len-16 tokens");

    let greedy = |tf: &mut model::Transformer, logits: &[f32]| -> Vec<usize> {
        let mut ids = vec![argmax(logits)];
        for j in 0..15 {
            let nx = argmax(tf.forward(ids[j], n + j));
            ids.push(nx);
        }
        ids
    };

    // warm-up: touch all weights once so neither timing pays the cold start
    tf.forward(tokens[0], 0);

    let t = Instant::now();
    let mut la = Vec::new();
    for (i, &tk) in tokens.iter().enumerate() {
        la = tf.forward(tk, i).to_vec();
    }
    let seq_s = t.elapsed().as_secs_f64();
    let ga = greedy(&mut tf, &la);

    let t = Instant::now();
    let lb = tf.prefill(&tokens, 0).to_vec();
    let bat_s = t.elapsed().as_secs_f64();
    let gb = greedy(&mut tf, &lb);

    let maxabs = la.iter().fold(0f32, |m, v| m.max(v.abs()));
    let diff = la.iter().zip(&lb).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    let same_greedy = ga.iter().zip(&gb).take_while(|(a, b)| a == b).count();
    println!("prefill check: {n} prompt tokens | {}", fmt_label(fmt, act));
    println!("  sequential {:.1} tok/s | batched {:.1} tok/s | speed-up {:.1}x", n as f64 / seq_s, n as f64 / bat_s, seq_s / bat_s);
    println!("  last logits max|diff| {diff:.3e} (rel {:.3e}) | top-1 {} | greedy continuation {same_greedy}/16 identical",
        diff / maxabs.max(1e-6), if argmax(&la) == argmax(&lb) { "same" } else { "DIFFERENT" });
    let pass = diff / maxabs.max(1e-6) < 1e-4 && same_greedy == 16;
    println!("{}", if pass { "PASS" } else { "FAIL" });
    if !pass {
        std::process::exit(1);
    }
}

/// Quality check for Q8: run the f32 and Q8 models side by side on the same tokens
/// (greedy f32 path) and compare their logits at every step.
fn check_quant(checkpoint: &str, tok_path: &str, prompt: &str, steps: usize, fmt: quant::WFmt, act: quant::Act) {
    // compare against f32; with no -q given, check Q8
    let fmt = if fmt == quant::WFmt::F32 { quant::WFmt::Q8 } else { fmt };
    let mut a = open_model(checkpoint, quant::WFmt::F32, act);
    let mut b = open_model(checkpoint, fmt, act);
    let cfg = a.config.clone();
    let codec = open_codec(checkpoint, tok_path, cfg.vocab_size);
    let steps = if steps == 0 || steps > cfg.seq_len { cfg.seq_len } else { steps };
    let prompt_tokens = codec.encode(prompt);

    let (mut sum_cos, mut min_cos, mut agree, mut n) = (0f64, f64::MAX, 0usize, 0usize);
    let mut token = prompt_tokens[0];
    for pos in 0..steps {
        let la = a.forward(token, pos).to_vec();
        let lb = b.forward(token, pos);
        let dot: f64 = la.iter().zip(lb.iter()).map(|(x, y)| (*x as f64) * (*y as f64)).sum();
        let na: f64 = la.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = lb.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb);
        sum_cos += cos;
        min_cos = min_cos.min(cos);
        let top_a = argmax(&la);
        if top_a == argmax(lb) {
            agree += 1;
        }
        n += 1;
        let next = if pos + 1 < prompt_tokens.len() { prompt_tokens[pos + 1] } else { top_a };
        if codec.is_stop(next) {
            break;
        }
        token = next;
    }
    println!(
        "{} vs f32 over {n} positions: logits cosine mean {:.5} min {:.5} | top-1 agreement {:.1}%",
        fmt_label(fmt, act),
        sum_cos / n as f64,
        min_cos,
        agree as f64 / n as f64 * 100.0
    );
}

/// Compare against reference activations dumped by scripts/golden_qwen.py:
/// every layer's residual stream, the logits, and the greedy continuation.
fn golden(dir: &str, fmt: quant::WFmt, act: quant::Act) {
    let q8 = fmt != quant::WFmt::F32; // quantized: judged on what reaches the user, not bit-level
    let base = Path::new(dir).join("golden");
    let meta: serde_json::Value = std::fs::read(base.with_extension("json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_else(|| {
            eprintln!("missing {}.json — run scripts/golden_qwen.py first", base.display());
            std::process::exit(1)
        });
    let list = |k: &str| -> Vec<usize> {
        meta[k].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect()
    };
    let ids = list("ids");
    let gen_ids = list("gen_ids");
    let (nl, dim, vocab) = (
        meta["n_layers"].as_u64().unwrap() as usize,
        meta["dim"].as_u64().unwrap() as usize,
        meta["vocab"].as_u64().unwrap() as usize,
    );
    let raw = std::fs::read(base.with_extension("f32")).expect("golden.f32");
    let data: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let tn = ids.len();
    let (hidden, ref_logits) = data.split_at(nl * tn * dim);
    assert_eq!(ref_logits.len(), tn * vocab, "golden.f32 size does not match golden.json");

    let mut tf = open_model(dir, fmt, act);
    assert_eq!((tf.config.n_layers, tf.config.dim, tf.config.vocab_size), (nl, dim, vocab));
    tf.trace = Some(model::Trace::default());

    let maxabs = |v: &[f32]| v.iter().fold(0f32, |m, x| m.max(x.abs()));
    let maxdiff = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
    let mut err = vec![0f32; nl];
    let mut refmax = vec![0f32; nl];
    let (mut logit_err, mut logit_ref, mut top1) = (0f32, 0f32, 0usize);
    let mut last_logits = Vec::new();
    let mut last_is_normed = false;
    let mut pos_report = Vec::new();
    let mut min_cos = f64::MAX;

    for (t, &id) in ids.iter().enumerate() {
        let logits = tf.forward(id, t).to_vec();
        let tr = tf.trace.as_ref().unwrap();
        for l in 0..nl {
            let r = &hidden[(l * tn + t) * dim..(l * tn + t + 1) * dim];
            let mut d = maxdiff(&tr.layers[l], r);
            if l == nl - 1 {
                // HF reports the last hidden state after the final norm
                let dn = maxdiff(&tr.final_norm, r);
                if dn < d {
                    d = dn;
                    last_is_normed = true;
                }
            }
            err[l] = err[l].max(d);
            refmax[l] = refmax[l].max(maxabs(r));
        }
        let r = &ref_logits[t * vocab..(t + 1) * vocab];
        logit_err = logit_err.max(maxdiff(&logits, r));
        logit_ref = logit_ref.max(maxabs(r));
        let (ours, theirs) = (argmax(&logits), argmax(r));
        if ours == theirs {
            top1 += 1;
        }
        let dot: f64 = logits.iter().zip(r).map(|(a, b)| *a as f64 * *b as f64).sum();
        let na: f64 = logits.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = r.iter().map(|b| (*b as f64).powi(2)).sum::<f64>().sqrt();
        min_cos = min_cos.min(dot / (na * nb));
        pos_report.push(format!(
            "  pos {t}: logits cosine {:.5} | top-1 ours {ours} ref {theirs}{}",
            dot / (na * nb),
            if ours == theirs { "" } else { "  <-- differs" }
        ));
        last_logits = logits;
    }

    println!(
        "golden check: {} | prompt {:?} ({tn} tokens) | {}",
        dir,
        meta["prompt"].as_str().unwrap_or(""),
        fmt_label(fmt, act)
    );
    println!("layer  max|diff|    rel");
    let mut worst = 0f32;
    for l in 0..nl {
        let rel = err[l] / refmax[l].max(1e-6);
        worst = worst.max(rel);
        let note = if l == nl - 1 && last_is_normed { "  (vs final norm)" } else { "" };
        println!("{l:5}  {:.3e}  {:.3e}{note}", err[l], rel);
    }
    let logit_rel = logit_err / logit_ref.max(1e-6);
    println!("logits max|diff| {:.3e} rel {:.3e} | top-1 match {top1}/{tn}", logit_err, logit_rel);
    for line in &pos_report {
        println!("{line}");
    }

    // greedy continuation, KV cache already holds the prompt
    let mut matched = 0;
    let mut next = argmax(&last_logits);
    for (k, &want) in gen_ids.iter().enumerate() {
        if next != want {
            break;
        }
        matched += 1;
        next = argmax(tf.forward(next, tn + k));
    }
    println!("greedy continuation: {matched}/{} tokens match HF", gen_ids.len());

    // Teacher-forced check over prompt + HF continuation (golden_full.f32): feed HF's tokens at every
    // position and compare the next-token choice there. A free-running greedy comparison is fragile:
    // one flip at a near-tie (e.g. " Italy" 16.641 vs " France" 16.617 after "...The capital of")
    // derails every token after it, even though the engine is fine.
    const NEAR_TIE: f32 = 0.1; // logit gap in HF's own logits below which either choice is acceptable
    let full_path = base.with_file_name("golden_full.f32");
    let mut tf_report = None;
    if let Ok(raw) = std::fs::read(&full_path) {
        let full: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let seq: Vec<usize> = ids.iter().chain(&gen_ids[..gen_ids.len() - 1]).copied().collect();
        assert_eq!(full.len(), seq.len() * vocab, "golden_full.f32 size does not match golden.json");
        let (mut exact, mut ties, mut wrong, mut cos_min) = (0usize, 0usize, Vec::new(), f64::MAX);
        let (mut cos_sum, mut cos_at, mut kl_sum, mut kl_max) = (0f64, 0usize, 0f64, 0f64);
        for (p, &tok) in seq.iter().enumerate() {
            let ours = tf.forward(tok, p).to_vec();
            let r = &full[p * vocab..(p + 1) * vocab];
            let dot: f64 = ours.iter().zip(r).map(|(a, b)| *a as f64 * *b as f64).sum();
            let na: f64 = ours.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = r.iter().map(|b| (*b as f64).powi(2)).sum::<f64>().sqrt();
            let cos = dot / (na * nb);
            if cos < cos_min {
                cos_min = cos;
                cos_at = p;
            }
            cos_sum += cos;
            // KL(HF || ours) of the next-token distributions, in nats (llama.cpp's KLD metric)
            let lse = |v: &[f32]| {
                let m = v.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
                m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
            };
            let (lr, lo) = (lse(r), lse(&ours));
            let kl: f64 = r.iter().zip(&ours).map(|(&a, &b)| {
                let la = a as f64 - lr;
                la.exp() * (la - (b as f64 - lo))
            }).sum();
            kl_sum += kl;
            kl_max = kl_max.max(kl);
            let (o, h) = (argmax(&ours), argmax(r));
            if o == h {
                exact += 1;
            } else if r[h] - r[o] < NEAR_TIE {
                ties += 1;
            } else {
                wrong.push((p, o, h, r[h] - r[o]));
            }
        }
        println!(
            "teacher-forced over {} positions: top-1 same {exact}, near-tie flips {ties} (HF gap < {NEAR_TIE}), wrong {} | min logits cosine {cos_min:.4} (pos {cos_at}), mean {:.4} | KL mean {:.4} max {:.4}",
            seq.len(),
            wrong.len(),
            cos_sum / seq.len() as f64,
            kl_sum / seq.len() as f64,
            kl_max
        );
        for (p, o, h, gap) in &wrong {
            println!("  pos {p}: ours {o} vs HF {h} (HF prefers by {gap:.3})");
        }
        tf_report = Some((seq.len(), exact, ties, wrong.len(), cos_min));
    }

    // f32 must reproduce HF to float precision. Q8 cannot: int8 *weights* alone move layer outputs by
    // ~6e-2 relative (measured with f32 activations, CPURUN_ACT_F32=all), so for Q8 we judge what reaches
    // the user instead: logits close to HF everywhere, and no next-token choice that HF clearly disagrees with.
    let (pass, rule) = if q8 {
        match tf_report {
            Some((n, exact, ties, wrong, cmin)) => (
                min_cos >= 0.98 && cmin >= 0.98 && top1 == tn && wrong == 0,
                format!("min logits cosine {:.4} (>= 0.98), teacher-forced top-1 {exact}/{n} + {ties} near-tie, {wrong} wrong (must be 0), free greedy {matched}/{}", min_cos.min(cmin), gen_ids.len()),
            ),
            None => (
                min_cos >= 0.98 && top1 == tn && matched * 10 >= gen_ids.len() * 9,
                format!("min logits cosine {min_cos:.4} (>= 0.98), top-1 {top1}/{tn}, greedy {matched}/{} (>= 90%; regenerate golden for the teacher-forced check)", gen_ids.len()),
            ),
        }
    } else {
        (
            worst < 1e-3 && logit_rel < 1e-3 && top1 == tn && matched == gen_ids.len()
                && tf_report.map_or(true, |(_, _, _, wrong, _)| wrong == 0),
            format!("worst layer rel {worst:.2e} (< 1e-3), logits rel {logit_rel:.2e}, top-1 {top1}/{tn}, greedy {matched}/{}", gen_ids.len()),
        )
    };
    println!("{}: {rule}", if pass { "PASS" } else { "FAIL" });
    if !pass {
        std::process::exit(1);
    }
}

/// Run the built-in calibration text through the model (Q8, so it fits in memory) and save the
/// importance matrix next to the weights. Q4 loading picks it up automatically.
fn calibrate(checkpoint: &str, act: quant::Act) {
    let mut tf = open_model(checkpoint, quant::WFmt::Q8, act);
    let codec = open_codec(checkpoint, "", tf.config.vocab_size);
    tf.calib = Some(model::Calib::new(&tf.config));
    let t = Instant::now();
    for doc in calib_text::docs() {
        let toks = codec.encode(doc);
        for (pos, &tk) in toks.iter().take(tf.config.seq_len).enumerate() {
            tf.forward(tk, pos);
        }
    }
    let cb = tf.calib.take().unwrap();
    let path = Path::new(checkpoint).join("imatrix.bin");
    cb.save(&path).unwrap_or_else(|e| {
        eprintln!("cannot write {}: {e}", path.display());
        std::process::exit(1)
    });
    println!("calib: {} docs, {} tokens in {:.1}s -> {}", calib_text::docs().len(), cb.tokens, t.elapsed().as_secs_f64(), path.display());
}

/// Quality over many positions: HF's top-K next-token logits (+ logsumexp) are stored per position;
/// KL(HF || ours) is computed on the top-K tokens plus one bucket for the rest (a tight lower bound).
/// Thresholds follow common practice for quantized models (llama.cpp reports KL ~0.001 for Q8_0 and
/// ~0.03-0.06 for Q4_K_M): q8 needs mean KL <= 0.01 and top-1 >= 97%, q4 mean KL <= 0.05 and top-1 >= 90%
/// (a flip where HF's own top-2 gap is < 0.1 counts as agreement), f32 mean KL <= 1e-4 and 100%.
fn eval_kl(checkpoint: &str, fmt: quant::WFmt, act: quant::Act) {
    let gg = is_gguf(checkpoint);
    // HF directory: <dir>/golden_eval.bin; GGUF (reference from llama.cpp): <file>.eval.bin
    let path = if gg { std::path::PathBuf::from(format!("{checkpoint}.eval.bin")) } else { Path::new(checkpoint).join("golden_eval.bin") };
    let b = std::fs::read(&path).unwrap_or_else(|e| {
        eprintln!("{}: {e} (make it with: .venv/bin/python scripts/eval_qwen.py {checkpoint})", path.display());
        std::process::exit(1)
    });
    assert_eq!(&b[..8], b"RIWEVAL1", "not an eval file");
    let mut off = 8;
    let mut u32_ = |b: &[u8]| {
        let v = u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
        off += 4;
        v
    };
    let n_docs_file = u32_(&b) as usize;
    let k = u32_(&b) as usize;
    // CPURUN_EVAL_DOCS=n: only the first n documents (quick checks on slow models)
    let n_docs = std::env::var("CPURUN_EVAL_DOCS").ok().and_then(|v| v.parse().ok()).unwrap_or(n_docs_file).min(n_docs_file);
    let mut tf: Box<dyn Lm> = if gg { Box::new(open_q35(checkpoint)) } else { Box::new(open_model(checkpoint, fmt, act)) };
    let t0 = Instant::now();
    let (mut n, mut same, mut ties, mut wrong) = (0usize, 0usize, 0usize, 0usize);
    let mut kls: Vec<f64> = Vec::new();
    let mut off = off;
    for _ in 0..n_docs {
        let rd = |off: &mut usize| {
            let v = u32::from_le_bytes(b[*off..*off + 4].try_into().unwrap());
            *off += 4;
            v
        };
        let len = rd(&mut off) as usize;
        let ids: Vec<usize> = (0..len).map(|_| rd(&mut off) as usize).collect();
        let pre = tf.doc_logits(&ids);
        let vsz = pre.as_ref().map(|p| p.len() / len.max(1)).unwrap_or(0);
        for (pos, &tok) in ids.iter().enumerate() {
            let lse_h = f32::from_le_bytes(b[off..off + 4].try_into().unwrap()) as f64;
            off += 4;
            let top: Vec<usize> = (0..k).map(|_| rd(&mut off) as usize).collect();
            let hl: Vec<f64> = (0..k).map(|j| f32::from_le_bytes(b[off + 4 * j..off + 4 * j + 4].try_into().unwrap()) as f64).collect();
            off += 4 * k;
            let ours: &[f32] = match &pre {
                Some(p) => &p[pos * vsz..(pos + 1) * vsz],
                None => tf.fwd(tok, pos),
            };
            let m = ours.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x)) as f64;
            let lse_o = m + ours.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln();
            let (mut kl, mut ph, mut qo) = (0f64, 0f64, 0f64);
            for j in 0..k {
                let lp = hl[j] - lse_h;
                let lq = ours[top[j]] as f64 - lse_o;
                kl += lp.exp() * (lp - lq);
                ph += lp.exp();
                qo += lq.exp();
            }
            let (pt, qt) = ((1.0 - ph).max(0.0), (1.0 - qo).max(1e-12));
            if pt > 1e-9 {
                kl += pt * (pt / qt).ln();
            }
            kls.push(kl.max(0.0));
            let o = argmax(ours);
            if o == top[0] {
                same += 1;
            } else if let Some(j) = top.iter().position(|&t| t == o) {
                if hl[0] - hl[j] < 0.1 { ties += 1 } else { wrong += 1 }
            } else {
                wrong += 1;
            }
            n += 1;
        }
    }
    let mean = kls.iter().sum::<f64>() / n as f64;
    let mut sorted = kls.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p99 = sorted[(n * 99 / 100).min(n - 1)];
    let agree = (same + ties) as f64 / n as f64;
    let label = if gg { "native weights (vs llama.cpp)".to_string() } else { fmt_label(fmt, act) };
    println!("eval: {checkpoint} | {label} | {n_docs} docs, {n} positions, top-{k} | {:.1}s ({:.2} tok/s)", t0.elapsed().as_secs_f64(), n as f64 / t0.elapsed().as_secs_f64());
    println!("  KL(HF||ours) mean {mean:.5} | p99 {p99:.4} | max {:.4}", sorted[n - 1]);
    println!("  top-1: same {same}, near-tie {ties}, different {wrong} -> agreement {:.1}%", agree * 100.0);
    // GGUF: same weights as the reference, only int8 activations and float order differ -> Q8-level rule
    let (kl_max, agree_min) = if gg { (0.01, 0.97) } else { match fmt {
        quant::WFmt::F32 => (1e-4, 1.0),
        quant::WFmt::Q8 => (0.01, 0.97),
        quant::WFmt::Q4 => (0.05, 0.90),
    } };
    let pass = mean <= kl_max && agree >= agree_min;
    println!("{}: mean KL {mean:.5} (<= {kl_max}), top-1 agreement {:.1}% (>= {:.0}%)", if pass { "PASS" } else { "FAIL" }, agree * 100.0, agree_min * 100.0);
    if !pass {
        std::process::exit(1);
    }
}

/// Greedy generation for a GGUF model. The prompt is given as token ids ("-i 248045,846,198"),
/// because text encoding for this tokenizer is not wired up yet; output is decoded to text.
fn gen_q35(checkpoint: &str, prompt: &str, steps: usize, mtp: Option<&str>, k: usize) {
    let mut m = open_q35(checkpoint);
    let vocab = q35_vocab(&m);
    if let Some(mp) = mtp {
        // speculative decoding with the MTP head: same output as plain greedy, faster
        m.load_mtp(Path::new(mp)).unwrap_or_else(|e| {
            eprintln!("MTP head {mp}: {e}");
            std::process::exit(1)
        });
        let ids = q35_prompt(&m, prompt);
        let mut out = std::io::stdout().lock();
        for &tk in &ids {
            out.write_all(&vocab[tk]).unwrap();
        }
        let n_new = if steps == 0 || steps == 256 { 256 } else { steps };
        let st = m.generate_spec(&ids, n_new, (k > 0).then_some(k), |t| {
            out.write_all(&vocab[t]).unwrap();
            out.flush().unwrap();
            t != 248046
        });
        eprintln!("\n---\nprompt {} tok in {:.2}s | generated {} tok, decode {:.2} tok/s | MTP k={}: accepted {:.0}%, {:.2} drafts/round, {:.2} tok/round | peak RSS {:.0} MB",
            ids.len(), st.prefill_s, st.produced, st.produced as f64 / st.decode_s, if k == 0 { "auto".to_string() } else { k.to_string() },
            100.0 * st.accepted as f64 / st.drafted.max(1) as f64, st.drafted as f64 / st.rounds.max(1) as f64,
            st.produced as f64 / st.rounds.max(1) as f64, peak_rss_mb());
        return;
    }
    let ids = q35_prompt(&m, prompt);
    let n_new = if steps == 0 || steps == 256 { 256 } else { steps };
    let t = Instant::now();
    let mut logits = m.prefill(&ids, 0).to_vec();
    let pre = t.elapsed().as_secs_f64();
    {
        let (tm, _, all) = m.prof;
        let (ta, tr) = (m.prof_attn, m.prof_recur);
        eprintln!("prefill: {} tok, chunks of {} | ternary matmuls {:.0}% | attention {:.0}% | DeltaNet {:.0}% | rest {:.0}%",
            ids.len(), qwen35::prefill_chunk(), 100.0 * tm / all, 100.0 * ta / all, 100.0 * tr / all, 100.0 * (all - tm - ta - tr) / all);
        m.prof = (0.0, 0.0, 0.0);
        m.prof_attn = 0.0;
        m.prof_recur = 0.0;
    }
    let mut out = std::io::stdout().lock();
    for &tk in &ids {
        out.write_all(&vocab[tk]).unwrap();
    }
    let t = Instant::now();
    let mut pos = ids.len();
    let mut gen = 0;
    let mut gen_ids = Vec::new();
    for _ in 0..n_new {
        let nx = argmax(&logits);
        gen_ids.push(nx.to_string());
        out.write_all(&vocab[nx]).unwrap();
        out.flush().unwrap();
        gen += 1;
        if nx == 248046 || pos + 1 >= m.cfg.seq_len {
            break;
        }
        logits = m.forward(nx, pos).to_vec();
        pos += 1;
    }
    let dec = t.elapsed().as_secs_f64();
    eprintln!("\ngreedy ids: {}", gen_ids.join(" "));
    let (tm, fm, all) = m.prof;
    eprintln!("time: ternary matmuls {:.0}% | float matmuls {:.0}% | rest (attention, delta rule, norms, Hadamard) {:.0}%",
        100.0 * tm / all, 100.0 * fm / all, 100.0 * (all - tm - fm) / all);
    eprintln!("---\nprompt {} tok in {:.2}s ({:.2} tok/s) | generated {gen} tok, decode {:.2} tok/s | peak RSS {:.0} MB",
        ids.len(), pre, ids.len() as f64 / pre, (gen.max(1) - 1) as f64 / dec.max(1e-9), peak_rss_mb());
}

/// `cpurun27 run`: the answer only (greedy; speculative with the model's own MTP head when it has
/// one), and one line of speed on stderr.
fn run_q35(checkpoint: &str, prompt: &str, steps: usize) {
    let mut m = open_q35(checkpoint);
    let vocab = q35_vocab(&m);
    let own_head = std::env::var("CPURUN_MTP").map_or(true, |v| v != "0") && m.gguf.u("qwen35.nextn_predict_layers").unwrap_or(0) > 0;
    if own_head {
        if let Err(e) = m.load_mtp(Path::new(checkpoint)) {
            eprintln!("MTP head: {e} (continuing without)");
        }
    }
    let ids = q35_prompt(&m, prompt);
    let n_new = if steps == 256 { 4096 } else if steps == 0 { m.cfg.seq_len } else { steps };
    let mut out = std::io::stdout().lock();
    let t = Instant::now();
    let (n, pre) = if m.has_mtp() {
        let st = m.generate_spec(&ids, n_new, None, |t| {
            if t != 248046 {
                out.write_all(&vocab[t]).unwrap();
                out.flush().unwrap();
            }
            t != 248046
        });
        (st.produced, st.prefill_s)
    } else {
        let mut logits = m.prefill(&ids, 0).to_vec();
        let pre = t.elapsed().as_secs_f64();
        let mut pos = ids.len();
        let mut n = 0;
        while n < n_new && pos + 1 < m.cfg.seq_len {
            let nx = argmax(&logits);
            n += 1;
            if nx == 248046 {
                break;
            }
            out.write_all(&vocab[nx]).unwrap();
            out.flush().unwrap();
            logits = m.forward(nx, pos).to_vec();
            pos += 1;
        }
        (n, pre)
    };
    let dec = t.elapsed().as_secs_f64() - pre;
    writeln!(out).unwrap();
    eprintln!("[{} prompt tokens in {:.1} s, {} tokens at {:.1} tok/s, {:.1} GB RAM]", ids.len(), pre, n, n as f64 / dec.max(1e-9), peak_rss_mb() / 1000.0);
}

/// GGUF prompt: comma-separated token ids, or text. Text is a user message in the chat template
/// (thinking off) unless it already contains "<|im_start|>".
fn q35_prompt(m: &qwen35::Qwen35, prompt: &str) -> Vec<usize> {
    let is_ids = !prompt.trim().is_empty() && prompt.chars().all(|c| c.is_ascii_digit() || c == ',' || c.is_whitespace());
    if is_ids {
        return prompt.split(|c: char| c == ',' || c.is_whitespace()).filter_map(|s| s.parse().ok()).collect();
    }
    let codec = text::Codec::gguf(&m.gguf).unwrap_or_else(|e| {
        eprintln!("tokenizer: {e}");
        std::process::exit(1)
    });
    let text = if prompt.contains("<|im_start|>") {
        prompt.to_string()
    } else {
        format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", if prompt.is_empty() { "Hello!" } else { prompt })
    };
    codec.encode(&text)
}

/// Token strings from the GGUF vocabulary, byte-level BPE (GPT-2 style) mapped back to bytes.
fn q35_vocab(m: &qwen35::Qwen35) -> Vec<Vec<u8>> {
    // GPT-2 bytes_to_unicode: printable bytes map to themselves, the rest to U+0100..
    let mut u2b = std::collections::HashMap::new();
    let mut n = 0u32;
    for b in 0u32..256 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let ch = if printable { b } else { n += 1; 255 + n };
        u2b.insert(char::from_u32(ch).unwrap(), b as u8);
    }
    let toks = m.gguf.kv.get("tokenizer.ggml.tokens").and_then(|v| v.as_arr()).unwrap_or(&[]);
    toks.iter().map(|t| {
        let s = t.as_s().unwrap_or("");
        if s.starts_with("<|") && s.ends_with("|>") {
            return s.as_bytes().to_vec();
        }
        s.chars().map(|c| u2b.get(&c).copied().unwrap_or(b'?')).collect()
    }).collect()
}

/// GGUF: batched prefill and deferred commit must give exactly the token-by-token numbers.
/// Costs behind speculative decoding: one main-model step with 1..5 tokens (deferred verify, as
/// generate_spec does it) and one MTP draft step, after a short prompt.
fn spec_bench(checkpoint: &str, mtp: Option<&str>) {
    let mut m = open_q35(checkpoint);
    let ids = q35_prompt(&m, "Write a short story about a robot who learns to paint, in about 150 words.");
    m.prefill(&ids, 0);
    let n = ids.len();
    let reps = 12;
    let mut base = 0.0;
    for nt in 1..=5 {
        let toks: Vec<usize> = (0..nt).map(|i| ids[i % n]).collect();
        m.forward_batch(&toks, n, true, true); // warm
        let t = Instant::now();
        for _ in 0..reps {
            m.forward_batch(&toks, n, true, true);
        }
        let e = t.elapsed().as_secs_f64() / reps as f64;
        if nt == 1 {
            base = e;
        }
        println!("verify {nt} token(s): {:.1} ms = {:.2}x one token ({:.2}x per extra token)", e * 1e3, e / base,
            if nt > 1 { (e / base - 1.0) / (nt - 1) as f64 } else { 0.0 });
    }
    if let Some(p) = mtp {
        m.load_mtp(Path::new(p)).unwrap_or_else(|e| {
            eprintln!("MTP head {p}: {e}");
            std::process::exit(1)
        });
        let h = vec![0.01f32; m.cfg.dim];
        m.mtp_step(&h, ids[0], 1, false);
        let t = Instant::now();
        for _ in 0..reps {
            m.mtp_step(&h, ids[0], 1, false);
        }
        let e = t.elapsed().as_secs_f64() / reps as f64;
        let t = Instant::now();
        for _ in 0..reps {
            m.mtp_step(&h, ids[0], 1, true);
        }
        let ek = t.elapsed().as_secs_f64() / reps as f64;
        println!("MTP draft step: {:.1} ms = {:.2}x one token | catch-up (K/V only): {:.1} ms", e * 1e3, e / base, ek * 1e3);
    }
}

fn check_q35_batch(checkpoint: &str, prompt: &str) {
    let mut m = open_q35(checkpoint);
    let ids: Vec<usize> = prompt.split(|c: char| c == ',' || c.is_whitespace()).filter_map(|s| s.parse().ok()).collect();
    let ids = if ids.len() >= 6 { ids } else { vec![248045, 846, 198, 3710, 369, 279, 6511, 314] };
    let n = ids.len();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    // reference: one token at a time
    let t = Instant::now();
    let mut seq_logits = Vec::new();
    for (p, &tk) in ids.iter().enumerate() {
        seq_logits.push(m.forward(tk, p).to_vec());
    }
    let seq_s = t.elapsed().as_secs_f64();
    let after_seq = m.forward(ids[0], n).to_vec(); // one more step on top of the full sequence
    // batched prefill
    let t = Instant::now();
    let last = m.prefill(&ids, 0).to_vec();
    let bat_s = t.elapsed().as_secs_f64();
    let after_bat = m.forward(ids[0], n).to_vec();
    println!("batched prefill: {n} tokens sequential {:.2} tok/s, batched {:.2} tok/s ({:.2}x)", n as f64 / seq_s, n as f64 / bat_s, seq_s / bat_s);
    let ok1 = bits(&last) == bits(&seq_logits[n - 1]) && bits(&after_bat) == bits(&after_seq);
    println!("  last logits + next step identical: {ok1}");
    // deferred verify: prefix of k tokens sequentially, then 3 tokens deferred, keep 2, continue
    let k = n - 4;
    m.prefill(&ids[..k], 0);
    m.forward_batch(&ids[k..k + 3], k, true, true);
    let v = m.cfg.vocab;
    let verify_logits: Vec<f32> = m_blogits(&m, 3 * v);
    let ok2 = (0..3).all(|j| bits(&verify_logits[j * v..(j + 1) * v]) == bits(&seq_logits[k + j]));
    m.commit(2);
    let cont = m.forward(ids[k + 2], k + 2).to_vec();
    let ok3 = bits(&cont) == bits(&seq_logits[k + 2]);
    println!("  deferred verify logits identical: {ok2} | commit(2) then continue identical: {ok3}");
    let pass = ok1 && ok2 && ok3;
    println!("{}", if pass { "PASS" } else { "FAIL" });
    if !pass {
        std::process::exit(1);
    }
}

/// Ceiling for serving several requests at once: one pass over the weights for nt tokens
/// (deferred forward_batch at a short context, then discarded), tokens per second against nt.
fn batch_speed(checkpoint: &str) {
    let mut m = open_q35(checkpoint);
    let ids: Vec<usize> = (0..128).map(|i| 1000 + 37 * i).collect();
    m.prefill(&ids, 0);
    let mut base = 0.0;
    for nt in std::env::var("BSPEED_NT").ok().map(|v| v.split(",").filter_map(|x| x.parse().ok()).collect::<Vec<usize>>()).unwrap_or(vec![1usize, 2, 4, 6, 8, 12, 16]) {
        let toks = &ids[..nt];
        m.forward_batch(toks, ids.len(), true, false);
        m.commit(0); // warm
        let reps = 6;
        let t = Instant::now();
        for _ in 0..reps {
            m.forward_batch(toks, ids.len(), true, false);
            m.commit(0);
        }
        let s = t.elapsed().as_secs_f64() / reps as f64;
        let tps = nt as f64 / s;
        if nt == 1 {
            base = tps;
        }
        println!("nt {nt:>2}: {:>6.1} ms per pass, {tps:>6.1} tok/s ({:.2}x one token)", s * 1e3, tps / base);
    }
}

/// Several sequences in one forward_multi step give exactly the logits of each sequence stepped
/// alone, and their states advance the same (checked over a few steps).
fn check_multi(checkpoint: &str) {
    let mut m = open_q35(checkpoint);
    let v = m.cfg.vocab;
    let prompts: Vec<Vec<usize>> = vec![
        (0..40).map(|i| 1000 + 37 * i).collect(),
        (0..7).map(|i| 5000 + 11 * i).collect(),
        (0..90).map(|i| 300 + 101 * i).collect(),
    ];
    let steps = 5;
    let bits = |x: &[f32]| x.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    // reference: each sequence alone, greedy
    let mut want: Vec<Vec<Vec<u32>>> = Vec::new();
    let mut toks: Vec<Vec<usize>> = Vec::new();
    for p in &prompts {
        let mut st = m.new_state();
        m.swap_state(&mut st);
        let mut l = m.prefill(p, 0).to_vec();
        let (mut w, mut tk) = (Vec::new(), Vec::new());
        for s in 0..steps {
            let t = argmax(&l);
            tk.push(t);
            l = m.forward(t, p.len() + s).to_vec();
            w.push(bits(&l));
        }
        m.swap_state(&mut st);
        want.push(w);
        toks.push(tk);
    }
    // all three at once
    let mut states: Vec<qwen35::SeqState> = prompts.iter().map(|_| m.new_state()).collect();
    for (p, st) in prompts.iter().zip(states.iter_mut()) {
        m.swap_state(st);
        m.prefill(p, 0);
        m.swap_state(st);
    }
    let mut ok = true;
    let t0 = Instant::now();
    for s in 0..steps {
        let tk: Vec<usize> = toks.iter().map(|t| t[s]).collect();
        let pos: Vec<usize> = prompts.iter().map(|p| p.len() + s).collect();
        let mut refs: Vec<&mut qwen35::SeqState> = states.iter_mut().collect();
        m.forward_multi(&tk, &pos, &mut refs);
        let got = m.batch_logits();
        for i in 0..prompts.len() {
            let same = bits(&got[i * v..(i + 1) * v]) == want[i][s];
            if !same {
                let d = got[i * v..(i + 1) * v].iter().zip(&want[i][s]).map(|(a, b)| (a - f32::from_bits(*b)).abs()).fold(0f32, f32::max);
                println!("step {s} sequence {i}: differs (max |d| {d:.2e})");
            }
            ok &= same;
        }
    }
    println!("{} sequences x {steps} steps in {:.2} s: {}", prompts.len(), t0.elapsed().as_secs_f64(), if ok { "PASS (bit-identical)" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}

fn m_blogits(m: &qwen35::Qwen35, n: usize) -> Vec<f32> {
    m.batch_logits()[..n].to_vec()
}

/// GGUF + MTP head: speculative greedy must equal plain greedy; compare speed.
fn check_q35_spec(checkpoint: &str, mtp: &str, prompt: &str, n: usize, k: usize) {
    let mut m = open_q35(checkpoint);
    m.load_mtp(Path::new(mtp)).unwrap_or_else(|e| {
        eprintln!("MTP head {mtp}: {e}");
        std::process::exit(1)
    });
    eprintln!("mtp: {mtp} | {:.0} MB ({}) | RSS {:.0} MB", m.mtp.as_ref().unwrap().bytes as f64 / 1e6, m.mtp.as_ref().unwrap().fmt.name(), peak_rss_mb());
    let ids: Vec<usize> = prompt.split(|c: char| c == ',' || c.is_whitespace()).filter_map(|s| s.parse().ok()).collect();
    let ids = if ids.is_empty() { vec![248045, 846, 198, 3710, 369, 279, 6511, 314, 28506, 30, 248046, 198, 248045, 74455, 198] } else { ids };
    let n = if n == 256 { 64 } else { n }; // -n default is 256 for the HF path; 64 is enough here
    // plain greedy
    let t = Instant::now();
    let mut plain = Vec::new();
    let mut lg = m.prefill(&ids, 0).to_vec();
    let pre = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut pos = ids.len();
    while plain.len() < n {
        let nx = argmax(&lg);
        plain.push(nx);
        if plain.len() >= n { break; }
        lg = m.forward(nx, pos).to_vec();
        pos += 1;
    }
    let plain_dec = t.elapsed().as_secs_f64();
    // speculative
    let mut spec = Vec::new();
    let st = m.generate_spec(&ids, n, (k > 0).then_some(k), |t| { spec.push(t); true });
    let same = plain.iter().zip(&spec).take_while(|(a, b)| a == b).count();
    println!("spec check (MTP, k={k}): prompt {} tok, {n} new tokens", ids.len());
    println!("  plain: prefill {:.2}s, decode {:.2} tok/s", pre, (n - 1) as f64 / plain_dec);
    println!("  spec:  prefill+catch-up {:.2}s, decode {:.2} tok/s ({:.2}x) | {} rounds, accepted {}/{} ({:.0}%), {:.2} tok/round",
        st.prefill_s, st.produced as f64 / st.decode_s, (st.produced as f64 / st.decode_s) / ((n - 1) as f64 / plain_dec),
        st.rounds, st.accepted, st.drafted, 100.0 * st.accepted as f64 / st.drafted.max(1) as f64, st.produced as f64 / st.rounds.max(1) as f64);
    println!("  rounds with k=1..4: {:?}", &st.by_k[1..]);
    println!("  time: draft {:.0}% verify {:.0}% catch-up {:.0}%", 100.0 * st.draft_s / st.decode_s, 100.0 * st.verify_s / st.decode_s, 100.0 * st.catchup_s / st.decode_s);
    println!("  tokens identical {same}/{n}");
    let pass = same == n && spec.len() == n;
    println!("{}", if pass { "PASS" } else { "FAIL" });
    if !pass {
        std::process::exit(1);
    }
}
