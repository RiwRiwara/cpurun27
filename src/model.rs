//! Llama-family transformer. Two loaders, one forward pass:
//!  - llama2.c checkpoint (`.bin`: 7 x i32 header + f32 weights), mmap'd, zero-copy
//!  - Hugging Face directory (`config.json` + `model.safetensors`, bf16/f32), e.g. Qwen3
//! With a quantized weight format (Q8/Q4) the matmul weights are quantized at load time.

use crate::kernels::{dot, rmsnorm, rmsnorm_inplace, softmax};
use crate::quant::{bf16_to_f32, Act, Linear, QBuf, Stack, WFmt, GS};
use std::collections::HashMap;
use memmap2::Mmap;
use rayon::prelude::*;
use std::borrow::Cow;
use std::fs::File;
use std::path::Path;
use std::time::Instant;

type W = Cow<'static, [f32]>;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeStyle {
    /// rotate adjacent pairs (x0,x1),(x2,x3)... — llama2.c / Meta layout
    Interleaved,
    /// rotate (x[j], x[j+hd/2]) — Hugging Face "rotate_half" layout
    Half,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub arch: String,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub seq_len: usize,
    pub rope_theta: f32,
    pub rope_style: RopeStyle,
    pub norm_eps: f32,
    pub qk_norm: bool,
}

impl Config {
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

/// Token embedding table. Only one row is read per token, so bf16 tables stay in the mmap
/// and a row is widened to f32 on lookup (saves vocab x dim x 4 bytes of RAM).
enum Emb {
    F32(W),
    Bf16(&'static [u8]),
}

impl Emb {
    fn row(&self, tok: usize, dim: usize, out: &mut [f32]) {
        match self {
            Emb::F32(w) => out.copy_from_slice(&w[tok * dim..(tok + 1) * dim]),
            Emb::Bf16(raw) => bf16_to_f32(&raw[tok * dim * 2..(tok + 1) * dim * 2], out),
        }
    }
}

struct Weights {
    token_embedding: Emb, // (vocab, dim) — row lookup only
    rms_att: W,         // (layer, dim)
    wq: Stack,          // (layer, q_dim, dim)
    wk: Stack,          // (layer, kv_dim, dim)
    wv: Stack,          // (layer, kv_dim, dim)
    wo: Stack,          // (layer, dim, q_dim)
    q_norm: Option<W>,  // (layer, head_dim)  — Qwen3 QK-norm
    k_norm: Option<W>,  // (layer, head_dim)
    rms_ffn: W,         // (layer, dim)
    w1: Stack,          // (layer, hidden, dim)  gate
    w2: Stack,          // (layer, dim, hidden)  down
    w3: Stack,          // (layer, hidden, dim)  up
    rms_final: W,       // (dim)
    wcls: Linear,       // (vocab, dim)
}

/// Activation buffers, reused for every token.
struct RunState {
    x: Vec<f32>,        // residual stream (dim)
    xb: Vec<f32>,       // normed input (dim)
    xb2: Vec<f32>,      // block output (dim)
    attn_out: Vec<f32>, // attention output (q_dim)
    hb: Vec<f32>,
    hb2: Vec<f32>,
    q: Vec<f32>,
    att: Vec<f32>, // (n_heads, seq_len)
    logits: Vec<f32>,
    key_cache: Vec<f32>,   // (layer, seq_len, kv_dim)
    value_cache: Vec<f32>, // (layer, seq_len, kv_dim)
    xq: QBuf,              // quantized matmul input (Q8 mode)
    xq_up: QBuf,           // quantized input of the FFN gate/up matmuls (may be int16)
}

/// Wall-clock time per part of the forward pass, summed over all tokens.
#[derive(Default)]
pub struct Profile {
    qkv: f64,  // rmsnorm + q/k/v matmuls
    attn: f64, // QK-norm + RoPE + attention over the KV cache
    wo: f64,   // output projection + residual
    ffn: f64,  // rmsnorm + w1/w3/w2 + SwiGLU + residual
    cls: f64,  // final norm + classifier (vocab-sized matmul)
    tokens: usize,
}

impl Profile {
    pub fn summary(&self) -> String {
        let parts = [("qkv", self.qkv), ("attn", self.attn), ("wo", self.wo), ("ffn", self.ffn), ("cls", self.cls)];
        let total: f64 = parts.iter().map(|p| p.1).sum();
        if total == 0.0 {
            return String::new();
        }
        let mut s = format!("decode time/token {:.2} ms |", total * 1e3 / self.tokens.max(1) as f64);
        for (name, t) in parts {
            s += &format!(" {name} {:.0}%", t / total * 100.0);
        }
        s
    }
}

#[inline]
fn lap(t: &mut Instant) -> f64 {
    let now = Instant::now();
    let d = (now - *t).as_secs_f64();
    *t = now;
    d
}

/// Optional capture of intermediate activations, for golden tests.
#[derive(Default)]
pub struct Trace {
    pub layers: Vec<Vec<f32>>, // residual stream after each layer
    pub final_norm: Vec<f32>,  // after the final rmsnorm
}

pub struct Transformer {
    pub config: Config,
    pub profile: Profile,
    pub q8: bool, // activations are quantized (true for every quantized weight format)
    pub fmt: WFmt,
    pub trace: Option<Trace>,
    inv_freq: Vec<f32>, // RoPE frequencies, head_dim/2
    acts: (Act, Act),   // activation precision: (most matmuls, FFN gate/up input)
    w: Weights,
    s: RunState,
    b: Option<Batch>, // prefill buffers, allocated on first use
    vlogits: Vec<f32>, // verify: logits of every token in the batch (B, vocab)
    vtmp: Vec<f32>,    // verify: transposed classifier output (vocab, B)
    pub calib: Option<Calib>, // when set, `forward` records activation statistics
}

/// Importance of each input channel of every matmul: sum of x² over calibration tokens
/// (llama.cpp calls this an importance matrix). 4-bit quantization uses it to spend its few levels
/// on the weights that meet large activations. Layout: (layer, channels) per site.
#[derive(Clone)]
pub struct Calib {
    pub att: Vec<f64>, // input of wq/wk/wv (layer, dim)
    pub wo: Vec<f64>,  // input of wo (layer, q_dim)
    pub ffn: Vec<f64>, // input of w1/w3 (layer, dim)
    pub w2: Vec<f64>,  // input of w2 (layer, hidden)
    pub tokens: usize,
}

const IMAT_MAGIC: &[u8; 8] = b"RIWIMAT1";
const QCACHE_MAGIC: &[u8; 8] = b"RIWQC001";

/// State of the quantized-weights cache while a model loads.
enum QCache {
    Off,
    Read(std::io::BufReader<File>),
    Write(std::io::BufWriter<File>, std::path::PathBuf, std::path::PathBuf), // writer, tmp path, final path
}

impl QCache {
    /// Read the cache if its key matches, else start writing a new one (to a temp file, renamed when complete).
    fn open(path: &Path, key: &str) -> Self {
        use std::io::{Read, Write};
        if let Ok(f) = File::open(path) {
            let mut r = std::io::BufReader::with_capacity(8 << 20, f);
            let mut magic = [0u8; 8];
            let mut len = [0u8; 4];
            if r.read_exact(&mut magic).is_ok() && &magic == QCACHE_MAGIC && r.read_exact(&mut len).is_ok() {
                let mut k = vec![0u8; u32::from_le_bytes(len) as usize];
                if r.read_exact(&mut k).is_ok() && k == key.as_bytes() {
                    eprintln!("q4 cache: {}", path.display());
                    return QCache::Read(r);
                }
            }
        }
        let tmp = path.with_extension("cache.tmp");
        match File::create(&tmp) {
            Ok(f) => {
                let mut w = std::io::BufWriter::with_capacity(8 << 20, f);
                let ok = w.write_all(QCACHE_MAGIC).is_ok()
                    && w.write_all(&(key.len() as u32).to_le_bytes()).is_ok()
                    && w.write_all(key.as_bytes()).is_ok();
                if ok {
                    eprintln!("q4 cache: building {} (next loads will be fast)", path.display());
                    return QCache::Write(w, tmp, path.to_path_buf());
                }
                QCache::Off
            }
            Err(e) => {
                eprintln!("q4 cache: cannot write {}: {e}", tmp.display());
                QCache::Off
            }
        }
    }
    fn finish(self) -> std::io::Result<()> {
        if let QCache::Write(w, tmp, path) = self {
            let f = w.into_inner().map_err(|e| e.into_error())?;
            f.sync_all()?;
            std::fs::rename(&tmp, &path)?;
        }
        Ok(())
    }
}

impl Calib {
    pub fn new(c: &Config) -> Self {
        let l = c.n_layers;
        Calib { att: vec![0.0; l * c.dim], wo: vec![0.0; l * c.q_dim()], ffn: vec![0.0; l * c.dim], w2: vec![0.0; l * c.hidden_dim], tokens: 0 }
    }
    fn add(acc: &mut [f64], x: &[f32]) {
        for (a, &v) in acc.iter_mut().zip(x) {
            *a += (v as f64) * (v as f64);
        }
    }
    /// File: magic, u32 tokens, u32 lengths of the four arrays, then mean x² as f32.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut b: Vec<u8> = IMAT_MAGIC.to_vec();
        b.extend((self.tokens as u32).to_le_bytes());
        let arrs = [&self.att, &self.wo, &self.ffn, &self.w2];
        for a in arrs {
            b.extend((a.len() as u32).to_le_bytes());
        }
        let n = self.tokens.max(1) as f64;
        for a in arrs {
            for &v in a.iter() {
                b.extend(((v / n) as f32).to_le_bytes());
            }
        }
        std::fs::write(path, b)
    }
}

/// Mean x² per input channel, loaded from `<dir>/imatrix.bin`, as f32 (layer, channels) per site.
pub struct Imatrix {
    pub att: Vec<f32>,
    pub wo: Vec<f32>,
    pub ffn: Vec<f32>,
    pub w2: Vec<f32>,
    pub tokens: usize,
}

impl Imatrix {
    pub fn load(path: &Path, c: &Config) -> std::io::Result<Self> {
        let b = std::fs::read(path)?;
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {m}", path.display()));
        if b.len() < 28 || &b[..8] != IMAT_MAGIC {
            return Err(bad("not an imatrix file"));
        }
        let u = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
        let tokens = u(8);
        let lens = [u(12), u(16), u(20), u(24)];
        let l = c.n_layers;
        if lens != [l * c.dim, l * c.q_dim(), l * c.dim, l * c.hidden_dim] || b.len() != 28 + 4 * lens.iter().sum::<usize>() {
            return Err(bad("shape does not match this model"));
        }
        let mut off = 28;
        let mut take = |n: usize| {
            let v: Vec<f32> = b[off..off + 4 * n].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
            off += 4 * n;
            v
        };
        Ok(Imatrix { att: take(lens[0]), wo: take(lens[1]), ffn: take(lens[2]), w2: take(lens[3]), tokens })
    }
}

/// Prompt tokens processed together in one batched forward pass.
pub const PREFILL_CHUNK: usize = 64;

/// Activation buffers for a batch of tokens: row t of each matrix belongs to token t.
struct Batch {
    x: Vec<f32>,        // (B, dim) residual streams
    xb: Vec<f32>,       // (B, dim)
    xb2: Vec<f32>,      // (B, dim)
    attn_out: Vec<f32>, // (B, q_dim)
    hb: Vec<f32>,       // (B, hidden)
    hb2: Vec<f32>,      // (B, hidden)
    q: Vec<f32>,        // (B, q_dim)
    att: Vec<f32>,      // (B, n_heads, seq_len)
    tmp: Vec<f32>,      // matmul output before transpose, (max_out, B)
    xq: QBuf,
    xq_up: QBuf,
}

fn leak_mmap(path: &Path) -> std::io::Result<&'static [u8]> {
    let file = File::open(path)?;
    // Leaked on purpose: the mapping lives for the whole program.
    let mmap: &'static Mmap = Box::leak(Box::new(unsafe { Mmap::map(&file)? }));
    Ok(&mmap[..])
}

/// The output classifier (vocab x dim) decides every token and is the most sensitive matmul,
/// so in Q4 mode it stays Q8 (as llama.cpp's Q4_K_M keeps its output layer at higher precision).
fn cls_fmt(fmt: WFmt) -> WFmt {
    if fmt == WFmt::Q4 {
        WFmt::Q8
    } else {
        fmt
    }
}

/// Format of one layer's tensor. Experiment switches for mixed-precision Q4 (Q4 mode only):
///   CPURUN_Q4_KEEP=w1,w2,...     these tensors stay Q8 (in every layer, or only in CPURUN_Q4_KEEP_LAYERS)
///   CPURUN_Q4_KEEP_LAYERS=0-3    these layers stay Q8 (all tensors, or only those in CPURUN_Q4_KEEP)
fn layer_fmt(fmt: WFmt, site: &str, layer: usize, _n_layers: usize) -> WFmt {
    if fmt != WFmt::Q4 {
        return fmt;
    }
    // default recipe (like llama.cpp Q4_K_M): attention values and FFN down-projection stay Q8;
    // CPURUN_Q4_KEEP=none for Q4 everywhere
    let sites: Vec<String> = match std::env::var("CPURUN_Q4_KEEP") {
        Ok(v) if v == "none" => Vec::new(),
        Ok(v) => v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
        Err(_) => vec!["wv".into(), "w2".into()],
    };
    let layers: Option<(usize, usize)> = std::env::var("CPURUN_Q4_KEEP_LAYERS").ok().and_then(|v| {
        let (a, b) = v.split_once('-').unwrap_or((&v, &v));
        Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
    });
    let site_hit = sites.iter().any(|s| s == site);
    let layer_hit = layers.is_some_and(|(a, b)| (a..=b).contains(&layer));
    let keep = match (sites.is_empty(), layers.is_none()) {
        (true, true) => false,
        (false, true) => site_hit,
        (true, false) => layer_hit,
        (false, false) => site_hit && layer_hit,
    };
    if keep {
        WFmt::Q8
    } else {
        WFmt::Q4
    }
}

fn io_err(msg: String) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, msg)
}

impl Transformer {
    /// `path` is a llama2.c `.bin` file or a Hugging Face model directory.
    /// `act` sets the precision of quantized activations in Q8 mode.
    pub fn open(path: &str, fmt: WFmt, act: Act, max_seq: usize) -> std::io::Result<Self> {
        let p = Path::new(path);
        let mut m = if p.is_dir() { Self::load_hf(p, fmt, max_seq)? } else { Self::load_llama2c(p, fmt)? };
        m.fmt = fmt;
        let c = &m.config;
        let (main, up) = match act {
            Act::I8 => (Act::I8, Act::I8),
            Act::I16 => (Act::I16, Act::I16),
            Act::Mix => (Act::I8, Act::I16),
        };
        m.s.xq = QBuf::new(c.dim.max(c.hidden_dim).max(c.q_dim()), main);
        m.s.xq_up = QBuf::new(c.dim, up);
        m.acts = (main, up);
        Ok(m)
    }

    /// Bytes of matmul weights read per token (what memory bandwidth has to move).
    pub fn weight_bytes(&self) -> usize {
        let w = &self.w;
        [&w.wq, &w.wk, &w.wv, &w.wo, &w.w1, &w.w2, &w.w3].iter().map(|l| l.bytes()).sum::<usize>() + w.wcls.bytes()
    }

    /// Per-tensor format summary (mixed-precision Q4 keeps some layers at Q8).
    pub fn format_summary(&self) -> String {
        let w = &self.w;
        let parts = [("wq", &w.wq), ("wk", &w.wk), ("wv", &w.wv), ("wo", &w.wo), ("w1", &w.w1), ("w2", &w.w2), ("w3", &w.w3)];
        parts.iter().map(|(n, s)| format!("{n}: {}", s.summary())).collect::<Vec<_>>().join(" | ")
    }

    fn load_llama2c(path: &Path, fmt: WFmt) -> std::io::Result<Self> {
        let bytes = leak_mmap(path)?;
        let hdr = |i: usize| i32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        let vocab_raw = hdr(5);
        let (dim, n_heads) = (hdr(0) as usize, hdr(3) as usize);
        let config = Config {
            arch: "llama2.c".into(),
            dim,
            hidden_dim: hdr(1) as usize,
            n_layers: hdr(2) as usize,
            n_heads,
            n_kv_heads: hdr(4) as usize,
            head_dim: dim / n_heads,
            vocab_size: vocab_raw.unsigned_abs() as usize,
            seq_len: hdr(6) as usize,
            rope_theta: 10000.0,
            rope_style: RopeStyle::Interleaved,
            norm_eps: 1e-5,
            qk_norm: false,
        };
        let shared_classifier = vocab_raw > 0;

        // Header is 28 bytes; mmap is page-aligned, so offset 28 is 4-byte aligned for f32.
        let floats: &'static [f32] = unsafe {
            std::slice::from_raw_parts(bytes.as_ptr().add(28) as *const f32, (bytes.len() - 28) / 4)
        };
        let c = &config;
        let (l, dim, kv, hid) = (c.n_layers, c.dim, c.kv_dim(), c.hidden_dim);
        let mut off = 0usize;
        let mut take = |n: usize| -> &'static [f32] {
            let s = &floats[off..off + n];
            off += n;
            s
        };
        let token_embedding = take(c.vocab_size * dim);
        let rms_att = take(l * dim);
        let wq = take(l * dim * dim);
        let wk = take(l * dim * kv);
        let wv = take(l * dim * kv);
        let wo = take(l * dim * dim);
        let rms_ffn = take(l * dim);
        let w1 = take(l * dim * hid);
        let w2 = take(l * hid * dim);
        let w3 = take(l * dim * hid);
        let rms_final = take(dim);
        let _freq_cis = take(c.seq_len * c.head_dim); // legacy RoPE tables (real+imag), unused
        let wcls = if shared_classifier { token_embedding } else { take(c.vocab_size * dim) };

        let nl = c.n_layers;
        let lin = |site: &str, w: &'static [f32]| Stack::new(Cow::Borrowed(w), nl, |l| layer_fmt(fmt, site, l, nl));
        let w = Weights {
            token_embedding: Emb::F32(Cow::Borrowed(token_embedding)),
            rms_att: Cow::Borrowed(rms_att),
            wq: lin("wq", wq),
            wk: lin("wk", wk),
            wv: lin("wv", wv),
            wo: lin("wo", wo),
            q_norm: None,
            k_norm: None,
            rms_ffn: Cow::Borrowed(rms_ffn),
            w1: lin("w1", w1),
            w2: lin("w2", w2),
            w3: lin("w3", w3),
            rms_final: Cow::Borrowed(rms_final),
            wcls: Linear::new(Cow::Borrowed(wcls), cls_fmt(fmt)),
        };
        Ok(Self::assemble(config, w, fmt != WFmt::F32))
    }

    fn load_hf(dir: &Path, fmt: WFmt, max_seq: usize) -> std::io::Result<Self> {
        let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)
            .map_err(|e| io_err(format!("config.json: {e}")))?;
        let num = |k: &str| cfg[k].as_u64().map(|v| v as usize);
        let need = |k: &str| num(k).ok_or_else(|| io_err(format!("config.json: missing {k}")));
        let dim = need("hidden_size")?;
        let n_heads = need("num_attention_heads")?;
        let arch = cfg["model_type"].as_str().unwrap_or("?").to_string();
        let config = Config {
            qk_norm: arch == "qwen3",
            arch,
            dim,
            hidden_dim: need("intermediate_size")?,
            n_layers: need("num_hidden_layers")?,
            n_heads,
            n_kv_heads: num("num_key_value_heads").unwrap_or(n_heads),
            head_dim: num("head_dim").unwrap_or(dim / n_heads),
            vocab_size: need("vocab_size")?,
            seq_len: num("max_position_embeddings").unwrap_or(2048).min(max_seq),
            rope_theta: cfg["rope_theta"].as_f64().unwrap_or(10000.0) as f32,
            rope_style: RopeStyle::Half,
            norm_eps: cfg["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
        };

        // safetensors: one file, or several listed in model.safetensors.index.json. Each file is
        // u64 header length + JSON header + raw tensor bytes; all files are mmap'd, nothing is copied yet.
        let index = dir.join("model.safetensors.index.json");
        let mut files: Vec<String> = if index.exists() {
            let idx: serde_json::Value = serde_json::from_slice(&std::fs::read(&index)?)
                .map_err(|e| io_err(format!("model.safetensors.index.json: {e}")))?;
            let map = idx["weight_map"].as_object().ok_or_else(|| io_err("index has no weight_map".into()))?;
            map.values().filter_map(|v| v.as_str().map(str::to_string)).collect()
        } else {
            vec!["model.safetensors".to_string()]
        };
        files.sort();
        files.dedup();
        // Tensors are read one at a time with pread into a temporary buffer and quantized from there,
        // so peak memory is the quantized model plus one tensor, not the whole file.
        use std::io::Read;
        use std::os::unix::fs::FileExt;
        let mut handles: Vec<File> = Vec::new();
        let mut tensors: HashMap<String, (String, usize, usize, usize)> = HashMap::new(); // dtype, file, start, end
        for (fi, f) in files.iter().enumerate() {
            let mut file = File::open(dir.join(f))?;
            let mut len8 = [0u8; 8];
            file.read_exact(&mut len8)?;
            let hlen = u64::from_le_bytes(len8) as usize;
            let mut hbuf = vec![0u8; hlen];
            file.read_exact(&mut hbuf)?;
            let header: serde_json::Value =
                serde_json::from_slice(&hbuf).map_err(|e| io_err(format!("{f} header: {e}")))?;
            for (name, t) in header.as_object().into_iter().flatten() {
                if name == "__metadata__" {
                    continue;
                }
                let off = &t["data_offsets"];
                let base = 8 + hlen;
                let (a, b) = (off[0].as_u64().unwrap_or(0) as usize, off[1].as_u64().unwrap_or(0) as usize);
                tensors.insert(name.clone(), (t["dtype"].as_str().unwrap_or("?").to_string(), fi, base + a, base + b));
            }
            handles.push(file);
        }
        let raw = |name: &str| -> std::io::Result<(&str, Vec<u8>)> {
            let (d, fi, a, b) = tensors.get(name).ok_or_else(|| io_err(format!("missing tensor {name}")))?;
            let mut buf = vec![0u8; b - a];
            handles[*fi].read_exact_at(&mut buf, *a as u64)?;
            Ok((d.as_str(), buf))
        };
        // small tensors (norms) as f32
        let get = |name: &str| -> std::io::Result<Vec<f32>> {
            let (dtype, r) = raw(name)?;
            match dtype {
                "BF16" => {
                    let mut out = vec![0f32; r.len() / 2];
                    bf16_to_f32(&r, &mut out);
                    Ok(out)
                }
                "F32" => Ok(r.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()),
                d => Err(io_err(format!("{name}: dtype {d} not supported (only BF16, F32)"))),
            }
        };
        // a matmul weight: bf16 is read and quantized piece by piece straight from the file
        // importance matrix from `-m calib`, used for Q4 weights (CPURUN_NO_IMATRIX=1 ignores it)
        let imat_path = dir.join("imatrix.bin");
        let imat = if fmt == WFmt::Q4 && imat_path.exists() && !std::env::var("CPURUN_NO_IMATRIX").is_ok_and(|v| v == "1") {
            let m = Imatrix::load(&imat_path, &config)?;
            eprintln!("imatrix: {} ({} calibration tokens)", imat_path.display(), m.tokens);
            Some(m)
        } else {
            if fmt == WFmt::Q4 {
                eprintln!("warning: no {} — Q4 quality is much lower without it; run `-m calib` once first", imat_path.display());
            }
            None
        };
        let lin_imp = |name: &str, f: WFmt, imp: Option<&[f32]>| -> std::io::Result<Linear> {
            let (d, fi, a, b) = tensors.get(name).ok_or_else(|| io_err(format!("missing tensor {name}")))?;
            if d == "BF16" {
                let file = &handles[*fi];
                let imp = if f == WFmt::Q4 { imp } else { None };
                Linear::from_bf16_reader_imp((b - a) / 2, f, imp, |start, buf| file.read_exact_at(buf, (*a + start * 2) as u64))
            } else {
                Ok(Linear::new(Cow::Owned(get(name)?), f))
            }
        };
        // Quantized-weights cache: Q4 quantization (importance-weighted scale search) takes seconds,
        // so the result is saved to <dir>/q4.cache and read back on later loads. The key covers
        // everything that changes the result; any change rebuilds it. CPURUN_NO_CACHE=1 skips it.
        let qc = std::cell::RefCell::new(QCache::Off);
        if fmt == WFmt::Q4 && !std::env::var("CPURUN_NO_CACHE").is_ok_and(|v| v == "1") {
            let stamp = |p: &Path| {
                std::fs::metadata(p).map(|m| {
                    let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
                    format!("{}@{}", m.len(), t)
                }).unwrap_or_else(|_| "-".into())
            };
            let env = |k: &str| std::env::var(k).unwrap_or_default();
            let key = format!(
                "q4 v1 | keep={} | keep_layers={} | outl={} | imatrix={} | files={}",
                env("CPURUN_Q4_KEEP"),
                env("CPURUN_Q4_KEEP_LAYERS"),
                crate::quant::q4_outliers(),
                if imat.is_some() { stamp(&imat_path) } else { "none".into() },
                files.iter().map(|f| stamp(&dir.join(f))).collect::<Vec<_>>().join(",")
            );
            *qc.borrow_mut() = QCache::open(&dir.join("q4.cache"), &key);
        }
        let lin_imp = |name: &str, f: WFmt, imp: Option<&[f32]>| -> std::io::Result<Linear> {
            if let QCache::Read(r) = &mut *qc.borrow_mut() {
                return Linear::read_from(r);
            }
            let l = lin_imp(name, f, imp)?;
            if let QCache::Write(w, ..) = &mut *qc.borrow_mut() {
                l.write_to(w)?;
            }
            Ok(l)
        };
        let lin_one = |name: &str, f: WFmt| lin_imp(name, f, None);
        let nl = config.n_layers;
        // one tensor per layer, each in its own format (mixed precision), built one at a time
        let stack = |site: &str, suffix: &str| -> std::io::Result<Stack> {
            let layers = (0..nl)
                .map(|l| {
                    let imp = imat.as_ref().map(|m| {
                        let (arr, n) = match site {
                            "wq" | "wk" | "wv" => (&m.att, config.dim),
                            "wo" => (&m.wo, config.q_dim()),
                            "w1" | "w3" => (&m.ffn, config.dim),
                            _ => (&m.w2, config.hidden_dim),
                        };
                        &arr[l * n..(l + 1) * n]
                    });
                    lin_imp(&format!("model.layers.{l}.{suffix}"), layer_fmt(fmt, site, l, nl), imp)
                })
                .collect::<std::io::Result<Vec<_>>>()?;
            Ok(Stack::from_layers(layers))
        };
        let norms = |suffix: &str| -> std::io::Result<W> {
            let mut all = Vec::new();
            for l in 0..nl {
                all.extend(get(&format!("model.layers.{l}.{suffix}"))?);
            }
            Ok(Cow::Owned(all))
        };

        // the embedding table gets its own long-lived mapping: rows are read on demand
        let token_embedding = match tensors.get("model.embed_tokens.weight") {
            Some((d, fi, a, b)) if d == "BF16" => Emb::Bf16(&leak_mmap(&dir.join(&files[*fi]))?[*a..*b]),
            _ => Emb::F32(Cow::Owned(get("model.embed_tokens.weight")?)),
        };
        let cls_name = if tensors.contains_key("lm_head.weight") { "lm_head.weight" } else { "model.embed_tokens.weight" };
        let w = Weights {
            rms_att: norms("input_layernorm.weight")?,
            wq: stack("wq", "self_attn.q_proj.weight")?,
            wk: stack("wk", "self_attn.k_proj.weight")?,
            wv: stack("wv", "self_attn.v_proj.weight")?,
            wo: stack("wo", "self_attn.o_proj.weight")?,
            q_norm: if config.qk_norm { Some(norms("self_attn.q_norm.weight")?) } else { None },
            k_norm: if config.qk_norm { Some(norms("self_attn.k_norm.weight")?) } else { None },
            rms_ffn: norms("post_attention_layernorm.weight")?,
            w1: stack("w1", "mlp.gate_proj.weight")?,
            w2: stack("w2", "mlp.down_proj.weight")?,
            w3: stack("w3", "mlp.up_proj.weight")?,
            rms_final: Cow::Owned(get("model.norm.weight")?),
            wcls: lin_one(cls_name, cls_fmt(fmt))?, // tied models reuse the embedding table
            token_embedding,
        };
        qc.into_inner().finish()?;
        Ok(Self::assemble(config, w, fmt != WFmt::F32))
    }

    fn assemble(config: Config, w: Weights, q8: bool) -> Self {
        let c = &config;
        if q8 {
            assert!(
                c.dim % GS == 0 && c.hidden_dim % GS == 0 && c.q_dim() % GS == 0,
                "Q8 needs dim, hidden_dim and q_dim divisible by {GS}"
            );
        }
        let hd = c.head_dim;
        let inv_freq = (0..hd / 2).map(|j| 1.0f32 / c.rope_theta.powf((2 * j) as f32 / hd as f32)).collect();
        let (l, kv) = (c.n_layers, c.kv_dim());
        let s = RunState {
            x: vec![0.0; c.dim],
            xb: vec![0.0; c.dim],
            xb2: vec![0.0; c.dim],
            attn_out: vec![0.0; c.q_dim()],
            hb: vec![0.0; c.hidden_dim],
            hb2: vec![0.0; c.hidden_dim],
            q: vec![0.0; c.q_dim()],
            att: vec![0.0; c.n_heads * c.seq_len],
            logits: vec![0.0; c.vocab_size],
            key_cache: vec![0.0; l * c.seq_len * kv],
            value_cache: vec![0.0; l * c.seq_len * kv],
            xq: QBuf::new(0, Act::I8),    // sized in open()
            xq_up: QBuf::new(0, Act::I8), // sized in open()
        };
        Self { config, profile: Profile::default(), q8, fmt: WFmt::F32, trace: None, inv_freq, acts: (Act::I8, Act::I8), w, s, b: None, vlogits: Vec::new(), vtmp: Vec::new(), calib: None }
    }

    /// Run one token through the network at position `pos`; returns the logits.
    pub fn forward(&mut self, token: usize, pos: usize) -> &mut [f32] {
        let c = &self.config;
        let w = &self.w;
        let s = &mut self.s;
        let p = &mut self.profile;
        let trace = &mut self.trace;
        let calib = &mut self.calib;
        let inv_freq = &self.inv_freq;
        let q8 = self.q8;
        p.tokens += 1;
        if let Some(cb) = calib.as_mut() {
            cb.tokens += 1;
        }
        let mut t = Instant::now();

        let (dim, hd, hid, seq, eps) = (c.dim, c.head_dim, c.hidden_dim, c.seq_len, c.norm_eps);
        let (q_dim, kv_dim) = (c.q_dim(), c.kv_dim());
        let kv_mul = c.n_heads / c.n_kv_heads; // >1 for grouped-query attention

        w.token_embedding.row(token, dim, &mut s.x);
        if let Some(tr) = trace.as_mut() {
            tr.layers.clear();
        }

        for l in 0..c.n_layers {
            // ---- attention ----
            rmsnorm(&mut s.xb, &s.x, &w.rms_att[l * dim..(l + 1) * dim], eps);
            if let Some(cb) = calib.as_mut() {
                Calib::add(&mut cb.att[l * dim..(l + 1) * dim], &s.xb);
            }
            let loff = l * seq * kv_dim;
            let row = loff + pos * kv_dim..loff + (pos + 1) * kv_dim;
            if q8 {
                s.xq.quantize(&s.xb);
            }
            w.wq.matmul(&mut s.q, &s.xb, &s.xq, l, dim, "qkv");
            w.wk.matmul(&mut s.key_cache[row.clone()], &s.xb, &s.xq, l, dim, "qkv");
            w.wv.matmul(&mut s.value_cache[row.clone()], &s.xb, &s.xq, l, dim, "qkv");
            p.qkv += lap(&mut t);

            {
                let k = &mut s.key_cache[row];
                // QK-norm (Qwen3): RMSNorm on each head of q and k, before RoPE
                if let (Some(qn), Some(kn)) = (&w.q_norm, &w.k_norm) {
                    let (qn, kn) = (&qn[l * hd..(l + 1) * hd], &kn[l * hd..(l + 1) * hd]);
                    s.q.chunks_exact_mut(hd).for_each(|h| rmsnorm_inplace(h, qn, eps));
                    k.chunks_exact_mut(hd).for_each(|h| rmsnorm_inplace(h, kn, eps));
                }
                rope(&mut s.q, hd, pos, inv_freq, c.rope_style);
                rope(k, hd, pos, inv_freq, c.rope_style);
            }

            // multi-head attention, one rayon task per head
            let kcache = &s.key_cache[loff..loff + seq * kv_dim];
            let vcache = &s.value_cache[loff..loff + seq * kv_dim];
            let q = &s.q;
            let scale = 1.0 / (hd as f32).sqrt();
            s.attn_out
                .par_chunks_mut(hd)
                .zip(s.att.par_chunks_mut(seq))
                .enumerate()
                .for_each(|(h, (out, att))| {
                    let qh = &q[h * hd..(h + 1) * hd];
                    let kvh = (h / kv_mul) * hd;
                    for t in 0..=pos {
                        let k = &kcache[t * kv_dim + kvh..t * kv_dim + kvh + hd];
                        att[t] = dot(qh, k) * scale;
                    }
                    softmax(&mut att[..=pos]);
                    out.fill(0.0);
                    for t in 0..=pos {
                        let v = &vcache[t * kv_dim + kvh..t * kv_dim + kvh + hd];
                        let a = att[t];
                        for (o, &vi) in out.iter_mut().zip(v) {
                            *o += a * vi;
                        }
                    }
                });
            p.attn += lap(&mut t);

            if let Some(cb) = calib.as_mut() {
                Calib::add(&mut cb.wo[l * q_dim..(l + 1) * q_dim], &s.attn_out);
            }
            if q8 {
                s.xq.quantize(&s.attn_out);
            }
            w.wo.matmul(&mut s.xb2, &s.attn_out, &s.xq, l, q_dim, "wo");
            for (x, d) in s.x.iter_mut().zip(&s.xb2) {
                *x += d;
            }
            p.wo += lap(&mut t);

            // ---- feed-forward (SwiGLU) ----
            rmsnorm(&mut s.xb, &s.x, &w.rms_ffn[l * dim..(l + 1) * dim], eps);
            if let Some(cb) = calib.as_mut() {
                Calib::add(&mut cb.ffn[l * dim..(l + 1) * dim], &s.xb);
            }
            if q8 {
                s.xq_up.quantize(&s.xb);
            }
            w.w1.matmul(&mut s.hb, &s.xb, &s.xq_up, l, dim, "w13");
            w.w3.matmul(&mut s.hb2, &s.xb, &s.xq_up, l, dim, "w13");
            for (h, &g) in s.hb.iter_mut().zip(&s.hb2) {
                let v = *h;
                *h = v / (1.0 + (-v).exp()) * g; // silu(gate x) * (up x)
            }
            if let Some(cb) = calib.as_mut() {
                Calib::add(&mut cb.w2[l * hid..(l + 1) * hid], &s.hb);
            }
            if q8 {
                s.xq.quantize(&s.hb);
            }
            w.w2.matmul(&mut s.xb2, &s.hb, &s.xq, l, hid, "w2");
            for (x, d) in s.x.iter_mut().zip(&s.xb2) {
                *x += d;
            }
            p.ffn += lap(&mut t);
            if let Some(tr) = trace.as_mut() {
                tr.layers.push(s.x.clone());
            }
        }

        rmsnorm(&mut s.xb, &s.x, &w.rms_final, eps);
        if let Some(tr) = trace.as_mut() {
            tr.final_norm = s.xb.clone();
        }
        if q8 {
            s.xq.quantize(&s.xb);
        }
        w.wcls.matmul(&mut s.logits, &s.xb, &s.xq, 0, dim, "cls");
        p.cls += lap(&mut t);
        &mut s.logits
    }
}

impl Transformer {
    /// Run all `tokens` (positions `start..start+len`) through the network, filling the KV cache,
    /// and return the logits of the last one. Same math as calling `forward` per token,
    /// but each weight row is read once per chunk of up to PREFILL_CHUNK tokens instead of once per token.
    pub fn prefill(&mut self, tokens: &[usize], start: usize) -> &mut [f32] {
        assert!(!tokens.is_empty());
        assert!(start + tokens.len() <= self.config.seq_len, "prompt longer than seq_len");
        let chunks: Vec<&[usize]> = tokens.chunks(PREFILL_CHUNK).collect();
        let mut pos = start;
        for (i, chunk) in chunks.iter().enumerate() {
            self.forward_batch(chunk, pos, i + 1 == chunks.len());
            pos += chunk.len();
        }
        &mut self.s.logits
    }

    /// Run `tokens` at positions `pos0..pos0+len` (filling the KV cache) and return the logits of
    /// every one of them, row t = logits after token t. Used to check a speculative draft in one pass:
    /// the classifier rows are read once for all tokens. Same numbers as `forward` token by token.
    pub fn verify(&mut self, tokens: &[usize], pos0: usize) -> &[f32] {
        let nt = tokens.len();
        assert!(nt >= 1 && nt <= PREFILL_CHUNK, "verify takes 1..={PREFILL_CHUNK} tokens");
        assert!(pos0 + nt <= self.config.seq_len, "verify past seq_len");
        self.forward_batch(tokens, pos0, false);
        let (dim, vocab, eps) = (self.config.dim, self.config.vocab_size, self.config.norm_eps);
        if self.vlogits.len() < nt * vocab {
            self.vlogits.resize(nt.max(16) * vocab, 0.0);
            self.vtmp.resize(self.vlogits.len(), 0.0);
        }
        let b = self.b.as_mut().unwrap();
        for t in 0..nt {
            rmsnorm(&mut b.xb[t * dim..(t + 1) * dim], &b.x[t * dim..(t + 1) * dim], &self.w.rms_final, eps);
        }
        if self.q8 {
            b.xq.quantize(&b.xb[..nt * dim]);
        }
        let out = &mut self.vlogits[..nt * vocab];
        self.w.wcls.matmul_batch(out, &b.xb[..nt * dim], &b.xq, &mut self.vtmp, 0, dim, nt, "cls");
        &self.vlogits[..nt * vocab]
    }

    fn forward_batch(&mut self, tokens: &[usize], pos0: usize, want_logits: bool) {
        let nt = tokens.len();
        let c = &self.config;
        let (dim, hd, hid, seq, eps) = (c.dim, c.head_dim, c.hidden_dim, c.seq_len, c.norm_eps);
        let (q_dim, kv_dim, n_heads) = (c.q_dim(), c.kv_dim(), c.n_heads);
        let kv_mul = c.n_heads / c.n_kv_heads;
        if self.b.is_none() {
            let bsz = PREFILL_CHUNK;
            let max_n = dim.max(hid).max(q_dim);
            let max_out = max_n.max(kv_dim);
            self.b = Some(Batch {
                x: vec![0.0; bsz * dim],
                xb: vec![0.0; bsz * dim],
                xb2: vec![0.0; bsz * dim],
                attn_out: vec![0.0; bsz * q_dim],
                hb: vec![0.0; bsz * hid],
                hb2: vec![0.0; bsz * hid],
                q: vec![0.0; bsz * q_dim],
                att: vec![0.0; bsz * n_heads * seq],
                tmp: vec![0.0; max_out * bsz],
                xq: QBuf::new(bsz * max_n, self.acts.0),
                xq_up: QBuf::new(bsz * dim, self.acts.1),
            });
        }
        let c = &self.config;
        let w = &self.w;
        let s = &mut self.s;
        let b = self.b.as_mut().unwrap();
        let inv_freq = &self.inv_freq;
        let q8 = self.q8;

        for (t, &tok) in tokens.iter().enumerate() {
            w.token_embedding.row(tok, dim, &mut b.x[t * dim..(t + 1) * dim]);
        }
        let (x, xb, xb2) = (&mut b.x[..nt * dim], &mut b.xb[..nt * dim], &mut b.xb2[..nt * dim]);
        let attn_out = &mut b.attn_out[..nt * q_dim];
        let (hb, hb2) = (&mut b.hb[..nt * hid], &mut b.hb2[..nt * hid]);
        let q = &mut b.q[..nt * q_dim];

        for l in 0..c.n_layers {
            // ---- attention ----
            let rms = &w.rms_att[l * dim..(l + 1) * dim];
            for (o, xi) in xb.chunks_exact_mut(dim).zip(x.chunks_exact(dim)) {
                rmsnorm(o, xi, rms, eps);
            }
            if q8 {
                b.xq.quantize(xb);
            }
            let loff = l * seq * kv_dim;
            let rows = loff + pos0 * kv_dim..loff + (pos0 + nt) * kv_dim; // KV rows of this chunk
            w.wq.matmul_batch(q, xb, &b.xq, &mut b.tmp, l, dim, nt, "qkv");
            w.wk.matmul_batch(&mut s.key_cache[rows.clone()], xb, &b.xq, &mut b.tmp, l, dim, nt, "qkv");
            w.wv.matmul_batch(&mut s.value_cache[rows.clone()], xb, &b.xq, &mut b.tmp, l, dim, nt, "qkv");

            {
                let k = &mut s.key_cache[rows];
                for t in 0..nt {
                    let (qt, kt) = (&mut q[t * q_dim..(t + 1) * q_dim], &mut k[t * kv_dim..(t + 1) * kv_dim]);
                    if let (Some(qn), Some(kn)) = (&w.q_norm, &w.k_norm) {
                        let (qn, kn) = (&qn[l * hd..(l + 1) * hd], &kn[l * hd..(l + 1) * hd]);
                        qt.chunks_exact_mut(hd).for_each(|h| rmsnorm_inplace(h, qn, eps));
                        kt.chunks_exact_mut(hd).for_each(|h| rmsnorm_inplace(h, kn, eps));
                    }
                    rope(qt, hd, pos0 + t, inv_freq, c.rope_style);
                    rope(kt, hd, pos0 + t, inv_freq, c.rope_style);
                }
            }

            // causal attention: one task per (token, head); token t sees positions 0..=pos0+t
            let kcache = &s.key_cache[loff..loff + seq * kv_dim];
            let vcache = &s.value_cache[loff..loff + seq * kv_dim];
            let qr = &*q;
            let scale = 1.0 / (hd as f32).sqrt();
            attn_out
                .par_chunks_mut(hd)
                .zip(b.att[..nt * n_heads * seq].par_chunks_mut(seq))
                .enumerate()
                .for_each(|(idx, (out, att))| {
                    let (t, h) = (idx / n_heads, idx % n_heads);
                    let pos = pos0 + t;
                    let qh = &qr[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                    let kvh = (h / kv_mul) * hd;
                    for p in 0..=pos {
                        att[p] = dot(qh, &kcache[p * kv_dim + kvh..p * kv_dim + kvh + hd]) * scale;
                    }
                    softmax(&mut att[..=pos]);
                    out.fill(0.0);
                    for p in 0..=pos {
                        let v = &vcache[p * kv_dim + kvh..p * kv_dim + kvh + hd];
                        let a = att[p];
                        for (o, &vi) in out.iter_mut().zip(v) {
                            *o += a * vi;
                        }
                    }
                });

            if q8 {
                b.xq.quantize(attn_out);
            }
            w.wo.matmul_batch(xb2, attn_out, &b.xq, &mut b.tmp, l, q_dim, nt, "wo");
            for (xv, d) in x.iter_mut().zip(xb2.iter()) {
                *xv += d;
            }

            // ---- feed-forward (SwiGLU) ----
            let rms = &w.rms_ffn[l * dim..(l + 1) * dim];
            for (o, xi) in xb.chunks_exact_mut(dim).zip(x.chunks_exact(dim)) {
                rmsnorm(o, xi, rms, eps);
            }
            if q8 {
                b.xq_up.quantize(xb);
            }
            w.w1.matmul_batch(hb, xb, &b.xq_up, &mut b.tmp, l, dim, nt, "w13");
            w.w3.matmul_batch(hb2, xb, &b.xq_up, &mut b.tmp, l, dim, nt, "w13");
            for (h, &g) in hb.iter_mut().zip(hb2.iter()) {
                let v = *h;
                *h = v / (1.0 + (-v).exp()) * g;
            }
            if q8 {
                b.xq.quantize(hb);
            }
            w.w2.matmul_batch(xb2, hb, &b.xq, &mut b.tmp, l, hid, nt, "w2");
            for (xv, d) in x.iter_mut().zip(xb2.iter()) {
                *xv += d;
            }
        }

        if want_logits {
            // only the last token's logits are needed to start generating
            let last = &x[(nt - 1) * dim..nt * dim];
            rmsnorm(&mut s.xb, last, &w.rms_final, eps);
            if q8 {
                s.xq.quantize(&s.xb);
            }
            w.wcls.matmul(&mut s.logits, &s.xb, &s.xq, 0, dim, "cls");
        }
    }
}

/// Rotary position embedding, applied head by head (`v` holds whole heads of size `hd`).
fn rope(v: &mut [f32], hd: usize, pos: usize, inv_freq: &[f32], style: RopeStyle) {
    let half = hd / 2;
    for h in v.chunks_exact_mut(hd) {
        for (j, &f) in inv_freq.iter().enumerate() {
            let (sin, cos) = (pos as f32 * f).sin_cos();
            let (a, b) = match style {
                RopeStyle::Interleaved => (2 * j, 2 * j + 1),
                RopeStyle::Half => (j, j + half),
            };
            let (x0, x1) = (h[a], h[b]);
            h[a] = x0 * cos - x1 * sin;
            h[b] = x0 * sin + x1 * cos;
        }
    }
}
