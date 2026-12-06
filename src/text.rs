//! Text in / text out for both model formats.
//! - llama2.c: our own BPE (`tokenizer.rs`), prompt starts with BOS, BOS also ends a story
//! - Hugging Face: the `tokenizers` crate on `tokenizer.json`, stop on the eos ids

use crate::tokenizer::{Tokenizer, BOS};
use std::path::Path;

pub enum Codec {
    Llama2 {
        tok: Tokenizer,
        prev: usize,
    },
    Hf {
        tok: tokenizers::Tokenizer,
        eos: Vec<usize>,
        bos: usize,
        ids: Vec<u32>,
        printed: usize, // bytes of the decoded text already emitted
    },
}

fn read_json(path: &Path) -> Option<serde_json::Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// eos_token_id may be a number or a list
fn ids_of(v: &serde_json::Value) -> Vec<usize> {
    match v {
        serde_json::Value::Number(n) => n.as_u64().map(|x| vec![x as usize]).unwrap_or_default(),
        serde_json::Value::Array(a) => a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect(),
        _ => vec![],
    }
}

impl Codec {
    pub fn llama2(path: &str, vocab_size: usize) -> std::io::Result<Self> {
        Ok(Codec::Llama2 { tok: Tokenizer::load(path, vocab_size)?, prev: BOS })
    }

    pub fn hf(dir: &str) -> Result<Self, String> {
        let dir = Path::new(dir);
        let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
        let mut eos = Vec::new();
        let mut bos = 0;
        for f in ["config.json", "generation_config.json"] {
            if let Some(v) = read_json(&dir.join(f)) {
                eos.extend(ids_of(&v["eos_token_id"]));
                if let Some(b) = v["bos_token_id"].as_u64() {
                    bos = b as usize;
                }
            }
        }
        eos.sort_unstable();
        eos.dedup();
        Ok(Codec::Hf { tok, eos, bos, ids: Vec::new(), printed: 0 })
    }

    /// Tokenizer built from a GGUF's own vocabulary (byte-level BPE, "qwen35" pre-tokenizer): the
    /// tokenizer.json equivalent is assembled in memory and loaded with the `tokenizers` crate.
    /// Control / user-defined tokens (types 3 and 4) become special added tokens.
    pub fn gguf(g: &crate::gguf::Gguf) -> Result<Self, String> {
        let kv = |k: &str| g.kv.get(k);
        let pre = kv("tokenizer.ggml.pre").and_then(|v| v.as_s()).unwrap_or("");
        let model = kv("tokenizer.ggml.model").and_then(|v| v.as_s()).unwrap_or("");
        if model != "gpt2" || !matches!(pre, "qwen35" | "qwen2") {
            return Err(format!("GGUF tokenizer {model}/{pre} not supported (need gpt2/qwen35)"));
        }
        let toks = kv("tokenizer.ggml.tokens").and_then(|v| v.as_arr()).ok_or("no tokenizer.ggml.tokens")?;
        let types = kv("tokenizer.ggml.token_type").and_then(|v| v.as_arr()).ok_or("no token_type")?;
        let merges = kv("tokenizer.ggml.merges").and_then(|v| v.as_arr()).ok_or("no merges")?;
        let mut vocab = serde_json::Map::new();
        let mut added = Vec::new();
        for (i, (t, ty)) in toks.iter().zip(types).enumerate() {
            let t = t.as_s().unwrap_or("");
            let ty = match ty {
                crate::gguf::Val::I(v) => *v,
                crate::gguf::Val::U(v) => *v as i64,
                _ => 1,
            };
            vocab.insert(t.to_string(), serde_json::json!(i));
            if ty == 3 || ty == 4 {
                added.push(serde_json::json!({"id": i, "content": t, "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": false, "special": true}));
            }
        }
        let merges: Vec<serde_json::Value> = merges.iter().filter_map(|m| m.as_s()).map(|m| serde_json::json!(m)).collect();
        let regex = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            .replace("\\\\", "\\");
        let j = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": added,
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
                "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                "vocab": vocab, "merges": merges}
        });
        let tok: tokenizers::Tokenizer = serde_json::to_string(&j).map_err(|e| e.to_string())?.parse().map_err(|e: tokenizers::Error| e.to_string())?;
        let id = |k: &str| kv(k).and_then(|v| v.as_u()).map(|v| v as usize);
        let mut eos: Vec<usize> = id("tokenizer.ggml.eos_token_id").into_iter().collect();
        // chat end markers also stop generation
        for name in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(i) = toks.iter().position(|t| t.as_s() == Some(name)) {
                eos.push(i);
            }
        }
        eos.sort_unstable();
        eos.dedup();
        let bos = id("tokenizer.ggml.bos_token_id").unwrap_or(0);
        Ok(Codec::Hf { tok, eos, bos, ids: Vec::new(), printed: 0 })
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        match self {
            Codec::Llama2 { tok, .. } => tok.encode(text, true, false),
            Codec::Hf { tok, bos, .. } => {
                let ids: Vec<usize> = tok
                    .encode(text, false)
                    .map(|e| e.get_ids().iter().map(|&i| i as usize).collect())
                    .unwrap_or_default();
                if ids.is_empty() {
                    vec![*bos] // need at least one token to start from
                } else {
                    ids
                }
            }
        }
    }

    pub fn is_stop(&self, token: usize) -> bool {
        match self {
            Codec::Llama2 { .. } => token == BOS,
            Codec::Hf { eos, .. } => eos.contains(&token),
        }
    }

    /// Start a sequence with its first token; returns text to print for it.
    pub fn start(&mut self, first: usize) -> Vec<u8> {
        match self {
            Codec::Llama2 { prev, .. } => {
                *prev = first;
                Vec::new() // first token is BOS: nothing to print
            }
            Codec::Hf { ids, printed, .. } => {
                ids.clear();
                *printed = 0;
                self.push(first)
            }
        }
    }

    /// Append a token; returns the new bytes to print.
    pub fn push(&mut self, token: usize) -> Vec<u8> {
        match self {
            Codec::Llama2 { tok, prev } => {
                let piece = tok.decode(*prev, token);
                *prev = token;
                piece
            }
            Codec::Hf { tok, ids, printed, .. } => {
                ids.push(token as u32);
                // Byte-level BPE can split one character across tokens, so decode the
                // whole sequence and emit only the new, complete part.
                let text = tok.decode(ids, false).unwrap_or_default();
                if text.ends_with('\u{FFFD}') || text.len() < *printed {
                    return Vec::new(); // wait for the rest of a multi-byte character
                }
                let new = text.as_bytes()[*printed..].to_vec();
                *printed = text.len();
                new
            }
        }
    }

    /// Detokenizer state of its own (one per concurrent request), started like `start`.
    pub fn detok(&self, first: usize) -> Detok {
        let mut d = Detok { ids: vec![first as u32], printed: 0, prev: first };
        if let Codec::Hf { tok, .. } = self {
            d.printed = tok.decode(&d.ids, false).unwrap_or_default().len();
        }
        d
    }

    /// `push` with the state in `d`.
    pub fn piece(&self, d: &mut Detok, token: usize) -> Vec<u8> {
        match self {
            Codec::Llama2 { tok, .. } => {
                let piece = tok.decode(d.prev, token);
                d.prev = token;
                piece
            }
            Codec::Hf { tok, .. } => {
                d.ids.push(token as u32);
                let text = tok.decode(&d.ids, false).unwrap_or_default();
                if text.ends_with('\u{FFFD}') || text.len() < d.printed {
                    return Vec::new();
                }
                let new = text.as_bytes()[d.printed..].to_vec();
                d.printed = text.len();
                new
            }
        }
    }
}

/// Per-request detokenizer state (see `Codec::detok`).
pub struct Detok {
    ids: Vec<u32>,
    printed: usize,
    prev: usize,
}
