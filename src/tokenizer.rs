//! BPE tokenizer for llama2.c's `tokenizer.bin` (Llama 2 sentencepiece vocab, 32k).
//! Format: i32 max_token_length, then per token: f32 score, i32 len, len bytes.

use std::collections::HashMap;

pub const BOS: usize = 1;
pub const EOS: usize = 2;

pub struct Tokenizer {
    vocab: Vec<Vec<u8>>,
    scores: Vec<f32>,
    lookup: HashMap<Vec<u8>, usize>,
}

impl Tokenizer {
    pub fn load(path: &str, vocab_size: usize) -> std::io::Result<Self> {
        let data = std::fs::read(path)?;
        let rd_i32 = |p: usize| i32::from_le_bytes(data[p..p + 4].try_into().unwrap());
        let rd_f32 = |p: usize| f32::from_le_bytes(data[p..p + 4].try_into().unwrap());

        let mut vocab = Vec::with_capacity(vocab_size);
        let mut scores = Vec::with_capacity(vocab_size);
        let mut p = 4; // skip max_token_length
        for _ in 0..vocab_size {
            scores.push(rd_f32(p));
            let len = rd_i32(p + 4) as usize;
            p += 8;
            vocab.push(data[p..p + len].to_vec());
            p += len;
        }
        let lookup = vocab.iter().enumerate().map(|(i, v)| (v.clone(), i)).collect();
        Ok(Self { vocab, scores, lookup })
    }

    /// Bytes to print for `token`, given the token before it.
    pub fn decode(&self, prev: usize, token: usize) -> Vec<u8> {
        let mut piece: &[u8] = &self.vocab[token];
        // sentencepiece strips the leading space right after BOS
        if prev == BOS && piece.first() == Some(&b' ') {
            piece = &piece[1..];
        }
        // raw byte tokens look like "<0x0A>"
        if piece.len() == 6 && piece.starts_with(b"<0x") && piece[5] == b'>' {
            if let Some(b) = std::str::from_utf8(&piece[3..5])
                .ok()
                .and_then(|h| u8::from_str_radix(h, 16).ok())
            {
                return vec![b];
            }
        }
        piece.to_vec()
    }

    pub fn encode(&self, text: &str, bos: bool, eos: bool) -> Vec<usize> {
        let mut tokens = Vec::new();
        if bos {
            tokens.push(BOS);
        }
        // sentencepiece "add_dummy_prefix": a leading space before the text
        if !text.is_empty() {
            if let Some(&id) = self.lookup.get(b" ".as_slice()) {
                tokens.push(id);
            }
        }
        // one token per UTF-8 character, falling back to raw bytes (ids 3..=258)
        for ch in text.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf).as_bytes();
            match self.lookup.get(s) {
                Some(&id) => tokens.push(id),
                None => tokens.extend(s.iter().map(|&b| b as usize + 3)),
            }
        }
        // greedily merge the adjacent pair whose merged token has the best score
        let mut merged = Vec::new();
        loop {
            let mut best: Option<(f32, usize, usize)> = None;
            for i in 0..tokens.len().saturating_sub(1) {
                merged.clear();
                merged.extend_from_slice(&self.vocab[tokens[i]]);
                merged.extend_from_slice(&self.vocab[tokens[i + 1]]);
                if let Some(&id) = self.lookup.get(merged.as_slice()) {
                    if best.map_or(true, |(s, _, _)| self.scores[id] > s) {
                        best = Some((self.scores[id], i, id));
                    }
                }
            }
            match best {
                Some((_, i, id)) => {
                    tokens[i] = id;
                    tokens.remove(i + 1);
                }
                None => break,
            }
        }
        if eos {
            tokens.push(EOS);
        }
        tokens
    }
}
