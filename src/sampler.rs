//! Picks the next token from logits: greedy (temperature 0), or
//! temperature + top-p (nucleus) sampling.

use crate::kernels::softmax;

pub struct Sampler {
    temperature: f32,
    topp: f32,
    state: u64,
}

impl Sampler {
    pub fn new(temperature: f32, topp: f32, seed: u64) -> Self {
        Self { temperature, topp, state: seed.max(1) }
    }

    /// xorshift64* -> uniform f32 in [0, 1)
    fn rand(&mut self) -> f32 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        (self.state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / 16_777_216.0
    }

    pub fn sample(&mut self, logits: &mut [f32]) -> usize {
        if self.temperature == 0.0 {
            return argmax(logits);
        }
        for l in logits.iter_mut() {
            *l /= self.temperature;
        }
        softmax(logits);
        let coin = self.rand();
        if self.topp <= 0.0 || self.topp >= 1.0 {
            sample_mult(logits, coin)
        } else {
            sample_topp(logits, self.topp, coin)
        }
    }
}

fn argmax(p: &[f32]) -> usize {
    p.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b })
        .0
}

fn sample_mult(probs: &[f32], coin: f32) -> usize {
    let mut cdf = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p;
        if coin < cdf {
            return i;
        }
    }
    probs.len() - 1
}

fn sample_topp(probs: &[f32], topp: f32, coin: f32) -> usize {
    // tokens below this can never be in the nucleus; skipping them makes the sort cheap
    let cutoff = (1.0 - topp) / (probs.len() - 1) as f32;
    let mut cand: Vec<(usize, f32)> = probs
        .iter()
        .enumerate()
        .filter(|(_, &p)| p >= cutoff)
        .map(|(i, &p)| (i, p))
        .collect();
    cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let mut cum = 0.0;
    let mut last = cand.len() - 1;
    for (i, &(_, p)) in cand.iter().enumerate() {
        cum += p;
        if cum > topp {
            last = i;
            break;
        }
    }
    let r = coin * cum;
    let mut cdf = 0.0;
    for &(idx, p) in &cand[..=last] {
        cdf += p;
        if r < cdf {
            return idx;
        }
    }
    cand[last].0
}
