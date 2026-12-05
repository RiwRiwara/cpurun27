//! Speculative decoding (greedy): a small draft model guesses `k` tokens one by one, the target
//! model checks all of them in one batched pass (`Transformer::verify`), and we keep the longest
//! prefix the target agrees with plus one token of the target's own. The output is exactly the
//! target's greedy output; only the speed changes (fewer passes over the big weights).

use crate::model::Transformer;
use std::time::Instant;

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0
}

#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub draft_s: f64,
    pub verify_s: f64,
}

impl Stats {
    pub fn summary(&self) -> String {
        format!(
            "spec: {} rounds | draft accepted {}/{} ({:.0}%) | {:.2} tok/round | draft {:.0}% of time, verify {:.0}%",
            self.rounds,
            self.accepted,
            self.drafted,
            100.0 * self.accepted as f64 / self.drafted.max(1) as f64,
            (self.accepted + self.rounds) as f64 / self.rounds.max(1) as f64,
            100.0 * self.draft_s / (self.draft_s + self.verify_s).max(1e-9),
            100.0 * self.verify_s / (self.draft_s + self.verify_s).max(1e-9),
        )
    }
}

/// Continue greedily after the prompt is already in both KV caches.
/// `first` is the target's token after the prompt (not yet fed), `pos` its position.
/// Calls `emit(token)` for each new token after `first` until `emit` returns false or `end` is reached
/// (no token is placed at position >= `end`). Returns the stats.
pub fn generate(
    target: &mut Transformer,
    draft: &mut Transformer,
    first: usize,
    mut pos: usize,
    end: usize,
    k: usize,
    mut emit: impl FnMut(usize) -> bool,
) -> Stats {
    let vocab = target.config.vocab_size;
    let mut st = Stats::default();
    let mut last = first;
    let mut drafts = Vec::with_capacity(k);
    let mut inp = Vec::with_capacity(k + 1);
    // `last` sits at `pos`; the next accepted token goes to pos+1.
    while pos + 1 < end {
        let kk = k.min(end - pos - 2); // keep every new token below `end`
        let t = Instant::now();
        drafts.clear();
        let mut tok = last;
        for i in 0..kk {
            tok = argmax(draft.forward(tok, pos + i));
            drafts.push(tok);
        }
        st.draft_s += t.elapsed().as_secs_f64();

        let t = Instant::now();
        inp.clear();
        inp.push(last);
        inp.extend_from_slice(&drafts);
        let lg = target.verify(&inp, pos);
        let mut m = 0;
        while m < kk && argmax(&lg[m * vocab..(m + 1) * vocab]) == drafts[m] {
            m += 1;
        }
        let bonus = argmax(&lg[m * vocab..(m + 1) * vocab]);
        st.verify_s += t.elapsed().as_secs_f64();
        st.rounds += 1;
        st.drafted += kk;
        st.accepted += m;

        if m == kk && kk > 0 {
            // the draft has not seen its own last guess yet; keep its KV cache in step
            let t = Instant::now();
            draft.forward(drafts[kk - 1], pos + kk);
            st.draft_s += t.elapsed().as_secs_f64();
        }
        for &d in drafts[..m].iter().chain(std::iter::once(&bonus)) {
            if !emit(d) {
                return st;
            }
        }
        pos += m + 1;
        last = bonus;
    }
    st
}
