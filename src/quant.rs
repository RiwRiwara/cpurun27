//! Q8: symmetric int8 quantization in groups of GS values (one f32 scale per group).
//!
//! Weights are quantized once at load time; activations are quantized right
//! before each matmul. The dot product then runs in int8 -> int32 and is
//! rescaled per group: sum_g dot_i8(w_g, x_g) * scale_w_g * scale_x_g.
//! 1 byte + 4/GS bytes per weight (1.125 B at GS=32) instead of 4 B for f32,
//! so a memory-bound decode should get up to ~3.5x faster.
//!
//! Q4: 4-bit weights (values -7..7, stored as two nibbles per byte), same groups of 32 with
//! one f32 scale: 0.5 + 4/32 = 0.625 bytes per weight, 1.8x less than Q8. Unpacked to int8
//! inside the kernel, so it reuses the same `sdot` dot products and activation formats.

use crate::kernels::matmul;
use rayon::prelude::*;
use std::borrow::Cow;

/// Group size. Must divide dim and hidden_dim (stories15M has dim 288 = 9 * 32).
pub const GS: usize = 32;

/// Quantize `x` into int8 values `q` and per-group scales `s`.
fn quantize_into(q: &mut [i8], s: &mut [f32], x: &[f32]) {
    for ((qg, sg), xg) in q.chunks_exact_mut(GS).zip(s.iter_mut()).zip(x.chunks_exact(GS)) {
        let amax = xg.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = amax / 127.0;
        *sg = scale;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for (qi, &xi) in qg.iter_mut().zip(xg) {
            // clamp to +-127 (never -128) so i8*i8 always fits in i16
            *qi = (xi * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// Debug switch: keep activations in f32 (Q8 weights only) at some matmul sites,
/// to find which quantized activations hurt accuracy.
/// CPURUN_ACT_F32=all, or a comma list of sites: qkv,wo,w13,w2,cls
fn act_f32(site: &str) -> bool {
    static SITES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let sites = SITES.get_or_init(|| {
        std::env::var("CPURUN_ACT_F32")
            .map(|v| v.split(',').map(|s| s.trim().to_string()).collect())
            .unwrap_or_default()
    });
    sites.iter().any(|s| s == "all" || s == "1" || s == site)
}

/// Largest int16 activation: 127*256 + 127, so every value splits exactly into two int8
/// planes, v = 256*hi + lo with hi in [-127, 127] and lo in [-128, 127] (see `QBuf::quantize`).
const I16_MAX: f32 = 32639.0;

/// Same as `quantize_into` but to int16 (range +-32639): ~256x finer steps, so one
/// outlier in a group no longer wipes out the precision of the other 31 values.
fn quantize_into_i16(q: &mut [i16], s: &mut [f32], x: &[f32]) {
    for ((qg, sg), xg) in q.chunks_exact_mut(GS).zip(s.iter_mut()).zip(x.chunks_exact(GS)) {
        let amax = xg.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = amax / I16_MAX;
        *sg = scale;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for (qi, &xi) in qg.iter_mut().zip(xg) {
            *qi = (xi * inv).round().clamp(-I16_MAX, I16_MAX) as i16;
        }
    }
}

/// Weight format of the matmul weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WFmt {
    F32,
    Q8,
    Q4,
}

impl WFmt {
    pub fn name(self) -> &'static str {
        match self {
            WFmt::F32 => "f32",
            WFmt::Q8 => "q8",
            WFmt::Q4 => "q4",
        }
    }
}

/// bf16 is the top half of an f32: widen by shifting 16 bits.
pub fn bf16_to_f32(raw: &[u8], out: &mut [f32]) {
    for (v, b) in out.iter_mut().zip(raw.chunks_exact(2)) {
        *v = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
    }
}

/// Bytes per Q4 group: 32 values x 4 bits.
const Q4B: usize = GS / 2;

/// Quantize one group of 32 weights to 4 bits. Byte j holds value j (low nibble) and value j+16
/// (high nibble), each stored as q+8 in 0..15, so NEON can unpack a group into two int8x16 halves.
/// The scale is picked by a small search (clipping the largest values a little often lowers the
/// total error) followed by a least-squares refit of the scale for the chosen integers.
fn quantize_q4_group(w: &[f32], out: &mut [u8]) -> f32 {
    quantize_q4_group_imp(w, out, None)
}

/// Q4 group with an optional importance per value (mean x² of the matching activation channel,
/// from calibration): the scale minimises sum imp_j * (w_j - s*q_j)². Without importance every value
/// counts the same. Tries 11 scales from 0.7x to 1.1x of amax/7, each also with a least-squares refit.
fn quantize_q4_group_imp(w: &[f32], out: &mut [u8], imp: Option<&[f32]>) -> f32 {
    let amax = w.iter().fold(0f32, |m, v| m.max(v.abs()));
    if amax == 0.0 {
        out.fill(0x88);
        return 0.0;
    }
    let mut wt = [1f32; GS];
    if let Some(m) = imp {
        // floor so that channels never seen active still count a little
        let mean = m[..GS].iter().sum::<f32>() / GS as f32;
        for j in 0..GS {
            wt[j] = m[j] + 0.02 * mean + 1e-12;
        }
    }
    let quant = |sc: f32, j: usize| (w[j] / sc).round().clamp(-7.0, 7.0);
    let err = |sc: f32| (0..GS).map(|j| wt[j] * (w[j] - quant(sc, j) * sc).powi(2)).sum::<f32>();
    let refit = |sc: f32| {
        let (a, b) = (0..GS).fold((0f32, 0f32), |(a, b), j| {
            let q = quant(sc, j);
            (a + wt[j] * w[j] * q, b + wt[j] * q * q)
        });
        if b > 0.0 { a / b } else { sc }
    };
    let mut best = amax / 7.0;
    let mut best_err = err(best);
    for k in 0..=10 {
        let sc0 = amax / 7.0 * (0.7 + 0.04 * k as f32);
        for sc in [sc0, refit(sc0)] {
            let e = err(sc);
            if sc > 0.0 && e < best_err {
                best = sc;
                best_err = e;
            }
        }
    }
    let sc = best;
    for j in 0..Q4B {
        let lo = (quant(sc, j) as i32 + 8) as u8;
        let hi = (quant(sc, j + Q4B) as i32 + 8) as u8;
        out[j] = lo | (hi << 4);
    }
    sc
}

/// Value j (0..32) of a packed Q4 group.
#[inline(always)]
fn q4_get(g: &[u8], j: usize) -> i8 {
    if j < Q4B {
        (g[j] & 0x0F) as i8 - 8
    } else {
        (g[j - Q4B] >> 4) as i8 - 8
    }
}

/// Precision of quantized activations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Act {
    I8,
    I16,
    /// int16 only for the FFN gate/up input (where Qwen's first-token outliers hurt), int8 elsewhere
    Mix,
}

/// Reusable buffer for a quantized activation vector.
pub struct QBuf {
    pub act: Act,
    pub q: Vec<i8>,
    pub q16: Vec<i16>,
    pub hi: Vec<i8>, // int16 activations as two int8 planes for `sdot`: q16 = 256*hi + lo
    pub lo: Vec<i8>,
    pub s: Vec<f32>,
    pub x8: Vec<i32>, // 8 * (sum of the quantized values) per group: Q4 kernels use unsigned nibbles and subtract this
}

impl QBuf {
    pub fn new(n: usize, act: Act) -> Self {
        assert!(act != Act::Mix, "QBuf holds one precision; Mix is resolved by the model");
        let (n8, n16) = if act == Act::I8 { (n, 0) } else { (0, n) };
        Self { act, q: vec![0; n8], q16: vec![0; n16], hi: vec![0; n16], lo: vec![0; n16], s: vec![0.0; n / GS], x8: vec![0; n / GS] }
    }
    pub fn quantize(&mut self, x: &[f32]) {
        let n = x.len();
        match self.act {
            Act::I8 => {
                quantize_into(&mut self.q[..n], &mut self.s[..n / GS], x);
                for (d, g) in self.x8[..n / GS].iter_mut().zip(self.q[..n].chunks_exact(GS)) {
                    *d = 8 * g.iter().map(|&v| v as i32).sum::<i32>();
                }
            }
            Act::I16 => {
                quantize_into_i16(&mut self.q16[..n], &mut self.s[..n / GS], x);
                for (d, g) in self.x8[..n / GS].iter_mut().zip(self.q16[..n].chunks_exact(GS)) {
                    *d = 8 * g.iter().map(|&v| v as i32).sum::<i32>();
                }
                if use_sdot() {
                    for ((h, l), &v) in self.hi[..n].iter_mut().zip(&mut self.lo[..n]).zip(&self.q16[..n]) {
                        let v = v as i32;
                        let hv = (v + 128) >> 8; // floor((v+128)/256): lo lands in [-128, 127]
                        *h = hv as i8;
                        *l = (v - 256 * hv) as i8;
                    }
                }
            }
            Act::Mix => unreachable!(),
        }
    }
}

/// A stack of weight matrices (one per layer): f32 (borrowed from an mmap or owned), Q8 or Q4.
pub enum Linear {
    F32(Cow<'static, [f32]>),
    Q8 { q: Vec<i8>, s: Vec<f32> },
    Q4 { q: Vec<u8>, s: Vec<f32>, ol: Option<Box<Outliers>> }, // 16 bytes per group of 32
}

/// Outlier input channels of a Q4 matrix, kept exact in f32 (their Q4 weights are zero).
/// The channels that meet the largest activations (from the importance matrix) are where 4-bit error
/// hurts most; a handful per matrix costs ~3% of the Q4 size.
pub struct Outliers {
    pub cols: Vec<usize>, // K input channels
    pub w: Vec<f32>,      // (rows, K)
}

impl Outliers {
    /// The outlier channels of one input vector, contiguous.
    fn gather(&self, x: &[f32]) -> Vec<f32> {
        self.cols.iter().map(|&c| x[c]).collect()
    }
    /// sum_k w[i, k] * xk[k] (xk from `gather`): the outlier part of output row i
    #[inline(always)]
    fn row(&self, i: usize, xk: &[f32]) -> f32 {
        let k = xk.len();
        self.w[i * k..(i + 1) * k].iter().zip(xk).fold(0f32, |a, (w, x)| a + w * x)
    }
}

/// How many outlier channels per Q4 matrix (CPURUN_Q4_OUTL, default 16; 0 = none). Needs an imatrix.
pub fn q4_outliers() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("CPURUN_Q4_OUTL").ok().and_then(|v| v.parse().ok()).unwrap_or(16))
}

impl Linear {
    /// In Q8/Q4 mode an owned f32 buffer is dropped right after quantization.
    pub fn new(w: Cow<'static, [f32]>, fmt: WFmt) -> Self {
        if fmt == WFmt::F32 {
            return Linear::F32(w);
        }
        assert_eq!(w.len() % GS, 0, "weight size must be a multiple of GS={GS}");
        const CH: usize = 4096; // groups per rayon task
        let mut s = vec![0f32; w.len() / GS];
        if fmt == WFmt::Q4 {
            let mut q = vec![0u8; w.len() / 2];
            q.par_chunks_mut(Q4B * CH).zip(s.par_chunks_mut(CH)).zip(w[..].par_chunks(GS * CH)).for_each(|((q, s), w)| {
                for ((qg, sg), wg) in q.chunks_exact_mut(Q4B).zip(s.iter_mut()).zip(w.chunks_exact(GS)) {
                    *sg = quantize_q4_group(wg, qg);
                }
            });
            return Linear::Q4 { q, s, ol: None };
        }
        let mut q = vec![0i8; w.len()];
        q.par_chunks_mut(GS * CH)
            .zip(s.par_chunks_mut(CH))
            .zip(w[..].par_chunks(GS * CH))
            .for_each(|((q, s), w)| quantize_into(q, s, w));
        Linear::Q8 { q, s }
    }

    /// Build from a bf16 tensor of `n` values that is read in pieces: `read(start, buf)` fills
    /// `buf` with the bytes of values start.. (e.g. pread from the file). Only one piece is in
    /// memory at a time, so loading a 600 MB classifier does not need 600 MB of extra RAM.
    #[allow(dead_code)] // kept for tests and callers without an importance matrix
    pub fn from_bf16_reader(n: usize, fmt: WFmt, read: impl FnMut(usize, &mut [u8]) -> std::io::Result<()>) -> std::io::Result<Self> {
        Self::from_bf16_reader_imp(n, fmt, None, read)
    }

    /// Same, with an importance per input channel (`imp.len()` = row length) for Q4.
    pub fn from_bf16_reader_imp(
        n: usize, fmt: WFmt, imp: Option<&[f32]>, mut read: impl FnMut(usize, &mut [u8]) -> std::io::Result<()>,
    ) -> std::io::Result<Self> {
        const PIECE: usize = GS * 4096 * 32; // values per piece (8 MB of bf16), a multiple of GS
        let mut buf = vec![0u8; PIECE.min(n) * 2];
        let mut out = match fmt {
            WFmt::F32 => Linear::F32(Cow::Owned(vec![0f32; n])),
            WFmt::Q8 => Linear::Q8 { q: vec![0i8; n], s: vec![0f32; n / GS] },
            WFmt::Q4 => Linear::Q4 { q: vec![0u8; n / 2], s: vec![0f32; n / GS], ol: None },
        };
        assert!(fmt == WFmt::F32 || n % GS == 0, "weight size must be a multiple of GS={GS}");
        // Q4 + importance: the K most important input channels are kept exact (see Outliers)
        let mut outl = match (fmt, imp) {
            (WFmt::Q4, Some(m)) if q4_outliers() > 0 => {
                let k = q4_outliers().min(m.len());
                let mut idx: Vec<usize> = (0..m.len()).collect();
                idx.sort_by(|&a, &b| m[b].total_cmp(&m[a]));
                let mut cols = idx[..k].to_vec();
                cols.sort();
                let mut slot = vec![usize::MAX; m.len()]; // channel -> k
                for (j, &c) in cols.iter().enumerate() {
                    slot[c] = j;
                }
                Some((Outliers { w: vec![0f32; n / m.len() * k], cols }, slot, m.len()))
            }
            _ => None,
        };
        let mut start = 0;
        while start < n {
            let len = PIECE.min(n - start);
            let piece = &mut buf[..len * 2];
            read(start, piece)?;
            if let Some((o, slot, ncols)) = outl.as_mut() {
                let k = o.cols.len();
                for (e, b) in piece.chunks_exact_mut(2).enumerate() {
                    let idx = start + e;
                    let j = slot[idx % *ncols];
                    if j != usize::MAX {
                        o.w[(idx / *ncols) * k + j] = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
                        b.fill(0); // bf16 zero: this weight is carried by the outlier table
                    }
                }
            }
            let part = Linear::from_bf16_imp(piece, fmt, imp, start);
            let (g0, g1) = (start / GS, (start + len) / GS);
            match (&mut out, part) {
                (Linear::F32(Cow::Owned(o)), Linear::F32(p)) => o[start..start + len].copy_from_slice(&p),
                (Linear::Q8 { q, s }, Linear::Q8 { q: pq, s: ps }) => {
                    q[start..start + len].copy_from_slice(&pq);
                    s[g0..g1].copy_from_slice(&ps);
                }
                (Linear::Q4 { q, s, .. }, Linear::Q4 { q: pq, s: ps, .. }) => {
                    q[start / 2..(start + len) / 2].copy_from_slice(&pq);
                    s[g0..g1].copy_from_slice(&ps);
                }
                _ => unreachable!(),
            }
            start += len;
        }
        if let (Linear::Q4 { ol, .. }, Some((o, _, _))) = (&mut out, outl) {
            *ol = Some(Box::new(o));
        }
        Ok(out)
    }

    /// Build straight from bf16 bytes held in memory. For Q8/Q4 the conversion is done chunk
    /// by chunk, so no f32 copy of the whole tensor ever exists.
    #[allow(dead_code)]
    pub fn from_bf16(raw: &[u8], fmt: WFmt) -> Self {
        Self::from_bf16_imp(raw, fmt, None, 0)
    }

    /// `start`: flat index of raw's first value in the whole tensor (to find each group's columns in `imp`).
    pub fn from_bf16_imp(raw: &[u8], fmt: WFmt, imp: Option<&[f32]>, start: usize) -> Self {
        let n = raw.len() / 2;
        if fmt == WFmt::F32 {
            let mut out = vec![0f32; n];
            out.par_chunks_mut(4096).zip(raw.par_chunks(8192)).for_each(|(o, r)| bf16_to_f32(r, o));
            return Linear::F32(Cow::Owned(out));
        }
        assert_eq!(n % GS, 0, "weight size must be a multiple of GS={GS}");
        const CH: usize = 4096; // groups per rayon task
        let mut s = vec![0f32; n / GS];
        if fmt == WFmt::Q4 {
            let mut q = vec![0u8; n / 2];
            q.par_chunks_mut(Q4B * CH).zip(s.par_chunks_mut(CH)).zip(raw.par_chunks(GS * CH * 2)).enumerate().for_each(|(c, ((q, s), r))| {
                let mut w = vec![0f32; r.len() / 2];
                bf16_to_f32(r, &mut w);
                for (k, ((qg, sg), wg)) in q.chunks_exact_mut(Q4B).zip(s.iter_mut()).zip(w.chunks_exact(GS)).enumerate() {
                    let im = imp.map(|m| {
                        let col = (start + (c * CH + k) * GS) % m.len();
                        &m[col..col + GS]
                    });
                    *sg = quantize_q4_group_imp(wg, qg, im);
                }
            });
            return Linear::Q4 { q, s, ol: None };
        }
        let mut q = vec![0i8; n];
        q.par_chunks_mut(GS * CH).zip(s.par_chunks_mut(CH)).zip(raw.par_chunks(GS * CH * 2)).for_each(|((q, s), r)| {
            let mut w = vec![0f32; r.len() / 2];
            bf16_to_f32(r, &mut w);
            quantize_into(q, s, &w);
        });
        Linear::Q8 { q, s }
    }

    /// out(d) = W[layer](d, n) @ x(n). In Q8 mode `xq` must already hold `x` quantized.
    /// `site` names the call site (qkv, wo, w13, w2, cls) for the CPURUN_ACT_F32 debug switch.
    pub fn matmul(&self, out: &mut [f32], x: &[f32], xq: &QBuf, layer: usize, n: usize, site: &str) {
        if !matches!(self, Linear::F32(_)) && act_f32(site) {
            return self.matmul_xf32(out, x, layer, n);
        }
        let sz = out.len() * n;
        match self {
            Linear::F32(w) => matmul(out, x, &w[layer * sz..(layer + 1) * sz], n),
            Linear::Q8 { q, s } => {
                let (wq, ws) = (&q[layer * sz..(layer + 1) * sz], &s[layer * sz / GS..(layer + 1) * sz / GS]);
                match xq.act {
                    Act::I8 => matmul_q8(out, &xq.q[..n], &xq.s[..n / GS], wq, ws, n),
                    Act::I16 => matmul_w8a16(out, xq, n, wq, ws),
                    Act::Mix => unreachable!(),
                }
            }
            Linear::Q4 { q, s, ol } => {
                let (wq, ws) = (&q[layer * sz / 2..(layer + 1) * sz / 2], &s[layer * sz / GS..(layer + 1) * sz / GS]);
                let gpr = n / GS;
                let sdot = use_sdot();
                let xk = ol.as_ref().map(|o| o.gather(&x[..n]));
                out.par_iter_mut().enumerate().with_min_len(64).for_each(|(i, o)| {
                    let (rq, rs) = (&wq[i * gpr * Q4B..(i + 1) * gpr * Q4B], &ws[i * gpr..(i + 1) * gpr]);
                    *o = match xq.act {
                        Act::I8 => row_q4(rq, rs, &xq.q[..n], &xq.s[..gpr], &xq.x8[..gpr], sdot),
                        Act::I16 => row_q4a16(rq, rs, &xq.q16[..n], &xq.hi[..n], &xq.lo[..n], &xq.s[..gpr], &xq.x8[..gpr], sdot),
                        Act::Mix => unreachable!(),
                    };
                    if let (Some(ol), Some(xk)) = (ol, &xk) {
                        *o += ol.row(i, xk);
                    }
                });
            }
        }
    }

    /// Like `matmul`, but the input stays f32 (Q8 weights are dequantized in the dot product).
    /// Slower than int8 x int8, but immune to activation outliers.
    pub fn matmul_xf32(&self, out: &mut [f32], x: &[f32], layer: usize, n: usize) {
        let sz = out.len() * n;
        match self {
            Linear::F32(w) => matmul(out, x, &w[layer * sz..(layer + 1) * sz], n),
            Linear::Q8 { q, s } => matmul_w8_xf32(
                out,
                x,
                &q[layer * sz..(layer + 1) * sz],
                &s[layer * sz / GS..(layer + 1) * sz / GS],
                n,
            ),
            Linear::Q4 { q, s, ol } => {
                let (wq, ws) = (&q[layer * sz / 2..(layer + 1) * sz / 2], &s[layer * sz / GS..(layer + 1) * sz / GS]);
                let gpr = n / GS;
                out.par_iter_mut().enumerate().with_min_len(64).for_each(|(i, o)| {
                    let mut sum = 0f32;
                    for g in 0..gpr {
                        let qg = &wq[(i * gpr + g) * Q4B..(i * gpr + g + 1) * Q4B];
                        let d: f32 = (0..GS).map(|j| q4_get(qg, j) as f32 * x[g * GS + j]).sum();
                        sum += d * ws[i * gpr + g];
                    }
                    *o = sum + ol.as_ref().map_or(0.0, |ol| ol.row(i, &ol.gather(&x[..n])));
                });
            }
        }
    }

    /// Batched matmul: out(nt, d) = X(nt, n) @ W[layer](d, n)^T for nt tokens at once.
    /// Each weight row is loaded once and dotted with all nt inputs while it sits in cache,
    /// so the weights are read from memory once per batch instead of once per token.
    /// In Q8 mode `xq` must hold all nt rows of `x` quantized. `tmp` needs d * nt floats.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_batch(
        &self, out: &mut [f32], x: &[f32], xq: &QBuf, tmp: &mut [f32], layer: usize, n: usize, nt: usize, site: &str,
    ) {
        let d = out.len() / nt;
        let sz = d * n;
        if !matches!(self, Linear::F32(_)) {
            if act_f32(site) {
                for t in 0..nt {
                    self.matmul_xf32(&mut out[t * d..(t + 1) * d], &x[t * n..(t + 1) * n], layer, n);
                }
                return;
            }
        }
        // compute transposed (d, nt) so every rayon task owns one weight row
        let tmp = &mut tmp[..d * nt];
        match self {
            Linear::F32(w) => {
                let w = &w[layer * sz..(layer + 1) * sz];
                tmp.par_chunks_mut(nt).enumerate().with_min_len(16).for_each(|(i, o)| {
                    let row = &w[i * n..(i + 1) * n];
                    for (t, ot) in o.iter_mut().enumerate() {
                        *ot = crate::kernels::dot(row, &x[t * n..(t + 1) * n]);
                    }
                });
            }
            Linear::Q8 { q, s } => {
                let gpr = n / GS;
                let (wq, ws) = (&q[layer * sz..(layer + 1) * sz], &s[layer * sz / GS..(layer + 1) * sz / GS]);
                let sdot = use_sdot();
                #[cfg(target_arch = "aarch64")]
                if nt >= 2 && use_mmla() {
                    // two weight rows per task (an odd last row falls back to the per-row kernel)
                    tmp.par_chunks_mut(2 * nt).enumerate().with_min_len(8).for_each(|(p, o)| {
                        let i = 2 * p;
                        if o.len() == 2 * nt {
                            let (o0, o1) = o.split_at_mut(nt);
                            let w = [&wq[i * n..(i + 1) * n], &wq[(i + 1) * n..(i + 2) * n]];
                            let rs = [&ws[i * gpr..(i + 1) * gpr], &ws[(i + 1) * gpr..(i + 2) * gpr]];
                            rows2_q8_batch(w, rs, xq, n, o0, o1);
                        } else {
                            row_q8_batch(&wq[i * n..(i + 1) * n], &ws[i * gpr..(i + 1) * gpr], xq, n, o, sdot);
                        }
                    });
                    return self.transpose_out(out, tmp, d, nt);
                }
                tmp.par_chunks_mut(nt).enumerate().with_min_len(16).for_each(|(i, o)| {
                    let rq = &wq[i * n..(i + 1) * n];
                    let rs = &ws[i * gpr..(i + 1) * gpr];
                    row_q8_batch(rq, rs, xq, n, o, sdot);
                });
            }
            Linear::Q4 { q, s, ol } => {
                let gpr = n / GS;
                let xks: Option<Vec<Vec<f32>>> = ol.as_ref().map(|o| (0..nt).map(|t| o.gather(&x[t * n..(t + 1) * n])).collect());
                let (wq, ws) = (&q[layer * sz / 2..(layer + 1) * sz / 2], &s[layer * sz / GS..(layer + 1) * sz / GS]);
                let sdot = use_sdot();
                tmp.par_chunks_mut(nt).enumerate().with_min_len(16).for_each(|(i, o)| {
                    let (rq, rs) = (&wq[i * gpr * Q4B..(i + 1) * gpr * Q4B], &ws[i * gpr..(i + 1) * gpr]);
                    for (t, ot) in o.iter_mut().enumerate() {
                        let xs = &xq.s[t * gpr..(t + 1) * gpr];
                        let r = t * n..(t + 1) * n;
                        *ot = match xq.act {
                            Act::I8 => row_q4(rq, rs, &xq.q[r], xs, &xq.x8[t * gpr..(t + 1) * gpr], sdot),
                            Act::I16 => row_q4a16(rq, rs, &xq.q16[r.clone()], &xq.hi[r.clone()], &xq.lo[r], xs, &xq.x8[t * gpr..(t + 1) * gpr], sdot),
                            Act::Mix => unreachable!(),
                        };
                        if let (Some(ol), Some(xks)) = (ol, &xks) {
                            *ot += ol.row(i, &xks[t]);
                        }
                    }
                });
            }
        }
        self.transpose_out(out, tmp, d, nt)
    }

    /// Serialize (quantized-weights cache). Layout: u8 tag (0 f32, 1 q8, 2 q4), u64 lengths, raw LE data;
    /// Q4 then u64 K (0 = no outliers), K x u64 cols, u64 len + f32 outlier weights.
    pub fn write_to(&self, out: &mut impl std::io::Write) -> std::io::Result<()> {
        fn bytes<T>(v: &[T]) -> &[u8] {
            // SAFETY: plain integer/float data, read back on the same (little-endian) machine
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
        }
        let u = |v: usize| (v as u64).to_le_bytes();
        match self {
            Linear::F32(w) => {
                out.write_all(&[0])?;
                out.write_all(&u(w.len()))?;
                out.write_all(bytes(w))
            }
            Linear::Q8 { q, s } => {
                out.write_all(&[1])?;
                out.write_all(&u(q.len()))?;
                out.write_all(bytes(q))?;
                out.write_all(&u(s.len()))?;
                out.write_all(bytes(s))
            }
            Linear::Q4 { q, s, ol } => {
                out.write_all(&[2])?;
                out.write_all(&u(q.len()))?;
                out.write_all(bytes(q))?;
                out.write_all(&u(s.len()))?;
                out.write_all(bytes(s))?;
                match ol {
                    None => out.write_all(&u(0)),
                    Some(o) => {
                        out.write_all(&u(o.cols.len()))?;
                        for &c in &o.cols {
                            out.write_all(&u(c))?;
                        }
                        out.write_all(&u(o.w.len()))?;
                        out.write_all(bytes(&o.w))
                    }
                }
            }
        }
    }

    pub fn read_from(r: &mut impl std::io::Read) -> std::io::Result<Self> {
        fn vec<T: Copy + Default>(r: &mut impl std::io::Read, n: usize) -> std::io::Result<Vec<T>> {
            let mut v = vec![T::default(); n];
            // SAFETY: T is a plain integer/float type; every byte pattern is valid
            let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(&v[..])) };
            r.read_exact(b)?;
            Ok(v)
        }
        let mut tag = [0u8; 1];
        r.read_exact(&mut tag)?;
        let rd_len = |r: &mut dyn std::io::Read| -> std::io::Result<usize> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b) as usize)
        };
        Ok(match tag[0] {
            0 => {
                let n = rd_len(r)?;
                Linear::F32(Cow::Owned(vec::<f32>(r, n)?))
            }
            1 => {
                let n = rd_len(r)?;
                let q = vec::<i8>(r, n)?;
                let m = rd_len(r)?;
                Linear::Q8 { q, s: vec::<f32>(r, m)? }
            }
            2 => {
                let n = rd_len(r)?;
                let q = vec::<u8>(r, n)?;
                let m = rd_len(r)?;
                let s = vec::<f32>(r, m)?;
                let k = rd_len(r)?;
                let ol = if k == 0 {
                    None
                } else {
                    let cols = (0..k).map(|_| rd_len(r)).collect::<std::io::Result<Vec<_>>>()?;
                    let wl = rd_len(r)?;
                    Some(Box::new(Outliers { cols, w: vec::<f32>(r, wl)? }))
                };
                Linear::Q4 { q, s, ol }
            }
            t => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("bad tensor tag {t}"))),
        })
    }

    /// (d, nt) -> (nt, d)
    fn transpose_out(&self, out: &mut [f32], tmp: &[f32], d: usize, nt: usize) {
        out.par_chunks_mut(d).enumerate().for_each(|(t, row)| {
            for (i, v) in row.iter_mut().enumerate() {
                *v = tmp[i * nt + t];
            }
        });
    }

    pub fn bytes(&self) -> usize {
        match self {
            Linear::F32(w) => w.len() * 4,
            Linear::Q8 { q, s } => q.len() + s.len() * 4,
            Linear::Q4 { q, s, ol } => q.len() + s.len() * 4 + ol.as_ref().map_or(0, |o| o.w.len() * 4),
        }
    }
}

/// One weight tensor per layer, each with its own format, so sensitive layers can stay at
/// higher precision (mixed-precision Q4, like llama.cpp's Q4_K_M). Same API as `Linear`.
pub struct Stack {
    layers: Vec<Linear>,
}

impl Stack {
    /// `w` holds all layers back to back; `fmt_of(layer)` picks each layer's format.
    pub fn new(w: Cow<'static, [f32]>, n_layers: usize, fmt_of: impl Fn(usize) -> WFmt) -> Self {
        let per = w.len() / n_layers;
        let layers = match w {
            Cow::Borrowed(b) => (0..n_layers).map(|l| Linear::new(Cow::Borrowed(&b[l * per..(l + 1) * per]), fmt_of(l))).collect(),
            Cow::Owned(v) => (0..n_layers).map(|l| Linear::new(Cow::Owned(v[l * per..(l + 1) * per].to_vec()), fmt_of(l))).collect(),
        };
        Self { layers }
    }
    /// From per-layer tensors that are already built.
    pub fn from_layers(layers: Vec<Linear>) -> Self {
        Self { layers }
    }
    pub fn matmul(&self, out: &mut [f32], x: &[f32], xq: &QBuf, layer: usize, n: usize, site: &str) {
        self.layers[layer].matmul(out, x, xq, 0, n, site)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_batch(
        &self, out: &mut [f32], x: &[f32], xq: &QBuf, tmp: &mut [f32], layer: usize, n: usize, nt: usize, site: &str,
    ) {
        self.layers[layer].matmul_batch(out, x, xq, tmp, 0, n, nt, site)
    }
    pub fn bytes(&self) -> usize {
        self.layers.iter().map(|l| l.bytes()).sum()
    }
    /// How many layers use each format, e.g. "q4 x24 + q8 x4".
    pub fn summary(&self) -> String {
        let mut counts: Vec<(&str, usize)> = Vec::new();
        for l in &self.layers {
            let name = match l {
                Linear::F32(_) => "f32",
                Linear::Q8 { .. } => "q8",
                Linear::Q4 { .. } => "q4",
            };
            match counts.iter_mut().find(|c| c.0 == name) {
                Some(c) => c.1 += 1,
                None => counts.push((name, 1)),
            }
        }
        counts.iter().map(|(n, c)| format!("{n} x{c}")).collect::<Vec<_>>().join(" + ")
    }
}

/// int8 dot product of exactly GS (=32) values.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_group(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    debug_assert!(a.len() >= GS && b.len() >= GS);
    // SAFETY: NEON is always present on aarch64; both slices hold >= 32 bytes.
    unsafe {
        let a0 = vld1q_s8(a.as_ptr());
        let a1 = vld1q_s8(a.as_ptr().add(16));
        let b0 = vld1q_s8(b.as_ptr());
        let b1 = vld1q_s8(b.as_ptr().add(16));
        // widen-multiply i8 x i8 -> i16, then pairwise add-accumulate into i32 lanes
        let mut acc = vdupq_n_s32(0);
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a0), vget_low_s8(b0)));
        acc = vpadalq_s16(acc, vmull_high_s8(a0, b0));
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(a1), vget_low_s8(b1)));
        acc = vpadalq_s16(acc, vmull_high_s8(a1, b1));
        vaddvq_s32(acc)
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn dot_group(a: &[i8], b: &[i8]) -> i32 {
    a[..GS].iter().zip(&b[..GS]).map(|(&x, &y)| x as i32 * y as i32).sum()
}

/// Does this CPU have the ARMv8.2 dot-product instructions (`sdot`)? All Apple M chips do.
/// CPURUN_NO_SDOT=1 forces the older kernel, for comparison.
pub fn use_sdot() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        #[cfg(target_arch = "aarch64")]
        {
            std::arch::is_aarch64_feature_detected!("dotprod") && !std::env::var("CPURUN_NO_SDOT").is_ok_and(|v| v == "1")
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            false
        }
    })
}

/// One output value of a Q8 x Q8 matmul: sum over groups of dot(w_g, x_g) * ws_g * xs_g.
#[inline(always)]
fn row_q8(rq: &[i8], rs: &[f32], xq: &[i8], xs: &[f32], sdot: bool) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if sdot {
        // SAFETY: only called when the CPU reports dotprod; slices cover rs.len() groups.
        return unsafe { row_q8_sdot(rq, rs, xq, xs) };
    }
    let _ = sdot;
    let mut sum = 0f32;
    for g in 0..rs.len() {
        sum += dot_group(&rq[g * GS..], &xq[g * GS..]) as f32 * (rs[g] * xs[g]);
    }
    sum
}

/// `sdot` multiplies 16 int8 pairs and adds them into 4 int32 lanes in one instruction
/// (the old kernel needs a widening multiply + a pairwise add for every 8 pairs).
/// Four groups are reduced together and their scales applied with one f32x4 FMA.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn row_q8_sdot(rq: &[i8], rs: &[f32], xq: &[i8], xs: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let gpr = rs.len();
    let (w, x) = (rq.as_ptr(), xq.as_ptr());
    // a macro, not a closure, so the code stays inside this dotprod-enabled function
    macro_rules! group {
        ($g:expr) => {{
            let (wp, xp) = (w.add($g * GS), x.add($g * GS));
            let acc = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wp), vld1q_s8(xp));
            vdotq_s32(acc, vld1q_s8(wp.add(16)), vld1q_s8(xp.add(16)))
        }};
    }
    let mut facc = vdupq_n_f32(0.0);
    let mut g = 0;
    while g + 4 <= gpr {
        // lane j of `sums` = full int32 dot product of group g+j
        let sums = vpaddq_s32(vpaddq_s32(group!(g), group!(g + 1)), vpaddq_s32(group!(g + 2), group!(g + 3)));
        let scale = vmulq_f32(vld1q_f32(rs.as_ptr().add(g)), vld1q_f32(xs.as_ptr().add(g)));
        facc = vfmaq_f32(facc, vcvtq_f32_s32(sums), scale);
        g += 4;
    }
    let mut sum = vaddvq_f32(facc);
    while g < gpr {
        sum += vaddvq_s32(group!(g)) as f32 * (rs[g] * xs[g]);
        g += 1;
    }
    sum
}

/// Several tokens against one weight row (batched matmul): each weight vector is loaded once and used
/// for T tokens. Per token, the arithmetic and its order are exactly those of `row_q8_sdot`, so the
/// results are bit-identical to the single-token kernel (prefill and speculative verify rely on that).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn rows_q8_sdot<const T: usize>(rq: &[i8], rs: &[f32], xq: [&[i8]; T], xs: [&[f32]; T]) -> [f32; T] {
    use std::arch::aarch64::*;
    let gpr = rs.len();
    let w = rq.as_ptr();
    macro_rules! wl {
        ($g:expr) => {{
            let wp = w.add($g * GS);
            (vld1q_s8(wp), vld1q_s8(wp.add(16)))
        }};
    }
    macro_rules! dotg {
        ($wv:expr, $xp:expr, $g:expr) => {{
            let xp = $xp.add($g * GS);
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), $wv.0, vld1q_s8(xp)), $wv.1, vld1q_s8(xp.add(16)))
        }};
    }
    let mut facc = [vdupq_n_f32(0.0); T];
    let mut g = 0;
    while g + 4 <= gpr {
        let (w0, w1, w2, w3) = (wl!(g), wl!(g + 1), wl!(g + 2), wl!(g + 3));
        let rsv = vld1q_f32(rs.as_ptr().add(g));
        for t in 0..T {
            let x = xq[t].as_ptr();
            let sums = vpaddq_s32(vpaddq_s32(dotg!(w0, x, g), dotg!(w1, x, g + 1)), vpaddq_s32(dotg!(w2, x, g + 2), dotg!(w3, x, g + 3)));
            let scale = vmulq_f32(rsv, vld1q_f32(xs[t].as_ptr().add(g)));
            facc[t] = vfmaq_f32(facc[t], vcvtq_f32_s32(sums), scale);
        }
        g += 4;
    }
    let mut out = [0f32; T];
    for t in 0..T {
        out[t] = vaddvq_f32(facc[t]);
    }
    while g < gpr {
        let wv = wl!(g);
        for t in 0..T {
            out[t] += vaddvq_s32(dotg!(wv, xq[t].as_ptr(), g)) as f32 * (rs[g] * xs[t][g]);
        }
        g += 1;
    }
    out
}

/// int8 weights x int16 activations (two int8 planes) for T tokens; same per-token math as `row_w8a16_sdot`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn rows_w8a16_sdot<const T: usize>(rq: &[i8], rs: &[f32], hi: [&[i8]; T], lo: [&[i8]; T], xs: [&[f32]; T]) -> [f32; T] {
    use std::arch::aarch64::*;
    let gpr = rs.len();
    let w = rq.as_ptr();
    macro_rules! wl {
        ($g:expr) => {{
            let wp = w.add($g * GS);
            (vld1q_s8(wp), vld1q_s8(wp.add(16)))
        }};
    }
    macro_rules! dotg {
        ($wv:expr, $h:expr, $l:expr, $g:expr) => {{
            let o = $g * GS;
            let ah = vdotq_s32(vdotq_s32(vdupq_n_s32(0), $wv.0, vld1q_s8($h.add(o))), $wv.1, vld1q_s8($h.add(o + 16)));
            let al = vdotq_s32(vdotq_s32(vdupq_n_s32(0), $wv.0, vld1q_s8($l.add(o))), $wv.1, vld1q_s8($l.add(o + 16)));
            vaddq_s32(vshlq_n_s32::<8>(ah), al)
        }};
    }
    let mut facc = [vdupq_n_f32(0.0); T];
    let mut g = 0;
    while g + 4 <= gpr {
        let (w0, w1, w2, w3) = (wl!(g), wl!(g + 1), wl!(g + 2), wl!(g + 3));
        let rsv = vld1q_f32(rs.as_ptr().add(g));
        for t in 0..T {
            let (h, l) = (hi[t].as_ptr(), lo[t].as_ptr());
            let sums = vpaddq_s32(
                vpaddq_s32(dotg!(w0, h, l, g), dotg!(w1, h, l, g + 1)),
                vpaddq_s32(dotg!(w2, h, l, g + 2), dotg!(w3, h, l, g + 3)),
            );
            let scale = vmulq_f32(rsv, vld1q_f32(xs[t].as_ptr().add(g)));
            facc[t] = vfmaq_f32(facc[t], vcvtq_f32_s32(sums), scale);
        }
        g += 4;
    }
    let mut out = [0f32; T];
    for t in 0..T {
        out[t] = vaddvq_f32(facc[t]);
    }
    while g < gpr {
        let wv = wl!(g);
        for t in 0..T {
            out[t] += vaddvq_s32(dotg!(wv, hi[t].as_ptr(), lo[t].as_ptr(), g)) as f32 * (rs[g] * xs[t][g]);
        }
        g += 1;
    }
    out
}

/// CPURUN_NO_MULTI=1: batched matmuls call the single-token kernel per token (for comparison).
fn use_multi() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| !std::env::var("CPURUN_NO_MULTI").is_ok_and(|v| v == "1"))
}

/// One weight row of a batched Q8 matmul: o[t] = row . token t. Uses the multi-token kernels (4 tokens
/// per weight load) when `sdot` is available, bit-identical to calling `row_q8`/`row_w8a16` per token.
#[inline(always)]
fn row_q8_batch(rq: &[i8], rs: &[f32], xq: &QBuf, n: usize, o: &mut [f32], sdot: bool) {
    let gpr = rs.len();
    #[cfg(target_arch = "aarch64")]
    if sdot && use_multi() {
        let nt = o.len();
        let xs = |t: usize| &xq.s[t * gpr..(t + 1) * gpr];
        let mut t = 0;
        while t < nt {
            let c = (nt - t).min(4);
            macro_rules! go {
                ($T:literal) => {{
                    let xsa: [&[f32]; $T] = std::array::from_fn(|i| xs(t + i));
                    // SAFETY: CPU has dotprod; every slice covers gpr groups.
                    let r = unsafe {
                        match xq.act {
                            Act::I8 => {
                                let xa: [&[i8]; $T] = std::array::from_fn(|i| &xq.q[(t + i) * n..(t + i + 1) * n]);
                                rows_q8_sdot::<$T>(rq, rs, xa, xsa)
                            }
                            Act::I16 => {
                                let ha: [&[i8]; $T] = std::array::from_fn(|i| &xq.hi[(t + i) * n..(t + i + 1) * n]);
                                let la: [&[i8]; $T] = std::array::from_fn(|i| &xq.lo[(t + i) * n..(t + i + 1) * n]);
                                rows_w8a16_sdot::<$T>(rq, rs, ha, la, xsa)
                            }
                            Act::Mix => unreachable!(),
                        }
                    };
                    o[t..t + $T].copy_from_slice(&r);
                }};
            }
            match c {
                4 => go!(4),
                3 => go!(3),
                2 => go!(2),
                _ => go!(1),
            }
            t += c;
        }
        return;
    }
    for (t, ot) in o.iter_mut().enumerate() {
        let xs = &xq.s[t * gpr..(t + 1) * gpr];
        let r = t * n..(t + 1) * n;
        *ot = match xq.act {
            Act::I8 => row_q8(rq, rs, &xq.q[r], xs, sdot),
            Act::I16 => row_w8a16(rq, rs, &xq.q16[r.clone()], &xq.hi[r.clone()], &xq.lo[r], xs, sdot),
            Act::Mix => unreachable!(),
        };
    }
}

/// Does this CPU have the int8 matrix-multiply instructions (`smmla`, FEAT_I8MM)? M2 and later do.
/// CPURUN_NO_MMLA=1 turns them off, for comparison.
pub fn use_mmla() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        #[cfg(target_arch = "aarch64")]
        {
            use_sdot() && std::arch::is_aarch64_feature_detected!("i8mm") && !std::env::var("CPURUN_NO_MMLA").is_ok_and(|v| v == "1")
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            false
        }
    })
}

/// acc += A(2x8) * B(2x8)^T for int8 A = [a0; a1], B = [b0; b1] (8 bytes per row):
/// lanes [a0.b0, a0.b1, a1.b0, a1.b1]. 32 multiply-adds in one instruction (`sdot` does 16).
/// (inline asm: the `vmmlaq_s32` intrinsic is not stable Rust yet)
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn smmla(acc: std::arch::aarch64::int32x4_t, a: std::arch::aarch64::int8x16_t, b: std::arch::aarch64::int8x16_t) -> std::arch::aarch64::int32x4_t {
    let mut r = acc;
    std::arch::asm!("smmla {r:v}.4s, {a:v}.16b, {b:v}.16b", r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b,
        options(pure, nomem, nostack));
    r
}

/// Two weight rows x two tokens of a batched Q8 matmul with `smmla`.
/// Returns [row0.tok0, row0.tok1, row1.tok0, row1.tok1]. Each group's int32 dot product is exact, and the
/// float steps (4 groups per f32x4 FMA, then the tail) are the same as `row_q8_sdot` / `row_w8a16_sdot`,
/// so every output is bit-identical to the single-token kernels.
/// `x` holds the int8 activations (I8) or the hi planes (I16, then `lo` holds the lo planes).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn rows2x2_mmla(
    w: [&[i8]; 2], rs: [&[f32]; 2], x: [&[i8]; 2], lo: Option<[&[i8]; 2]>, xs: [&[f32]; 2],
) -> [f32; 4] {
    use std::arch::aarch64::*;
    let gpr = rs[0].len();
    let (w0, w1) = (w[0].as_ptr(), w[1].as_ptr());
    macro_rules! zip {
        ($a:expr, $b:expr) => {{
            let (a, b) = (vreinterpretq_s64_s8($a), vreinterpretq_s64_s8($b));
            (vreinterpretq_s8_s64(vzip1q_s64(a, b)), vreinterpretq_s8_s64(vzip2q_s64(a, b)))
        }};
    }
    // 2x2 int32 dot products of one group against activation planes p0 (token 0) and p1 (token 1)
    macro_rules! mm {
        ($wz:expr, $p0:expr, $p1:expr, $o:expr) => {{
            let (xa_lo, xa_hi) = zip!(vld1q_s8($p0.add($o)), vld1q_s8($p1.add($o)));
            let (xc_lo, xc_hi) = zip!(vld1q_s8($p0.add($o + 16)), vld1q_s8($p1.add($o + 16)));
            let acc = smmla(vdupq_n_s32(0), $wz.0, xa_lo);
            let acc = smmla(acc, $wz.1, xa_hi);
            let acc = smmla(acc, $wz.2, xc_lo);
            smmla(acc, $wz.3, xc_hi)
        }};
    }
    macro_rules! group {
        ($g:expr) => {{
            let o = $g * GS;
            let (wa_lo, wa_hi) = zip!(vld1q_s8(w0.add(o)), vld1q_s8(w1.add(o)));
            let (wc_lo, wc_hi) = zip!(vld1q_s8(w0.add(o + 16)), vld1q_s8(w1.add(o + 16)));
            let wz = (wa_lo, wa_hi, wc_lo, wc_hi);
            let h = mm!(wz, x[0].as_ptr(), x[1].as_ptr(), o);
            match lo {
                None => h,
                Some(l) => vaddq_s32(vshlq_n_s32::<8>(h), mm!(wz, l[0].as_ptr(), l[1].as_ptr(), o)),
            }
        }};
    }
    let mut facc = [vdupq_n_f32(0.0); 4];
    let mut g = 0;
    while g + 4 <= gpr {
        let (g0, g1, g2, g3) = (group!(g), group!(g + 1), group!(g + 2), group!(g + 3));
        // transpose: lane j of each result = group g+j
        let (a_lo, a_hi) = (vtrn1q_s32(g0, g1), vtrn2q_s32(g0, g1));
        let (b_lo, b_hi) = (vtrn1q_s32(g2, g3), vtrn2q_s32(g2, g3));
        let z = |a: int32x4_t, b: int32x4_t, hi: bool| {
            let (a, b) = (vreinterpretq_s64_s32(a), vreinterpretq_s64_s32(b));
            vreinterpretq_s32_s64(if hi { vzip2q_s64(a, b) } else { vzip1q_s64(a, b) })
        };
        let sums = [z(a_lo, b_lo, false), z(a_hi, b_hi, false), z(a_lo, b_lo, true), z(a_hi, b_hi, true)];
        let (r0, r1) = (vld1q_f32(rs[0].as_ptr().add(g)), vld1q_f32(rs[1].as_ptr().add(g)));
        let (x0, x1) = (vld1q_f32(xs[0].as_ptr().add(g)), vld1q_f32(xs[1].as_ptr().add(g)));
        let scales = [vmulq_f32(r0, x0), vmulq_f32(r0, x1), vmulq_f32(r1, x0), vmulq_f32(r1, x1)];
        for k in 0..4 {
            facc[k] = vfmaq_f32(facc[k], vcvtq_f32_s32(sums[k]), scales[k]);
        }
        g += 4;
    }
    let mut out = [vaddvq_f32(facc[0]), vaddvq_f32(facc[1]), vaddvq_f32(facc[2]), vaddvq_f32(facc[3])];
    while g < gpr {
        let v = group!(g);
        let mut l = [0i32; 4];
        vst1q_s32(l.as_mut_ptr(), v);
        out[0] += l[0] as f32 * (rs[0][g] * xs[0][g]);
        out[1] += l[1] as f32 * (rs[0][g] * xs[1][g]);
        out[2] += l[2] as f32 * (rs[1][g] * xs[0][g]);
        out[3] += l[3] as f32 * (rs[1][g] * xs[1][g]);
        g += 1;
    }
    out
}

/// Two weight rows of a batched Q8 matmul: o0[t] = row0 . token t, o1[t] = row1 . token t,
/// with `smmla` on token pairs (an odd last token uses the single-token kernel).
#[cfg(target_arch = "aarch64")]
fn rows2_q8_batch(w: [&[i8]; 2], rs: [&[f32]; 2], xq: &QBuf, n: usize, o0: &mut [f32], o1: &mut [f32]) {
    fn tok(p: &[i8], t: usize, n: usize) -> &[i8] {
        &p[t * n..(t + 1) * n]
    }
    let gpr = rs[0].len();
    let nt = o0.len();
    let mut t = 0;
    while t + 2 <= nt {
        let xs = [&xq.s[t * gpr..(t + 1) * gpr], &xq.s[(t + 1) * gpr..(t + 2) * gpr]];
        // SAFETY: use_mmla() checked dotprod + i8mm; every slice covers gpr groups.
        let r = unsafe {
            match xq.act {
                Act::I8 => rows2x2_mmla(w, rs, [tok(&xq.q, t, n), tok(&xq.q, t + 1, n)], None, xs),
                Act::I16 => rows2x2_mmla(w, rs, [tok(&xq.hi, t, n), tok(&xq.hi, t + 1, n)], Some([tok(&xq.lo, t, n), tok(&xq.lo, t + 1, n)]), xs),
                Act::Mix => unreachable!(),
            }
        };
        o0[t] = r[0];
        o0[t + 1] = r[1];
        o1[t] = r[2];
        o1[t + 1] = r[3];
        t += 2;
    }
    if t < nt {
        let xs = &xq.s[t * gpr..(t + 1) * gpr];
        for (k, o) in [o0, o1].into_iter().enumerate() {
            o[t] = match xq.act {
                Act::I8 => row_q8(w[k], rs[k], tok(&xq.q, t, n), xs, true),
                Act::I16 => row_w8a16(w[k], rs[k], &xq.q16[t * n..(t + 1) * n], tok(&xq.hi, t, n), tok(&xq.lo, t, n), xs, true),
                Act::Mix => unreachable!(),
            };
        }
    }
}

/// out(d) = Wq(d, n) @ xq(n), both Q8.
pub fn matmul_q8(out: &mut [f32], xq: &[i8], xs: &[f32], wq: &[i8], ws: &[f32], n: usize) {
    let gpr = n / GS; // groups per row
    let sdot = use_sdot();
    out.par_iter_mut()
        .enumerate()
        .with_min_len(64)
        .for_each(|(i, o)| {
            *o = row_q8(&wq[i * n..(i + 1) * n], &ws[i * gpr..(i + 1) * gpr], xq, xs, sdot);
        });
}

/// int8 weights x int16 activations, exactly GS (=32) values.
/// |product| <= 127 * 32767, times 32 values: fits in i32.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_group16(a: &[i8], b: &[i16]) -> i32 {
    use std::arch::aarch64::*;
    debug_assert!(a.len() >= GS && b.len() >= GS);
    // SAFETY: NEON is always present on aarch64; a holds >= 32 i8, b >= 32 i16.
    unsafe {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        for k in 0..4 {
            let w = vmovl_s8(vld1_s8(a.as_ptr().add(8 * k))); // widen 8 x i8 -> i16
            let x = vld1q_s16(b.as_ptr().add(8 * k));
            acc0 = vmlal_s16(acc0, vget_low_s16(w), vget_low_s16(x)); // i16 x i16 -> += i32
            acc1 = vmlal_high_s16(acc1, w, x);
        }
        vaddvq_s32(vaddq_s32(acc0, acc1))
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn dot_group16(a: &[i8], b: &[i16]) -> i32 {
    a[..GS].iter().zip(&b[..GS]).map(|(&x, &y)| x as i32 * y as i32).sum()
}

/// One output value of int8 weights x int16 activations.
/// With `sdot`, the activations come as two int8 planes and the dot product is
/// 256*dot(w, hi) + dot(w, lo): two `sdot`s per 16 values instead of widening multiplies.
#[inline(always)]
fn row_w8a16(rq: &[i8], rs: &[f32], q16: &[i16], hi: &[i8], lo: &[i8], xs: &[f32], sdot: bool) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if sdot {
        // SAFETY: only called when the CPU reports dotprod; planes are filled whenever sdot is used.
        return unsafe { row_w8a16_sdot(rq, rs, hi, lo, xs) };
    }
    let _ = (sdot, hi, lo);
    let mut sum = 0f32;
    for g in 0..rs.len() {
        sum += dot_group16(&rq[g * GS..], &q16[g * GS..]) as f32 * (rs[g] * xs[g]);
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn row_w8a16_sdot(rq: &[i8], rs: &[f32], hi: &[i8], lo: &[i8], xs: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let gpr = rs.len();
    let (w, h, l) = (rq.as_ptr(), hi.as_ptr(), lo.as_ptr());
    // |dot(w, hi)| <= 32*127*127, times 256 still fits in i32
    macro_rules! group {
        ($g:expr) => {{
            let o = $g * GS;
            let (w0, w1) = (vld1q_s8(w.add(o)), vld1q_s8(w.add(o + 16)));
            let ah = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(h.add(o))), w1, vld1q_s8(h.add(o + 16)));
            let al = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(l.add(o))), w1, vld1q_s8(l.add(o + 16)));
            vaddq_s32(vshlq_n_s32::<8>(ah), al)
        }};
    }
    let mut facc = vdupq_n_f32(0.0);
    let mut g = 0;
    while g + 4 <= gpr {
        let sums = vpaddq_s32(vpaddq_s32(group!(g), group!(g + 1)), vpaddq_s32(group!(g + 2), group!(g + 3)));
        let scale = vmulq_f32(vld1q_f32(rs.as_ptr().add(g)), vld1q_f32(xs.as_ptr().add(g)));
        facc = vfmaq_f32(facc, vcvtq_f32_s32(sums), scale);
        g += 4;
    }
    let mut sum = vaddvq_f32(facc);
    while g < gpr {
        sum += vaddvq_s32(group!(g)) as f32 * (rs[g] * xs[g]);
        g += 1;
    }
    sum
}

/// out(d) = Wq(d, n) @ xq(n): int8 weights, int16 activations.
pub fn matmul_w8a16(out: &mut [f32], xq: &QBuf, n: usize, wq: &[i8], ws: &[f32]) {
    let gpr = n / GS;
    let sdot = use_sdot();
    let (q16, hi, lo, xs) = (&xq.q16[..n], &xq.hi[..n], &xq.lo[..n], &xq.s[..gpr]);
    out.par_iter_mut()
        .enumerate()
        .with_min_len(64)
        .for_each(|(i, o)| {
            *o = row_w8a16(&wq[i * n..(i + 1) * n], &ws[i * gpr..(i + 1) * gpr], q16, hi, lo, xs, sdot);
        });
}

/// One output value of Q4 weights x int8 activations.
#[inline(always)]
fn row_q4(rq: &[u8], rs: &[f32], xq: &[i8], xs: &[f32], x8: &[i32], sdot: bool) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if sdot {
        // SAFETY: only called when the CPU reports dotprod; rq holds rs.len() packed groups.
        return unsafe { row_q4_sdot(rq, rs, xq, xs, x8) };
    }
    let _ = (sdot, x8);
    let mut sum = 0f32;
    for g in 0..rs.len() {
        let qg = &rq[g * Q4B..(g + 1) * Q4B];
        let d: i32 = (0..GS).map(|j| q4_get(qg, j) as i32 * xq[g * GS + j] as i32).sum();
        sum += d as f32 * (rs[g] * xs[g]);
    }
    sum
}

/// One output value of Q4 weights x int16 activations (as two int8 planes with `sdot`).
#[inline(always)]
fn row_q4a16(rq: &[u8], rs: &[f32], q16: &[i16], hi: &[i8], lo: &[i8], xs: &[f32], x8: &[i32], sdot: bool) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if sdot {
        // SAFETY: only called when the CPU reports dotprod; planes are filled whenever sdot is used.
        return unsafe { row_q4a16_sdot(rq, rs, hi, lo, xs, x8) };
    }
    let _ = (sdot, hi, lo, x8);
    let mut sum = 0f32;
    for g in 0..rs.len() {
        let qg = &rq[g * Q4B..(g + 1) * Q4B];
        let d: i32 = (0..GS).map(|j| q4_get(qg, j) as i32 * q16[g * GS + j] as i32).sum();
        sum += d as f32 * (rs[g] * xs[g]);
    }
    sum
}

/// Unpack a Q4 group to two int8x16 halves of *unsigned* nibbles (stored value q+8, 0..15):
/// low nibbles = values 0..16, high nibbles = 16..32. The kernels subtract the +8 offset once per
/// group as 8*sum(x) (precomputed in QBuf::x8), which is exact in int32 and saves two subtractions.
#[cfg(target_arch = "aarch64")]
macro_rules! unpack_q4 {
    ($p:expr) => {{
        let b = vld1q_u8($p);
        (vreinterpretq_s8_u8(vandq_u8(b, vdupq_n_u8(0x0F))), vreinterpretq_s8_u8(vshrq_n_u8::<4>(b)))
    }};
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn row_q4_sdot(rq: &[u8], rs: &[f32], xq: &[i8], xs: &[f32], x8: &[i32]) -> f32 {
    use std::arch::aarch64::*;
    let gpr = rs.len();
    let (w, x) = (rq.as_ptr(), xq.as_ptr());
    macro_rules! group {
        ($g:expr) => {{
            let (w0, w1) = unpack_q4!(w.add($g * Q4B));
            let xp = x.add($g * GS);
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xp)), w1, vld1q_s8(xp.add(16)))
        }};
    }
    let mut facc = vdupq_n_f32(0.0);
    let mut g = 0;
    while g + 4 <= gpr {
        let sums = vpaddq_s32(vpaddq_s32(group!(g), group!(g + 1)), vpaddq_s32(group!(g + 2), group!(g + 3)));
        let sums = vsubq_s32(sums, vld1q_s32(x8.as_ptr().add(g)));
        let scale = vmulq_f32(vld1q_f32(rs.as_ptr().add(g)), vld1q_f32(xs.as_ptr().add(g)));
        facc = vfmaq_f32(facc, vcvtq_f32_s32(sums), scale);
        g += 4;
    }
    let mut sum = vaddvq_f32(facc);
    while g < gpr {
        sum += (vaddvq_s32(group!(g)) - x8[g]) as f32 * (rs[g] * xs[g]);
        g += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn row_q4a16_sdot(rq: &[u8], rs: &[f32], hi: &[i8], lo: &[i8], xs: &[f32], x8: &[i32]) -> f32 {
    use std::arch::aarch64::*;
    let gpr = rs.len();
    let (w, h, l) = (rq.as_ptr(), hi.as_ptr(), lo.as_ptr());
    macro_rules! group {
        ($g:expr) => {{
            let (w0, w1) = unpack_q4!(w.add($g * Q4B));
            let o = $g * GS;
            let ah = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(h.add(o))), w1, vld1q_s8(h.add(o + 16)));
            let al = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(l.add(o))), w1, vld1q_s8(l.add(o + 16)));
            vaddq_s32(vshlq_n_s32::<8>(ah), al)
        }};
    }
    let mut facc = vdupq_n_f32(0.0);
    let mut g = 0;
    while g + 4 <= gpr {
        let sums = vpaddq_s32(vpaddq_s32(group!(g), group!(g + 1)), vpaddq_s32(group!(g + 2), group!(g + 3)));
        let sums = vsubq_s32(sums, vld1q_s32(x8.as_ptr().add(g)));
        let scale = vmulq_f32(vld1q_f32(rs.as_ptr().add(g)), vld1q_f32(xs.as_ptr().add(g)));
        facc = vfmaq_f32(facc, vcvtq_f32_s32(sums), scale);
        g += 4;
    }
    let mut sum = vaddvq_f32(facc);
    while g < gpr {
        sum += (vaddvq_s32(group!(g)) - x8[g]) as f32 * (rs[g] * xs[g]);
        g += 1;
    }
    sum
}

/// out(d) = Wq(d, n) @ x(n): int8 weights, f32 activations.
pub fn matmul_w8_xf32(out: &mut [f32], x: &[f32], wq: &[i8], ws: &[f32], n: usize) {
    let gpr = n / GS;
    out.par_iter_mut()
        .enumerate()
        .with_min_len(64)
        .for_each(|(i, o)| {
            let rq = &wq[i * n..(i + 1) * n];
            let rs = &ws[i * gpr..(i + 1) * gpr];
            let mut sum = 0f32;
            for g in 0..gpr {
                let (qg, xg) = (&rq[g * GS..(g + 1) * GS], &x[g * GS..(g + 1) * GS]);
                let mut acc = [0f32; 8];
                for (qc, xc) in qg.chunks_exact(8).zip(xg.chunks_exact(8)) {
                    for k in 0..8 {
                        acc[k] += qc[k] as f32 * xc[k];
                    }
                }
                sum += acc.iter().sum::<f32>() * rs[g];
            }
            *o = sum;
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn dot_group_matches_scalar() {
        let a: Vec<i8> = (0..GS).map(|i| (i as i32 * 7 - 100) as i8).collect();
        let b: Vec<i8> = (0..GS).map(|i| (127 - i as i32 * 5) as i8).collect();
        let want: i32 = a.iter().zip(&b).map(|(&x, &y)| x as i32 * y as i32).sum();
        assert_eq!(dot_group(&a, &b), want);
    }

    #[test]
    fn cache_roundtrip() {
        let w = rand_vec(GS * 8 * 6, 5); // 6 rows of 256
        let imp: Vec<f32> = (0..GS * 8).map(|i| if i % 50 == 3 { 100.0 } else { 1.0 }).collect();
        let raw: Vec<u8> = w.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        for fmt in [WFmt::F32, WFmt::Q8, WFmt::Q4] {
            let lin = Linear::from_bf16_reader_imp(w.len(), fmt, Some(&imp), |start, buf| {
                buf.copy_from_slice(&raw[start * 2..start * 2 + buf.len()]);
                Ok(())
            })
            .unwrap();
            let mut bytes = Vec::new();
            lin.write_to(&mut bytes).unwrap();
            let back = Linear::read_from(&mut &bytes[..]).unwrap();
            let mut again = Vec::new();
            back.write_to(&mut again).unwrap();
            assert_eq!(bytes, again, "{fmt:?}");
            if fmt == WFmt::Q4 {
                assert!(matches!(&back, Linear::Q4 { ol: Some(_), .. }), "outliers survive the cache");
            }
        }
    }

    #[test]
    fn multi_token_rows_bit_identical() {
        // batched rows (4/3/2/1 tokens per weight load) must equal the single-token kernel exactly
        for act in [Act::I8, Act::I16] {
            for gpr in [9usize, 32] {
                let n = gpr * GS;
                let nt = 7; // 4 + 3
                let x: Vec<f32> = rand_vec(n * nt, 11);
                let mut xq = QBuf::new(n * nt, act);
                xq.quantize(&x);
                let wq: Vec<i8> = (0..n).map(|i| ((i * 37 + 11) % 255) as i32 as i8).map(|v| v.max(-127)).collect();
                let rs: Vec<f32> = (0..gpr).map(|g| 0.01 + g as f32 * 1e-3).collect();
                let mut got = vec![0f32; nt];
                row_q8_batch(&wq, &rs, &xq, n, &mut got, use_sdot());
                #[cfg(target_arch = "aarch64")]
                if use_mmla() {
                    // smmla path: two rows (same row twice) x token pairs, odd last token
                    let (mut a, mut b) = (vec![0f32; nt], vec![0f32; nt]);
                    rows2_q8_batch([&wq, &wq], [&rs, &rs], &xq, n, &mut a, &mut b);
                    for t in 0..nt {
                        assert_eq!(a[t].to_bits(), got[t].to_bits(), "mmla {act:?} gpr {gpr} token {t}");
                        assert_eq!(b[t].to_bits(), got[t].to_bits(), "mmla row 2 {act:?} gpr {gpr} token {t}");
                    }
                }
                for t in 0..nt {
                    let (xs, r) = (&xq.s[t * gpr..(t + 1) * gpr], t * n..(t + 1) * n);
                    let want = match act {
                        Act::I8 => row_q8(&wq, &rs, &xq.q[r], xs, use_sdot()),
                        _ => row_w8a16(&wq, &rs, &xq.q16[r.clone()], &xq.hi[r.clone()], &xq.lo[r], xs, use_sdot()),
                    };
                    assert_eq!(want.to_bits(), got[t].to_bits(), "{act:?} gpr {gpr} token {t}");
                }
            }
        }
    }

    #[test]
    fn sdot_row_matches_reference() {
        // 9 groups: exercises both the 4-group loop and the remainder (stories15M has 9 groups per row)
        for gpr in [9usize, 32] {
            let n = gpr * GS;
            let wq: Vec<i8> = (0..n).map(|i| ((i * 37 + 11) % 255) as i32 as i8).map(|v| v.max(-127)).collect();
            let xq: Vec<i8> = (0..n).map(|i| ((i * 91 + 5) % 255) as i32 as i8).map(|v| v.max(-127)).collect();
            let rs: Vec<f32> = (0..gpr).map(|g| 0.01 + g as f32 * 1e-3).collect();
            let xs: Vec<f32> = (0..gpr).map(|g| 0.02 - g as f32 * 1e-4).collect();
            let want = row_q8(&wq, &rs, &xq, &xs, false);
            let got = row_q8(&wq, &rs, &xq, &xs, use_sdot());
            assert!((want - got).abs() <= 1e-4 * want.abs().max(1.0), "gpr {gpr}: {want} vs {got}");
        }
    }

    #[test]
    fn w8a16_planes_match_reference() {
        // real quantization (so the planes are built the way the model builds them), 9 and 32 groups
        for gpr in [9usize, 32] {
            let n = gpr * GS;
            let x: Vec<f32> = rand_vec(n, 7).iter().enumerate().map(|(i, v)| if i % 37 == 0 { v * 400.0 } else { *v }).collect();
            let mut xq = QBuf::new(n, Act::I16);
            xq.quantize(&x);
            let wq: Vec<i8> = (0..n).map(|i| ((i * 37 + 11) % 255) as i32 as i8).map(|v| v.max(-127)).collect();
            let rs: Vec<f32> = (0..gpr).map(|g| 0.01 + g as f32 * 1e-3).collect();
            let xs = &xq.s[..gpr];
            let want = row_w8a16(&wq, &rs, &xq.q16, &xq.hi, &xq.lo, xs, false);
            let got = row_w8a16(&wq, &rs, &xq.q16, &xq.hi, &xq.lo, xs, use_sdot());
            assert!((want - got).abs() <= 1e-4 * want.abs().max(1.0), "gpr {gpr}: {want} vs {got}");
            if use_sdot() {
                for i in 0..n {
                    assert_eq!(256 * xq.hi[i] as i32 + xq.lo[i] as i32, xq.q16[i] as i32);
                }
            }
        }
    }

    #[test]
    fn q4_pack_roundtrip_and_error() {
        let w = rand_vec(GS * 64, 3);
        let mut packed = [0u8; Q4B];
        let mut err2 = 0f32;
        let mut ref2 = 0f32;
        for wg in w.chunks_exact(GS) {
            let sc = quantize_q4_group(wg, &mut packed);
            for j in 0..GS {
                let q = q4_get(&packed, j);
                assert!((-7..=7).contains(&q));
                err2 += (wg[j] - q as f32 * sc).powi(2);
                ref2 += wg[j].powi(2);
            }
        }
        // uniform values in [-1,1]: 4-bit round-to-nearest gives a relative RMS error of ~8%
        assert!((err2 / ref2).sqrt() < 0.1, "relative RMS error {}", (err2 / ref2).sqrt());
    }

    #[test]
    fn q4_sdot_rows_match_reference() {
        for gpr in [9usize, 32] {
            let n = gpr * GS;
            let w = rand_vec(n, 5);
            let x: Vec<f32> = rand_vec(n, 6).iter().enumerate().map(|(i, v)| if i % 41 == 0 { v * 300.0 } else { *v }).collect();
            let lin = Linear::new(Cow::Owned(w), WFmt::Q4);
            let Linear::Q4 { q, s, .. } = &lin else { unreachable!() };
            for act in [Act::I8, Act::I16] {
                let mut xq = QBuf::new(n, act);
                xq.quantize(&x);
                let xs = &xq.s[..gpr];
                let (want, got) = match act {
                    Act::I8 => (row_q4(q, s, &xq.q, xs, &xq.x8, false), row_q4(q, s, &xq.q, xs, &xq.x8, use_sdot())),
                    _ => (
                        row_q4a16(q, s, &xq.q16, &xq.hi, &xq.lo, xs, &xq.x8, false),
                        row_q4a16(q, s, &xq.q16, &xq.hi, &xq.lo, xs, &xq.x8, use_sdot()),
                    ),
                };
                assert!((want - got).abs() <= 1e-4 * want.abs().max(1.0), "gpr {gpr} {act:?}: {want} vs {got}");
            }
        }
    }

    #[test]
    fn q4_matmul_close_to_f32() {
        let (d, n) = (64, 256);
        let w = rand_vec(d * n, 1);
        let x = rand_vec(n, 2);
        let mut want = vec![0f32; d];
        Linear::new(Cow::Owned(w.clone()), WFmt::F32).matmul(&mut want, &x, &QBuf::new(n, Act::I8), 0, n, "test");
        let q4w = Linear::new(Cow::Owned(w), WFmt::Q4);
        let mut xq = QBuf::new(n, Act::I8);
        xq.quantize(&x);
        let mut got = vec![0f32; d];
        q4w.matmul(&mut got, &x, &xq, 0, n, "test");
        let rms = |v: &[f32]| (v.iter().map(|a| a * a).sum::<f32>() / v.len() as f32).sqrt();
        let diff: Vec<f32> = want.iter().zip(&got).map(|(a, b)| a - b).collect();
        assert!(rms(&diff) / rms(&want) < 0.12, "relative RMS error {}", rms(&diff) / rms(&want));
    }

    #[test]
    fn from_bf16_matches_new() {
        let w = rand_vec(GS * 300, 9);
        // round to bf16 first so both paths see the same values
        let bytes: Vec<u8> = w.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let mut wf = vec![0f32; w.len()];
        bf16_to_f32(&bytes, &mut wf);
        for fmt in [WFmt::F32, WFmt::Q8, WFmt::Q4] {
            let (a, b) = (Linear::new(Cow::Owned(wf.clone()), fmt), Linear::from_bf16(&bytes, fmt));
            let same = match (&a, &b) {
                (Linear::F32(x), Linear::F32(y)) => x[..] == y[..],
                (Linear::Q8 { q: q1, s: s1 }, Linear::Q8 { q: q2, s: s2 }) => q1 == q2 && s1 == s2,
                (Linear::Q4 { q: q1, s: s1, .. }, Linear::Q4 { q: q2, s: s2, .. }) => q1 == q2 && s1 == s2,
                _ => false,
            };
            assert!(same, "{fmt:?}: from_bf16 differs from new()");
            let c = Linear::from_bf16_reader(wf.len(), fmt, |st, buf| {
                buf.copy_from_slice(&bytes[st * 2..st * 2 + buf.len()]);
                Ok(())
            })
            .unwrap();
            assert_eq!(c.bytes(), b.bytes(), "{fmt:?}: reader size");
        }
    }

    #[test]
    fn dot_group16_matches_scalar() {
        let a: Vec<i8> = (0..GS).map(|i| (i as i32 * 7 - 100) as i8).collect();
        let b: Vec<i16> = (0..GS).map(|i| (32767 - i as i32 * 2000) as i16).collect();
        let want: i32 = a.iter().zip(&b).map(|(&x, &y)| x as i32 * y as i32).sum();
        assert_eq!(dot_group16(&a, &b), want);
    }

    #[test]
    fn q8_matmul_close_to_f32() {
        let (d, n) = (64, 256);
        let w = rand_vec(d * n, 1);
        let x = rand_vec(n, 2);
        let mut want = vec![0f32; d];
        let f32w = Linear::new(Cow::Owned(w.clone()), WFmt::F32);
        let q8w = Linear::new(Cow::Owned(w), WFmt::Q8);
        f32w.matmul(&mut want, &x, &QBuf::new(n, Act::I8), 0, n, "test");
        let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
        for (act, tol) in [(Act::I8, 0.02), (Act::I16, 0.01)] {
            let mut xq = QBuf::new(n, act);
            xq.quantize(&x);
            let mut got = vec![0f32; d];
            q8w.matmul(&mut got, &x, &xq, 0, n, "test");
            let err = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(err / scale < tol, "{act:?}: relative error {}", err / scale);
        }
    }
}
