//! Qwen3.5 / 3.8 hybrid ("qwen35" in GGUF): 3 of every 4 layers are Gated DeltaNet linear attention,
//! every 4th is gated full attention. Weights: PrismML PTQ1_0 ternary (Bonsai 27B), with the
//! Hadamard folding PrismML uses ("prism.hadamard"): folded weights expect their input rotated,
//! x' = H_1024(s ⊙ x) blockwise, and the token embedding stores rotated rows (h = s ⊙ H z).
//!
//! Reference: PrismML llama.cpp fork e3de715 (src/models/qwen35.cpp, ggml-cpu gated_delta_net,
//! ggml-quants dequantize_row_ptq1_0, llama-model hadamard setup). Single sequence, CPU.

use crate::gguf::{f16_to_f32, Gguf, T_BF16, T_F32, T_PTQ1_0, T_Q1_0};
use crate::kernels::{dot, rmsnorm, softmax};
use crate::quant::{Act, Linear, QBuf, WFmt, GS};
use std::borrow::Cow;
use rayon::prelude::*;
use std::collections::HashMap;

pub const QK: usize = 128; // values per PTQ1_0 block
const BLK: usize = 28; // bytes per block: 24 qs + 2 qh + f16 scale

// ---------------------------------------------------------------- PTQ1_0

/// Activations for the ternary kernel: int8 with one scale per 128 values (one per weight block),
/// plus the int sum of each block (the kernel works with unsigned trits and subtracts Σx once).
/// After the Hadamard rotation activations have no outliers, so a 128-wide scale is enough
/// (llama.cpp uses 256-wide q8_K for its ternary types).
pub struct XQ {
    pub q: Vec<i8>,
    pub s: Vec<f32>,
    pub sum: Vec<i32>,
}

impl XQ {
    pub fn new(n: usize) -> Self {
        XQ { q: vec![0; n], s: vec![0.0; n / QK], sum: vec![0; n / QK] }
    }
    pub fn quantize(&mut self, x: &[f32]) {
        self.quantize_to(x, 127.0)
    }
    /// Quantize to |q| <= qmax (the int8 table kernel uses 42, so sums of three fit in int8).
    pub fn quantize_to(&mut self, x: &[f32], qmax: f32) {
        for (((qb, sb), sm), xb) in self.q.chunks_exact_mut(QK).zip(self.s.iter_mut()).zip(self.sum.iter_mut()).zip(x.chunks_exact(QK)) {
            let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            let sc = amax / qmax;
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            let mut t = 0i32;
            for (q, &v) in qb.iter_mut().zip(xb) {
                *q = (v * inv).round().clamp(-qmax, qmax) as i8;
                t += *q as i32;
            }
            *sb = sc;
            *sm = t;
        }
    }
}

/// Hardware f16 -> f32 (one instruction) for the block scales in the hot loop.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn h2f(bits: u16) -> f32 {
    let r: f32;
    // SAFETY: plain register conversion
    unsafe {
        std::arch::asm!("fmov {t:s}, {i:w}", "fcvt {o:s}, {t:h}", i = in(reg) bits as u32, t = out(vreg) _, o = lateout(vreg) r,
            options(pure, nomem, nostack));
    }
    r
}
#[cfg(not(target_arch = "aarch64"))]
fn h2f(bits: u16) -> f32 {
    f16_to_f32(bits)
}

/// Decode one PTQ1_0 block to 128 trits (-1, 0, 1) in value order, and its scale.
/// Layout (ggml-quants.c): qs[24] holds 5 trits per byte in two stages (16 bytes -> values 0..80,
/// value n*16+m = trit n of byte m; 8 bytes -> values 80..120), qh[2] holds 4 trits per byte
/// (values 120 + n*2 + h). Trit n of byte q: ((q * 3^n mod 256) * 3) >> 8, minus 1.
pub fn ptq1_decode(b: &[u8], out: &mut [i8; QK]) -> f32 {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let trit = |q: u8, n: usize| -> i8 { ((q.wrapping_mul(POW3[n]) as u16 * 3) >> 8) as i8 - 1 };
    let mut i = 0;
    for (j, c) in [(0usize, 16usize), (16, 8)] {
        for n in 0..5 {
            for m in 0..c {
                out[i] = trit(b[j + m], n);
                i += 1;
            }
        }
    }
    for n in 0..4 {
        for h in 0..2 {
            out[i] = trit(b[24 + h], n);
            i += 1;
        }
    }
    f16_to_f32(u16::from_le_bytes([b[26], b[27]]))
}

/// Encoder from ggml-quants.c quantize_row_ptq1_0_ref (trits given directly).
#[cfg_attr(not(test), allow(dead_code))]
pub fn ptq1_encode(t: &[i8; QK], d: f32) -> [u8; BLK] {
    let mut b = [0u8; BLK];
    let mut base = 0;
    for (j, c) in [(0usize, 16usize), (16, 8)] {
        for m in 0..c {
            let mut q: u16 = 0;
            for n in 0..5 {
                q = q * 3 + (t[base + m + n * c] + 1) as u16;
            }
            b[j + m] = ((q * 256 + 242) / 243) as u8;
        }
        base += 5 * c;
    }
    for h in 0..2 {
        let mut q: u16 = 0;
        for m in 0..4 {
            q = q * 3 + (t[base + h + m * 2] + 1) as u16;
        }
        q *= 3;
        b[24 + h] = ((q * 256 + 242) / 243) as u8;
    }
    // f32 -> f16 for a normal positive value
    let bits = d.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let h = ((e as u16) << 10) | ((bits >> 13) & 0x3ff) as u16;
    b[26..28].copy_from_slice(&h.to_le_bytes());
    b
}

/// Public wrapper of the per-128 reference (used by the TL tests).
#[cfg_attr(not(test), allow(dead_code))]
pub fn row_ref128_pub(row: &[u8], x: &XQ) -> f32 {
    row_ptq1_ref128(row, x)
}

/// v3 NEON kernel, public for benchmarks.
#[cfg_attr(not(test), allow(dead_code))]
pub fn row_ref128_fast(row: &[u8], x: &XQ) -> f32 {
    row_ptq1_128(row, x)
}

/// One output of a PTQ1_0 row against per-128 int8 activations: reference version.
fn row_ptq1_ref128(row: &[u8], x: &XQ) -> f32 {
    let mut t = [0i8; QK];
    let mut sum = 0f32;
    for (bi, b) in row.chunks_exact(BLK).enumerate() {
        let d = ptq1_decode(b, &mut t);
        let s: i32 = (0..QK).map(|j| t[j] as i32 * x.q[bi * QK + j] as i32).sum();
        sum += s as f32 * (d * x.s[bi]);
    }
    sum
}

/// One output of a PTQ1_0 row against int8 activations (GS=32 groups, scales xs): reference version.
#[allow(dead_code)]
fn row_ptq1_ref(row: &[u8], xq: &[i8], xs: &[f32]) -> f32 {
    let mut t = [0i8; QK];
    let mut sum = 0f32;
    for (bi, b) in row.chunks_exact(BLK).enumerate() {
        let d = ptq1_decode(b, &mut t);
        let mut bs = 0f32;
        for g in 0..QK / GS {
            let o = bi * QK + g * GS;
            let s: i32 = (0..GS).map(|j| t[g * GS + j] as i32 * xq[o + j] as i32).sum();
            bs += s as f32 * xs[o / GS];
        }
        sum += bs * d;
    }
    sum
}

/// NEON version. Trits are decoded in registers without widening multiplies: after q·3ⁿ (mod 256)
/// the trit is u = (q·3) >> 8 = [q ≥ 86] + [q ≥ 171], so two byte compares give masks c1, c2 (0 / -1)
/// and m = c1 + c2 = -u. Then Σ t·x = Σ (u - 1)·x = -sdot(m, x) - Σx, with Σx per 32-group taken from
/// QBuf::x8 (= 8·Σx, exact). Integer sums are exact, so it matches `row_ptq1_ref` up to float order.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn row_ptq1_sdot(row: &[u8], xq: &[i8], xs: &[f32], x8: &[i32]) -> f32 {
    use std::arch::aarch64::*;
    let nb = row.len() / BLK;
    let mut facc = vdupq_n_f32(0.0);
    let (t1, t2) = (vdupq_n_u8(86), vdupq_n_u8(171));
    let (t1h, t2h) = (vdup_n_u8(86), vdup_n_u8(171));
    macro_rules! m16 {
        ($q:expr) => {{
            let q = $q;
            vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(q, t1)), vreinterpretq_s8_u8(vcgeq_u8(q, t2)))
        }};
    }
    macro_rules! m8 {
        ($q:expr) => {{
            let q = $q;
            vadd_s8(vreinterpret_s8_u8(vcge_u8(q, t1h)), vreinterpret_s8_u8(vcge_u8(q, t2h)))
        }};
    }
    let p3h: [u8; 8] = [1, 1, 3, 3, 9, 9, 27, 27];
    let p3h = vld1_u8(p3h.as_ptr());
    for bi in 0..nb {
        let b = row.as_ptr().add(bi * BLK);
        let x = xq.as_ptr().add(bi * QK);
        let z = vdupq_n_s32(0);
        let q1 = vld1q_u8(b);
        let v0 = m16!(q1);
        let v1 = m16!(vmulq_u8(q1, vdupq_n_u8(3)));
        let v2 = m16!(vmulq_u8(q1, vdupq_n_u8(9)));
        let v3 = m16!(vmulq_u8(q1, vdupq_n_u8(27)));
        let v4 = m16!(vmulq_u8(q1, vdupq_n_u8(81)));
        let q2 = vld1_u8(b.add(16));
        let s0 = m8!(q2);
        let s1 = m8!(vmul_u8(q2, vdup_n_u8(3)));
        let s2 = m8!(vmul_u8(q2, vdup_n_u8(9)));
        let s3 = m8!(vmul_u8(q2, vdup_n_u8(27)));
        let s4 = m8!(vmul_u8(q2, vdup_n_u8(81)));
        let h = vreinterpret_u8_u16(vdup_n_u16(u16::from_le_bytes([*b.add(24), *b.add(25)])));
        let hq = m8!(vmul_u8(h, p3h));
        let (v5, v6, v7) = (vcombine_s8(s0, s1), vcombine_s8(s2, s3), vcombine_s8(s4, hq));
        let g0 = vdotq_s32(vdotq_s32(z, v0, vld1q_s8(x)), v1, vld1q_s8(x.add(16)));
        let g1 = vdotq_s32(vdotq_s32(z, v2, vld1q_s8(x.add(32))), v3, vld1q_s8(x.add(48)));
        let g2 = vdotq_s32(vdotq_s32(z, v4, vld1q_s8(x.add(64))), v5, vld1q_s8(x.add(80)));
        let g3 = vdotq_s32(vdotq_s32(z, v6, vld1q_s8(x.add(96))), v7, vld1q_s8(x.add(112)));
        let msum = vpaddq_s32(vpaddq_s32(g0, g1), vpaddq_s32(g2, g3)); // = -Σ u·x per group
        let xsum = vshrq_n_s32::<3>(vld1q_s32(x8.as_ptr().add(bi * 4)));
        let sums = vnegq_s32(vaddq_s32(msum, xsum)); // Σ u·x - Σ x
        let d = f16_to_f32(u16::from_le_bytes([*b.add(26), *b.add(27)]));
        let sc = vmulq_n_f32(vld1q_f32(xs.as_ptr().add(bi * 4)), d);
        facc = vfmaq_f32(facc, vcvtq_f32_s32(sums), sc);
    }
    vaddvq_f32(facc)
}

/// Kernel v3: two blocks per iteration (their 8-byte second stages and 2-byte qh are decoded as one
/// 16-byte vector), per-128 activation scales (one int32x4 accumulator per block, no per-group
/// reduction), hardware f16 scales. Block value: d·s·(Σ u·x - Σ x) with u = -m, m from the compares.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn row_ptq1_v3(row: &[u8], x: &XQ) -> f32 {
    use std::arch::aarch64::*;
    let nb = row.len() / BLK;
    let (t1, t2) = (vdupq_n_u8(86), vdupq_n_u8(171));
    macro_rules! m16 {
        ($q:expr) => {{
            let q = $q;
            vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(q, t1)), vreinterpretq_s8_u8(vcgeq_u8(q, t2)))
        }};
    }
    macro_rules! zip64 {
        ($a:expr, $b:expr, $hi:expr) => {{
            let (a, b) = (vreinterpretq_s64_s8($a), vreinterpretq_s64_s8($b));
            vreinterpretq_s8_s64(if $hi { vzip2q_s64(a, b) } else { vzip1q_s64(a, b) })
        }};
    }
    // stage 1 of one block: 80 values, accumulated into acc against x[0..80]
    macro_rules! stage1 {
        ($b:expr, $x:expr, $acc:expr) => {{
            let q1 = vld1q_u8($b);
            let mut a = vdotq_s32($acc, m16!(q1), vld1q_s8($x));
            a = vdotq_s32(a, m16!(vmulq_u8(q1, vdupq_n_u8(3))), vld1q_s8($x.add(16)));
            a = vdotq_s32(a, m16!(vmulq_u8(q1, vdupq_n_u8(9))), vld1q_s8($x.add(32)));
            a = vdotq_s32(a, m16!(vmulq_u8(q1, vdupq_n_u8(27))), vld1q_s8($x.add(48)));
            vdotq_s32(a, m16!(vmulq_u8(q1, vdupq_n_u8(81))), vld1q_s8($x.add(64)))
        }};
    }
    let p3h: [u8; 16] = [1, 1, 3, 3, 9, 9, 27, 27, 1, 1, 3, 3, 9, 9, 27, 27];
    let p3h = vld1q_u8(p3h.as_ptr());
    let mut facc = vdupq_n_f32(0.0);
    let mut corr = 0f32;
    let mut bi = 0;
    while bi + 2 <= nb {
        let (ba, bb) = (row.as_ptr().add(bi * BLK), row.as_ptr().add((bi + 1) * BLK));
        let (xa, xb) = (x.q.as_ptr().add(bi * QK), x.q.as_ptr().add((bi + 1) * QK));
        let z = vdupq_n_s32(0);
        let mut acc_a = stage1!(ba, xa, z);
        let mut acc_b = stage1!(bb, xb, z);
        // second stages of both blocks: [A(8) | B(8)]
        let q2 = vcombine_u8(vld1_u8(ba.add(16)), vld1_u8(bb.add(16)));
        let s0 = m16!(q2);
        let s1 = m16!(vmulq_u8(q2, vdupq_n_u8(3)));
        let s2 = m16!(vmulq_u8(q2, vdupq_n_u8(9)));
        let s3 = m16!(vmulq_u8(q2, vdupq_n_u8(27)));
        let s4 = m16!(vmulq_u8(q2, vdupq_n_u8(81)));
        let ha = u16::from_le_bytes([*ba.add(24), *ba.add(25)]);
        let hb = u16::from_le_bytes([*bb.add(24), *bb.add(25)]);
        let h = vreinterpretq_u8_u16(vcombine_u16(vdup_n_u16(ha), vdup_n_u16(hb)));
        let hq = m16!(vmulq_u8(h, p3h));
        acc_a = vdotq_s32(acc_a, zip64!(s0, s1, false), vld1q_s8(xa.add(80)));
        acc_b = vdotq_s32(acc_b, zip64!(s0, s1, true), vld1q_s8(xb.add(80)));
        acc_a = vdotq_s32(acc_a, zip64!(s2, s3, false), vld1q_s8(xa.add(96)));
        acc_b = vdotq_s32(acc_b, zip64!(s2, s3, true), vld1q_s8(xb.add(96)));
        acc_a = vdotq_s32(acc_a, zip64!(s4, hq, false), vld1q_s8(xa.add(112)));
        acc_b = vdotq_s32(acc_b, zip64!(s4, hq, true), vld1q_s8(xb.add(112)));
        let da = h2f(u16::from_le_bytes([*ba.add(26), *ba.add(27)])) * x.s[bi];
        let db = h2f(u16::from_le_bytes([*bb.add(26), *bb.add(27)])) * x.s[bi + 1];
        facc = vfmaq_n_f32(facc, vcvtq_f32_s32(acc_a), -da);
        facc = vfmaq_n_f32(facc, vcvtq_f32_s32(acc_b), -db);
        corr -= da * x.sum[bi] as f32 + db * x.sum[bi + 1] as f32;
        bi += 2;
    }
    let mut total = vaddvq_f32(facc) + corr;
    if bi < nb {
        // odd last block: reference math for it
        let off = bi * BLK;
        let mut t = [0i8; QK];
        let d = ptq1_decode(&row[off..off + BLK], &mut t);
        let s: i32 = (0..QK).map(|j| t[j] as i32 * x.q[bi * QK + j] as i32).sum();
        total += s as f32 * (d * x.s[bi]);
    }
    total
}

#[inline(always)]
fn row_ptq1_128(row: &[u8], x: &XQ) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if crate::quant::use_sdot() {
        // SAFETY: dotprod present; row holds whole blocks and x covers them
        return unsafe { row_ptq1_v3(row, x) };
    }
    row_ptq1_ref128(row, x)
}

#[inline(always)]
#[allow(dead_code)]
fn row_ptq1(row: &[u8], xq: &[i8], xs: &[f32], x8: &[i32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if crate::quant::use_sdot() {
        // SAFETY: dotprod present; row holds whole blocks, xq/xs/x8 cover them
        return unsafe { row_ptq1_sdot(row, xq, xs, x8) };
    }
    let _ = x8;
    row_ptq1_ref(row, xq, xs)
}

/// A matmul weight of the model.
pub enum Mat {
    /// PTQ1_0 rows, with the Hadamard transform its input needs (index into `Qwen35::rots`). `bin`:
    /// Q1_0 (1-bit) weights, held only in `tl` in the b1 layout (b1.rs), `data` empty.
    Ternary { data: &'static [u8], rows: usize, cols: usize, rot: Option<usize>, tl: Option<&'static [u8]>, bin: bool },
    /// small float matrix (BF16/F32 in the file), as f32
    F32 { w: Vec<f32>, rows: usize, cols: usize },
}

impl Mat {
    fn rows(&self) -> usize {
        match self {
            Mat::Ternary { rows, .. } | Mat::F32 { rows, .. } => *rows,
        }
    }
}

// ---------------------------------------------------------------- Hadamard

/// In-place normalized Sylvester Walsh-Hadamard transform of each 1024-block (H symmetric, H·H = I).
pub fn fwht_blocks(x: &mut [f32], block: usize) {
    let scale = 1.0 / (block as f32).sqrt();
    for b in x.chunks_exact_mut(block) {
        // h = 1 and 2 together (radix 4), then contiguous halves that LLVM vectorizes
        let mut h = 1;
        if block % 4 == 0 {
            for c in b.chunks_exact_mut(4) {
                let (a0, a1, a2, a3) = (c[0] + c[1], c[0] - c[1], c[2] + c[3], c[2] - c[3]);
                c[0] = a0 + a2;
                c[1] = a1 + a3;
                c[2] = a0 - a2;
                c[3] = a1 - a3;
            }
            h = 4;
        }
        while h < block {
            for c in b.chunks_exact_mut(2 * h) {
                let (lo, hi) = c.split_at_mut(h);
                for (a, c) in lo.iter_mut().zip(hi.iter_mut()) {
                    let (u, v) = (*a, *c);
                    *a = u + v;
                    *c = u - v;
                }
            }
            h *= 2;
        }
        for v in b.iter_mut() {
            *v *= scale;
        }
    }
}

/// Activation-side transform of one folded weight family.
pub struct Rot {
    signs: Vec<f32>,
    block: usize,
    /// GDN ssm_out: tiled [hd, nk, rep] -> grouped [hd, rep, nk] head order first
    perm: Option<(usize, usize, usize)>,
}

impl Rot {
    fn apply(&self, x: &[f32], out: &mut Vec<f32>) {
        out.clear();
        match self.perm {
            Some((hd, nk, rep)) => {
                out.resize(x.len(), 0.0);
                for r in 0..rep {
                    for k in 0..nk {
                        let src = &x[(r * nk + k) * hd..(r * nk + k + 1) * hd]; // tiled: head r*nk+k
                        out[(k * rep + r) * hd..(k * rep + r + 1) * hd].copy_from_slice(src); // grouped
                    }
                }
            }
            None => out.extend_from_slice(x),
        }
        for (v, s) in out.iter_mut().zip(&self.signs) {
            *v *= s;
        }
        fwht_blocks(out, self.block);
    }
}

#[derive(Clone, Copy)]
pub struct AttnShape {
    pub nt: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub kv_dim: usize,
    pub pos0: usize,
}

/// Attention mode for a batch: 0 = one task per (token, head), 1 = grouped (CPURUN_ATTN=0/1;
/// default grouped for >= 4 tokens).
fn attn_mode(nt: usize) -> u8 {
    static V: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("CPURUN_ATTN").ok().and_then(|v| v.parse().ok())).unwrap_or(if nt >= SMALL_BATCH { 1 } else { 0 })
}

/// Causal attention of `nt` queries (token-major, nh heads of hd) over the f16 K/V cache rows
/// 0..pos0+t. Output token-major like q.
pub fn attention(q: &[f32], kc: KvView, vc: KvView, att: &mut [f32], sh: AttnShape, mode: u8) {
    let AttnShape { nh, nkv, hd, kv_dim, pos0, .. } = sh;
    let scale = 1.0 / (hd as f32).sqrt();
    let group = nh / nkv;
    #[cfg(target_arch = "aarch64")]
    if mode == 1 && hd % 16 == 0 {
        attn_grouped(q, kc, vc, att, sh, scale, group);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if !kc.q.is_empty() && hd % 16 == 0 && hd <= 256 && group <= 8 && std::env::var("CPURUN_ATTN_DEC").map_or(true, |v| v != "0") {
        attn_split(q, kc, vc, att, sh, scale);
        return;
    }
    let ap = crate::spin::SyncPtr(att.as_mut_ptr());
    crate::spin::par_for(att.len() / hd, |idx| {
        // SAFETY: task idx writes only its own hd outputs
        let out = unsafe { std::slice::from_raw_parts_mut(ap.get().add(idx * hd), hd) };
        let (t, hh) = (idx / nh, idx % nh);
        let pos = pos0 + t;
        let qh = &q[t * nh * hd + hh * hd..t * nh * hd + (hh + 1) * hd];
        let kvh = (hh / group) * hd;
        let mut sc: Vec<f32> = (0..=pos).map(|p| kc.dot(qh, p * kv_dim + kvh) * scale).collect();
        softmax(&mut sc);
        out.fill(0.0);
        for (p, &a) in sc.iter().enumerate() {
            vc.axpy(out, a, p * kv_dim + kvh);
        }
    });
}

/// Positions per task in `attn_split` (fixed, so results do not depend on the thread count).
const SPLIT: usize = 128;

thread_local! {
    static SPLIT_BUF: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Decode-sized attention over int8 K/V ("split-K" / flash-decoding): one task per (token, KV head,
/// block of SPLIT positions). Each K and V row is converted to f32 once (scale folded in) and used
/// by all query heads of its group; every task keeps (max, sum, weighted V) per head, and the blocks
/// are merged in a fixed order. Per query the result depends only on that query and the cache, so
/// a speculative verify batch gives exactly the numbers of token-by-token decode.
#[cfg(target_arch = "aarch64")]
fn attn_split(q: &[f32], kc: KvView, vc: KvView, att: &mut [f32], sh: AttnShape, scale: f32) {
    let AttnShape { nt, nh, nkv, hd, kv_dim, pos0 } = sh;
    let g = nh / nkv;
    let nblk = (pos0 + nt).div_ceil(SPLIT); // blocks of the longest query
    let stride = hd + 2; // per head and block: weighted V, max, sum
    let ntask = nt * nkv * nblk;
    SPLIT_BUF.with(|b| {
        let mut b = b.borrow_mut();
        if b.len() < ntask * g * stride {
            b.resize(ntask * g * stride, 0.0);
        }
        let pp = crate::spin::SyncPtr(b.as_mut_ptr());
        crate::spin::par_for(ntask, |task| {
            let (t, rest) = (task / (nkv * nblk), task % (nkv * nblk));
            let (kh, blk) = (rest / nblk, rest % nblk);
            let npos = pos0 + t + 1;
            let p0 = blk * SPLIT;
            // SAFETY: task `task` writes only its own g*stride values
            let part = unsafe { std::slice::from_raw_parts_mut(pp.get().add(task * g * stride), g * stride) };
            if p0 >= npos {
                for j in 0..g {
                    part[j * stride + hd] = f32::NEG_INFINITY;
                    part[j * stride + hd + 1] = 0.0;
                }
                return;
            }
            let p1 = (p0 + SPLIT).min(npos);
            let n = p1 - p0;
            let qh = |j: usize| &q[t * nh * hd + (kh * g + j) * hd..t * nh * hd + (kh * g + j + 1) * hd];
            let mut sc = [[0f32; SPLIT]; 8];
            // SAFETY: hd <= 256 and a multiple of 16 (checked by the caller); offsets are inside the cache views
            unsafe {
                let qs: [*const f32; 8] = std::array::from_fn(|j| if j < g { qh(j).as_ptr() } else { std::ptr::null() });
                macro_rules! go {
                    ($G:literal) => {{
                        for i in 0..n {
                            let off = (p0 + i) * kv_dim + kh * hd;
                            let r = split_scores::<$G>(&qs, kc.q.as_ptr().add(off), kc.s.as_ptr().add(off / KV_GROUP), hd);
                            for j in 0..$G {
                                sc[j][i] = r[j] * scale;
                            }
                        }
                        split_softmax(&mut sc, g, n, part, stride, hd);
                        split_values::<$G>(&sc, vc.q.as_ptr().add(p0 * kv_dim + kh * hd), vc.s.as_ptr(), (p0 * kv_dim + kh * hd), kv_dim, n, hd, part.as_mut_ptr(), stride);
                    }};
                }
                match g {
                    1 => go!(1),
                    2 => go!(2),
                    3 => go!(3),
                    4 => go!(4),
                    5 => go!(5),
                    6 => go!(6),
                    7 => go!(7),
                    _ => go!(8),
                }
            }
        });
        // merge the blocks of each (token, head), in block order
        let parts = crate::spin::SyncPtr(b.as_mut_ptr());
        let ap = crate::spin::SyncPtr(att.as_mut_ptr());
        crate::spin::par_for(nt * nh, |idx| {
            let (t, hh) = (idx / nh, idx % nh);
            let (kh, j) = (hh / g, hh % g);
            // SAFETY: reads the finished partials; writes only this (token, head)'s hd outputs
            let out = unsafe { std::slice::from_raw_parts_mut(ap.get().add(idx * hd), hd) };
            let part = |blk: usize| unsafe {
                std::slice::from_raw_parts(parts.get().add(((t * nkv + kh) * nblk + blk) * g * stride + j * stride), stride)
            };
            let mx = (0..nblk).map(|bk| part(bk)[hd]).fold(f32::NEG_INFINITY, f32::max);
            out.fill(0.0);
            let mut den = 0.0;
            for bk in 0..nblk {
                let p = part(bk);
                if p[hd] == f32::NEG_INFINITY {
                    continue;
                }
                let w = (p[hd] - mx).exp();
                den += w * p[hd + 1];
                for (o, &v) in out.iter_mut().zip(&p[..hd]) {
                    *o += w * v;
                }
            }
            let inv = 1.0 / den;
            out.iter_mut().for_each(|o| *o *= inv);
        });
    });
}

/// Scores of one K row (int8, one scale per KV_GROUP) against G query heads (f32), unscaled.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn split_scores<const G: usize>(q: &[*const f32; 8], kq: *const i8, ks: *const f32, hd: usize) -> [f32; G] {
    use std::arch::aarch64::*;
    let mut a = [[vdupq_n_f32(0.0); 4]; G];
    for c in (0..hd).step_by(16) {
        let k = i8x16_f32(kq.add(c));
        let s = *ks.add(c / KV_GROUP);
        let k = [vmulq_n_f32(k[0], s), vmulq_n_f32(k[1], s), vmulq_n_f32(k[2], s), vmulq_n_f32(k[3], s)];
        for j in 0..G {
            for m in 0..4 {
                a[j][m] = vfmaq_f32(a[j][m], vld1q_f32(q[j].add(c + 4 * m)), k[m]);
            }
        }
    }
    std::array::from_fn(|j| vaddvq_f32(vaddq_f32(vaddq_f32(a[j][0], a[j][1]), vaddq_f32(a[j][2], a[j][3]))))
}

/// Per head: scores -> exp(score - max) in place; writes (max, sum) after the hd values of `part`.
fn split_softmax(sc: &mut [[f32; SPLIT]; 8], g: usize, n: usize, part: &mut [f32], stride: usize, hd: usize) {
    for j in 0..g {
        let s = &mut sc[j][..n];
        let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for v in s.iter_mut() {
            *v = (*v - mx).exp();
            sum += *v;
        }
        part[j * stride + hd] = mx;
        part[j * stride + hd + 1] = sum;
    }
}

/// part[j][..hd] = sum_i w[j][i] * V row i, 16 columns at a time with all G heads in registers.
/// `vq` points at row 0's values of this KV head, `off0` is its element offset (for the scales).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn split_values<const G: usize>(w: &[[f32; SPLIT]; 8], vq: *const i8, vs: *const f32, off0: usize, kv_dim: usize, n: usize, hd: usize, part: *mut f32, stride: usize) {
    use std::arch::aarch64::*;
    for c in (0..hd).step_by(16) {
        let mut a = [[vdupq_n_f32(0.0); 4]; G];
        for i in 0..n {
            let v = i8x16_f32(vq.add(i * kv_dim + c));
            let s = *vs.add((off0 + i * kv_dim + c) / KV_GROUP);
            for j in 0..G {
                let wj = w[j][i] * s;
                for m in 0..4 {
                    a[j][m] = vfmaq_n_f32(a[j][m], v[m], wj);
                }
            }
        }
        for j in 0..G {
            for m in 0..4 {
                vst1q_f32(part.add(j * stride + c + 4 * m), a[j][m]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn smmla_s(acc: std::arch::aarch64::int32x4_t, a: std::arch::aarch64::int8x16_t, b: std::arch::aarch64::int8x16_t) -> std::arch::aarch64::int32x4_t {
    let mut r = acc;
    std::arch::asm!("smmla {r:v}.4s, {a:v}.16b, {b:v}.16b", r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b,
        options(pure, nomem, nostack));
    r
}

/// Scores of a 64-row block with SMMLA: tiles of 2 query pairs x 4 row pairs, int32 sums per 64-value
/// group, then scaled by (query scale x key scale) of that group. sc[(pb + r) * nq4 + q] = score·scale.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
#[allow(clippy::too_many_arguments)]
unsafe fn scores_mm(qpk: &[i8], sqv: &[f32], kpk: &[i8], skv: &[f32], nqp: usize, nrp: usize, ks: usize, ng: usize,
                    sc: &mut [f32], pb: usize, n: usize, nq4: usize, scale: f32) {
    use std::arch::aarch64::*;
    let kpg = ks / ng; // k-steps per scale group
    for qp2 in (0..nqp).step_by(2) {
        for rp4 in (0..nrp).step_by(4) {
            let mut f = [vdupq_n_f32(0.0); 8];
            for g in 0..ng {
                let mut c = [vdupq_n_s32(0); 8];
                for j in g * kpg..(g + 1) * kpg {
                    let a: [int8x16_t; 2] = std::array::from_fn(|i| vld1q_s8(qpk.as_ptr().add(((qp2 + i) * ks + j) * 16)));
                    let b: [int8x16_t; 4] = std::array::from_fn(|u| vld1q_s8(kpk.as_ptr().add(((rp4 + u) * ks + j) * 16)));
                    for i in 0..2 {
                        for u in 0..4 {
                            c[i * 4 + u] = smmla_s(c[i * 4 + u], a[i], b[u]);
                        }
                    }
                }
                for i in 0..2 {
                    let sqg = vld1q_f32(sqv.as_ptr().add(((qp2 + i) * ng + g) * 4));
                    for u in 0..4 {
                        let sv = vmulq_f32(sqg, vld1q_f32(skv.as_ptr().add(((rp4 + u) * ng + g) * 4)));
                        f[i * 4 + u] = vfmaq_f32(f[i * 4 + u], vcvtq_f32_s32(c[i * 4 + u]), sv);
                    }
                }
            }
            for i in 0..2 {
                for u in 0..4 {
                    let mut l = [0f32; 4];
                    vst1q_f32(l.as_mut_ptr(), f[i * 4 + u]);
                    for (k, &v) in l.iter().enumerate() {
                        let (qi, r) = (2 * (qp2 + i) + k / 2, 2 * (rp4 + u) + k % 2);
                        if r < n {
                            sc[(pb + r) * nq4 + qi] = v * scale;
                        }
                    }
                }
            }
        }
    }
}

/// exp(x) for 4 lanes (Cephes expf polynomial, ~1 ulp); exp(-inf) = 0.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn exp_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let zero = vcltq_f32(x, vdupq_n_f32(-87.3));
    let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3)), vdupq_n_f32(88.3));
    let n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(std::f32::consts::LOG2_E)));
    let r = vfmsq_f32(vfmsq_f32(x, n, vdupq_n_f32(0.693359375)), n, vdupq_n_f32(-2.12194440e-4));
    let mut p = vdupq_n_f32(1.9875691500e-4);
    for c in [1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1] {
        p = vfmaq_f32(vdupq_n_f32(c), p, r);
    }
    let e = vaddq_f32(vfmaq_f32(r, vmulq_f32(r, r), p), vdupq_n_f32(1.0));
    let scale = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127))));
    vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(vmulq_f32(e, scale)), zero))
}

/// SME for the P·V product of prefill attention (CPURUN_ATTN_SME=0: NEON).
fn attn_sme() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| crate::tlmm::sme::available() && !std::env::var("CPURUN_ATTN_SME").is_ok_and(|v| v == "0"))
}

/// out[16 x 64] (+)= Σ_r p[r][0..16] ⊗ v[r][0..64] with SME FMOPA (f32, four 16x16 ZA tiles).
/// Strides in bytes; `acc`: add to `out` instead of overwriting it. n >= 1.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn sme_pv(p: *const f32, ps: usize, v: *const f32, vs: usize, n: usize, out: *mut f32, os: usize, acc: bool) {
    std::arch::asm!(
        ".arch_extension sme2",
        "smstart",
        "ptrue p0.s",
        "ptrue pn8.s",
        "zero {{za}}",
        "cbz {acc}, 2f",
        "mov w12, #0",
        "mov x13, {o}",
        "1:",
        "ld1w {{za0h.s[w12, 0]}}, p0/z, [x13]",
        "add x14, x13, #64",
        "ld1w {{za1h.s[w12, 0]}}, p0/z, [x14]",
        "add x14, x13, #128",
        "ld1w {{za2h.s[w12, 0]}}, p0/z, [x14]",
        "add x14, x13, #192",
        "ld1w {{za3h.s[w12, 0]}}, p0/z, [x14]",
        "add x13, x13, {os}",
        "add w12, w12, #1",
        "cmp w12, #16",
        "b.ne 1b",
        "2:",
        "ld1w {{z0.s}}, p0/z, [{p}]",
        "ld1w {{z4.s-z7.s}}, pn8/z, [{v}]",
        "add {p}, {p}, {ps}",
        "add {v}, {v}, {vs}",
        "fmopa za0.s, p0/m, p0/m, z0.s, z4.s",
        "fmopa za1.s, p0/m, p0/m, z0.s, z5.s",
        "fmopa za2.s, p0/m, p0/m, z0.s, z6.s",
        "fmopa za3.s, p0/m, p0/m, z0.s, z7.s",
        "subs {n}, {n}, #1",
        "b.ne 2b",
        "mov w12, #0",
        "mov x13, {o}",
        "3:",
        "st1w {{za0h.s[w12, 0]}}, p0, [x13]",
        "add x14, x13, #64",
        "st1w {{za1h.s[w12, 0]}}, p0, [x14]",
        "add x14, x13, #128",
        "st1w {{za2h.s[w12, 0]}}, p0, [x14]",
        "add x14, x13, #192",
        "st1w {{za3h.s[w12, 0]}}, p0, [x14]",
        "add x13, x13, {os}",
        "add w12, w12, #1",
        "cmp w12, #16",
        "b.ne 3b",
        "smstop",
        p = inout(reg) p => _,
        ps = in(reg) ps,
        v = inout(reg) v => _,
        vs = in(reg) vs,
        n = inout(reg) n => _,
        o = in(reg) out,
        os = in(reg) os,
        acc = in(reg) acc as u64,
        out("x12") _, out("x13") _, out("x14") _,
        out("p0") _, out("p8") _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
        options(nostack),
    );
}

/// Prefill attention as small matrix products. One task = (kv head, TB tokens): its
/// nq = TB·group queries share every K/V row. Scores S[p][q] = K·Q in 4x4 register tiles, softmax
/// per query, then O[q] = Σ_p S[p][q] V[p] in tiles of 4 queries x 16 dims. K/V rows are converted
/// from f16 once per task, 64 rows at a time.
#[cfg(target_arch = "aarch64")]
fn attn_grouped(q: &[f32], kc: KvView, vc: KvView, att: &mut [f32], sh: AttnShape, scale: f32, group: usize) {
    use std::arch::aarch64::*;
    const TB: usize = 16;
    const PB: usize = 64;
    let AttnShape { nt, nh, nkv, hd, kv_dim, pos0 } = sh;
    let attp = att.as_mut_ptr() as usize;
    let nblk = nt.div_ceil(TB);
    (0..nkv * nblk).into_par_iter().for_each(|job| {
        let (g, tb) = (job / nblk, job % nblk);
        let (t0, t1) = (tb * TB, ((tb + 1) * TB).min(nt));
        let kvh = g * hd;
        let np = pos0 + t1; // rows 0..np
        let queries: Vec<(usize, usize)> = (t0..t1).flat_map(|t| (g * group..(g + 1) * group).map(move |hh| (t, hh))).collect();
        let nq = queries.len();
        let use_sme = hd % 64 == 0 && attn_sme();
        // queries padded to 16 for SME tiles (4 otherwise)
        let nq4 = if use_sme { nq.div_ceil(16) * 16 } else { nq.div_ceil(4) * 4 };
        let mut qb = vec![0f32; nq4 * hd];
        for (qi, &(t, hh)) in queries.iter().enumerate() {
            qb[qi * hd..(qi + 1) * hd].copy_from_slice(&q[t * nh * hd + hh * hd..t * nh * hd + (hh + 1) * hd]);
        }
        let mut sc = vec![0f32; np * nq4]; // [p][q]
        let mut buf = vec![0f32; PB * hd];
        // scores: int8 K cache -> Q·K with SMMLA (int8 2x8·8x2, 32 MACs per instruction)
        let use_mm = !kc.q.is_empty() && hd % KV_GROUP == 0 && crate::tlmm::available();
        if use_mm {
            let (ng, ks, nqp) = (hd / KV_GROUP, hd / 8, nq4 / 2);
            // Q to int8 per 64 values; pairs of queries interleaved per k-step of 8 (SMMLA A operand)
            let mut qq = vec![0i8; hd];
            let mut qpk = vec![0i8; nqp * ks * 16];
            let mut sqv = vec![0f32; nqp * ng * 4]; // lanes (q0,r0) (q0,r1) (q1,r0) (q1,r1)
            for qi in 0..nq4 {
                let (p2, h) = (qi / 2, qi % 2);
                for gg in 0..ng {
                    let xg = &qb[qi * hd + gg * KV_GROUP..qi * hd + (gg + 1) * KV_GROUP];
                    let amax = xg.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let sq = amax / 127.0;
                    let inv = if sq > 0.0 { 1.0 / sq } else { 0.0 };
                    for (o, &v) in qq[gg * KV_GROUP..(gg + 1) * KV_GROUP].iter_mut().zip(xg) {
                        *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                    sqv[(p2 * ng + gg) * 4 + 2 * h] = sq;
                    sqv[(p2 * ng + gg) * 4 + 2 * h + 1] = sq;
                }
                for j in 0..ks {
                    qpk[(p2 * ks + j) * 16 + 8 * h..(p2 * ks + j) * 16 + 8 * h + 8].copy_from_slice(&qq[8 * j..8 * j + 8]);
                }
            }
            let mut kpk = vec![0i8; PB / 2 * ks * 16];
            let mut skv = vec![0f32; PB / 2 * ng * 4];
            for pb in (0..np).step_by(PB) {
                let n = PB.min(np - pb);
                let nrp = n.div_ceil(8) * 4; // row pairs, a multiple of 4
                for rp in 0..nrp {
                    for h in 0..2 {
                        let r = 2 * rp + h;
                        let off = (pb + r) * kv_dim + kvh;
                        for gg in 0..ng {
                            let sk = if r < n { kc.s[off / KV_GROUP + gg] } else { 0.0 };
                            skv[(rp * ng + gg) * 4 + h] = sk;
                            skv[(rp * ng + gg) * 4 + 2 + h] = sk;
                        }
                        for j in 0..ks {
                            let dst = &mut kpk[(rp * ks + j) * 16 + 8 * h..(rp * ks + j) * 16 + 8 * h + 8];
                            if r < n {
                                dst.copy_from_slice(&kc.q[off + 8 * j..off + 8 * j + 8]);
                            } else {
                                dst.fill(0);
                            }
                        }
                    }
                }
                unsafe { scores_mm(&qpk, &sqv, &kpk, &skv, nqp, nrp, ks, ng, &mut sc, pb, n, nq4, scale) };
            }
        }
        for pb in (0..np).step_by(PB) {
            if use_mm {
                break;
            }
            let n = PB.min(np - pb);
            let n4 = n.div_ceil(4) * 4;
            for r in 0..n4 {
                let dst = &mut buf[r * hd..(r + 1) * hd];
                if r < n {
                    kc.row(dst, (pb + r) * kv_dim + kvh);
                } else {
                    dst.fill(0.0);
                }
            }
            for q4 in (0..nq4).step_by(4) {
                for r4 in (0..n4).step_by(4) {
                    unsafe {
                        let mut acc = [vdupq_n_f32(0.0); 16];
                        let qp: [*const f32; 4] = std::array::from_fn(|i| qb.as_ptr().add((q4 + i) * hd));
                        let kp: [*const f32; 4] = std::array::from_fn(|j| buf.as_ptr().add((r4 + j) * hd));
                        for d in (0..hd).step_by(4) {
                            let qv: [float32x4_t; 4] = std::array::from_fn(|i| vld1q_f32(qp[i].add(d)));
                            let kv: [float32x4_t; 4] = std::array::from_fn(|j| vld1q_f32(kp[j].add(d)));
                            for i in 0..4 {
                                for j in 0..4 {
                                    acc[i * 4 + j] = vfmaq_f32(acc[i * 4 + j], qv[i], kv[j]);
                                }
                            }
                        }
                        for j in 0..4 {
                            if r4 + j < n {
                                for i in 0..4 {
                                    sc[(pb + r4 + j) * nq4 + q4 + i] = vaddvq_f32(acc[i * 4 + j]) * scale;
                                }
                            }
                        }
                    }
                }
            }
        }
        // causal softmax, row by row across all queries (contiguous): rows below `full` are seen by
        // every query of the block; the last rows only by the later tokens (masked to -inf). The
        // 1/sum is applied to the output.
        let full = (pos0 + t0 + 1).min(np);
        let lim: Vec<usize> = (0..nq4).map(|qi| queries.get(qi).map_or(0, |&(t, _)| pos0 + t + 1)).collect();
        for p in full..np {
            for qi in 0..nq4 {
                if p >= lim[qi] {
                    sc[p * nq4 + qi] = f32::NEG_INFINITY;
                }
            }
        }
        let mut mx = vec![f32::NEG_INFINITY; nq4];
        let mut sum = vec![0f32; nq4];
        unsafe {
            for p in 0..np {
                let row = sc.as_ptr().add(p * nq4);
                for q4 in (0..nq4).step_by(4) {
                    let m = mx.as_mut_ptr().add(q4);
                    vst1q_f32(m, vmaxq_f32(vld1q_f32(m), vld1q_f32(row.add(q4))));
                }
            }
            for p in 0..np {
                let row = sc.as_mut_ptr().add(p * nq4);
                for q4 in (0..nq4).step_by(4) {
                    let e = exp_neon(vsubq_f32(vld1q_f32(row.add(q4)), vld1q_f32(mx.as_ptr().add(q4))));
                    vst1q_f32(row.add(q4), e);
                    let sp = sum.as_mut_ptr().add(q4);
                    vst1q_f32(sp, vaddq_f32(vld1q_f32(sp), e));
                }
            }
        }
        // O = S^T V
        let mut out = vec![0f32; nq4 * hd];
        if use_sme {
            // V rows to f32 in blocks of VB, then per (16 queries, 64 dims) one SME call over the block
            const VB: usize = 512;
            let mut vb = vec![0f32; VB.min(np) * hd];
            for (bi, pb) in (0..np).step_by(VB).enumerate() {
                let n = VB.min(np - pb);
                for r in 0..n {
                    vc.row(&mut vb[r * hd..(r + 1) * hd], (pb + r) * kv_dim + kvh);
                }
                for q0 in (0..nq4).step_by(16) {
                    for d0 in (0..hd).step_by(64) {
                        unsafe {
                            sme_pv(sc.as_ptr().add(pb * nq4 + q0), nq4 * 4, vb.as_ptr().add(d0), hd * 4, n,
                                out.as_mut_ptr().add(q0 * hd + d0), hd * 4, bi > 0)
                        };
                    }
                }
            }
        }
        for pb in (0..np).step_by(PB) {
            if use_sme {
                break;
            }
            let n = PB.min(np - pb);
            for r in 0..n {
                vc.row(&mut buf[r * hd..(r + 1) * hd], (pb + r) * kv_dim + kvh);
            }
            for q4 in (0..nq4).step_by(4) {
                for d16 in (0..hd).step_by(16) {
                    unsafe {
                        let op: [*mut f32; 4] = std::array::from_fn(|i| out.as_mut_ptr().add((q4 + i) * hd + d16));
                        let mut acc: [float32x4_t; 16] = std::array::from_fn(|x| vld1q_f32(op[x / 4].add(4 * (x % 4))));
                        for r in 0..n {
                            let a = vld1q_f32(sc.as_ptr().add((pb + r) * nq4 + q4));
                            let vp = buf.as_ptr().add(r * hd + d16);
                            let v: [float32x4_t; 4] = std::array::from_fn(|k| vld1q_f32(vp.add(4 * k)));
                            for k in 0..4 {
                                acc[k] = vfmaq_laneq_f32::<0>(acc[k], v[k], a);
                                acc[4 + k] = vfmaq_laneq_f32::<1>(acc[4 + k], v[k], a);
                                acc[8 + k] = vfmaq_laneq_f32::<2>(acc[8 + k], v[k], a);
                                acc[12 + k] = vfmaq_laneq_f32::<3>(acc[12 + k], v[k], a);
                            }
                        }
                        for x in 0..16 {
                            vst1q_f32(op[x / 4].add(4 * (x % 4)), acc[x]);
                        }
                    }
                }
            }
        }
        for (qi, &(t, hh)) in queries.iter().enumerate() {
            // SAFETY: each (token, head) output belongs to exactly one task
            let dst = unsafe { std::slice::from_raw_parts_mut((attp as *mut f32).add(t * nh * hd + hh * hd), hd) };
            let inv = 1.0 / sum[qi];
            for (d, &v) in dst.iter_mut().zip(&out[qi * hd..(qi + 1) * hd]) {
                *d = v * inv;
            }
        }
    });
}

/// x = x·sigmoid(x) in place.
fn silu_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n4 = x.len() / 4 * 4;
        let one = vdupq_n_f32(1.0);
        for i in (0..n4).step_by(4) {
            let p = x.as_mut_ptr().add(i);
            let v = vld1q_f32(p);
            vst1q_f32(p, vdivq_f32(v, vaddq_f32(one, exp_neon(vnegq_f32(v)))));
        }
        for v in &mut x[n4..] {
            *v /= 1.0 + (-*v).exp();
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for v in x.iter_mut() {
        *v /= 1.0 + (-*v).exp();
    }
}

/// One delta-rule step over a dv x dk state (rows of dk): per row r, sk = S_r·k, sq = S_r·q,
/// d = (v_r - decay·sk)·β, S_r = decay·S_r + d·k, out_r = (decay·sq + d·kq)·scale.
/// NEON: 8 rows at a time, 16 independent accumulators.
#[allow(clippy::too_many_arguments)]
fn delta_rows(s: &mut [f32], dk: usize, dv: usize, k: &[f32], q: &[f32], v: &[f32], decay: f32, b: f32, kq: f32, scale: f32, out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    if dv % 8 == 0 && dk % 4 == 0 {
        use std::arch::aarch64::*;
        unsafe {
            let (kp, qp) = (k.as_ptr(), q.as_ptr());
            let dec = vdupq_n_f32(decay);
            for r0 in (0..dv).step_by(8) {
                let base = s.as_mut_ptr().add(r0 * dk);
                let mut ak = [vdupq_n_f32(0.0); 8];
                let mut aq = [vdupq_n_f32(0.0); 8];
                for c in (0..dk).step_by(4) {
                    let (k4, q4) = (vld1q_f32(kp.add(c)), vld1q_f32(qp.add(c)));
                    for i in 0..8 {
                        let x = vld1q_f32(base.add(i * dk + c));
                        ak[i] = vfmaq_f32(ak[i], x, k4);
                        aq[i] = vfmaq_f32(aq[i], x, q4);
                    }
                }
                let mut d = [0f32; 8];
                for i in 0..8 {
                    let (sk, sq) = (vaddvq_f32(ak[i]), vaddvq_f32(aq[i]));
                    d[i] = (v[r0 + i] - decay * sk) * b;
                    out[r0 + i] = (decay * sq + d[i] * kq) * scale;
                }
                for c in (0..dk).step_by(4) {
                    let k4 = vld1q_f32(kp.add(c));
                    for i in 0..8 {
                        let p = base.add(i * dk + c);
                        vst1q_f32(p, vfmaq_n_f32(vmulq_f32(vld1q_f32(p), dec), k4, d[i]));
                    }
                }
            }
            return;
        }
    }
    for r in 0..dv {
        let row = &mut s[r * dk..(r + 1) * dk];
        let (sk, sq) = dot2(row, k, q);
        let d = (v[r] - decay * sk) * b;
        decay_axpy(row, decay, d, k);
        out[r] = (decay * sq + d * kq) * scale;
    }
}

/// (s·a, s·b) in one pass over s (8 accumulators each, vectorized by LLVM).
#[inline]
fn dot2(s: &[f32], a: &[f32], b: &[f32]) -> (f32, f32) {
    let (mut x, mut y) = ([0f32; 8], [0f32; 8]);
    for ((sc, ac), bc) in s.chunks_exact(8).zip(a.chunks_exact(8)).zip(b.chunks_exact(8)) {
        for k in 0..8 {
            x[k] += sc[k] * ac[k];
            y[k] += sc[k] * bc[k];
        }
    }
    let n = s.len() / 8 * 8;
    let (mut sx, mut sy): (f32, f32) = (x.iter().sum(), y.iter().sum());
    for i in n..s.len() {
        sx += s[i] * a[i];
        sy += s[i] * b[i];
    }
    (sx, sy)
}

/// s = decay·s + d·k
#[inline]
fn decay_axpy(s: &mut [f32], decay: f32, d: f32, k: &[f32]) {
    for (v, &kk) in s.iter_mut().zip(k) {
        *v = *v * decay + d * kk;
    }
}

/// Batches below this many tokens (decode, speculative verify) run the exact single-token paths
/// (TL kernel, per-head attention) on the spinning pool; from here on (prefill) the GEMM, grouped
/// attention and rayon.
pub const SMALL_BATCH: usize = 16;

/// Batches of at least this many tokens use the SMMLA GEMM (tlmm.rs) instead of the TL kernel
/// (CPURUN_GEMM_MIN; CPURUN_GEMM=0 turns it off).
fn gemm_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        if std::env::var("CPURUN_GEMM").is_ok_and(|v| v == "0") {
            return usize::MAX;
        }
        std::env::var("CPURUN_GEMM_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(24)
    })
}

/// Tokens per prefill step (CPURUN_PREFILL_T): 256 with the GEMM, else 8.
pub fn prefill_chunk() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CPURUN_PREFILL_T").ok().and_then(|v| v.parse().ok()).unwrap_or(
            if gemm_min() <= 256 && crate::tlmm::available() { 256 } else { 8 },
        )
    })
}

/// Inputs of at least this many values (tokens x columns) get their rotation/quantization/tables
/// built on all cores (CPURUN_PREP_PAR; 0 = always, a huge value = never).
fn prep_par_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CPURUN_PREP_PAR").ok().and_then(|v| v.parse().ok()).unwrap_or(8192))
}

/// Input side of the int8 TL kernel for one token: rotate (perm, signs, blockwise FWHT), quantize
/// each 128 values to |q| <= X8_MAX, and build the lookup tables. Works one rotation block at a
/// time, so the blocks can go to different cores; same arithmetic as Rot::apply + quantize_to +
/// build_tables8, bit for bit.
fn prep_tl8(rot: Option<&Rot>, x: &[f32], buf: &mut Vec<f32>, tables: &mut [u8], xs: &mut [f32], par: bool) {
    use crate::tl::{table8_block, TABLE8_BYTES, TRIPLES, X8_MAX};
    let cols = x.len();
    buf.clear();
    match rot.and_then(|r| r.perm) {
        Some((hd, nk, rep)) => {
            buf.resize(cols, 0.0);
            for r in 0..rep {
                for k in 0..nk {
                    buf[(k * rep + r) * hd..(k * rep + r + 1) * hd].copy_from_slice(&x[(r * nk + k) * hd..(r * nk + k + 1) * hd]);
                }
            }
        }
        None => buf.extend_from_slice(x),
    }
    let cb = rot.map(|r| r.block).unwrap_or(8 * QK);
    let cb = if cb % QK == 0 && cols % cb == 0 { cb } else { QK }; // (rot blocks always divide cols)
    let tb = TRIPLES * TABLE8_BYTES;
    let work = |(i, ((v, tbl), sc)): (usize, ((&mut [f32], &mut [u8]), &mut [f32]))| {
        if let Some(r) = rot {
            for (a, s) in v.iter_mut().zip(&r.signs[i * cb..(i + 1) * cb]) {
                *a *= s;
            }
            fwht_blocks(v, r.block);
        }
        let mut q = [0i8; QK];
        for (j, xb) in v.chunks_exact(QK).enumerate() {
            let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            let s = amax / X8_MAX;
            let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
            for (qq, &a) in q.iter_mut().zip(xb) {
                *qq = (a * inv).round().clamp(-X8_MAX, X8_MAX) as i8;
            }
            sc[j] = s;
            table8_block(&q, &mut tbl[j * tb..(j + 1) * tb]);
        }
    };
    if par {
        let (bp, tp, xp) = (crate::spin::SyncPtr(buf.as_mut_ptr()), crate::spin::SyncPtr(tables.as_mut_ptr()), crate::spin::SyncPtr(xs.as_mut_ptr()));
        let nbq = cb / QK;
        crate::spin::par_for(cols / cb, |i| {
            // SAFETY: chunk i of each buffer belongs to task i
            unsafe {
                work((i, ((std::slice::from_raw_parts_mut(bp.get().add(i * cb), cb), std::slice::from_raw_parts_mut(tp.get().add(i * nbq * tb), nbq * tb)),
                    std::slice::from_raw_parts_mut(xp.get().add(i * nbq), nbq))));
            }
        });
    } else {
        buf.chunks_mut(cb).zip(tables.chunks_mut(cb / QK * tb)).zip(xs.chunks_mut(cb / QK)).enumerate().for_each(work);
    }
}

// ---------------------------------------------------------------- K/V cache (f16 or int8)

/// int8 K/V: one f32 scale per this many values of a row (a head row of 256 has 4 groups).
pub const KV_GROUP: usize = 64;

/// K or V cache of the full-attention layers: f16, or int8 with one scale per 64 values (half the
/// memory and memory traffic; CPURUN_KV=f16 | q8, default q8).
pub struct KvBuf {
    f16: Vec<u16>,
    q: Vec<i8>,
    s: Vec<f32>,
}

pub fn kv_q8() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CPURUN_KV").map_or(true, |v| v != "f16"))
}

impl KvBuf {
    pub fn new(n: usize) -> Self {
        Self::with(n, kv_q8())
    }
    pub fn with(n: usize, q8: bool) -> Self {
        // zeroed allocations stay untouched (no RSS) until a position is written
        if q8 {
            KvBuf { f16: Vec::new(), q: vec![0; n], s: vec![0.0; n / KV_GROUP] }
        } else {
            KvBuf { f16: vec![0; n], q: Vec::new(), s: Vec::new() }
        }
    }
    pub fn bytes(&self) -> usize {
        self.f16.len() * 2 + self.q.len() + self.s.len() * 4
    }
    pub fn len(&self) -> usize {
        self.f16.len().max(self.q.len())
    }
    pub fn is_q8(&self) -> bool {
        !self.q.is_empty() || self.f16.is_empty()
    }
    /// Write one row (a multiple of KV_GROUP values) at element offset `off`.
    pub fn store(&mut self, off: usize, row: &[f32]) {
        if self.q.is_empty() {
            store_f16(&mut self.f16[off..off + row.len()], row);
            return;
        }
        for (g, xg) in row.chunks_exact(KV_GROUP).enumerate() {
            let o = off + g * KV_GROUP;
            let amax = xg.iter().fold(0f32, |m, v| m.max(v.abs()));
            let sc = amax / 127.0;
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            for (q, &v) in self.q[o..o + KV_GROUP].iter_mut().zip(xg) {
                *q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
            self.s[o / KV_GROUP] = sc;
        }
    }
    /// Raw bytes of elements off..off+len (int8 values + their scales, or f16), for saving state.
    pub fn write_range(&self, off: usize, len: usize, w: &mut impl std::io::Write) -> std::io::Result<()> {
        if self.q.is_empty() {
            let v = &self.f16[off..off + len];
            // SAFETY: plain u16 data
            w.write_all(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) })
        } else {
            let q = &self.q[off..off + len];
            w.write_all(unsafe { std::slice::from_raw_parts(q.as_ptr() as *const u8, q.len()) })?;
            let sc = &self.s[off / KV_GROUP..(off + len) / KV_GROUP];
            w.write_all(unsafe { std::slice::from_raw_parts(sc.as_ptr() as *const u8, sc.len() * 4) })
        }
    }
    pub fn read_range(&mut self, off: usize, len: usize, r: &mut impl std::io::Read) -> std::io::Result<()> {
        if self.q.is_empty() {
            let v = &mut self.f16[off..off + len];
            r.read_exact(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 2) })
        } else {
            let q = &mut self.q[off..off + len];
            r.read_exact(unsafe { std::slice::from_raw_parts_mut(q.as_mut_ptr() as *mut u8, q.len()) })?;
            let sc = &mut self.s[off / KV_GROUP..(off + len) / KV_GROUP];
            r.read_exact(unsafe { std::slice::from_raw_parts_mut(sc.as_mut_ptr() as *mut u8, sc.len() * 4) })
        }
    }
    pub fn view(&self, off: usize, len: usize) -> KvView<'_> {
        if self.q.is_empty() {
            KvView { f16: &self.f16[off..off + len], q: &[], s: &[] }
        } else {
            KvView { f16: &[], q: &self.q[off..off + len], s: &self.s[off / KV_GROUP..(off + len) / KV_GROUP] }
        }
    }
}

/// A slot's K or V cache (rows of kv_dim values); offsets are relative to the slot.
#[derive(Clone, Copy)]
pub struct KvView<'a> {
    f16: &'a [u16],
    q: &'a [i8],
    s: &'a [f32],
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn i8x16_f32(p: *const i8) -> [std::arch::aarch64::float32x4_t; 4] {
    use std::arch::aarch64::*;
    let v = vld1q_s8(p);
    let (lo, hi) = (vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v));
    [
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),
        vcvtq_f32_s32(vmovl_high_s16(lo)),
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),
        vcvtq_f32_s32(vmovl_high_s16(hi)),
    ]
}

impl KvView<'_> {
    /// x · row(off..off + x.len())
    #[inline]
    pub fn dot(&self, x: &[f32], off: usize) -> f32 {
        if self.q.is_empty() {
            return dot_f16(x, &self.f16[off..off + x.len()]);
        }
        let mut sum = 0f32;
        for (g, xg) in x.chunks_exact(KV_GROUP).enumerate() {
            let o = off + g * KV_GROUP;
            #[cfg(target_arch = "aarch64")]
            let d = unsafe {
                use std::arch::aarch64::*;
                let mut a = [vdupq_n_f32(0.0); 4];
                for i in (0..KV_GROUP).step_by(16) {
                    let k = i8x16_f32(self.q.as_ptr().add(o + i));
                    for j in 0..4 {
                        a[j] = vfmaq_f32(a[j], vld1q_f32(xg.as_ptr().add(i + 4 * j)), k[j]);
                    }
                }
                vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])))
            };
            #[cfg(not(target_arch = "aarch64"))]
            let d: f32 = xg.iter().zip(&self.q[o..o + KV_GROUP]).map(|(&a, &b)| a * b as f32).sum();
            sum += d * self.s[o / KV_GROUP];
        }
        sum
    }
    /// out += a · row(off..off + out.len())
    #[inline]
    pub fn axpy(&self, out: &mut [f32], a: f32, off: usize) {
        if self.q.is_empty() {
            return axpy_f16(out, a, &self.f16[off..off + out.len()]);
        }
        for (g, og) in out.chunks_exact_mut(KV_GROUP).enumerate() {
            let o = off + g * KV_GROUP;
            let c = a * self.s[o / KV_GROUP];
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let cv = vdupq_n_f32(c);
                for i in (0..KV_GROUP).step_by(16) {
                    let v = i8x16_f32(self.q.as_ptr().add(o + i));
                    for j in 0..4 {
                        let p = og.as_mut_ptr().add(i + 4 * j);
                        vst1q_f32(p, vfmaq_f32(vld1q_f32(p), cv, v[j]));
                    }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            for (y, &v) in og.iter_mut().zip(&self.q[o..o + KV_GROUP]) {
                *y += c * v as f32;
            }
        }
    }
    /// dst = row(off..off + dst.len()) as f32
    #[inline]
    pub fn row(&self, dst: &mut [f32], off: usize) {
        if self.q.is_empty() {
            return f16_row(dst, &self.f16[off..off + dst.len()]);
        }
        for (g, dg) in dst.chunks_exact_mut(KV_GROUP).enumerate() {
            let o = off + g * KV_GROUP;
            let c = self.s[o / KV_GROUP];
            for (y, &v) in dg.iter_mut().zip(&self.q[o..o + KV_GROUP]) {
                *y = c * v as f32;
            }
        }
    }
}

// ---------------------------------------------------------------- f16 helpers

/// f32 -> f16 (round to nearest), 8 values per step with FCVTN (base ARMv8 SIMD).
pub fn store_f16(dst: &mut [u16], src: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = src.len() / 8 * 8;
        for i in (0..n).step_by(8) {
            let a = vld1q_f32(src.as_ptr().add(i));
            let b = vld1q_f32(src.as_ptr().add(i + 4));
            let r: uint16x8_t;
            std::arch::asm!("fcvtn {r:v}.4h, {a:v}.4s", "fcvtn2 {r:v}.8h, {b:v}.4s", a = in(vreg) a, b = in(vreg) b, r = out(vreg) r,
                options(pure, nomem, nostack));
            vst1q_u16(dst.as_mut_ptr().add(i), r);
        }
        for i in n..src.len() {
            dst[i] = f32_to_f16_soft(src[i]);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (d, &v) in dst.iter_mut().zip(src) {
        *d = f32_to_f16_soft(v);
    }
}

fn f32_to_f16_soft(v: f32) -> u16 {
    // only for leftovers / other targets: plain truncating conversion of normal values
    let b = v.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if e <= 0 {
        s
    } else if e >= 31 {
        s | 0x7c00
    } else {
        s | ((e as u16) << 10) | ((b >> 13) & 0x3ff) as u16
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn ld_f16x8(p: *const u16) -> (std::arch::aarch64::float32x4_t, std::arch::aarch64::float32x4_t) {
    let v = std::arch::aarch64::vld1q_u16(p);
    let (lo, hi);
    std::arch::asm!("fcvtl {l:v}.4s, {i:v}.4h", "fcvtl2 {h:v}.4s, {i:v}.8h", i = in(vreg) v, l = out(vreg) lo, h = out(vreg) hi,
        options(pure, nomem, nostack));
    (lo, hi)
}

/// dst = src (f16 -> f32), len multiple of 8.
#[inline]
fn f16_row(dst: &mut [f32], src: &[u16]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        for i in (0..dst.len()).step_by(8) {
            let (a, b) = ld_f16x8(src.as_ptr().add(i));
            vst1q_f32(dst.as_mut_ptr().add(i), a);
            vst1q_f32(dst.as_mut_ptr().add(i + 4), b);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (d, &v) in dst.iter_mut().zip(src) {
        *d = f16_to_f32(v);
    }
}

/// q · k with k stored as f16 (len multiple of 8).
#[inline]
pub fn dot_f16(q: &[f32], k: &[u16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        for i in (0..q.len()).step_by(8) {
            let (k0, k1) = ld_f16x8(k.as_ptr().add(i));
            a0 = vfmaq_f32(a0, vld1q_f32(q.as_ptr().add(i)), k0);
            a1 = vfmaq_f32(a1, vld1q_f32(q.as_ptr().add(i + 4)), k1);
        }
        vaddvq_f32(vaddq_f32(a0, a1))
    }
    #[cfg(not(target_arch = "aarch64"))]
    q.iter().zip(k).map(|(&a, &b)| a * f16_to_f32(b)).sum()
}

/// out += a · v with v stored as f16.
#[inline]
pub fn axpy_f16(out: &mut [f32], a: f32, v: &[u16]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let av = vdupq_n_f32(a);
        for i in (0..out.len()).step_by(8) {
            let (v0, v1) = ld_f16x8(v.as_ptr().add(i));
            let o = out.as_mut_ptr().add(i);
            vst1q_f32(o, vfmaq_f32(vld1q_f32(o), av, v0));
            vst1q_f32(o.add(4), vfmaq_f32(vld1q_f32(o.add(4)), av, v1));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (o, &b) in out.iter_mut().zip(v) {
        *o += a * f16_to_f32(b);
    }
}

/// Recurrent state at a point in the sequence (restorable: multi-turn chat cache).
const STATE_MAGIC: &[u8; 8] = b"RIWSTAT1";

pub struct Snapshot {
    pub conv: Vec<f32>,
    pub ssm: Vec<f32>,
}

/// Everything one sequence keeps between steps: attention K/V and the recurrent (DeltaNet) states.
/// The model holds one live; the server keeps more (one per concurrent request) and swaps them in
/// (`swap_state`, pointer swaps) or hands them to `forward_multi`.
pub struct SeqState {
    kcache: KvBuf,
    vcache: KvBuf,
    conv_state: Vec<f32>,
    ssm: Vec<f32>,
}

impl SeqState {
    /// Placeholder with no buffers (what a context holds while its state is live in the model).
    pub fn empty() -> Self {
        SeqState { kcache: KvBuf::with(0, true), vcache: KvBuf::with(0, true), conv_state: Vec::new(), ssm: Vec::new() }
    }
}

// ---------------------------------------------------------------- TL cache

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum TlMode {
    Off, // PTQ1_0 kernel straight from the GGUF
    I8,  // table lookup, int8 tables (default)
    I16, // table lookup, int16 tables (two lookups per triple, exact int8 activations)
}

pub fn tl_mode() -> TlMode {
    static M: std::sync::OnceLock<TlMode> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("CPURUN_TL").as_deref() {
        Ok("0") | Ok("off") => TlMode::Off,
        Ok("16") => TlMode::I16,
        _ => TlMode::I8,
    })
}

const TL_MAGIC: &[u8; 8] = b"RIWTL001";

/// Repacked ternary weights for the TL kernel, in `<model>.tl` next to the GGUF: built once
/// (parallel, ~1.9 bits/weight), then mmap'd. Key: GGUF size + mtime and the layout version.
/// With the cache, the GGUF's ternary pages are never touched (only embedding rows).
static TL_MAP: std::sync::OnceLock<&'static [u8]> = std::sync::OnceLock::new();

/// Read the whole TL weight file once in the background, so the first request after start does not
/// wait for the disk (the file is 6 GB; from an external SSD that is ~10-40 s of page faults).
pub fn warm_weights() {
    if let Some(b) = TL_MAP.get().copied() {
        std::thread::spawn(move || {
            let t = std::time::Instant::now();
            let mut s = 0u8;
            for i in (0..b.len()).step_by(16384) {
                s = s.wrapping_add(unsafe { std::ptr::read_volatile(&b[i]) });
            }
            std::hint::black_box(s);
            let secs = t.elapsed().as_secs_f64();
            eprintln!("weights warm: {:.1} GB read in {:.1} s ({:.1} GB/s)", b.len() as f64 / 1e9, secs, b.len() as f64 / 1e9 / secs.max(1e-9));
        });
    }
}

fn tl_cache(path: &std::path::Path, g: &Gguf) -> std::io::Result<HashMap<String, &'static [u8]>> {
    use std::io::Write;
    let meta = std::fs::metadata(path)?;
    let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
    let tied = !g.tensors.contains_key("output.weight"); // version 2: the token embedding is also the output matrix
    let mut names: Vec<&String> = g.tensors.iter().filter(|(n, t)| (t.ty == T_PTQ1_0 || t.ty == T_Q1_0) && (tied || n.as_str() != "token_embd.weight")).map(|(n, _)| n).collect();
    names.sort();
    // Q1_0 (1-bit) matrices are repacked to the b1 layout, PTQ1_0 to the ternary TL layout
    let has_q1 = names.iter().any(|n| g.tensors[*n].ty == T_Q1_0);
    let b1_key = if has_q1 { format!(" b1 blk{}", crate::b1::BLOCK_BYTES) } else { String::new() };
    let key = format!("tl v1 rows{} blk{}{} | {}@{}", crate::tl::ROWS, crate::tl::BLOCK_BYTES, b1_key, meta.len(), mtime);
    let cpath = std::path::PathBuf::from(format!("{}.tl", path.display()));
    let open_map = |p: &std::path::Path| -> std::io::Result<Option<HashMap<String, &'static [u8]>>> {
        let f = std::fs::File::open(p)?;
        let map: &'static memmap2::Mmap = Box::leak(Box::new(unsafe { memmap2::Mmap::map(&f)? }));
        let b = &map[..];
        TL_MAP.get_or_init(|| b);
        if b.len() < 16 || &b[..8] != TL_MAGIC {
            return Ok(None);
        }
        let mut o = 8;
        let u = |o: &mut usize| {
            let v = u64::from_le_bytes(b[*o..*o + 8].try_into().unwrap()) as usize;
            *o += 8;
            v
        };
        let kl = u(&mut o);
        if &b[o..o + kl] != key.as_bytes() {
            return Ok(None);
        }
        o += kl;
        let n = u(&mut o);
        let mut m = HashMap::new();
        for _ in 0..n {
            let nl = u(&mut o);
            let name = String::from_utf8_lossy(&b[o..o + nl]).into_owned();
            o += nl;
            let (off, len) = (u(&mut o), u(&mut o));
            if off + len > b.len() {
                return Ok(None);
            }
            m.insert(name, &b[off..off + len]);
        }
        Ok(Some(m))
    };
    if cpath.exists() {
        if let Some(m) = open_map(&cpath)? {
            if names.iter().all(|n| m.contains_key(*n)) {
                eprintln!("tl cache: {}", cpath.display());
                return Ok(m);
            }
        }
    }
    eprintln!("tl cache: building {} (one time, repacking {} matrices)", cpath.display(), names.len());
    let t = std::time::Instant::now();
    // header with offsets first (sizes are known), then the data, 64-byte aligned
    let sizes: Vec<usize> = names.iter().map(|n| {
        let ti = &g.tensors[*n];
        let bb = if ti.ty == T_Q1_0 { crate::b1::BLOCK_BYTES } else { crate::tl::BLOCK_BYTES };
        ti.rows() / crate::tl::ROWS * (ti.cols() / QK) * bb
    }).collect();
    let mut hdr: Vec<u8> = TL_MAGIC.to_vec();
    let w64 = |h: &mut Vec<u8>, v: usize| h.extend((v as u64).to_le_bytes());
    w64(&mut hdr, key.len());
    hdr.extend(key.as_bytes());
    w64(&mut hdr, names.len());
    let hdr_len = hdr.len() + names.iter().map(|n| 8 + n.len() + 16).sum::<usize>();
    let mut off = hdr_len.div_ceil(64) * 64;
    let mut offs = Vec::new();
    for (n, &sz) in names.iter().zip(&sizes) {
        w64(&mut hdr, n.len());
        hdr.extend(n.as_bytes());
        w64(&mut hdr, off);
        w64(&mut hdr, sz);
        offs.push(off);
        off = (off + sz).div_ceil(64) * 64;
    }
    hdr.resize(hdr_len.div_ceil(64) * 64, 0);
    let tmp = std::path::PathBuf::from(format!("{}.tmp", cpath.display()));
    let mut f = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&tmp)?);
    f.write_all(&hdr)?;
    let mut pos = hdr.len();
    for (i, n) in names.iter().enumerate() {
        let (data, ti) = g.data(n)?;
        let packed = if ti.ty == T_Q1_0 {
            crate::b1::repack(data, ti.rows(), ti.cols())
        } else {
            crate::tl::repack(data, ti.rows(), ti.cols())
        };
        debug_assert_eq!(packed.len(), sizes[i]);
        f.write_all(&vec![0u8; offs[i] - pos])?;
        f.write_all(&packed)?;
        pos = offs[i] + packed.len();
    }
    let f = f.into_inner().map_err(|e| e.into_error())?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, &cpath)?;
    eprintln!("tl cache: built in {:.1}s", t.elapsed().as_secs_f64());
    open_map(&cpath)?.ok_or_else(|| ioerr("tl cache unreadable right after writing it".into()))
}

// ---------------------------------------------------------------- model

pub struct Cfg {
    pub dim: usize,
    pub hidden: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize, // full attention
    pub n_rot: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub interval: usize, // every interval-th layer is full attention
    pub conv_k: usize,
    pub dk: usize,   // GDN key head dim (ssm.state_size)
    pub nk: usize,   // GDN key heads (ssm.group_count)
    pub nv: usize,   // GDN value heads (ssm.time_step_rank)
    pub dv: usize,   // ssm.inner_size / nv
    pub vocab: usize,
    pub seq_len: usize,
}

impl Cfg {
    pub fn is_full(&self, l: usize) -> bool {
        (l + 1) % self.interval == 0
    }
    fn conv_ch(&self) -> usize {
        2 * self.nk * self.dk + self.nv * self.dv
    }
}

enum Mixer {
    Full { wq: Mat, wk: Mat, wv: Mat, wo: Mat, q_norm: Vec<f32>, k_norm: Vec<f32>, slot: usize },
    Linear { wqkv: Mat, wz: Mat, wb: Mat, wa: Mat, a: Vec<f32>, dt: Vec<f32>, conv: Vec<f32>, norm: Vec<f32>, wout: Mat, slot: usize },
}

struct Layer {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: Mixer,
    w1: Mat,
    w3: Mat,
    w2: Mat,
}

/// MTP (next-token-prediction) head from a separate GGUF (e.g. Unsloth's Qwen3.8-27B sidecar): one
/// gated-attention decoder block on [enorm(embed(t+1)) ; hnorm(h_t)], then the main model's output
/// head. Weights (Q4_K/Q6_K in the file) are held as Q4 (or Q8); they are not Hadamard-folded.
pub struct Mtp {
    eh: Linear,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    attn_norm: Vec<f32>,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_norm: Vec<f32>,
    w1: Linear,
    w3: Linear,
    w2: Linear,
    head_norm: Vec<f32>,
    kc: ZeroF32,
    vc: ZeroF32,
    /// first position with MTP K/V (a reused prompt prefix has none: the head attends from here)
    from: usize,
    xq: QBuf,
    pub bytes: usize,
    pub fmt: WFmt,
}

#[derive(Default, Debug)]
pub struct SpecStats {
    pub rounds: usize,
    pub drafted: usize,
    /// rounds run with k drafts (index k)
    pub by_k: [usize; 5],
    pub accepted: usize,
    pub produced: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub draft_s: f64,
    pub verify_s: f64,
    pub catchup_s: f64,
}

/// One speculative decoding session (greedy): state between rounds.
pub struct SpecRun {
    n: usize, // last position fed to the main model
    logits: Vec<f32>,
    h_last: Vec<f32>,
    fixed_k: Option<usize>,
    // acceptance of the j-th draft given drafts 1..j-1 were accepted (index j = 1..4): decayed
    // counts. MTP is right in streaks, so deeper drafts are usually accepted more often.
    acc: [f64; 5],
    tries: [f64; 5],
    // measured seconds of a round with k drafts (index k; 0 = not measured yet)
    secs: [f64; 5],
    // round number when k last ran (to re-measure a k that one slow round ruled out)
    last: [usize; 5],
    pub stats: SpecStats,
}

/// Cost of verifying 2..5 tokens at once relative to one (CPURUN_SPEC_COST; Mac M6 defaults) and of
/// one MTP draft step.
fn spec_costs() -> &'static [f64] {
    static V: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        std::env::var("CPURUN_SPEC_COST")
            .ok()
            .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect::<Vec<f64>>())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![1.17, 1.44, 1.86, 2.63])
    })
}
const DRAFT_COST: f64 = 0.09;

impl SpecRun {
    /// The next greedy token (not fed yet) and its position: to continue without speculation.
    pub fn next(&self) -> (usize, usize) {
        (argmax(&self.logits), self.n + 1)
    }

    /// Drafts for the next round: the k (1..=4) with the most expected tokens per second.
    /// Expected tokens come from the per-depth acceptance (a depth not tried yet is assumed as
    /// good as the one above it); time per round is measured per k, or scaled from a measured k
    /// with the cost model (CPURUN_SPEC_COST) when that k has not run yet.
    fn k(&self) -> usize {
        if let Some(k) = self.fixed_k {
            return k;
        }
        let costs = spec_costs();
        let kn = costs.len().min(4);
        let model = |k: usize| costs[k - 1] + DRAFT_COST * k as f64;
        let mut best = (1, 0.0);
        let mut rates = [0.0f64; 5];
        let mut reach = 1.0; // chance all drafts so far are accepted
        let mut tokens = 1.0;
        let mut p_prev = 0.8;
        for k in 1..=kn {
            // a prior worth 2 rounds (the depth above's rate) keeps a few early misses from
            // reading as 0% (a depth that looks hopeless is never tried again)
            let p = (self.acc[k] + 2.0 * p_prev) / (self.tries[k] + 2.0);
            p_prev = p;
            reach *= p;
            tokens += reach;
            let t = if self.secs[k] > 0.0 {
                self.secs[k]
            } else {
                // nearest measured k, scaled by the cost model
                match (1..=kn).filter(|&j| self.secs[j] > 0.0).min_by_key(|&j| (j as i64 - k as i64).abs()) {
                    Some(j) => self.secs[j] * model(k) / model(j),
                    None => model(k),
                }
            };
            let rate = tokens / t;
            rates[k] = rate;
            if rate > best.1 {
                best = (k, rate);
            }
        }
        // Round times are noisy (one slow round can make a k look bad, and a k that is never
        // chosen is never measured again): a neighbour of the best that is within 15% and has not
        // run for 16 rounds gets one more try.
        let now = self.stats.rounds;
        for k in [best.0 + 1, best.0.wrapping_sub(1)] {
            if (1..=kn).contains(&k) && rates[k] >= 0.85 * best.1 && now >= self.last[k] + 16 {
                return k;
            }
        }
        best.0
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0
}

/// Inputs of the recurrent layers kept by a deferred `forward_batch` (per linear-layer slot).
struct Pending {
    #[allow(dead_code)]
    pos0: usize,
    nt: usize,
    mixed: Vec<Vec<f32>>,
    alpha: Vec<Vec<f32>>,
    beta: Vec<Vec<f32>>,
}

pub struct Qwen35 {
    pub cfg: Cfg,
    pub gguf: Gguf,
    rots: Vec<Rot>,
    emb: &'static [u8],
    emb_q1: bool,
    emb_rot: Option<usize>,
    layers: Vec<Layer>,
    out_norm: Vec<f32>,
    out: Mat,
    // state
    kcache: KvBuf, // (full layer slot, seq, kv_dim): f16 or int8
    vcache: KvBuf,
    conv_state: Vec<f32>, // (linear slot, conv_k-1, conv_ch)
    ssm: Vec<f32>,        // (linear slot, nv, dv, dk)
    pub logits: Vec<f32>,
    xq: QBuf,
    x128: XQ,
    tables: Vec<u8>,
    buf: Vec<f32>,
    blogits: Vec<f32>,
    pub hfinal: Vec<f32>,
    pub mtp: Option<Mtp>,
    pending: Option<Pending>,
    /// seconds: (ternary matmuls, float matmuls, everything in forward)
    pub prof: (f64, f64, f64),
    /// seconds in attention (full layers) and in the DeltaNet recurrence
    pub prof_attn: f64,
    pub prof_recur: f64,
}

/// A zeroed f32 buffer in its own anonymous mapping: pages take RAM only once written. (A plain
/// `vec![0.0; n]` can reuse freed heap that malloc must clear: the MTP head's 268 MB K/V at 32k
/// context was all resident right after loading.)
pub struct ZeroF32 {
    map: memmap2::MmapMut,
    n: usize,
}

impl ZeroF32 {
    pub fn new(n: usize) -> std::io::Result<Self> {
        Ok(ZeroF32 { map: memmap2::MmapMut::map_anon((n * 4).max(1))?, n })
    }
}

impl std::ops::Deref for ZeroF32 {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        // SAFETY: page-aligned anonymous mapping of n * 4 bytes, zero-filled (0.0f32)
        unsafe { std::slice::from_raw_parts(self.map.as_ptr() as *const f32, self.n) }
    }
}

impl std::ops::DerefMut for ZeroF32 {
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as above, uniquely borrowed
        unsafe { std::slice::from_raw_parts_mut(self.map.as_mut_ptr() as *mut f32, self.n) }
    }
}

/// Physical footprint of this process in bytes (macOS: dirty + anonymous memory, what Activity
/// Monitor shows as "Memory"; clean file pages such as the mmap'd weights are not in it). 0 elsewhere.
pub fn footprint() -> usize {
    #[cfg(target_os = "macos")]
    // SAFETY: proc_pid_rusage fills the rusage_info_v2 struct we pass
    unsafe {
        let mut ri: libc::rusage_info_v2 = std::mem::zeroed();
        if libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, &mut ri as *mut _ as *mut libc::rusage_info_t) == 0 {
            return ri.ri_phys_footprint as usize;
        }
    }
    0
}

/// Bytes of [p, p+len) that are resident in RAM right now (mincore), page-aligned.
pub fn resident<T>(v: &[T]) -> usize {
    let len = std::mem::size_of_val(v);
    if len == 0 {
        return 0;
    }
    #[cfg(unix)]
    {
        let page = 16384usize.min(unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize).max(4096);
        let start = v.as_ptr() as usize & !(page - 1);
        let end = (v.as_ptr() as usize + len).div_ceil(page) * page;
        let n = (end - start) / page;
        let mut vec = vec![0 as libc::c_char; n];
        // SAFETY: the range covers memory owned by `v` (rounded out to whole pages); mincore only reads page tables
        let r = unsafe { libc::mincore(start as *mut libc::c_void, end - start, vec.as_mut_ptr() as *mut _) };
        if r != 0 {
            return len;
        }
        let pages = vec.iter().filter(|&&c| c & 1 != 0).count();
        (pages * page).min(len)
    }
    #[cfg(not(unix))]
    len
}

/// Current resident memory of this process in bytes (0 if unknown).
pub fn rss_now() -> usize {
    #[cfg(target_os = "macos")]
    // SAFETY: task_info writes at most `count` integers into `info`
    unsafe {
        let mut info: libc::mach_task_basic_info = std::mem::zeroed();
        let mut count = (std::mem::size_of::<libc::mach_task_basic_info>() / std::mem::size_of::<libc::natural_t>()) as libc::mach_msg_type_number_t;
        #[allow(deprecated)]
        let task = libc::mach_task_self();
        if libc::task_info(task, libc::MACH_TASK_BASIC_INFO, &mut info as *mut _ as libc::task_info_t, &mut count) == 0 {
            return info.resident_size as usize;
        }
        0
    }
    #[cfg(not(target_os = "macos"))]
    {
        std::fs::read_to_string("/proc/self/statm")
            .ok()
            .and_then(|s| s.split_whitespace().nth(1).and_then(|v| v.parse::<usize>().ok()))
            .map_or(0, |p| p * 4096)
    }
}

/// A Q4_K/Q6_K tensor as Q8/Q4, converted one piece (~1M values) at a time: a full f32 copy of
/// each matrix would be freed again but stay dirty in malloc's free list (~800 MB for the MTP head).
fn linear_pieces(g: &Gguf, name: &str, fmt: WFmt) -> std::io::Result<Linear> {
    use crate::gguf::{dequant_q4_0, dequant_q4_k, dequant_q6_k, dequant_q8_0, T_Q4_0, T_Q4_K, T_Q6_K, T_Q8_0};
    let (b, t) = g.data(name)?;
    let (bb, nv, deq): (usize, usize, fn(&[u8], &mut [f32])) = match t.ty {
        T_Q4_K => (144, 256, dequant_q4_k),
        T_Q6_K => (210, 256, dequant_q6_k),
        T_Q4_0 => (18, 32, dequant_q4_0),
        T_Q8_0 => (34, 32, dequant_q8_0),
        _ => return Ok(Linear::new(Cow::Owned(g.f32(name)?), fmt)),
    };
    let blocks = (1 << 20) / nv; // ~1M values per piece
    let n = b.len() / bb * nv;
    let mut buf = vec![0f32; blocks * nv];
    let (mut q8, mut q4, mut sc) = (Vec::with_capacity(if fmt == WFmt::Q8 { n } else { 0 }), Vec::with_capacity(if fmt == WFmt::Q4 { n / 2 } else { 0 }), Vec::with_capacity(n / GS));
    for piece in b.chunks(blocks * bb) {
        let m = piece.len() / bb * nv;
        for (blk, o) in piece.chunks_exact(bb).zip(buf.chunks_exact_mut(nv)) {
            deq(blk, o);
        }
        match Linear::new(Cow::Owned(buf[..m].to_vec()), if fmt == WFmt::Q4 { WFmt::Q4 } else { WFmt::Q8 }) {
            Linear::Q8 { q, s } => {
                q8.extend_from_slice(&q);
                sc.extend_from_slice(&s);
            }
            Linear::Q4 { q, s, .. } => {
                q4.extend_from_slice(&q);
                sc.extend_from_slice(&s);
            }
            Linear::F32(_) => unreachable!(),
        }
    }
    Ok(if fmt == WFmt::Q4 { Linear::Q4 { q: q4, s: sc, ol: None } } else { Linear::Q8 { q: q8, s: sc } })
}

fn mat_resident(m: &Mat) -> (usize, usize) {
    // (resident bytes, total bytes)
    match m {
        Mat::Ternary { tl: Some(t), .. } => (resident(t), t.len()),
        Mat::Ternary { data, .. } => (resident(data), data.len()),
        Mat::F32 { w, .. } => (resident(w), w.len() * 4),
    }
}

fn linear_bytes(l: &Linear) -> (usize, usize) {
    match l {
        Linear::F32(w) => (resident(w), w.len() * 4),
        Linear::Q8 { q, s } => (resident(q) + resident(s), q.len() + s.len() * 4),
        Linear::Q4 { q, s, .. } => (resident(q) + resident(s), q.len() + s.len() * 4),
    }
}

fn ioerr(m: String) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, m)
}

impl Qwen35 {
    pub fn open(path: &std::path::Path, max_seq: usize) -> std::io::Result<Self> {
        let g = Gguf::open(path)?;
        let arch = g.kv.get("general.architecture").and_then(|v| v.as_s()).unwrap_or("");
        if arch != "qwen35" {
            return Err(ioerr(format!("architecture {arch:?}: only qwen35 is supported here")));
        }
        let a = |k: &str| g.u(&format!("qwen35.{k}"));
        let dim = a("embedding_length")?;
        let n_heads = a("attention.head_count")?;
        let nv = a("ssm.time_step_rank")?;
        let (_, emb_info) = g.data("token_embd.weight")?;
        let cfg = Cfg {
            dim,
            hidden: a("feed_forward_length")?,
            // a file with the MTP head built in has it as one more block (nextn_predict_layers)
            n_layers: a("block_count")? - g.u("qwen35.nextn_predict_layers").unwrap_or(0),
            n_heads,
            n_kv_heads: a("attention.head_count_kv")?,
            head_dim: a("attention.key_length")?,
            n_rot: a("rope.dimension_count")?,
            rope_theta: g.f("qwen35.rope.freq_base")? as f32,
            eps: g.f("qwen35.attention.layer_norm_rms_epsilon")? as f32,
            interval: a("full_attention_interval")?,
            conv_k: a("ssm.conv_kernel")?,
            dk: a("ssm.state_size")?,
            nk: a("ssm.group_count")?,
            nv,
            dv: a("ssm.inner_size")? / nv,
            vocab: emb_info.rows(),
            seq_len: a("context_length")?.min(max_seq),
        };

        // Hadamard folding
        let hk = |k: &str| g.kv.get(&format!("prism.hadamard.{k}"));
        let block = hk("block_size").and_then(|v| v.as_u()).unwrap_or(0) as usize;
        let mut sign_by_width: HashMap<usize, Vec<f32>> = HashMap::new();
        let mut folded: std::collections::HashSet<String> = std::collections::HashSet::new();
        // version 1: separate output.weight. Version 2 (Bonsai 2 2B/4B): no output.weight, the output is the
        // token embedding read as a folded weight (tied_output), the embedding lookup keeps the inverse transform
        let version = hk("version").and_then(|v| v.as_u());
        let tied = matches!(hk("tied_output"), Some(crate::gguf::Val::B(true)));
        if block > 0 {
            if hk("transform").and_then(|v| v.as_s()) != Some("normalized-sylvester-walsh-hadamard")
                || hk("axis").and_then(|v| v.as_s()) != Some("input-last-dimension")
                || !matches!((version, tied), (Some(1), false) | (Some(2), true))
            {
                return Err(ioerr("unsupported prism.hadamard settings".into()));
            }
            let widths: Vec<usize> = hk("sign_widths").and_then(|v| v.as_arr()).unwrap_or(&[]).iter().filter_map(|v| v.as_u()).map(|v| v as usize).collect();
            let vals: Vec<f32> = hk("sign_values").and_then(|v| v.as_arr()).unwrap_or(&[]).iter().map(|v| match v {
                crate::gguf::Val::I(i) => *i as f32,
                crate::gguf::Val::U(u) => *u as f32,
                _ => 0.0,
            }).collect();
            let mut off = 0;
            for w in widths {
                sign_by_width.insert(w, vals[off..off + w].to_vec());
                off += w;
            }
            if off != vals.len() {
                return Err(ioerr("prism.hadamard sign_values length mismatch".into()));
            }
            for v in hk("weight_names").and_then(|v| v.as_arr()).unwrap_or(&[]) {
                if let Some(s) = v.as_s() {
                    folded.insert(s.to_string());
                }
            }
        }
        let grouped = hk("gdn_v_grouped").map(|v| matches!(v, crate::gguf::Val::B(true))).unwrap_or(false);
        let mut rots: Vec<Rot> = Vec::new();
        let mut rot_ix: HashMap<(usize, bool), usize> = HashMap::new();
        let mut rot_for = |width: usize, perm: bool| -> std::io::Result<usize> {
            if let Some(&i) = rot_ix.get(&(width, perm)) {
                return Ok(i);
            }
            let signs = sign_by_width.get(&width).cloned().ok_or_else(|| ioerr(format!("no Hadamard signs for width {width}")))?;
            let perm = if perm { Some((width / nv, cfg_nk(&g)?, nv / cfg_nk(&g)?)) } else { None };
            rots.push(Rot { signs, block, perm });
            rot_ix.insert((width, perm.is_some()), rots.len() - 1);
            Ok(rots.len() - 1)
        };
        fn cfg_nk(g: &Gguf) -> std::io::Result<usize> {
            g.u("qwen35.ssm.group_count")
        }

        // TL kernel: repacked weights from <file>.tl (built once), unless CPURUN_TL=0
        let tl_mode = tl_mode();
        let tl_map: HashMap<String, &'static [u8]> = if tl_mode != TlMode::Off { tl_cache(path, &g)? } else { HashMap::new() };
        let mut mat = |name: &str| -> std::io::Result<Mat> {
            let (data, t) = g.data(name)?;
            let (rows, cols) = (t.rows(), t.cols());
            match t.ty {
                T_PTQ1_0 => {
                    let rot = if folded.contains(name) {
                        Some(rot_for(cols, grouped && name.contains(".ssm_out."))?)
                    } else {
                        None
                    };
                    Ok(Mat::Ternary { data, rows, cols, rot, tl: tl_map.get(name).copied(), bin: false })
                }
                // binary weights live only in the TL cache (b1 layout, 1.125 bits each): no raw fallback path
                T_Q1_0 => match tl_map.get(name).copied() {
                    Some(tl) => Ok(Mat::Ternary { data: &[], rows, cols, rot: None, tl: Some(tl), bin: true }),
                    None => Err(ioerr(format!("{name}: Q1_0 weights need the TL kernel (unset CPURUN_TL=0)"))),
                },
                T_F32 | T_BF16 => Ok(Mat::F32 { w: g.f32(name)?, rows, cols }),
                ty => Err(ioerr(format!("{name}: type {ty} not supported as a matrix"))),
            }
        };

        let (mut n_full, mut n_lin) = (0, 0);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            let mixer = if cfg.is_full(l) {
                n_full += 1;
                Mixer::Full {
                    wq: mat(&p("attn_q.weight"))?,
                    wk: mat(&p("attn_k.weight"))?,
                    wv: mat(&p("attn_v.weight"))?,
                    wo: mat(&p("attn_output.weight"))?,
                    q_norm: g.f32(&p("attn_q_norm.weight"))?,
                    k_norm: g.f32(&p("attn_k_norm.weight"))?,
                    slot: n_full - 1,
                }
            } else {
                n_lin += 1;
                Mixer::Linear {
                    wqkv: mat(&p("attn_qkv.weight"))?,
                    wz: mat(&p("attn_gate.weight"))?,
                    wb: mat(&p("ssm_beta.weight"))?,
                    wa: mat(&p("ssm_alpha.weight"))?,
                    a: g.f32(&p("ssm_a"))?,
                    dt: g.f32(&p("ssm_dt.bias"))?,
                    conv: g.f32(&p("ssm_conv1d.weight"))?,
                    norm: g.f32(&p("ssm_norm.weight"))?,
                    wout: mat(&p("ssm_out.weight"))?,
                    slot: n_lin - 1,
                }
            };
            layers.push(Layer {
                attn_norm: g.f32(&p("attn_norm.weight"))?,
                post_norm: g.f32(&p("post_attention_norm.weight"))?,
                mixer,
                w1: mat(&p("ffn_gate.weight"))?,
                w3: mat(&p("ffn_up.weight"))?,
                w2: mat(&p("ffn_down.weight"))?,
            });
        }
        let out = if tied { None } else { Some(mat("output.weight")?) };
        let out_norm = g.f32("output_norm.weight")?;
        let (emb, et) = g.data("token_embd.weight")?;
        let emb_q1 = et.ty == T_Q1_0;
        if et.ty != T_PTQ1_0 && et.ty != T_Q1_0 {
            return Err(ioerr("token_embd.weight: only PTQ1_0 or Q1_0 supported".into()));
        }
        let inv: Vec<String> = hk("inverse_weight_names").and_then(|v| v.as_arr()).unwrap_or(&[]).iter().filter_map(|v| v.as_s().map(str::to_string)).collect();
        if !inv.iter().any(|s| s == "token_embd.weight") && block > 0 {
            return Err(ioerr("expected token_embd.weight in prism.hadamard.inverse_weight_names".into()));
        }
        drop(mat);
        let emb_rot = if block > 0 { Some(rot_for(cfg.dim, false)?) } else { None };
        let out = match out {
            Some(m) => m,
            None => Mat::Ternary { data: emb, rows: et.rows(), cols: et.cols(), rot: emb_rot, tl: tl_map.get("token_embd.weight").copied(), bin: emb_q1 },
        };

        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let max_in = cfg.dim.max(cfg.hidden).max(cfg.nv * cfg.dv).max(cfg.n_heads * cfg.head_dim);
        let s = Qwen35 {
            kcache: KvBuf::new(n_full * cfg.seq_len * kv_dim),
            vcache: KvBuf::new(n_full * cfg.seq_len * kv_dim),
            conv_state: vec![0.0; n_lin * (cfg.conv_k - 1) * cfg.conv_ch()],
            ssm: vec![0.0; n_lin * cfg.nv * cfg.dv * cfg.dk],
            logits: vec![0.0; cfg.vocab],
            xq: QBuf::new(max_in, Act::I8),
            x128: XQ::new(max_in),
            tables: Vec::new(),
            buf: Vec::with_capacity(max_in),
            prof: (0.0, 0.0, 0.0),
            prof_attn: 0.0,
            prof_recur: 0.0,
            blogits: Vec::new(),
            hfinal: Vec::new(),
            mtp: None,
            pending: None,
            cfg,
            gguf: g,
            rots,
            emb,
            emb_q1,
            emb_rot,
            layers,
            out_norm,
            out,
        };
        Ok(s)
    }

    /// Weight bytes (what decode has to read per token, roughly).
    pub fn weight_bytes(&self) -> usize {
        self.gguf.tensors.values().map(|t| t.bytes).sum()
    }

    /// Forget the sequence (recurrent states must restart from zero at position 0).
    pub fn reset(&mut self) {
        self.conv_state.fill(0.0);
        self.ssm.fill(0.0);
    }

    /// out = W x. Ternary weights take the rotated, int8-quantized input.
    fn matmul(&mut self, w: &Mat, x: &[f32], out: &mut [f32]) {
        let t = std::time::Instant::now();
        self.matmul_inner(w, x, out);
        let e = t.elapsed().as_secs_f64();
        if matches!(w, Mat::Ternary { .. }) { self.prof.0 += e } else { self.prof.1 += e }
    }

    fn matmul_inner(&mut self, w: &Mat, x: &[f32], out: &mut [f32]) {
        match w {
            Mat::F32 { w, cols, rows } => {
                if rows * cols < (1 << 20) {
                    // small (GDN alpha/beta: 48 rows): a fork-join costs more than the work
                    out.iter_mut().enumerate().for_each(|(i, o)| *o = dot(&w[i * cols..(i + 1) * cols], x));
                } else {
                    out.par_iter_mut().enumerate().with_min_len(8).for_each(|(i, o)| *o = dot(&w[i * cols..(i + 1) * cols], x));
                }
            }
            Mat::Ternary { data, rows, cols, rot, tl, bin } => {
                let (rows, cols) = (*rows, *cols);
                let xin: &[f32] = match rot {
                    Some(r) => {
                        let mut b = std::mem::take(&mut self.buf);
                        self.rots[*r].apply(x, &mut b);
                        self.buf = b;
                        &self.buf
                    }
                    None => x,
                };
                if let (true, Some(packed)) = (*bin, tl) {
                    let nb = cols / QK;
                    let tsize = nb * crate::b1::TBLOCK;
                    let mut tables = std::mem::take(&mut self.tables);
                    tables.resize(2 * tsize, 0);
                    let mut xs = vec![0f32; 2 * nb];
                    if crate::b1::split() {
                        crate::b1::prep_split(xin, &mut tables, &mut xs);
                        let mut o2 = vec![0f32; 2 * rows];
                        crate::b1::matmul_tok(&[(packed, rows)], cols, &tables, tsize, &xs, 2, &mut [&mut o2[..]]);
                        for r in 0..rows {
                            out[r] = o2[r] + o2[rows + r];
                        }
                    } else {
                        crate::b1::prep(xin, &mut self.x128, &mut tables, &mut xs);
                        crate::b1::matmul_tok(&[(packed, rows)], cols, &tables, tsize, &xs, 1, &mut [out]);
                    }
                    self.tables = tables;
                    return;
                }
                if let Some(packed) = tl {
                    let mut tables = std::mem::take(&mut self.tables);
                    if tl_mode() == TlMode::I16 {
                        self.x128.quantize(xin);
                        crate::tl::build_tables(&self.x128, cols, &mut tables);
                        crate::tl::matmul(packed, rows, cols, &tables, &self.x128, out);
                    } else {
                        self.x128.quantize_to(xin, crate::tl::X8_MAX);
                        crate::tl::build_tables8(&self.x128, cols, &mut tables);
                        crate::tl::matmul8(packed, rows, cols, &tables, &self.x128, out);
                    }
                    self.tables = tables;
                    return;
                }
                let rb = cols / QK * BLK;
                static V3: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if !*V3.get_or_init(|| std::env::var("CPURUN_PTQ_V3").is_ok_and(|v| v == "1")) {
                    // kernel v2 (per-32 activation scales): default — v3 measured no faster (see README)
                    self.xq.quantize(xin);
                    let (xq, xs, x8) = (&self.xq.q[..cols], &self.xq.s[..cols / GS], &self.xq.x8[..cols / GS]);
                    out[..rows].par_iter_mut().enumerate().with_min_len(16).for_each(|(i, o)| {
                        *o = row_ptq1(&data[i * rb..(i + 1) * rb], xq, xs, x8);
                    });
                    return;
                }
                let xb = &mut self.x128;
                xb.quantize(xin);
                let xb = &self.x128;
                // x128 holds max_in values; quantize() only touched the first `cols`
                out[..rows].par_iter_mut().enumerate().with_min_len(16).for_each(|(i, o)| {
                    *o = row_ptq1_128(&data[i * rb..(i + 1) * rb], xb);
                });
            }
        }
    }

    /// A fresh sequence state the size of the live one (buffers take RAM only as they fill).
    pub fn new_state(&self) -> SeqState {
        SeqState {
            kcache: KvBuf::with(self.kcache.len(), self.kcache.is_q8()),
            vcache: KvBuf::with(self.vcache.len(), self.vcache.is_q8()),
            conv_state: vec![0.0; self.conv_state.len()],
            ssm: vec![0.0; self.ssm.len()],
        }
    }

    /// Exchange the live sequence state with `s`.
    pub fn swap_state(&mut self, s: &mut SeqState) {
        std::mem::swap(&mut self.kcache, &mut s.kcache);
        std::mem::swap(&mut self.vcache, &mut s.vcache);
        std::mem::swap(&mut self.conv_state, &mut s.conv_state);
        std::mem::swap(&mut self.ssm, &mut s.ssm);
    }

    /// One step for several sequences at once: token t at position pos[t] of the sequence whose
    /// state is states[t]. The weights are read once for all of them; attention and the recurrence
    /// use each token's own state. Logits of every token: `batch_logits()` (nt x vocab).
    pub fn forward_multi(&mut self, tokens: &[usize], pos: &[usize], states: &mut [&mut SeqState]) {
        assert!(tokens.len() == pos.len() && pos.len() == states.len() && !tokens.is_empty());
        self.forward_inner(tokens, 0, false, true, Some((pos, states)));
    }

    pub fn forward(&mut self, token: usize, pos: usize) -> &mut [f32] {
        self.forward_batch(&[token], pos, false, false);
        let v = self.cfg.vocab;
        self.logits.resize(v, 0.0);
        let (l, b) = (&mut self.logits, &self.blogits);
        l.copy_from_slice(&b[..v]);
        &mut self.logits
    }

    /// Load the MTP block (blk.<n_layers>.*) from `path`.
    /// Where the RAM goes, measured, in MB: resident pages of each buffer (mincore), the process
    /// footprint (anonymous + dirty) and RSS. File pages (weights) are counted as in the page cache,
    /// which another process mapping the same file also fills.
    pub fn mem_report(&self) -> String {
        let mb = |b: usize| b as f64 / 1e6;
        let (mut wr, mut wt) = (0, 0);
        let mut add = |m: &Mat| {
            let (r, t) = mat_resident(m);
            wr += r;
            wt += t;
        };
        for l in &self.layers {
            match &l.mixer {
                Mixer::Full { wq, wk, wv, wo, .. } => [wq, wk, wv, wo].into_iter().for_each(&mut add),
                Mixer::Linear { wqkv, wz, wb, wa, wout, .. } => [wqkv, wz, wb, wa, wout].into_iter().for_each(&mut add),
            }
            [&l.w1, &l.w3, &l.w2].into_iter().for_each(&mut add);
        }
        add(&self.out);
        let emb = resident(self.emb);
        let kv = resident(&self.kcache.f16) + resident(&self.kcache.q) + resident(&self.kcache.s)
            + resident(&self.vcache.f16) + resident(&self.vcache.q) + resident(&self.vcache.s);
        let rec = resident(&self.conv_state) + resident(&self.ssm);
        let mut scratch = resident(&self.logits) + resident(&self.tables) + resident(&self.buf) + resident(&self.blogits) + resident(&self.hfinal);
        if let Some(p) = &self.pending {
            for v in p.mixed.iter().chain(&p.alpha).chain(&p.beta) {
                scratch += resident(v);
            }
        }
        let (mut mw, mut mkv) = (0, 0);
        if let Some(m) = &self.mtp {
            for l in [&m.eh, &m.wq, &m.wk, &m.wv, &m.wo, &m.w1, &m.w3, &m.w2] {
                mw += linear_bytes(l).0;
            }
            mkv = resident(&m.kc[..]) + resident(&m.vc[..]);
        }
        // file-backed (clean, shared with the page cache): weights + embedding; anonymous: the rest,
        // which is what `footprint` counts, so "other" = footprint - the anonymous parts we know.
        let (total, fp) = (rss_now(), footprint());
        let anon = kv + rec + scratch + mw + mkv;
        format!(
            "RAM: RSS {:.0} MB | file: weights {:.0}/{:.0} + embed {:.0} (in page cache) | anonymous {:.0} = K/V {:.0} + recurrent {:.0} + MTP {:.0} + MTP kv {:.0} + scratch {:.0} + other {:.0}",
            mb(total), mb(wr), mb(wt), mb(emb), mb(fp), mb(kv), mb(rec), mb(mw), mb(mkv), mb(scratch), mb(fp.saturating_sub(anon))
        )
    }

    pub fn load_mtp(&mut self, path: &std::path::Path) -> std::io::Result<()> {
        let g = Gguf::open(path)?;
        let l = self.cfg.n_layers;
        let nn = g.u("qwen35.nextn_predict_layers").unwrap_or(0);
        if nn != 1 || g.u("qwen35.block_count")? != l + 1 || g.u("qwen35.embedding_length")? != self.cfg.dim {
            return Err(ioerr(format!("{}: not an MTP head for this model", path.display())));
        }
        let p = |s: &str| format!("blk.{l}.{s}");
        // 4-bit head by default (265 MB instead of 478; on the Mac drafts were accepted as often as
        // with int8); CPURUN_MTP_Q=q8 for int8. Drafts may differ, output never does: every draft is
        // checked by the main model.
        let fmt = if std::env::var("CPURUN_MTP_Q").is_ok_and(|v| v == "q8") { WFmt::Q8 } else { WFmt::Q4 };
        let mut bytes = 0;
        let mut lin = |name: &str| -> std::io::Result<Linear> {
            let l = linear_pieces(&g, &p(name), fmt)?;
            bytes += match &l {
                Linear::Q8 { q, s } => q.len() + s.len() * 4,
                Linear::Q4 { q, s, .. } => q.len() + s.len() * 4,
                Linear::F32(w) => w.len() * 4,
            };
            Ok(l)
        };
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let seq = self.cfg.seq_len;
        let m = Mtp {
            eh: lin("nextn.eh_proj.weight")?,
            wq: lin("attn_q.weight")?,
            wk: lin("attn_k.weight")?,
            wv: lin("attn_v.weight")?,
            wo: lin("attn_output.weight")?,
            w1: lin("ffn_gate.weight")?,
            w3: lin("ffn_up.weight")?,
            w2: lin("ffn_down.weight")?,
            enorm: g.f32(&p("nextn.enorm.weight"))?,
            hnorm: g.f32(&p("nextn.hnorm.weight"))?,
            attn_norm: g.f32(&p("attn_norm.weight"))?,
            q_norm: g.f32(&p("attn_q_norm.weight"))?,
            k_norm: g.f32(&p("attn_k_norm.weight"))?,
            post_norm: g.f32(&p("post_attention_norm.weight"))?,
            head_norm: g.f32(&p("nextn.shared_head_norm.weight"))?,
            kc: ZeroF32::new(seq * kv_dim)?,
            vc: ZeroF32::new(seq * kv_dim)?,
            from: 0,
            xq: QBuf::new(2 * self.cfg.dim.max(self.cfg.hidden), Act::I8),
            bytes: 0,
            fmt,
        };
        let mut m = m;
        m.bytes = bytes; // weights + one f32 scale per 32
        self.mtp = Some(m);
        // the f32 copies made while converting were freed, but macOS malloc keeps such memory
        // (~800 MB here) until asked to give it back
        #[cfg(target_os = "macos")]
        {
            extern "C" {
                fn malloc_zone_pressure_relief(zone: *mut libc::c_void, goal: usize) -> usize;
            }
            // SAFETY: zone = null means all zones; goal 0 = release as much as possible
            unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) };
        }
        // the head is converted to int8/int4 copies: give the pages of its tensors back (they counted
        // as RSS). Only those ranges: the head may live in the main model's file.
        #[cfg(unix)]
        {
            let base = g.map.as_ptr() as usize;
            let page = 16384;
            let prefix = format!("blk.{l}.");
            for name in g.tensors.keys().filter(|n| n.starts_with(&prefix)) {
                if let Ok((b, _)) = g.data(name) {
                    let start = (b.as_ptr() as usize - base) / page * page;
                    let end = (b.as_ptr() as usize - base + b.len()).div_ceil(page) * page;
                    let end = end.min(g.map.len());
                    // SAFETY: read-only file mapping; these bytes are not read again
                    unsafe {
                        let _ = g.map.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, start, end - start);
                    }
                }
            }
        }
        Ok(())
    }

    /// One MTP step at position `pos` from the main model's normed hidden state `h` (of position pos)
    /// and the token at pos+1. Writes the MTP K/V of `pos`. With `kv_only` stops there (catch-up);
    /// otherwise returns (logits for pos+2, the step's normed output state for chaining).
    pub fn mtp_step(&mut self, h: &[f32], token: usize, pos: usize, kv_only: bool) -> Option<(Vec<f32>, Vec<f32>)> {
        let mut m = self.mtp.take().expect("no MTP head loaded");
        let c = &self.cfg;
        let (dim, hid, eps, nh, nkv, hd) = (c.dim, c.hidden, c.eps, c.n_heads, c.n_kv_heads, c.head_dim);
        let kv_dim = nkv * hd;
        let mut e = vec![0f32; dim];
        self.embed(token, &mut e);
        let mut cat = vec![0f32; 2 * dim];
        rmsnorm(&mut cat[..dim], &e, &m.enorm, eps);
        rmsnorm(&mut cat[dim..], h, &m.hnorm, eps);
        let mm = |m: &mut Mtp, w: &Linear, x: &[f32], out: &mut [f32]| {
            m.xq.quantize(x);
            w.matmul(out, x, &m.xq, 0, x.len(), "mtp");
        };
        let mut x = vec![0f32; dim];
        let eh = std::mem::replace(&mut m.eh, Linear::F32(Cow::Owned(Vec::new())));
        mm(&mut m, &eh, &cat, &mut x);
        m.eh = eh;
        let mut a = vec![0f32; dim];
        rmsnorm(&mut a, &x, &m.attn_norm, eps);
        let mut k = vec![0f32; kv_dim];
        let mut v = vec![0f32; kv_dim];
        m.xq.quantize(&a);
        m.wk.matmul(&mut k, &a, &m.xq, 0, dim, "mtp");
        m.wv.matmul(&mut v, &a, &m.xq, 0, dim, "mtp");
        let (n_rot, theta) = (c.n_rot, c.rope_theta);
        let half = n_rot / 2;
        let rope = |hv: &mut [f32]| {
            for i in 0..half {
                let f = theta.powf(-2.0 * i as f32 / n_rot as f32);
                let (sn, cs) = (pos as f32 * f).sin_cos();
                let (p0, p1) = (hv[i], hv[i + half]);
                hv[i] = p0 * cs - p1 * sn;
                hv[i + half] = p0 * sn + p1 * cs;
            }
        };
        let mut tmp = vec![0f32; hd];
        for hv in k.chunks_exact_mut(hd) {
            tmp.copy_from_slice(hv);
            rmsnorm(hv, &tmp, &m.k_norm, eps);
            rope(hv);
        }
        m.kc[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
        m.vc[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);
        if kv_only {
            self.mtp = Some(m);
            return None;
        }
        let mut qg = vec![0f32; nh * 2 * hd];
        m.wq.matmul(&mut qg, &a, &m.xq, 0, dim, "mtp");
        let mut q = vec![0f32; nh * hd];
        let mut gate = vec![0f32; nh * hd];
        for hh in 0..nh {
            q[hh * hd..(hh + 1) * hd].copy_from_slice(&qg[hh * 2 * hd..hh * 2 * hd + hd]);
            gate[hh * hd..(hh + 1) * hd].copy_from_slice(&qg[hh * 2 * hd + hd..(hh + 1) * 2 * hd]);
        }
        for hv in q.chunks_exact_mut(hd) {
            tmp.copy_from_slice(hv);
            rmsnorm(hv, &tmp, &m.q_norm, eps);
            rope(hv);
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let mut att = vec![0f32; nh * hd];
        {
            let (kc, vc, from) = (&m.kc, &m.vc, m.from);
            att.par_chunks_mut(hd).enumerate().for_each(|(hh, out)| {
                let qh = &q[hh * hd..(hh + 1) * hd];
                let kvh = (hh / group) * hd;
                let from = from.min(pos);
                let mut sc: Vec<f32> = (from..=pos).map(|p| dot(qh, &kc[p * kv_dim + kvh..p * kv_dim + kvh + hd]) * scale).collect();
                softmax(&mut sc);
                out.fill(0.0);
                for (p, &w) in (from..=pos).zip(sc.iter()) {
                    for (ov, &vv) in out.iter_mut().zip(&vc[p * kv_dim + kvh..p * kv_dim + kvh + hd]) {
                        *ov += w * vv;
                    }
                }
            });
        }
        for (av, &gv) in att.iter_mut().zip(&gate) {
            *av *= 1.0 / (1.0 + (-gv).exp());
        }
        let mut o = vec![0f32; dim];
        let wo = std::mem::replace(&mut m.wo, Linear::F32(Cow::Owned(Vec::new())));
        mm(&mut m, &wo, &att, &mut o);
        m.wo = wo;
        for (xv, ov) in x.iter_mut().zip(&o) {
            *xv += ov;
        }
        rmsnorm(&mut a, &x, &m.post_norm, eps);
        let mut g = vec![0f32; hid];
        let mut u = vec![0f32; hid];
        m.xq.quantize(&a);
        m.w1.matmul(&mut g, &a, &m.xq, 0, dim, "mtp");
        m.w3.matmul(&mut u, &a, &m.xq, 0, dim, "mtp");
        for (gv, &uv) in g.iter_mut().zip(&u) {
            *gv = *gv / (1.0 + (-*gv).exp()) * uv;
        }
        let w2 = std::mem::replace(&mut m.w2, Linear::F32(Cow::Owned(Vec::new())));
        mm(&mut m, &w2, &g, &mut o);
        m.w2 = w2;
        for (xv, ov) in x.iter_mut().zip(&o) {
            *xv += ov;
        }
        let mut hn = vec![0f32; dim];
        rmsnorm(&mut hn, &x, &m.head_norm, eps);
        self.mtp = Some(m);
        let out = std::mem::replace(&mut self.out, Mat::F32 { w: Vec::new(), rows: 0, cols: 0 });
        let mut lg = vec![0f32; self.cfg.vocab];
        self.matmul_batch(&[&out], &hn, 1, &mut [&mut lg[..]]);
        self.out = out;
        Some((lg, hn))
    }

    /// Prompt prefill for speculative decoding: reads `tokens` at positions pos0.., then feeds the
    /// MTP head the hidden states of (at most) the last `window` positions. Returns the session.
    /// `k`: drafts per round, or None = adaptive.
    pub fn spec_start(&mut self, tokens: &[usize], pos0: usize, k: Option<usize>, window: usize) -> SpecRun {
        let dim = self.cfg.dim;
        let v = self.cfg.vocab;
        let t0 = std::time::Instant::now();
        let np = tokens.len();
        let keep = np.min(window.max(1));
        let mut hs = Vec::with_capacity(keep * dim);
        let mut p = pos0;
        let mut done = 0;
        for ch in tokens.chunks(prefill_chunk()) {
            self.forward_batch(ch, p, false, false);
            // keep the hidden states of the last `keep` prompt tokens
            for (j, h) in self.hfinal[..ch.len() * dim].chunks_exact(dim).enumerate() {
                if done + j >= np - keep {
                    hs.extend_from_slice(h);
                }
            }
            p += ch.len();
            done += ch.len();
        }
        let logits = self.blogits[..v].to_vec();
        let h_last = hs[(keep - 1) * dim..keep * dim].to_vec();
        // MTP K/V for the kept positions: the head at position i sees hidden(i) and token(i+1)
        let first = pos0 + np - keep;
        if let Some(m) = self.mtp.as_mut() {
            m.from = first;
        }
        for i in 0..keep - 1 {
            self.mtp_step(&hs[i * dim..(i + 1) * dim], tokens[np - keep + i + 1], first + i, true);
        }
        let mut stats = SpecStats::default();
        stats.prefill_s = t0.elapsed().as_secs_f64();
        SpecRun { n: pos0 + np - 1, logits, h_last, fixed_k: k, acc: [0.0; 5], tries: [0.0; 5], secs: [0.0; 5], last: [0; 5], stats }
    }

    /// One round: draft k tokens with the MTP head, verify them with the main model in one batch,
    /// keep the agreeing prefix. Returns the new tokens (1..=k+1); they are already fed to the
    /// model. Exactly the plain greedy output.
    pub fn spec_round(&mut self, r: &mut SpecRun) -> Vec<usize> {
        self.spec_round_max(r, usize::MAX)
    }

    /// spec_round with at most `kmax` drafts (so a round can stop exactly at a given token count).
    pub fn spec_round_max(&mut self, r: &mut SpecRun, kmax: usize) -> Vec<usize> {
        let dim = self.cfg.dim;
        let v = self.cfg.vocab;
        let k = r.k().min(kmax).min(self.cfg.seq_len.saturating_sub(r.n + 2));
        let t_round = std::time::Instant::now();
        let a = argmax(&r.logits);
        let td = std::time::Instant::now();
        let mut drafts = Vec::with_capacity(k);
        let mut hd = r.h_last.clone();
        let mut tok = a;
        for j in 0..k {
            let (lg, hn) = self.mtp_step(&hd, tok, r.n + j, false).unwrap();
            tok = argmax(&lg);
            drafts.push(tok);
            hd = hn;
        }
        r.stats.draft_s += td.elapsed().as_secs_f64();
        let tv = std::time::Instant::now();
        let mut seq = vec![a];
        seq.extend_from_slice(&drafts);
        self.forward_batch(&seq, r.n + 1, true, true);
        let mut m = 0;
        while m < k && argmax(&self.blogits[m * v..(m + 1) * v]) == drafts[m] {
            m += 1;
        }
        self.commit(m + 1);
        r.stats.verify_s += tv.elapsed().as_secs_f64();
        r.stats.rounds += 1;
        r.stats.drafted += k;
        r.stats.by_k[k.min(4)] += 1;
        r.stats.accepted += m;
        // acceptance estimate (decays so the choice of k follows the text)
        for j in 1..=k.min(4) {
            if j > m + 1 {
                break; // never verified
            }
            r.acc[j] = 0.9 * r.acc[j] + if j <= m { 1.0 } else { 0.0 };
            r.tries[j] = 0.9 * r.tries[j] + 1.0;
        }
        r.logits = self.blogits[m * v..(m + 1) * v].to_vec();
        let hf = self.hfinal[..(m + 1) * dim].to_vec();
        r.h_last = hf[m * dim..(m + 1) * dim].to_vec();
        let tc = std::time::Instant::now();
        for j in 0..m {
            self.mtp_step(&hf[j * dim..(j + 1) * dim], drafts[j], r.n + 1 + j, true);
        }
        r.stats.catchup_s += tc.elapsed().as_secs_f64();
        r.n += m + 1;
        let mut out = vec![a];
        out.extend_from_slice(&drafts[..m]);
        r.stats.produced += out.len();
        if (1..=4).contains(&k) {
            let dt = t_round.elapsed().as_secs_f64();
            r.secs[k] = if r.secs[k] == 0.0 { dt } else { 0.8 * r.secs[k] + 0.2 * dt };
            r.last[k] = r.stats.rounds;
        }
        out
    }

    /// Greedy generation with MTP speculative decoding. Output is exactly the plain greedy output.
    /// `emit` gets each new token; returning false stops. `k`: fixed drafts per round, or None =
    /// adaptive.
    pub fn generate_spec(&mut self, prompt: &[usize], n_new: usize, k: Option<usize>, mut emit: impl FnMut(usize) -> bool) -> SpecStats {
        let mut r = self.spec_start(prompt, 0, k, usize::MAX);
        let t1 = std::time::Instant::now();
        let mut produced = 0;
        'outer: while produced < n_new && r.n + 6 < self.cfg.seq_len {
            for t in self.spec_round(&mut r) {
                produced += 1;
                if !emit(t) || produced >= n_new {
                    break 'outer;
                }
            }
        }
        r.stats.decode_s = t1.elapsed().as_secs_f64();
        r.stats.produced = produced;
        r.stats
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Copy of the recurrent (DeltaNet) states: together with the K/V rows below a position, all the
    /// model needs to continue from that position later.
    pub fn snapshot(&self) -> Snapshot {
        Snapshot { conv: self.conv_state.clone(), ssm: self.ssm.clone() }
    }
    pub fn restore(&mut self, s: &Snapshot) {
        self.conv_state.copy_from_slice(&s.conv);
        self.ssm.copy_from_slice(&s.ssm);
    }

    /// Save the state after `tokens` to a file: the given recurrent snapshot (taken right after
    /// `tokens`) plus the attention K/V rows 0..tokens.len() of the live cache, which must still
    /// hold these tokens. A later prompt that starts with `tokens` continues from here
    /// (load_state) instead of reading them again.
    pub fn save_state(&self, path: &std::path::Path, tokens: &[usize], snap: Option<&Snapshot>) -> std::io::Result<()> {
        match snap {
            Some(s) => self.save_state_from(path, tokens, &s.conv, &s.ssm),
            None => self.save_state_from(path, tokens, &self.conv_state, &self.ssm),
        }
    }

    fn save_state_from(&self, path: &std::path::Path, tokens: &[usize], conv: &[f32], ssm: &[f32]) -> std::io::Result<()> {
        use std::io::Write;
        let n = tokens.len();
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let (seq, nfull) = (self.cfg.seq_len, self.cfg.n_layers / self.cfg.interval);
        let tmp = path.with_extension("tmp");
        let mut w = std::io::BufWriter::with_capacity(1 << 22, std::fs::File::create(&tmp)?);
        w.write_all(STATE_MAGIC)?;
        let hdr = [n as u64, kv_dim as u64, nfull as u64, kv_q8() as u64, conv.len() as u64, ssm.len() as u64];
        for v in hdr {
            w.write_all(&v.to_le_bytes())?;
        }
        for &t in tokens {
            w.write_all(&(t as u32).to_le_bytes())?;
        }
        for v in [conv, ssm] {
            w.write_all(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })?;
        }
        for sl in 0..nfull {
            self.kcache.write_range(sl * seq * kv_dim, n * kv_dim, &mut w)?;
            self.vcache.write_range(sl * seq * kv_dim, n * kv_dim, &mut w)?;
        }
        w.flush()?;
        drop(w);
        std::fs::rename(&tmp, path)
    }

    /// Tokens stored in a state file (header only), or None if it does not fit this model/setup.
    pub fn state_tokens(&self, path: &std::path::Path) -> Option<Vec<usize>> {
        use std::io::Read;
        let mut r = std::io::BufReader::new(std::fs::File::open(path).ok()?);
        let (n, _) = self.state_header(&mut r).ok()??;
        let mut b = vec![0u8; n * 4];
        r.read_exact(&mut b).ok()?;
        Some(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize).collect())
    }

    fn state_header(&self, r: &mut impl std::io::Read) -> std::io::Result<Option<(usize, ())>> {
        let mut m = [0u8; 8];
        r.read_exact(&mut m)?;
        let mut h = [0u64; 6];
        for v in h.iter_mut() {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            *v = u64::from_le_bytes(b);
        }
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let ok = &m == STATE_MAGIC
            && h[1] as usize == kv_dim
            && h[2] as usize == self.cfg.n_layers / self.cfg.interval
            && (h[3] == 1) == kv_q8()
            && h[4] as usize == self.conv_state.len()
            && h[5] as usize == self.ssm.len()
            && (h[0] as usize) < self.cfg.seq_len;
        Ok(ok.then_some((h[0] as usize, ())))
    }

    /// Restore a saved state into the live cache; returns its tokens (the model now stands right
    /// after them).
    pub fn load_state(&mut self, path: &std::path::Path) -> std::io::Result<Vec<usize>> {
        use std::io::Read;
        let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "state file does not fit this model");
        let mut r = std::io::BufReader::with_capacity(1 << 22, std::fs::File::open(path)?);
        let (n, _) = self.state_header(&mut r)?.ok_or_else(bad)?;
        let mut b = vec![0u8; n * 4];
        r.read_exact(&mut b)?;
        let tokens: Vec<usize> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize).collect();
        for v in [&mut self.conv_state, &mut self.ssm] {
            r.read_exact(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) })?;
        }
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let (seq, nfull) = (self.cfg.seq_len, self.cfg.n_layers / self.cfg.interval);
        for sl in 0..nfull {
            self.kcache.read_range(sl * seq * kv_dim, n * kv_dim, &mut r)?;
            self.vcache.read_range(sl * seq * kv_dim, n * kv_dim, &mut r)?;
        }
        Ok(tokens)
    }
    /// Bytes of the attention K/V cache (reserved for the full context) and of the recurrent states.
    pub fn state_bytes(&self) -> (usize, usize) {
        (self.kcache.bytes() + self.vcache.bytes(), (self.conv_state.len() + self.ssm.len()) * 4)
    }

    pub fn batch_logits(&self) -> &[f32] {
        &self.blogits
    }

    /// Prompt processing in chunks of `PREFILL_T` tokens (weights read once per chunk). Logits of the
    /// last token in `self.logits`, its normed hidden state in `self.hlast`.
    pub fn prefill(&mut self, tokens: &[usize], pos0: usize) -> &mut [f32] {
        let mut p = pos0;
        for ch in tokens.chunks(prefill_chunk()) {
            self.forward_batch(ch, p, false, false);
            p += ch.len();
        }
        let v = self.cfg.vocab;
        self.logits.resize(v, 0.0);
        let (l, b) = (&mut self.logits, &self.blogits);
        l.copy_from_slice(&b[..v]);
        &mut self.logits
    }

    /// Embedding: decode the latent row, then h = s ⊙ (H z).
    fn embed(&self, token: usize, x: &mut [f32]) {
        let dim = self.cfg.dim;
        if self.emb_q1 {
            // Q1_0 row: per 128 values an f16 scale, then one bit each (1 = +d, 0 = -d)
            let rb = dim / QK * 18;
            let row = &self.emb[token * rb..(token + 1) * rb];
            for (bi, b) in row.chunks_exact(18).enumerate() {
                let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                for j in 0..QK {
                    x[bi * QK + j] = if (b[2 + j / 8] >> (j % 8)) & 1 == 1 { d } else { -d };
                }
            }
        } else {
            let rb = dim / QK * BLK;
            let row = &self.emb[token * rb..(token + 1) * rb];
            let mut t = [0i8; QK];
            for (bi, b) in row.chunks_exact(BLK).enumerate() {
                let d = ptq1_decode(b, &mut t);
                for j in 0..QK {
                    x[bi * QK + j] = t[j] as f32 * d;
                }
            }
        }
        if let Some(r) = self.emb_rot {
            let r = &self.rots[r];
            fwht_blocks(x, r.block);
            for (v, s) in x.iter_mut().zip(&r.signs) {
                *v *= s;
            }
        }
    }

    /// Batched matmul: `x` holds nt input rows, each output nt rows (token-major). With int8 TL tables
    /// every weight row is read once for all tokens; otherwise token by token. Either way the result for
    /// a token does not depend on how many tokens are in the batch (bit-identical).
    fn matmul_batch(&mut self, ws: &[&Mat], x: &[f32], nt: usize, outs: &mut [&mut [f32]]) {
        let first = match ws.first() {
            Some(Mat::Ternary { tl: Some(_), rot, cols, bin, .. }) => Some((*rot, *cols, *bin)),
            _ => None,
        };
        let tl_ok = first.is_some()
            && tl_mode() == TlMode::I8
            && ws.iter().all(|w| matches!(w, Mat::Ternary { tl: Some(_), rot, cols, bin, .. } if Some((*rot, *cols, *bin)) == first));
        if !tl_ok {
            let cols = x.len() / nt;
            for t in 0..nt {
                for (w, o) in ws.iter().zip(outs.iter_mut()) {
                    let rows = w.rows();
                    let xi = &x[t * cols..(t + 1) * cols];
                    let mut tmp = vec![0f32; rows];
                    self.matmul(w, xi, &mut tmp);
                    o[t * rows..(t + 1) * rows].copy_from_slice(&tmp);
                }
            }
            return;
        }
        let tm = std::time::Instant::now();
        let (rot, cols, bin) = first.unwrap();
        let nb = cols / QK;
        if nt >= gemm_min() && crate::tlmm::available() {
            // many tokens (prefill): decode each weight block once, multiply all tokens with SMMLA
            let mut q = vec![0i8; nt * cols];
            let sp = crate::tlmm::span(cols);
            let mut s = vec![0f32; nt * (cols / sp)];
            let rots = &self.rots;
            q.par_chunks_mut(cols).zip(s.par_chunks_mut(cols / sp)).enumerate().for_each_init(Vec::new, |b, (t, (qt, st))| {
                let xi = &x[t * cols..(t + 1) * cols];
                match rot {
                    Some(r) => {
                        rots[r].apply(xi, b);
                        crate::tlmm::quantize127(b, qt, st, sp);
                    }
                    None => crate::tlmm::quantize127(xi, qt, st, sp),
                }
            });
            if sp == 1024 && crate::tlmm::sme::available() {
                // SME2 outer products (M4 and later): same integer sums, ~1.5x the SMMLA GEMM
                let xs = crate::tlmm::sme::XSme::pack(&q, &s, nt, cols, sp);
                for (w, o) in ws.iter().zip(outs.iter_mut()) {
                    if let Mat::Ternary { tl: Some(p), rows, .. } = w {
                        crate::tlmm::sme::gemm(p, bin, *rows, cols, &xs, nt, o);
                    }
                }
                self.prof.0 += tm.elapsed().as_secs_f64();
                return;
            }
            let xp = crate::tlmm::XPairs::pack(&q, &s, nt, cols, sp);
            for (w, o) in ws.iter().zip(outs.iter_mut()) {
                if let Mat::Ternary { tl: Some(p), rows, .. } = w {
                    crate::tlmm::gemm(p, bin, *rows, cols, &xp, o);
                }
            }
            self.prof.0 += tm.elapsed().as_secs_f64();
            return;
        }
        let mats: Vec<(&[u8], usize)> = ws.iter().map(|w| match w {
            Mat::Ternary { tl: Some(p), rows, .. } => (*p, *rows),
            _ => unreachable!(),
        }).collect();
        if bin {
            // 1-bit: no rotation (the Q1_0 Bonsai files have no Hadamard folding)
            debug_assert!(rot.is_none());
            let tsize = nb * crate::b1::TBLOCK;
            let mut tables = std::mem::take(&mut self.tables);
            tables.resize(2 * nt * tsize, 0);
            let mut xs = vec![0f32; 2 * nt * nb];
            if crate::b1::split() {
                // token t -> pseudo-tokens 2t (high part) and 2t+1 (low part)
                for t in 0..nt {
                    crate::b1::prep_split(&x[t * cols..(t + 1) * cols], &mut tables[2 * t * tsize..(2 * t + 2) * tsize], &mut xs[2 * t * nb..(2 * t + 2) * nb]);
                }
                let mut o2: Vec<Vec<f32>> = mats.iter().map(|&(_, rows)| vec![0f32; 2 * nt * rows]).collect();
                {
                    let mut o2r: Vec<&mut [f32]> = o2.iter_mut().map(|v| &mut v[..]).collect();
                    crate::b1::matmul_tok(&mats, cols, &tables, tsize, &xs, 2 * nt, &mut o2r);
                }
                for ((o, v), &(_, rows)) in outs.iter_mut().zip(&o2).zip(&mats) {
                    for t in 0..nt {
                        for r in 0..rows {
                            o[t * rows + r] = v[2 * t * rows + r] + v[(2 * t + 1) * rows + r];
                        }
                    }
                }
            } else {
                for t in 0..nt {
                    crate::b1::prep(&x[t * cols..(t + 1) * cols], &mut self.x128, &mut tables[t * tsize..(t + 1) * tsize], &mut xs[t * nb..(t + 1) * nb]);
                }
                crate::b1::matmul_tok(&mats, cols, &tables, tsize, &xs, nt, outs);
            }
            self.tables = tables;
            self.prof.0 += tm.elapsed().as_secs_f64();
            return;
        }
        let tsize = nb * crate::tl::TRIPLES * crate::tl::TABLE8_BYTES;
        let mut tables = std::mem::take(&mut self.tables);
        tables.resize(nt * tsize, 0);
        let mut xs = vec![0f32; nt * nb];
        let par = nt * cols >= prep_par_min();
        let mut b = std::mem::take(&mut self.buf);
        for t in 0..nt {
            prep_tl8(rot.map(|r| &self.rots[r]), &x[t * cols..(t + 1) * cols], &mut b,
                &mut tables[t * tsize..(t + 1) * tsize], &mut xs[t * nb..(t + 1) * nb], par);
        }
        self.buf = b;
        crate::tl::matmul_tok(&mats, cols, &tables, tsize, &xs, nt, outs);
        self.tables = tables;
        self.prof.0 += tm.elapsed().as_secs_f64();
    }

    /// Run `tokens` at positions pos0.. through the model (pos0 == 0 resets the recurrent states). Logits: all tokens if `all_logits`
    /// (in `blogits`, token-major), else only the last one (`blogits[..vocab]`). Normed final hidden
    /// states in `hfinal` (token-major). With `defer`, the recurrent (DeltaNet) states are left as they
    /// were and the inputs are kept: `commit(n)` then advances them by the first n tokens (speculative
    /// verify keeps only the accepted prefix). Attention K/V rows past the kept prefix are simply
    /// overwritten later.
    pub fn forward_batch(&mut self, tokens: &[usize], pos0: usize, defer: bool, all_logits: bool) {
        self.forward_inner(tokens, pos0, defer, all_logits, None);
    }

    fn forward_inner(&mut self, tokens: &[usize], pos0: usize, defer: bool, all_logits: bool, mut multi: Option<(&[usize], &mut [&mut SeqState])>) {
        let t_all = std::time::Instant::now();
        let nt = tokens.len();
        if pos0 == 0 && multi.is_none() {
            self.reset();
        }
        let (dim, hid, eps) = (self.cfg.dim, self.cfg.hidden, self.cfg.eps);
        let mut x = vec![0f32; nt * dim];
        {
            let me = &*self;
            if nt == 1 {
                me.embed(tokens[0], &mut x);
            } else {
                x.par_chunks_mut(dim).zip(tokens.par_iter()).for_each(|(xt, &tok)| me.embed(tok, xt));
            }
        }
        let mut h = vec![0f32; nt * dim];
        let mut o = vec![0f32; nt * dim];
        let mut g = vec![0f32; nt * hid];
        let mut u = vec![0f32; nt * hid];
        if defer {
            self.pending = Some(Pending { pos0, nt, mixed: Vec::new(), alpha: Vec::new(), beta: Vec::new() });
        } else {
            self.pending = None;
        }
        let layers = std::mem::take(&mut self.layers);
        // element-wise work is spread over the cores in prefill (it was ~20% of a 128-token step)
        // (decode, nt = 1: serial; a fork-join would cost more than the work)
        // element-wise work: spinning pool below 16 tokens (decode, speculative verify), rayon for
        // prefill batches
        let big = nt >= SMALL_BATCH;
        let norm_all = |h: &mut [f32], x: &[f32], w: &[f32]| {
            crate::spin::zip_chunks(big, h, x, dim, |ht, xt| rmsnorm(ht, xt, w, eps));
        };
        let add_all = |x: &mut [f32], o: &[f32]| {
            crate::spin::zip_chunks(big, x, o, 4096, |xc, oc| {
                for (xv, ov) in xc.iter_mut().zip(oc) {
                    *xv += ov;
                }
            });
        };
        for ly in layers.iter() {
            norm_all(&mut h, &x, &ly.attn_norm);
            match &ly.mixer {
                Mixer::Full { wq, wk, wv, wo, q_norm, k_norm, slot } => {
                    let m = multi.as_mut().map(|(p, st)| (*p, &mut **st));
                    self.full_attn_b(wq, wk, wv, wo, q_norm, k_norm, *slot, &h, &mut o, pos0, nt, m)
                }
                Mixer::Linear { wqkv, wz, wb, wa, a, dt, conv, norm, wout, slot } => {
                    let m = multi.as_mut().map(|(_, st)| &mut **st);
                    self.gdn_b(wqkv, wz, wb, wa, a, dt, conv, norm, wout, *slot, &h, &mut o, nt, defer, m)
                }
            }
            add_all(&mut x, &o);
            norm_all(&mut h, &x, &ly.post_norm);
            self.matmul_batch(&[&ly.w1, &ly.w3], &h, nt, &mut [&mut g[..], &mut u[..]]);
            crate::spin::zip_chunks(big, &mut g, &u, 4096, |gc, uc| {
                for (gv, &uv) in gc.iter_mut().zip(uc) {
                    *gv = *gv / (1.0 + (-*gv).exp()) * uv;
                }
            });
            self.matmul_batch(&[&ly.w2], &g, nt, &mut [&mut o[..]]);
            add_all(&mut x, &o);
        }
        self.layers = layers;
        self.hfinal.resize(nt * dim, 0.0);
        for t in 0..nt {
            rmsnorm(&mut self.hfinal[t * dim..(t + 1) * dim], &x[t * dim..(t + 1) * dim], &self.out_norm, eps);
        }
        let out = std::mem::replace(&mut self.out, Mat::F32 { w: Vec::new(), rows: 0, cols: 0 });
        let v = self.cfg.vocab;
        let hf = std::mem::take(&mut self.hfinal);
        let mut bl = std::mem::take(&mut self.blogits);
        if all_logits {
            bl.resize(nt * v, 0.0);
            self.matmul_batch(&[&out], &hf, nt, &mut [&mut bl[..]]);
        } else {
            bl.resize(v, 0.0);
            self.matmul_batch(&[&out], &hf[(nt - 1) * dim..], 1, &mut [&mut bl[..]]);
        }
        self.hfinal = hf;
        self.blogits = bl;
        self.out = out;
        self.prof.2 += t_all.elapsed().as_secs_f64();
    }

    /// Advance the recurrent states by the first `n` tokens of the last deferred `forward_batch`.
    pub fn commit(&mut self, n: usize) {
        let p = self.pending.take().expect("commit without a deferred forward_batch");
        assert!(n <= p.nt);
        let layers = std::mem::take(&mut self.layers);
        for ly in layers.iter() {
            if let Mixer::Linear { a, dt, conv, slot, .. } = &ly.mixer {
                let ch = self.cfg.conv_ch();
                let (nv, dv) = (self.cfg.nv, self.cfg.dv);
                let mixed = &p.mixed[*slot][..n * ch];
                let al = &p.alpha[*slot][..n * nv];
                let be = &p.beta[*slot][..n * nv];
                let mut core = vec![0f32; n * nv * dv];
                self.recur(a, dt, conv, *slot, mixed, al, be, n, false, &mut core);
            }
        }
        self.layers = layers;
    }

    #[allow(clippy::too_many_arguments)]
    fn full_attn_b(&mut self, wq: &Mat, wk: &Mat, wv: &Mat, wo: &Mat, q_norm: &[f32], k_norm: &[f32], slot: usize, h: &[f32], o: &mut [f32], pos0: usize, nt: usize,
                   mut multi: Option<(&[usize], &mut [&mut SeqState])>) {
        let c = &self.cfg;
        let (nh, nkv, hd, eps, seq) = (c.n_heads, c.n_kv_heads, c.head_dim, c.eps, c.seq_len);
        let kv_dim = nkv * hd;
        let (n_rot, theta) = (c.n_rot, c.rope_theta);
        let qd = wq.rows();
        let mut qg = vec![0f32; nt * qd];
        let mut k = vec![0f32; nt * kv_dim];
        let mut v = vec![0f32; nt * kv_dim];
        self.matmul_batch(&[wq, wk, wv], h, nt, &mut [&mut qg[..], &mut k[..], &mut v[..]]);
        let mut q = vec![0f32; nt * nh * hd];
        let mut gate = vec![0f32; nt * nh * hd];
        let mut tmp = vec![0f32; hd];
        let half = n_rot / 2;
        let base = slot * seq * kv_dim;
        let mut att = vec![0f32; nt * nh * hd];
        for t in 0..nt {
            let pos = match &multi {
                Some((p, _)) => p[t],
                None => pos0 + t,
            };
            let (qt, gt) = (&mut q[t * nh * hd..(t + 1) * nh * hd], &mut gate[t * nh * hd..(t + 1) * nh * hd]);
            let qgt = &qg[t * qd..(t + 1) * qd];
            for hh in 0..nh {
                qt[hh * hd..(hh + 1) * hd].copy_from_slice(&qgt[hh * 2 * hd..hh * 2 * hd + hd]);
                gt[hh * hd..(hh + 1) * hd].copy_from_slice(&qgt[hh * 2 * hd + hd..(hh + 1) * 2 * hd]);
            }
            let kt = &mut k[t * kv_dim..(t + 1) * kv_dim];
            for hv in qt.chunks_exact_mut(hd) {
                tmp.copy_from_slice(hv);
                rmsnorm(hv, &tmp, q_norm, eps);
            }
            for hv in kt.chunks_exact_mut(hd) {
                tmp.copy_from_slice(hv);
                rmsnorm(hv, &tmp, k_norm, eps);
            }
            // RoPE (NeoX pairing) on the first n_rot dims of every head
            for hv in qt.chunks_exact_mut(hd).chain(kt.chunks_exact_mut(hd)) {
                for i in 0..half {
                    let f = theta.powf(-2.0 * i as f32 / n_rot as f32);
                    let (sn, cs) = (pos as f32 * f).sin_cos();
                    let (a, b) = (hv[i], hv[i + half]);
                    hv[i] = a * cs - b * sn;
                    hv[i + half] = a * sn + b * cs;
                }
            }
            if let Some((_, st)) = multi.as_mut() {
                // this token's own sequence: its K/V row, then attention over its cache
                self.swap_state(st[t]);
                self.kcache.store(base + pos * kv_dim, kt);
                self.vcache.store(base + pos * kv_dim, &v[t * kv_dim..(t + 1) * kv_dim]);
                let kc = self.kcache.view(base, seq * kv_dim);
                let vc = self.vcache.view(base, seq * kv_dim);
                let ta = std::time::Instant::now();
                let r = t * nh * hd..(t + 1) * nh * hd;
                attention(&q[r.clone()], kc, vc, &mut att[r], AttnShape { nt: 1, nh, nkv, hd, kv_dim, pos0: pos }, attn_mode(1));
                self.prof_attn += ta.elapsed().as_secs_f64();
                self.swap_state(st[t]);
                continue;
            }
            self.kcache.store(base + pos * kv_dim, kt);
            self.vcache.store(base + pos * kv_dim, &v[t * kv_dim..(t + 1) * kv_dim]);
        }
        if multi.is_none() {
            let kc = self.kcache.view(base, seq * kv_dim);
            let vc = self.vcache.view(base, seq * kv_dim);
            let ta = std::time::Instant::now();
            attention(&q, kc, vc, &mut att, AttnShape { nt, nh, nkv, hd, kv_dim, pos0 }, attn_mode(nt));
            self.prof_attn += ta.elapsed().as_secs_f64();
        }
        for (av, &gv) in att.iter_mut().zip(&gate) {
            *av *= 1.0 / (1.0 + (-gv).exp());
        }
        self.matmul_batch(&[wo], &att, nt, &mut [o]);
    }

    /// Conv + delta rule over n tokens (sequential in time, parallel over heads). With `scratch`
    /// the stored states are not modified (outputs only); otherwise they advance.
    #[allow(clippy::too_many_arguments)]
    fn recur(&mut self, a: &[f32], dt: &[f32], conv: &[f32], slot: usize, mixed: &[f32], alpha: &[f32], beta: &[f32], n: usize, scratch: bool, core: &mut [f32]) {
        let c = &self.cfg;
        let (nk, nv, dk, dv, eps, ck) = (c.nk, c.nv, c.dk, c.dv, c.eps, c.conv_k);
        let ch = c.conv_ch();
        // causal depthwise conv over [state (ck-1 rows, oldest first) ; tokens], then SiLU
        let st_all = &mut self.conv_state[slot * (ck - 1) * ch..(slot + 1) * (ck - 1) * ch];
        let mut cv = vec![0f32; n * ch];
        {
            // token by token over contiguous channels: s = w[ck-1]·x_t + Σ_j w[j]·x_(t-(ck-1)+j)
            // (the same order as one channel at a time), then SiLU
            let st = &*st_all;
            let mut wt = vec![0f32; ck * ch]; // [j][channel]
            for cc in 0..ch {
                for j in 0..ck {
                    wt[j * ch + cc] = conv[cc * ck + j];
                }
            }
            let wt = &wt;
            let conv_tok = |t: usize, out: &mut [f32]| {
                let wl = &wt[(ck - 1) * ch..ck * ch];
                for ((o, &w), &x) in out.iter_mut().zip(wl).zip(&mixed[t * ch..(t + 1) * ch]) {
                    *o = w * x;
                }
                for j in 0..ck - 1 {
                    let idx = t as isize - (ck - 1) as isize + j as isize;
                    let xin = if idx >= 0 { &mixed[idx as usize * ch..(idx as usize + 1) * ch] } else { &st[(idx + (ck - 1) as isize) as usize * ch..][..ch] };
                    for ((o, &w), &x) in out.iter_mut().zip(&wt[j * ch..(j + 1) * ch]).zip(xin) {
                        *o += w * x;
                    }
                }
                silu_inplace(out);
            };
            if n >= SMALL_BATCH {
                cv.par_chunks_mut(ch).enumerate().for_each(|(t, out)| conv_tok(t, out));
            } else {
                for (t, out) in cv.chunks_mut(ch).enumerate() {
                    conv_tok(t, out);
                }
            }
        }
        if !scratch {
            // new state = last ck-1 inputs of [state ; tokens]
            let mut win: Vec<f32> = st_all.to_vec();
            win.extend_from_slice(&mixed[..n * ch]);
            let total = ck - 1 + n;
            st_all.copy_from_slice(&win[(total - (ck - 1)) * ch..total * ch]);
        }
        // q, k: l2-normalised per head, per token
        let l2 = |r: &mut [f32]| {
            for hv in r[..2 * nk * dk].chunks_exact_mut(dk) {
                let nn = hv.iter().map(|v| v * v).sum::<f32>().sqrt().max(eps);
                hv.iter_mut().for_each(|v| *v /= nn);
            }
        };
        if n >= SMALL_BATCH {
            cv.par_chunks_mut(ch).for_each(l2);
        } else {
            cv.chunks_mut(ch).for_each(l2);
        }
        let scale = 1.0 / (dk as f32).sqrt();
        let ssm = &mut self.ssm[slot * nv * dv * dk..(slot + 1) * nv * dv * dk];
        let cv = &cv;
        let corep = core.as_mut_ptr() as usize;
        let sp = crate::spin::SyncPtr(ssm.as_mut_ptr());
        crate::spin::par_for_if(n < SMALL_BATCH, nv, |j| {
            // SAFETY: head j owns its dv x dk state
            let s_base = unsafe { std::slice::from_raw_parts_mut(sp.get().add(j * dv * dk), dv * dk) };
            let mut local;
            let s: &mut [f32] = if scratch {
                local = s_base.to_vec();
                &mut local
            } else {
                s_base
            };
            let kh = j % nk; // tiled: value head j uses key head j % nk
            for t in 0..n {
                let r0 = &cv[t * ch..(t + 1) * ch];
                let qh = &r0[kh * dk..(kh + 1) * dk];
                let kv = &r0[nk * dk + kh * dk..nk * dk + (kh + 1) * dk];
                let vv = &r0[2 * nk * dk + j * dv..2 * nk * dk + (j + 1) * dv];
                let b = 1.0 / (1.0 + (-beta[t * nv + j]).exp());
                let xg = alpha[t * nv + j] + dt[j];
                let gl = a[j] * if xg > 20.0 { xg } else { (1.0 + xg.exp()).ln() };
                let decay = gl.exp();
                // delta rule, two passes over the state instead of four:
                //   S' = decay·S + d kᵀ with d = (v - decay·S k)·β,  out = S' q = decay·S q + d (k·q)
                let kq = dot(kv, qh);
                // SAFETY: head j writes only its own dv outputs of token t
                let out = unsafe { std::slice::from_raw_parts_mut((corep as *mut f32).add(t * nv * dv + j * dv), dv) };
                delta_rows(s, dk, dv, kv, qh, vv, decay, b, kq, scale, out);
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_b(&mut self, wqkv: &Mat, wz: &Mat, wb: &Mat, wa: &Mat, a: &[f32], dt: &[f32], conv: &[f32], norm: &[f32], wout: &Mat, slot: usize, h: &[f32], o: &mut [f32], nt: usize, defer: bool,
             multi: Option<&mut [&mut SeqState]>) {
        let (nv, dv, eps, dim) = (self.cfg.nv, self.cfg.dv, self.cfg.eps, self.cfg.dim);
        let ch = self.cfg.conv_ch();
        let mut mixed = vec![0f32; nt * ch];
        let mut z = vec![0f32; nt * nv * dv];
        self.matmul_batch(&[wqkv, wz], h, nt, &mut [&mut mixed[..], &mut z[..]]);
        let mut beta = vec![0f32; nt * nv];
        let mut alpha = vec![0f32; nt * nv];
        // β and α (two small BF16 matrices, nv rows each): all tokens and rows in one parallel pass
        if let (Mat::F32 { w: wbw, cols, .. }, Mat::F32 { w: waw, .. }) = (wb, wa) {
            let cols = *cols;
            let mut both = vec![0f32; nt * 2 * nv];
            let bp = crate::spin::SyncPtr(both.as_mut_ptr());
            let blen = both.len();
            crate::spin::par_for_if(nt < SMALL_BATCH, blen.div_ceil(8), |ci| {
                // SAFETY: chunk ci belongs to task ci
                let o = unsafe { std::slice::from_raw_parts_mut(bp.get().add(ci * 8), (blen - ci * 8).min(8)) };
                for (k, ov) in o.iter_mut().enumerate() {
                    let i = ci * 8 + k;
                    let (t, r) = (i / (2 * nv), i % (2 * nv));
                    let (w, row) = if r < nv { (wbw, r) } else { (waw, r - nv) };
                    *ov = dot(&w[row * cols..(row + 1) * cols], &h[t * dim..(t + 1) * dim]);
                }
            });
            for t in 0..nt {
                beta[t * nv..(t + 1) * nv].copy_from_slice(&both[t * 2 * nv..t * 2 * nv + nv]);
                alpha[t * nv..(t + 1) * nv].copy_from_slice(&both[t * 2 * nv + nv..(t + 1) * 2 * nv]);
            }
        } else {
            for t in 0..nt {
                let ht = &h[t * dim..(t + 1) * dim];
                self.matmul(wb, ht, &mut beta[t * nv..(t + 1) * nv]);
                self.matmul(wa, ht, &mut alpha[t * nv..(t + 1) * nv]);
            }
        }
        let mut core = vec![0f32; nt * nv * dv];
        let tr = std::time::Instant::now();
        if let Some(st) = multi {
            // one step of each token's own sequence
            let ch = self.cfg.conv_ch();
            for (t, sq) in st.iter_mut().enumerate() {
                self.swap_state(sq);
                self.recur(a, dt, conv, slot, &mixed[t * ch..(t + 1) * ch], &alpha[t * nv..(t + 1) * nv], &beta[t * nv..(t + 1) * nv], 1, false,
                           &mut core[t * nv * dv..(t + 1) * nv * dv]);
                self.swap_state(sq);
            }
        } else {
            self.recur(a, dt, conv, slot, &mixed, &alpha, &beta, nt, defer, &mut core);
        }
        self.prof_recur += tr.elapsed().as_secs_f64();
        if defer {
            let p = self.pending.as_mut().unwrap();
            if p.mixed.len() <= slot {
                p.mixed.resize(slot + 1, Vec::new());
                p.alpha.resize(slot + 1, Vec::new());
                p.beta.resize(slot + 1, Vec::new());
            }
            p.mixed[slot] = mixed;
            p.alpha[slot] = alpha;
            p.beta[slot] = beta;
        }
        // gated RMSNorm per head: rmsnorm(core) * w * silu(z)
        let gate = |tmp: &mut Vec<f32>, (hv, zv): (&mut [f32], &[f32])| {
            tmp.copy_from_slice(hv);
            rmsnorm(hv, tmp, norm, eps);
            for (v, &zz) in hv.iter_mut().zip(zv) {
                *v *= zz / (1.0 + (-zz).exp());
            }
        };
        // gated norm per head, 8 heads per task
        crate::spin::zip_chunks(nt >= SMALL_BATCH, &mut core, &z, 8 * dv, |cc, zc| {
            let mut tmp = vec![0f32; dv];
            cc.chunks_mut(dv).zip(zc.chunks(dv)).for_each(|p| gate(&mut tmp, p));
        });
        self.matmul_batch(&[wout], &core, nt, &mut [o]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_matches_matrix() {
        let n = 1024;
        let x: Vec<f32> = (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0).collect();
        let mut y = x.clone();
        fwht_blocks(&mut y, n);
        let s = 1.0 / (n as f32).sqrt();
        for r in [0usize, 1, 5, 511, 1023] {
            let want: f32 = (0..n).map(|c| if (r & c).count_ones() % 2 == 1 { -s } else { s } * x[c]).sum();
            assert!((want - y[r]).abs() < 1e-3 * want.abs().max(1.0), "row {r}: {want} vs {}", y[r]);
        }
        fwht_blocks(&mut y, n); // H·H = I
        for i in 0..n {
            assert!((y[i] - x[i]).abs() < 1e-3);
        }
    }

    #[test]
    fn ptq1_decode_roundtrip_and_neon() {
        let nb = 9;
        let mut seed = 12345u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) % 3) as i8 - 1
        };
        let mut row = Vec::new();
        let mut all = Vec::new();
        for _ in 0..nb {
            let t: [i8; QK] = std::array::from_fn(|_| rnd());
            let b = ptq1_encode(&t, 0.09375);
            let mut back = [0i8; QK];
            let d = ptq1_decode(&b, &mut back);
            assert_eq!(back, t, "trit roundtrip");
            assert_eq!(d, 0.09375);
            row.extend_from_slice(&b);
            all.extend_from_slice(&t);
        }
        let n = nb * QK;
        let xf: Vec<f32> = (0..n).map(|i| ((i * 91 % 255) as f32 - 127.0) / 33.0).collect();
        let mut xq = QBuf::new(n, Act::I8);
        xq.quantize(&xf);
        let want = row_ptq1_ref(&row, &xq.q, &xq.s);
        let got = row_ptq1(&row, &xq.q, &xq.s, &xq.x8);
        assert!((want - got).abs() <= 1e-4 * want.abs().max(1.0), "{want} vs {got}");
        // kernel v3 (per-128 activations, two blocks per step; nb = 9 also covers the odd last block)
        let mut x128 = XQ::new(n);
        x128.quantize(&xf);
        let want3 = row_ptq1_ref128(&row, &x128);
        let got3 = row_ptq1_128(&row, &x128);
        assert!((want3 - got3).abs() <= 1e-4 * want3.abs().max(1.0), "v3 {want3} vs {got3}");
        let got3e = row_ptq1_128(&row[..8 * BLK], &x128);
        let want3e = row_ptq1_ref128(&row[..8 * BLK], &x128);
        assert!((want3e - got3e).abs() <= 1e-4 * want3e.abs().max(1.0), "v3 even {want3e} vs {got3e}");
        assert!((want3 - want).abs() <= 0.02 * want.abs().max(1.0), "per-128 vs per-32 activations: {want3} vs {want}");
        // and against plain f32 math on the dequantized values
        let exact: f32 = (0..n).map(|i| all[i] as f32 * 0.09375 * xf[i]).sum();
        assert!((exact - want).abs() <= 0.02 * exact.abs().max(1.0), "{exact} vs {want}");
    }

    /// cargo test --release kernel_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn kernel_speed() {
        let rows: usize = std::env::var("KROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096); let cols = 5120usize;
        let nb = cols / QK;
        let mut row = vec![0u8; rows * nb * BLK];
        let mut seed = 7u32;
        for (k, b) in row.iter_mut().enumerate() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = if k % BLK >= 26 { if k % BLK == 26 { 0x66 } else { 0x2e } } else { ((seed >> 8) % 243) as u8 };
        }
        let xf: Vec<f32> = (0..cols).map(|i| ((i * 91 % 255) as f32 - 127.0) / 33.0).collect();
        let mut xq = QBuf::new(cols, Act::I8);
        xq.quantize(&xf);
        let mut x128 = XQ::new(cols);
        x128.quantize(&xf);
        let rb = nb * BLK;
        for (name, v3) in [("v2", false), ("v3", true), ("v2", false), ("v3", true)] {
            let t = std::time::Instant::now();
            let mut acc = 0f32;
            for _ in 0..20 {
                for r in 0..rows {
                    let w = &row[r * rb..(r + 1) * rb];
                    acc += if v3 { row_ptq1_128(w, &x128) } else { row_ptq1(w, &xq.q, &xq.s, &xq.x8) };
                }
            }
            let e = t.elapsed().as_secs_f64();
            let gw = (20 * rows * cols) as f64 / e / 1e9;
            println!("{name}: {:.2} G weights/s per core ({acc:.1})", gw);
        }
    }

    #[test]
    fn prep_tl8_matches_serial_path() {
        use crate::tl::{build_tables8, TABLE8_BYTES, TRIPLES, X8_MAX};
        let cols = 4 * 1024;
        let x: Vec<f32> = (0..cols).map(|i| ((i * 7919 % 1009) as f32 - 504.0) / 97.0).collect();
        let signs: Vec<f32> = (0..cols).map(|i| if (i * 31 + 7) % 5 < 2 { -1.0 } else { 1.0 }).collect();
        let rots = [
            Rot { signs: signs.clone(), block: 1024, perm: None },
            Rot { signs, block: 1024, perm: Some((128, 8, 4)) },
        ];
        let tsize = cols / QK * TRIPLES * TABLE8_BYTES;
        for rot in [None, Some(&rots[0]), Some(&rots[1])] {
            let mut b = Vec::new();
            let xin: &[f32] = match rot {
                Some(r) => {
                    r.apply(&x, &mut b);
                    &b
                }
                None => &x,
            };
            let mut xq = XQ::new(cols);
            xq.quantize_to(xin, X8_MAX);
            let mut want = Vec::new();
            build_tables8(&xq, cols, &mut want);
            for par in [false, true] {
                let (mut tb, mut xs, mut buf) = (vec![0u8; tsize], vec![0f32; cols / QK], Vec::new());
                prep_tl8(rot, &x, &mut buf, &mut tb, &mut xs, par);
                assert!(tb == want, "tables differ (par={par})");
                assert_eq!(xs, xq.s[..cols / QK]);
            }
        }
    }

    fn attn_case(pos0: usize, nt: usize, q8: bool) -> (Vec<f32>, KvBuf, KvBuf, AttnShape) {
        let (nh, nkv, hd) = (24, 4, 256);
        let kv_dim = nkv * hd;
        let n = pos0 + nt;
        let f = |i: usize, m: usize| ((i * m % 1009) as f32 - 504.0) / 400.0;
        let (mut kc, mut vc) = (KvBuf::with(n * kv_dim, q8), KvBuf::with(n * kv_dim, q8));
        for p in 0..n {
            let kr: Vec<f32> = (0..kv_dim).map(|i| f(p * kv_dim + i, 7919)).collect();
            let vr: Vec<f32> = (0..kv_dim).map(|i| f(p * kv_dim + i, 104729)).collect();
            kc.store(p * kv_dim, &kr);
            vc.store(p * kv_dim, &vr);
        }
        let q: Vec<f32> = (0..nt * nh * hd).map(|i| f(i, 31337)).collect();
        (q, kc, vc, AttnShape { nt, nh, nkv, hd, kv_dim, pos0 })
    }

    fn run_attn(q: &[f32], kc: &KvBuf, vc: &KvBuf, sh: AttnShape, mode: u8) -> Vec<f32> {
        let n = (sh.pos0 + sh.nt) * sh.kv_dim;
        let mut a = vec![0f32; q.len()];
        attention(q, kc.view(0, n), vc.view(0, n), &mut a, sh, mode);
        a
    }

    #[test]
    fn attention_modes_agree() {
        for q8 in [false, true] {
            for (pos0, nt) in [(37, 9), (130, 6), (1100, 40)] {
                let (q, kc, vc, sh) = attn_case(pos0, nt, q8);
                let a = run_attn(&q, &kc, &vc, sh, 0);
                let b = run_attn(&q, &kc, &vc, sh, 1);
                if !q8 {
                    for i in 0..a.len() {
                        assert!((a[i] - b[i]).abs() < 1e-4 * a[i].abs().max(1.0), "{i}: {} vs {}", a[i], b[i]);
                    }
                } else {
                    // int8 K/V: grouped mode also quantizes Q for SMMLA -> compare as relative rms
                    let (mut num, mut den) = (0f64, 0f64);
                    for i in 0..a.len() {
                        num += ((a[i] - b[i]) as f64).powi(2);
                        den += (a[i] as f64).powi(2);
                    }
                    assert!((num / den).sqrt() < 0.01, "q8 grouped vs per-head rel rms {}", (num / den).sqrt());
                }
            }
        }
    }

    /// Split decode attention: a batch of tokens gives exactly the numbers of one token at a time
    /// (speculative verify = plain decode), and matches an f64 reference on the int8 cache.
    #[test]
    fn attn_split_batch_exact() {
        for (pos0, nt) in [(5, 3), (300, 4), (1000, 5)] {
            let (q, kc, vc, sh) = attn_case(pos0, nt, true);
            let all = run_attn(&q, &kc, &vc, sh, 0);
            let per = sh.nh * sh.hd;
            for t in 0..nt {
                let one = AttnShape { nt: 1, pos0: pos0 + t, ..sh };
                let a = run_attn(&q[t * per..(t + 1) * per], &kc, &vc, one, 0);
                assert!(a == all[t * per..(t + 1) * per], "token {t} of {nt} at {pos0}: batch differs from single");
            }
            // f64 reference on the dequantized cache
            let n = (pos0 + nt) * sh.kv_dim;
            let (mut kd, mut vd) = (vec![0f32; n], vec![0f32; n]);
            for p in 0..pos0 + nt {
                let r = p * sh.kv_dim..(p + 1) * sh.kv_dim;
                kc.view(0, n).row(&mut kd[r.clone()], p * sh.kv_dim);
                vc.view(0, n).row(&mut vd[r], p * sh.kv_dim);
            }
            let g = sh.nh / sh.nkv;
            let mut err = 0f64;
            for t in 0..nt {
                for h in 0..sh.nh {
                    let qh = &q[t * per + h * sh.hd..t * per + (h + 1) * sh.hd];
                    let ko = (h / g) * sh.hd;
                    let sc: Vec<f64> = (0..=pos0 + t)
                        .map(|p| (0..sh.hd).map(|i| qh[i] as f64 * kd[p * sh.kv_dim + ko + i] as f64).sum::<f64>() / (sh.hd as f64).sqrt())
                        .collect();
                    let mx = sc.iter().copied().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let den: f64 = e.iter().sum();
                    for i in 0..sh.hd {
                        let r: f64 = e.iter().enumerate().map(|(p, w)| w * vd[p * sh.kv_dim + ko + i] as f64).sum::<f64>() / den;
                        err = err.max((r - all[t * per + h * sh.hd + i] as f64).abs());
                    }
                }
            }
            assert!(err < 1e-4, "split attention vs f64 reference: max err {err}");
        }
    }

    /// Decode attention cost vs context length (one token, the 27B's 24/4 heads of 256, int8 K/V),
    /// x16 full-attention layers = ms added to every decoded token.
    /// `cargo test --release attn_decode_speed -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn attn_decode_speed() {
        for pos0 in [1024, 4096, 12288, 32000] {
            let (q, kc, vc, sh) = attn_case(pos0, 1, true);
            let mut line = format!("decode attention at {pos0:>5} tokens, x16 layers:");
            for mode in [0u8, 1] {
                run_attn(&q, &kc, &vc, sh, mode);
                let reps = 20;
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    std::hint::black_box(run_attn(&q, &kc, &vc, sh, mode));
                }
                let ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64 * 16.0;
                line += &format!("  mode {mode} {ms:6.1} ms");
            }
            eprintln!("{line}");
        }
    }

    #[test]
    fn kv_q8_close_to_f16() {
        let (q, kc, vc, sh) = attn_case(200, 5, false);
        let (_, kq, vq, _) = attn_case(200, 5, true);
        let a = run_attn(&q, &kc, &vc, sh, 0);
        let b = run_attn(&q, &kq, &vq, sh, 0);
        let (mut num, mut den) = (0f64, 0f64);
        for i in 0..a.len() {
            num += ((a[i] - b[i]) as f64).powi(2);
            den += (a[i] as f64).powi(2);
        }
        let rel = (num / den).sqrt();
        // uniform synthetic data is the worst case for int8 (real K/V: see the eval KL)
        assert!(rel < 0.03, "int8 K/V relative error {rel}");
        // bytes: int8 + one f32 per 64 values = 0.53 of f16
        assert!(kq.bytes() * 100 < kc.bytes() * 54);
    }

    /// cargo test --release attention_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn attention_speed() {
        for q8 in [false, true] {
            let (q, kc, vc, sh) = attn_case(3494, 128, q8);
            for mode in [0u8, 1] {
                run_attn(&q, &kc, &vc, sh, mode);
                let t = std::time::Instant::now();
                run_attn(&q, &kc, &vc, sh, mode);
                let e = t.elapsed().as_secs_f64();
                let mac = (sh.nt * sh.nh) as f64 * (sh.pos0 as f64 + sh.nt as f64 / 2.0) * sh.hd as f64 * 2.0;
                println!("attention {} mode {mode}: 128 tokens at pos ~3500: {:.1} ms ({:.0} GMAC/s)",
                    if q8 { "int8 K/V" } else { "f16 K/V " }, e * 1e3, mac / e / 1e9);
            }
        }
    }

    #[test]
    fn f16_row_converts() {
        let src: Vec<u16> = (0..64).map(|i| f32_to_f16_soft((i as f32 - 30.0) * 0.37)).collect();
        let mut dst = vec![0f32; 64];
        f16_row(&mut dst, &src);
        for i in 0..64 {
            assert_eq!(dst[i], f16_to_f32(src[i]));
        }
    }

    #[test]
    fn f16_kv_helpers() {
        let n = 256;
        let a: Vec<f32> = (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) / 13.0).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i * 53 % 97) as f32 - 48.0) / 11.0).collect();
        let mut bh = vec![0u16; n];
        store_f16(&mut bh, &b);
        let back: Vec<f32> = bh.iter().map(|&h| f16_to_f32(h)).collect();
        for i in 0..n {
            assert!((back[i] - b[i]).abs() <= 1e-3 * b[i].abs().max(1.0), "{i}: {} vs {}", back[i], b[i]);
        }
        let want: f32 = a.iter().zip(&back).map(|(x, y)| x * y).sum();
        assert!((dot_f16(&a, &bh) - want).abs() <= 1e-3 * want.abs().max(1.0));
        let mut o = vec![1f32; n];
        axpy_f16(&mut o, 0.5, &bh);
        for i in 0..n {
            assert!((o[i] - (1.0 + 0.5 * back[i])).abs() < 1e-5);
        }
    }
}
