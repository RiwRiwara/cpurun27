//! Prefill GEMM for ternary weights in the TL layout (see tl.rs).
//!
//! The TL kernel (decode) looks up precomputed partial sums: cheap for one token, but its work grows
//! with every token, so batching tokens saves little. Here each 16-row x 128-value weight block is
//! decoded to int8 once and multiplied with all tokens of the batch by SMMLA (int8 2x8 · 8x2 -> 2x2
//! int32, 32 multiply-adds per instruction), so the decode cost is shared by the whole batch.
//! Activations are int8 |q| <= 127 per 128 values (finer than the TL kernel's 42). Integer block
//! sums are exact; only the float accumulation order differs from a reference.

use crate::qwen35::QK;
use crate::tl::{code_weights, BLOCK_BYTES, ROWS, SCALE_OFF, SIGN_OFF};

/// Bytes per 16-row x 128-value block and the offset of its f16 scales: ternary TL layout, or the
/// 1-bit layout of b1.rs (`bin`). Every function here takes `bin` and reads either.
#[inline]
pub(crate) fn blk_bytes(bin: bool) -> usize {
    if bin { crate::b1::BLOCK_BYTES } else { BLOCK_BYTES }
}
#[inline]
fn scale_off(bin: bool) -> usize {
    if bin { crate::b1::SCALE_OFF } else { SCALE_OFF }
}
use rayon::prelude::*;

const KS: usize = QK / 8; // k-steps of 8 values per block
const WP: usize = 8 * KS * 16; // decoded block: 8 row pairs x 16 k-steps x 16 bytes

/// Values per "span": the int32 sums run over a whole span before one float step. With 1024 (the
/// Hadamard block), each weight block's f16 scale d is folded into its int8 weights as
/// trit·m with m = round(127·d / D), D = the largest d of the row in the span (|error| <= 0.4% per
/// block scale), and activations get one scale per 1024 values. 128 = exact per-block scales
/// (CPURUN_GEMM_EXACT=1, or when 1024 does not divide the width).
pub fn span(cols: usize) -> usize {
    static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let exact = *EXACT.get_or_init(|| std::env::var("CPURUN_GEMM_EXACT").is_ok_and(|v| v == "1"));
    if exact || cols % 1024 != 0 { QK } else { 1024 }
}

/// Activations packed for SMMLA: tokens in pairs; per pair, block and k-step 16 bytes = 8 values of
/// token 2p, then 8 of token 2p+1. Tokens are padded to a multiple of 8 (zeros, scale 0).
pub struct XPairs {
    pub nt: usize,
    pub ntp: usize,
    pub nb: usize,
    pub span: usize,
    q: Vec<i8>,  // [ntp/2][nb][KS][16]
    s: Vec<f32>, // [ntp/2][spans][4] = s(2p), s(2p+1), s(2p), s(2p+1)
}

impl XPairs {
    /// From token-major int8 values (nt x cols) and per-span scales (nt x cols/span).
    pub fn pack(q: &[i8], s: &[f32], nt: usize, cols: usize, span: usize) -> Self {
        let nb = cols / QK;
        let ns = cols / span;
        let ntp = nt.div_ceil(8) * 8;
        let mut xq = vec![0i8; ntp / 2 * nb * KS * 16];
        let mut xs = vec![0f32; ntp / 2 * ns * 4];
        xq.par_chunks_mut(nb * KS * 16).zip(xs.par_chunks_mut(ns * 4)).enumerate().for_each(|(p, (dq, ds))| {
            for h in 0..2 {
                let t = 2 * p + h;
                if t >= nt {
                    continue;
                }
                let src = &q[t * cols..(t + 1) * cols];
                for b in 0..nb {
                    for j in 0..KS {
                        let o = (b * KS + j) * 16 + 8 * h;
                        dq[o..o + 8].copy_from_slice(&src[b * QK + 8 * j..b * QK + 8 * j + 8]);
                    }
                }
                for si in 0..ns {
                    ds[si * 4 + h] = s[t * ns + si];
                    ds[si * 4 + 2 + h] = s[t * ns + si];
                }
            }
        });
        XPairs { nt, ntp, nb, span, q: xq, s: xs }
    }
}

/// Quantize one token's (already rotated) input to int8 |q| <= 127, one scale per `span` values.
pub fn quantize127(x: &[f32], q: &mut [i8], s: &mut [f32], span: usize) {
    for ((xb, qb), sb) in x.chunks_exact(span).zip(q.chunks_exact_mut(span)).zip(s.iter_mut()) {
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        let sc = amax / 127.0;
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        for (o, &v) in qb.iter_mut().zip(xb) {
            *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
        *sb = sc;
    }
}

/// Row multipliers of one span (`bps` blocks of a 16-row group starting at block b0):
/// m[bb][r] = round(127·d_rb / D_r), dv[rp] = [D/127 of row 2rp (x2), of row 2rp+1 (x2)].
fn span_scales(g: &[u8], bin: bool, b0: usize, bps: usize, m: &mut [[i8; 16]], dv: &mut [[f32; 4]; 8]) {
    let (bb_, so) = (blk_bytes(bin), scale_off(bin));
    let d = |b: usize, r: usize| {
        let o = (b0 + b) * bb_ + so + 2 * r;
        crate::gguf::f16_to_f32(u16::from_le_bytes([g[o], g[o + 1]]))
    };
    let mut dmax = [0f32; ROWS];
    for (r, dm) in dmax.iter_mut().enumerate() {
        *dm = (0..bps).map(|b| d(b, r).abs()).fold(0.0, f32::max);
    }
    for (bb, mb) in m.iter_mut().enumerate().take(bps) {
        for r in 0..ROWS {
            mb[r] = if dmax[r] > 0.0 { (127.0 * d(bb, r) / dmax[r]).round().clamp(-127.0, 127.0) as i8 } else { 0 };
        }
    }
    for (rp, v) in dv.iter_mut().enumerate() {
        let (a, b) = (dmax[2 * rp] / 127.0, dmax[2 * rp + 1] / 127.0);
        *v = [a, a, b, b];
    }
}

/// Scalar decode of one 16-row block into the SMMLA layout, weights multiplied by the row
/// multipliers: wp[rp][j] = values 8j..8j+8 of row 2rp, then of row 2rp+1.
pub fn decode_ref(blk: &[u8], bin: bool, mrow: &[i8; 16], wp: &mut [i8]) {
    let mut rows = [[0i8; QK]; ROWS];
    for (r, row) in rows.iter_mut().enumerate() {
        if bin {
            for (k, v) in row.iter_mut().enumerate() {
                let bit = (blk[(k / 8) * 16 + r] >> (k % 8)) & 1;
                *v = if bit == 1 { mrow[r] } else { mrow[r].wrapping_neg() };
            }
            continue;
        }
        for t in 0..43 {
            let byte = blk[(t / 2) * 16 + r];
            let c = if t % 2 == 0 { byte & 15 } else { byte >> 4 };
            let neg = (blk[SIGN_OFF + (t / 8) * 16 + r] >> (t % 8)) & 1 == 1;
            let w = code_weights(c);
            for k in 0..3 {
                if 3 * t + k < QK {
                    let tr = if neg { -w[k] } else { w[k] };
                    row[3 * t + k] = (tr * mrow[r] as i32) as i8;
                }
            }
        }
    }
    for rp in 0..8 {
        for j in 0..KS {
            for h in 0..2 {
                let o = (rp * KS + j) * 16 + 8 * h;
                wp[o..o + 8].copy_from_slice(&rows[2 * rp + h][8 * j..8 * j + 8]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    /// The 128 columns of one block (column k = value k of the 16 rows), times the row multipliers.
    /// Ternary: per triple, 3 table lookups give the trits, sign as (w ^ m) - m. Binary: bit k of
    /// each row's byte k/8 selects +m or -m.
    #[inline(always)]
    pub unsafe fn columns(blk: &[u8], bin: bool, mrow: &[i8; 16]) -> [int8x16_t; QK] {
        let mv = vld1q_s8(mrow.as_ptr());
        let p = blk.as_ptr();
        let mut col = [vdupq_n_s8(0); QK];
        if bin {
            let nv = vnegq_s8(mv);
            for b in 0..16 {
                let v = vld1q_u8(p.add(b * 16));
                for j in 0..8 {
                    col[8 * b + j] = vbslq_s8(vtstq_u8(v, vdupq_n_u8(1 << j)), mv, nv);
                }
            }
            return col;
        }
        let tab = |k: usize| -> int8x16_t {
            let a: [i8; 16] = std::array::from_fn(|c| if c < 14 { code_weights(c as u8)[k] as i8 } else { 0 });
            vld1q_s8(a.as_ptr())
        };
        let tabs = [tab(0), tab(1), tab(2)];
        let low = vdupq_n_u8(15);
        for t in 0..43 {
            let cv = vld1q_u8(p.add((t / 2) * 16));
            let c = if t % 2 == 0 { vandq_u8(cv, low) } else { vshrq_n_u8::<4>(cv) };
            let sv = vld1q_u8(p.add(SIGN_OFF + (t / 8) * 16));
            let m = vreinterpretq_s8_u8(vtstq_u8(sv, vdupq_n_u8(1 << (t % 8))));
            for k in 0..3 {
                if 3 * t + k < QK {
                    let w = vqtbl1q_s8(tabs[k], c);
                    col[3 * t + k] = vmulq_s8(vsubq_s8(veorq_s8(w, m), m), mv);
                }
            }
        }
        col
    }

    /// 16x16 byte transpose: v[r] (row r) -> v[c] (column c).
    #[inline(always)]
    unsafe fn transpose16(v: &mut [uint8x16_t; 16]) {
        for i in (0..16).step_by(2) {
            let (a, b) = (v[i], v[i + 1]);
            v[i] = vtrn1q_u8(a, b);
            v[i + 1] = vtrn2q_u8(a, b);
        }
        for i in 0..16 {
            if i % 4 < 2 {
                let (a, b) = (vreinterpretq_u16_u8(v[i]), vreinterpretq_u16_u8(v[i + 2]));
                v[i] = vreinterpretq_u8_u16(vtrn1q_u16(a, b));
                v[i + 2] = vreinterpretq_u8_u16(vtrn2q_u16(a, b));
            }
        }
        for i in 0..16 {
            if i % 8 < 4 {
                let (a, b) = (vreinterpretq_u32_u8(v[i]), vreinterpretq_u32_u8(v[i + 4]));
                v[i] = vreinterpretq_u8_u32(vtrn1q_u32(a, b));
                v[i + 4] = vreinterpretq_u8_u32(vtrn2q_u32(a, b));
            }
        }
        for i in 0..8 {
            let (a, b) = (vreinterpretq_u64_u8(v[i]), vreinterpretq_u64_u8(v[i + 8]));
            v[i] = vreinterpretq_u8_u64(vtrn1q_u64(a, b));
            v[i + 8] = vreinterpretq_u8_u64(vtrn2q_u64(a, b));
        }
    }

    /// NEON decode, same output as decode_ref: per triple, 3 table lookups give the trits of 16 rows
    /// (one column each), sign as (w ^ m) - m, times the row multipliers; then 16x16 transposes to
    /// rows and 64-bit zips into row pairs.
    #[target_feature(enable = "neon")]
    pub unsafe fn decode(blk: &[u8], bin: bool, mrow: &[i8; 16], wp: &mut [i8]) {
        debug_assert!(blk.len() >= blk_bytes(bin) && wp.len() >= WP);
        let mut col = [vdupq_n_u8(0); QK];
        let c = columns(blk, bin, mrow);
        for k in 0..QK {
            col[k] = vreinterpretq_u8_s8(c[k]);
        }
        let o = wp.as_mut_ptr() as *mut u64;
        for mm in 0..8 {
            let mut v: [uint8x16_t; 16] = std::array::from_fn(|i| col[16 * mm + i]);
            transpose16(&mut v); // v[r] = row r, values 16mm..16mm+16
            for rp in 0..8 {
                let (a, b) = (vreinterpretq_u64_u8(v[2 * rp]), vreinterpretq_u64_u8(v[2 * rp + 1]));
                vst1q_u64(o.add(((rp * KS + 2 * mm) * 16) / 8), vzip1q_u64(a, b));
                vst1q_u64(o.add(((rp * KS + 2 * mm + 1) * 16) / 8), vzip2q_u64(a, b));
            }
        }
    }

    #[inline(always)]
    unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut r = acc;
        std::arch::asm!("smmla {r:v}.4s, {a:v}.16b, {b:v}.16b", r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b,
            options(pure, nomem, nostack));
        r
    }

    /// One group of 16 rows against all tokens: acc[(rp * ntp/2 + tp) * 4 ..] gets lanes
    /// [(2rp, 2tp), (2rp, 2tp+1), (2rp+1, 2tp), (2rp+1, 2tp+1)]. Per span: decode its blocks, then
    /// 8x8 register tiles sum int32 over the whole span and take one float step.
    #[target_feature(enable = "neon,i8mm")]
    pub unsafe fn group(g: &[u8], bin: bool, nb: usize, x: &XPairs, acc: &mut [f32], wp: &mut [i8]) {
        let bb_ = blk_bytes(bin);
        let tp2 = x.ntp / 2;
        let bps = x.span / QK;
        let ns = nb / bps;
        acc[..8 * tp2 * 4].fill(0.0);
        let mut dv = [[0f32; 4]; 8];
        let mut m = [[0i8; 16]; 8];
        let xq = x.q.as_ptr();
        for si in 0..ns {
            span_scales(g, bin, si * bps, bps, &mut m, &mut dv);
            for bb in 0..bps {
                let b = si * bps + bb;
                decode(&g[b * bb_..(b + 1) * bb_], bin, &m[bb], &mut wp[bb * WP..(bb + 1) * WP]);
            }
            for rq in 0..2 {
                for tq in 0..tp2 / 4 {
                    let mut c = [vdupq_n_s32(0); 16];
                    for bb in 0..bps {
                        let b = si * bps + bb;
                        let ab = wp.as_ptr().add(bb * WP + rq * 4 * KS * 16);
                        let xb: [*const i8; 4] = std::array::from_fn(|u| xq.add(((tq * 4 + u) * nb + b) * KS * 16));
                        for j in 0..KS {
                            let a: [int8x16_t; 4] = std::array::from_fn(|i| vld1q_s8(ab.add((i * KS + j) * 16)));
                            let bv: [int8x16_t; 4] = std::array::from_fn(|u| vld1q_s8(xb[u].add(j * 16)));
                            for i in 0..4 {
                                for u in 0..4 {
                                    c[i * 4 + u] = smmla(c[i * 4 + u], a[i], bv[u]);
                                }
                            }
                        }
                    }
                    for i in 0..4 {
                        let dvv = vld1q_f32(dv[rq * 4 + i].as_ptr());
                        for u in 0..4 {
                            let tp = tq * 4 + u;
                            let xsv = vld1q_f32(x.s.as_ptr().add((tp * ns + si) * 4));
                            let pa = acc.as_mut_ptr().add(((rq * 4 + i) * tp2 + tp) * 4);
                            vst1q_f32(pa, vfmaq_f32(vld1q_f32(pa), vcvtq_f32_s32(c[i * 4 + u]), vmulq_f32(dvv, xsv)));
                        }
                    }
                }
            }
        }
    }
}

/// Scalar version of neon::group (tests, non-aarch64).
pub fn group_ref(g: &[u8], bin: bool, nb: usize, x: &XPairs, acc: &mut [f32]) {
    let bb_ = blk_bytes(bin);
    let tp2 = x.ntp / 2;
    let bps = x.span / QK;
    let ns = nb / bps;
    acc[..8 * tp2 * 4].fill(0.0);
    let mut wp = vec![0i8; bps * WP];
    let mut dv = [[0f32; 4]; 8];
    let mut m = [[0i8; 16]; 8];
    for si in 0..ns {
        span_scales(g, bin, si * bps, bps, &mut m, &mut dv);
        for bb in 0..bps {
            let b = si * bps + bb;
            decode_ref(&g[b * bb_..(b + 1) * bb_], bin, &m[bb], &mut wp[bb * WP..(bb + 1) * WP]);
        }
        for rp in 0..8 {
            for tp in 0..tp2 {
                for lane in 0..4 {
                    let (hr, ht) = (lane / 2, lane % 2);
                    let mut s = 0i32;
                    for bb in 0..bps {
                        let b = si * bps + bb;
                        for j in 0..KS {
                            let wa = &wp[bb * WP + (rp * KS + j) * 16 + 8 * hr..][..8];
                            let xa = &x.q[((tp * x.nb + b) * KS + j) * 16 + 8 * ht..][..8];
                            s += wa.iter().zip(xa).map(|(&a, &b)| a as i32 * b as i32).sum::<i32>();
                        }
                    }
                    acc[(rp * tp2 + tp) * 4 + lane] += s as f32 * (dv[rp][lane] * x.s[(tp * ns + si) * 4 + lane]);
                }
            }
        }
    }
}

/// SME2 path (Apple M4 and later): the outer-product engine next to each CPU cluster. SMOPA multiplies
/// 16 rows x 4 values of weights with 16 tokens x 4 values into a 16x16 int32 tile (1024
/// multiply-adds per instruction, 32x SMMLA). The weights are still decoded on NEON, then one span
/// (1024 values) of a 16-row group meets 64 tokens per pass in four ZA tiles. Same integer sums as the
/// SMMLA path (span 1024 only); measured peak on the M6: 1.5 TMAC/s for one thread, 2.6 for the chip.
pub mod sme {
    use super::*;

    pub const CH: usize = 64; // tokens per pass (four 16-token ZA tiles)
    const KB: usize = QK / 4 * 64; // one decoded block: 32 k-steps x (16 rows x 4 values)

    /// SME2 with a 512-bit streaming vector (16x16 int32 tiles), unless CPURUN_SME=0.
    pub fn available() -> bool {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
            {
                let on = |name: &str| {
                    let c = std::ffi::CString::new(name).unwrap();
                    let (mut v, mut n) = (0i32, std::mem::size_of::<i32>());
                    // SAFETY: valid name, value buffer of n bytes
                    let r = unsafe { libc::sysctlbyname(c.as_ptr(), &mut v as *mut i32 as *mut _, &mut n, std::ptr::null_mut(), 0) };
                    r == 0 && v == 1
                };
                if std::env::var("CPURUN_SME").is_ok_and(|v| v == "0") || !on("hw.optional.arm.FEAT_SME2") || !super::available() {
                    return false;
                }
                let svl: usize;
                // SAFETY: SME is present; rdsvl only reads the streaming vector length
                unsafe { std::arch::asm!(".arch_extension sme", "rdsvl {0}, #1", out(reg) svl, options(nomem, nostack)) };
                svl == 64
            }
            #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
            {
                false
            }
        })
    }

    /// Activations for SMOPA: tokens in chunks of 64; per chunk and k-step (4 values) 256 bytes =
    /// 4 values of each of the 64 tokens. Scales per span, token-contiguous.
    pub struct XSme {
        pub nch: usize,
        pub kst: usize,
        pub q: Vec<i8>,  // [nch][cols/4][64][4]
        pub s: Vec<f32>, // [spans][nch*64]
    }

    impl XSme {
        pub fn pack(q: &[i8], s: &[f32], nt: usize, cols: usize, span: usize) -> Self {
            let (nch, kst, ns) = (nt.div_ceil(CH), cols / 4, cols / span);
            let ntp = nch * CH;
            let mut xq = vec![0i8; nch * kst * CH * 4];
            xq.par_chunks_mut(kst * CH * 4).enumerate().for_each(|(c, d)| {
                let d = d.as_mut_ptr() as *mut u32;
                for u in 0..CH.min(nt - c * CH) {
                    let src = q[(c * CH + u) * cols..][..cols].as_ptr() as *const u32;
                    for j in 0..kst {
                        // SAFETY: j < kst = cols/4 words of the token's row; (j*CH+u) < kst*CH words of d
                        unsafe { *d.add(j * CH + u) = std::ptr::read_unaligned(src.add(j)) };
                    }
                }
            });
            let mut xs = vec![0f32; ns * ntp];
            for t in 0..nt {
                for si in 0..ns {
                    xs[si * ntp + t] = s[t * ns + si];
                }
            }
            XSme { nch, kst, q: xq, s: xs }
        }
    }

    /// Scalar decode into the SMOPA layout: out[j][r][c] = value 4j+c of row r, times mrow[r] (tests).
    #[cfg(test)]
    pub fn decode_ref(blk: &[u8], bin: bool, mrow: &[i8; 16], out: &mut [i8]) {
        let mut wp = vec![0i8; WP];
        super::decode_ref(blk, bin, mrow, &mut wp);
        for r in 0..ROWS {
            for k in 0..QK {
                // decode_ref (SMMLA layout): wp[((r/2)*KS + k/8)*16 + 8*(r%2) + k%8]
                out[(k / 4) * 64 + r * 4 + k % 4] = wp[((r / 2) * KS + k / 8) * 16 + 8 * (r % 2) + k % 8];
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    mod imp {
        use super::*;
        use std::arch::aarch64::*;

        /// NEON decode into the SMOPA layout (as decode_ref): columns as in neon::decode, then
        /// byte/halfword zips of 4 columns give 16 rows x 4 values per k-step.
        #[target_feature(enable = "neon")]
        pub unsafe fn decode(blk: &[u8], bin: bool, mrow: &[i8; 16], out: &mut [i8]) {
            debug_assert!(blk.len() >= blk_bytes(bin) && out.len() >= KB);
            let col = super::super::neon::columns(blk, bin, mrow);
            let o = out.as_mut_ptr();
            for j in 0..QK / 4 {
                let (c0, c1, c2, c3) = (col[4 * j], col[4 * j + 1], col[4 * j + 2], col[4 * j + 3]);
                let (a0, a1) = (vreinterpretq_s16_s8(vzip1q_s8(c0, c1)), vreinterpretq_s16_s8(vzip2q_s8(c0, c1)));
                let (b0, b1) = (vreinterpretq_s16_s8(vzip1q_s8(c2, c3)), vreinterpretq_s16_s8(vzip2q_s8(c2, c3)));
                let d = o.add(j * 64);
                vst1q_s8(d, vreinterpretq_s8_s16(vzip1q_s16(a0, b0)));
                vst1q_s8(d.add(16), vreinterpretq_s8_s16(vzip2q_s16(a0, b0)));
                vst1q_s8(d.add(32), vreinterpretq_s8_s16(vzip1q_s16(a1, b1)));
                vst1q_s8(d.add(48), vreinterpretq_s8_s16(vzip2q_s16(a1, b1)));
            }
        }

        /// One span of one 16-row group against `nch` chunks of 64 tokens. w: 256 k-steps x 64 bytes;
        /// x: chunk 0 at this span, `xstride` bytes between chunks; out: per chunk the 64 ZA rows
        /// (16 int32 each): row 4i+t = weight row i, tokens 16t..16t+16 of the chunk.
        #[inline(never)]
        pub unsafe fn span(w: *const i8, x: *const i8, xstride: usize, nch: usize, out: *mut i32) {
            // smstart/smstop zero all vector registers, so every one of them is clobbered
            std::arch::asm!(
                ".arch_extension sme2",
                "smstart",
                "ptrue p0.b",
                "ptrue pn8.b",
                "1:",
                "zero {{za}}",
                "mov x9, {w}",
                "mov x10, {x}",
                "mov x11, #128",
                "2:",
                "ld1b {{z0.b}}, p0/z, [x9]",
                "ld1b {{z4.b-z7.b}}, pn8/z, [x10]",
                "ld1b {{z1.b}}, p0/z, [x9, #1, mul vl]",
                "add x12, x10, #256",
                "ld1b {{z8.b-z11.b}}, pn8/z, [x12]",
                "smopa za0.s, p0/m, p0/m, z0.b, z4.b",
                "smopa za1.s, p0/m, p0/m, z0.b, z5.b",
                "smopa za2.s, p0/m, p0/m, z0.b, z6.b",
                "smopa za3.s, p0/m, p0/m, z0.b, z7.b",
                "smopa za0.s, p0/m, p0/m, z1.b, z8.b",
                "smopa za1.s, p0/m, p0/m, z1.b, z9.b",
                "smopa za2.s, p0/m, p0/m, z1.b, z10.b",
                "smopa za3.s, p0/m, p0/m, z1.b, z11.b",
                "add x9, x9, #128",
                "add x10, x10, #512",
                "subs x11, x11, #1",
                "b.ne 2b",
                "mov w12, #0",
                "3:",
                "str za[w12, 0], [{o}]",
                "add {o}, {o}, #64",
                "add w12, w12, #1",
                "cmp w12, #64",
                "b.ne 3b",
                "add {x}, {x}, {xs}",
                "subs {n}, {n}, #1",
                "b.ne 1b",
                "smstop",
                w = in(reg) w,
                x = inout(reg) x => _,
                xs = in(reg) xstride,
                n = inout(reg) nch => _,
                o = inout(reg) out => _,
                out("x9") _, out("x10") _, out("x11") _, out("x12") _,
                out("p0") _, out("p8") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack),
            );
        }

        /// One 16-row group against all tokens: acc[i * ntp + t], ntp = nch * 64.
        #[target_feature(enable = "neon")]
        pub unsafe fn group(g: &[u8], bin: bool, nb: usize, x: &XSme, acc: &mut [f32], wb: &mut [i8], zb: &mut [i32]) {
            let bb_ = blk_bytes(bin);
            let ntp = x.nch * CH;
            let bps = 1024 / QK;
            let ns = nb / bps;
            acc[..ROWS * ntp].fill(0.0);
            let mut dv = [[0f32; 4]; 8];
            let mut m = [[0i8; 16]; 8];
            for si in 0..ns {
                span_scales(g, bin, si * bps, bps, &mut m, &mut dv);
                for bb in 0..bps {
                    let b = si * bps + bb;
                    decode(&g[b * bb_..(b + 1) * bb_], bin, &m[bb], &mut wb[bb * KB..(bb + 1) * KB]);
                }
                span(wb.as_ptr(), x.q.as_ptr().add(si * 256 * 256), x.kst * 256, x.nch, zb.as_mut_ptr());
                let xs = x.s.as_ptr().add(si * ntp);
                for i in 0..ROWS {
                    let d = vdupq_n_f32(dv[i / 2][2 * (i % 2)]);
                    let a = acc.as_mut_ptr().add(i * ntp);
                    for c in 0..x.nch {
                        for t in 0..4 {
                            let z = zb.as_ptr().add((c * 64 + 4 * i + t) * 16);
                            let tok = c * CH + 16 * t;
                            for v in 0..4 {
                                let pa = a.add(tok + 4 * v);
                                let sc = vmulq_f32(d, vld1q_f32(xs.add(tok + 4 * v)));
                                vst1q_f32(pa, vfmaq_f32(vld1q_f32(pa), vcvtq_f32_s32(vld1q_s32(z.add(4 * v))), sc));
                            }
                        }
                    }
                }
            }
        }
    }

    /// out[t * rows + r] = W x_t with the SME kernel (span must be 1024).
    pub fn gemm(packed: &[u8], bin: bool, rows: usize, cols: usize, x: &XSme, nt: usize, out: &mut [f32]) {
        let (nb, ng, ntp) = (cols / QK, rows / ROWS, x.nch * CH);
        assert!(cols % 1024 == 0 && x.kst == cols / 4 && out.len() >= nt * rows);
        let gb = nb * blk_bytes(bin);
        let op = OutPtr(out.as_mut_ptr());
        let op = &op;
        (0..ng).into_par_iter().for_each_init(
            || (vec![0f32; ROWS * ntp], vec![0i8; 8 * KB], vec![0i32; x.nch * 1024]),
            |(acc, wb, zb), g| {
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    imp::group(&packed[g * gb..(g + 1) * gb], bin, nb, x, acc, wb, zb)
                };
                #[cfg(not(target_arch = "aarch64"))]
                unreachable!("{:?}", (wb.len(), zb.len()));
                for i in 0..ROWS {
                    for t in 0..nt {
                        // SAFETY: each (t, r) is written by exactly one group
                        unsafe { *op.0.add(t * rows + g * ROWS + i) = acc[i * ntp + t] };
                    }
                }
            },
        );
    }

    #[cfg(all(test, target_arch = "aarch64"))]
    pub fn decode_fast(blk: &[u8], bin: bool, mrow: &[i8; 16], out: &mut [i8]) {
        unsafe { imp::decode(blk, bin, mrow, out) }
    }
}

struct OutPtr(*mut f32);
unsafe impl Sync for OutPtr {}
unsafe impl Send for OutPtr {}

/// Is the SMMLA path available (aarch64 with i8mm)?
pub fn available() -> bool {
    crate::quant::use_mmla()
}

/// out[t * rows + r] = W x_t for all tokens of `x`. `packed`: TL layout of a rows x cols matrix.
pub fn gemm(packed: &[u8], bin: bool, rows: usize, cols: usize, x: &XPairs, out: &mut [f32]) {
    let (nb, ng, nt, tp2) = (cols / QK, rows / ROWS, x.nt, x.ntp / 2);
    assert!(x.nb == nb && out.len() >= nt * rows && cols % x.span == 0);
    let gb = nb * blk_bytes(bin);
    let op = OutPtr(out.as_mut_ptr());
    let op = &op;
    let bps = x.span / QK;
    (0..ng).into_par_iter().for_each_init(
        || (vec![0f32; 8 * tp2 * 4], vec![0i8; bps * WP]),
        |(acc, wp), g| {
            let grp = &packed[g * gb..(g + 1) * gb];
            #[cfg(target_arch = "aarch64")]
            if available() {
                unsafe { neon::group(grp, bin, nb, x, acc, wp) };
            } else {
                group_ref(grp, bin, nb, x, acc);
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let _ = &wp;
                group_ref(grp, bin, nb, x, acc);
            }
            for rp in 0..8 {
                for tp in 0..tp2 {
                    for lane in 0..4 {
                        let t = 2 * tp + lane % 2;
                        if t < nt {
                            let r = g * ROWS + 2 * rp + lane / 2;
                            // SAFETY: each (t, r) is written by exactly one group
                            unsafe { *op.0.add(t * rows + r) = acc[(rp * tp2 + tp) * 4 + lane] };
                        }
                    }
                }
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tl::{repack, tests::rnd_ptq};

    fn xs_for(nt: usize, cols: usize, span: usize) -> (Vec<i8>, Vec<f32>) {
        let mut q = vec![0i8; nt * cols];
        let mut s = vec![0f32; nt * cols / span];
        for t in 0..nt {
            let xf: Vec<f32> = (0..cols).map(|i| ((((i + 17 * t) * 7919) % 1013) as f32 - 506.0) / 91.0).collect();
            quantize127(&xf, &mut q[t * cols..(t + 1) * cols], &mut s[t * cols / span..(t + 1) * cols / span], span);
        }
        (q, s)
    }

    #[test]
    fn decode_neon_matches_ref() {
        let (rows, cols) = (32, 2 * QK);
        let (ptq, _) = rnd_ptq(rows, cols, 5);
        let packed = repack(&ptq, rows, cols);
        let mrow: [i8; 16] = std::array::from_fn(|r| 90 + 2 * r as i8);
        for blk in packed.chunks_exact(BLOCK_BYTES) {
            let (mut a, mut b) = (vec![0i8; WP], vec![1i8; WP]);
            decode_ref(blk, false, &mrow, &mut a);
            #[cfg(target_arch = "aarch64")]
            unsafe {
                neon::decode(blk, false, &mrow, &mut b)
            };
            #[cfg(not(target_arch = "aarch64"))]
            decode_ref(blk, false, &mrow, &mut b);
            assert_eq!(a, b);
        }
    }

    /// Exact per-128 reference: Σ_b d_rb · s_tb · Σ trit·q (activations quantized per 128).
    fn want_exact(ptq: &[u8], trits: &[i8], q: &[i8], s: &[f32], rows: usize, cols: usize, nt: usize) -> Vec<f32> {
        let nb = cols / QK;
        let mut out = vec![0f32; nt * rows];
        for t in 0..nt {
            for r in 0..rows {
                for b in 0..nb {
                    let d = crate::gguf::f16_to_f32(u16::from_le_bytes([ptq[(r * nb + b) * 28 + 26], ptq[(r * nb + b) * 28 + 27]]));
                    let dot: i32 = (0..QK).map(|k| trits[r * cols + b * QK + k] as i32 * q[t * cols + b * QK + k] as i32).sum();
                    out[t * rows + r] += dot as f32 * d * s[t * nb + b];
                }
            }
        }
        out
    }

    #[test]
    fn gemm_span128_is_exact() {
        let (rows, cols) = (48, 3 * QK);
        let (ptq, trits) = rnd_ptq(rows, cols, 11);
        let packed = repack(&ptq, rows, cols);
        for nt in [1, 7, 8, 13, 24] {
            let (q, s) = xs_for(nt, cols, QK);
            let x = XPairs::pack(&q, &s, nt, cols, QK);
            let mut out = vec![0f32; nt * rows];
            gemm(&packed, false, rows, cols, &x, &mut out);
            let want = want_exact(&ptq, &trits, &q, &s, rows, cols, nt);
            for i in 0..out.len() {
                assert!((out[i] - want[i]).abs() <= 1e-4 * want[i].abs().max(1.0), "nt {nt} {i}: {} vs {}", out[i], want[i]);
            }
        }
    }

    #[test]
    fn gemm_span1024_neon_matches_ref_and_is_close() {
        let (rows, cols) = (32, 2048);
        let (ptq, trits) = rnd_ptq(rows, cols, 23);
        let packed = repack(&ptq, rows, cols);
        let nt = 10;
        let (q, s) = xs_for(nt, cols, 1024);
        let x = XPairs::pack(&q, &s, nt, cols, 1024);
        let mut out = vec![0f32; nt * rows];
        gemm(&packed, false, rows, cols, &x, &mut out);
        // same arithmetic in scalar code
        let nb = cols / QK;
        let gb = nb * BLOCK_BYTES;
        let tp2 = x.ntp / 2;
        let mut acc = vec![0f32; 8 * tp2 * 4];
        for g in 0..rows / ROWS {
            group_ref(&packed[g * gb..(g + 1) * gb], false, nb, &x, &mut acc);
            for rp in 0..8 {
                for tp in 0..tp2 {
                    for lane in 0..4 {
                        let t = 2 * tp + lane % 2;
                        if t < nt {
                            let r = g * ROWS + 2 * rp + lane / 2;
                            let (a, b) = (out[t * rows + r], acc[(rp * tp2 + tp) * 4 + lane]);
                            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{a} vs {b}");
                        }
                    }
                }
            }
        }
        // vs exact float weights and activations: only the scale folding + coarser activation scale
        let xf: Vec<Vec<f32>> = (0..nt).map(|t| (0..cols).map(|i| ((((i + 17 * t) * 7919) % 1013) as f32 - 506.0) / 91.0).collect()).collect();
        let (mut num, mut den) = (0f64, 0f64);
        for t in 0..nt {
            for r in 0..rows {
                let mut w = 0f64;
                for b in 0..nb {
                    let d = crate::gguf::f16_to_f32(u16::from_le_bytes([ptq[(r * nb + b) * 28 + 26], ptq[(r * nb + b) * 28 + 27]])) as f64;
                    for k in 0..QK {
                        w += d * trits[r * cols + b * QK + k] as f64 * xf[t][b * QK + k] as f64;
                    }
                }
                num += (out[t * rows + r] as f64 - w).powi(2);
                den += w * w;
            }
        }
        // rnd_ptq scales vary 5x within a span (real models: ~±15%), so this is a loose bound
        assert!((num / den).sqrt() < 0.03, "rel rms {}", (num / den).sqrt());
    }

    #[test]
    fn sme_decode_matches_ref() {
        let (rows, cols) = (32, 2 * QK);
        let (ptq, _) = rnd_ptq(rows, cols, 7);
        let packed = repack(&ptq, rows, cols);
        let mrow: [i8; 16] = std::array::from_fn(|r| 80 + 3 * r as i8);
        for blk in packed.chunks_exact(BLOCK_BYTES) {
            let (mut a, mut b) = (vec![0i8; QK * 16], vec![1i8; QK * 16]);
            sme::decode_ref(blk, false, &mrow, &mut a);
            #[cfg(target_arch = "aarch64")]
            sme::decode_fast(blk, false, &mrow, &mut b);
            #[cfg(not(target_arch = "aarch64"))]
            sme::decode_ref(blk, false, &mrow, &mut b);
            assert_eq!(a, b);
        }
    }

    #[test]
    fn sme_gemm_matches_smmla() {
        if !sme::available() {
            return;
        }
        let (rows, cols) = (48, 3072);
        let (ptq, _) = rnd_ptq(rows, cols, 29);
        let packed = repack(&ptq, rows, cols);
        for nt in [1, 17, 64, 100, 130] {
            let (q, s) = xs_for(nt, cols, 1024);
            let mut want = vec![0f32; nt * rows];
            gemm(&packed, false, rows, cols, &XPairs::pack(&q, &s, nt, cols, 1024), &mut want);
            let mut got = vec![0f32; nt * rows];
            sme::gemm(&packed, false, rows, cols, &sme::XSme::pack(&q, &s, nt, cols, 1024), nt, &mut got);
            for i in 0..got.len() {
                assert!((got[i] - want[i]).abs() <= 1e-5 * want[i].abs().max(1.0), "nt {nt} {i}: {} vs {}", got[i], want[i]);
            }
        }
    }

    /// cargo test --release gemm_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn gemm_speed() {
        use crate::tl::{matmul_tok, table8_block, TABLE8_BYTES, TRIPLES, X8_MAX};
        let (rows, cols) = (17408, 5120);
        let (ptq, _) = rnd_ptq(rows, cols, 3);
        let packed = repack(&ptq, rows, cols);
        let nb = cols / QK;
        for nt in [16, 32, 64, 128] {
            let sp = span(cols);
            let (q, s) = xs_for(nt, cols, sp);
            let mut out = vec![0f32; nt * rows];
            let x = XPairs::pack(&q, &s, nt, cols, sp);
            gemm(&packed, false, rows, cols, &x, &mut out);
            let t0 = std::time::Instant::now();
            let reps = 5;
            for _ in 0..reps {
                let x = XPairs::pack(&q, &s, nt, cols, sp);
                gemm(&packed, false, rows, cols, &x, &mut out);
            }
            let e = t0.elapsed().as_secs_f64() / reps as f64;
            println!("smmla gemm (span {sp}) {rows}x{cols} nt={nt}: {:.1} ms = {:.2} ms/token, {:.0} GMAC/s", e * 1e3, e * 1e3 / nt as f64,
                (rows * cols * nt) as f64 / e / 1e9);
        }
        if sme::available() {
            for nt in [64, 128, 256] {
                let (q, s) = xs_for(nt, cols, 1024);
                let mut out = vec![0f32; nt * rows];
                sme::gemm(&packed, false, rows, cols, &sme::XSme::pack(&q, &s, nt, cols, 1024), nt, &mut out);
                let t0 = std::time::Instant::now();
                let reps = 5;
                for _ in 0..reps {
                    let x = sme::XSme::pack(&q, &s, nt, cols, 1024);
                    sme::gemm(&packed, false, rows, cols, &x, nt, &mut out);
                }
                let e = t0.elapsed().as_secs_f64() / reps as f64;
                println!("sme gemm {rows}x{cols} nt={nt}: {:.1} ms = {:.2} ms/token, {:.0} GMAC/s", e * 1e3, e * 1e3 / nt as f64,
                    (rows * cols * nt) as f64 / e / 1e9);
            }
        }
        // TL kernel, 8 tokens per call (what prefill used before)
        let nt = 8;
        let tsize = nb * TRIPLES * TABLE8_BYTES;
        let mut tables = vec![0u8; nt * tsize];
        let mut xs = vec![0f32; nt * nb];
        for t in 0..nt {
            let xf: Vec<f32> = (0..cols).map(|i| ((((i + 17 * t) * 7919) % 1013) as f32 - 506.0) / 91.0).collect();
            let mut xq = crate::qwen35::XQ::new(cols);
            xq.quantize_to(&xf, X8_MAX);
            for b in 0..nb {
                table8_block(&xq.q[b * QK..(b + 1) * QK], &mut tables[t * tsize + b * TRIPLES * TABLE8_BYTES..][..TRIPLES * TABLE8_BYTES]);
            }
            xs[t * nb..(t + 1) * nb].copy_from_slice(&xq.s[..nb]);
        }
        let mut out = vec![0f32; nt * rows];
        let t0 = std::time::Instant::now();
        let reps = 5;
        for _ in 0..reps {
            let mut o: Vec<&mut [f32]> = vec![&mut out[..]];
            matmul_tok(&[(&packed[..], rows)], cols, &tables, tsize, &xs, nt, &mut o);
        }
        let e = t0.elapsed().as_secs_f64() / reps as f64;
        println!("TL kernel {rows}x{cols} nt=8: {:.1} ms = {:.2} ms/token", e * 1e3, e * 1e3 / nt as f64);
    }
}
