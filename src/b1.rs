//! Table-lookup kernel for binary (1-bit, Q1_0) weights: the decode side of the 1-bit Bonsai models.
//!
//! Four binary weights (w0..w3 in {-1, +1}) have 16 combinations: their bits (1 = +1) are the code
//! c = b0 | b1<<1 | b2<<2 | b3<<3. For each quad of activations we precompute the 16 sums
//! Σ (bit k of c ? x_k : -x_k) as int8 (activations quantized to |x| <= 31, so |Σ| <= 124), one
//! 16-byte table, and `vqtbl1q_u8` looks up 16 rows at once with the 4-bit codes as indices.
//! Per 128-value block the sum of 32 lookups stays below 32 · 124 < 32767 (int16 accumulators).
//! By default (`split`) each input is quantized to ~11 bits and run as two int8 halves, so the
//! result matches llama.cpp (KL 0.0001 on 1-bit Bonsai 27B) at ~25% lower decode speed.
//!
//! Packed layout, per group of 16 rows and per 128-value block (288 bytes; 1.125 bits per weight):
//!   16 x 16 B  codes: byte r of vector p = byte p of row r's Q1_0 bits = code(quad 2p) | code(quad 2p+1) << 4
//!   16 x 2 B   f16 block scales of the 16 rows (copied from Q1_0)
//! Q1_0 (ggml): per 128 values an f16 scale d, then 16 bytes, bit j of byte j/8 = value j (1 = +d, 0 = -d).

use crate::qwen35::{XQ, QK};

pub const ROWS: usize = 16;
pub const QUADS: usize = QK / 4; // 32
pub const BLOCK_BYTES: usize = 16 * 16 + ROWS * 2; // 288
pub const SCALE_OFF: usize = 16 * 16;
pub const TABLE_BYTES: usize = 16; // per quad
pub const TBLOCK: usize = QUADS * TABLE_BYTES; // tables of one 128-value block: 512 bytes
pub const X_MAX: f32 = 31.0;
const Q1_BLK: usize = 18;

/// Repack a Q1_0 matrix (rows x cols) into the B1 layout. rows % 16 == 0, cols % 128 == 0.
pub fn repack(q1: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    use rayon::prelude::*;
    let nb = cols / QK;
    let mut out = vec![0u8; rows / ROWS * nb * BLOCK_BYTES];
    out.par_chunks_mut(nb * BLOCK_BYTES).enumerate().for_each(|(g, og)| {
        for b in 0..nb {
            let ob = &mut og[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
            for r in 0..ROWS {
                let row = g * ROWS + r;
                let src = &q1[(row * nb + b) * Q1_BLK..(row * nb + b + 1) * Q1_BLK];
                for p in 0..16 {
                    ob[p * 16 + r] = src[2 + p];
                }
                ob[SCALE_OFF + 2 * r..SCALE_OFF + 2 * r + 2].copy_from_slice(&src[0..2]);
            }
        }
    });
    out
}

/// Weight k (+1 / -1) of code c.
#[inline]
pub(crate) fn bit_weight(c: u8, k: usize) -> i8 {
    if (c >> k) & 1 == 1 { 1 } else { -1 }
}

/// Tables of one 128-value block (TBLOCK bytes): per quad the 16 sums, int8.
pub fn table_block(xb: &[i8], tb: &mut [u8]) {
    assert!(xb.len() == QK && tb.len() == TBLOCK);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: lengths checked; NEON is baseline on aarch64
    unsafe {
        use std::arch::aarch64::*;
        let sv = |k: usize| -> int8x16_t {
            let a: [i8; 16] = std::array::from_fn(|c| bit_weight(c as u8, k));
            vld1q_s8(a.as_ptr())
        };
        let (s0, s1, s2, s3) = (sv(0), sv(1), sv(2), sv(3));
        let o = tb.as_mut_ptr() as *mut i8;
        for q in 0..QUADS {
            let x = |k: usize| vdupq_n_s8(*xb.get_unchecked(4 * q + k));
            let v = vmlaq_s8(vmlaq_s8(vmlaq_s8(vmulq_s8(s0, x(0)), s1, x(1)), s2, x(2)), s3, x(3));
            vst1q_s8(o.add(q * TABLE_BYTES), v);
        }
        return;
    }
    #[allow(unreachable_code)]
    table_block_ref(xb, tb)
}

pub fn table_block_ref(xb: &[i8], tb: &mut [u8]) {
    for q in 0..QUADS {
        for c in 0..16u8 {
            let v: i32 = (0..4).map(|k| bit_weight(c, k) as i32 * xb[4 * q + k] as i32).sum();
            debug_assert!(v.abs() <= 127);
            tb[q * TABLE_BYTES + c as usize] = v as i8 as u8;
        }
    }
}

/// Tables and per-block scales of one activation vector (already rotated, if the model rotates).
pub fn prep(x: &[f32], xq: &mut XQ, tables: &mut [u8], xs: &mut [f32]) {
    let nb = x.len() / QK;
    xq.quantize_to(x, X_MAX);
    for b in 0..nb {
        table_block(&xq.q[b * QK..(b + 1) * QK], &mut tables[b * TBLOCK..(b + 1) * TBLOCK]);
    }
    xs[..nb].copy_from_slice(&xq.s[..nb]);
}

/// Precise input (default; CPURUN_B1_SPLIT=0 = plain int8, |x| <= 31): each 128 values quantized to
/// |q| <= SPLIT_MAX (~11 bits) and split as q = 32·h + l, |h| <= 31, |l| <= 16. The two halves go
/// through the kernel as two "tokens" (weights loaded once for both): out = out_h + out_l, with
/// scales 32·s and s. `tables` gets 2 table sets, `xs` 2 x nb scales (h first, then l).
pub const SPLIT_MAX: f32 = 1000.0;

pub fn split() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("CPURUN_B1_SPLIT").is_ok_and(|v| v == "0"))
}

pub fn prep_split(x: &[f32], tables: &mut [u8], xs: &mut [f32]) {
    let nb = x.len() / QK;
    let (th, tl) = tables[..2 * nb * TBLOCK].split_at_mut(nb * TBLOCK);
    let (sh, sl) = xs[..2 * nb].split_at_mut(nb);
    let (mut h, mut l) = ([0i8; QK], [0i8; QK]);
    for b in 0..nb {
        let xb = &x[b * QK..(b + 1) * QK];
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        let sc = amax / SPLIT_MAX;
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        for k in 0..QK {
            let q = (xb[k] * inv).round().clamp(-SPLIT_MAX, SPLIT_MAX) as i32;
            let hi = ((q as f32) / 32.0).round() as i32;
            h[k] = hi as i8;
            l[k] = (q - 32 * hi) as i8;
        }
        table_block(&h, &mut th[b * TBLOCK..(b + 1) * TBLOCK]);
        table_block(&l, &mut tl[b * TBLOCK..(b + 1) * TBLOCK]);
        sh[b] = 32.0 * sc;
        sl[b] = sc;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn h8_to_f32(v: std::arch::aarch64::uint16x8_t) -> (std::arch::aarch64::float32x4_t, std::arch::aarch64::float32x4_t) {
    use std::arch::aarch64::*;
    let h: float16x8_t = vreinterpretq_f16_u16(v);
    (vcvt_f32_f16(vget_low_f16(h)), vcvt_high_f32_f16(h))
}

/// G groups of 16 rows against T tokens' tables. Per token the arithmetic is the same for any T
/// (results do not depend on the batch).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,fp16")]
unsafe fn groups_tok<const G: usize, const T: usize>(
    groups: [&[u8]; G], tabs: [*const u8; T], xs: [*const f32; T], nb: usize, outp: [*mut f32; T],
) {
    use std::arch::aarch64::*;
    let mut facc = [[[vdupq_n_f32(0.0); 4]; T]; G];
    let lowmask = vdupq_n_u8(0x0f);
    for b in 0..nb {
        let mut acc = [[[vdupq_n_s16(0); 2]; T]; G];
        let gb: [*const u8; G] = std::array::from_fn(|g| groups[g].as_ptr().add(b * BLOCK_BYTES));
        if b + 1 < nb {
            for g in 0..G {
                let p = gb[g].add(BLOCK_BYTES);
                for o in (0..BLOCK_BYTES).step_by(128) {
                    std::arch::asm!("prfm pldl1strm, [{p}]", p = in(reg) p.add(o), options(nostack, readonly, preserves_flags));
                }
            }
        }
        for p in 0..16 {
            let tt: [(uint8x16_t, uint8x16_t); T] = std::array::from_fn(|t| {
                let tb = tabs[t].add(b * TBLOCK + 2 * p * TABLE_BYTES);
                (vld1q_u8(tb), vld1q_u8(tb.add(TABLE_BYTES)))
            });
            for g in 0..G {
                let nib = vld1q_u8(gb[g].add(p * 16));
                let i0 = vandq_u8(nib, lowmask);
                let i1 = vshrq_n_u8::<4>(nib);
                for t in 0..T {
                    let v0 = vreinterpretq_s8_u8(vqtbl1q_u8(tt[t].0, i0));
                    let v1 = vreinterpretq_s8_u8(vqtbl1q_u8(tt[t].1, i1));
                    acc[g][t][0] = vaddq_s16(acc[g][t][0], vaddl_s8(vget_low_s8(v0), vget_low_s8(v1)));
                    acc[g][t][1] = vaddq_s16(acc[g][t][1], vaddl_high_s8(v0, v1));
                }
            }
        }
        for g in 0..G {
            let sc = vld1q_u16_x2(gb[g].add(SCALE_OFF) as *const u16);
            let (d0, d1) = h8_to_f32(sc.0);
            let (d2, d3) = h8_to_f32(sc.1);
            let ds = [d0, d1, d2, d3];
            for t in 0..T {
                let xsb = *xs[t].add(b);
                let iv = [
                    vmovl_s16(vget_low_s16(acc[g][t][0])),
                    vmovl_high_s16(acc[g][t][0]),
                    vmovl_s16(vget_low_s16(acc[g][t][1])),
                    vmovl_high_s16(acc[g][t][1]),
                ];
                for k in 0..4 {
                    facc[g][t][k] = vfmaq_f32(facc[g][t][k], vcvtq_f32_s32(iv[k]), vmulq_n_f32(ds[k], xsb));
                }
            }
        }
    }
    for g in 0..G {
        for t in 0..T {
            for k in 0..4 {
                vst1q_f32(outp[t].add(g * ROWS + 4 * k), facc[g][t][k]);
            }
        }
    }
}

/// Scalar reference of one group against one token's tables (tests, non-aarch64).
#[cfg_attr(all(not(test), target_arch = "aarch64"), allow(dead_code))]
pub fn group_ref(packed: &[u8], tables: &[u8], xs: &[f32], nb: usize, out: &mut [f32]) {
    for r in 0..ROWS {
        let mut f = 0f32;
        for b in 0..nb {
            let ob = &packed[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
            let mut s = 0i32;
            for p in 0..16 {
                let byte = ob[p * 16 + r];
                for (h, c) in [(0, byte & 15), (1, byte >> 4)] {
                    s += tables[b * TBLOCK + (2 * p + h) * TABLE_BYTES + c as usize] as i8 as i32;
                }
            }
            let d = crate::gguf::f16_to_f32(u16::from_le_bytes([ob[SCALE_OFF + 2 * r], ob[SCALE_OFF + 2 * r + 1]]));
            f += s as f32 * d * xs[b];
        }
        out[r] = f;
    }
}

/// Batched matmul, as tl::matmul_tok: `nt` tokens, token t's tables at `tables[t*tsize..]`, scales
/// `xs[t*nb..]`; each output is token-major (`out[t*rows + r]`).
pub fn matmul_tok(mats: &[(&[u8], usize)], cols: usize, tables: &[u8], tsize: usize, xs: &[f32], nt: usize, outs: &mut [&mut [f32]]) {
    let nb = cols / QK;
    let gbytes = nb * BLOCK_BYTES;
    struct Job { m: usize, g0: usize, ng: usize }
    let mut jobs = Vec::new();
    for (m, (_, rows)) in mats.iter().enumerate() {
        let ngr = rows / ROWS;
        let mut g = 0;
        while g < ngr {
            let ng = (ngr - g).min(4);
            jobs.push(Job { m, g0: g, ng });
            g += ng;
        }
    }
    let outp: Vec<usize> = outs.iter_mut().map(|o| o.as_mut_ptr() as usize).collect();
    let gmax = if nt <= 2 { 4 } else { 2 };
    let tmax = if gmax == 4 { 2 } else { 4 };
    crate::spin::par_for(jobs.len(), |jk| {
        let j = &jobs[jk];
        let (packed, rows) = mats[j.m];
        let base = outp[j.m] as *mut f32;
        let mut gi = 0;
        while gi < j.ng {
            let g = j.g0 + gi;
            let gsz = if j.ng - gi >= gmax { gmax } else { 1 };
            let mut t0 = 0;
            while t0 < nt {
                let tn = (nt - t0).min(tmax);
                let grp = |k: usize| &packed[(g + k) * gbytes..(g + k + 1) * gbytes];
                #[cfg(target_arch = "aarch64")]
                {
                    macro_rules! run {
                        ($G:literal, $T:literal) => {{
                            let tabs: [*const u8; $T] = std::array::from_fn(|k| tables[(t0 + k) * tsize..].as_ptr());
                            let xsp: [*const f32; $T] = std::array::from_fn(|k| xs[(t0 + k) * nb..].as_ptr());
                            // SAFETY: disjoint rows per job; pointers stay inside each output (nt x rows)
                            let op: [*mut f32; $T] = std::array::from_fn(|k| unsafe { base.add((t0 + k) * rows + g * ROWS) });
                            let groups: [&[u8]; $G] = std::array::from_fn(|k| grp(k));
                            unsafe { groups_tok::<$G, $T>(groups, tabs, xsp, nb, op) };
                        }};
                    }
                    match (gsz, tn) {
                        (4, 1) => run!(4, 1),
                        (4, _) => run!(4, 2),
                        (2, 1) => run!(2, 1),
                        (2, 2) => run!(2, 2),
                        (2, 3) => run!(2, 3),
                        (2, _) => run!(2, 4),
                        (_, 1) => run!(1, 1),
                        (_, 2) => run!(1, 2),
                        (_, 3) => run!(1, 3),
                        _ => run!(1, 4),
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for k in 0..gsz {
                    for t in t0..t0 + tn {
                        let mut r = [0f32; ROWS];
                        group_ref(grp(k), &tables[t * tsize..], &xs[t * nb..], nb, &mut r);
                        // SAFETY: as above
                        unsafe { std::ptr::copy_nonoverlapping(r.as_ptr(), base.add(t * rows + (g + k) * ROWS), ROWS) };
                    }
                }
                t0 += tn;
            }
            gi += gsz;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random Q1_0 matrix: bytes and the float weights it stands for.
    pub fn rnd_q1(rows: usize, cols: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
        let nb = cols / QK;
        let mut s = seed;
        let mut rnd = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s >> 8
        };
        let mut q1 = vec![0u8; rows * nb * Q1_BLK];
        let mut w = vec![0f32; rows * cols];
        for r in 0..rows {
            for b in 0..nb {
                let blk = &mut q1[(r * nb + b) * Q1_BLK..(r * nb + b + 1) * Q1_BLK];
                // f16 scales 0.0078 .. 0.0156 (exponent fixed, random mantissa)
                let h = 0x2000u16 | (rnd() as u16 & 0x3ff);
                blk[0..2].copy_from_slice(&h.to_le_bytes());
                let d = crate::gguf::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..QK {
                    let bit = rnd() & 1;
                    blk[2 + j / 8] |= (bit as u8) << (j % 8);
                    w[r * cols + b * QK + j] = if bit == 1 { d } else { -d };
                }
            }
        }
        (q1, w)
    }

    /// Prefill GEMM (tlmm, SMMLA and SME2) on the 1-bit layout vs the float weights.
    #[test]
    fn gemm_matches_float() {
        use crate::tlmm::{gemm, quantize127, sme, XPairs};
        let (rows, cols) = (48, 2048);
        let (q1, w) = rnd_q1(rows, cols, 19);
        let packed = repack(&q1, rows, cols);
        for nt in [3, 17, 70] {
            let xf: Vec<f32> = (0..nt * cols).map(|i| ((((i % cols) + 31 * (i / cols)) * 7919 % 1013) as f32 - 506.0) / 91.0).collect();
            for sp in [QK, 1024] {
                let mut q = vec![0i8; nt * cols];
                let mut s = vec![0f32; nt * cols / sp];
                for t in 0..nt {
                    quantize127(&xf[t * cols..(t + 1) * cols], &mut q[t * cols..(t + 1) * cols], &mut s[t * cols / sp..(t + 1) * cols / sp], sp);
                }
                let mut out = vec![0f32; nt * rows];
                gemm(&packed, true, rows, cols, &XPairs::pack(&q, &s, nt, cols, sp), &mut out);
                let mut outs = vec![out];
                if sp == 1024 && sme::available() {
                    let mut o2 = vec![0f32; nt * rows];
                    sme::gemm(&packed, true, rows, cols, &sme::XSme::pack(&q, &s, nt, cols, sp), nt, &mut o2);
                    outs.push(o2);
                }
                for out in &outs {
                    let (mut num, mut den) = (0f64, 0f64);
                    for t in 0..nt {
                        for r in 0..rows {
                            let want: f64 = (0..cols).map(|k| w[r * cols + k] as f64 * xf[t * cols + k] as f64).sum();
                            num += (out[t * rows + r] as f64 - want).powi(2);
                            den += want * want;
                        }
                    }
                    // span 1024 folds block scales into int8 multipliers (scales vary 2x here)
                    let tol = if sp == QK { 0.01 } else { 0.03 };
                    assert!((num / den).sqrt() < tol, "nt {nt} span {sp}: rel rms {}", (num / den).sqrt());
                }
            }
        }
    }

    /// Split input (two pseudo-tokens per token) is far closer to the float result than int8.
    #[test]
    fn split_is_precise() {
        let (rows, cols) = (32, 4 * QK);
        let (q1, w) = rnd_q1(rows, cols, 41);
        let packed = repack(&q1, rows, cols);
        let nb = cols / QK;
        let tsize = nb * TBLOCK;
        let xf: Vec<f32> = (0..cols).map(|i| ((i * 7919 % 1013) as f32 - 506.0) / 91.0).collect();
        let want: Vec<f64> = (0..rows).map(|r| (0..cols).map(|k| w[r * cols + k] as f64 * xf[k] as f64).sum()).collect();
        let err = |out: &[f32]| {
            let num: f64 = (0..rows).map(|r| (out[r] as f64 - want[r]).powi(2)).sum();
            (num / want.iter().map(|v| v * v).sum::<f64>()).sqrt()
        };
        let mut tables = vec![0u8; 2 * tsize];
        let mut xs = vec![0f32; 2 * nb];
        prep_split(&xf, &mut tables, &mut xs);
        let mut o2 = vec![0f32; 2 * rows];
        matmul_tok(&[(&packed[..], rows)], cols, &tables, tsize, &xs, 2, &mut [&mut o2[..]]);
        let split: Vec<f32> = (0..rows).map(|r| o2[r] + o2[rows + r]).collect();
        let mut xq = XQ::new(cols);
        prep(&xf, &mut xq, &mut tables[..tsize], &mut xs[..nb]);
        let mut o1 = vec![0f32; rows];
        matmul_tok(&[(&packed[..], rows)], cols, &tables[..tsize], tsize, &xs[..nb], 1, &mut [&mut o1[..]]);
        let (es, e8) = (err(&split), err(&o1));
        assert!(es < 1e-3 && es * 10.0 < e8, "split {es} vs int8 {e8}");
    }

    #[test]
    fn tables_neon_match_ref() {
        let xb: Vec<i8> = (0..QK).map(|i| ((i * 37 % 63) as i32 - 31) as i8).collect();
        let (mut a, mut b) = (vec![0u8; TBLOCK], vec![1u8; TBLOCK]);
        table_block(&xb, &mut a);
        table_block_ref(&xb, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn matmul_matches_float() {
        let (rows, cols) = (64, 3 * QK);
        let (q1, w) = rnd_q1(rows, cols, 7);
        let packed = repack(&q1, rows, cols);
        let nb = cols / QK;
        for nt in [1, 2, 3, 5] {
            let xf: Vec<Vec<f32>> = (0..nt).map(|t| (0..cols).map(|i| ((((i + 13 * t) * 7919) % 1013) as f32 - 506.0) / 91.0).collect()).collect();
            let tsize = nb * TBLOCK;
            let mut tables = vec![0u8; nt * tsize];
            let mut xs = vec![0f32; nt * nb];
            let mut xq = XQ::new(cols);
            for t in 0..nt {
                prep(&xf[t], &mut xq, &mut tables[t * tsize..(t + 1) * tsize], &mut xs[t * nb..(t + 1) * nb]);
            }
            let mut out = vec![0f32; nt * rows];
            {
                let mut o: Vec<&mut [f32]> = vec![&mut out[..]];
                matmul_tok(&[(&packed[..], rows)], cols, &tables, tsize, &xs, nt, &mut o);
            }
            for t in 0..nt {
                // exact vs the scalar reference on the same tables
                for g in 0..rows / ROWS {
                    let mut r = [0f32; ROWS];
                    group_ref(&packed[g * nb * BLOCK_BYTES..(g + 1) * nb * BLOCK_BYTES], &tables[t * tsize..], &xs[t * nb..], nb, &mut r);
                    for i in 0..ROWS {
                        let a = out[t * rows + g * ROWS + i];
                        assert!((a - r[i]).abs() <= 1e-4 * r[i].abs().max(1.0), "t {t} row {}: {a} vs {}", g * ROWS + i, r[i]);
                    }
                }
                // close to float weights x float activations (activation quantization only)
                let (mut num, mut den) = (0f64, 0f64);
                for r in 0..rows {
                    let want: f64 = (0..cols).map(|k| w[r * cols + k] as f64 * xf[t][k] as f64).sum();
                    num += (out[t * rows + r] as f64 - want).powi(2);
                    den += want * want;
                }
                assert!((num / den).sqrt() < 0.03, "rel rms {}", (num / den).sqrt());
            }
        }
    }
}
