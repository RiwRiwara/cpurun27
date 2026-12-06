//! Table-lookup (TL) kernel for ternary weights, in the spirit of BitNet.cpp's TL kernels.
//!
//! Three ternary weights (w0, w1, w2) have 27 combinations; with c = 9(w0+1) + 3(w1+1) + (w2+1),
//! negating the weights maps c -> 26 - c, so every combination is a sign plus one of 14 "canonical"
//! codes (0..13, 13 = all zero). For each triple of activations we precompute the 14 partial sums
//! Σ w·x (int16) and their negations: a 32-entry table, held as two 32-byte halves (low and high
//! bytes). `vqtbl2q_u8` then looks up 16 rows at once: index = code | sign << 4.
//!
//! Integers are exact (|Σ| <= 44 · 3 · 127 < 32767 per 128-value block), so results equal the
//! reference int8 dot products; only float summation order differs.
//!
//! Packed layout, per group of 16 rows and per 128-value block (480 bytes; 1.875 bits per weight):
//!   22 x 16 B  codes: byte r of pair p = code(row r, triple 2p) | code(row r, triple 2p+1) << 4
//!                     (44 triples; the last covers values 126, 127 and a zero pad, 42-43 are zero pads)
//!    6 x 16 B  signs: byte r of vector k, bit j = sign(row r, triple 8k + j)
//!   16 x 2 B   f16 block scales of the 16 rows (copied from PTQ1_0)

use crate::qwen35::{ptq1_decode, XQ, QK};
use rayon::prelude::*;

pub const ROWS: usize = 16; // rows per group (tbl lanes)
pub const TRIPLES: usize = 44; // per 128-value block (43 needed, padded to an even count)
pub const BLOCK_BYTES: usize = 22 * 16 + 6 * 16 + ROWS * 2; // 480
pub(crate) const SIGN_OFF: usize = 22 * 16;
pub(crate) const SCALE_OFF: usize = SIGN_OFF + 6 * 16;
pub const TABLE_BYTES: usize = 64; // per triple: lo[32], hi[32]
const PTQ_BLK: usize = 28;

/// Canonical code and sign of three trits.
#[inline]
fn code(w: [i8; 3]) -> (u8, u8) {
    let c = 9 * (w[0] + 1) as u8 + 3 * (w[1] + 1) as u8 + (w[2] + 1) as u8;
    if c > 13 {
        (26 - c, 1)
    } else {
        (c, 0)
    }
}

#[inline]
pub(crate) fn code_weights(c: u8) -> [i32; 3] {
    [(c / 9) as i32 - 1, ((c / 3) % 3) as i32 - 1, (c % 3) as i32 - 1]
}

/// Repack a PTQ1_0 matrix (rows x cols) into the TL layout. rows % 16 == 0, cols % 128 == 0.
pub fn repack(ptq: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let nb = cols / QK;
    let mut out = vec![0u8; rows / ROWS * nb * BLOCK_BYTES];
    out.par_chunks_mut(nb * BLOCK_BYTES).enumerate().for_each(|(g, og)| {
        let mut trits = [[0i8; QK]; ROWS];
        for b in 0..nb {
            let ob = &mut og[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
            for r in 0..ROWS {
                let row = g * ROWS + r;
                let src = &ptq[(row * nb + b) * PTQ_BLK..(row * nb + b + 1) * PTQ_BLK];
                ptq1_decode(src, &mut trits[r]);
                ob[SCALE_OFF + 2 * r..SCALE_OFF + 2 * r + 2].copy_from_slice(&src[26..28]);
            }
            for t in 0..TRIPLES {
                for r in 0..ROWS {
                    let w = [0, 1, 2].map(|k| if 3 * t + k < QK { trits[r][3 * t + k] } else { 0 });
                    let (c, s) = code(w);
                    ob[(t / 2) * 16 + r] |= if t % 2 == 0 { c } else { c << 4 };
                    ob[SIGN_OFF + (t / 8) * 16 + r] |= s << (t % 8);
                }
            }
        }
    });
    out
}

/// Lookup tables for one activation vector (per-128 quantized): per block, per triple, 64 bytes.
pub fn build_tables(x: &XQ, cols: usize, out: &mut Vec<u8>) {
    let nb = cols / QK;
    out.resize(nb * TRIPLES * TABLE_BYTES, 0);
    out.chunks_mut(TRIPLES * TABLE_BYTES).enumerate().for_each(|(b, tb)| {
        let xb = &x.q[b * QK..(b + 1) * QK];
        for t in 0..TRIPLES {
            let xv = [0, 1, 2].map(|k| if 3 * t + k < QK { xb[3 * t + k] as i32 } else { 0 });
            let e = &mut tb[t * TABLE_BYTES..(t + 1) * TABLE_BYTES];
            e.fill(0);
            for c in 0..14u8 {
                let w = code_weights(c);
                let v = w[0] * xv[0] + w[1] * xv[1] + w[2] * xv[2];
                let (p, n) = (v as i16 as u16, (-v) as i16 as u16);
                e[c as usize] = p as u8;
                e[32 + c as usize] = (p >> 8) as u8;
                e[16 + c as usize] = n as u8;
                e[32 + 16 + c as usize] = (n >> 8) as u8;
            }
        }
    });
}

/// int8 tables (activations quantized to |x| <= 42 so |Σ| <= 126): per block, per triple, 32 bytes
/// (entries 0..13 positive, 16..29 negated). One `tbl` per triple, no byte interleaving.
pub const TABLE8_BYTES: usize = 32;
pub const X8_MAX: f32 = 42.0;

/// Blocks ahead to prefetch in the decode kernel (CPURUN_PF; 0 = hardware prefetch only). Mac M6: 1 block
/// streamed 133 GB/s vs 124 without, decode 15.4-15.6 vs 15.3 tok/s.
fn prefetch_blocks() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CPURUN_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

pub fn build_tables8(x: &XQ, cols: usize, out: &mut Vec<u8>) {
    let nb = cols / QK;
    out.resize(nb * TRIPLES * TABLE8_BYTES, 0);
    out.chunks_mut(TRIPLES * TABLE8_BYTES).enumerate().for_each(|(b, tb)| {
        table8_block(&x.q[b * QK..(b + 1) * QK], tb);
    });
}

/// int8 tables of one 128-value block (TRIPLES * TABLE8_BYTES bytes): per triple, the 14 code
/// sums w·x in bytes 0..14 and their negations in 16..30.
pub fn table8_block(xb: &[i8], tb: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: lengths checked; NEON is baseline on aarch64
    unsafe {
        use std::arch::aarch64::*;
        assert!(xb.len() == QK && tb.len() == TRIPLES * TABLE8_BYTES);
        // weight k of code c, lanes 14/15 zero
        let col = |k: usize| -> int8x16_t {
            let a: [i8; 16] = std::array::from_fn(|c| if c < 14 { code_weights(c as u8)[k] as i8 } else { 0 });
            vld1q_s8(a.as_ptr())
        };
        let (w0, w1, w2) = (col(0), col(1), col(2));
        let o = tb.as_mut_ptr() as *mut i8;
        for t in 0..TRIPLES {
            let xv = |k: usize| if 3 * t + k < QK { *xb.get_unchecked(3 * t + k) } else { 0 };
            let v = vmlaq_s8(vmlaq_s8(vmulq_s8(w0, vdupq_n_s8(xv(0))), w1, vdupq_n_s8(xv(1))), w2, vdupq_n_s8(xv(2)));
            vst1q_s8(o.add(t * TABLE8_BYTES), v);
            vst1q_s8(o.add(t * TABLE8_BYTES + 16), vnegq_s8(v));
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        for t in 0..TRIPLES {
            let xv = [0, 1, 2].map(|k| if 3 * t + k < QK { xb[3 * t + k] as i32 } else { 0 });
            let e = &mut tb[t * TABLE8_BYTES..(t + 1) * TABLE8_BYTES];
            e.fill(0);
            for c in 0..14u8 {
                let w = code_weights(c);
                let v = w[0] * xv[0] + w[1] * xv[1] + w[2] * xv[2];
                debug_assert!(v.abs() <= 127);
                e[c as usize] = v as i8 as u8;
                e[16 + c as usize] = (-v) as i8 as u8;
            }
        }
    }
}

/// Scalar reference of table8_block (tests).
#[cfg(test)]
fn table8_block_ref(xb: &[i8], tb: &mut [u8]) {
    for t in 0..TRIPLES {
        let xv = [0, 1, 2].map(|k| if 3 * t + k < QK { xb[3 * t + k] as i32 } else { 0 });
        let e = &mut tb[t * TABLE8_BYTES..(t + 1) * TABLE8_BYTES];
        e.fill(0);
        for c in 0..14u8 {
            let w = code_weights(c);
            let v = w[0] * xv[0] + w[1] * xv[1] + w[2] * xv[2];
            e[c as usize] = v as i8 as u8;
            e[16 + c as usize] = (-v) as i8 as u8;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn groups_neon8<const G: usize>(groups: [&[u8]; G], tables: &[u8], xs: &[f32], nb: usize, out: &mut [f32]) {
    use std::arch::aarch64::*;
    let mut facc = [[vdupq_n_f32(0.0); 4]; G];
    let lowmask = vdupq_n_u8(0x0f);
    let sixteen = vdupq_n_u8(16);
    for b in 0..nb {
        let mut acc = [[vdupq_n_s16(0); 2]; G];
        let tb = tables.as_ptr().add(b * TRIPLES * TABLE8_BYTES);
        let gb: [*const u8; G] = std::array::from_fn(|g| groups[g].as_ptr().add(b * BLOCK_BYTES));
        for p in 0..TRIPLES / 2 {
            let t0 = vld1q_u8_x2(tb.add(2 * p * TABLE8_BYTES));
            let t1 = vld1q_u8_x2(tb.add((2 * p + 1) * TABLE8_BYTES));
            let bit0 = vdupq_n_u8(1 << ((2 * p) % 8));
            let bit1 = vdupq_n_u8(1 << ((2 * p + 1) % 8));
            for g in 0..G {
                let nib = vld1q_u8(gb[g].add(p * 16));
                let sv = vld1q_u8(gb[g].add(SIGN_OFF + (2 * p / 8) * 16));
                // code + 16·sign: mask (0 / 0xFF) times 16 subtracted = +16 mod 256
                let i0 = vmlsq_u8(vandq_u8(nib, lowmask), vtstq_u8(sv, bit0), sixteen);
                let i1 = vmlsq_u8(vshrq_n_u8::<4>(nib), vtstq_u8(sv, bit1), sixteen);
                let v0 = vreinterpretq_s8_u8(vqtbl2q_u8(t0, i0));
                let v1 = vreinterpretq_s8_u8(vqtbl2q_u8(t1, i1));
                acc[g][0] = vaddq_s16(acc[g][0], vaddl_s8(vget_low_s8(v0), vget_low_s8(v1)));
                acc[g][1] = vaddq_s16(acc[g][1], vaddl_high_s8(v0, v1));
            }
        }
        let xsb = xs[b];
        for g in 0..G {
            let sc = vld1q_u16_x2(gb[g].add(SCALE_OFF) as *const u16);
            let (d0, d1) = h8_to_f32(sc.0);
            let (d2, d3) = h8_to_f32(sc.1);
            let ds = [d0, d1, d2, d3];
            let iv = [
                vmovl_s16(vget_low_s16(acc[g][0])),
                vmovl_high_s16(acc[g][0]),
                vmovl_s16(vget_low_s16(acc[g][1])),
                vmovl_high_s16(acc[g][1]),
            ];
            for k in 0..4 {
                facc[g][k] = vfmaq_f32(facc[g][k], vcvtq_f32_s32(iv[k]), vmulq_n_f32(ds[k], xsb));
            }
        }
    }
    for g in 0..G {
        for k in 0..4 {
            vst1q_f32(out.as_mut_ptr().add(g * ROWS + 4 * k), facc[g][k]);
        }
    }
}

/// out = W x with int8 tables (`build_tables8`, x quantized with `quantize_to(x, X8_MAX)`).
pub fn matmul8(packed: &[u8], rows: usize, cols: usize, tables: &[u8], x: &XQ, out: &mut [f32]) {
    let nb = cols / QK;
    let gbytes = nb * BLOCK_BYTES;
    const G: usize = 4;
    let xs = &x.s[..nb];
    out[..rows].par_chunks_mut(G * ROWS).enumerate().for_each(|(ci, o)| {
        let g0 = ci * G;
        let ng = o.len() / ROWS;
        #[cfg(target_arch = "aarch64")]
        {
            if ng == G {
                let groups: [&[u8]; G] = std::array::from_fn(|g| &packed[(g0 + g) * gbytes..(g0 + g + 1) * gbytes]);
                // SAFETY: NEON always present on aarch64; slices cover nb blocks
                unsafe { groups_neon8::<G>(groups, tables, xs, nb, o) };
                return;
            }
            for g in 0..ng {
                let gp = &packed[(g0 + g) * gbytes..(g0 + g + 1) * gbytes];
                // SAFETY: as above
                unsafe { groups_neon8::<1>([gp], tables, xs, nb, &mut o[g * ROWS..(g + 1) * ROWS]) };
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for g in 0..ng {
            let gp = &packed[(g0 + g) * gbytes..(g0 + g + 1) * gbytes];
            #[cfg(target_arch = "x86_64")]
            if x86::available() {
                // SAFETY: AVX2/FMA/F16C present; tables and scales cover nb blocks, 16 outputs
                unsafe { x86::group_tok::<1>(gp, [tables.as_ptr()], [xs.as_ptr()], nb, [o[g * ROWS..].as_mut_ptr()]) };
                continue;
            }
            let mut r = [0f32; ROWS];
            group_ref(gp, x, nb, &mut r);
            o[g * ROWS..(g + 1) * ROWS].copy_from_slice(&r);
        }
    });
}

/// x86-64 kernel (AVX2 + FMA + F16C, chosen at run time): the NEON `tbl` lookup becomes `pshufb`,
/// two triples per 256-bit register (one per 128-bit lane), same int8 tables and int16 block sums.
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    pub fn available() -> bool {
        static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *F.get_or_init(|| {
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
                && !std::env::var("CPURUN_NO_AVX2").is_ok_and(|v| v == "1")
        })
    }

    /// One 16-row group against T tokens: outs[u][0..16] = rows of the product for token u.
    /// tabs[u]: token u's tables (`table8_block` layout, nb blocks), xs[u]: its per-block scales.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn group_tok<const T: usize>(g: &[u8], tabs: [*const u8; T], xs: [*const f32; T], nb: usize, outs: [*mut f32; T]) {
        debug_assert!(g.len() >= nb * BLOCK_BYTES);
        let lo4 = _mm256_set1_epi8(0x0f);
        let mut facc = [[_mm256_setzero_ps(); 2]; T];
        for b in 0..nb {
            let ob = g.as_ptr().add(b * BLOCK_BYTES);
            let mut acc = [_mm256_setzero_si256(); T];
            for k in 0..TRIPLES / 2 {
                // codes of triples 2k (low nibbles) and 2k+1 (high nibbles), 16 rows each
                let cv = _mm_loadu_si128(ob.add(k * 16) as *const __m128i);
                let cw = _mm256_set_m128i(_mm_srli_epi16(cv, 4), cv);
                let idx = _mm256_and_si256(cw, lo4);
                // sign bits: byte r of group (t/8), bit t%8; both triples share the byte vector
                let t0 = 2 * k;
                let sv = _mm_loadu_si128(ob.add(SIGN_OFF + (t0 / 8) * 16) as *const __m128i);
                let sw = _mm256_set_m128i(sv, sv);
                let bit = _mm256_set_m128i(_mm_set1_epi8((1u8 << ((t0 + 1) % 8)) as i8), _mm_set1_epi8((1u8 << (t0 % 8)) as i8));
                let neg = _mm256_cmpeq_epi8(_mm256_and_si256(sw, bit), bit);
                for u in 0..T {
                    let tp = tabs[u].add((b * TRIPLES + t0) * TABLE8_BYTES);
                    let tab = _mm256_set_m128i(_mm_loadu_si128(tp.add(TABLE8_BYTES) as *const __m128i), _mm_loadu_si128(tp as *const __m128i));
                    let v = _mm256_shuffle_epi8(tab, idx);
                    let v = _mm256_sub_epi8(_mm256_xor_si256(v, neg), neg); // negate where the sign bit is set
                    let s = _mm256_add_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(v)), _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1)));
                    acc[u] = _mm256_add_epi16(acc[u], s);
                }
            }
            let d0 = _mm256_cvtph_ps(_mm_loadu_si128(ob.add(SCALE_OFF) as *const __m128i));
            let d1 = _mm256_cvtph_ps(_mm_loadu_si128(ob.add(SCALE_OFF + 16) as *const __m128i));
            for u in 0..T {
                let x = _mm256_set1_ps(*xs[u].add(b));
                let a0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc[u])));
                let a1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc[u], 1)));
                facc[u][0] = _mm256_fmadd_ps(a0, _mm256_mul_ps(d0, x), facc[u][0]);
                facc[u][1] = _mm256_fmadd_ps(a1, _mm256_mul_ps(d1, x), facc[u][1]);
            }
        }
        for u in 0..T {
            _mm256_storeu_ps(outs[u], facc[u][0]);
            _mm256_storeu_ps(outs[u].add(8), facc[u][1]);
        }
    }
}

/// Several tokens at once (batched prefill / speculative verify), int8 tables: indices are decoded
/// once per weight load and looked up in every token's tables. Per token the arithmetic and its order
/// are exactly those of `groups_neon8`, so results are bit-identical to one token at a time.
/// `tabs[t]` = tables of token t, `xs[t]` = its per-block scales, `outp[t]` = its output (16·G rows).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn groups_neon8_tok<const G: usize, const T: usize>(
    groups: [&[u8]; G], tabs: [*const u8; T], xs: [*const f32; T], nb: usize, outp: [*mut f32; T],
) {
    use std::arch::aarch64::*;
    let mut facc = [[[vdupq_n_f32(0.0); 4]; T]; G];
    let lowmask = vdupq_n_u8(0x0f);
    let sixteen = vdupq_n_u8(16);
    let pf = prefetch_blocks();
    for b in 0..nb {
        let mut acc = [[[vdupq_n_s16(0); 2]; T]; G];
        let gb: [*const u8; G] = std::array::from_fn(|g| groups[g].as_ptr().add(b * BLOCK_BYTES));
        if pf > 0 && b + pf < nb {
            // software prefetch: many weight streams run at once (G per thread x 12 threads)
            for g in 0..G {
                let p = gb[g].add(pf * BLOCK_BYTES);
                for o in (0..BLOCK_BYTES).step_by(128) {
                    std::arch::asm!("prfm pldl1strm, [{p}]", p = in(reg) p.add(o), options(nostack, readonly, preserves_flags));
                }
            }
        }
        for p in 0..TRIPLES / 2 {
            let bit0 = vdupq_n_u8(1 << ((2 * p) % 8));
            let bit1 = vdupq_n_u8(1 << ((2 * p + 1) % 8));
            // this pair's tables for every token, loaded once for all G groups
            let tt: [(uint8x16x2_t, uint8x16x2_t); T] = std::array::from_fn(|t| {
                let tb = tabs[t].add(b * TRIPLES * TABLE8_BYTES);
                (vld1q_u8_x2(tb.add(2 * p * TABLE8_BYTES)), vld1q_u8_x2(tb.add((2 * p + 1) * TABLE8_BYTES)))
            });
            for g in 0..G {
                let nib = vld1q_u8(gb[g].add(p * 16));
                let sv = vld1q_u8(gb[g].add(SIGN_OFF + (2 * p / 8) * 16));
                let i0 = vmlsq_u8(vandq_u8(nib, lowmask), vtstq_u8(sv, bit0), sixteen);
                let i1 = vmlsq_u8(vshrq_n_u8::<4>(nib), vtstq_u8(sv, bit1), sixteen);
                for t in 0..T {
                    let (t0, t1) = tt[t];
                    let v0 = vreinterpretq_s8_u8(vqtbl2q_u8(t0, i0));
                    let v1 = vreinterpretq_s8_u8(vqtbl2q_u8(t1, i1));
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

/// Batched int8-table matmul: `nt` tokens, token t's tables at `tables[t*tsize..]`, scales
/// `xs[t*nb..]`; each output is token-major (`out[t*rows + r]`). Same dispatch as `matmul_multi`.
pub fn matmul_tok(mats: &[(&[u8], usize)], cols: usize, tables: &[u8], tsize: usize, xs: &[f32], nt: usize, outs: &mut [&mut [f32]]) {
    let nb = cols / QK;
    let gbytes = nb * BLOCK_BYTES;
    // 64-row jobs: (matrix, first group, groups); outputs are written through raw pointers
    // because each job touches its rows in every token's row block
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
    // tile shape: 4 groups x up to 2 tokens, 2 groups x up to 4, or single groups (register budget)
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
                macro_rules! run {
                    ($G:literal, $T:literal) => {{
                        let tabs: [*const u8; $T] = std::array::from_fn(|k| tables[(t0 + k) * tsize..].as_ptr());
                        let xsp: [*const f32; $T] = std::array::from_fn(|k| xs[(t0 + k) * nb..].as_ptr());
                        // SAFETY: disjoint rows per job; pointers stay inside each output (nt x rows)
                        let op: [*mut f32; $T] = std::array::from_fn(|k| unsafe { base.add((t0 + k) * rows + g * ROWS) });
                        let groups: [&[u8]; $G] = std::array::from_fn(|k| grp(k));
                        #[cfg(target_arch = "aarch64")]
                        unsafe {
                            groups_neon8_tok::<$G, $T>(groups, tabs, xsp, nb, op)
                        };
                        #[cfg(target_arch = "x86_64")]
                        let simd = x86::available();
                        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                        let simd = false;
                        #[cfg(target_arch = "x86_64")]
                        if simd {
                            for (k, grp) in groups.iter().enumerate() {
                                // SAFETY: AVX2/FMA/F16C present; row block k of each token's output
                                unsafe { x86::group_tok::<$T>(grp, tabs, xsp, nb, std::array::from_fn(|u| op[u].add(k * ROWS))) };
                            }
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        if !simd {
                        for (k, grp) in groups.iter().enumerate() {
                            for u in 0..$T {
                                // SAFETY: tables/scales of token t0+u (nb blocks); output row block as above
                                unsafe {
                                    let tab = std::slice::from_raw_parts(tabs[u], tsize);
                                    let x = std::slice::from_raw_parts(xsp[u], nb);
                                    let o = std::slice::from_raw_parts_mut(op[u].add(k * ROWS), ROWS);
                                    group_tab_ref(grp, tab, x, nb, o);
                                }
                            }
                        }
                        }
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
                t0 += tn;
            }
            gi += gsz;
        }
    });
}

/// Reference: dot products of one 16-row group against the activations, from the packed layout.
#[cfg_attr(not(test), allow(dead_code))]
pub fn group_ref(packed: &[u8], x: &XQ, nb: usize, out: &mut [f32; ROWS]) {
    *out = [0.0; ROWS];
    for b in 0..nb {
        let ob = &packed[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
        let xb = &x.q[b * QK..(b + 1) * QK];
        for r in 0..ROWS {
            let mut s = 0i32;
            for t in 0..TRIPLES {
                let byte = ob[(t / 2) * 16 + r];
                let c = if t % 2 == 0 { byte & 15 } else { byte >> 4 };
                let neg = (ob[SIGN_OFF + (t / 8) * 16 + r] >> (t % 8)) & 1 == 1;
                let w = code_weights(c);
                for k in 0..3 {
                    if 3 * t + k < QK {
                        let v = w[k] * xb[3 * t + k] as i32;
                        s += if neg { -v } else { v };
                    }
                }
            }
            let d = crate::gguf::f16_to_f32(u16::from_le_bytes([ob[SCALE_OFF + 2 * r], ob[SCALE_OFF + 2 * r + 1]]));
            out[r] += s as f32 * d * x.s[b];
        }
    }
}

/// Portable form of the int8-table kernel (non-ARM builds): one 16-row group against one token's
/// tables (`table8_block` layout) and per-block scales; out[r] = row r of the product.
#[cfg_attr(all(not(test), target_arch = "aarch64"), allow(dead_code))]
pub fn group_tab_ref(packed: &[u8], tab: &[u8], xs: &[f32], nb: usize, out: &mut [f32]) {
    for (r, o) in out[..ROWS].iter_mut().enumerate() {
        let mut acc = 0f32;
        for b in 0..nb {
            let ob = &packed[b * BLOCK_BYTES..(b + 1) * BLOCK_BYTES];
            let tb = &tab[b * TRIPLES * TABLE8_BYTES..(b + 1) * TRIPLES * TABLE8_BYTES];
            let mut s = 0i32;
            for t in 0..TRIPLES {
                let byte = ob[(t / 2) * 16 + r];
                let c = (if t % 2 == 0 { byte & 15 } else { byte >> 4 }) as usize;
                let neg = ((ob[SIGN_OFF + (t / 8) * 16 + r] >> (t % 8)) & 1) as usize;
                s += tb[t * TABLE8_BYTES + 16 * neg + c] as i8 as i32;
            }
            let d = crate::gguf::f16_to_f32(u16::from_le_bytes([ob[SCALE_OFF + 2 * r], ob[SCALE_OFF + 2 * r + 1]]));
            acc += s as f32 * d * xs[b];
        }
        *o = acc;
    }
}

/// f16 x8 -> f32 x4 x2 (FCVTL / FCVTL2: base ARMv8 SIMD, no fp16 extension needed).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn h8_to_f32(v: std::arch::aarch64::uint16x8_t) -> (std::arch::aarch64::float32x4_t, std::arch::aarch64::float32x4_t) {
    let (lo, hi);
    std::arch::asm!("fcvtl {l:v}.4s, {i:v}.4h", "fcvtl2 {h:v}.4s, {i:v}.8h", i = in(vreg) v, l = out(vreg) lo, h = out(vreg) hi,
        options(pure, nomem, nostack));
    (lo, hi)
}

/// NEON kernel: G groups of 16 rows (G * 16 outputs) against prebuilt tables.
/// `groups[g]` = packed bytes of group g (nb blocks), `tables` from `build_tables`, `xs` = per-block
/// activation scales.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn groups_neon<const G: usize>(groups: [&[u8]; G], tables: &[u8], xs: &[f32], nb: usize, out: &mut [f32]) {
    use std::arch::aarch64::*;
    let mut facc = [[vdupq_n_f32(0.0); 4]; G];
    let lowmask = vdupq_n_u8(0x0f);
    let sixteen = vdupq_n_u8(0x10);
    for b in 0..nb {
        let mut acc = [[vdupq_n_s16(0); 2]; G];
        let tb = tables.as_ptr().add(b * TRIPLES * TABLE_BYTES);
        let gb: [*const u8; G] = std::array::from_fn(|g| groups[g].as_ptr().add(b * BLOCK_BYTES));
        for p in 0..TRIPLES / 2 {
            let t0 = tb.add(2 * p * TABLE_BYTES);
            let t1 = t0.add(TABLE_BYTES);
            let (l0, h0) = (vld1q_u8_x2(t0), vld1q_u8_x2(t0.add(32)));
            let (l1, h1) = (vld1q_u8_x2(t1), vld1q_u8_x2(t1.add(32)));
            let bit0 = vdupq_n_u8(1 << ((2 * p) % 8));
            let bit1 = vdupq_n_u8(1 << ((2 * p + 1) % 8));
            for g in 0..G {
                let nib = vld1q_u8(gb[g].add(p * 16));
                let sv = vld1q_u8(gb[g].add(SIGN_OFF + (2 * p / 8) * 16));
                let i0 = vorrq_u8(vandq_u8(nib, lowmask), vandq_u8(vtstq_u8(sv, bit0), sixteen));
                let i1 = vorrq_u8(vshrq_n_u8::<4>(nib), vandq_u8(vtstq_u8(sv, bit1), sixteen));
                let (lo0, hi0) = (vqtbl2q_u8(l0, i0), vqtbl2q_u8(h0, i0));
                let (lo1, hi1) = (vqtbl2q_u8(l1, i1), vqtbl2q_u8(h1, i1));
                // interleave low/high bytes -> int16 lanes (rows 0-7, rows 8-15)
                let a = vaddq_s16(vreinterpretq_s16_u8(vzip1q_u8(lo0, hi0)), vreinterpretq_s16_u8(vzip1q_u8(lo1, hi1)));
                let c = vaddq_s16(vreinterpretq_s16_u8(vzip2q_u8(lo0, hi0)), vreinterpretq_s16_u8(vzip2q_u8(lo1, hi1)));
                acc[g][0] = vaddq_s16(acc[g][0], a);
                acc[g][1] = vaddq_s16(acc[g][1], c);
            }
        }
        let xsb = xs[b];
        for g in 0..G {
            let sc = vld1q_u16_x2(gb[g].add(SCALE_OFF) as *const u16);
            let (d0, d1) = h8_to_f32(sc.0);
            let (d2, d3) = h8_to_f32(sc.1);
            let ds = [d0, d1, d2, d3];
            let iv = [
                vmovl_s16(vget_low_s16(acc[g][0])),
                vmovl_high_s16(acc[g][0]),
                vmovl_s16(vget_low_s16(acc[g][1])),
                vmovl_high_s16(acc[g][1]),
            ];
            for k in 0..4 {
                facc[g][k] = vfmaq_f32(facc[g][k], vcvtq_f32_s32(iv[k]), vmulq_n_f32(ds[k], xsb));
            }
        }
    }
    for g in 0..G {
        for k in 0..4 {
            vst1q_f32(out.as_mut_ptr().add(g * ROWS + 4 * k), facc[g][k]);
        }
    }
}

/// out = W x for a TL-packed matrix; `tables`/`xs` describe x.
pub fn matmul(packed: &[u8], rows: usize, cols: usize, tables: &[u8], x: &XQ, out: &mut [f32]) {
    let nb = cols / QK;
    let gbytes = nb * BLOCK_BYTES;
    const G: usize = 4;
    let xs = &x.s[..nb];
    out[..rows].par_chunks_mut(G * ROWS).enumerate().for_each(|(ci, o)| {
        let g0 = ci * G;
        let ng = o.len() / ROWS;
        #[cfg(target_arch = "aarch64")]
        if ng == G {
            let groups: [&[u8]; G] = std::array::from_fn(|g| &packed[(g0 + g) * gbytes..(g0 + g + 1) * gbytes]);
            // SAFETY: NEON is always present on aarch64; slices cover nb blocks
            unsafe { groups_neon::<G>(groups, tables, xs, nb, o) };
            return;
        }
        for g in 0..ng {
            let gp = &packed[(g0 + g) * gbytes..(g0 + g + 1) * gbytes];
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: as above
                unsafe { groups_neon::<1>([gp], tables, xs, nb, &mut o[g * ROWS..(g + 1) * ROWS]) };
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let mut r = [0f32; ROWS];
                group_ref(gp, x, nb, &mut r);
                o[g * ROWS..(g + 1) * ROWS].copy_from_slice(&r);
            }
        }
    });
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn rnd_ptq(rows: usize, cols: usize, seed: u32) -> (Vec<u8>, Vec<i8>) {
        // valid PTQ1_0 bytes via the encoder in qwen35 tests is private; build from random trits here
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) % 3) as i8 - 1
        };
        let nb = cols / QK;
        let mut data = vec![0u8; rows * nb * PTQ_BLK];
        let mut all = vec![0i8; rows * cols];
        for r in 0..rows {
            for b in 0..nb {
                let t: [i8; QK] = std::array::from_fn(|_| next());
                all[r * cols + b * QK..r * cols + (b + 1) * QK].copy_from_slice(&t);
                let blk = crate::qwen35::ptq1_encode(&t, 0.03125 * (1 + (r + b) % 5) as f32);
                data[(r * nb + b) * PTQ_BLK..(r * nb + b + 1) * PTQ_BLK].copy_from_slice(&blk);
            }
        }
        (data, all)
    }

    #[test]
    fn tl_matches_reference() {
        let (rows, cols) = (80, 3 * QK); // 5 groups: one chunk of 4 + a single group
        let (ptq, _) = rnd_ptq(rows, cols, 99);
        let packed = repack(&ptq, rows, cols);
        let xf: Vec<f32> = (0..cols).map(|i| ((i * 73 % 251) as f32 - 125.0) / 17.0).collect();
        let mut x = XQ::new(cols);
        x.quantize(&xf);
        let mut tables = Vec::new();
        build_tables(&x, cols, &mut tables);
        let mut out = vec![0f32; rows];
        matmul(&packed, rows, cols, &tables, &x, &mut out);
        let nb = cols / QK;
        for g in 0..rows / ROWS {
            let mut r = [0f32; ROWS];
            group_ref(&packed[g * nb * BLOCK_BYTES..(g + 1) * nb * BLOCK_BYTES], &x, nb, &mut r);
            for k in 0..ROWS {
                let row = g * ROWS + k;
                // and against the PTQ1_0 reference on the original bytes
                let want = crate::qwen35::row_ref128_pub(&ptq[row * nb * PTQ_BLK..(row + 1) * nb * PTQ_BLK], &x);
                assert!((r[k] - want).abs() <= 1e-4 * want.abs().max(1.0), "ref row {row}: {} vs {want}", r[k]);
                assert!((out[row] - want).abs() <= 1e-4 * want.abs().max(1.0), "neon row {row}: {} vs {want}", out[row]);
            }
        }
    }

    #[test]
    fn tl8_matches_reference() {
        let (rows, cols) = (80, 3 * QK);
        let (ptq, _) = rnd_ptq(rows, cols, 41);
        let packed = repack(&ptq, rows, cols);
        let xf: Vec<f32> = (0..cols).map(|i| ((i * 73 % 251) as f32 - 125.0) / 17.0).collect();
        let mut x = XQ::new(cols);
        x.quantize_to(&xf, X8_MAX);
        let mut tables = Vec::new();
        build_tables8(&x, cols, &mut tables);
        let mut out = vec![0f32; rows];
        matmul8(&packed, rows, cols, &tables, &x, &mut out);
        let nb = cols / QK;
        for row in 0..rows {
            let want = crate::qwen35::row_ref128_pub(&ptq[row * nb * PTQ_BLK..(row + 1) * nb * PTQ_BLK], &x);
            assert!((out[row] - want).abs() <= 1e-4 * want.abs().max(1.0), "row {row}: {} vs {want}", out[row]);
        }
    }

    #[test]
    fn table8_neon_matches_scalar() {
        for seed in 0..20i32 {
            let xb: Vec<i8> = (0..QK as i32).map(|i| ((i * 37 + seed * 11) % 85 - 42) as i8).collect();
            let (mut a, mut b) = (vec![1u8; TRIPLES * TABLE8_BYTES], vec![2u8; TRIPLES * TABLE8_BYTES]);
            table8_block(&xb, &mut a);
            table8_block_ref(&xb, &mut b);
            assert_eq!(a, b);
        }
    }

    #[test]
    fn tl8_tokens_bit_identical() {
        let (rows, cols) = (176, 2 * QK); // 11 groups: tiles of 4/2 and single groups
        let (ptq, _) = rnd_ptq(rows, cols, 77);
        let packed = repack(&ptq, rows, cols);
        let nb = cols / QK;
        let tsize = nb * TRIPLES * TABLE8_BYTES;
        for nt in 1..=6 {
            let mut tables = vec![0u8; nt * tsize];
            let mut xs = vec![0f32; nt * nb];
            let mut want = vec![0f32; nt * rows];
            for t in 0..nt {
                let xf: Vec<f32> = (0..cols).map(|i| (((i + 31 * t) * 73 % 251) as f32 - 125.0) / 17.0).collect();
                let mut x = XQ::new(cols);
                x.quantize_to(&xf, X8_MAX);
                let mut tb = Vec::new();
                build_tables8(&x, cols, &mut tb);
                tables[t * tsize..(t + 1) * tsize].copy_from_slice(&tb);
                xs[t * nb..(t + 1) * nb].copy_from_slice(&x.s[..nb]);
                let mut o = vec![0f32; rows];
                matmul8(&packed, rows, cols, &tb, &x, &mut o);
                want[t * rows..(t + 1) * rows].copy_from_slice(&o);
            }
            let mut got = vec![0f32; nt * rows];
            matmul_tok(&[(&packed[..], rows)], cols, &tables, tsize, &xs, nt, &mut [&mut got[..]]);
            for i in 0..nt * rows {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "nt {nt} index {i}: {} vs {}", got[i], want[i]);
            }
            // the portable kernel (non-ARM builds) gives the same sums
            for t in 0..nt {
                for g in 0..rows / ROWS {
                    let mut o = [0f32; ROWS];
                    group_tab_ref(&packed[g * nb * BLOCK_BYTES..(g + 1) * nb * BLOCK_BYTES], &tables[t * tsize..(t + 1) * tsize], &xs[t * nb..(t + 1) * nb], nb, &mut o);
                    for r in 0..ROWS {
                        let w = got[t * rows + g * ROWS + r];
                        assert!((o[r] - w).abs() <= 1e-5 * w.abs().max(1.0), "portable nt {nt} t {t} row {}: {} vs {w}", g * ROWS + r, o[r]);
                    }
                }
            }
        }
    }

    /// cargo test --release tl_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn tl_speed() {
        let rows: usize = std::env::var("KROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
        let cols = 5120;
        let (ptq, _) = rnd_ptq(rows, cols, 5);
        let packed = repack(&ptq, rows, cols);
        let xf: Vec<f32> = (0..cols).map(|i| ((i * 73 % 251) as f32 - 125.0) / 17.0).collect();
        let mut x = XQ::new(cols);
        x.quantize(&xf);
        let mut tables = Vec::new();
        let mut out = vec![0f32; rows];
        for _ in 0..2 {
            let t = std::time::Instant::now();
            for _ in 0..20 {
                build_tables(&x, cols, &mut tables);
                matmul(&packed, rows, cols, &tables, &x, &mut out);
            }
            let e = t.elapsed().as_secs_f64();
            let mut x8 = XQ::new(cols);
            x8.quantize_to(&xf, X8_MAX);
            let t8 = std::time::Instant::now();
            for _ in 0..20 {
                build_tables8(&x8, cols, &mut tables);
                matmul8(&packed, rows, cols, &tables, &x8, &mut out);
            }
            let e8 = t8.elapsed().as_secs_f64();
            let t2 = std::time::Instant::now();
            for _ in 0..20 {
                out.par_iter_mut().enumerate().for_each(|(r, o)| *o = crate::qwen35::row_ref128_fast(&ptq[r * 40 * 28..(r + 1) * 40 * 28], &x));
            }
            let e2 = t2.elapsed().as_secs_f64();
            let n = (20 * rows * cols) as f64;
            println!("TL8 {:.1} G weights/s", (20 * rows * cols) as f64 / e8 / 1e9);
            let tsize = (cols / QK) * TRIPLES * TABLE8_BYTES;
            {
                let big = 17408;
                let xf2: Vec<f32> = (0..big).map(|i| ((i * 73 % 251) as f32 - 125.0) / 17.0).collect();
                let mut xb = XQ::new(big);
                let t = std::time::Instant::now();
                for _ in 0..100 {
                    xb.quantize_to(&xf2, X8_MAX);
                    build_tables8(&xb, big, &mut tables);
                }
                println!("  quantize + build_tables8 (17408 cols): {:.3} ms", t.elapsed().as_secs_f64() * 10.0);
            }
            build_tables8(&x8, cols, &mut tables);
            for nt in 1..=4usize {
                let tb: Vec<u8> = (0..nt).flat_map(|_| tables.iter().copied()).collect();
                let xs: Vec<f32> = (0..nt).flat_map(|_| x8.s[..cols / QK].iter().copied()).collect();
                let mut o = vec![0f32; nt * rows];
                let t = std::time::Instant::now();
                for _ in 0..20 {
                    matmul_tok(&[(&packed[..], rows)], cols, &tb, tsize, &xs, nt, &mut [&mut o[..]]);
                }
                let e = t.elapsed().as_secs_f64() / 20.0;
                println!("  matmul_tok nt={nt}: {:.2} ms per call ({:.2}x of nt=1 cost per call)", e * 1e3, e);
            }
            println!("TL {:.1} G weights/s | PTQ1 v3 {:.1} G weights/s | {} threads", n / e / 1e9, n / e2 / 1e9, rayon::current_num_threads());
        }
    }

    /// What limits decode? cargo test --release probe_decode -- --ignored --nocapture
    /// Memory bandwidth, TL kernel with weights hot in cache vs streamed from DRAM (like real decode),
    /// and the cost of one rayon fork-join (decode does ~300 per token).
    #[test]
    #[ignore]
    fn probe_decode() {
        use std::hint::black_box;
        // 1. DRAM read bandwidth, all threads
        let buf = vec![1u64; 1 << 27]; // 1 GiB
        let mut best = 0f64;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let s: u64 = buf.par_chunks(1 << 16).map(|c| c.iter().fold(0u64, |a, &b| a.wrapping_add(b))).sum();
            black_box(s);
            best = best.max((buf.len() * 8) as f64 / t.elapsed().as_secs_f64() / 1e9);
        }
        println!("DRAM read bandwidth (all threads): {best:.0} GB/s");
        drop(buf);
        // 2. TL8 matmul: one 17408x5120 matrix (16.7 MB packed) hot, vs 48 different copies (800 MB) streamed
        let (rows, cols) = (17408, 5120);
        let (ptq, _) = rnd_ptq(rows, cols, 5);
        let packed = repack(&ptq, rows, cols);
        let xf: Vec<f32> = (0..cols).map(|i| ((i * 73 % 251) as f32 - 125.0) / 17.0).collect();
        let mut x = XQ::new(cols);
        x.quantize_to(&xf, X8_MAX);
        let mut tables = Vec::new();
        build_tables8(&x, cols, &mut tables);
        let mut out = vec![0f32; rows];
        let tsize = (cols / QK) * TRIPLES * TABLE8_BYTES;
        let xs = x.s[..cols / QK].to_vec();
        // the decode path: matmul_tok with one token
        let run = |pk: &[u8], out: &mut Vec<f32>| {
            let mut o: Vec<&mut [f32]> = vec![&mut out[..]];
            matmul_tok(&[(pk, rows)], cols, &tables, tsize, &xs, 1, &mut o);
        };
        let copies: Vec<Vec<u8>> = (0..48).map(|_| packed.clone()).collect();
        let bytes = packed.len() as f64;
        for _ in 0..2 {
            let t = std::time::Instant::now();
            for _ in 0..48 {
                run(&packed, &mut out);
            }
            let hot = t.elapsed().as_secs_f64() / 48.0;
            let t = std::time::Instant::now();
            for c in &copies {
                run(c, &mut out);
            }
            let cold = t.elapsed().as_secs_f64() / 48.0;
            println!("TL8 17408x5120: hot {:.0} us ({:.0} GB/s of weights) | streamed {:.0} us ({:.0} GB/s) -> {}",
                hot * 1e6, bytes / hot / 1e9, cold * 1e6, bytes / cold / 1e9,
                if cold > 1.3 * hot { "memory-bound" } else { "compute-bound" });
        }
        drop(copies);
        // 3. fork-join cost (empty parallel loop over the pool)
        let n = rayon::current_num_threads();
        for _ in 0..2 {
            let reps = 20000;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                (0..n).into_par_iter().for_each(|i| {
                    black_box(i);
                });
            }
            let fj = t.elapsed().as_secs_f64() / reps as f64;
            // with a pause between (decode does small serial work between parallel calls; threads may sleep)
            let t = std::time::Instant::now();
            let reps2 = 2000;
            for _ in 0..reps2 {
                let s = std::time::Instant::now();
                while s.elapsed().as_micros() < 50 {}
                (0..n).into_par_iter().for_each(|i| {
                    black_box(i);
                });
            }
            let fj2 = t.elapsed().as_secs_f64() / reps2 as f64 - 50e-6;
            println!("rayon fork-join ({n} threads): back-to-back {:.1} us | after 50 us serial work {:.1} us", fj * 1e6, fj2 * 1e6);
        }
        // 4. full decode estimate: total TL weights 6.0 GB
        println!("note: real decode streams ~6.0 GB of TL weights per token (64 layers)");
    }
}
