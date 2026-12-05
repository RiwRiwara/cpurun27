//! Math kernels. M0 keeps everything in plain f32 so it is easy to verify.
//! Later milestones add `neon.rs` with hand-written NEON / quantized kernels,
//! and these functions stay as the reference implementation.

use rayon::prelude::*;

/// Dot product with 8 independent accumulators.
/// A plain `iter().map().sum()` is a serial dependency chain that the compiler
/// will not vectorize for floats; 8 accumulators let LLVM use NEON lanes.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f32; 8];
    let ca = a.chunks_exact(8);
    let cb = b.chunks_exact(8);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        sum += x * y;
    }
    sum
}

/// xout(d) = W(d, n) @ x(n). W is row-major: row i is W[i*n .. (i+1)*n].
/// This is the hot loop of decoding: every weight is read once per token,
/// so decode speed is bounded by memory bandwidth.
pub fn matmul(xout: &mut [f32], x: &[f32], w: &[f32], n: usize) {
    debug_assert_eq!(w.len(), xout.len() * n);
    xout.par_iter_mut()
        .enumerate()
        .with_min_len(64)
        .for_each(|(i, o)| *o = dot(&w[i * n..(i + 1) * n], x));
}

/// o = w * x / rms(x)
pub fn rmsnorm(o: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps;
    let inv = 1.0 / ss.sqrt();
    for ((o, &x), &w) in o.iter_mut().zip(x).zip(w) {
        *o = w * (inv * x);
    }
}

/// x = w * x / rms(x), in place (used for per-head QK-norm)
pub fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps;
    let inv = 1.0 / ss.sqrt();
    for (x, &w) in x.iter_mut().zip(w) {
        *x = w * (inv * *x);
    }
}

/// In-place numerically stable softmax.
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_naive() {
        let a: Vec<f32> = (0..37).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..37).map(|i| 1.0 - i as f32 * 0.25).collect();
        let naive: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot(&a, &b) - naive).abs() < 1e-3);
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut x = vec![1.0, 2.0, 3.0, -4.0];
        softmax(&mut x);
        assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}
