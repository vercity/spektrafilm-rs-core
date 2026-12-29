//! Dyadic anti-alias reduction and reconstruction for very long PSF tails.
//! A tent of width 2d evaluates a level directly from the full plane (two
//! offset boxes). Thus a level needs no full-size copy or intermediate stack.
use rayon::prelude::*;
use spektrafilm_math::precision::{Scalar, from_f64, to_f64};

use super::workspace;

// The smallest reduced sigma is half this value. Keep enough samples across
// a standard deviation for linear reconstruction, without large f32 poles.
pub(super) const THRESHOLD: f64 = 32.0;

struct Axis {
    step: usize,
    count: usize, // includes one left/top IIR seed
    first: f64,
}

impl Axis {
    fn new(length: usize, step: usize) -> Self {
        // The reference forward recurrence starts at the first sample. Its
        // reverse sweep starts at the *last forward result*, not at the last
        // input. Three causal poles on the coarse grid remove ~3(d-1)/2
        // pixels of forward delay. Anchor the last center there; at the
        // other end, include a center just outside [0,n) for interpolation.
        let last = (length - 1) as f64 - 1.5 * (step - 1) as f64;
        let spans = (last / step as f64).ceil().max(0.) as usize;
        Self {
            step,
            count: spans + 2,
            first: last - (spans * step) as f64,
        }
    }

    fn start(&self, i: usize) -> isize {
        (self.first + 0.5) as isize + (i * self.step) as isize - self.step as isize
    }

    fn interpolation(&self, i: usize) -> (usize, usize, Scalar) {
        let z = (i as f64 - self.first) / self.step as f64;
        let a = (1 + z as usize).min(self.count - 1);
        (a, (a + 1).min(self.count - 1), from_f64(z.fract()))
    }
}

// Evaluate the Young–van Vliet fit at most two levels finer. Squaring each
// of the three poles advances by two samples. The elementary symmetric
// polynomials below do this without solving for the complex roots, keeping
// both the response shape and a safe distance from the f32 instability.
fn coefficients(sigma: f64, step: usize) -> [f64; 4] {
    let scale = step.min(4);
    let q = 0.98711 * (scale as f64 * sigma) - 0.96330;
    let q2 = q * q;
    let q3 = q2 * q;
    let denominator = 1.57825 + 2.44413 * q + 1.4281 * q2 + 0.422205 * q3;
    let x = (2.44413 * q + 2.85619 * q2 + 1.26661 * q3) / denominator;
    let y = -(1.4281 * q2 + 1.26661 * q3) / denominator;
    let z = 0.422205 * q3 / denominator;
    let (mut b, mut c, mut d) = (x, y, z);
    for _ in 0..scale.ilog2() {
        (b, c, d) = (b * b + 2. * c, 2. * b * d - c * c, d * d);
    }
    [1. - b - c - d, b, c, d]
}

// Only the recursive state needs f64. The storage remains a single Scalar
// channel. In each direction replicate the first sample of that sweep.
fn smooth(line: &mut [Scalar], [a, b, c, d]: [f64; 4]) {
    let mut state = [to_f64(line[0]); 3];
    for value in &mut *line {
        let next = a * to_f64(*value) + b * state[0] + c * state[1] + d * state[2];
        state = [next, state[0], state[1]];
        *value = from_f64(next);
    }
    state = [to_f64(*line.last().unwrap()); 3];
    for value in line.iter_mut().rev() {
        let next = a * to_f64(*value) + b * state[0] + c * state[1] + d * state[2];
        state = [next, state[0], state[1]];
        *value = from_f64(next);
    }
}

pub(super) struct Level<'a> {
    x: Axis,
    y: Axis,
    data: &'a [Scalar],
}

pub(super) fn build<'a>(
    input: &[Scalar],
    width: usize,
    height: usize,
    sigma: f64,
    scratch: &'a mut Vec<Scalar>,
) -> Level<'a> {
    let mut step = 2;
    while sigma / step as f64 >= THRESHOLD && step < 16384 {
        step *= 2;
    }
    let x = Axis::new(width, step);
    let y = Axis::new(height, step);
    let stride = x.count;
    let n = stride * y.count;
    let m = (stride * height).max(n);
    let (tmp, data) = workspace(scratch, m + n).split_at_mut(m);
    // d=2 gives [1,3,3,1]/8. The sum is one and the weights are dyadic.
    let taps: Vec<_> = (0..2 * step)
        .map(|i| {
            let unit = 1 + 2 * i.min(2 * step - 1 - i);
            from_f64(unit as f64 / (2 * step * step) as f64)
        })
        .collect();
    tmp[..stride * height]
        .par_chunks_exact_mut(stride)
        .zip(input.par_chunks_exact(width))
        .for_each(|(dst, src)| {
            // Preserve the actual first sample for the recursive border:
            // replacing it with a block mean creates a visible broad fringe.
            dst[0] = src[0];
            for (i, value) in dst[1..].iter_mut().enumerate() {
                let start = x.start(i);
                let mut sum = 0.;
                if start >= 0 && start as usize + taps.len() <= width {
                    let samples = &src[start as usize..][..taps.len()];
                    for (&a, &k) in samples.iter().zip(&taps) {
                        sum += a * k;
                    }
                } else {
                    for (j, &weight) in taps.iter().enumerate() {
                        let ix = (start + j as isize).clamp(0, width as isize - 1);
                        sum += src[ix as usize] * weight;
                    }
                }
                *value = sum;
            }
        });

    let params = coefficients(sigma / step as f64, step);
    data.par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(i, row)| {
            if i == 0 {
                row.copy_from_slice(&tmp[..stride]);
            } else {
                row.fill(0.);
                let start = y.start(i - 1);
                for (j, &weight) in taps.iter().enumerate() {
                    let iy = (start + j as isize).clamp(0, height as isize - 1);
                    let samples = &tmp[iy as usize * stride..][..stride];
                    for (a, &b) in row.iter_mut().zip(samples) {
                        *a += b * weight;
                    }
                }
            }
            smooth(row, params);
        });
    // Recycle the half-width workspace for vertical recurrences.
    tmp[..n]
        .par_chunks_exact_mut(y.count)
        .enumerate()
        .for_each(|(i, col)| {
            for (j, v) in col.iter_mut().enumerate() {
                *v = data[j * stride + i];
            }
            smooth(col, params);
        });
    data.par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(j, row)| {
            for (i, v) in row.iter_mut().enumerate() {
                *v = tmp[i * y.count + j];
            }
        });
    Level { x, y, data }
}

impl Level<'_> {
    pub(super) fn reconstruct(&self, plane: &mut [Scalar], width: usize, weight: Option<Scalar>) {
        // The same global coordinates are used across all worker partitions.
        // Linear interpolation cannot overshoot either sample.
        let indices: Vec<_> = (0..width).map(|i| self.x.interpolation(i)).collect();
        plane.par_chunks_exact_mut(width).enumerate().for_each_init(
            || vec![0.; self.x.count],
            |row, (j, out)| {
                let (a, b, fraction) = self.y.interpolation(j);
                let u = &self.data[a * self.x.count..][..self.x.count];
                let v = &self.data[b * self.x.count..][..self.x.count];
                for ((z, &lo), &hi) in row.iter_mut().zip(u).zip(v) {
                    *z = lo + fraction * (hi - lo);
                }
                for (out, &(i, k, t)) in out.iter_mut().zip(&indices) {
                    let sample = row[i] + t * (row[k] - row[i]);
                    match weight {
                        Some(w) => *out += sample * w,
                        None => *out = sample,
                    }
                }
            },
        );
    }
}
