//! Version-two spatial kernels. The reference renderer stays in diffusion and
//! couplers. One channel at a time: source, weighted sum, reusable workspace.
mod pyramid;

use rayon::prelude::*;
use spektrafilm_math::{
    gaussian::{EXPONENTIAL_GAUSSIAN_FIT, gaussian_blur_channel_iir_in_place},
    image::ImageBuf,
    precision::{Scalar, from_f32, from_f64, to_f64},
};

fn workspace(work: &mut Vec<Scalar>, n: usize) -> &mut [Scalar] {
    if work.len() < n {
        work.reserve_exact(n - work.len());
        work.resize(n, 0.);
    }
    &mut work[..n]
}

fn reflect(i: isize, n: usize) -> usize {
    let p = i.rem_euclid(2 * n as isize) as usize;
    p.min(2 * n - 1 - p)
}

// The same taps, order of accumulation, and reflected FIR border as v1.
// Loop over taps outside the contiguous span so the inner loops vectorize.
pub(crate) fn fir(input: &[Scalar], dest: &mut [Scalar], w: usize, h: usize, sigma: Scalar) {
    let radius = (3. * sigma + 0.5) as usize;
    if radius == 0 {
        dest.copy_from_slice(input);
        return;
    }
    let mut taps = vec![0.; 2 * radius + 1];
    let s2 = 2. * sigma * sigma;
    for (i, k) in taps.iter_mut().enumerate() {
        let x = i as Scalar - radius as Scalar;
        *k = (-x * x / s2).exp();
    }
    let sum: Scalar = taps.iter().sum();
    for v in &mut taps {
        *v /= sum;
    }
    dest.par_chunks_exact_mut(w).enumerate().for_each_init(
        || vec![0.; w + 2 * radius],
        |row, (j, dst)| {
            let inner = &mut row[radius..][..w];
            inner.fill(0.);
            for (i, &k) in taps.iter().enumerate() {
                let y = reflect((j + i) as isize - radius as isize, h);
                let src = &input[y * w..][..w];
                for (v, &a) in inner.iter_mut().zip(src) {
                    *v += a * k;
                }
            }
            for i in 0..radius {
                row[i] = row[radius + reflect(i as isize - radius as isize, w)];
                row[w + radius + i] = row[radius + reflect((w + i) as isize, w)];
            }
            dst.fill(0.);
            for (i, &k) in taps.iter().enumerate() {
                for (v, &a) in dst.iter_mut().zip(&row[i..][..w]) {
                    *v += a * k;
                }
            }
        },
    );
}

#[derive(Clone, Copy)]
struct Grid {
    w: u32,
    h: u32,
}

impl Grid {
    fn blur(self, plane: &mut [Scalar], sigma: Scalar, work: &mut Vec<Scalar>) {
        if plane.is_empty() || 3. * sigma + 0.5 < 1. {
            return;
        }
        let (w, h) = (self.w as usize, self.h as usize);
        if to_f64(sigma) >= pyramid::THRESHOLD {
            let level = pyramid::build(plane, w, h, to_f64(sigma), work);
            level.reconstruct(plane, w, None);
        } else if sigma >= 3. {
            gaussian_blur_channel_iir_in_place(plane, self.w, self.h, sigma);
        } else {
            let tmp = workspace(work, plane.len());
            fir(plane, tmp, w, h, sigma);
            plane.copy_from_slice(tmp);
        }
    }

    // All components see the original unblurred plane, never the previous
    // component. Accumulate in the reference order for deterministic results.
    fn weighted(
        self,
        plane: &[Scalar],
        sum: &mut [Scalar],
        work: &mut Vec<Scalar>,
        components: impl IntoIterator<Item = (f64, f64)>,
    ) {
        let (w, h) = (self.w as usize, self.h as usize);
        sum.fill(0.);
        for (weight, sigma) in components {
            let weight = from_f64(weight);
            if weight == 0. {
                continue;
            }
            let sigma = from_f64(sigma);
            if to_f64(sigma) >= pyramid::THRESHOLD {
                pyramid::build(plane, w, h, to_f64(sigma), work).reconstruct(sum, w, Some(weight));
            } else {
                let tmp = workspace(work, plane.len());
                if sigma < 3. {
                    fir(plane, tmp, w, h, sigma);
                } else {
                    tmp.copy_from_slice(plane);
                    gaussian_blur_channel_iir_in_place(tmp, self.w, self.h, sigma);
                }
                sum.par_iter_mut()
                    .zip(tmp.par_iter())
                    .for_each(|(s, &v)| *s += weight * v);
            }
        }
    }

    fn mix(
        self,
        plane: &mut [Scalar],
        sum: &mut [Scalar],
        work: &mut Vec<Scalar>,
        sigma: f64,
        lambda: f64,
        tail_weight: f64,
    ) {
        let weight = from_f64(tail_weight);
        if weight > 0. {
            self.weighted(
                plane,
                sum,
                work,
                EXPONENTIAL_GAUSSIAN_FIT.map(|(amp, ratio)| (amp, ratio * lambda)),
            );
        }
        if weight < 1. {
            self.blur(plane, from_f64(sigma), work);
        }
        if weight > 0. {
            let k = 1. - weight;
            plane
                .par_iter_mut()
                .zip(sum.par_iter())
                .for_each(|(v, &t)| *v = k * *v + weight * t);
        }
    }
}

pub fn gaussian(plane: &mut [Scalar], width: u32, height: u32, sigma: f32) {
    assert_eq!(plane.len(), width as usize * height as usize);
    Grid {
        w: width,
        h: height,
    }
    .blur(plane, from_f32(sigma), &mut Vec::new());
}

pub fn inhibit(
    plane: &mut [Scalar],
    width: u32,
    height: u32,
    core_px: f32,
    tail_px: f32,
    tail_weight: f64,
) {
    assert_eq!(plane.len(), width as usize * height as usize);
    if core_px <= 0.0 || plane.is_empty() {
        return;
    }
    let mut sum = if tail_weight > 0. {
        vec![0.; plane.len()]
    } else {
        Vec::new()
    };
    Grid {
        w: width,
        h: height,
    }
    .mix(
        plane,
        &mut sum,
        &mut Vec::with_capacity(plane.len()),
        core_px.into(),
        tail_px.into(),
        tail_weight,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn halation(
    image: &mut ImageBuf,
    pixel_size_um: f32,
    scatter_amount: f64,
    scatter_spatial_scale: f64,
    scatter_core_um: [f64; 3],
    scatter_tail_um: [f64; 3],
    scatter_tail_weight: [f64; 3],
    halation_amount: f64,
    halation_spatial_scale: f64,
    halation_strength: [f64; 3],
    halation_first_sigma_um: [f64; 3],
    halation_n_bounces: u32,
    halation_bounce_decay: f64,
    halation_renormalize: bool,
) {
    let grid = Grid {
        w: image.width,
        h: image.height,
    };
    let px = f64::from(pixel_size_um);
    let core = scatter_core_um.map(|s| s * scatter_spatial_scale / px);
    let tail = scatter_tail_um.map(|s| s * scatter_spatial_scale / px);
    let scatter = scatter_amount > 0. && core.iter().chain(&tail).any(|&s| s > 0.);
    let amplitude = halation_strength.map(|s| s * halation_amount);
    let first = halation_first_sigma_um.map(|s| s * halation_spatial_scale / px);
    let bounce = halation_n_bounces > 0
        && amplitude.iter().any(|&v| v > 0.)
        && first.iter().any(|&s| s > 0.);
    if image.data.is_empty() || !(scatter || bounce) {
        return;
    }
    let mut decay: Vec<_> = (0..halation_n_bounces)
        .map(|k| halation_bounce_decay.powi(k as i32))
        .collect();
    let norm: f64 = decay.iter().sum();
    for v in &mut decay {
        *v /= norm;
    }

    let mut plane = vec![0.; image.pixel_count()];
    let mut sum = vec![0.; image.pixel_count()];
    let mut work = Vec::with_capacity(image.pixel_count());
    for c in 0..3 {
        let reflect = bounce && amplitude[c] != 0.;
        if !scatter && !reflect {
            continue;
        }
        plane
            .par_iter_mut()
            .zip(image.data.par_chunks_exact(3))
            .for_each(|(v, rgb)| *v = rgb[c]);
        if scatter {
            grid.mix(
                &mut plane,
                &mut sum,
                &mut work,
                core[c].max(1e-6),
                tail[c].max(1e-6),
                scatter_tail_weight[c],
            );
            let sa = from_f64(scatter_amount);
            if sa != 1. {
                plane
                    .par_iter_mut()
                    .zip(image.data.par_chunks_exact(3))
                    .for_each(|(v, rgb)| *v = (1. - sa) * rgb[c] + sa * *v);
            }
        }
        if reflect && first[c] > 0. {
            grid.weighted(
                &plane,
                &mut sum,
                &mut work,
                decay
                    .iter()
                    .enumerate()
                    .map(|(k, &weight)| (weight, (first[c] * ((k as f64) + 1.).sqrt()).max(1e-6))),
            );
        }
        let a = from_f64(amplitude[c]);
        image
            .data
            .par_chunks_exact_mut(3)
            .zip(plane.par_iter())
            .zip(sum.par_iter())
            .for_each(|((rgb, &src), &blur)| {
                rgb[c] = if !reflect {
                    src
                } else if first[c] <= 0. {
                    if halation_renormalize {
                        src
                    } else {
                        src * (1. + a)
                    }
                } else {
                    let value = src + a * blur;
                    if halation_renormalize {
                        value / (1. + a)
                    } else {
                        value
                    }
                };
            });
    }
}

#[cfg(test)]
mod tests;
