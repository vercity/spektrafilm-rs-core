//! Multiscale evaluation of the *discrete* exponential lens PSF.
//!
//! A radial exponential is a positive scale mixture of separable Gaussians:
//! exp(-r/λ) = sqrt(2/π) ∫ exp(-r²/(2σ²) - σ²/(2λ²)) σ/λ d(log σ).
//! A shared log grid lets us merge the nine family components *before*
//! convolution. Preserve the centre sample and normalize over the original
//! square support, including subpixel kernels and the image-dependent cap.
//! The narrow lobes never see a downsampler. Broad lobes use successively
//! smaller grids and a matched analysis/synthesis pair with variance removed
//! from the convolution. All filtering is on linear intensities.
use super::{
    DiffusionFilter, FamilyShape, expand_group, family_shape, filter_kernel_side,
    halo_channel_weights, resolve_family_cfg, strength_to_scatter,
};
use rayon::prelude::*;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::precision::{Scalar, ZERO, from_f64};

const STRIP: usize = 96;
const JOBS: usize = 8;
const NARROW_RADIUS: usize = 40;
const MAX_RADIUS: usize = 96;
const MIN_SIGMA: f64 = 3.6;

fn active(df: &DiffusionFilter, pitch: f64) -> Option<FamilyShape> {
    if df.strength <= 0.0 || df.spatial_scale <= 0.0 || !pitch.is_finite() || pitch <= 0.0 {
        return None;
    }
    family_shape(df.family)
}

/// Upper bound on additional channel buffers (bytes). No FFT, no full-image
/// PSF, and no dependency on the caller's Rayon thread count. A separate
/// channel accumulator and at most JOBS strips with their reflection halos.
/// Coarser levels finish and release their workspaces before the fine passes.
pub fn diffusion_v2_workspace(w: u32, h: u32, df: &DiffusionFilter, pitch: f64) -> u64 {
    if w == 0 || h == 0 || active(df, pitch).is_none() {
        return 0;
    }
    // One allocation is shared by R/G/B and every scale. Include the
    // largest resampler tables, per-strip rows, and coefficients as well.
    let n = arena(Size {
        w: w as usize,
        h: h as usize,
    });
    let tables = (u64::from(w) + u64::from(h)) * size_of::<Taps<8>>() as u64;
    let lines = JOBS as u64 * (u64::from(w) + 2 * MAX_RADIUS as u64);
    (n as u64)
        .saturating_add(lines)
        .saturating_mul(size_of::<Scalar>() as u64)
        .saturating_add(tables + (32 << 10))
}

fn arena(size: Size) -> usize {
    let Size { w, h } = size;
    let small = size.half();
    let lines = h.min(JOBS * (STRIP + 2 * NARROW_RADIUS));
    w.saturating_mul(h)
        .saturating_add(small.w.saturating_mul(small.h).max(lines.saturating_mul(w)))
}

#[derive(Clone, Copy)]
struct Size {
    w: usize,
    h: usize,
}

impl Size {
    // Endpoint-aligned: every level has the same physical extent. This
    // preserves numpy-reflect symmetry even when the input sides are even.
    fn half(self) -> Self {
        Self {
            w: self.w / 2 + 1,
            h: self.h / 2 + 1,
        }
    }

    fn scale(self, full: Self) -> [f64; 2] {
        let ratio = |a: usize, b: usize| {
            if a < 2 {
                1.0
            } else {
                (a - 1) as f64 / (b - 1) as f64
            }
        };
        [ratio(full.w, self.w), ratio(full.h, self.h)]
    }
}

struct Band {
    sigma: f64,
    mass: [f64; 3],
}

struct Plan {
    levels: Vec<Vec<Band>>,
    radius: usize,
    mix: [Scalar; 3],
    direct: [Scalar; 3],
}

impl Plan {
    fn new(full: Size, df: &DiffusionFilter, pitch: f64, shape: FamilyShape) -> Self {
        let scatter = strength_to_scatter(df.strength, shape.total_gain);
        let cfg = resolve_family_cfg(shape, df);
        let radius = filter_kernel_side(full.w, full.h, &cfg, df, pitch) / 2;
        let mut terms = Vec::with_capacity(9);
        for (g, weight, warmth, bloom) in [
            (cfg.core, cfg.w_c, 0., false),
            (
                cfg.halo,
                cfg.w_h,
                cfg.halo_warmth_base + df.halo_warmth,
                false,
            ),
            (cfg.bloom, cfg.w_b, 0., true),
        ] {
            let (lengths, weights) = expand_group(&g, bloom);
            let channels = halo_channel_weights(&weights, warmth);
            for (i, l) in lengths.into_iter().enumerate() {
                let lambda = (l * df.spatial_scale.max(1e-6) / pitch).max(1e-6);
                // Common 1/(2π) factor cancels in the final normalization.
                let peak: [f64; 3] =
                    std::array::from_fn(|c| weight * channels[c][i] / lambda.powi(2));
                terms.push((lambda, peak));
            }
        }
        let mut impulse = [0.; 3];
        for (_, peak) in &terms {
            for c in 0..3 {
                impulse[c] += peak[c];
            }
        }
        let mut mass = [0.; 3];
        let mut levels = vec![Vec::new()];
        let step = std::f64::consts::LN_2 / 2.;
        let largest = terms.iter().map(|(l, _)| *l).fold(0., f64::max);
        // A physical crop can cut a long bloom off well inside its
        // tail. In that case keep more samples across the support so the
        // upsampler does not broaden the hard PSF boundary.
        let min_support = if (radius as f64) < 6. * largest {
            48
        } else {
            12
        };
        for i in 0..128 {
            let sigma = 0.18 * (i as f64 * step).exp();
            if sigma > 7.0 * largest {
                break;
            }
            let mut a = [0.; 3];
            for (lambda, peak) in &terms {
                let t = sigma / lambda;
                let w = (2.0 / std::f64::consts::PI).sqrt() * step * t * (-0.5 * t * t).exp();
                for c in 0..3 {
                    a[c] += w * peak[c];
                }
            }
            // Missing nodes below σ = .18 px contribute only at r = 0.
            let mut axis = 1.0;
            for x in 1..=radius.min((6.5 * sigma).ceil() as usize) {
                axis += 2. * (-0.5 * (x as f64 / sigma).powi(2)).exp();
            }
            for c in 0..3 {
                impulse[c] -= a[c];
                a[c] *= axis * axis;
                mass[c] += a[c];
            }
            if a.iter().any(|&x| x > 0.) {
                let scale = 1usize << levels.len();
                if sigma >= MIN_SIGMA * scale as f64 && radius >= min_support * scale {
                    levels.push(Vec::new());
                }
                levels.last_mut().unwrap().push(Band { sigma, mass: a });
            }
        }
        let gain: [f64; 3] = std::array::from_fn(|c| scatter / (mass[c] + impulse[c]));
        Self {
            levels,
            radius,
            mix: gain.map(from_f64),
            direct: std::array::from_fn(|c| from_f64(1. - scatter + impulse[c] * gain[c])),
        }
    }
}

/// numpy reflect, excluding the outer sample (not scipy's half-sample mirror).
#[inline]
fn reflect(x: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let extent = (n - 1) as isize;
    let k = x.rem_euclid(2 * extent);
    k.min(2 * extent - k) as usize
}

struct Taps<const N: usize> {
    at: [usize; N],
    weight: [Scalar; N],
}

// Cubic B-spline, scaled to the coarser grid in both directions. Its first
// moment vanishes; variance is one third of a coarse pixel squared.
fn taps<const N: usize>(input: usize, output: usize) -> Vec<Taps<N>> {
    let ratio = (input - 1) as f64 / (output - 1) as f64;
    (0..output)
        .map(|i| {
            let p = i as f64 * ratio;
            let a = p.floor() as isize - (N / 2 - 1) as isize;
            let at = std::array::from_fn(|k| reflect(a + k as isize, input));
            let mut weight: [f64; N] = std::array::from_fn(|k| {
                let x = ((a + k as isize) as f64 - p).abs() / ratio.max(1.);
                if x < 1. {
                    2. / 3. - x * x * (1. - x * 0.5)
                } else {
                    (2. - x).max(0.).powi(3) / 6.
                }
            });
            let total: f64 = weight.iter().sum();
            weight.iter_mut().for_each(|v| *v /= total);
            Taps {
                at,
                weight: weight.map(from_f64),
            }
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Plane<'a> {
    data: &'a [Scalar],
    size: Size,
    stride: usize,
    channel: usize,
}

impl<'a> Plane<'a> {
    fn row(self, y: usize) -> &'a [Scalar] {
        &self.data
            [y * self.size.w * self.stride + if self.stride == 1 { 0 } else { self.channel }..]
    }
}

fn reduce(src: Plane, reduced: &mut [Scalar], space: &mut [Scalar]) {
    let size = src.size.half();
    let xs = taps::<8>(src.size.w, size.w);
    let ys = taps::<8>(src.size.h, size.h);
    let tmp = &mut space[..size.w * src.size.h];
    tmp.fill(ZERO);
    tmp.par_chunks_mut(size.w).enumerate().for_each(|(y, dst)| {
        let row = src.row(y);
        for (v, t) in dst.iter_mut().zip(&xs) {
            for k in 0..8 {
                *v += row[t.at[k] * src.stride] * t.weight[k];
            }
        }
    });
    reduced.fill(ZERO);
    reduced
        .par_chunks_mut(size.w)
        .zip(&ys)
        .for_each(|(dst, t)| {
            for k in 0..8 {
                let y = t.at[k] * size.w;
                add(dst, &tmp[y..y + size.w], t.weight[k]);
            }
        });
}

fn expand(small: &[Scalar], size: Size, result: &mut [Scalar]) {
    let coarse = size.half();
    let xs = taps::<4>(coarse.w, size.w);
    let ys = taps::<4>(coarse.h, size.h);
    result.fill(ZERO);
    let rows = size.h.div_ceil(JOBS);
    result
        .par_chunks_mut(rows * size.w)
        .zip(ys.par_chunks(rows))
        .for_each(|(part, ys)| {
            let mut row = vec![ZERO; coarse.w];
            for (dst, t) in part.chunks_mut(size.w).zip(ys) {
                row.fill(ZERO);
                for k in 0..4 {
                    let y = t.at[k] * coarse.w;
                    add(&mut row, &small[y..y + coarse.w], t.weight[k]);
                }
                for (v, t) in dst.iter_mut().zip(&xs) {
                    for k in 0..4 {
                        *v += row[t.at[k]] * t.weight[k];
                    }
                }
            }
        });
}

#[inline]
fn add(dst: &mut [Scalar], src: &[Scalar], weight: Scalar) {
    for (v, s) in dst.iter_mut().zip(src) {
        *v += *s * weight;
    }
}

fn kernel(sigma: f64, limit: f64) -> Vec<Scalar> {
    let radius = ((sigma * 5.6).ceil() as usize)
        .min((limit + 0.5).floor() as usize)
        .min(MAX_RADIUS);
    let v: Vec<_> = (0..=radius)
        .map(|x| {
            let overlap = (limit + 0.5 - x as f64).clamp(0., 1.);
            (-0.5 * (x as f64 / sigma).powi(2)).exp() * overlap
        })
        .collect();
    let sum = 2. * v.iter().sum::<f64>() - v[0];
    v.into_iter().map(|x| from_f64(x / sum)).collect()
}

#[inline]
fn symmetric_add(dst: &mut [Scalar], left: &[Scalar], right: &[Scalar], weight: Scalar) {
    for ((v, l), r) in dst.iter_mut().zip(left).zip(right) {
        *v += (*l + *r) * weight;
    }
}

fn horizontal(src: Plane, y: usize, target: &mut [Scalar], row: &mut [Scalar], kernel: &[Scalar]) {
    let w = src.size.w;
    let rx = kernel.len() - 1;
    let input = src.row(y);
    if src.stride == 1 {
        row[rx..rx + w].copy_from_slice(&input[..w]);
    } else {
        for (v, &value) in row[rx..rx + w].iter_mut().zip(input.iter().step_by(3)) {
            *v = value;
        }
    }
    for p in 0..rx {
        row[p] = row[rx + reflect(p as isize - rx as isize, w)];
        row[w + rx + p] = row[rx + reflect((w + p) as isize, w)];
    }
    for (v, &x) in target.iter_mut().zip(&row[rx..]) {
        *v = x * kernel[0];
    }
    for (p, &k) in kernel.iter().enumerate().skip(1) {
        symmetric_add(target, &row[rx - p..], &row[rx + p..], k);
    }
}

fn vertical(
    filtered: &[Scalar],
    y: usize,
    dst: &mut [Scalar],
    kernel: &[Scalar],
    mass: Scalar,
    line: &mut [Scalar],
) {
    let w = dst.len();
    let h = filtered.len() / w;
    let row = |i: isize| &filtered[reflect(i, h) * w..];
    // Sum a lobe before mixing it, retaining the small contributions of
    // broad tails even when the destination already contains a bright core.
    let line = &mut line[..w];
    line.fill(ZERO);
    add(line, row(y as isize), kernel[0]);
    for (p, &k) in kernel.iter().enumerate().skip(1) {
        symmetric_add(line, row(y as isize - p as isize), row((y + p) as isize), k);
    }
    add(dst, line, mass);
}

fn convolve(
    src: Plane,
    out: &mut [Scalar],
    tmp: &mut [Scalar],
    kx: &[Scalar],
    ky: &[Scalar],
    mass: Scalar,
) {
    let Size { w, h } = src.size;
    let (rx, ry) = (kx.len() - 1, ky.len() - 1);
    let row = || vec![ZERO; w + 2 * rx];
    if tmp.len() >= w * h {
        let tmp = &mut tmp[..w * h];
        let rows = h.div_ceil(JOBS);
        tmp.par_chunks_mut(rows * w)
            .enumerate()
            .for_each(|(j, part)| {
                let mut line = row();
                for (i, dst) in part.chunks_mut(w).enumerate() {
                    horizontal(src, j * rows + i, dst, &mut line, kx);
                }
            });
        out.par_chunks_mut(rows * w)
            .enumerate()
            .for_each(|(j, part)| {
                let mut line = row();
                for (i, dst) in part.chunks_mut(w).enumerate() {
                    vertical(tmp, j * rows + i, dst, ky, mass, &mut line);
                }
            });
        return;
    }
    // Each strip reads its full vertical halo. Reflect only outside the
    // picture; adjacent strips see the identical source and tap order.
    let block = (STRIP + 2 * ry) * w;
    let jobs = JOBS.min(tmp.len() / block);
    let rows = h.div_ceil(jobs);
    out.par_chunks_mut(rows * w)
        .zip(tmp.par_chunks_exact_mut(block))
        .enumerate()
        .for_each(|(j, (part, filtered))| {
            let mut line = row();
            for (s, dst) in part.chunks_mut(STRIP * w).enumerate() {
                let origin = (j * rows + s * STRIP) as isize;
                let n = dst.len() / w;
                for (i, target) in filtered[..(n + 2 * ry) * w].chunks_mut(w).enumerate() {
                    let y = reflect(origin + i as isize - ry as isize, h);
                    horizontal(src, y, target, &mut line, kx);
                }
                for (i, output) in dst.chunks_exact_mut(w).enumerate() {
                    vertical(filtered, i + ry, output, ky, mass, &mut line);
                }
            }
        });
}

fn evaluate(
    plan: &Plan,
    src: Plane,
    depth: usize,
    full: Size,
    variance: [f64; 2],
    space: &mut [Scalar],
) {
    let scale = src.size.scale(full);
    let n = src.size.w * src.size.h;
    if depth + 1 < plan.levels.len() {
        let size = src.size.half();
        let count = size.w * size.h;
        // Downsample into the front of the idle accumulator. The child
        // works in its tail, then only its low-resolution sum must survive.
        let (data, next_space) = space.split_at_mut(count);
        reduce(src, data, next_space);
        let next = size.scale(full);
        let updated = std::array::from_fn(|i| variance[i] + 2. / 3. * next[i] * next[i]);
        evaluate(
            plan,
            Plane {
                data,
                size,
                stride: 1,
                channel: src.channel,
            },
            depth + 1,
            full,
            updated,
            next_space,
        );
        space.copy_within(count..2 * count, n);
        let (out, tmp) = space.split_at_mut(n);
        expand(&tmp[..count], src.size, out);
    } else {
        space[..n].fill(ZERO);
    }
    let (out, tmp) = space.split_at_mut(n);
    for band in &plan.levels[depth] {
        let mass = band.mass[src.channel];
        if mass == 0. {
            continue;
        }
        let [kx, ky] = [0, 1].map(|axis| {
            let width = (band.sigma.powi(2) - variance[axis]).max(0.).sqrt() / scale[axis];
            kernel(width, (plan.radius as f64 + 0.5) / scale[axis])
        });
        convolve(src, out, tmp, &kx, &ky, from_f64(mass));
    }
}

/// Apply lens diffusion independently to each linear exposure channel.
pub fn diffuse_v2(image: &mut ImageBuf, df: &DiffusionFilter, pitch: f64) {
    let Some(shape) = active(df, pitch) else {
        return;
    };
    if image.width == 0 || image.height == 0 {
        return;
    }
    let full = Size {
        w: image.width as usize,
        h: image.height as usize,
    };
    let plan = Plan::new(full, df, pitch, shape);
    let mut space = vec![ZERO; arena(full)];
    for c in 0..3 {
        evaluate(
            &plan,
            Plane {
                data: &image.data,
                size: full,
                stride: 3,
                channel: c,
            },
            0,
            full,
            [0.; 2],
            &mut space,
        );
        image
            .data
            .par_chunks_exact_mut(3)
            .zip(&space)
            .for_each(|(rgb, &v)| rgb[c] = rgb[c] * plan.direct[c] + v * plan.mix[c]);
    }
}

#[cfg(test)]
mod tests {
    use super::super::apply_diffusion_filter_um;
    use super::*;

    fn filter(family: &str) -> DiffusionFilter<'_> {
        DiffusionFilter {
            family,
            strength: 0.5,
            spatial_scale: 1.,
            halo_warmth: 0.,
            core_intensity: 1.,
            core_size: 1.,
            halo_intensity: 1.,
            halo_size: 1.,
            bloom_intensity: 1.,
            bloom_size: 1.,
        }
    }

    #[test]
    fn reflect_and_subpixel_lobes_match_discrete_fft() {
        let (w, h) = (257, 194);
        let mut image = ImageBuf::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let values = if (x < 12 && y < 8) || (x > 238 && y > 173) {
                    [8., 2., 1.]
                } else if x % 61 == 0 && y % 47 == 0 {
                    [4., 6., 12.]
                } else {
                    [0.005, 0.008, 0.01]
                };
                image.set(x, y, values.map(from_f64));
            }
        }
        for family in ["black_pro_mist", "glimmerglass", "pro_mist", "cinebloom"] {
            let df = filter(family);
            let pitch = 35000. / w as f64;
            let reference = apply_diffusion_filter_um(&image, &df, pitch);
            let mut copy = image.clone();
            diffuse_v2(&mut copy, &df, pitch);
            let err = copy
                .data
                .iter()
                .zip(&reference.data)
                .map(|(a, b)| (a - b).abs() as f64)
                .fold(0., f64::max);
            assert!(err < 0.0002, "{family}: {err}");
        }
    }

    #[test]
    fn one_channel_arena_keeps_the_flat_field_and_skips_inactive_filters() {
        let mut df = filter("cinebloom");
        df.strength = 2.;
        df.spatial_scale = 4.;
        df.halo_warmth = -1.;
        let bytes = diffusion_v2_workspace(8064, 6048, &df, 4.34);
        assert!(bytes < 2 * 8064 * 6048 * size_of::<Scalar>() as u64);
        for (w, h) in [(1, 1), (128, 161), (311, 257)] {
            let mut im = ImageBuf::from_data(
                w,
                h,
                [0.2, 0.01, 1.6].map(from_f64).repeat((w * h) as usize),
            );
            let original = im.clone();
            diffuse_v2(&mut im, &df, 4.34);
            let err = im
                .data
                .iter()
                .zip(&original.data)
                .map(|(a, b)| (a - b).abs() as f64)
                .fold(0., f64::max);
            assert!(err < 0.00001, "{w} × {h}: {err}");
        }
        df.strength = 0.;
        assert_eq!(diffusion_v2_workspace(8064, 6048, &df, 4.34), 0);
    }

    #[test]
    fn real_strip_boundaries_preserve_the_entire_vertical_halo() {
        let size = Size { w: 43, h: 1601 };
        let len = size.w * size.h;
        let data: Vec<_> = (0..len)
            .map(|i| from_f64((i % 211) as f64 / 211.))
            .collect();
        let plane = Plane {
            data: &data,
            size,
            stride: 1,
            channel: 0,
        };
        let k = kernel(3.2, 20.);
        let run = |space| {
            let mut out = vec![ZERO; len];
            convolve(
                plane,
                &mut out,
                &mut vec![ZERO; space],
                &k,
                &k,
                from_f64(0.75),
            );
            out
        };
        assert_eq!(run(len), run(arena(size) - len));
    }
}
