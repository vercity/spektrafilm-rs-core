//! Grain v2 keeps the v1 AgX populations and spatial kernels. Only the random
//! fields and the way the per-pixel counts are drawn change. The original MT
//! implementation remains the default for all unversioned recipes.
use super::{LayeredGrainParams, ParticleLayer, prepare_layer_curves};
use rayon::prelude::*;
use spektrafilm_math::gaussian::{
    gaussian_blur_channel_iir_in_place, gaussian_blur_channel_replicated_in_place,
};
use spektrafilm_math::grain_rng::{Field, PixelRng};
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::precision::{Scalar, ZERO, from_f64, to_f64};

impl ParticleLayer {
    #[inline]
    fn developed(self, density: f64, rng: PixelRng) -> Scalar {
        let p = self.probability(density);
        let saturation = self.saturation(p);
        let lambda = self.n_particles_per_pixel / saturation;
        // Conditional on this pixel's density, p and lambda are fixed. v1
        // only uses B, never N, after N~Pois(lambda), B|N~Binomial(N,p).
        // By Poisson thinning, E[t^B]=exp(lambda*p*(t-1)). Draw that exact
        // marginal directly. No probability plane or intermediate counts.
        let count = rng.poisson(lambda * p);
        from_f64(count * self.particle_density() * saturation)
    }
}

#[derive(Clone, Copy)]
struct Blocks {
    width: u32,
    x0: u32,
    y0: u32,
    // Block boundaries need not coincide with scanlines. Neither the width
    // of the scheduling block nor its index is a component of the RNG key.
    pixels: usize,
}

impl Blocks {
    fn visit(self, dst: &mut [Scalar], op: impl Fn(&mut Scalar, usize, u32, u32) + Sync) {
        dst.par_chunks_mut(self.pixels)
            .enumerate()
            .for_each(|(b, part)| {
                let first = b * self.pixels;
                let mut x = (first % self.width as usize) as u32;
                let mut y = (first / self.width as usize) as u32;
                for (offset, item) in part.iter_mut().enumerate() {
                    op(item, first + offset, self.x0 + x, self.y0 + y);
                    x += 1;
                    if x == self.width {
                        x = 0;
                        y += 1;
                    }
                }
            });
    }
}

/// In-place CPU development. This entry point always starts at the top-left
/// of the full image; blur passes see complete channels, never block edges.
pub fn apply_grain_v2(
    density: &mut ImageBuf,
    curves: &[[f64; 3]],
    layers: &[Vec<Vec<f64>>],
    params: &LayeredGrainParams,
    layered: bool,
    sub_layers: u32,
) {
    apply_grain_v2_at(density, curves, layers, params, layered, sub_layers, 0, 0);
}

/// The origin is the top-left input pixel, including any halo. The sampling
/// pitch must be computed from the complete image, not the tile dimensions.
#[allow(clippy::too_many_arguments)]
pub fn apply_grain_v2_at(
    density: &mut ImageBuf,
    curves: &[[f64; 3]],
    layers: &[Vec<Vec<f64>>],
    params: &LayeredGrainParams,
    layered: bool,
    sub_layers: u32,
    x0: u32,
    y0: u32,
) {
    let blocks = Blocks {
        width: density.width,
        pixels: 1024,
        x0,
        y0,
    };
    apply(density, curves, layers, params, layered, sub_layers, blocks);
}

// Match the precision and rounding of the actual Gaussian dispatch, including
// conversion to Scalar before testing the IIR boundary.
fn radius(sigma: f64) -> Option<u32> {
    let s = from_f64(sigma);
    (s < from_f64(3.0)).then(|| (from_f64(3.0) * s + from_f64(0.5)) as u32)
}

/// Exact halo in pixels, clipped only at the true image boundary by the caller.
/// Dye and clump fields are independent, then the final blur is applied to the
/// combined image. None indicates an IIR component requiring a full channel.
pub fn grain_v2_halo(
    curves: &[[f64; 3]],
    layers: &[Vec<Vec<f64>>],
    params: &LayeredGrainParams,
    layered: bool,
) -> Option<u32> {
    if let Some((_, tables)) = layered
        .then(|| prepare_layer_curves(curves, layers, params))
        .flatten()
    {
        let mut before = match params.clumping() {
            Some((_, _, blur)) => radius(blur)?,
            None => 0,
        };
        if params.blur_dye_clouds_um > 0.0 {
            for (ch, table) in tables.iter().enumerate() {
                for sl in 0..3 {
                    let (layer, _) = params.particle_layer(table.maxima, ch, sl);
                    let sigma = params.blur_dye_clouds_um * layer.particle_density().sqrt();
                    before = before.max(radius(sigma)?);
                }
            }
        }
        return Some(before + radius(params.blur_px)?);
    }
    if params.blur_px > 0.4 {
        radius(params.blur_px)
    } else {
        Some(0)
    }
}

// Preserve the original reflected, vertical-first FIR pass. Swapping the
// result into place lets all emulsion layers reuse one bounded workspace.
fn blur(data: &mut Vec<Scalar>, tmp: &mut Vec<Scalar>, w: u32, h: u32, sigma: f64) {
    match radius(sigma) {
        Some(0) => (),
        Some(_) => {
            tmp.resize(data.len(), ZERO);
            crate::wide::fir(data, tmp, w as usize, h as usize, from_f64(sigma));
            std::mem::swap(data, tmp);
        }
        None => gaussian_blur_channel_iir_in_place(data, w, h, from_f64(sigma)),
    }
}

fn apply(
    density: &mut ImageBuf,
    curves: &[[f64; 3]],
    layers: &[Vec<Vec<f64>>],
    params: &LayeredGrainParams,
    layered: bool,
    sub_layers: u32,
    blocks: Blocks,
) {
    if density.data.is_empty() {
        return;
    }
    let (width, height) = (density.width, density.height);
    let seed = params.frame_seed;
    let emulsions = if layered {
        prepare_layer_curves(curves, layers, params)
    } else {
        None
    };
    let maxima = crate::density_curves::max_density_f64(curves);
    let mut sum = vec![ZERO; density.pixel_count()];
    let mut plane = Vec::new();
    let mut scratch = Vec::new();

    // All operations before the write-back depend only on the current dye
    // channel. A single emulsion is evaluated once and broadcast for B&W.
    for ch in 0..if params.monochrome { 1 } else { 3 } {
        let dmin = from_f64(params.density_min[ch]);
        if let Some((direction, tables)) = &emulsions {
            let table = &tables[ch];
            let layers = [0, 1, 2].map(|sl| {
                let (layer, floor) = params.particle_layer(table.maxima, ch, sl);
                let sigma = if params.blur_dye_clouds_um > 0.0 {
                    params.blur_dye_clouds_um * layer.particle_density().sqrt()
                } else {
                    0.0
                };
                (layer, floor, sigma)
            });
            if layers.iter().all(|&(_, _, s)| radius(s) == Some(0)) {
                // At normal film pitches all three dye kernels collapse to
                // identity. One search and one write replace three full passes.
                blocks.visit(&mut sum, |dst, i, x, y| {
                    let d = direction * to_f64(density.data[3 * i + ch]);
                    let levels = table.evaluate_layers(d, [0, 1, 2]);
                    let sample = |sl: usize| {
                        let (layer, floor, _) = layers[sl];
                        let rng = PixelRng::new(seed, x, y, ch, sl as u32, Field::Emulsion);
                        layer.developed(levels[sl] + floor, rng)
                    };
                    *dst = sample(0) + sample(1) + sample(2);
                });
            } else {
                plane.resize(sum.len(), ZERO);
                for (sl, (layer, floor, sigma)) in layers.into_iter().enumerate() {
                    blocks.visit(&mut plane, |dst, i, x, y| {
                        let d = table.evaluate(direction * to_f64(density.data[3 * i + ch]), sl);
                        let rng = PixelRng::new(seed, x, y, ch, sl as u32, Field::Emulsion);
                        *dst = layer.developed(d + floor, rng);
                    });
                    blur(&mut plane, &mut scratch, width, height, sigma);
                    if sl == 0 {
                        std::mem::swap(&mut sum, &mut plane);
                    } else {
                        sum.par_iter_mut().zip(&plane).for_each(|(s, &v)| *s += v);
                    }
                }
            }

            if let Some((mu, sigma, clump_blur)) = params.clumping() {
                plane.resize(sum.len(), ZERO);
                blocks.visit(&mut plane, |dst, _, x, y| {
                    let z = PixelRng::new(seed, x, y, ch, 0, Field::Clump).normal();
                    *dst = from_f64((mu + sigma * z).exp());
                });
                blur(&mut plane, &mut scratch, width, height, clump_blur);
                sum.par_iter_mut().zip(&plane).for_each(|(s, &v)| *s *= v);
            }
            sum.par_iter_mut().for_each(|s| *s -= dmin);
            blur(&mut sum, &mut plane, width, height, params.blur_px);
        } else {
            let count = sub_layers.max(1);
            let area = params.particle_area_um2 * params.particle_scale[ch];
            let layer = ParticleLayer {
                density_max: maxima[ch] + params.density_min[ch],
                n_particles_per_pixel: params.pixel_size_um * params.pixel_size_um
                    / area
                    / f64::from(count),
                uniformity: params.uniformity[ch],
            };
            let scale = from_f64(1.0 / f64::from(count));
            blocks.visit(&mut sum, |dst, i, x, y| {
                let d = to_f64(density.data[3 * i + ch] + dmin);
                let mut developed = ZERO;
                for sl in 0..count {
                    let rng = PixelRng::new(seed, x, y, ch, sl, Field::Aggregate);
                    developed += layer.developed(d, rng);
                }
                *dst = developed * scale - dmin;
            });
            if params.blur_px > 0.4 {
                // Aggregate v1 uses replicated boundaries, not reflected ones.
                gaussian_blur_channel_replicated_in_place(
                    &mut sum,
                    width,
                    height,
                    from_f64(params.blur_px),
                );
            }
        }
        density
            .data
            .par_chunks_exact_mut(3)
            .zip(&sum)
            .for_each(|(pixel, &sample)| {
                if params.monochrome {
                    pixel.fill(sample);
                } else {
                    pixel[ch] = sample;
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(mono: bool) -> LayeredGrainParams {
        LayeredGrainParams {
            frame_seed: 0xbaa5_1123,
            pixel_size_um: 2.0,
            particle_area_um2: 0.2,
            particle_scale: [1.6, 1.6, 3.2],
            particle_scale_layers: [2., 1., 0.5],
            density_min: [0.03; 3],
            uniformity: [0.97, 0.99, 0.97],
            blur_px: 0.65,
            blur_dye_clouds_um: 2.0,
            micro_structure: [1.0, 200.0],
            positive_film: false,
            monochrome: mono,
            use_fast_stats: false,
        }
    }

    fn emulsion(curves: &[[f64; 3]], mono: bool) -> Vec<Vec<Vec<f64>>> {
        curves
            .iter()
            .map(|v| {
                [0.45, 0.35, 0.2]
                    .iter()
                    .map(|&f| vec![v[0] * f; if mono { 1 } else { 3 }])
                    .collect()
            })
            .collect()
    }

    #[test]
    fn halo_combines_parallel_fields_then_final_blur_and_rejects_iir() {
        let curves = [[0.; 3], [0.4; 3], [1.15; 3], [1.8; 3]];
        let layers = emulsion(&curves, false);
        let halo = |p: &LayeredGrainParams| grain_v2_halo(&curves, &layers, p, true);
        let mut p = params(false);
        assert_eq!(halo(&p), Some(7)); // largest dye radius 5 + final radius 2
        p.micro_structure = [4.15, 200.0];
        assert_eq!(halo(&p), Some(8)); // clump radius 6 replaces dye radius 5
        p.micro_structure = [6.0, 200.0];
        assert_eq!(halo(&p), None);
        p.micro_structure[1] = 80.0; // no clump below threshold
        p.blur_dye_clouds_um = 8.0;
        assert_eq!(halo(&p), None);
        assert_eq!(grain_v2_halo(&curves, &[], &p, true), Some(2));
        p.blur_px = 0.4;
        assert_eq!(grain_v2_halo(&curves, &layers, &p, false), Some(0));
        p.blur_px = 3.0;
        p.blur_dye_clouds_um = 0.0;
        assert_eq!(halo(&p), None);
        assert_eq!(grain_v2_halo(&curves, &layers, &p, false), None);
    }

    #[test]
    fn global_origin_and_exact_halo_match_whole_frame_at_all_edges() {
        let (w, h) = (83u32, 53u32);
        let input = ImageBuf::from_data(
            w,
            h,
            (0..w * h * 3)
                .map(|i| from_f64(1.95 * f64::from((17 * i + 3) % 373) / 372.0))
                .collect(),
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        for mono in [false, true] {
            for (layered, pitch, clump, positive) in [
                (false, 2.0, [1.0, 200.0], false),
                (true, 2.0, [1.0, 200.0], false),
                (true, 2.0, [4.15, 200.0], true),
                (true, 24.0, [0.2, 30.0], false),
            ] {
                let mut curves = [[0.; 3], [0.4; 3], [1.15; 3], [1.8; 3]];
                if positive {
                    curves.reverse();
                }
                let layers = emulsion(&curves, mono);
                let mut p = params(mono);
                p.pixel_size_um = pitch;
                p.micro_structure = clump;
                p.positive_film = positive;
                let halo = grain_v2_halo(&curves, &layers, &p, layered).unwrap();
                let mut full = input.clone();
                apply_grain_v2(&mut full, &curves, &layers, &p, layered, 3);
                // Probe odd strip heights, a final partial tile and both
                // nonzero coordinates. Clip halos at true boundaries only.
                pool.install(|| {
                    for y in (0..h).step_by(11) {
                        for x in (0..w).step_by(19) {
                            let x0 = x.saturating_sub(halo);
                            let y0 = y.saturating_sub(halo);
                            let x1 = (x + 19 + halo).min(w);
                            let y1 = (y + 11 + halo).min(h);
                            let mut tile = ImageBuf::new(x1 - x0, y1 - y0);
                            for j in y0..y1 {
                                for i in x0..x1 {
                                    tile.set(i - x0, j - y0, input.get(i, j));
                                }
                            }
                            apply_grain_v2_at(&mut tile, &curves, &layers, &p, layered, 3, x0, y0);
                            for j in y..(y + 11).min(h) {
                                for i in x..(x + 19).min(w) {
                                    assert_eq!(
                                        tile.get(i - x0, j - y0).map(Scalar::to_bits),
                                        full.get(i, j).map(Scalar::to_bits),
                                        "origin={x0},{y0} pixel={i},{j} halo={halo}"
                                    );
                                }
                            }
                        }
                    }
                });
            }
        }
    }

    #[test]
    fn poisson_thinning_matches_serial_agx_moments() {
        let layer = ParticleLayer {
            density_max: 2.0,
            n_particles_per_pixel: 65.0,
            uniformity: 0.97,
        };
        const N: u32 = 131072;
        for density in [0.04, 1.0, 1.86] {
            let p = layer.probability(density);
            let variance = density * layer.particle_density() * layer.saturation(p);
            let v1 = layer.sample(&vec![p; N as usize], 124816, false);
            let v2: Vec<_> = (0..N)
                .map(|i| {
                    layer.developed(
                        density,
                        PixelRng::new(124816, i % 512, i / 512, 0, 0, Field::Emulsion),
                    )
                })
                .collect();
            let moments = |samples: &[Scalar]| {
                let mean = samples.iter().map(|&v| to_f64(v)).sum::<f64>() / f64::from(N);
                let var = samples
                    .iter()
                    .map(|&v| (to_f64(v) - mean).powi(2))
                    .sum::<f64>()
                    / f64::from(N);
                assert!((mean - density).abs() < 0.002);
                assert!((var / variance - 1.0).abs() < 0.03);
                (mean, var)
            };
            let (a, va) = moments(&v1);
            let (b, vb) = moments(&v2);
            assert!((a - b).abs() < 0.002);
            assert!((vb / va - 1.0).abs() < 0.03);
        }
    }

    #[test]
    fn independent_of_seed_neighbours_block_width_and_thread_count() {
        let width = 71;
        let height = 29;
        let size = (width * height * 3) as usize;
        let curves = [[0.; 3], [0.4; 3], [1.15; 3], [1.8; 3]];
        let pools: Vec<_> = [1, 2, 4, 10]
            .map(|threads| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
            })
            .into();
        for mono in [false, true] {
            let layers = emulsion(&curves, mono);
            for layered in [false, true] {
                let render = |seed, block, pool: &rayon::ThreadPool| {
                    pool.install(|| {
                        let params = LayeredGrainParams {
                            frame_seed: seed,
                            ..params(mono)
                        };
                        let mut img = ImageBuf::from_data(
                            width,
                            height,
                            (0..size)
                                .map(|i| from_f64(1.8 * ((i / 3) % 501) as f64 / 500.0))
                                .collect(),
                        );
                        let blocks = Blocks {
                            width,
                            x0: 0,
                            y0: 0,
                            pixels: block,
                        };
                        apply(&mut img, &curves, &layers, &params, layered, 3, blocks);
                        assert!(img.data.iter().all(|v| v.is_finite()));
                        if mono {
                            assert!(img.pixels().all(|p| p[0] == p[1] && p[0] == p[2]));
                        }
                        img.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    })
                };
                let expected = render(124816, 1, &pools[0]);
                assert_ne!(expected, render(124817, 257, &pools[0]));
                for pool in &pools {
                    for block in [7, 71, 129, 1024, 4096] {
                        assert_eq!(expected, render(124816, block, pool));
                    }
                }
            }
        }
    }
}
