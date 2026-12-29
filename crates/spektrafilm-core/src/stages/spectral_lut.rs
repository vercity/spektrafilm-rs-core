//! Bounded CPU spectral approximation. Keep the upstream 33³ CMY grids and
//! f64 log-domain PCHIP. PCHIP itself clamps coordinates, so never call it
//! for a density outside the construction bounds, not even by one ULP.
use crate::{calibration::LutSession, params::RuntimeParams, profile::Profile};
use rayon::prelude::*;
use spektrafilm_math::{
    image::ImageBuf,
    pchip3d::{pchip_interp, prepare_pchip_3d},
    precision::Scalar,
};

const SIZE: usize = 33;
const FALLBACK_PIXELS: usize = 1 << 15;
type Bounds = ([f64; 3], [f64; 3]);

// Exact bytes of all arguments of the spectral integral, not just stock
// names. Dye reordering, aging, normalization, filters and preflash have
// already been applied here. PCHIP never caches post-table RGB transforms,
// glare, density curves, spatial effects or grain.
fn inputs(
    params: &RuntimeParams,
    profile: &Profile,
    paper: Option<&Profile>,
    (lo, hi): Bounds,
    arrays: &[&[f64]],
) -> Vec<u8> {
    let mut key = vec![
        SIZE as u8,
        paper.is_some() as u8,
        params.io.scan_film as u8,
        params.enlarger.normalize_print_exposure as u8,
        params.enlarger.print_exposure_compensation as u8,
    ];
    for s in [
        profile.info.stock.as_deref().unwrap_or_default(),
        &profile.metadata.version,
        paper
            .and_then(|p| p.info.stock.as_deref())
            .unwrap_or_default(),
        paper.map_or("", |p| p.metadata.version.as_str()),
        &params.io.output_color_space,
    ] {
        key.extend(s.len().to_ne_bytes());
        key.extend(s.as_bytes());
    }
    for v in [
        params.film_render.development_stops,
        params.film_render.development_time,
        params.print_render.development_time,
    ] {
        key.push(v.is_some() as u8);
        key.extend(v.unwrap_or_default().to_ne_bytes());
    }
    for v in [lo.as_slice(), hi.as_slice()]
        .into_iter()
        .chain(arrays.iter().copied())
    {
        key.extend(v.len().to_ne_bytes());
        for x in v {
            key.extend(x.to_ne_bytes());
        }
    }
    key
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply(
    gpu: Option<&dyn spektrafilm_math::preview::Compute>,
    session: &LutSession,
    params: &RuntimeParams,
    image: &ImageBuf,
    profile: &Profile,
    paper: Option<&Profile>,
    bounds: Bounds,
    arrays: &[&[f64]],
    integrate: impl FnOnce(&ImageBuf) -> Vec<f64>,
    decode: impl Fn([f64; 3]) -> [Scalar; 3] + Sync,
    mut exact: impl FnMut(&ImageBuf) -> ImageBuf,
) -> ImageBuf {
    let (lo, hi) = bounds;
    let scan = paper.is_none();
    let n = image.pixel_count();
    let prepared = session.prepared(
        || inputs(params, profile, paper, bounds, arrays),
        || {
            if !(0..3).all(|i| lo[i].is_finite() && hi[i].is_finite() && hi[i] > lo[i]) {
                return Err(());
            }
            let grid = super::printing::build_lut_grid(SIZE, lo, hi);
            let values = integrate(&grid);
            if !values.iter().all(|v| v.is_finite()) {
                return Err(());
            }
            Ok(prepare_pchip_3d(values, SIZE))
        },
    );
    let Some(table) = prepared else {
        if let Some(gpu) = gpu {
            gpu.reject();
        }
        session.record(scan, n, n);
        return exact(image);
    };
    let inv = [0, 1, 2].map(|i| (SIZE - 1) as f64 / (hi[i] - lo[i]));
    let mut output = image.clone();
    #[cfg(not(feature = "precision-f64"))]
    if let Some(gpu) = gpu {
        let params = [
            n as f32,
            lo[0] as f32,
            lo[1] as f32,
            lo[2] as f32,
            inv[0] as f32,
            inv[1] as f32,
            inv[2] as f32,
        ];
        let values = [
            &table.lut,
            &table.slope_x,
            &table.slope_y,
            &table.slope_z,
            &table.cell_min,
            &table.cell_max,
        ]
        .map(|v| v.iter().map(|&x| x as f32).collect::<Vec<_>>());
        let [lut, x, y, z, min, max] = &values;
        if !gpu.run(
            "trial_pchip",
            include_str!("pchip.metal"),
            n,
            &[&image.data, &params, lut, x, y, z, min, max],
            &mut output.data,
        ) {
            gpu.reject();
            return image.clone();
        }
    }
    let fallback: usize = output
        .data
        .par_chunks_mut(4096 * 3)
        .zip(image.data.par_chunks(4096 * 3))
        .map(|(band, src)| {
            let mut count = 0;
            for (pixel, original) in band.chunks_exact_mut(3).zip(src.chunks_exact(3)) {
                let d = [original[0] as f64, original[1] as f64, original[2] as f64];
                if (0..3).all(|c| d[c] >= lo[c] && d[c] <= hi[c]) {
                    let [r, g, b] = [0, 1, 2].map(|i| (d[i] - lo[i]) * inv[i]);
                    let value = if gpu.is_some() && !cfg!(feature = "precision-f64") {
                        decode([pixel[0] as f64, pixel[1] as f64, pixel[2] as f64])
                    } else {
                        decode(pchip_interp(&table, r, g, b))
                    };
                    if value.iter().all(|x| x.is_finite()) {
                        pixel.copy_from_slice(&value);
                        continue;
                    }
                }
                // Mark only the destination. The exact integrator must see
                // the original, unmodified CMY triplet.
                pixel[0] = Scalar::NAN;
                count += 1;
            }
            count
        })
        .sum();
    session.record(scan, n, fallback);
    if fallback == 0 {
        return output;
    }
    // Sparse misses are compacted in scanline order so we keep the Stage 1
    // GEMM and vForce kernels. Never allocate an image-sized miss list or a
    // spectral tile per Rayon worker.
    let mut remaining = fallback;
    // Consume the marker scan through a cursor: no alias to output may
    // outlive the next batch of original pixel indices.
    let mut next = 0;
    while remaining > 0 {
        let count = remaining.min(FALLBACK_PIXELS);
        let mut packed = ImageBuf::new(count as u32, 1);
        let mut offsets = Vec::with_capacity(count);
        for dst in packed.data.chunks_exact_mut(3) {
            while !output.data[next].is_nan() {
                next += 3;
            }
            offsets.push(next);
            dst.copy_from_slice(&image.data[next..next + 3]);
            next += 3;
        }
        let rendered = exact(&packed);
        for (offset, pixel) in offsets.into_iter().zip(rendered.data.chunks_exact(3)) {
            output.data[offset..offset + 3].copy_from_slice(pixel);
        }
        remaining -= count;
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        calibration::CalibrationCache,
        pipeline::{Pipeline, RenderTap},
        profile::load_profile_by_name,
    };
    use spektrafilm_gpu::cpu_backend::CpuBackend;
    use spektrafilm_math::precision::from_f64;
    use std::path::{Path, PathBuf};

    fn data() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data")
    }

    #[test]
    fn endpoints_are_inside_but_misses_are_never_clamped_even_across_batches() {
        let film = load_profile_by_name(&data(), "kodak_gold_200").unwrap();
        let session = LutSession::default();
        let params = RuntimeParams::default();
        let n = FALLBACK_PIXELS + 8;
        let mut img = ImageBuf::new(n as u32, 1);
        for (i, d) in img.pixels_mut().enumerate() {
            d.copy_from_slice(&[i as Scalar + 2., 0.45, 0.75]);
        }
        img.set(1, 0, [0., 1., 0.5]);
        img.set(4, 0, [1., 0., 1.]);
        img.set(7, 0, [0.5, 0.3, 1. + Scalar::EPSILON]);
        img.set(8, 0, [0.5, -Scalar::EPSILON, 0.7]);
        let mut sizes = vec![];
        let result = apply(
            None,
            &session,
            &params,
            &img,
            &film,
            None,
            ([0.; 3], [1.; 3]),
            &[],
            |grid| vec![7.; grid.data.len()],
            |p| p.map(from_f64),
            |packed| {
                sizes.push(packed.pixel_count());
                packed.clone()
            },
        );
        assert_eq!(sizes, [FALLBACK_PIXELS, 6]);
        assert_eq!(session.usage(), [0, 0, 2, (n - 2) as u64]);
        for (i, (d, got)) in img.pixels().zip(result.pixels()).enumerate() {
            assert_eq!(got, if i == 1 || i == 4 { &[7.; 3] } else { d });
        }
    }

    fn process(p: &Pipeline, inject: RenderTap, collect: RenderTap) -> ImageBuf {
        let mut image = ImageBuf::new(5, 1);
        image.set(0, 0, [0.5, 0.5, 0.5]);
        image.set(1, 0, [9., 0.5, 0.25]);
        image.set(2, 0, [0.45, -1., 0.5]);
        image.set(3, 0, [0.45, 0.55, 7.5]);
        image.set(4, 0, [0.3, 0.7, 0.6]);
        p.process_with_taps(image, inject, collect, None, &CpuBackend)
            .unwrap()
            .image
    }

    #[test]
    fn actual_print_and_scan_misses_match_the_unclipped_cpu_integrals() {
        use RenderTap::*;
        let cache = CalibrationCache::new(24 << 20);
        let dir = data();
        let r = cache.request();
        for (direct, remap) in [(false, false), (false, true), (true, false)] {
            let mut p = RuntimeParams::default();
            p.io.scan_film = direct;
            p.io.output_cctf_encoding = false;
            p.print_render.glare.active = false;
            p.scanner.unsharp_mask = [0.; 2];
            p.scanner.lens_blur = 0.;
            p.scanner.white_correction = remap;
            p.scanner.black_correction = remap;
            p.settings.use_enlarger_lut = true;
            p.settings.use_scanner_lut = true;
            p.settings.lut_resolution = 33;
            let fast = r
                .new_with_spectral(
                    r.load_profile_by_name(&dir, "kodak_gold_200").unwrap(),
                    r.load_profile_by_name(&dir, "kodak_portra_endura").unwrap(),
                    p,
                    &dir,
                )
                .unwrap();
            let mut exact = fast.clone();
            exact.params.settings.use_enlarger_lut = false;
            exact.params.settings.use_scanner_lut = false;
            let compare = |a, b| {
                let x = process(&fast, a, b);
                let y = process(&exact, a, b);
                assert!(x.data.iter().all(|v| v.is_finite()));
                for (v, w) in x.data[3..12].iter().zip(&y.data[3..12]) {
                    // BLAS packing of a compacted f64 batch may differ by a few ULP.
                    if cfg!(feature = "precision-f64") {
                        assert!((v - w).abs() < 1e-12);
                    } else {
                        assert_eq!(v.to_bits(), w.to_bits());
                    }
                }
            };
            if !direct {
                compare(CmyFilm, LogEPrint);
            }
            compare(if direct { CmyFilm } else { CmyPrint }, RgbOut);
            assert_eq!(
                fast.spectral_lut_usage(),
                if direct { [0, 0, 2, 3] } else { [2, 3, 2, 3] }
            );
        }
    }

    #[test]
    fn keys_separate_bounds_effective_spectra_and_calibration_modes() {
        let dir = data();
        let f = load_profile_by_name(&dir, "kodak_gold_200").unwrap();
        let paper = load_profile_by_name(&dir, "kodak_portra_endura").unwrap();
        let p = RuntimeParams::default();
        let bounds = ([0.; 3], [2.; 3]);
        let key = |params: &RuntimeParams, hi, a: f64, b: f64| {
            inputs(params, &f, Some(&paper), ([0.; 3], hi), &[&[a], &[b]])
        };
        let base = key(&p, bounds.1, 1., 2.);
        assert_ne!(base, inputs(&p, &f, None, bounds, &[&[1.], &[2.]]));
        assert_ne!(base, key(&p, [3.; 3], 1., 2.));
        assert_ne!(base, key(&p, bounds.1, 1. + f64::EPSILON, 2.));
        assert_ne!(base, key(&p, bounds.1, 1., 3.));
        for change in [
            |p: &mut RuntimeParams| p.enlarger.normalize_print_exposure ^= true,
            |p: &mut RuntimeParams| p.enlarger.print_exposure_compensation ^= true,
            |p: &mut RuntimeParams| p.film_render.development_stops = Some(1.),
            |p: &mut RuntimeParams| p.io.output_color_space = "Display P3".into(),
        ] {
            let mut changed = p.clone();
            change(&mut changed);
            assert_ne!(base, key(&changed, bounds.1, 1., 2.));
        }
    }
}
