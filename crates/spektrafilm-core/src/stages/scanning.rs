/// Scanning stage: convert print/film density back to RGB.
///
/// Dispatches the spectral integration to the GPU backend when available.
use rayon::prelude::*;
use spektrafilm_gpu::ComputeBackend;
use spektrafilm_math::colorspace;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::pchip3d::{pchip_interp, prepare_pchip_3d};
use spektrafilm_math::precision::{Scalar, from_f64};
use spektrafilm_math::spectral;

use crate::params::RuntimeParams;
use crate::profile::Profile;

/// Build a `steps × steps² × 3` ImageBuf holding the LUT-input cmy grid.
/// Same layout as the enlarger LUT helper in `printing.rs`.
fn build_lut_grid(steps: usize, data_min: [f64; 3], data_max: [f64; 3]) -> ImageBuf {
    let mut grid = ImageBuf::new(steps as u32, (steps * steps) as u32);
    let step_inv = (steps - 1) as f64;
    for i in 0..steps {
        let x_r = data_min[0] + (data_max[0] - data_min[0]) * (i as f64) / step_inv;
        for j in 0..steps {
            let x_g = data_min[1] + (data_max[1] - data_min[1]) * (j as f64) / step_inv;
            for k in 0..steps {
                let x_b = data_min[2] + (data_max[2] - data_min[2]) * (k as f64) / step_inv;
                let row = i * steps + j;
                let base = (row * steps + k) * 3;
                grid.data[base] = from_f64(x_r);
                grid.data[base + 1] = from_f64(x_g);
                grid.data[base + 2] = from_f64(x_b);
            }
        }
    }
    grid
}

/// Scanner LUT bounds. When scan_film=true: `-grain.density_min` to
/// `nanmax(film.density_curves)`. Else: `nanmin..nanmax` of
/// `print.density_curves`. Mirrors Python `ScanningStage._density_to_rgb`.
fn scanner_lut_bounds(profile: &Profile, params: &RuntimeParams) -> ([f64; 3], [f64; 3]) {
    let curves = profile.density_curves_f64();
    let mut dmin_curves = [f64::INFINITY; 3];
    let mut dmax_curves = [f64::NEG_INFINITY; 3];
    for row in &curves {
        for c in 0..3 {
            if !row[c].is_nan() {
                if row[c] < dmin_curves[c] {
                    dmin_curves[c] = row[c];
                }
                if row[c] > dmax_curves[c] {
                    dmax_curves[c] = row[c];
                }
            }
        }
    }
    let (data_min, data_max) = if params.io.scan_film {
        let gmin = params.film_render.grain.density_min;
        ([-gmin[0], -gmin[1], -gmin[2]], dmax_curves)
    } else {
        (dmin_curves, dmax_curves)
    };
    let mut dm = data_min;
    let mut dx = data_max;
    for c in 0..3 {
        if !dm[c].is_finite() {
            dm[c] = 0.0;
        }
        if !dx[c].is_finite() {
            dx[c] = 1.0;
        }
        if dx[c] <= dm[c] {
            dx[c] = dm[c] + 1.0;
        }
    }
    (dm, dx)
}

/// Build a 17³ log_xyz LUT (matching Python's `cmy_to_log_xyz`),
/// PCHIP-interpolate per pixel, then apply `10^log_xyz → CAT →
/// xyz_to_rgb` to get RGB. Glare is added after this returns in RGB
/// space — algebraically equivalent to Python's add_glare-in-XYZ
/// because the matrices are linear (see comment in `scan()` below).
///
/// This LUTs the *same intermediate quantity* Python LUTs
/// (`cmy_to_log_xyz`), not the post-`10^x`/post-matrix RGB output —
/// keeps the PCHIP interpolating the smoother log10-domain surface
/// for bit-identical parity with Python's LUT path.
#[allow(clippy::too_many_arguments)]
fn scan_spectral_via_lut(
    density_cmy: &ImageBuf,
    channel_density: &[[f64; 3]],
    base_density: &[f64],
    illuminant: &[f64],
    normalization: f64,
    cat: &[[f64; 3]; 3],
    xyz_to_rgb: &[[f64; 3]; 3],
    data_min: [f64; 3],
    data_max: [f64; 3],
    steps: usize,
    color_ref: &crate::color_reference::ColorReference,
) -> ImageBuf {
    let grid = build_lut_grid(steps, data_min, data_max);
    // log_xyz LUT — same function Python LUTs.
    let lut_log_xyz = spektrafilm_gpu::cpu_backend::scan_log_xyz_cpu(
        &grid,
        channel_density,
        base_density,
        illuminant,
        normalization,
    );
    let prepared = prepare_pchip_3d(lut_log_xyz, steps);
    let scale = (steps - 1) as f64;
    let inv = [
        scale / (data_max[0] - data_min[0]),
        scale / (data_max[1] - data_min[1]),
        scale / (data_max[2] - data_min[2]),
    ];
    let mut out = density_cmy.clone();
    out.data
        .par_chunks_exact_mut(3)
        .zip(density_cmy.data.par_chunks_exact(3))
        .for_each(|(dst, src)| {
            let r = (src[0] as f64 - data_min[0]) * inv[0];
            let g = (src[1] as f64 - data_min[1]) * inv[1];
            let b = (src[2] as f64 - data_min[2]) * inv[2];
            let log_xyz = pchip_interp(&prepared, r, g, b);
            dst.copy_from_slice(&rgb_from_log_xyz(log_xyz, cat, xyz_to_rgb, color_ref));
        });
    out
}

fn rgb_from_log_xyz(
    log_xyz: [f64; 3],
    cat: &[[f64; 3]; 3],
    xyz_to_rgb: &[[f64; 3]; 3],
    color_ref: &crate::color_reference::ColorReference,
) -> [Scalar; 3] {
    let xyz = log_xyz.map(|value| 10.0f64.powf(value));
    let scale = color_ref.xyz_scale(xyz[1]);
    let [x, y, z] = xyz.map(|value| value * scale);
    let [xa, ya, za] = cat.map(|row| row[0] * x + row[1] * y + row[2] * z);
    xyz_to_rgb.map(|row| from_f64(row[0] * xa + row[1] * ya + row[2] * za))
}

pub fn scan(
    density_cmy: &ImageBuf,
    profile: &Profile,
    params: &RuntimeParams,
    backend: &dyn ComputeBackend,
    color_ref: &crate::color_reference::ColorReference,
    gamut: &crate::gamut_compression::OutputGamutCompress,
) -> ImageBuf {
    scan_with_session(
        density_cmy,
        profile,
        params,
        backend,
        color_ref,
        gamut,
        &Default::default(),
    )
}

pub(crate) fn scan_with_session(
    density_cmy: &ImageBuf,
    profile: &Profile,
    params: &RuntimeParams,
    backend: &dyn ComputeBackend,
    color_ref: &crate::color_reference::ColorReference,
    gamut: &crate::gamut_compression::OutputGamutCompress,
    session: &crate::calibration::LutSession,
) -> ImageBuf {
    scan_band(
        density_cmy,
        profile,
        params,
        backend,
        color_ref,
        gamut,
        session,
        None,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn scan_band(
    density_cmy: &ImageBuf,
    profile: &Profile,
    params: &RuntimeParams,
    backend: &dyn ComputeBackend,
    color_ref: &crate::color_reference::ColorReference,
    gamut: &crate::gamut_compression::OutputGamutCompress,
    session: &crate::calibration::LutSession,
    band_glare: Option<&[Scalar]>,
    gpu: Option<&dyn spektrafilm_math::preview::Compute>,
    table: Option<&crate::gamut_compression::ScanLut>,
) -> ImageBuf {
    // Python parity — channel_density / base_density are f64 in the JSON profile.
    let channel_density: Vec<[f64; 3]> = profile
        .data
        .channel_density
        .iter()
        .map(|row| {
            [
                row.get(0).copied().unwrap_or(0.0),
                row.get(1).copied().unwrap_or(0.0),
                row.get(2).copied().unwrap_or(0.0),
            ]
        })
        .collect();
    let base_density: Vec<f64> = profile.data.base_density.clone();

    // Use the full-precision f64 illuminant — the f32 → f64 promotion of
    // the f32 constants drops ~7 digits per sample and accumulates ~5e-6
    // of drift in the scan stage after the 81-wavelength reduction.
    let illuminant: Vec<f64> = select_illuminant_f64(&profile.info.viewing_illuminant).to_vec();
    let n_wl = illuminant
        .len()
        .min(channel_density.len())
        .min(spectral::N_WAVELENGTHS);

    // Compute normalization in f64 — Python parity (81-element sum).
    // Use f64 CMF_Y for the same precision reason.
    let normalization: f64 = (0..n_wl)
        .map(|i| illuminant[i] * spectral::CMF_Y_F64[i])
        .sum();
    // Build XYZ→RGB matrix with chromatic adaptation from viewing illuminant to output colorspace white.
    // Python's `colour.XYZ_to_RGB` applies CAT and the XYZ→RGB matrix as
    // TWO sequential matrix multiplies per pixel; pre-combining them
    // into one (M_rgb @ M_cat) loses ~1 ULP per output channel and
    // accumulates to ~5e-6 scan-stage drift. We keep them split for
    // CPU bit-parity; the GPU path can collapse them for performance.
    //
    // Compute viewing_white at runtime (matches Python's
    // `XYZ_to_xy(integrate(illu, CMFs)/norm) → xy_to_xyZ`). The
    // pre-computed `illuminant_xyz_f64` constant is 3 ULPs off the
    // runtime value because Python's `contract(...)/norm` rounds Y
    // slightly off 1.0, which xy_to_xyY then corrects — replaying that
    // chain is bit-exact.
    let mut illu_xyz_runtime = [0.0f64; 3];
    let illu_y_sum: f64 = (0..n_wl)
        .map(|i| illuminant[i] * spectral::CMF_Y_F64[i])
        .sum();
    for i in 0..n_wl {
        illu_xyz_runtime[0] += illuminant[i] * spectral::CMF_X_F64[i];
        illu_xyz_runtime[1] += illuminant[i] * spectral::CMF_Y_F64[i];
        illu_xyz_runtime[2] += illuminant[i] * spectral::CMF_Z_F64[i];
    }
    let _ = illu_y_sum;
    for c in 0..3 {
        illu_xyz_runtime[c] /= normalization;
    }
    // XYZ_to_xy then xy_to_xyz roundtrip (renormalizes Y to exactly 1).
    let sum_xyz = illu_xyz_runtime[0] + illu_xyz_runtime[1] + illu_xyz_runtime[2];
    let vx = illu_xyz_runtime[0] / sum_xyz;
    let vy = illu_xyz_runtime[1] / sum_xyz;
    let viewing_white = [vx / vy, 1.0f64, (1.0 - vx - vy) / vy];
    let output_white = spectral::colorspace_white_xyz_f64(&params.io.output_color_space);
    let adapt = colorspace::chromatic_adaptation_matrix_f64(viewing_white, output_white);
    let base_xyz_to_rgb = output_colorspace_from_xyz_f64(&params.io.output_color_space);

    // Both scan paths apply white/black correction to XYZ before adaptation.
    let mut rgb = if params.settings.use_scanner_lut
        && params.settings.lut_resolution == 33
        && !backend.is_gpu()
    {
        let logs = |image: &ImageBuf| {
            spektrafilm_gpu::cpu_backend::scan_log_xyz_cpu(
                image,
                &channel_density,
                &base_density,
                &illuminant,
                normalization,
            )
        };
        let map = |v| rgb_from_log_xyz(v, &adapt, &base_xyz_to_rgb, color_ref);
        super::spectral_lut::apply(
            gpu,
            session,
            params,
            density_cmy,
            profile,
            None,
            scanner_lut_bounds(profile, params),
            &[
                channel_density.as_flattened(),
                &base_density,
                &illuminant,
                &[normalization],
            ],
            logs,
            map,
            |pixels| {
                if !color_ref.has_remap() {
                    return backend.scan_spectral(
                        pixels,
                        &channel_density,
                        &base_density,
                        &illuminant,
                        normalization,
                        &adapt,
                        &base_xyz_to_rgb,
                    );
                }
                let xyz = logs(pixels);
                let mut out = ImageBuf::new(pixels.width, pixels.height);
                out.data
                    .par_chunks_exact_mut(3)
                    .zip(xyz.par_chunks_exact(3))
                    .for_each(|(dst, v)| dst.copy_from_slice(&map([v[0], v[1], v[2]])));
                out
            },
        )
    } else if params.settings.use_scanner_lut {
        let (data_min, data_max) = scanner_lut_bounds(profile, params);
        scan_spectral_via_lut(
            density_cmy,
            &channel_density,
            &base_density,
            &illuminant,
            normalization,
            &adapt,
            &base_xyz_to_rgb,
            data_min,
            data_max,
            params.settings.lut_resolution as usize,
            color_ref,
        )
    } else if color_ref.has_remap() {
        let log_xyz = spektrafilm_gpu::cpu_backend::scan_log_xyz_cpu(
            density_cmy,
            &channel_density,
            &base_density,
            &illuminant,
            normalization,
        );
        let mut rgb = ImageBuf::new(density_cmy.width, density_cmy.height);
        rgb.data
            .par_chunks_exact_mut(3)
            .zip(log_xyz.par_chunks_exact(3))
            .for_each(|(dst, xyz)| {
                let rgb = rgb_from_log_xyz(
                    [xyz[0], xyz[1], xyz[2]],
                    &adapt,
                    &base_xyz_to_rgb,
                    color_ref,
                );
                dst.copy_from_slice(&rgb);
            });
        rgb
    } else {
        backend.scan_spectral(
            density_cmy,
            &channel_density,
            &base_density,
            &illuminant,
            normalization,
            &adapt,
            &base_xyz_to_rgb,
        )
    };

    // White/black correction is fully handled by color_ref's XYZ luminance
    // remap (applied inside the scan paths above). For the combos where no
    // remap is built we apply nothing: scan_film+negative because upstream
    // Python explicitly skips it (`black_white_xyz_correction`: "do not
    // correct negative film scans"), and a positive print paper because
    // upstream crashes there (its printing exposure correction returns None)
    // — unsupported, and unrepresentable with the shipped profiles anyway.

    // Viewing glare (Python: `add_glare(xyz, illuminant_xyz, glare)` between scan_spectral
    // and chromatic adapt + matrix). Since CAT+matrix is linear, we equivalently add
    // glare in RGB space by pre-multiplying the illuminant XYZ through the same matrix.
    //   Python: rgb = M @ (xyz + g*illu) = M@xyz + g*(M@illu)
    //   Rust:   rgb = M @ xyz; then rgb += g * (M@illu)
    let glare = &params.print_render.glare;
    if !params.io.scan_film && glare.active && glare.percent > 0.0 {
        // Illuminant XYZ (Y=1) from the SPD (matches Python `contract('k,kl->l', illu, CMFs)/norm`).
        // Use the unnormalized integration here — the scaling cancels because we apply M next.
        let mut illu_xyz = [0.0f64; 3];
        for i in 0..n_wl {
            illu_xyz[0] += illuminant[i] * spectral::CMF_X[i] as f64;
            illu_xyz[1] += illuminant[i] * spectral::CMF_Y[i] as f64;
            illu_xyz[2] += illuminant[i] * spectral::CMF_Z[i] as f64;
        }
        for c in 0..3 {
            illu_xyz[c] /= normalization;
        }
        // Two-step: M_base @ M_cat @ illu_xyz — same order as the
        // per-pixel scan path so the glare offset stays consistent.
        let xyz_adapt = [
            adapt[0][0] * illu_xyz[0] + adapt[0][1] * illu_xyz[1] + adapt[0][2] * illu_xyz[2],
            adapt[1][0] * illu_xyz[0] + adapt[1][1] * illu_xyz[1] + adapt[1][2] * illu_xyz[2],
            adapt[2][0] * illu_xyz[0] + adapt[2][1] * illu_xyz[1] + adapt[2][2] * illu_xyz[2],
        ];
        let glare_rgb_offset: [Scalar; 3] = [
            from_f64(
                base_xyz_to_rgb[0][0] * xyz_adapt[0]
                    + base_xyz_to_rgb[0][1] * xyz_adapt[1]
                    + base_xyz_to_rgb[0][2] * xyz_adapt[2],
            ),
            from_f64(
                base_xyz_to_rgb[1][0] * xyz_adapt[0]
                    + base_xyz_to_rgb[1][1] * xyz_adapt[1]
                    + base_xyz_to_rgb[1][2] * xyz_adapt[2],
            ),
            from_f64(
                base_xyz_to_rgb[2][0] * xyz_adapt[0]
                    + base_xyz_to_rgb[2][1] * xyz_adapt[1]
                    + base_xyz_to_rgb[2][2] * xyz_adapt[2],
            ),
        ];
        let owned;
        let glare_amount = if let Some(amount) = band_glare {
            amount
        } else {
            owned = spektrafilm_model::glare::compute_random_glare_amount(
                rgb.width,
                rgb.height,
                glare.percent,
                glare.roughness,
                glare.blur,
                42,
            );
            &owned
        };
        spektrafilm_model::glare::add_glare_with_amount(&mut rgb, glare_amount, glare_rgb_offset);
    }

    // Output gamut compression — mirrors Python's `compress_rgb` after
    // XYZ→RGB and glare, before blur/unsharp. No-op when inactive.
    if gamut.is_active() {
        #[cfg(not(feature = "precision-f64"))]
        if let Some(gpu) = gpu.filter(|_| band_glare.is_some()) {
            if !gamut.try_metal(&mut rgb, gpu) {
                gpu.reject();
            }
            return rgb;
        }
        #[cfg(not(feature = "precision-f64"))]
        if let Some(table) = table.filter(|_| band_glare.is_some() && gpu.is_none()) {
            rgb.data.par_chunks_exact_mut(3).for_each(|px| {
                let out = table.sample(gamut, [px[0], px[1], px[2]]);
                px.copy_from_slice(&out);
            });
            return rgb;
        }
        #[cfg(feature = "precision-f64")]
        let _ = table;
        rgb.data.par_chunks_exact_mut(3).for_each(|px| {
            let v = [px[0] as f64, px[1] as f64, px[2] as f64];
            let out = if band_glare.is_some() {
                gamut.compress_scan(v)
            } else {
                gamut.compress(v)
            };
            px[0] = from_f64(out[0]);
            px[1] = from_f64(out[1]);
            px[2] = from_f64(out[2]);
        });
    }

    if band_glare.is_some() {
        return rgb;
    }
    // Lens blur
    if params.scanner.lens_blur > 0.0 {
        rgb = spektrafilm_model::diffusion::apply_gaussian_blur(
            &rgb,
            f64::from(params.scanner.lens_blur),
            backend,
        );
    }

    // Unsharp mask
    let [usm_sigma, usm_amount] = params.scanner.unsharp_mask;
    if usm_sigma > 0.0 && usm_amount > 0.0 {
        rgb =
            spektrafilm_model::diffusion::apply_unsharp_mask(&rgb, usm_sigma, usm_amount, backend);
    }
    super::dump_if_env("SPEKTRAFILM_DUMP_SCAN_LINEAR_RGB", &rgb);

    apply_output_cctf(&mut rgb, &params.io);
    rgb
}

/// Apply the requested scanner encoding to the full floating-point range.
/// Integer writers and displays clip to their own representable range.
pub(crate) fn apply_output_cctf(rgb: &mut ImageBuf, io: &crate::params::IoParams) {
    if !io.output_cctf_encoding {
        return;
    }

    let cctf = io.output_cctf();
    let m = rgb_to_rgb_identity_matrix(&io.output_color_space);
    rgb.data.par_chunks_exact_mut(3).for_each(|px| {
        let [r, g, b] = [px[0] as f64, px[1] as f64, px[2] as f64];
        for (out, row) in px.iter_mut().zip(m) {
            *out = cctf.encode(from_f64(row[0] * r + row[1] * g + row[2] * b));
        }
    });
}

/// Replicate Python `colour.matrix_RGB_to_RGB(cs, cs, 'CAT02')` —
/// returns the redundant near-identity matrix that colour-science
/// computes when src == dst. The result is `M_xyz_to_rgb @ M_rgb_to_xyz`
/// (CAT02 collapses to identity when src/dst whites match), but the
/// product of 4-decimal-rounded sRGB matrices isn't exactly the
/// identity in f64.
pub(crate) fn rgb_to_rgb_identity_matrix(name: &str) -> [[f64; 3]; 3] {
    let space = colorspace::RgbSpace::from_name(name).unwrap_or(colorspace::RgbSpace::Srgb);
    colorspace::mat3_mul3_f64(&space.from_xyz(), &space.to_xyz())
}

pub fn process(
    density_cmy: &ImageBuf,
    profile: &Profile,
    params: &RuntimeParams,
    backend: &dyn ComputeBackend,
    color_ref: &crate::color_reference::ColorReference,
    gamut: &crate::gamut_compression::OutputGamutCompress,
) -> ImageBuf {
    scan(density_cmy, profile, params, backend, color_ref, gamut)
}

pub(crate) fn viewing_illuminant(name: &str) -> spectral::IlluminantSpectrum {
    spectral::named_illuminant(name).unwrap_or(spectral::IlluminantSpectrum {
        samples: &spectral::ILLUMINANT_D50,
        samples_f64: &spectral::ILLUMINANT_D50_F64,
    })
}

pub fn select_illuminant_f64(name: &str) -> &'static [f64] {
    viewing_illuminant(name).samples_f64
}

pub(crate) fn output_colorspace_from_xyz_f64(name: &str) -> [[f64; 3]; 3] {
    colorspace::RgbSpace::from_name(name)
        .unwrap_or(colorspace::RgbSpace::Srgb)
        .from_xyz()
}

#[cfg(test)]
mod transfer_tests {
    use super::*;
    use crate::params::IoParams;

    #[test]
    fn scan_encoding_uses_selected_space_and_leaves_linear_output_untouched() {
        let mut io = IoParams {
            output_color_space: "ITU-R BT.2020".into(),
            output_cctf_encoding: false,
            ..IoParams::default()
        };
        let input = [-0.1, 0.18, 1.5].map(from_f64);
        let mut image = ImageBuf::from_data(1, 1, input.to_vec());
        apply_output_cctf(&mut image, &io);
        assert_eq!(image.data, input);
        io.output_cctf_encoding = true;
        apply_output_cctf(&mut image, &io);
        let expected = [-0.45, 0.4090077288641504, 1.2199816664692549];
        for (sample, reference) in image.data.iter().zip(expected) {
            assert!((*sample as f64 - reference).abs() < 3e-7);
        }
    }
}
