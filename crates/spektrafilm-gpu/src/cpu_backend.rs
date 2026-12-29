use rayon::prelude::*;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::precision::{Scalar, from_f32, from_f64, to_f32};
use spektrafilm_math::spectral;

use crate::{ComputeBackend, Lut3D};

// Pull in BLAS-src so `cblas_dgemm` is available at link time. The
// provider crate (Accelerate on macOS, OpenBLAS elsewhere) is selected
// in this crate's Cargo.toml.
#[cfg(not(any(target_os = "windows", target_os = "android")))]
#[allow(unused_imports)]
use blas_src as _;

use spektrafilm_math::vforce::exp10_inplace;

#[derive(Clone, Copy)]
enum Transpose {
    None,
    Ordinary,
}

/// Single-call dgemm `C[M×N] = A[M×K] · op(B)` in row-major layout.
///
/// We deliberately issue ONE `cblas_dgemm` over the full M rather than
/// splitting M across rayon and dispatching one dgemm per chunk: macOS
/// Accelerate's BLAS is not safe to enter concurrently from multiple
/// threads — concurrent calls corrupt memory and segfault
/// intermittently (reproduced on the scan_film path; latent for every
/// concurrent caller). A single call lets Accelerate parallelise
/// internally and keeps numpy bit-parity, since each output row's
/// K-element dot product was always computed inside one dgemm anyway.
///
/// `trans_b` controls whether B is transposed on the fly; `b` is
/// passed verbatim to BLAS in row-major layout with leading dimension
/// `ldb`.
#[allow(clippy::too_many_arguments)]
fn dgemm_blas(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    m: usize,
    n: usize,
    k: usize,
    trans_b: Transpose,
    ldb: i32,
) {
    assert_eq!(a.len(), m * k, "dgemm_blas: a.len() != m*k");
    assert_eq!(c.len(), m * n, "dgemm_blas: c.len() != m*n");
    #[cfg(not(any(target_os = "windows", target_os = "android")))]
    unsafe {
        cblas::dgemm(
            cblas::Layout::RowMajor,
            cblas::Transpose::None,
            match trans_b {
                Transpose::None => cblas::Transpose::None,
                Transpose::Ordinary => cblas::Transpose::Ordinary,
            },
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a,
            k as i32,
            b,
            ldb,
            0.0,
            c,
            n as i32,
        );
    }
    #[cfg(any(target_os = "windows", target_os = "android"))]
    {
        let _ = ldb;
        c.par_chunks_exact_mut(n).enumerate().for_each(|(row, crow)| {
            for col in 0..n {
                let mut sum = 0.0f64;
                for kk in 0..k {
                    let bv = match trans_b {
                        Transpose::None => b[kk * n + col],
                        Transpose::Ordinary => b[col * k + kk],
                    };
                    sum += a[row * k + kk] * bv;
                }
                crow[col] = sum;
            }
        });
    }
}

pub struct CpuBackend;

impl ComputeBackend for CpuBackend {
    fn colorspace_convert(&self, img: &ImageBuf, matrix: &[[f32; 3]; 3]) -> ImageBuf {
        let m: [[Scalar; 3]; 3] = [
            [
                from_f32(matrix[0][0]),
                from_f32(matrix[0][1]),
                from_f32(matrix[0][2]),
            ],
            [
                from_f32(matrix[1][0]),
                from_f32(matrix[1][1]),
                from_f32(matrix[1][2]),
            ],
            [
                from_f32(matrix[2][0]),
                from_f32(matrix[2][1]),
                from_f32(matrix[2][2]),
            ],
        ];
        let mut out = img.clone();
        out.par_pixels_mut().for_each(|px| {
            let r = px[0];
            let g = px[1];
            let b = px[2];
            px[0] = m[0][0] * r + m[0][1] * g + m[0][2] * b;
            px[1] = m[1][0] * r + m[1][1] * g + m[1][2] * b;
            px[2] = m[2][0] * r + m[2][1] * g + m[2][2] * b;
        });
        out
    }

    fn cctf_encode_srgb(&self, img: &ImageBuf) -> ImageBuf {
        let mut out = img.clone();
        out.data
            .par_iter_mut()
            .for_each(|v| *v = spektrafilm_math::precision::srgb_encode(*v));
        out
    }

    fn cctf_decode_srgb(&self, img: &ImageBuf) -> ImageBuf {
        let mut out = img.clone();
        out.data
            .par_iter_mut()
            .for_each(|v| *v = spektrafilm_math::precision::srgb_decode(*v));
        out
    }

    fn gaussian_blur(&self, img: &ImageBuf, sigma: f32) -> ImageBuf {
        if sigma <= 0.0 {
            return img.clone();
        }
        spektrafilm_math::gaussian::gaussian_blur(img, sigma)
    }

    fn table_lookup(&self, img: &ImageBuf, table_x: &[f32], table_y: &[[f32; 3]]) -> ImageBuf {
        let mut out = img.clone();
        out.par_pixels_mut().for_each(|px| {
            for c in 0..3 {
                let y_col: Vec<f32> = table_y.iter().map(|row| row[c]).collect();
                px[c] = from_f32(spektrafilm_math::interp::interp_1d(
                    table_x,
                    &y_col,
                    to_f32(px[c]),
                ));
            }
        });
        out
    }

    fn lut3d_interp(&self, img: &ImageBuf, lut: &Lut3D) -> ImageBuf {
        let mut out = img.clone();
        let size = lut.size as usize;
        out.par_pixels_mut().for_each(|px| {
            let rgb = spektrafilm_math::lut::trilinear_3d(
                &lut.data,
                size,
                to_f32(px[0]),
                to_f32(px[1]),
                to_f32(px[2]),
            );
            px[0] = from_f32(rgb[0]);
            px[1] = from_f32(rgb[1]);
            px[2] = from_f32(rgb[2]);
        });
        out
    }

    fn name(&self) -> &str {
        "CPU (rayon)"
    }
}

// Preserve the 4096-pixel vForce task alignment, including the final partial
// band. BLAS calls remain sequential. No spatial or random operations here.
const BAND_PIXELS: usize = 1 << 18;
const TILE_PIXELS: usize = 1 << 15;

/// Promote, project and consume one band before proceeding to the next.
/// Scratch is reused across the image, including the two f64 triples
/// (12 MiB total) and the inner 81-wavelength tile (20.25 MiB).
fn project_bands<T>(
    density: &ImageBuf,
    output: &mut [T],
    cd_flat: &[f64],
    base_density: &[f64],
    illuminant: &[f64],
    proj_flat: &[f64],
    mut finish: impl FnMut(&mut [f64], &mut [f64], &mut [T]),
) {
    assert_eq!(density.data.len(), output.len());
    let n_wl = cd_flat.len() / 3;
    let n = density.pixel_count().min(BAND_PIXELS);
    let mut spectral = vec![0.0; n.min(TILE_PIXELS) * n_wl];
    let mut promoted = Vec::with_capacity(n * 3);
    let mut projected = vec![0.0; n * 3];
    for (src, dst) in density
        .data
        .chunks(BAND_PIXELS * 3)
        .zip(output.chunks_mut(BAND_PIXELS * 3))
    {
        // Do not narrow Scalar through f32 on precision-f64 builds.
        src.par_iter()
            .map(|&v| v as f64)
            .collect_into_vec(&mut promoted);
        let values = &mut projected[..src.len()];
        spectral_to_proj_tiled(
            &promoted,
            cd_flat,
            base_density,
            illuminant,
            proj_flat,
            &mut spectral,
            values,
        );
        // The promoted density is dead and may be reused as RGB scratch.
        finish(values, &mut promoted, dst);
    }
}

/// GEMM(density, channel_densityᵀ) → 10^(-…)*illuminant → GEMM(·, proj).
fn spectral_to_proj_tiled(
    density_f64: &[f64],
    cd_flat: &[f64],
    base_density: &[f64],
    illuminant: &[f64],
    proj_flat: &[f64],
    spectral: &mut [f64],
    out: &mut [f64],
) {
    const ROWS_PER_TASK: usize = 4096;
    let n_pix = density_f64.len() / 3;
    let n_wl = cd_flat.len() / 3;
    let has_base = !base_density.is_empty() && base_density.len() >= n_wl;
    let mut start = 0;
    while start < n_pix {
        let tpx = (n_pix - start).min(TILE_PIXELS);
        let spec = &mut spectral[..tpx * n_wl];
        // GEMM 1: spec [tpx × n_wl] = density [tpx × 3] · channel_densityᵀ [3 × n_wl]
        dgemm_blas(
            &density_f64[start * 3..(start + tpx) * 3],
            cd_flat,
            spec,
            tpx,
            n_wl,
            3,
            Transpose::Ordinary,
            3,
        );
        // Three-pass vForce: -(d + base) → 10^x → ×illuminant (NaN→0).
        spec.par_chunks_mut(ROWS_PER_TASK * n_wl).for_each(|chunk| {
            if has_base {
                for row in chunk.chunks_exact_mut(n_wl) {
                    for wl in 0..n_wl {
                        row[wl] = -(row[wl] + base_density[wl]);
                    }
                }
            } else {
                for v in chunk.iter_mut() {
                    *v = -*v;
                }
            }
            exp10_inplace(chunk);
            for row in chunk.chunks_exact_mut(n_wl) {
                for wl in 0..n_wl {
                    let t = row[wl] * illuminant[wl];
                    row[wl] = if t.is_nan() { 0.0 } else { t };
                }
            }
        });
        // GEMM 2: out [tpx × 3] = spec [tpx × n_wl] · proj [n_wl × 3]
        dgemm_blas(
            spec,
            proj_flat,
            &mut out[start * 3..(start + tpx) * 3],
            tpx,
            3,
            n_wl,
            Transpose::None,
            3,
        );
        start += tpx;
    }
}

/// Same spectral-integration core as `scan_spectral_cpu`, but stops at
/// `log_xyz = log10(max(xyz / normalization, 0) + 1e-10)` — i.e. it
/// mirrors Python's `cmy_to_log_xyz` *exactly*. Used to build the
/// scanner LUT so the PCHIP-interpolated function is the same one
/// Python interpolates (not the post-`10^x`-CAT-matrix surface, which
/// would diverge sub-LSB from Python's output).
///
/// Returns a flat `n_pix × 3` f64 row-major buffer of log10 XYZ values.
pub fn scan_log_xyz_cpu(
    density_cmy: &ImageBuf,
    channel_density: &[[f64; 3]],
    base_density: &[f64],
    illuminant: &[f64],
    normalization: f64,
) -> Vec<f64> {
    let n_wl = channel_density
        .len()
        .min(illuminant.len())
        .min(spectral::N_WAVELENGTHS);
    let cd_flat: Vec<f64> = channel_density[..n_wl]
        .iter()
        .flat_map(|r| [r[0], r[1], r[2]])
        .collect();
    let mut cmf_flat = Vec::with_capacity(n_wl * 3);
    for wl in 0..n_wl {
        cmf_flat.push(spectral::CMF_X_F64[wl]);
        cmf_flat.push(spectral::CMF_Y_F64[wl]);
        cmf_flat.push(spectral::CMF_Z_F64[wl]);
    }
    let inv_norm = 1.0 / normalization;
    let mut log_xyz = vec![0.0; density_cmy.data.len()];
    project_bands(
        density_cmy,
        &mut log_xyz,
        &cd_flat,
        base_density,
        illuminant,
        &cmf_flat,
        |xyz, _, dst| {
            // No log/exp round trip on this path: LUT interpolation happens in log XYZ.
            dst.par_iter_mut().zip(xyz.par_iter()).for_each(|(d, &v)| {
                let after_norm = v * inv_norm;
                *d = (after_norm.max(0.0) + 1e-10).log10();
            });
        },
    );
    log_xyz
}

/// CPU spectral scanning: density CMY → RGB via 81-wavelength spectral integration.
/// All inputs are f64 for Python parity. Python: `density_to_light` → einsum CMFs / norm.
/// CPU spectral scanning: print/film density → final RGB via spectral
/// integration. BLAS-backed GEMMs for numpy parity (same Accelerate
/// BLAS that numpy uses on macOS).
///
/// Algorithm:
///   1. density_spectral = density_cmy @ channel_density.T + base_density
///   2. light             = 10^(-density_spectral) * illuminant   (NaN → 0)
///   3. xyz               = light @ CMF                            (CMF = [n_wl × 3] of X,Y,Z)
///   4. rgb               = (xyz / normalization) @ xyz_to_rgb.T
pub fn scan_spectral_cpu(
    density_cmy: &ImageBuf,
    channel_density: &[[f64; 3]],
    base_density: &[f64],
    illuminant: &[f64],
    normalization: f64,
    cat: &[[f64; 3]; 3],
    xyz_to_rgb: &[[f64; 3]; 3],
) -> ImageBuf {
    let n_wl = channel_density
        .len()
        .min(illuminant.len())
        .min(spectral::N_WAVELENGTHS);
    let cd_flat: Vec<f64> = channel_density[..n_wl]
        .iter()
        .flat_map(|r| [r[0], r[1], r[2]])
        .collect();
    let mut cmf_flat = Vec::with_capacity(n_wl * 3);
    for wl in 0..n_wl {
        cmf_flat.push(spectral::CMF_X_F64[wl]);
        cmf_flat.push(spectral::CMF_Y_F64[wl]);
        cmf_flat.push(spectral::CMF_Z_F64[wl]);
    }
    let xyz_to_rgb_flat: Vec<f64> = xyz_to_rgb.iter().flat_map(|r| [r[0], r[1], r[2]]).collect();
    let mut rgb = ImageBuf::new(density_cmy.width, density_cmy.height);
    project_bands(
        density_cmy,
        &mut rgb.data,
        &cd_flat,
        base_density,
        illuminant,
        &cmf_flat,
        |xyz, scratch, dst| {
            scan_rgb_band(xyz, scratch, dst, normalization, cat, &xyz_to_rgb_flat);
        },
    );
    rgb
}

fn scan_rgb_band(
    xyz_flat: &mut [f64],
    rgb_flat: &mut [f64],
    rgb: &mut [Scalar],
    normalization: f64,
    cat: &[[f64; 3]; 3],
    xyz_to_rgb_flat: &[f64],
) {
    // Python's `_density_to_rgb` does:
    //   log_xyz = log10(max(xyz/norm, 0) + 1e-10)
    //   xyz_again = 10**log_xyz
    //   rgb = colour.XYZ_to_RGB(xyz_again, ...)
    // The log/exp roundtrip introduces a small but reproducible
    // precision noise — `10**log10(x + 1e-10)` ≠ `x` after f64
    // arithmetic. We replicate it bit-for-bit so the residual error
    // at the final stage matches numpy.
    // Fuse the normalization log/exp roundtrip with the per-pixel CAT
    // multiply. xyz_flat is interleaved [X,Y,Z]; one parallel chunk
    // per pixel handles all three components, replacing two serial
    // passes (3·n_pix scalar log10+powf, then 9·n_pix muls).
    let inv_norm = 1.0 / normalization;
    xyz_flat.par_chunks_exact_mut(3).for_each(|px| {
        let mut tmp = [0.0f64; 3];
        for k in 0..3 {
            let after_norm = px[k] * inv_norm;
            let log_xyz = (after_norm.max(0.0) + 1e-10).log10();
            tmp[k] = 10.0f64.powf(log_xyz);
        }
        // Apply CAT (xyz_adapted = cat @ xyz). Python's `colour.XYZ_to_RGB`
        // calls `vecmul(M_CAT, XYZ)` and `vecmul(matrix_XYZ_to_RGB, ...)`
        // as two sequential matmuls; collapsing loses ~1 ULP per output.
        px[0] = cat[0][0] * tmp[0] + cat[0][1] * tmp[1] + cat[0][2] * tmp[2];
        px[1] = cat[1][0] * tmp[0] + cat[1][1] * tmp[1] + cat[1][2] * tmp[2];
        px[2] = cat[2][0] * tmp[0] + cat[2][1] * tmp[1] + cat[2][2] * tmp[2];
    });

    // ── rgb = xyz_adapted @ xyz_to_rgb.T
    dgemm_blas(
        xyz_flat,
        xyz_to_rgb_flat,
        rgb_flat,
        xyz_flat.len() / 3,
        3,
        3,
        Transpose::Ordinary,
        3,
    );

    rgb.par_iter_mut()
        .zip(rgb_flat.par_iter())
        .for_each(|(dst, &src)| *dst = from_f64(src));
}

/// CPU spectral printing: film density → print log-exposure via spectral integration.
/// All inputs are f64 for Python parity. Uses BLAS GEMM for the two
/// reductions, matching numpy's einsum bit-for-bit on macOS Accelerate.
///
/// Algorithm (mirrors `spektrafilm/model/emulsion.py:compute_density_spectral`
/// + `spektrafilm/utils/conversions.py:density_to_light` + the
/// `einsum("ijk,kl->ijl", light, sensitivity)` in `printing.py`):
///   1. density_spectral = density_cmy @ channel_density.T + base_density
///   2. light             = 10^(-density_spectral) * illuminant   (NaN → 0)
///   3. raw               = light @ sensitivity
///   4. output            = log10(max(raw * normalization, 0) + 1e-10)
pub fn print_spectral_cpu(
    density_cmy: &ImageBuf,
    channel_density: &[[f64; 3]],
    base_density: &[f64],
    illuminant: &[f64],
    sensitivity: &[[f64; 3]],
    normalization_factor: f64,
    preflash: [f64; 3],
) -> ImageBuf {
    let n_wl = channel_density
        .len()
        .min(illuminant.len())
        .min(sensitivity.len());
    let cd_flat: Vec<f64> = channel_density[..n_wl]
        .iter()
        .flat_map(|r| [r[0], r[1], r[2]])
        .collect();

    // raw [n_pix × 3] = (10^(-(density·channel_densityᵀ + base)) · illuminant) @ sensitivity.
    // Tiled over pixels so the [tile × n_wl] spectral intermediate stays bounded
    // at high resolution (see `spectral_to_proj_tiled`).
    let sens_flat: Vec<f64> = sensitivity[..n_wl]
        .iter()
        .flat_map(|r| [r[0], r[1], r[2]])
        .collect();
    let mut output = ImageBuf::new(density_cmy.width, density_cmy.height);
    project_bands(
        density_cmy,
        &mut output.data,
        &cd_flat,
        base_density,
        illuminant,
        &sens_flat,
        |raw_flat, _, out| {
            // Preflash must be included before taking the log, including LUT generation.
            out.par_chunks_exact_mut(3)
                .zip(raw_flat.par_chunks_exact(3))
                .for_each(|(dst, src)| {
                    for c in 0..3 {
                        let v = src[c] * normalization_factor + preflash[c];
                        dst[c] = from_f64((v.max(0.0) + 1e-10).log10());
                    }
                });
        },
    );
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use spektrafilm_math::precision::{srgb_decode, srgb_encode};

    #[test]
    fn projection_reuses_scratch_without_changing_partial_bands() {
        // A prime-length motif puts every tile boundary at a different phase.
        // 513² pixels cross a full band and end in a partial inner tile.
        let motif = ImageBuf::from_data(
            67,
            1,
            (0..67 * 3)
                .map(|i| from_f64(f64::from(i % 29) / 16.0))
                .collect(),
        );
        let mut full = ImageBuf::new(513, 513);
        for (v, sample) in full.data.iter_mut().zip(motif.data.iter().cycle()) {
            *v = *sample;
        }
        const ID: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let print = |d: &ImageBuf| {
            print_spectral_cpu(d, &ID, &[0.1; 3], &[1.0; 3], &ID, 1.5, [0.0, 0.1, 0.2])
        };
        let scan = |d: &ImageBuf| scan_spectral_cpu(d, &ID, &[], &[0.0, 1.0, 0.0], 1.3, &ID, &ID);
        for render in [print as fn(&ImageBuf) -> ImageBuf, scan] {
            let expected = render(&motif);
            let actual = render(&full);
            assert_eq!((actual.width, actual.height), (513, 513));
            for (v, reference) in actual.data.iter().zip(expected.data.iter().cycle()) {
                assert_eq!(v.to_bits(), reference.to_bits());
            }
        }
        let logs = |d| scan_log_xyz_cpu(d, &ID, &[], &[0.0, 1.0, 0.0], 1.3);
        let reference = logs(&motif);
        let actual = logs(&full);
        assert_eq!(actual.len(), full.data.len());
        for (v, expected) in actual.iter().zip(reference.iter().cycle()) {
            assert_eq!(v.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn test_srgb_roundtrip() {
        for &v in &[0.0_f64, 0.001, 0.01, 0.1, 0.5, 0.9, 1.0] {
            let s = from_f64(v);
            let encoded = srgb_encode(s);
            let decoded = srgb_decode(encoded);
            assert!(
                (s - decoded).abs() < from_f64(1e-5),
                "roundtrip failed for {v}: got {decoded}"
            );
        }
    }

    #[test]
    fn test_colorspace_convert_identity() {
        let identity = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let img = ImageBuf::from_data(
            2,
            1,
            vec![
                from_f64(0.2),
                from_f64(0.4),
                from_f64(0.6),
                from_f64(0.8),
                from_f64(0.1),
                from_f64(0.3),
            ],
        );
        let backend = CpuBackend;
        let out = backend.colorspace_convert(&img, &identity);
        assert_eq!(img.data, out.data);
    }
}
