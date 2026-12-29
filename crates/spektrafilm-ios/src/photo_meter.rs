//! Bound the influence of sparse superwhite samples on *new* v2 photo
//! readings. The upstream seven spatial patterns, LUT baker and references
//! remain unchanged. The rendering pipeline receives the original pixels
//! and an explicit EV, never this metering thumbnail.
use super::{ImageBuf, RuntimeParams};
use spektrafilm_core::stages::filming;
use spektrafilm_math::{
    precision::{from_f64, to_f64},
    resize::{Interpolation, resize, scaled_dimensions},
    spectral::colorspace_to_xyz_f64,
};

pub(super) fn resolve(image: &ImageBuf, params: &RuntimeParams) -> Option<f64> {
    if !params.camera.auto_exposure
        || params.camera.locked_autoexposure_ev.is_some()
        || params.film_render.grain.grain_version != 2
        || params.io.input_cctf_decoding
        || image.data.is_empty()
    {
        return filming::resolved_autoexposure_ev(image, params);
    }

    // Match filming::measure_autoexposure_ev_with_cctf exactly. All photo
    // readers have already linearized their input. The pinned meter takes
    // this <=256 grid as-is, so there is only one Gaussian downsample.
    const EDGE: u32 = 256;
    let long = image.width.max(image.height);
    let mut grid = if long > EDGE {
        let size = scaled_dimensions(image.width, image.height, f64::from(EDGE) / f64::from(long));
        resize(image, size, Interpolation::Nearest)
    } else {
        image.clone()
    };
    let [r, g, b] = colorspace_to_xyz_f64(&params.io.input_color_space)[1];
    let y = |rgb: &[spektrafilm_math::Scalar]| {
        r * to_f64(rgb[0]) + g * to_f64(rgb[1]) + b * to_f64(rgb[2])
    };
    let mut excess = 0.;
    let mut levels = Vec::with_capacity(grid.pixel_count());
    for rgb in grid.data.chunks_exact_mut(3) {
        let mut v = y(rgb);
        if !v.is_finite() {
            rgb.fill(0.);
            v = 0.;
        }
        // A 100x pin light cannot turn on protection across the whole
        // frame. Each sample can contribute at most one unit of excess.
        excess += (v - 1.).clamp(0., 1.);
        levels.push(v.clamp(0., 1.));
    }
    if excess > 0. {
        let ceiling = robust_white(&mut levels, excess);
        // Only Y enters the meter. Use a neutral of equal luminance at
        // the ceiling rather than clipping RGB channels independently.
        let white = from_f64(ceiling / (r + g + b));
        for rgb in grid.data.chunks_exact_mut(3) {
            let v = y(rgb);
            if v > ceiling {
                rgb.fill(white);
            } else if v < 0. {
                rgb.fill(0.);
            }
        }
    }
    filming::resolved_autoexposure_ev(&grid, params)
}

// Estimate ambient brightness from the lower 7/8. Leave a stop of
// headroom, with a floor three stops below middle gray and a ceiling at
// diffuse white. Do not use the cutoff sample itself as the limit: its
// value can jump from black to white as a window crosses 1/8 coverage.
// Ease into the adaptive limit over 0..5% equivalent superwhite coverage;
// with no superwhites the original SDR samples pass through bit-for-bit.
fn robust_white(levels: &mut [f64], excess: f64) -> f64 {
    let n = levels.len();
    let keep = (n - n.div_ceil(8)).max(1);
    let (lower, pivot, _) = levels.select_nth_unstable_by(keep - 1, f64::total_cmp);
    let mean = (lower.iter().sum::<f64>() + *pivot) / keep as f64;
    let limit = (2. * mean).clamp(0.184 / 8., 1.);
    let t = (excess / (0.05 * n as f64)).min(1.);
    (1. - t) + t * limit
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_params;

    const PATTERNS: [&str; 7] = [
        "average",
        "center_weighted",
        "matrix",
        "multi_zone",
        "partial",
        "median",
        "highlight_weighted",
    ];

    fn params(method: &str) -> RuntimeParams {
        let mut p = RuntimeParams::default();
        p.io.input_color_space = "sRGB".into();
        p.io.input_cctf_decoding = false;
        p.camera.auto_exposure = true;
        p.camera.auto_exposure_method = method.into();
        p.film_render.grain.grain_version = 2;
        p
    }

    fn scene(w: u32, h: u32, subject: f64, window: f64) -> ImageBuf {
        let mut im = ImageBuf::new(w, h);
        for (i, px) in im.data.chunks_exact_mut(3).enumerate() {
            // 32% by 25% = exactly 8% at both test sizes.
            let win = i as u32 % w < w * 8 / 25 && i as u32 / w < h / 4;
            px.fill(from_f64(if win { window } else { subject }));
        }
        im
    }

    #[test]
    fn hdr_window_does_not_set_the_exposure_of_the_room() {
        for (w, h) in [(200, 152), (800, 600)] {
            for subject in [0.025, 0.184, 0.217] {
                let room = scene(w, h, subject, subject);
                let window = scene(w, h, subject, 20.);
                let original = window.data.clone();
                for method in PATTERNS {
                    let p = params(method);
                    let a = resolve(&room, &p).unwrap();
                    let old = filming::resolved_autoexposure_ev(&window, &p).unwrap();
                    let b = resolve(&window, &p).unwrap();
                    assert!(a.is_finite() && b.is_finite());
                    let tolerance = if method == "highlight_weighted" {
                        0.50
                    } else {
                        0.25
                    };
                    assert!(
                        (a - b).abs() <= tolerance,
                        "{method} {subject} {w}: {a} -> {b}"
                    );
                    if method == "average" {
                        assert!((a - old).abs() > 1.5);
                    }
                    if subject == 0.184 && w == 800 {
                        println!("{method} room={a:.6} old={old:.6} new={b:.6}");
                    }
                }
                assert_eq!(window.data, original);
            }
        }
    }

    #[test]
    fn sdr_and_uniform_tones_retain_the_pinned_reading() {
        let mut chart = scene(400, 300, 0., 0.);
        for (i, sample) in chart.data.iter_mut().enumerate() {
            *sample = from_f64(((37 * i) % 253) as f64 / 252.);
        }
        for method in PATTERNS {
            let p = params(method);
            assert_eq!(
                resolve(&chart, &p),
                filming::resolved_autoexposure_ev(&chart, &p)
            );
            for v in [0., 0.0184, 0.184, 0.736, 1., 20.] {
                let flat = scene(64, 48, v, v);
                let ev = resolve(&flat, &p).unwrap();
                let expected = if v == 0. {
                    0.
                } else {
                    (0.184 / v.min(1.)).log2()
                };
                assert!((expected - ev).abs() < 0.001, "{method} {v} {ev}");
            }
        }
    }

    #[test]
    fn legacy_absent_version_locks_and_manual_exposure_are_untouched() {
        let image = scene(200, 152, 0.184, 20.);
        for json in [
            r#"{"camera":{"auto_exposure":true}}"#,
            r#"{"camera":{"auto_exposure":true},"gilt":{"grain_version":1}}"#,
        ] {
            let mut p = runtime_params(json, "kodak_gold_200", "kodak_portra_endura")
                .unwrap()
                .params;
            p.io.input_color_space = "sRGB".into();
            p.io.input_cctf_decoding = false;
            for method in PATTERNS {
                p.camera.auto_exposure_method = method.into();
                assert_eq!(
                    resolve(&image, &p),
                    filming::resolved_autoexposure_ev(&image, &p)
                );
            }
        }
        for method in PATTERNS {
            let mut p = params(method);
            for ev in [-2.02, -0.24, 0., 0.625] {
                p.camera.locked_autoexposure_ev = Some(ev);
                assert_eq!(resolve(&image, &p).unwrap().to_bits(), ev.to_bits());
            }
            p.camera.auto_exposure = false;
            assert_eq!(resolve(&image, &p), None);
        }
    }

    #[test]
    fn trimming_is_continuous_across_one_eighth_and_black_ambient() {
        let p = params("average");
        let mut readings = Vec::new();
        for ambient in [0., 1e-12, 0.03] {
            let mut im = scene(256, 256, ambient, ambient);
            im.data[..8192 * 3].fill(from_f64(4.));
            let a = resolve(&im, &p).unwrap();
            im.data[8192 * 3..8193 * 3].fill(from_f64(4.));
            let b = resolve(&im, &p).unwrap();
            assert!((a - b).abs() < 0.005, "{ambient}: {a} -> {b}");
            readings.push(a);
        }
        assert!((readings[0] - readings[1]).abs() < 1e-5);
    }

    #[test]
    fn bright_fields_and_point_sources_are_bounded() {
        let mut dot = scene(200, 152, 0.184, 0.184);
        dot.data[..3].fill(from_f64(1e12));
        let mut invalid = dot.clone();
        invalid.data[0] = from_f64(f64::NAN);
        invalid.data[3] = from_f64(f64::INFINITY);
        for pattern in PATTERNS {
            let p = params(pattern);
            let point = resolve(&dot, &p).unwrap();
            assert!(
                point.is_finite() && point.abs() < 0.05,
                "{pattern}: {point}"
            );
            assert!(resolve(&invalid, &p).unwrap().is_finite());
            let wide = scene(200, 152, 4., 0.184);
            assert!(resolve(&wide, &p).unwrap() < -1.5, "{pattern}");
        }
    }
}
