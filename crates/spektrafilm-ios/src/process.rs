//! Gilt darkroom processes operate on a private profile before spectral calibration.
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde_json::Value;
use spektrafilm_core::{params::RuntimeParams, pipeline::Pipeline, profile::Profile};
use spektrafilm_gpu::cpu_backend::CpuBackend;
use spektrafilm_math::{
    image::ImageBuf,
    precision::{from_f32, to_f32},
    spectral::colorspace_to_xyz,
};

#[derive(Default, Debug)]
pub(super) struct Process {
    pub(super) years: f64,
    pub(super) silver: f64,
    pub(super) latitude: bool,
    pub lab_scan: bool,
    pub edge: Option<String>,
}

impl Process {
    pub fn active(&self) -> bool {
        self.years > 0.0
            || self.silver > 0.0
            || self.latitude
            || self.lab_scan
            || self.edge.is_some()
    }
    pub fn parse(value: Value) -> Result<Self> {
        let obj = value.as_object().context("invalid darkroom processes")?;
        let mut p = Self::default();
        for (key, value) in obj {
            match key.as_str() {
                "expired_years" => {
                    p.years = value.as_f64().context("invalid film age")?;
                    ensure!(
                        (0.0..=30.0).contains(&p.years) && p.years.fract() == 0.0,
                        "invalid film age"
                    );
                }
                "bleach_bypass" => {
                    p.silver = value.as_f64().context("invalid retained silver")?;
                    ensure!((0.0..=1.0).contains(&p.silver), "invalid retained silver");
                }
                "auto_latitude" => {
                    p.latitude = value.as_bool().context("invalid latitude switch")?
                }
                "lab_scan" => p.lab_scan = value.as_bool().context("invalid lab scan switch")?,
                "edge_label" => {
                    let s = value.as_str().context("invalid stock marking")?;
                    ensure!(
                        !s.is_empty()
                            && s.len() <= 64
                            && s.chars().all(|c| c.is_ascii_uppercase()
                                || c.is_ascii_digit()
                                || matches!(c, ' ' | '-')),
                        "invalid stock marking"
                    );
                    p.edge = Some(s.to_owned());
                }
                _ => anyhow::bail!("unknown darkroom process {key}"),
            }
        }
        Ok(p)
    }

    pub fn prepare(&self, film: &mut Profile, params: &mut RuntimeParams) -> Result<()> {
        ensure!(
            self.edge.is_none() || params.camera.film_format_mm == 35.0,
            "stock markings require 35 mm"
        );
        ensure!(
            !self.lab_scan || params.io.scan_film,
            "lab scan requires direct scan"
        );
        if self.years == 0.0 && self.silver == 0.0 && !self.lab_scan {
            return Ok(());
        }
        ensure!(
            film.is_color() && film.is_negative() && film.is_filming(),
            "process requires a color negative"
        );
        let d = &mut film.data;
        // An empirical stock model, not a prediction for a particular storage
        // temperature. Use the same reduced wavelength for all emulsion layers.
        // Wavelength labels and base + fog are optional in core profiles.
        let blue = |i: usize| {
            let nm = d
                .wavelengths
                .get(i)
                .copied()
                .unwrap_or(380.0 + i as f64 * 5.0);
            ((580.0 - nm) / 200.0).clamp(-1.0, 1.0)
        };
        if self.years > 0.0 {
            // First-order loss of susceptible sites (18-year half-life).
            // Apply surviving fraction to sensitivity, and the transmission
            // loss from fogged sites to the base. The weak spectral tilt keeps
            // the drift small even at 30 years. Missing spectral samples stay
            // missing, including in the profile's serialized density column.
            let aged = 1.0 - (-self.years / 18.0).exp2();
            for (i, row) in d.log_sensitivity.iter_mut().enumerate() {
                let slope = blue(i);
                let speed = (1.0 - aged * (0.72 + 0.04 * slope)).log10();
                for s in row {
                    if s.is_finite() {
                        *s += speed;
                    }
                }
                if let Some(base) = d.base_density.get_mut(i).filter(|v| v.is_finite()) {
                    *base -= (1.0 - aged * (0.26 + 0.03 * slope)).log10();
                    if let Some(row) = d.base_density_rows.get_mut(i) {
                        row.fill(*base);
                    }
                }
            }
            // Fewer independent sites in the same area increase granularity.
            let grain = &mut params.film_render.grain;
            if grain.active {
                grain.agx_particle_area_um2 /= 1.0 - 0.22 * aged;
            }
        }
        if self.silver > 0.0 {
            // Model partial coverage by silver deposits. Average the light
            // transmitted through clear and covered areas, then convert it
            // back to optical density. Each layer's measured dye peak sets
            // its deposit optical depth. Overlap with strong dye absorption
            // modestly reduces the extra attenuation in those bands.
            let mut peaks = [0.0_f64; 3];
            for row in &d.channel_density {
                for (peak, &value) in peaks.iter_mut().zip(row) {
                    if value.is_finite() {
                        *peak = peak.max(value);
                    }
                }
            }
            // At most 55% coverage keeps transmittance >= 0.45. The weak
            // wavelength tilt models scattering without tinting neutral stock.
            let coverage = 0.55 * self.silver;
            for (i, row) in d.channel_density.iter_mut().enumerate() {
                let scatter = 1.0 + 0.018 * blue(i);
                for (value, peak) in row.iter_mut().zip(peaks) {
                    if value.is_finite() {
                        let depth = scatter * (1.35 * peak - 0.15 * value.max(0.0));
                        let transmission = 1.0 + coverage * (-depth).exp_m1();
                        *value -= transmission.log10();
                    }
                }
            }
        }
        Ok(())
    }

    pub fn shape_exposure(&self, pipeline: &Pipeline, image: &mut ImageBuf) {
        if !self.latitude {
            return;
        }
        let (low, high) = latitude(&step_wedge(pipeline));
        let params = &pipeline.params;
        let y = colorspace_to_xyz(&params.io.input_color_space)[1];
        let meter = params.camera.locked_autoexposure_ev.unwrap_or(0.0) as f32;
        let scale = (meter + params.camera.exposure_compensation_ev).exp2() / 0.18;
        let foot = (-low).exp2();
        let shoulder = high.exp2();
        image.data.par_chunks_exact_mut(3).for_each(|rgb| {
            let level =
                (to_f32(rgb[0]) * y[0] + to_f32(rgb[1]) * y[1] + to_f32(rgb[2]) * y[2]) * scale;
            if level <= 0.0 || !level.is_finite() || (foot..=shoulder).contains(&level) {
                return;
            }
            let ev = level.log2();
            let shift = if ev < 0.0 {
                roll(-ev, low)
            } else {
                -roll(ev, high)
            };
            let gain = from_f32(shift.exp2());
            for v in rgb {
                *v *= gain;
            }
        });
    }
}

// A small neutral step wedge measures the active film *and* receiver. Turn
// spatial effects and the scene meter off, keeping the selected process, paper
// calibration, spectral filters and scanner corrections. No second scene meter.
pub(super) fn reference_pipeline(pipeline: &Pipeline) -> Pipeline {
    let mut reference = pipeline.clone();
    let p = &mut reference.params;
    p.io.crop = false;
    p.io.upscale_factor = 1.0;
    p.settings.preview_mode = false;
    // Keep the tiny latitude, LabScan and marking references exact. A small
    // interpolation error at a threshold can change a whole frame's mapping.
    p.settings.use_enlarger_lut = false;
    p.settings.use_scanner_lut = false;
    p.camera.auto_exposure = false;
    p.camera.locked_autoexposure_ev = None;
    p.camera.exposure_compensation_ev = 0.0;
    p.camera.diffusion_filter.active = false;
    p.camera.lens_blur_um = 0.0;
    p.film_render.grain.active = false;
    p.film_render.halation.active = false;
    p.film_render.halation.boost_ev = 0.0;
    p.film_render.dir_couplers.diffusion_size_um = 0.0;
    p.film_render.dir_couplers.diffusion_tail_um = 0.0;
    p.enlarger.diffusion_filter.active = false;
    p.enlarger.lens_blur = 0.0;
    p.print_render.glare.active = false;
    p.scanner.lens_blur = 0.0;
    p.scanner.unsharp_mask = [0.0; 2];
    reference
}

fn step_wedge(pipeline: &Pipeline) -> [f32; 81] {
    let reference = reference_pipeline(pipeline);
    let y = colorspace_to_xyz(&reference.params.io.output_color_space)[1];
    let mut wedge = ImageBuf::new(81, 1);
    for (i, pixel) in wedge.pixels_mut().enumerate() {
        pixel.fill(from_f32(0.18 * ((i as f32 - 40.0) * 0.25).exp2()));
    }
    let response = reference.process(wedge, &CpuBackend);
    std::array::from_fn(|i| {
        let [r, g, b] = response.get(i as u32, 0).map(to_f32);
        (y[0] * r + y[1] * g + y[2] * b).max(0.0).sqrt()
    })
}

// Find where half-stop contrast drops below 20% of the middle-grey slope.
// Start easing in halfway to that point, preserving at least ±1 EV exactly.
fn latitude(response: &[f32; 81]) -> (f32, f32) {
    let gradient = |i: usize| (response[i + 1] - response[i - 1]).abs();
    let floor = 0.2 * gradient(40);
    let knee = |sign: i32| {
        let n = (1..40)
            .find(|n| gradient((40 + sign * n) as usize) <= floor)
            .unwrap_or(40);
        (n as f32 * 0.125).max(1.0)
    };
    (knee(-1), knee(1))
}

// Smooth onset, bounded to three stops, with strictly positive residual slope.
fn roll(ev: f32, knee: f32) -> f32 {
    let excess = (ev - knee).max(0.0);
    3.0 * excess * excess / (9.0 + excess * excess)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validate_processes_and_identity() {
        assert!(
            !Process::parse(
                json!({"expired_years":0,"bleach_bypass":0,"auto_latitude":false,"lab_scan":false})
            )
            .unwrap()
            .active()
        );
        for invalid in [
            json!({"expired_years":0.1}),
            json!({"expired_years":31}),
            json!({"lab_scan":1}),
            json!({"bleach_bypass":-0.1}),
            json!({"edge_label":"\n"}),
            json!({"unknown":true}),
        ] {
            assert!(Process::parse(invalid).is_err());
        }
    }

    #[test]
    fn negative_processes_are_monotone_over_the_full_slider_ranges() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        for name in [
            "kodak_gold_200",
            "fujifilm_c200",
            "kodak_portra_400",
            "kodak_vision3_500t",
        ] {
            let fresh = spektrafilm_core::profile::load_profile_by_name(&dir, name).unwrap();
            let mut previous = fresh.clone();
            let mut previous_area = 0.0;
            for year in 0..=30 {
                let mut film = fresh.clone();
                let mut params = RuntimeParams::default();
                params.film_render.grain.active = true;
                Process::parse(json!({"expired_years":year}))
                    .unwrap()
                    .prepare(&mut film, &mut params)
                    .unwrap();
                let area = params.film_render.grain.agx_particle_area_um2;
                assert!(area.is_finite() && area > previous_area);
                previous_area = area;
                let d = &film.data;
                for (i, &base) in d.base_density.iter().enumerate() {
                    let before = previous.data.base_density[i];
                    if before.is_finite() {
                        let delta = base - before;
                        assert!(if year == 0 {
                            delta == 0.0
                        } else {
                            delta > 0.0 && delta < 0.01
                        });
                        assert!(base - fresh.data.base_density[i] < 0.10);
                        assert!(d.base_density_rows[i].iter().all(|&v| v == base));
                    } else {
                        assert_eq!(base.to_bits(), before.to_bits());
                    }
                    for (&old, &new) in previous.data.log_sensitivity[i]
                        .iter()
                        .zip(&d.log_sensitivity[i])
                    {
                        if old.is_finite() {
                            let delta = old - new;
                            assert!(if year == 0 {
                                delta == 0.0
                            } else {
                                delta > 0.0 && delta < 0.02
                            });
                        } else {
                            assert_eq!(old.to_bits(), new.to_bits());
                        }
                    }
                }
                previous = film;
            }
            for percent in 0..=100 {
                let mut film = fresh.clone();
                let mut params = RuntimeParams::default();
                Process::parse(json!({"expired_years":30,"bleach_bypass":percent as f64/100.0}))
                    .unwrap()
                    .prepare(&mut film, &mut params)
                    .unwrap();
                for (&old, &new) in previous
                    .data
                    .channel_density
                    .iter()
                    .flatten()
                    .zip(film.data.channel_density.iter().flatten())
                {
                    if old.is_finite() {
                        let delta = new - old;
                        assert!(if percent == 0 {
                            delta == 0.0
                        } else {
                            delta > 0.0 && delta < 0.02
                        });
                    } else {
                        assert_eq!(old.to_bits(), new.to_bits());
                    }
                }
                previous = film;
            }
            assert_eq!(fresh.data.density_curves, previous.data.density_curves);
        }
    }

    #[test]
    fn stress_combined_controls_on_linear_exposure_wedge() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let load =
            |name: &str| spektrafilm_core::profile::load_profile_by_name(&dir, name).unwrap();
        let extreme = Process::parse(json!({"expired_years":30,"bleach_bypass":1})).unwrap();
        for name in ["fujifilm_provia_100f", "kodak_doublex"] {
            assert!(
                extreme
                    .prepare(&mut load(name), &mut RuntimeParams::default())
                    .is_err()
            );
        }
        for name in ["kodak_gold_200", "fujifilm_c200", "kodak_vision3_500t"] {
            let mut params = RuntimeParams::default();
            params.io.input_cctf_decoding = false;
            params.io.output_cctf_encoding = false;
            let mut film = load(name);
            extreme.prepare(&mut film, &mut params).unwrap();
            let p = Pipeline::new_with_spectral(film, load("kodak_portra_endura"), params, &dir)
                .unwrap();
            let mut chart = ImageBuf::new(81, 1);
            for (i, pixel) in chart.pixels_mut().enumerate() {
                pixel.fill(from_f32(0.18 * ((i as f32 - 40.0) * 0.25).exp2()));
            }
            let result = reference_pipeline(&p).process(chart, &CpuBackend);
            assert!(result.data.iter().all(|v| v.is_finite()), "{name}");
            let middle = result.get(40, 0).map(to_f32);
            let span = result.get(60, 0).map(to_f32)[1] - result.get(20, 0).map(to_f32)[1];
            assert!(span > 0.1, "{name}: collapsed grayscale {span}");
            println!(
                "{name}, 30 years + 100% silver, mid-grey {middle:?}, green contrast at ±5 EV {span}"
            );
        }
    }

    #[test]
    fn latitude_knees_preserve_midtones_and_keep_extremes_ordered() {
        let wedge = std::array::from_fn(|i| ((i as f32 - 40.0) * 0.25).clamp(-3.0, 4.0));
        let (low, high) = latitude(&wedge);
        assert_eq!((low, high), (1.625, 2.125));
        for knee in [low, high] {
            assert_eq!(roll(0.0, knee), 0.0);
            assert!(roll(8.0, knee) > 1.5);
            let mut last = 0.0;
            for n in 1..=1600 {
                let ev = n as f32 / 100.0;
                let out = ev - roll(ev, knee);
                assert!(out > last && out <= ev);
                last = out;
            }
        }
    }
}
