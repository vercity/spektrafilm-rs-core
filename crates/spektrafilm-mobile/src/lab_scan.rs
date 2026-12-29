//! Gilt's frame-dependent colour-negative scan. All inputs are *unencoded*,
//! uncompressed scanner transmissions. Complete the inversion before strength
//! mixing so neither the negative nor its orange mask can leak into a positive.
use anyhow::{Result, ensure};
use rayon::prelude::*;
use spektrafilm_core::pipeline::Pipeline;
use spektrafilm_gpu::cpu_backend::CpuBackend;
use spektrafilm_math::{
    image::ImageBuf,
    precision::{Scalar, from_f32, to_f32},
};

type Rgb = [f32; 3];

pub fn apply(
    pipeline: &Pipeline,
    image: &mut ImageBuf,
    clean: Option<&mut ImageBuf>,
) -> Result<()> {
    let measured = measure(pipeline, image, clean.as_deref())?;
    if let Some(clean) = clean {
        measured.apply_clean(clean);
    }
    Ok(())
}

/// A partial-strength pair must share the filtered frame's calibration and timing.
pub(super) struct Measured {
    calibration: [Record; 3],
    timing: Timing,
}

pub(super) fn measure(
    pipeline: &Pipeline,
    image: &mut ImageBuf,
    clean: Option<&ImageBuf>,
) -> Result<Measured> {
    let io = &pipeline.params.io;
    let film = &pipeline.film;
    ensure!(
        io.scan_film && film.is_filming() && film.is_negative() && film.is_color(),
        "lab scan requires a native colour negative"
    );
    ensure!(
        io.output_color_space == "sRGB"
            && !io.output_cctf_encoding
            && io.output_gamut_compress.algorithm == "off",
        "lab scan requires uncompressed linear sRGB"
    );
    ensure!(
        image.pixel_count() > 0
            && image.data.len() == image.pixel_count() * 3
            && clean.as_ref().is_none_or(|c| {
                (c.width, c.height) == (image.width, image.height)
                    && c.data.len() == image.data.len()
            }),
        "invalid lab scan dimensions"
    );
    let calibration = calibrate(pipeline)?;
    let timing = Timing::measure(image, &calibration);
    timing.finish(image);
    Ok(Measured {
        calibration,
        timing,
    })
}

impl Measured {
    pub(super) fn apply_clean(&self, clean: &mut ImageBuf) {
        clean.data.par_chunks_exact_mut(3).for_each(|p| {
            invert(p, &self.calibration);
        });
        self.timing.finish(clean);
    }
}

// A dense colour negative can lie outside sRGB (even B < 0). Use linear
// Rec.2020 primaries as three broader scanner sensitivities before taking
// logarithms. The *calibrated* records below drive the positive's sRGB dyes.
fn sensor(p: &[Scalar]) -> Rgb {
    let [r, g, b] = [to_f32(p[0]), to_f32(p[1]), to_f32(p[2])];
    [
        0.627404 * r + 0.329283 * g + 0.043313 * b,
        0.069097 * r + 0.919540 * g + 0.011363 * b,
        0.016391 * r + 0.088013 * g + 0.895596 * b,
    ]
}

#[derive(Clone, Copy)]
struct Record {
    base: f32,
    low: f32,
    middle: f32,
    high: f32,
}

impl Record {
    fn stops(self, transmission: f32) -> f32 {
        // Optical density above the unexposed stock, in log2 units. Place
        // black at -6 stops and use separate toe, mid and highlight slopes.
        let d = (self.base / transmission.max(f32::MIN_POSITIVE))
            .log2()
            .max(0.0);
        if d < self.low {
            -6.0 + 4.0 * d / self.low
        } else if d < self.middle {
            -2.0 * (self.middle - d) / (self.middle - self.low)
        } else {
            (2.0 * (d - self.middle) / (self.high - self.middle)).min(7.0)
        }
    }
}

fn calibrate(pipeline: &Pipeline) -> Result<[Record; 3]> {
    // Same spectral response, process variant, base and illuminant as this
    // frame. Keep the user's exposure and gamma on the frame
    // alone. Adjacent reference patches must not scatter into each other.
    let mut reference = super::process::reference_pipeline(pipeline);
    reference.params.io.input_cctf_decoding = false;
    reference.params.film_render.density_curve_gamma = 1.0;
    let mut strip = ImageBuf::new(4, 1);
    for (patch, value) in strip.pixels_mut().zip([0.0, 0.045, 0.18, 0.72]) {
        patch.fill(from_f32(value));
    }
    let strip = reference.process(strip, &CpuBackend);
    let [base, low, middle, high] = std::array::from_fn(|i| sensor(&strip.get(i as u32, 0)));
    let records = std::array::from_fn(|i| {
        // On heavily aged stock the -2 EV patch can land at base density.
        // Cap the toe gain there, or barely measurable changes (including
        // grain) would fill the entire four stops between black and dark grey.
        let mid = (base[i] / middle[i]).log2();
        Record {
            base: base[i],
            low: (base[i] / low[i]).log2().max(0.25 * mid),
            middle: mid,
            high: (base[i] / high[i]).log2(),
        }
    });
    ensure!(
        records
            .iter()
            .all(|r| r.low > 0.0 && r.low < r.middle && r.middle < r.high && r.high.is_finite()),
        "degenerate lab scan reference"
    );
    Ok(records)
}

fn invert(p: &mut [Scalar], records: &[Record; 3]) -> Rgb {
    let transmission = sensor(p);
    let stops: Rgb = std::array::from_fn(|i| records[i].stops(transmission[i]));
    p.copy_from_slice(&stops.map(from_f32));
    stops
}

// Accumulate the entire image in fixed-order strips, using the input buffer
// for the intermediate log exposures. Only a coarse light field survives.
#[derive(Default, Clone)]
struct Meter {
    count: usize,
    sum: f64,
    squares: f64,
    cast: [f64; 3],
    weight: f64,
}

impl Meter {
    fn add(&mut self, stops: Rgb) {
        let [r, g, b] = stops;
        let key = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        self.count += 1;
        self.sum += f64::from(key);
        self.squares += f64::from(key).powi(2);
        // Restrict colour timing to near-neutral midtones. A frame full of
        // coloured light, sky or foliage must not be forced to average grey.
        let spread = r.max(g).max(b) - r.min(g).min(b);
        let w = (1.0 - spread / 0.8).max(0.0) * (1.0 - key.abs() / 3.0).max(0.0);
        self.weight += f64::from(w);
        for (cast, stop) in self.cast.iter_mut().zip(stops) {
            *cast += f64::from(w * (stop - key));
        }
    }

    fn mean(&self) -> f32 {
        (self.sum / self.count as f64) as f32
    }
}

struct Timing {
    exposure: f32,
    contrast: f32,
    balance: Rgb,
    field: Vec<Vec<f32>>,
    tile: usize,
}

impl Timing {
    fn measure(image: &mut ImageBuf, calibration: &[Record; 3]) -> Self {
        let width = image.width as usize;
        let tile = width.max(image.height as usize).div_ceil(16);
        let cells: Vec<Vec<Meter>> = image
            .data
            .par_chunks_mut(tile * width * 3)
            .map(|strip| {
                let mut row = vec![Meter::default(); width.div_ceil(tile)];
                for line in strip.chunks_exact_mut(width * 3) {
                    for (cell, chunk) in row.iter_mut().zip(line.chunks_mut(tile * 3)) {
                        for p in chunk.chunks_exact_mut(3) {
                            cell.add(invert(p, calibration));
                        }
                    }
                }
                row
            })
            .collect();
        let mut total = Meter::default();
        for cell in cells.iter().flatten() {
            total.count += cell.count;
            total.sum += cell.sum;
            total.squares += cell.squares;
            total.weight += cell.weight;
            for (target, cast) in total.cast.iter_mut().zip(cell.cast) {
                *target += cast;
            }
        }
        let mean = total.mean();
        let variance = total.squares / total.count as f64 - f64::from(mean).powi(2);
        let spread = variance.max(0.0).sqrt() as f32;
        let confidence = total.weight + 0.06 * total.count as f64;
        let balance = total
            .cast
            .map(|v| (-0.35 * v / confidence).clamp(-0.12, 0.12) as f32);
        // Bound the automatic corrections. Leave manual EV and the difference
        // between high-key and low-key photographs visible. Widen flat scenes
        // gently, without stretching their noise to the full output range.
        let exposure = (-0.28 * mean).clamp(-0.6, 0.8);
        let contrast = 1.03 + (0.16 * (1.35 - spread)).clamp(-0.12, 0.22);
        let local = 0.16 * ((spread - 0.85) / 1.25).clamp(0.0, 1.0);
        let field = cells
            .iter()
            .map(|row| {
                row.iter()
                    .map(|cell| ((mean - cell.mean()) * local).clamp(-0.4, 0.4))
                    .collect()
            })
            .collect();
        Self {
            exposure,
            contrast,
            balance,
            field,
            tile,
        }
    }

    fn finish(&self, image: &mut ImageBuf) {
        let width = image.width as usize;
        let axis = |i: usize, size: usize| {
            let point = ((i as f32 + 0.5) / self.tile as f32 - 0.5).clamp(0.0, (size - 1) as f32);
            let left = point as usize;
            (left, (left + 1).min(size - 1), point - left as f32)
        };
        let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let columns: Vec<_> = (0..width).map(|x| axis(x, self.field[0].len())).collect();
        image
            .data
            .par_chunks_exact_mut(width * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let (top, bottom, v) = axis(y, self.field.len());
                let field = |x: usize| mix(self.field[top][x], self.field[bottom][x], v);
                for (p, &(left, right, u)) in row.chunks_exact_mut(3).zip(&columns) {
                    let local = mix(field(left), field(right), u);
                    for (sample, delta) in p.iter_mut().zip(self.balance) {
                        let stops =
                            self.exposure + local + (to_f32(*sample) + delta) * self.contrast;
                        let light = 0.18 * stops.exp2();
                        // Continuous shoulder, unit slope at the knee.
                        *sample = from_f32(if light <= 0.5 {
                            light
                        } else {
                            1.0 - 0.25 / light
                        });
                    }
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spektrafilm_core::{params::RuntimeParams, profile::load_profile_by_name};
    use std::path::Path;

    fn pipeline(stock: &str) -> Pipeline {
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let film = load_profile_by_name(&data, stock).unwrap();
        let mut p = RuntimeParams::default();
        p.io.scan_film = true;
        p.io.input_color_space = "sRGB".into();
        p.io.output_color_space = "sRGB".into();
        p.io.output_gamut_compress.algorithm = "off".into();
        p.io.output_cctf_encoding = false;
        p.camera.auto_exposure = false;
        p.film_render.grain.active = false;
        p.film_render.halation.active = false;
        p.film_render.dir_couplers.diffusion_size_um = 0.0;
        p.film_render.dir_couplers.diffusion_tail_um = 0.0;
        p.scanner.unsharp_mask = [0.0; 2];
        Pipeline::new_with_spectral(film.clone(), film, p, &data).unwrap()
    }

    #[test]
    fn sequential_pair_uses_one_filtered_timing_even_with_crop() {
        use crate::{RasterColor, RenderTap, process::Process, strips};
        let mut p = pipeline("kodak_gold_200");
        let mut source = ImageBuf::new(115, 171);
        for (i, v) in source.data.iter_mut().enumerate() {
            *v = from_f32(0.03 + (i % 301) as f32 / 340.);
        }
        p.params.film_render.grain.grain_version = 2;
        p.params.film_render.grain.active = true;
        p.params.film_render.grain.frame_seed = 123;
        let rgb = RasterColor::new("sRGB", false).unwrap();
        let mut process = Process::default();
        process.lab_scan = true;
        for crop in [false, true] {
            p.params.io.crop = crop;
            p.params.io.crop_size = [0.5, 0.85];
            let original = p
                .process_with_taps(
                    source.clone(),
                    RenderTap::RgbIn,
                    RenderTap::RgbPre,
                    None,
                    &CpuBackend,
                )
                .unwrap()
                .image;
            let mut filtered = p.process_striped(source.clone(), 29);
            let mut plain = p.params.clone();
            plain.film_render.grain.active = false;
            let mut clean = p
                .clone()
                .with_params(plain)
                .process_striped(source.clone(), 29);
            apply(&p, &mut filtered, Some(&mut clean)).unwrap();
            for strength in [0., 0.6] {
                let out = strips::render(
                    &p,
                    source.clone(),
                    rgb,
                    rgb,
                    strength,
                    &process,
                    None,
                    strips::ROWS,
                    &p.color_reference(),
                    None,
                    None,
                )
                .unwrap();
                assert_eq!(out.data.len(), original.data.len());
                for (i, v) in out.data.iter().enumerate() {
                    assert_eq!(
                        *v,
                        filtered.data[i]
                            + (original.data[i] - clean.data[i]) * from_f32(1. - strength)
                    );
                }
            }
        }
    }

    #[test]
    fn removes_mask_and_keeps_highlights_and_nonzero_manual_ev() {
        let mut p = pipeline("kodak_gold_200");
        let mut source = ImageBuf::new(1, 1);
        source.data.fill(from_f32(0.18));
        let mut gray = p.process(source.clone(), &CpuBackend);
        assert!(gray.data[0] > 5.0 * gray.data[2]);
        apply(&p, &mut gray, None).unwrap();
        assert!(gray.data.iter().all(|x| (to_f32(*x) - 0.18).abs() < 1e-5));
        p.params.camera.exposure_compensation_ev = 1.0;
        let mut brighter = p.process(source, &CpuBackend);
        apply(&p, &mut brighter, None).unwrap();
        assert!(brighter.data.iter().all(|&x| to_f32(x) > 0.30));
        let mut ramp = ImageBuf::new(6, 1);
        for (patch, value) in ramp.pixels_mut().zip([0.0, 0.02, 0.09, 0.36, 1.0, 2.0]) {
            patch.fill(from_f32(value));
        }
        let mut result = p.process(ramp, &CpuBackend);
        let mut clean = result.clone();
        apply(&p, &mut result, Some(&mut clean)).unwrap();
        assert_eq!(result.data, clean.data);
        for c in 0..3 {
            let values = result.pixels().map(|p| to_f32(p[c])).collect::<Vec<_>>();
            assert!(values.windows(2).all(|p| p[0] < p[1]));
            assert!(values[0] < 0.02 && values[5] < 1.0);
        }
    }

    #[test]
    fn background_changes_timing_but_repeated_frames_replay() {
        let p = pipeline("kodak_gold_200");
        let capture = |value: f32, size: u32| {
            let mut frame = ImageBuf::new(size, size);
            frame.data.fill(from_f32(value));
            for y in size * 3 / 8..size * 5 / 8 {
                for x in size * 3 / 8..size * 5 / 8 {
                    frame.set(x, y, [from_f32(0.18); 3]);
                }
            }
            let mut result = p.process(frame, &CpuBackend);
            apply(&p, &mut result, None).unwrap();
            result.get(size / 2, size / 2)
        };
        let dark = capture(0.03, 32);
        let light = capture(0.72, 32);
        assert!(dark[1] > light[1]);
        assert_eq!(dark, capture(0.03, 32));
        assert!((to_f32(dark[1]) - to_f32(capture(0.03, 64)[1])).abs() < 1e-5);
    }

    #[test]
    fn saturated_areas_do_not_drive_neutral_balance() {
        let p = pipeline("kodak_gold_200");
        let mut negative = p.process(
            ImageBuf::from_data(1, 1, vec![from_f32(0.6), from_f32(0.06), from_f32(0.03)]),
            &CpuBackend,
        );
        let timing = Timing::measure(&mut negative, &calibrate(&p).unwrap());
        assert_eq!(timing.balance, [0.0; 3]);
        timing.finish(&mut negative);
        assert!(negative.data[0] > 3.0 * negative.data[1]);
    }

    #[test]
    fn lifts_backlit_shadows_and_expands_flat_scenes_without_widening_noise() {
        let p = pipeline("kodak_gold_200");
        let calibration = calibrate(&p).unwrap();
        let measure = |dark, light| {
            let mut scene = ImageBuf::new(32, 16);
            for (i, px) in scene.pixels_mut().enumerate() {
                px.fill(from_f32(if i % 32 < 16 { dark } else { light }));
            }
            Timing::measure(&mut p.process(scene, &CpuBackend), &calibration)
        };
        let wide = measure(0.005, 2.0);
        let flat = measure(0.17, 0.19);
        assert!(wide.field[0][0] > 0.0 && wide.field[0][15] < 0.0);
        assert!(wide.field.iter().flatten().all(|v| v.abs() <= 0.4));
        assert!(flat.field.iter().flatten().all(|&v| v == 0.0));
        assert!(flat.contrast > wide.contrast && flat.contrast <= 1.25);
    }

    #[test]
    fn rejects_slides_monochrome_and_encoded_outputs() {
        let mut image = ImageBuf::new(1, 1);
        for stock in ["fujifilm_provia_100f", "kodak_doublex"] {
            assert!(apply(&pipeline(stock), &mut image, None).is_err());
        }
        let mut p = pipeline("kodak_gold_200");
        p.params.io.output_cctf_encoding = true;
        assert!(apply(&p, &mut image, None).is_err());
    }
}
