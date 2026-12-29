//! CPU export for version-two recipes. Point stages borrow one full-width
//! strip at a time. Recursive/spatial filters have their own *frame* boundary,
//! never the boundary of a projection strip.
use super::*;
use crate::color_reference::ColorReference;
use crate::stages::{filming, printing, scanning};
use rayon::prelude::*;
use spektrafilm_gpu::cpu_backend::CpuBackend;
use spektrafilm_math::precision::{Scalar, from_f32, from_f64};
use spektrafilm_math::preview::Compute;
use spektrafilm_model::{couplers, density_curves, diffusion, grain, wide};

fn project(image: &mut ImageBuf, rows: usize, f: impl Fn(&ImageBuf, usize) -> ImageBuf) {
    if rows >= image.height as usize {
        *image = f(image, 0);
        return;
    }
    let stride = image.width as usize * 3;
    for (i, dst) in image.data.chunks_mut(stride * rows).enumerate() {
        let band = ImageBuf::from_data(image.width, (dst.len() / stride) as u32, dst.to_vec());
        let result = f(&band, i * rows * image.width as usize);
        dst.copy_from_slice(&result.data);
    }
}

// Preserve the last *unmodified* rows, including when halo > rows.
fn overlap(image: &mut ImageBuf, rows: usize, halo: usize, f: impl Fn(&mut ImageBuf, u32)) {
    let stride = image.width as usize * 3;
    let height = image.height as usize;
    let mut history = Vec::new();
    for y in (0..height).step_by(rows) {
        let start = y.saturating_sub(halo);
        let end = (y + rows).min(height);
        let bottom = (end + halo).min(height);
        let mut data = Vec::with_capacity((bottom - start) * stride);
        data.extend_from_slice(&history);
        data.extend_from_slice(&image.data[y * stride..bottom * stride]);
        let last = (end - start) * stride;
        history.clear();
        history.extend_from_slice(&data[last.saturating_sub(halo * stride)..last]);
        let mut band = ImageBuf::from_data(image.width, (bottom - start) as u32, data);
        f(&mut band, start as u32);
        image.data[y * stride..end * stride]
            .copy_from_slice(&band.data[(y - start) * stride..last]);
    }
}

fn optics(image: &mut ImageBuf, sigma: f32, sharpen: Option<f32>) {
    if sigma <= 0.0 || sharpen.is_some_and(|v| v <= 0.0) {
        return;
    }
    for c in 0..3 {
        let mut plane = image.extract_channel(c);
        wide::gaussian(&mut plane, image.width, image.height, sigma);
        image
            .data
            .par_chunks_exact_mut(3)
            .zip(plane)
            .for_each(|(px, v)| {
                px[c] = match sharpen {
                    None => v,
                    Some(amount) => px[c] + from_f32(amount) * (px[c] - v),
                }
            });
    }
}

impl Pipeline {
    /// The bridge alone opts in. Calibration cards, taps, LUT baking and v1
    /// replay intentionally keep the original CPU implementation.
    pub fn process_striped(&self, image: ImageBuf, rows: usize) -> ImageBuf {
        self.process_with_trial(image, rows, None)
    }

    /// Called before cloning the input. Use the final stock, effective fog,
    /// pixel pitch and grain strength, not the unmodified request defaults.
    pub fn supports_trial_grain(&self, image: &ImageBuf) -> bool {
        let g = &self.params.film_render.grain;
        if !g.active {
            return true;
        }
        #[cfg(feature = "precision-f64")]
        {
            let _ = image;
            false
        }
        #[cfg(not(feature = "precision-f64"))]
        {
            let curves =
                density_curves::normalize_density_curves_f64(&self.film.density_curves_f64());
            let params =
                filming::layered_grain_params(&self.params, &self.film, self.pixel_size_um(image));
            grain::plan_metal_grain(
                image,
                &curves,
                &self.film.data.density_curves_layers,
                &params,
                g.sublayers_active,
                g.n_sub_layers,
            )
            .is_some()
        }
    }

    /// Optional transient accelerator. The bridge owns admission, failure
    /// tracking and replay from the immutable source.
    pub fn process_with_trial(
        &self,
        image: ImageBuf,
        rows: usize,
        gpu: Option<&dyn spektrafilm_math::preview::Compute>,
    ) -> ImageBuf {
        let gpu = gpu.filter(|_| {
            image.width.max(image.height) <= 2048
                && !self.params.io.crop
                && self.params.io.upscale_factor == 1.
        });
        let reference = self.color_reference();
        let (mut image, pitch) = self.strip_expose(image, rows, &reference);
        self.strip_develop(&mut image, pitch, rows, &reference, true);
        self.strip_grain(&mut image, pitch, rows, gpu);
        self.strip_print(&mut image, pitch, rows, &reference, gpu);
        let glare = self.strip_glare(image.width, image.height);
        self.strip_scan(image, rows, &reference, gpu, glare.as_deref())
    }

    /// v2 checkpoint before spatial halation. Physical scale is set by
    /// the original input even when the working image has been cropped.
    pub fn strip_expose(
        &self,
        image: ImageBuf,
        rows: usize,
        reference: &ColorReference,
    ) -> (ImageBuf, f32) {
        let p = &self.params;
        assert_eq!(p.film_render.grain.grain_version, 2);
        let (mut image, pitch, exposure) = self.prepare_image(image);
        let rows = rows.clamp(1, image.height as usize);
        let timings = stage_timings_enabled();
        let start = Instant::now();
        project(&mut image, rows, |b, _| {
            filming::expose_band(
                b,
                &self.film,
                p,
                &CpuBackend,
                self.tc_lut.as_deref(),
                self.mallett_core.as_ref(),
                filming::select_illuminant(&self.front_illuminant),
                reference.filming_exposure_correction,
                pitch,
                exposure,
                true,
            )
        });
        print_stage_timing(timings, "camera", start);
        let start = Instant::now();
        let h = &p.film_render.halation;
        diffusion::boost_highlights_in_place(
            &mut image,
            h.boost_ev as f64,
            h.boost_range as f64,
            h.protect_ev as f64,
        );
        let df = &p.camera.diffusion_filter;
        if df.active {
            diffusion::diffuse_v2(&mut image, &df.to_model(), pitch as f64);
        }
        optics(&mut image, p.camera.lens_blur_um / pitch, None);
        print_stage_timing(timings, "camera_optics", start);
        (image, pitch)
    }

    /// v2 checkpoint after DIR, before grain. The clean branch omits
    /// halation but shares highlight boost, diffusion and lens blur.
    pub fn strip_develop(
        &self,
        image: &mut ImageBuf,
        pitch: f32,
        rows: usize,
        reference: &ColorReference,
        textured: bool,
    ) {
        let rows = rows.clamp(1, image.height as usize);
        let start = Instant::now();
        let h = &self.params.film_render.halation;
        if textured && h.active {
            let (strength, sigma) = h.strength_and_sigma(&self.film);
            wide::halation(
                image,
                pitch,
                h.scatter_amount,
                h.scatter_spatial_scale,
                h.scatter_core_um,
                h.scatter_tail_um,
                h.scatter_tail_weight,
                h.halation_amount,
                h.halation_spatial_scale,
                strength,
                sigma,
                h.halation_n_bounces,
                h.halation_bounce_decay,
                h.halation_renormalize,
            );
        }
        filming::log_exposure(image, reference.filming_exposure_correction);
        print_stage_timing(stage_timings_enabled(), "halation", start);
        self.emulsion(image, pitch, rows);
    }

    pub fn strip_print(
        &self,
        image: &mut ImageBuf,
        pitch: f32,
        rows: usize,
        reference: &ColorReference,
        gpu: Option<&dyn Compute>,
    ) {
        let p = &self.params;
        let timings = stage_timings_enabled();
        let rows = rows.clamp(1, image.height as usize);
        // Only short interactive projections benefit from one dispatch per frame.
        let rows = if gpu.is_some() {
            image.height as usize
        } else {
            rows
        };
        let start = Instant::now();
        if !p.io.scan_film {
            let df = &p.enlarger.diffusion_filter;
            let develop = |b: &ImageBuf| printing::develop(b, &self.print, p, &CpuBackend);
            project(image, rows, |b, _| {
                let raw = printing::expose_band(
                    b,
                    &self.film,
                    &self.print,
                    p,
                    &CpuBackend,
                    &self.print_illuminant,
                    self.print_exposure_factor,
                    self.preflash_raw,
                    reference.printing_exposure_correction,
                    pitch,
                    &self.lut_session,
                    true,
                    gpu,
                );
                if df.active { raw } else { develop(&raw) }
            });
            if df.active {
                diffusion::diffuse_v2(image, &df.to_model(), pitch as f64);
                image
                    .data
                    .par_iter_mut()
                    .for_each(|v| *v = from_f64(((*v as f64).max(0.0) + 1e-10).log10()));
                project(image, rows, |b, _| develop(b));
            }
        }
        print_stage_timing(timings, "print", start);
    }

    /// One scalar plane for both scans, generated from the same seed.
    pub fn strip_glare(&self, width: u32, height: u32) -> Option<Vec<Scalar>> {
        let p = &self.params;
        let glare = &p.print_render.glare;
        // One global random sequence and blur, even on a one-row last strip.
        (!p.io.scan_film && glare.active && glare.percent > 0.0).then(|| {
            spektrafilm_model::glare::compute_random_glare_amount(
                width,
                height,
                glare.percent,
                glare.roughness,
                glare.blur,
                42,
            )
        })
    }

    pub fn strip_scan(
        &self,
        mut image: ImageBuf,
        rows: usize,
        reference: &ColorReference,
        gpu: Option<&dyn Compute>,
        amounts: Option<&[Scalar]>,
    ) -> ImageBuf {
        let p = &self.params;
        let rows = if gpu.is_some() {
            image.height as usize
        } else {
            rows.clamp(1, image.height as usize)
        };
        let timings = stage_timings_enabled();
        debug_assert_eq!(
            amounts.is_some(),
            !p.io.scan_film && p.print_render.glare.active && p.print_render.glare.percent > 0.
        );
        let start = Instant::now();
        let stock = if p.io.scan_film {
            &self.film
        } else {
            &self.print
        };
        // Look up the gamut once per pass, never once per strip. No table
        // is prepared for the independent Metal shader or reference taps.
        let table = self
            .output_gamut
            .scan_table(p, &self.lut_session, gpu.is_some());
        project(&mut image, rows, |b, i| {
            let amount = amounts
                .as_ref()
                .map_or(&[][..], |v| &v[i..i + b.pixel_count()]);
            scanning::scan_band(
                b,
                stock,
                p,
                &CpuBackend,
                reference,
                &self.output_gamut,
                &self.lut_session,
                Some(amount),
                gpu,
                table.as_deref(),
            )
        });
        print_stage_timing(timings, "scan", start);
        let start = Instant::now();
        optics(&mut image, p.scanner.lens_blur, None);
        let [sigma, amount] = p.scanner.unsharp_mask;
        optics(&mut image, sigma, Some(amount));
        scanning::apply_output_cctf(&mut image, &p.io);
        print_stage_timing(timings, "scanner_optics", start);
        image
    }

    fn emulsion(&self, image: &mut ImageBuf, pitch: f32, rows: usize) {
        let start = Instant::now();
        let film = &self.film;
        let f = &self.params.film_render;
        let log = film.log_exposure_f64();
        let curves = density_curves::normalize_density_curves_f64(&film.density_curves_f64());
        let gamma = f.density_curve_gamma as f64;
        let initial = |b: &ImageBuf| CpuBackend.density_curve_interp(b, &log, &curves, gamma);
        let dir = &f.dir_couplers;
        if dir.active {
            let m = filming::dir_couplers_matrix(film, dir).map(|r| r.map(|x| x * dir.amount));
            let norm = density_curves::normalize_density_curves(&film.density_curves_f32());
            let dmax = density_curves::max_density(&norm).map(from_f32);
            let positive = film.is_positive();
            let log = film.log_exposure_f32();
            let pre = couplers::compute_curves_before_dir(
                &norm,
                &log,
                &m.map(|r| r.map(|x| x as f32)),
                positive,
            );
            let cm = m.map(|r| r.map(from_f64));
            let (w, h) = (image.width, image.height);
            let stride = rows * w as usize;
            // All three inhibitors need the unmodified log exposure. Project
            // the first pair together. Re-evaluate the short curves just once
            // for the last channel instead of retaining a full CMY buffer.
            let silver = |data: &[Scalar]| {
                let b =
                    ImageBuf::from_data(w, (data.len() / (3 * w as usize)) as u32, data.to_vec());
                initial(&b)
            };
            let dot = |v: &[Scalar], c: usize| {
                let px = if positive {
                    [dmax[0] - v[0], dmax[1] - v[1], dmax[2] - v[2]]
                } else {
                    [v[0], v[1], v[2]]
                };
                px[0] * cm[0][c] + px[1] * cm[1][c] + px[2] * cm[2][c]
            };
            let mut first = vec![0.; image.pixel_count()];
            let mut second = vec![0.; image.pixel_count()];
            for ((a, b), data) in first
                .chunks_mut(stride)
                .zip(second.chunks_mut(stride))
                .zip(image.data.chunks(3 * stride))
            {
                let density = silver(data);
                a.par_iter_mut()
                    .zip(b)
                    .zip(density.data.par_chunks_exact(3))
                    .for_each(|((x, y), v)| {
                        *x = dot(v, 0);
                        *y = dot(v, 1);
                    });
            }
            let blur = |v: &mut [Scalar]| {
                wide::inhibit(
                    v,
                    w,
                    h,
                    (dir.diffusion_size_um / pitch as f64) as f32,
                    (dir.diffusion_tail_um / pitch as f64) as f32,
                    dir.diffusion_tail_weight,
                )
            };
            blur(&mut first);
            blur(&mut second);
            let mut last = vec![0.; image.pixel_count()];
            for (a, data) in last.chunks_mut(stride).zip(image.data.chunks(3 * stride)) {
                let density = silver(data);
                a.par_iter_mut()
                    .zip(density.data.par_chunks_exact(3))
                    .for_each(|(x, v)| *x = dot(v, 2));
            }
            image
                .data
                .par_chunks_exact_mut(3)
                .zip(first)
                .zip(second)
                .for_each(|((px, a), b)| {
                    px[0] -= a;
                    px[1] -= b;
                });
            blur(&mut last);
            image
                .data
                .par_chunks_exact_mut(3)
                .zip(last)
                .for_each(|(px, c)| px[2] -= c);
            let log: Vec<_> = log.into_iter().map(f64::from).collect();
            let pre: Vec<_> = pre.into_iter().map(|r| r.map(f64::from)).collect();
            project(image, rows, |b, _| {
                CpuBackend.density_curve_interp(b, &log, &pre, gamma)
            });
        } else {
            project(image, rows, |b, _| initial(b));
        }
        print_stage_timing(stage_timings_enabled(), "density_dir", start);
    }

    pub fn strip_grain(
        &self,
        image: &mut ImageBuf,
        pitch: f32,
        rows: usize,
        gpu: Option<&dyn Compute>,
    ) {
        let film = &self.film;
        let f = &self.params.film_render;
        let rows = rows.clamp(1, image.height as usize);
        let g = &f.grain;
        if g.active {
            let start = Instant::now();
            let curves = density_curves::normalize_density_curves_f64(&film.density_curves_f64());
            let params = filming::layered_grain_params(&self.params, film, pitch);
            let layers = &film.data.density_curves_layers;
            #[cfg(not(feature = "precision-f64"))]
            if let Some(gpu) = gpu {
                if !grain::try_metal_grain(
                    image,
                    &curves,
                    layers,
                    &params,
                    g.sublayers_active,
                    g.n_sub_layers,
                    gpu,
                ) {
                    gpu.reject();
                }
                return;
            }
            #[cfg(feature = "precision-f64")]
            let _ = gpu;
            let run = |b: &mut ImageBuf, y| {
                grain::apply_grain_v2_at(
                    b,
                    &curves,
                    layers,
                    &params,
                    g.sublayers_active,
                    g.n_sub_layers,
                    0,
                    y,
                )
            };
            match grain::grain_v2_halo(&curves, layers, &params, g.sublayers_active) {
                Some(halo) => overlap(image, rows, halo as usize, run),
                // IIR recurrences have infinite support. Preserve both sweeps.
                None => run(image, 0),
            }
            print_stage_timing(stage_timings_enabled(), "grain", start);
        }
    }
}
