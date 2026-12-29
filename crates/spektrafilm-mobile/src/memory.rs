//! Allocation-free image planning. No profiles, input bytes or device APIs are
//! needed to query a plan. Channel storage is f32 unless explicitly noted.
//! Every amount is a byte count for one job, never the device's total memory.
use super::*;
use spektrafilm_core::stages::filming::pixel_size_um;
const MIB: u64 = 1 << 20;
const RGB: u64 = 12;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SpektraMemoryRequest {
    pub source_width: u32,
    pub source_height: u32,
    pub width: u32,
    pub height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub route: u32,
    pub bits: u32,
    pub strength: f32,
    pub grain: f32,
    pub halation: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SpektraMemoryPlan {
    pub required: u64,
    pub remaining: u64,
    pub decode: u64,
    pub render: u64,
    pub encode: u64,
    pub fft: u64,
    pub flags: u32,
    pub stage: u32,
}

fn pixels(w: u32, h: u32) -> Result<u64> {
    let n = u64::from(w) * u64::from(h);
    ensure!(
        (1..=MAX_PIXELS).contains(&n) && w.max(h) <= MAX_LONG_EDGE,
        "unsupported image dimensions"
    );
    Ok(n)
}

pub(super) fn working_size(mut w: u32, mut h: u32, p: &RuntimeParams) -> Result<(u32, u32, f32)> {
    let scale = p.io.upscale_factor;
    ensure!(
        scale.is_finite() && scale > 0.0,
        "invalid development scale"
    );
    let scale = if (scale - 1.).abs() < 1e-6 { 1. } else { scale };
    // Pipeline::prepare_image computes the film pitch BEFORE cropping.
    let pitch = pixel_size_um(p.camera.film_format_mm, w, h) / scale;
    if p.io.crop {
        let long = f64::from(w.max(h));
        w = ((long * f64::from(p.io.crop_size[0])).round_ties_even() as u32).clamp(1, w);
        h = ((long * f64::from(p.io.crop_size[1])).round_ties_even() as u32).clamp(1, h);
    }
    let [w, h] = scaled_dimensions(w, h, f64::from(scale));
    pixels(w, h)?;
    Ok((w, h, pitch))
}

impl SpektraMemoryPlan {
    fn finish(&mut self, resident: u64) {
        // Stages do not coexist. Allow 50% above large live allocations for
        // allocator retention (observed up to 1.47x for two passes), plus
        // calibration tables, small allocations and worker/codec overhead.
        let (peak, stage) = [(self.decode, 1), (self.render, 2), (self.encode, 3)]
            .into_iter()
            .max_by_key(|x| x.0)
            .unwrap();
        self.stage = stage;
        // V2 accounts for each live plane including the stripe scratch.
        // Preserve the historical allocator model for all other routes.
        let reserve = |live: u64| {
            if self.flags & (1 << 10) != 0 {
                // 4K can retain several bands in the allocator. Scale small
                // proof jobs separately; keep at least 15% at 8K.
                live + (live * 15 / 100).max((live / 2).clamp(96 * MIB, 144 * MIB))
            } else {
                live + live / 2 + 96 * MIB
            }
        };
        self.required = reserve(peak);
        // Called again after framing, before either spectral pass. RAW decode
        // has ended and one RGB input already counts against current headroom.
        let future = self.render.max(self.encode);
        self.remaining = reserve(future).saturating_sub(resident);
    }

    fn spectral(
        &mut self,
        w: u32,
        h: u32,
        p: &RuntimeParams,
        strength: f32,
        lab: bool,
        profile: Option<&spektrafilm_core::profile::Profile>,
    ) -> Result<()> {
        let input = pixels(w, h)?;
        let (dw, dh, pitch) = working_size(w, h, p)?;
        let n = pixels(dw, dh)?;
        let layer = &p.film_render;
        let grain = layer.grain.active;
        let v2 = layer.grain.grain_version == 2;
        let print_table = p.settings.use_enlarger_lut && !p.io.scan_film;
        let scan_table = p.settings.use_scanner_lut;
        let halo = layer.halation.active;
        let pair = strength < 1. && (grain || halo);
        let paper = !p.io.scan_film;
        let dir = layer.dir_couplers.active;
        self.flags = u32::from(grain)
            | (u32::from(halo) << 1)
            | (u32::from(pair) << 2)
            | (u32::from(dir) << 3)
            | (u32::from(paper) << 4)
            | (u32::from(lab) << 5)
            | (u32::from(strength < 1.) << 9)
            | (u32::from(v2) << 10)
            | (u32::from(print_table) << 11)
            | (u32::from(scan_table) << 12);
        // At clean-pass entry O and the full input are still owned. At F
        // entry O and C survive. Never count one XYZ scratch per pass.
        let retained = if v2 {
            0
        } else if pair {
            RGB * (n + input.max(n))
        } else if strength < 1. {
            RGB * n
        } else {
            0
        };
        let geometry = if p.io.crop || p.io.upscale_factor != 1. {
            // Input, separable prefilter / spline coefficients and result.
            input.max(n) * 48 + input * RGB
        } else {
            input * RGB
        };
        self.render = geometry + retained;
        if strength == 0. && !grain && !halo {
            return Ok(());
        }
        // CPU print/scan keep two RGB images (log-XYZ may use 36 B/px).
        // The inner projection has one 32K x 81 double block and packing.
        let scratch = n.min(32768) * 81 * 8 + n.min(262144) * 48 + 4 * MIB;
        // A 33^3 f64 PCHIP table owns 3*(4*33^3+2*32^3) doubles.
        // Round to 5 MiB including its key. Cold construction and the compact
        // 32K out-of-domain batch use the same sequential projection slot.
        // A failed table can still require the complete reference scratch.
        let tables = u64::from(print_table) + u64::from(scan_table);
        let scratch = if tables == 0 {
            scratch
        } else {
            scratch.max(24 * MIB)
        };
        if v2 {
            // A single RGB backing allocation. Count stages by simultaneous
            // liveness; recursive passes sweep complete channels. Projection
            // bands and optics workspaces never overlap one another.
            let plane = 4 * n;
            let backing = RGB * n;
            let band = u64::from(dw) * u64::from(dh).min(strips::ROWS as u64);
            let descriptors = 16 * u64::from(dw).div_ceil(256) * u64::from(dh);
            let mut work = backing + 48 * band + scratch;
            if paper && p.print_render.glare.active && p.print_render.glare.percent > 0. {
                work = work
                    .max(backing + plane + 48 * band + scratch)
                    .max(backing + 3 * plane);
            }
            if dir {
                // During correction 2, correction 1 is resident. Tail sum
                // and the reusable FIR / reduced-resolution arena are live.
                let planes = if layer.dir_couplers.diffusion_tail_weight > 0. {
                    4
                } else {
                    3
                };
                work = work
                    .max(backing + plane * planes + descriptors)
                    .max(backing + 3 * plane + 2 * RGB * band);
            }
            if halo
                || p.camera.lens_blur_um > 0.
                || p.scanner.lens_blur > 0.
                || p.scanner.unsharp_mask[0] > 0.
            {
                work = work.max(backing + plane * if halo { 3 } else { 2 } + descriptors);
            }
            if grain {
                let layered = profile.is_none_or(|film| {
                    spektrafilm_core::stages::filming::uses_layered_grain(p, film, pitch)
                }) && layer.grain.sublayers_active;
                if !layered {
                    self.flags |= 256;
                }
                // FIR needs at most two radius-9 supports plus history.
                // IIR reuses planes over the entire unpartitioned frame.
                let pad = u64::from(dw) * 18;
                let expanded = n.min(band + 2 * pad);
                let channels = if layered { 3 } else { 2 };
                work = work
                    .max(backing + plane * channels + descriptors)
                    .max(backing + expanded * (RGB + 4 * channels) + pad.min(n) * RGB);
            }
            for (df, enabled, flag) in [
                (&p.camera.diffusion_filter, true, 64),
                (&p.enlarger.diffusion_filter, paper, 128),
            ] {
                if enabled && df.active {
                    let extra = df.pyramid_workspace(dw, dh, pitch);
                    if extra > 0 {
                        self.flags |= flag;
                        work = work.max(backing + extra);
                    }
                }
            }
            let memory_stream = |bytes: u64| {
                if bytes <= strips::RAM_LIMIT as u64 {
                    bytes
                } else {
                    0
                }
            };
            let mut saved = 0;
            if strength < 1. {
                saved = memory_stream(backing);
                if pair {
                    // The checkpoint becomes F via a bounded read/write swap.
                    saved += memory_stream(backing);
                    work = work.max(backing + backing.min(strips::EXCHANGE as u64));
                    if strips::overlap_glare(p, n) {
                        work = work.max(backing + 3 * plane + 48 * band + scratch);
                    }
                    if paper && p.print_render.glare.active && p.print_render.glare.percent > 0. {
                        saved += memory_stream(plane);
                    }
                }
                work = work.max(backing + 2 * RGB * band);
            }
            // Unusual resize requests use the original spline implementation.
            // Geometry can be larger than the output RGB allocation.
            if p.io.crop || p.io.upscale_factor != 1. {
                work = work.max(input.max(n) * 48 + input * RGB);
                if strength < 1. {
                    saved += memory_stream(input * RGB);
                }
            }
            // Both strength passes use the same compressor. Charge once,
            // including the temporary key on the second (warm) lookup.
            // LabScan turns compression off after request resolution.
            let cam16 = if lab {
                0
            } else {
                spektrafilm_core::gamut_compression::cam16_scan_bytes(p)
            };
            self.render = work + saved + tables * 5 * MIB + cam16;
            return Ok(());
        }
        let mut work = (36 * n + scratch).max(48 * n); // scan blur / unsharp
        if halo || dir || p.camera.lens_blur_um > 0. {
            work = work.max(56 * n);
        }
        if grain {
            // V1 can retain three probability/count sets at once. V2 reuses
            // the density plane, with bounded per-worker RNG state.
            let layered = profile.map_or(layer.grain.sublayers_active, |film| {
                spektrafilm_core::stages::filming::uses_layered_grain(p, film, pitch)
            });
            if !layered {
                self.flags |= 256;
            }
            work = work.max(legacy_grain_bytes(layered) * n);
        }
        for (df, enabled, flag) in [
            (&p.camera.diffusion_filter, true, 64),
            (&p.enlarger.diffusion_filter, paper, 128),
        ] {
            if !enabled {
                continue;
            }
            let (fft, psf) = df.cpu_workspace(dw, dh, pitch);
            if fft > 0 {
                ensure!(dw.min(dh) > 1, "diffusion requires two pixels per axis");
                self.flags |= flag;
                self.fft = self.fft.max(fft);
                // One FFT channel at a time, f32 source/output, extracted
                // f32 + f64 channels, preceding RGB planes, three real PSFs.
                work = work.max(60 * n + fft + psf);
            }
        }
        self.render = self.render.max(work + retained + tables * 5 * MIB);
        Ok(())
    }
}

fn legacy_grain_bytes(layered: bool) -> u64 {
    if layered {
        60
    } else {
        2 * RGB + 3 * (4 + 4 + 8 + 8 + 4)
    }
}

fn encode_bytes(width: u32, height: u32, bits: u32, tiff: bool) -> Result<u64> {
    let out = pixels(width, height)?;
    ensure!(matches!(bits, 8 | 16 | 32), "invalid output depth");
    Ok(if tiff && bits >= 16 {
        // The same geometry as the writer. RGB32F is borrowed. Only TIFF16
        // quantizes, into one reusable strip. Allow 3 strips for compressed
        // Vec growth (including incompressible data) and 1 MiB codec scratch.
        let rows = spektrafilm_io::raster::tiff_strip_rows(width, bits as u8);
        let strip = u64::from(width) * u64::from(rows.min(height)) * 3 * u64::from(bits / 8);
        out * RGB + strip * (3 + u64::from(bits == 16)) + MIB
    } else {
        // TIFF8, PNG, JPEG and EXR keep their previous full-plane allowances.
        out * (RGB + 2 * 3 * u64::from(bits / 8))
    })
}

/// Direct exports can peak in the encoder. The historical iOS bridge checks
/// this separately at preflight and supplies no explicit budget here.
fn output_bytes(request: &RenderRequest<'_>, w: u32, h: u32) -> Result<u64> {
    if request.available_memory_bytes.is_none() {
        return Ok(0);
    }
    let bits = match request.encoding {
        Some((depth, _, _)) => u32::from(depth),
        None if request.options.linear_output == 1 => return Ok(0), // streamed RGBA rows
        None => 8,
    };
    let tiff = request
        .output
        .extension()
        .and_then(|v| v.to_str())
        .is_some_and(|v| v.eq_ignore_ascii_case("tif") || v.eq_ignore_ascii_case("tiff"));
    encode_bytes(w, h, bits, tiff)
}

pub(super) fn validate_fixed(
    image: &ImageBuf,
    request: &RenderRequest<'_>,
) -> Result<(), RenderFailure> {
    if let Some(available) = request.available_memory_bytes {
        let (w, h) = (image.width, image.height);
        let input = image.pixel_count() as u64;
        let mut plan = SpektraMemoryPlan {
            render: input * 24,
            encode: output_bytes(request, w, h)?,
            ..Default::default()
        };
        plan.finish(input * RGB);
        admit(w, h, plan, available, true)?;
    }
    Ok(())
}

pub fn plan(
    q: SpektraMemoryRequest,
    film: &str,
    print: &str,
    json: &str,
) -> Result<SpektraMemoryPlan> {
    plan_for_format(q, film, print, json, false)
}

pub fn plan_for_format(
    q: SpektraMemoryRequest,
    film: &str,
    print: &str,
    json: &str,
    tiff: bool,
) -> Result<SpektraMemoryPlan> {
    ensure!(!tiff || q.route <= 2, "invalid TIFF export route");
    let mut result = SpektraMemoryPlan::default();
    if q.route == 4 {
        // Just before texture allocation, framing and proof scaling are known.
        // Input RGBA16F + working attachment + downsample/halo allowance.
        let attachment = match q.bits {
            8 => 4,
            16 => 8,
            32 => 16,
            _ => anyhow::bail!("invalid texture depth"),
        };
        result.stage = 2;
        result.render = pixels(q.width, q.height)? * (8 + attachment + 8);
        result.required = result.render + 48 * MIB;
        result.remaining = result.required;
        return Ok(result);
    }
    if q.route == 3 {
        // Native decoder must materialize the full sensor before resizing.
        result.decode = pixels(q.source_width, q.source_height)? * 48;
        // The existing native decoder ceiling already includes temporary
        // planes. Do not apply the spectral allocator margin twice or change
        // which RAW decoder is selected on devices with ~3.3 GiB headroom.
        result.stage = 1;
        result.required = result.decode + 64 * MIB;
        return Ok(result);
    }
    ensure!(
        q.source_width > 0 && q.source_height > 0 && matches!(q.bits, 8 | 16 | 32),
        "invalid export layout"
    );
    let source = u64::from(q.source_width) * u64::from(q.source_height);
    let input = pixels(q.width, q.height)?;
    let source = source.min(MAX_PIXELS);
    // Platform input can use scaled strips. Native full-frame eligibility is
    // checked separately (route 3) before entering the sensor decoder.
    result.decode = source * RGB + input * 16 + 8 * MIB;
    result.encode = encode_bytes(q.output_width, q.output_height, q.bits, tiff)?;
    match q.route {
        0 if film != "original" && !matches!(film, coast_look::ID | coast_look::LEGACY_ID) => {
            ensure!(
                [q.strength, q.grain, q.halation]
                    .iter()
                    .all(|v| (0.0..=1.0).contains(v)),
                "invalid controls"
            );
            let DevelopmentRecipe {
                mut params,
                process,
                ..
            } = runtime_params(json, film, print)?;
            params.io.scan_film |= print.is_empty();
            params.film_render.grain.active &= q.grain > 0.;
            params.film_render.halation.active &= q.halation > 0.;
            result.spectral(
                q.width,
                q.height,
                &params,
                q.strength,
                process.lab_scan,
                None,
            )?;
        }
        0 | 2 => result.render = input * 24, // fixed transform or already rendered
        1 => result.render = source * 32,    // full-size Metal textures before reduction
        _ => anyhow::bail!("unknown export route"),
    }
    result.finish(input * RGB);
    Ok(result)
}

// An optional, single CMY plane, sized *after* working geometry.
// The Darwin mapping is rounded to the 16 KiB device page. A previous
// plane, if any, is already reflected in os_proc_available_memory.
pub(super) fn trial_density_bytes(
    p: &RuntimeParams,
    edge: u32,
    w: u32,
    h: u32,
    latitude: bool,
) -> u64 {
    if !matches!(edge, 448 | 2048)
        || w.max(h) > edge
        || latitude
        || p.film_render.grain.grain_version != 2
        || std::mem::size_of::<spektrafilm_math::precision::Scalar>() != 4
    {
        return 0;
    }
    match working_size(w, h, p) {
        Ok((x, y, _)) if x.max(y) <= edge => {
            (u64::from(x) * u64::from(y) * RGB).next_multiple_of(16 * 1024)
        }
        _ => 0,
    }
}

pub(super) fn validate(
    image: &ImageBuf,
    pipeline: &Pipeline,
    lab: bool,
    trial_plane: u64,
    request: &RenderRequest<'_>,
) -> Result<bool, RenderFailure> {
    let p = &pipeline.params;
    let mut plan = SpektraMemoryPlan::default();
    plan.spectral(
        image.width,
        image.height,
        p,
        request.options.strength,
        lab,
        Some(&pipeline.film),
    )?;
    let available_memory_bytes = request.available_memory_bytes;
    let (w, h, _) = working_size(image.width, image.height, p)?;
    plan.encode = output_bytes(request, w, h)?;
    plan.finish(image.pixel_count() as u64 * RGB);
    #[cfg(target_os = "ios")]
    let available_memory_bytes = available_memory_bytes.or_else(|| {
        unsafe extern "C" {
            fn os_proc_available_memory() -> usize;
        }
        // SAFETY: Darwin exposes this process query without arguments.
        Some(unsafe { os_proc_available_memory() } as u64)
    });
    let Some(available) = available_memory_bytes else {
        return Ok(true);
    };
    admit(
        w,
        h,
        plan,
        available,
        request.available_memory_bytes.is_some(),
    )?;
    // A tight budget only vetoes the optional trial work if the CPU plan fits.
    let trial = 6 * RGB * image.pixel_count() as u64 + 64 * MIB + trial_plane;
    Ok(
        (cfg!(all(target_os = "ios", target_abi = "sim")) && available == 0)
            || available > plan.remaining.saturating_add(trial),
    )
}

fn admit(
    w: u32,
    h: u32,
    plan: SpektraMemoryPlan,
    available: u64,
    explicit: bool,
) -> Result<(), RenderFailure> {
    // Only the OS query uses zero as a sentinel for missing information.
    if !fits(plan.remaining, available) || (explicit && available == 0) {
        return Err(RenderFailure::MemoryLimit(w, h, plan, available));
    }
    Ok(())
}

pub fn fits(required: u64, available: u64) -> bool {
    if available == 0 {
        required <= 512 * MIB
    } else {
        required < available
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> SpektraMemoryRequest {
        SpektraMemoryRequest {
            width: 8064,
            height: 6048,
            source_width: 8064,
            source_height: 6048,
            output_width: 8064,
            output_height: 6048,
            route: 0,
            bits: 8,
            strength: 1.,
            grain: 0.36,
            halation: 0.018,
            ..Default::default()
        }
    }
    #[test]
    fn one_optional_trial_plane_never_taxes_exports() {
        let mut p = RuntimeParams::default();
        assert_eq!(trial_density_bytes(&p, 2048, 2048, 1536, false), 0);
        p.film_render.grain.grain_version = 2;
        for (edge, w, h, bytes) in [
            (448, 448, 336, 111 * 16384),
            (2048, 2048, 1536, 36 * MIB),
            (2048, 2048, 2048, 48 * MIB),
            (2048, 2049, 1024, 0),
            (0, 2048, 1536, 0),
            (1024, 1024, 768, 0),
            (4096, 4096, 3072, 0),
            (8064, 8064, 6048, 0),
        ] {
            assert_eq!(trial_density_bytes(&p, edge, w, h, false), bytes);
            assert_eq!(trial_density_bytes(&p, edge, w, h, true), 0);
        }
        p.io.upscale_factor = 2.;
        assert_eq!(trial_density_bytes(&p, 2048, 2048, 1536, false), 0);
        p.io.upscale_factor = 0.5;
        assert_eq!(trial_density_bytes(&p, 2048, 2048, 1536, false), 9 * MIB);
    }

    #[test]
    fn high_depth_tiff_scratch_is_bounded_and_format_specific() {
        let mut q = sample();
        let n = u64::from(q.width) * u64::from(q.height);
        let run = |q, tiff| {
            plan_for_format(
                q,
                "kodak_portra_400",
                "kodak_portra_endura",
                r#"{"gilt":{"grain_version":2}}"#,
                tiff,
            )
        };
        let jpeg = run(q, false).unwrap();
        assert_eq!(run(q, true).unwrap().encode, n * 18);
        for (bits, other_bytes) in [(16, 24), (32, 36)] {
            q.bits = bits;
            let tiff = run(q, true).unwrap();
            assert_eq!(run(q, false).unwrap().encode, n * other_bytes);
            assert!((n * RGB..n * RGB + 6 * MIB).contains(&tiff.encode));
            assert_eq!(tiff.required, jpeg.required);
            assert_eq!(tiff.remaining, jpeg.remaining);
        }
        q.route = 4;
        assert!(run(q, true).is_err());
        q.route = 0;
        q.bits = 24;
        assert!(run(q, true).is_err());
    }

    #[test]
    fn single_double_and_resident_budgets() {
        let mut q = sample();
        let run = |r| plan(r, "kodak_portra_400", "kodak_portra_endura", "{}").unwrap();
        let full = run(q);
        assert_eq!(full.render, 8064 * 6048 * 60);
        assert_eq!(full.required - full.remaining, 8064 * 6048 * 12);
        q.strength = 0.7;
        assert_eq!(run(q).render - full.render, 8064 * 6048 * 24);
        q.grain = 0.;
        q.halation = 0.;
        assert_eq!(run(q).render, 8064 * 6048 * (56 + 12));
        q.strength = 1.;
        assert!(run(q).render < full.render);
        assert!(!fits(full.required, 0));
        assert!(!fits(full.required, full.required));
        assert!(fits(full.required, full.required + 1));
    }
    #[test]
    fn v2_tables_and_grain_use_the_same_route_as_the_renderer() {
        let n = 8064 * 6048;
        let run = |paper, json| plan(sample(), "kodak_portra_400", paper, json).unwrap();
        let v2 = r#"{"gilt":{"grain_version":2}}"#;
        let paper = "kodak_portra_endura";
        let a = run(paper, v2);
        let b = run("", v2);
        let c = run(
            paper,
            r#"{"gilt":{"grain_version":2},"enlarger":{"preflash_exposure":1.01}}"#,
        );
        let edited = run(
            paper,
            r#"{
            "camera":{"exposure_compensation_ev":0.5,"film_format_mm":56},
            "gilt":{"grain_version":2,"auto_latitude":true,"expired_years":10,"bleach_bypass":0.35},
            "enlarger":{"preflash_exposure":0.157,"y_filter_shift":5,"m_filter_shift":-2},
            "scanner":{"unsharp_mask":[0.6,0.3]}}"#,
        );
        let lab = run(
            "",
            r#"{"gilt":{"grain_version":2,"edge_label":"GILT","lab_scan":true}}"#,
        );
        assert_eq!((edited.flags >> 10, edited.render), (0b111, a.render));
        let cam16 = 65 * 65 * 65 * 12 + 2 * (128 + 64 * 720 * 8);
        assert_eq!((lab.flags >> 10, lab.render + cam16), (0b101, b.render));
        let p3 = run(
            paper,
            r#"{"io":{"output_color_space":"Display P3"},"gilt":{"grain_version":2}}"#,
        );
        assert_eq!(p3.render, a.render);
        assert_eq!(run(paper, "{}").flags >> 10, 0);
        let floor = run(
            paper,
            r#"{"gilt":{"grain_version":2},"film_render":{"grain":{"density_min":[0.1,0.1,0.1]}}}"#,
        );
        let unknown = plan(sample(), "unmeasured", paper, v2).unwrap();
        for exact in [floor, unknown] {
            assert_eq!((exact.flags >> 10, exact.render), (0b001, c.render));
        }
        assert_eq!(a.flags >> 10, 0b111);
        assert_eq!(b.flags >> 10, 0b101);
        assert_eq!(c.flags >> 10, 0b001);
        assert_eq!(a.render, c.render + 10 * MIB);
        assert_eq!(b.render, c.render + 5 * MIB);
        // The no-PCHIP case still uses the CAM16 table. Check the same
        // bound as 4A on the strip workspace alone.
        assert!((24 * n..=28 * n + 5 * MIB).contains(&(c.render - cam16)));
        let old = run(
            paper,
            r#"{"film_render":{"grain":{"sublayers_active":false}}}"#,
        );
        let new = run(
            paper,
            r#"{"gilt":{"grain_version":2},"film_render":{"grain":{"sublayers_active":false}}}"#,
        );
        assert_eq!(old.render, 108 * n);
        assert_eq!(new.render, a.render);
        assert!(a.required <= 1536 * MIB);
        assert!(a.required >= 1480 * MIB);
        let small = SpektraMemoryRequest {
            source_width: 4096,
            source_height: 3072,
            width: 4096,
            height: 3072,
            output_width: 4096,
            output_height: 3072,
            ..sample()
        };
        let four = plan(small, "kodak_portra_400", paper, v2).unwrap();
        assert!((464 * MIB..512 * MIB).contains(&four.required));
        let mixed = SpektraMemoryRequest {
            strength: 0.6,
            ..sample()
        };
        let pair = plan(mixed, "kodak_portra_400", paper, v2).unwrap();
        assert_ne!(pair.flags & 4, 0);
        assert_eq!(pair.required, a.required);
        let recipe = r#"{"gilt":{"grain_version":2},"camera":{"film_format_mm":8,"diffusion_filter":{"active":true}},"enlarger":{"diffusion_filter":{"active":true}}}"#;
        let both = run(paper, recipe);
        assert_eq!((both.flags & 192, both.fft), (192, 0));
        assert!(both.required <= 1536 * MIB);
        assert_eq!(run("", recipe).flags & 192, 64);
        assert!(both.remaining >= both.render - n * 12);
    }

    #[test]
    fn budget_must_exceed_remaining_even_on_host() {
        let plan = plan(sample(), "kodak_portra_400", "", "{}").unwrap();
        assert!(matches!(
            admit(8064, 6048, plan, plan.remaining, true),
            Err(RenderFailure::MemoryLimit(8064, 6048, _, _))
        ));
        assert!(admit(8064, 6048, plan, plan.remaining + 1, true).is_ok());
    }

    #[cfg(not(target_os = "ios"))]
    #[test]
    fn full_android_50mp_boundary_and_native_decode() {
        let mut q = SpektraMemoryRequest {
            source_width: 8192,
            source_height: 6144,
            width: 8192,
            height: 6144,
            output_width: 8192,
            output_height: 6144,
            ..sample()
        };
        assert!(plan_for_format(q, "original", "", "{}", true).is_ok());
        q.route = 3;
        assert_eq!(plan(q, "", "", "{}").unwrap().decode, 50_331_648 * 48);
        q.source_height += 1;
        assert!(plan(q, "", "", "{}").is_err());
        assert!(pixels(16_385, 1).is_err());
    }

    #[test]
    fn native_decode_keeps_its_existing_headroom_boundary() {
        let q = SpektraMemoryRequest {
            route: 3,
            ..sample()
        };
        let raw = plan(q, "", "", "{}").unwrap();
        assert_eq!(raw.required, 8064 * 6048 * 48 + 64 * MIB);
        assert_eq!((raw.stage, raw.remaining), (1, 0));
    }
    #[test]
    fn viewfinder_peak_does_not_shrink_with_output_only_scaling() {
        let full = SpektraMemoryRequest {
            route: 1,
            ..sample()
        };
        let small = SpektraMemoryRequest {
            width: 4096,
            height: 3072,
            output_width: 4096,
            output_height: 3072,
            ..full
        };
        let plan_for = |q| plan(q, "", "", "{}").unwrap();
        assert_eq!(plan_for(small).required, plan_for(full).required);
        for (bits, bytes) in [(8, 20), (16, 24), (32, 32)] {
            let q = SpektraMemoryRequest {
                route: 4,
                bits,
                ..full
            };
            assert_eq!(plan_for(q).required, 8064 * 6048 * bytes + 48 * MIB);
        }
    }
    #[test]
    fn fft_tracks_real_psf_pitch_and_branch() {
        let filter = r#"{"enlarger":{"diffusion_filter":{"active":true}}}"#;
        let q = sample();
        let print = plan(q, "f", "paper", filter).unwrap();
        assert_eq!(print.fft, 15092 * 13068 * 48);
        assert!(print.render > print.fft);
        assert_eq!(plan(q, "f", "", filter).unwrap().fft, 0);
        assert_eq!(plan(q, "original", "", filter).unwrap().fft, 0);
        let camera = plan(
            q,
            "f",
            "",
            r#"{"camera":{"diffusion_filter":{"active":true}}}"#,
        )
        .unwrap();
        assert_eq!(print.fft, camera.fft);
        assert!(
            plan(
                SpektraMemoryRequest { height: 1, ..q },
                "f",
                "paper",
                filter
            )
            .is_err()
        );
        let aggregate = plan(
            q,
            "f",
            "paper",
            r#"{"film_render":{"grain":{"sublayers_active":false}}}"#,
        )
        .unwrap();
        assert_eq!(aggregate.render, 108 * 8064 * 6048);
        assert_ne!(aggregate.flags & 256, 0);
        assert!(
            plan(
                SpektraMemoryRequest {
                    width: u32::MAX,
                    ..q
                },
                "f",
                "",
                filter
            )
            .is_err()
        );
    }
}
