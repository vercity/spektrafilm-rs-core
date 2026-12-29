//! Sequential effect passes. Keep only one full RGB allocation in the render
//! path. Scratch is private, lossless native precision and never an asset.
use super::*;
use spektrafilm_core::color_reference::ColorReference;
use spektrafilm_math::precision::Scalar;
use std::io::{Cursor, Seek};
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) const ROWS: usize = 128;
pub(super) const RAM_LIMIT: usize = 32 << 20;

trait Scratch: Read + Write + Seek {}
impl<T: Read + Write + Seek> Scratch for T {}

fn save(data: &[Scalar], scratch_dir: Option<&Path>) -> Result<Box<dyn Scratch>> {
    let n = std::mem::size_of_val(data);
    let mut storage: Box<dyn Scratch> = if n <= RAM_LIMIT {
        Box::new(Cursor::new(Vec::with_capacity(n)))
    } else {
        use std::os::unix::fs::OpenOptionsExt;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        // Android apps cannot write to the shell temp directory. Never fall
        // back to it, even if a non-JNI caller omits the app cache path.
        #[cfg(target_os = "android")]
        let dir = scratch_dir
            .filter(|p| p.is_absolute())
            .context("missing absolute scratch directory")?;
        #[cfg(not(target_os = "android"))]
        let dir = scratch_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(std::env::temp_dir);
        let file = loop {
            let name = dir.join(format!(
                ".gilt-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match File::options()
                .create_new(true)
                .mode(0o600)
                .read(true)
                .write(true)
                .open(&name)
            {
                Ok(file) => {
                    std::fs::remove_file(name)?;
                    break file;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        };
        Box::new(file)
    };
    // SAFETY: Scalar is f32 or f64, with no padding. The borrow terminates
    // before any image mutation. Bytes never cross the process boundary.
    storage.write_all(unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), n) })?;
    storage.rewind()?;
    Ok(storage)
}

fn load(storage: &mut dyn Scratch, dst: &mut [Scalar]) -> Result<()> {
    // SAFETY: all bit patterns are valid IEEE floats. Only read a private
    // scratch stream produced by save(), with exclusive access to dst.
    let n = std::mem::size_of_val(dst);
    storage
        .read_exact(unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), n) })?;
    Ok(())
}

// Reuse the private checkpoint stream as F. Each band is read into
// scratch before overwriting it. This saves a whole 558 MiB stream at 8K.
pub(super) const EXCHANGE: usize = 4 << 20;
fn exchange(storage: &mut dyn Scratch, data: &mut [Scalar]) -> Result<()> {
    // SAFETY: same exclusive native float representation as load().
    let bytes = std::mem::size_of_val(data);
    let bytes = unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), bytes) };
    let mut tmp = vec![0; bytes.len().min(EXCHANGE)];
    for band in bytes.chunks_mut(EXCHANGE) {
        let slice = &mut tmp[..band.len()];
        storage.read_exact(slice)?;
        storage.seek(std::io::SeekFrom::Current(-(band.len() as i64)))?;
        storage.write_all(band)?;
        band.copy_from_slice(slice);
    }
    storage.rewind()?;
    Ok(())
}

pub(super) fn overlap_glare(p: &RuntimeParams, pixels: u64) -> bool {
    let glare = &p.print_render.glare;
    !p.io.scan_film
        && glare.active
        && glare.percent > 0.
        && pixels * 4 > RAM_LIMIT as u64
        && !p.enlarger.diffusion_filter.active
}

/// Larger bands avoid repeating Rayon jobs for each 128-row projection.
/// Only borrow the extra working set on a short interactive proof with
/// trial headroom. Keep the same geometry on a declined or failed GPU call.
pub(super) fn row_count(room_for_trial: bool, edge: u32, extent: u32, p: &RuntimeParams) -> usize {
    if room_for_trial
        && matches!(edge, 448 | 2048)
        && extent <= edge
        && p.film_render.grain.grain_version == 2
        && !p.film_render.grain.active
        && !p.io.crop
        && p.io.upscale_factor == 1.
    {
        512
    } else {
        ROWS
    }
}

pub(super) fn render(
    pipeline: &Pipeline,
    mut image: ImageBuf,
    input: RasterColor,
    output: RasterColor,
    strength: f32,
    process: &process::Process,
    gpu: Option<&dyn spektrafilm_math::preview::Compute>,
    rows: usize,
    reference: &ColorReference,
    mut cache: Option<&mut density::Request>,
    scratch_dir: Option<&Path>,
) -> Result<ImageBuf> {
    #[cfg(all(feature = "stage2a-audit", not(target_os = "ios")))]
    let rows = std::env::var("GILT_AUDIT_STRIP_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(rows)
        .clamp(1, image.height as usize);
    let effects = &pipeline.params.film_render;
    let pair = effects.grain.active || effects.halation.active;
    let transform = (input != output).then(|| ColorTransform::new(input, output));
    let geometry = |source| -> Result<ImageBuf> {
        let mut settings = pipeline.clone();
        settings.params.camera.auto_exposure = false;
        Ok(settings
            .process_with_taps(
                source,
                RenderTap::RgbIn,
                RenderTap::RgbPre,
                None,
                &CpuBackend,
            )?
            .image)
    };
    let resize = pipeline.params.io.crop || pipeline.params.io.upscale_factor != 1.;
    if strength == 0. && !pair {
        if resize {
            image = geometry(image)?;
        }
        if let Some(t) = transform {
            t.apply_image(&mut image);
        }
        return Ok(image);
    }
    let (w, h) = (image.width, image.height);
    let mut original = if strength < 1. {
        let mut source = save(&image.data, scratch_dir)?;
        if resize {
            let scaled = geometry(image)?;
            let aligned = save(&scaled.data, scratch_dir)?;
            drop(scaled);
            image = ImageBuf::new(w, h);
            load(&mut *source, &mut image.data)?;
            Some(aligned)
        } else {
            Some(source)
        }
    } else {
        None
    };
    process.shape_exposure(pipeline, &mut image);
    // Never keep two resident versions of a proof. On a density hit the
    // textured pass starts downstream, but a mixed-strength clean pass
    // still requires a fresh, grain- and halation-free emulsion.
    enum Fork {
        Input(ImageBuf),
        BeforeHalo(Box<dyn Scratch>),
        BeforeGrain(Box<dyn Scratch>),
    }
    let forked = pair && strength < 1.;
    let mut checkpoint = None;
    let (mut out, pitch) = if let Some(hit) = cache.as_ref().and_then(|c| c.read(gpu.is_some())) {
        let (_, _, pitch) = memory::working_size(w, h, &pipeline.params)?;
        if forked {
            checkpoint = Some(Fork::Input(image));
        } else {
            drop(image);
        }
        (hit, pitch)
    } else {
        let (mut density, pitch) = pipeline.strip_expose(image, rows, reference);
        if forked && effects.halation.active {
            checkpoint = Some(Fork::BeforeHalo(save(&density.data, scratch_dir)?));
        }
        pipeline.strip_develop(&mut density, pitch, rows, reference, true);
        if forked && !effects.halation.active {
            checkpoint = Some(Fork::BeforeGrain(save(&density.data, scratch_dir)?));
        }
        pipeline.strip_grain(&mut density, pitch, rows, gpu);
        if let Some(c) = cache.as_mut() {
            c.stage(&density, gpu.is_some())
        }
        (density, pitch)
    };
    let (width, height) = (out.width, out.height);
    let mut glare =
        if forked && gpu.is_none() && overlap_glare(&pipeline.params, out.pixel_count() as u64) {
            // The global seeded sequence depends only on paper settings and
            // dimensions. Generate it once while projecting the first print.
            rayon::join(
                || pipeline.strip_print(&mut out, pitch, rows, reference, None),
                || pipeline.strip_glare(width, height),
            )
            .1
        } else {
            pipeline.strip_print(&mut out, pitch, rows, reference, gpu);
            pipeline.strip_glare(width, height)
        };
    out = pipeline.strip_scan(out, rows, reference, gpu, glare.as_deref());
    let measured = process
        .lab_scan
        .then(|| lab_scan::measure(pipeline, &mut out, None))
        .transpose()?;
    let Some(ref mut source) = original else {
        return Ok(out);
    };
    let mut filtered = if let Some(fork) = checkpoint {
        // Reuse exactly the same seeded scalar plane. Do not carry a
        // 186 MiB plane across the 8K clean branch's spatial workspaces.
        let mut spilled = None;
        if glare
            .as_ref()
            .is_some_and(|g| std::mem::size_of_val(g.as_slice()) > RAM_LIMIT)
        {
            spilled = Some(save(&glare.take().unwrap(), scratch_dir)?);
        }
        let filtered = match fork {
            Fork::Input(input) => {
                let filtered = save(&out.data, scratch_dir)?;
                drop(out);
                out = pipeline.strip_expose(input, rows, reference).0;
                pipeline.strip_develop(&mut out, pitch, rows, reference, false);
                filtered
            }
            Fork::BeforeHalo(mut saved) => {
                exchange(&mut *saved, &mut out.data)?;
                pipeline.strip_develop(&mut out, pitch, rows, reference, false);
                saved
            }
            Fork::BeforeGrain(mut saved) => {
                exchange(&mut *saved, &mut out.data)?;
                saved
            }
        };
        pipeline.strip_print(&mut out, pitch, rows, reference, gpu);
        if let Some(mut plane) = spilled {
            let mut data = vec![0.; out.pixel_count()];
            load(&mut *plane, &mut data)?;
            glare = Some(data);
        }
        out = pipeline.strip_scan(out, rows, reference, gpu, glare.as_deref());
        if let Some(timing) = measured {
            timing.apply_clean(&mut out);
        }
        Some(filtered)
    } else {
        None
    };
    drop(glare);
    let weight = from_f32(1. - strength);
    let stride = out.width as usize * 3;
    for dst in out.data.chunks_mut(stride * rows) {
        let mut src = ImageBuf::new(out.width, (dst.len() / stride) as u32);
        load(&mut **source, &mut src.data)?;
        if let Some(t) = &transform {
            t.apply_image(&mut src);
        }
        if let Some(ref mut film) = filtered {
            let mut band = vec![0.; dst.len()];
            load(&mut **film, &mut band)?;
            dst.par_iter_mut()
                .zip(src.data)
                .zip(band)
                .for_each(|((c, s), f)| *c = f + (s - *c) * weight);
        } else {
            dst.par_iter_mut()
                .zip(src.data)
                .for_each(|(f, s)| *f += (s - *f) * weight);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wider_bands_only_for_short_ungrained_trials_with_headroom() {
        let mut p = RuntimeParams::default();
        p.film_render.grain.grain_version = 2;
        p.film_render.grain.active = false;
        assert_eq!(row_count(true, 2048, 2048, &p), 512);
        assert_eq!(row_count(false, 2048, 2048, &p), ROWS);
        assert_eq!(row_count(true, 2048, 2049, &p), ROWS);
        assert_eq!(row_count(true, 8064, 2048, &p), ROWS);
        p.io.upscale_factor = 2.;
        assert_eq!(row_count(true, 2048, 2048, &p), ROWS);
        p.io.upscale_factor = 1.;
        p.film_render.grain.active = true;
        assert_eq!(row_count(true, 2048, 2048, &p), ROWS);
        p.film_render.grain.active = false;
        p.film_render.grain.grain_version = 1;
        assert_eq!(row_count(true, 2048, 2048, &p), ROWS);
    }

    #[test]
    fn native_scratch_roundtrips_and_short_reads_fail() {
        for n in [24, RAM_LIMIT / std::mem::size_of::<Scalar>() + 1] {
            let mut values = vec![0.0; n];
            values[0] = from_f32(-0.025);
            values[n - 1] = from_f32(8.125);
            let dir = std::env::temp_dir().join(format!("gilt-spill-{}", std::process::id()));
            if n * std::mem::size_of::<Scalar>() > RAM_LIMIT {
                assert!(save(&values, Some(&dir)).is_err());
            }
            std::fs::create_dir(&dir).unwrap();
            let mut stored = save(&values, Some(&dir)).unwrap();
            // File-backed spills are unlinked immediately, even while open.
            std::fs::remove_dir(&dir).unwrap();
            values.fill(0.0);
            values[n / 2] = -7.0;
            exchange(&mut *stored, &mut values).unwrap();
            assert_eq!(values[0], from_f32(-0.025));
            assert_eq!(values[n - 1], from_f32(8.125));
            load(&mut *stored, &mut values).unwrap();
            assert_eq!(values[0], 0.);
            assert_eq!(values[n / 2], -7.);
            assert_eq!(values[n - 1], 0.);
            assert!(exchange(&mut *stored, &mut values[..1]).is_err());
        }
    }
}
