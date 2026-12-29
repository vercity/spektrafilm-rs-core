//! One post-grain CMY image for interactive proofs. A slot is never shared
//! by reference with a render: a hit copies under the lock, eviction drops
//! the mapping immediately. No image, path or digest goes to disk or logs.
use super::{ImageBuf, Path, Pipeline, SpektraRawOptions, process::Process};
use spektrafilm_core::calibration::EmulsionRevision;
use spektrafilm_math::precision::Scalar;
use std::sync::{Mutex, MutexGuard};

type Digest = [u8; 32];

#[cfg(any(target_os = "macos", target_os = "ios"))]
unsafe extern "C" {
    fn CC_SHA256(input: *const u8, count: u32, output: *mut u8) -> *mut u8;
    fn gilt_trial_map(length: usize) -> *mut u8;
    fn gilt_trial_unmap(ptr: *mut u8, length: usize);
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn digest(data: &[u8]) -> Option<Digest> {
    let mut result = [0u8; 32];
    // SAFETY: CommonCrypto reads exactly count bytes synchronously and
    // writes the SHA-256 digest into our disjoint 32-byte buffer.
    let p = unsafe {
        CC_SHA256(
            data.as_ptr(),
            data.len().try_into().ok()?,
            result.as_mut_ptr(),
        )
    };
    (!p.is_null()).then_some(result)
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn digest(_: &[u8]) -> Option<Digest> {
    None
}

fn pixels(data: &[Scalar]) -> &[u8] {
    // SAFETY: Scalar is an initialized primitive float without padding.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) }
}

struct Mapping {
    ptr: std::ptr::NonNull<u8>,
    bytes: usize,
}

// SAFETY: owned exclusively by Slot. Only copying operations while holding
// its mutex touch the mapping. The address never escapes this module.
unsafe impl Send for Mapping {}

impl Mapping {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn new(data: &[Scalar]) -> Option<Self> {
        let bytes = std::mem::size_of_val(data);
        if bytes == 0 {
            return None;
        }
        // SAFETY: the returned private mapping has at least bytes writable bytes.
        unsafe {
            let ptr = std::ptr::NonNull::new(gilt_trial_map(bytes))?;
            std::ptr::copy_nonoverlapping(data.as_ptr().cast(), ptr.as_ptr(), bytes);
            Some(Self { ptr, bytes })
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    fn new(_: &[Scalar]) -> Option<Self> {
        None
    }

    fn copy_into(&self, data: &mut [Scalar]) {
        assert_eq!(std::mem::size_of_val(data), self.bytes);
        // SAFETY: exact span from new(), exclusive destination, same Scalar.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), data.as_mut_ptr().cast(), self.bytes)
        }
    }
}
impl Drop for Mapping {
    fn drop(&mut self) {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        // SAFETY: matching length and exactly one owner even after eviction.
        unsafe {
            gilt_trial_unmap(self.ptr.as_ptr(), self.bytes)
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Key {
    revision: EmulsionRevision,
    input: Digest,
    recipe: Digest,
    edge: u32,
    width: u32,
    height: u32,
}

struct Entry {
    key: Key,
    metal: bool,
    plane: Mapping,
    pending: Option<u64>,
    skipped_quick: bool,
}
struct Slot {
    epoch: u64,
    sequence: u64,
    hits: u64,
    entry: Option<Entry>,
}
static SLOT: Mutex<Slot> = Mutex::new(Slot {
    epoch: 0,
    sequence: 0,
    hits: 0,
    entry: None,
});
fn slot() -> MutexGuard<'static, Slot> {
    SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

#[unsafe(no_mangle)]
pub extern "C" fn spektra_trial_density_bytes() -> u64 {
    slot().entry.as_ref().map_or(0, |v| v.plane.bytes as u64)
}
#[unsafe(no_mangle)]
pub extern "C" fn spektra_trial_density_hits() -> u64 {
    slot().hits
}

pub(super) fn epoch() -> u64 {
    slot().epoch
}
pub(super) fn clear() {
    let mut s = slot();
    s.epoch = s.epoch.wrapping_add(1);
    s.entry = None;
}

pub(super) struct Request {
    epoch: u64,
    key: Key,
    pending: Option<u64>,
}

impl Request {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        epoch: u64,
        image: &ImageBuf,
        pipeline: &Pipeline,
        process: &Process,
        dir: &Path,
        film: &str,
        channels: [usize; 3],
        json: &str,
        options: SpektraRawOptions,
        correction: f64,
        lock: Option<f64>,
    ) -> Option<Self> {
        let p = &pipeline.params;
        let edge = options.max_long_edge;
        let (width, height, _) = super::memory::working_size(image.width, image.height, p).ok()?;
        if !matches!(edge, 448 | 2048)
            || image.width.max(image.height) > edge
            || width.max(height) > edge
            || p.film_render.grain.grain_version != 2
            || process.latitude
            || std::mem::size_of::<Scalar>() != 4
        {
            return None;
        }
        let revision = EmulsionRevision::read(dir, film, p)?;
        // Serialize effective settings, excluding only known downstream controls.
        let mut settings = p.settings.clone();
        settings.use_enlarger_lut = false;
        settings.use_scanner_lut = false;
        settings.lut_resolution = 0;
        settings.neutral_print_filters_from_database = false;
        let mut io = p.io.clone();
        io.scan_film = false;
        io.output_color_space.clear();
        io.output_cctf_encoding = false;
        io.output_gamut_compress = Default::default();
        let original: serde_json::Value = serde_json::from_str(json).ok()?;
        // Explicitly include fields omitted by serde, as well as the slide
        // white/black correction that feeds BOTH camera and log exposure.
        let recipe = serde_json::to_vec(&(
            (
                film,
                channels,
                &pipeline.film,
                &pipeline.film.data.base_density,
            ),
            (
                &p.camera,
                p.camera.locked_autoexposure_ev.or(lock).map(f64::to_bits),
                correction.to_bits(),
            ),
            (
                &p.film_render,
                p.film_render.grain.frame_seed,
                process.years,
                process.silver,
            ),
            (settings, io, original.get("raw")),
            (
                image.width,
                image.height,
                options.input_format,
                options.native_raw_baseline_ev,
                options.video_aspect,
                options.preview_aspect,
                options.grain,
                options.halation,
            ),
        ))
        .ok()?;
        let key = Key {
            revision,
            input: digest(pixels(&image.data))?,
            recipe: digest(&recipe)?,
            edge,
            width,
            height,
        };
        Some(Self {
            epoch,
            key,
            pending: None,
        })
    }

    pub(super) fn same_resources(&self, before: Option<&EmulsionRevision>) -> bool {
        Some(&self.key.revision) == before
    }

    pub(super) fn read(&self, metal: bool) -> Option<ImageBuf> {
        let mut s = slot();
        if self.epoch != s.epoch {
            return None;
        }
        let e = s.entry.as_mut()?;
        if e.pending.is_some() || e.key != self.key || e.metal != metal {
            return None;
        }
        let mut image = ImageBuf::new(self.key.width, self.key.height);
        e.plane.copy_into(&mut image.data);
        e.skipped_quick = false;
        s.hits = s.hits.wrapping_add(1);
        Some(image)
    }

    // A GPU command may still fail downstream. Publish only after the full
    // attempt succeeds; otherwise the pending slot cannot be read.
    pub(super) fn stage(&mut self, image: &ImageBuf, metal: bool) {
        if (image.width, image.height) != (self.key.width, self.key.height) {
            return;
        }
        let mut s = slot();
        if self.epoch != s.epoch {
            return;
        }
        if let Some(previous) = &mut s.entry {
            // Preserve the refined proof through one intervening quick
            // preview. A sustained drag (two quick requests) takes the slot.
            if previous.pending.is_none()
                && previous.key.edge == 2048
                && self.key.edge == 448
                && !previous.skipped_quick
            {
                previous.skipped_quick = true;
                return;
            }
        }
        s.entry = None; // unmap the old plane BEFORE allocating the next
        let Some(plane) = Mapping::new(&image.data) else {
            return;
        };
        s.sequence = s.sequence.wrapping_add(1);
        self.pending = Some(s.sequence);
        s.entry = Some(Entry {
            key: self.key.clone(),
            metal,
            plane,
            pending: self.pending,
            skipped_quick: false,
        });
    }

    pub(super) fn finish(&mut self, success: bool) {
        let Some(token) = self.pending.take() else {
            return;
        };
        let mut s = slot();
        if self.epoch == s.epoch && s.entry.as_ref().is_some_and(|e| e.pending == Some(token)) {
            if success {
                s.entry.as_mut().unwrap().pending = None
            } else {
                s.entry = None
            }
        }
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        self.finish(false)
    }
}

#[cfg(test)]
pub(super) static TEST_GATE: Mutex<()> = Mutex::new(());

#[cfg(all(test, any(target_os = "ios", target_os = "macos")))]
mod tests {
    use super::*;
    use crate::{LINEAR_SRGB_RGBA, RuntimeParams, cache};
    use std::path::PathBuf;

    fn fixture() -> (PathBuf, Pipeline, SpektraRawOptions) {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let a = cache::request();
        let film = a.load_profile_by_name(&dir, "kodak_portra_400").unwrap();
        let paper = a.load_profile_by_name(&dir, "kodak_portra_endura").unwrap();
        let mut p = RuntimeParams::default();
        p.film_render.grain.grain_version = 2;
        let pipeline = Pipeline::new(film, paper, p);
        let o = SpektraRawOptions {
            input_format: LINEAR_SRGB_RGBA,
            max_long_edge: 448,
            linear_output: 1,
            video_aspect: 0.,
            preview_aspect: 0.,
            strength: 1.,
            grain: 0.36,
            halation: 0.018,
            native_raw_baseline_ev: 0.,
            grain_seed: 0,
        };
        (dir, pipeline, o)
    }

    #[test]
    fn effective_emulsion_inputs_are_isolated_from_delivery() {
        let (dir, pipeline, o) = fixture();
        let mut image = ImageBuf::new(12, 7);
        let process = Process::default();
        let get = |p: &Pipeline,
                   input: &ImageBuf,
                   proc: &Process,
                   raw: &str,
                   channels,
                   correction,
                   options| {
            Request::new(
                0,
                input,
                p,
                proc,
                &dir,
                "kodak_portra_400",
                channels,
                raw,
                options,
                correction,
                None,
            )
            .map(|r| r.key.clone())
        };
        let base = get(&pipeline, &image, &process, "{}", [0, 1, 2], 1., o).unwrap();
        let mutations: &[fn(&mut Pipeline)] = &[
            |p| p.params.camera.locked_autoexposure_ev = Some(0.45),
            |p| p.params.camera.exposure_compensation_ev = 0.1,
            |p| p.params.camera.film_format_mm = 56.,
            |p| p.params.camera.diffusion_filter.active = true,
            |p| p.params.camera.lens_blur_um = 5.,
            |p| p.params.film_render.development_time = Some(9.),
            |p| p.params.film_render.development_stops = Some(1.),
            |p| p.params.film_render.density_curve_gamma = 1.25,
            |p| p.params.film_render.grain.frame_seed = 45,
            |p| p.params.film_render.grain.active = false,
            |p| p.params.film_render.grain.agx_particle_area_um2 *= 1.2,
            |p| p.params.film_render.grain.blur_dye_clouds_um += 0.1,
            |p| p.params.film_render.halation.active = false,
            |p| p.params.film_render.halation.scatter_amount *= 1.3,
            |p| p.params.film_render.dir_couplers.amount = 0.11,
            |p| p.params.film_render.glare.percent += 0.2,
            |p| p.params.settings.use_cat16 = false,
            |p| p.params.io.crop = true,
            |p| p.params.io.input_color_space = "sRGB".into(),
            // Portra has missing (NaN) measurements at the UV end.
            |p| {
                *p.film
                    .data
                    .base_density
                    .iter_mut()
                    .find(|v| v.is_finite())
                    .unwrap() += 0.001
            },
            |p| p.film.data.log_exposure[0] += 0.001,
        ];
        for (i, change) in mutations.iter().enumerate() {
            let mut altered = pipeline.clone();
            change(&mut altered);
            assert!(
                get(&altered, &image, &process, "{}", [0, 1, 2], 1., o).unwrap() != base,
                "mutation {i}"
            );
        }
        let mut downstream = pipeline.clone();
        downstream.params.io.scan_film = true;
        downstream.params.io.output_color_space = "Display P3".into();
        downstream.params.print_render.glare.active = false;
        downstream.params.enlarger.print_exposure = 1.5;
        downstream.params.scanner.lens_blur = 1.25;
        downstream.params.settings.use_enlarger_lut = true;
        let mut change = Process {
            lab_scan: true,
            edge: Some("400".into()),
            ..Default::default()
        };
        assert!(get(&downstream, &image, &change, "{}", [0, 1, 2], 1., o).unwrap() == base);
        change.latitude = true;
        assert!(get(&pipeline, &image, &change, "{}", [0, 1, 2], 1., o).is_none());
        for c in [
            Process {
                years: 10.,
                ..Default::default()
            },
            Process {
                silver: 0.5,
                ..Default::default()
            },
        ] {
            assert!(get(&pipeline, &image, &c, "{}", [0, 1, 2], 1., o).unwrap() != base);
        }
        for edge in [0, 512, 4096, 8064] {
            assert!(
                get(
                    &pipeline,
                    &image,
                    &process,
                    "{}",
                    [0, 1, 2],
                    1.,
                    SpektraRawOptions {
                        max_long_edge: edge,
                        ..o
                    }
                )
                .is_none()
            );
        }
        assert!(
            get(
                &pipeline,
                &image,
                &process,
                r#"{"raw":{"white_balance":"daylight"}}"#,
                [0, 1, 2],
                1.,
                o
            )
            .unwrap()
                != base
        );
        assert!(get(&pipeline, &image, &process, "{}", [2, 0, 1], 1., o).unwrap() != base);
        assert!(
            get(
                &pipeline,
                &image,
                &process,
                "{}",
                [0, 1, 2],
                f64::from_bits(1f64.to_bits() + 1),
                o
            )
            .unwrap()
                != base
        );
        *image.data.last_mut().unwrap() = 0.5;
        assert!(get(&pipeline, &image, &process, "{}", [0, 1, 2], 1., o).unwrap() != base);
    }

    #[test]
    fn single_mapping_transaction_and_epoch_fence() {
        let _gate = TEST_GATE.lock().unwrap();
        clear();
        let (dir, p, o) = fixture();
        let input = ImageBuf::new(12, 7);
        let request = || {
            Request::new(
                epoch(),
                &input,
                &p,
                &Process::default(),
                &dir,
                "kodak_portra_400",
                [0, 1, 2],
                "{}",
                o,
                1.,
                None,
            )
            .unwrap()
        };
        let mut a = request();
        let mut b = request();
        a.stage(&input, true);
        assert!(b.read(true).is_none());
        b.stage(&input, false);
        a.finish(true);
        assert!(a.read(false).is_none());
        b.finish(true);
        assert!(a.read(true).is_none());
        assert_eq!(a.read(false).unwrap().data, input.data);
        assert_eq!(spektra_trial_density_bytes(), 12 * 7 * 12);
        b.stage(&input, true);
        b.finish(false);
        assert_eq!(spektra_trial_density_bytes(), 0);
        a.stage(&input, false);
        std::thread::spawn(|| cache::spektra_release_calibration_cache())
            .join()
            .unwrap();
        a.finish(true);
        b.stage(&input, false);
        b.finish(true);
        assert_eq!(spektra_trial_density_bytes(), 0);
        let mut fresh = request();
        fresh.stage(&input, false);
        fresh.finish(true);
        assert!(a.read(false).is_none());
        assert!(fresh.read(false).is_some());
        clear();
    }
}
