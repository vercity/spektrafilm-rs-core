//! Optional, process-local LRU for immutable calibration resources. Only a caller
//! that owns the data directory's lifetime opts in. Never cache a Pipeline or
//! its runtime settings, image data, RNG state, or the result of a failed read.
use std::{
    any::Any,
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::SystemTime,
};

use spektrafilm_math::{pchip3d::PreparedPchip3d, spectral::TcLut};

use crate::{
    neutral_filters::NeutralFilters,
    params::RuntimeParams,
    pipeline::Pipeline,
    profile::{self, Profile, ProfileError},
    spectral_service::{self, SpectraLut},
};

pub struct CalibrationCache {
    limit: usize,
    state: OnceLock<Arc<Mutex<State>>>,
}

#[derive(Default)]
struct State {
    epoch: u64,
    bytes: usize,
    entries: VecDeque<Entry>,
}

struct Entry {
    key: Key,
    value: Arc<dyn Any + Send + Sync>,
    bytes: usize,
}

#[derive(PartialEq, Eq)]
struct Key {
    file: Revision,
    // Exact inputs, not a digest: no rounded JSON numbers or collision policy.
    inputs: Vec<u8>,
}

/// Bundle resources are immutable while the app is running. Also detect
/// replacement or edits in developer and test data directories.
#[derive(Clone, PartialEq, Eq)]
struct Revision {
    path: PathBuf,
    size: u64,
    modified: SystemTime,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

/// File identities used upstream of the post-grain checkpoint. Paper
/// profiles and neutral print filters do not enter this part of the render.
#[derive(Clone, PartialEq, Eq)]
pub struct EmulsionRevision([Revision; 3]);

impl EmulsionRevision {
    pub fn read(dir: &Path, film: &str, params: &RuntimeParams) -> Option<Self> {
        let arctic = params.settings.rgb_to_raw_method == "arctic2026alpha02";
        Some(Self([
            Revision::read(dir)?,
            Revision::read(&profile::profile_path(dir, film))?,
            Revision::read(&spectral_service::spectra_path(dir, arctic))?,
        ]))
    }
}

impl Revision {
    fn read(path: &Path) -> Option<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        let path = std::path::absolute(path).ok()?;
        let m = path.metadata().ok()?;
        Some(Self {
            path,
            size: m.len(),
            modified: m.modified().ok()?,
            #[cfg(unix)]
            identity: (m.dev(), m.ino(), m.ctime(), m.ctime_nsec()),
        })
    }
}

/// Hold one token for the entire job, including profile reads. Purging during
/// a render prevents that job from refilling any of the caches afterwards.
#[derive(Default)]
pub struct CalibrationRequest<'a> {
    cache: Option<&'a CalibrationCache>,
    epoch: u64,
}

impl CalibrationCache {
    pub const fn new(byte_limit: usize) -> Self {
        Self {
            limit: byte_limit,
            state: OnceLock::new(),
        }
    }

    fn shared(&self) -> &Arc<Mutex<State>> {
        self.state
            .get_or_init(|| Arc::new(Mutex::new(State::default())))
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.shared().lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn request(&self) -> CalibrationRequest<'_> {
        CalibrationRequest {
            cache: Some(self),
            epoch: self.lock().epoch,
        }
    }

    pub fn clear(&self) {
        let mut state = self.lock();
        let epoch = state.epoch.wrapping_add(1);
        let old = std::mem::replace(
            &mut *state,
            State {
                epoch,
                ..State::default()
            },
        );
        drop(state);
        drop(old);
    }
}

/// An immutable request token for lazily building CPU projection tables. The
/// pipeline may outlive the original request, so keep the same cache and
/// captured epoch, never a fresh token after a memory warning.
#[derive(Default)]
pub(crate) struct LutSession {
    cache: Option<CalibrationCache>,
    epoch: u64,
    root: PathBuf,
    usage: [AtomicU64; 4],
}

impl LutSession {
    pub(crate) fn new(request: &CalibrationRequest<'_>, root: &Path) -> Self {
        Self {
            cache: request.cache.map(|c| CalibrationCache {
                limit: c.limit,
                state: OnceLock::from(Arc::clone(c.shared())),
            }),
            epoch: request.epoch,
            root: root.to_path_buf(),
            usage: Default::default(),
        }
    }

    pub(crate) fn cam16(
        &self,
        inputs: impl FnOnce() -> Vec<u8>,
        build: impl FnOnce() -> Result<crate::gamut_compression::ScanLut, ()>,
    ) -> Option<Arc<crate::gamut_compression::ScanLut>> {
        CalibrationRequest {
            cache: self.cache.as_ref(),
            epoch: self.epoch,
        }
        .cached(&self.root, inputs, build, |table| table.bytes())
        .ok()
    }

    pub(crate) fn prepared(
        &self,
        inputs: impl FnOnce() -> Vec<u8>,
        build: impl FnOnce() -> Result<PreparedPchip3d, ()>,
    ) -> Option<Arc<PreparedPchip3d>> {
        let request = CalibrationRequest {
            cache: self.cache.as_ref(),
            epoch: self.epoch,
        };
        // The directory revision namespaces the cache. Inputs include every
        // effective f64 array actually consumed by the projection, so changes
        // to derived profiles or calibration data invalidate the right tables.
        request
            .cached(&self.root, inputs, build, |p| {
                [
                    &p.lut,
                    &p.slope_x,
                    &p.slope_y,
                    &p.slope_z,
                    &p.cell_min,
                    &p.cell_max,
                ]
                .into_iter()
                .map(vec_bytes)
                .sum()
            })
            .ok()
    }

    pub(crate) fn record(&self, scan: bool, total: usize, fallback: usize) {
        let i = usize::from(scan) * 2;
        self.usage[i].fetch_add((total - fallback) as u64, Ordering::Relaxed);
        self.usage[i + 1].fetch_add(fallback as u64, Ordering::Relaxed);
    }

    pub(crate) fn usage(&self) -> [u64; 4] {
        std::array::from_fn(|i| self.usage[i].load(Ordering::Relaxed))
    }
}

impl State {
    fn lookup<T: Any + Send + Sync>(&mut self, key: &Key) -> Option<Arc<T>> {
        let index = self
            .entries
            .iter()
            .position(|e| e.key == *key && e.value.is::<T>())?;
        let entry = self.entries.remove(index)?;
        let value = Arc::clone(&entry.value);
        self.entries.push_back(entry);
        value.downcast().ok()
    }
}

impl CalibrationRequest<'_> {
    fn cached<T: Any + Send + Sync, E>(
        &self,
        path: &Path,
        inputs: impl FnOnce() -> Vec<u8>,
        load: impl FnOnce() -> Result<T, E>,
        heap: impl FnOnce(&T) -> usize,
    ) -> Result<Arc<T>, E> {
        let Some(cache) = self.cache else {
            return load().map(Arc::new);
        };
        let Some(file) = Revision::read(path) else {
            return load().map(Arc::new);
        };
        let key = Key {
            file,
            inputs: inputs(),
        };
        {
            let mut state = cache.lock();
            if state.epoch == self.epoch {
                if let Some(value) = state.lookup(&key) {
                    return Ok(value);
                }
            } else {
                drop(state);
                return load().map(Arc::new);
            }
        }
        // No disk read, BLAS call or nested source lookup under the lock.
        let value = Arc::new(load()?);
        let bytes = heap(&value)
            + size_of::<T>()
            + 2 * size_of::<usize>()
            + key.inputs.capacity()
            + key.file.path.capacity()
            + size_of::<Entry>();
        if bytes > cache.limit || Revision::read(path).as_ref() != Some(&key.file) {
            return Ok(value);
        }
        let mut state = cache.lock();
        if state.epoch != self.epoch {
            return Ok(value);
        }
        if let Some(existing) = state.lookup(&key) {
            return Ok(existing);
        }
        while state.bytes > cache.limit - bytes || state.entries.len() >= 32 {
            let entry = state.entries.pop_front().expect("positive LRU size");
            state.bytes -= entry.bytes;
        }
        state.entries.push_back(Entry {
            key,
            value: value.clone(),
            bytes,
        });
        state.bytes += bytes;
        Ok(value)
    }

    pub fn load_profile_by_name(&self, dir: &Path, stock: &str) -> Result<Profile, ProfileError> {
        let path = profile::profile_path(dir, stock);
        let profile = self.cached(
            &path,
            Vec::new,
            || profile::load_profile(&path),
            profile_bytes,
        )?;
        // The iOS bridge may reorder channels and age the emulsion in place.
        Ok(Arc::unwrap_or_clone(profile))
    }

    pub fn new_with_spectral(
        &self,
        film: Profile,
        print: Profile,
        params: RuntimeParams,
        dir: &Path,
    ) -> Result<Pipeline, String> {
        Pipeline::calibrate(film, print, params, dir, self)
    }

    pub(crate) fn neutral_filters(&self, dir: &Path) -> Arc<NeutralFilters> {
        self.cached(
            &NeutralFilters::path(dir),
            Vec::new,
            || NeutralFilters::try_load(dir).ok_or(()),
            NeutralFilters::heap_bytes,
        )
        .unwrap_or_default()
    }

    pub(crate) fn tc_lut(
        &self,
        dir: &Path,
        film: &Profile,
        params: &RuntimeParams,
        sensitivity: &[[f64; 3]],
        build: impl FnOnce(&SpectraLut) -> Result<TcLut, String>,
    ) -> Result<Arc<TcLut>, String> {
        let arctic = params.settings.rgb_to_raw_method == "arctic2026alpha02";
        let path = spectral_service::spectra_path(dir, arctic);
        self.cached(
            &path,
            || tc_inputs(film, params, sensitivity),
            || {
                let source = self.cached(
                    &path,
                    Vec::new,
                    || {
                        if arctic {
                            spectral_service::load_arctic2026alpha02_lut(dir)
                        } else {
                            spectral_service::load_spectra_lut(dir)
                        }
                    },
                    |lut| vec_bytes(&lut.data),
                )?;
                build(&source)
            },
            |lut| vec_bytes(&lut.data),
        )
    }
}

// The final, bandpass-filtered sensitivity already incorporates UV, IR and
// any profile mutations. The selected illuminant identifies both built-in
// spectra and the white point. Nothing downstream of TC is reused.
fn tc_inputs(film: &Profile, p: &RuntimeParams, sensitivity: &[[f64; 3]]) -> Vec<u8> {
    fn vector(bytes: &mut Vec<u8>, values: &[f64]) {
        bytes.extend(values.len().to_ne_bytes());
        for value in values {
            bytes.extend(value.to_ne_bytes());
        }
    }
    let settings = &p.settings;
    let gamut = &p.io.input_gamut_compress;
    let mut bytes = Vec::new();
    for field in [
        settings.rgb_to_raw_method.as_str(),
        film.info.reference_illuminant.as_str(),
        gamut.effective_algorithm(),
    ] {
        bytes.extend(field.len().to_ne_bytes());
        bytes.extend(field.as_bytes());
    }
    for knee in gamut.knee {
        bytes.extend(knee.to_ne_bytes());
    }
    bytes.extend(settings.spectral_gaussian_blur.to_ne_bytes());
    bytes.push(settings.apply_hanatos2025_adaptation_window as u8);
    bytes.push(settings.apply_hanatos2025_adaptation_surface as u8);
    vector(&mut bytes, sensitivity.as_flattened());
    vector(&mut bytes, &film.data.hanatos2025_adaptation_window_params);
    for row in &film.data.hanatos2025_adaptation_surface_params {
        vector(&mut bytes, row);
    }
    bytes
}

fn vec_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * size_of::<T>()
}

fn matrix_bytes(rows: &Vec<Vec<f64>>) -> usize {
    vec_bytes(rows) + rows.iter().map(vec_bytes).sum::<usize>()
}

// Charge the decoded representation, including the nested vectors, not
// compressed JSON bytes. No charge for request-local copies after eviction.
fn profile_bytes(profile: &Profile) -> usize {
    let m = &profile.metadata;
    let i = &profile.info;
    let d = &profile.data;
    let strings = [
        &m.version,
        &m.copyright,
        &m.created,
        &m.license,
        &m.citation,
        &m.datasource,
        &i.film_type,
        &i.support,
        &i.stage,
        &i.usage,
        &i.antihalation,
        &i.channel_model,
        &i.densitometer,
        &i.reference_illuminant,
        &i.viewing_illuminant,
    ];
    let mut bytes: usize = strings
        .into_iter()
        .chain([&i.stock, &i.name, &i.target_print].into_iter().flatten())
        .map(String::capacity)
        .sum();
    for values in [
        &d.wavelengths,
        &d.hanatos2025_adaptation_window_params,
        &d.base_density,
        &d.midscale_neutral_density,
        &d.log_exposure,
        &d.development_time,
    ] {
        bytes += vec_bytes(values);
    }
    for rows in [
        &d.log_sensitivity,
        &d.hanatos2025_adaptation_surface_params,
        &d.channel_density,
        &d.base_density_rows,
        &d.density_curves,
    ] {
        bytes += matrix_bytes(rows);
    }
    bytes += vec_bytes(&d.density_curves_layers)
        + d.density_curves_layers
            .iter()
            .map(matrix_bytes)
            .sum::<usize>();
    if let Some(model) = &d.density_curves_model {
        bytes += model.model_type.capacity()
            + matrix_bytes(&model.centers)
            + matrix_bytes(&model.amplitudes)
            + matrix_bytes(&model.sigmas);
    }
    bytes
        + vec_bytes(&d.development_conditions)
        + d.development_conditions
            .iter()
            .map(|c| c.basis.capacity())
            .sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    fn data() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data")
    }

    #[test]
    fn lut33_cache_reuses_projection_tables_subject_to_epoch_and_byte_limit() {
        use spektrafilm_math::pchip3d::{PreparedPchip3d, prepare_pchip_3d};

        let dir = data();
        let cache = CalibrationCache::new(6 << 20); // one complete table, never two
        let fetch = |session: &LutSession, tag: u8| {
            session
                .prepared(
                    || vec![tag],
                    || Ok(prepare_pchip_3d(vec![tag as f64; 33 * 33 * 33 * 3], 33)),
                )
                .unwrap()
        };
        let a = LutSession::new(&cache.request(), &dir);
        let b = LutSession::new(&cache.request(), &dir);
        let print = fetch(&a, 0);
        assert!(Arc::ptr_eq(&print, &fetch(&b, 0)));
        let scan = fetch(&b, 1);
        assert_eq!(scan.lut[0], 1.);
        assert_eq!(print.lut[0], 0.);
        {
            let s = cache.lock();
            assert_eq!(s.entries.len(), 1);
            assert!(s.entries[0].value.is::<PreparedPchip3d>());
            assert!(s.bytes >= 5_022_816 && s.bytes <= cache.limit);
        }
        assert!(!Arc::ptr_eq(&print, &fetch(&a, 0)));
        cache.clear();
        fetch(&b, 1);
        assert_eq!(
            cache.lock().bytes,
            0,
            "a stale pipeline repopulated after a purge"
        );
        let fresh = LutSession::new(&cache.request(), &dir);
        assert!(!Arc::ptr_eq(&scan, &fetch(&fresh, 1)));
        assert_eq!(cache.lock().entries.len(), 1);
    }

    #[test]
    fn cached_tables_depend_on_effective_spectral_inputs_only() {
        let dir = data();
        let cache = CalibrationCache::new(24 << 20);
        let request = cache.request();
        let build = |p| {
            let film = request
                .load_profile_by_name(&dir, "kodak_gold_200")
                .unwrap();
            let print = request
                .load_profile_by_name(&dir, "kodak_portra_endura")
                .unwrap();
            request.new_with_spectral(film, print, p, &dir).unwrap()
        };
        let a = build(RuntimeParams::default());
        let mut changed = RuntimeParams::default();
        changed.camera.filter_uv = [1., 415., 15.];
        let b = build(changed);
        assert_ne!(a.tc_lut().unwrap().data, b.tc_lut().unwrap().data);
        let mut other = RuntimeParams::default();
        other.camera.locked_autoexposure_ev = Some(-0.4);
        other.film_render.grain.frame_seed = 724;
        other.enlarger.m_filter_shift = 12.;
        let again = build(other);
        assert!(std::ptr::eq(a.tc_lut().unwrap(), again.tc_lut().unwrap()));
        assert_ne!(a.print_illuminant_slice(), again.print_illuminant_slice());
        assert_eq!(again.params.camera.locked_autoexposure_ev, Some(-0.4));
        assert_eq!(again.params.film_render.grain.frame_seed, 724);
        let store = cache.lock();
        assert_eq!(
            store
                .entries
                .iter()
                .filter(|e| e.value.is::<SpectraLut>())
                .count(),
            1
        );
        assert_eq!(
            store
                .entries
                .iter()
                .filter(|e| e.value.is::<Profile>())
                .count(),
            2
        );
        assert_eq!(
            store
                .entries
                .iter()
                .filter(|e| e.value.is::<NeutralFilters>())
                .count(),
            1
        );
        assert_eq!(
            store
                .entries
                .iter()
                .filter(|e| e.value.is::<TcLut>())
                .count(),
            2
        );
    }

    #[test]
    fn changed_resources_and_bad_reads_never_reuse_previous_entry() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let path = NeutralFilters::path(dir);
        std::fs::create_dir(dir.join("filters")).unwrap();
        let cache = CalibrationCache::new(4096);
        let request = cache.request();
        let filters = || request.neutral_filters(dir).lookup("p", "i", "f");
        std::fs::write(&path, "bad json").unwrap();
        assert_eq!(filters(), None);
        assert!(cache.lock().entries.is_empty());
        std::fs::write(&path, r#"{"p":{"i":{"f":[1,2,3]}}}"#).unwrap();
        assert_eq!(filters(), Some([1., 2., 3.]));
        let updated = dir.join("new");
        std::fs::write(&updated, r#"{"p":{"i":{"f":[4,5,6]}}}"#).unwrap();
        std::fs::rename(updated, path).unwrap();
        assert_eq!(filters(), Some([4., 5., 6.]));
    }

    #[test]
    fn bounded_lru_evicts_cold_entries_and_bypasses_oversized_loads() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let cache = CalibrationCache::new(25_000);
        let request = cache.request();
        let fetch = |key, size| {
            request
                .cached(
                    file.path(),
                    || vec![key],
                    || Ok::<_, ()>(vec![0u8; size]),
                    vec_bytes,
                )
                .unwrap()
        };
        let a = fetch(1, 10_000);
        let b = fetch(2, 10_000);
        assert!(Arc::ptr_eq(&a, &fetch(1, 10_000)));
        fetch(3, 10_000);
        fetch(4, 30_000);
        assert!(Arc::ptr_eq(&a, &fetch(1, 10_000)));
        assert!(!Arc::ptr_eq(&b, &fetch(2, 10_000)));
        assert!(cache.lock().bytes <= 25_000);
        cache.clear();
        assert_eq!(cache.lock().bytes, 0);
    }

    #[test]
    fn purge_cancels_inflight_publication_and_later_work_under_same_token() {
        let cache = CalibrationCache::new(4096);
        let file = tempfile::NamedTempFile::new().unwrap();
        let barrier = Barrier::new(2);
        let old = cache.request();
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                old.cached(
                    file.path(),
                    Vec::new,
                    || {
                        barrier.wait();
                        barrier.wait();
                        Ok::<_, ()>(7usize)
                    },
                    |_| 0,
                )
                .unwrap()
            });
            barrier.wait();
            cache.clear();
            barrier.wait();
            assert_eq!(*worker.join().unwrap(), 7);
        });
        old.cached(file.path(), Vec::new, || Ok::<_, ()>(1usize), |_| 0)
            .unwrap();
        assert!(cache.lock().entries.is_empty());
        cache
            .request()
            .cached(file.path(), Vec::new, || Ok::<_, ()>(2usize), |_| 0)
            .unwrap();
        assert_eq!(cache.lock().entries.len(), 1);
    }
}
