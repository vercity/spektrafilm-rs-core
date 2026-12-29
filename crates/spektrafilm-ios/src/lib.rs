//! C ABI for SpektraRaw.h and SpektraFileExport.h.
#[cfg(test)]
mod cache_tests;
#[cfg(test)]
mod export_tests;
mod metal;
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod trial_storage;

use anyhow::{Context, Result, ensure};
use spektrafilm_math::{image::ImageBuf, preview::Compute};
use spektrafilm_mobile::{
    self as mobile, RenderFailure, RenderRequest, SpektraRawOptions, TrialBackend,
    memory::{self, SpektraMemoryPlan, SpektraMemoryRequest},
};
use std::{
    ffi::{CStr, c_char},
    panic::catch_unwind,
    path::Path,
    ptr,
};

// Keep the trial allocator guard on the calling thread for the whole render.
struct IosTrial {
    session: metal::Trial,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    storage: Option<trial_storage::Scope>,
}

impl TrialBackend for IosTrial {
    fn enable_trial_storage(&mut self) {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            self.storage = Some(trial_storage::Scope::enter());
        }
    }

    fn attempt(
        &self,
        render: &mut dyn FnMut(&dyn Compute) -> Result<ImageBuf>,
    ) -> Option<ImageBuf> {
        self.session.attempt(render)
    }
}

/// Query the same calibration selected during native RAW development, without decoding pixels.
///
/// # Safety
/// `path` must point to a readable, NUL-terminated UTF-8 path for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spektra_has_lens_calibration(path: *const c_char) -> i32 {
    if path.is_null() {
        return -1;
    }
    match catch_unwind(|| {
        // SAFETY: The caller provides a live, NUL-terminated path.
        let path = unsafe { CStr::from_ptr(path) }.to_str()?;
        mobile::has_lens_calibration(Path::new(path))
    }) {
        Ok(Ok(matched)) => i32::from(matched),
        _ => -1,
    }
}

/// Render a capture using the same calibrated film, print, and scan stages as desktop.
///
/// # Safety
/// Each string must point to a NUL-terminated byte string readable until this
/// function returns. `error_out`, if non-null, must be writable for
/// `error_capacity` bytes. A non-null `metered_ev_out` must point to one writable f64.
/// The buffers must not alias any input. No pointers are retained.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spektra_render_film_file(
    input_path: *const c_char,
    output_path: *const c_char,
    data_dir: *const c_char,
    film: *const c_char,
    print_stock: *const c_char,
    runtime_json: *const c_char,
    options: SpektraRawOptions,
    locked_ev: f64,
    metered_ev_out: *mut f64,
    error_out: *mut c_char,
    error_capacity: usize,
) -> i32 {
    // SAFETY: forwarded from the documented file entry point.
    unsafe {
        render_ffi(
            input_path,
            output_path,
            data_dir,
            film,
            print_stock,
            runtime_json,
            options,
            locked_ev,
            metered_ev_out,
            None,
            error_out,
            error_capacity,
            false,
        )
    }
}

/// Interactive darkroom only. A small file export still uses the CPU entry point.
///
/// # Safety
/// Same pointer lifetimes and buffer requirements as spektra_render_film_file.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spektra_render_trial_file(
    input_path: *const c_char,
    output_path: *const c_char,
    data_dir: *const c_char,
    film: *const c_char,
    print_stock: *const c_char,
    runtime_json: *const c_char,
    options: SpektraRawOptions,
    locked_ev: f64,
    metered_ev_out: *mut f64,
    error_out: *mut c_char,
    error_capacity: usize,
) -> i32 {
    // SAFETY: forwarded from the documented file entry point.
    unsafe {
        render_ffi(
            input_path,
            output_path,
            data_dir,
            film,
            print_stock,
            runtime_json,
            options,
            locked_ev,
            metered_ev_out,
            None,
            error_out,
            error_capacity,
            true,
        )
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct SpektraExportOptions {
    space: *const c_char,
    depth: u8,
    encoded: u8,
    dimensions: *mut u32,
}

/// # Safety
/// Same string and error-buffer requirements as spektra_render_film_file.
/// The sink space must also be a live C string. Optional dimensions points to
/// two writable u32 values disjoint from the input strings and error buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spektra_render_export_file(
    input_path: *const c_char,
    output_path: *const c_char,
    data_dir: *const c_char,
    film: *const c_char,
    print_stock: *const c_char,
    runtime_json: *const c_char,
    mut options: SpektraRawOptions,
    locked_ev: f64,
    sink: SpektraExportOptions,
    error_out: *mut c_char,
    error_capacity: usize,
) -> i32 {
    options.linear_output = 1;
    // SAFETY: all pointers live for this synchronous call only.
    unsafe {
        render_ffi(
            input_path,
            output_path,
            data_dir,
            film,
            print_stock,
            runtime_json,
            options,
            locked_ev,
            ptr::null_mut(),
            Some(sink),
            error_out,
            error_capacity,
            false,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn render_ffi(
    input_path: *const c_char,
    output_path: *const c_char,
    data_dir: *const c_char,
    film: *const c_char,
    print_stock: *const c_char,
    runtime_json: *const c_char,
    options: SpektraRawOptions,
    locked_ev: f64,
    metered_ev_out: *mut f64,
    sink: Option<SpektraExportOptions>,
    error_out: *mut c_char,
    error_capacity: usize,
    trial: bool,
) -> i32 {
    let rendered = catch_unwind(|| -> Result<_, RenderFailure> {
        let inputs = [
            input_path,
            output_path,
            data_dir,
            film,
            print_stock,
            runtime_json,
        ];
        if inputs.iter().any(|value| value.is_null()) {
            return Err(anyhow::anyhow!("missing photo path or stock").into());
        }
        if !locked_ev.is_nan() && (!locked_ev.is_finite() || !locked_ev.exp2().is_finite()) {
            return Err(anyhow::anyhow!("invalid saved exposure reading").into());
        }
        // SAFETY: The caller provides live, readable NUL-terminated strings.
        let [input, output, data_dir, film, print_stock, json] = inputs.map(|value| unsafe {
            CStr::from_ptr(value)
                .to_str()
                .context("invalid UTF-8 in photo path or stock")
        });
        let print_stock = print_stock?;
        let encoding = if let Some(spec) = sink {
            if spec.space.is_null() || spec.encoded > 1 {
                return Err(anyhow::anyhow!("invalid output encoding").into());
            }
            // SAFETY: checked above and guaranteed by the caller.
            let space = unsafe { CStr::from_ptr(spec.space) }
                .to_str()
                .context("invalid output space")?;
            Some((spec.depth, space, spec.encoded != 0))
        } else {
            None
        };
        let mut backend = trial.then(|| IosTrial {
            session: metal::Trial::new(),
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            storage: None,
        });
        mobile::render_photo(
            RenderRequest {
                input: Path::new(input?),
                output: Path::new(output?),
                data_dir: Path::new(data_dir?),
                film: film?,
                print_stock: (!print_stock.is_empty()).then_some(print_stock),
                json: json?,
                options,
                locked_ev: (!locked_ev.is_nan()).then_some(locked_ev),
                encoding,
                trial,
                scratch_dir: None,
                available_memory_bytes: None,
            },
            backend.as_mut().map(|b| b as &mut dyn TrialBackend),
        )
    });

    let (status, message) = match rendered {
        Ok(Ok((reading, dimensions))) => {
            if let Some(dest) = sink.filter(|s| !s.dimensions.is_null()) {
                // SAFETY: the caller provided two non-overlapping output words.
                unsafe { ptr::copy_nonoverlapping(dimensions.as_ptr(), dest.dimensions, 2) };
            }
            if !metered_ev_out.is_null() {
                // SAFETY: the caller supplied a writable f64 for this synchronous call.
                unsafe { metered_ev_out.write(reading.unwrap_or(f64::NAN)) };
            }
            (0, String::new())
        }
        Ok(Err(error)) => error.status_message(),
        Err(_) => (1, "photo rendering panicked".to_owned()),
    };

    if !error_out.is_null() && error_capacity > 0 {
        let mut length = message.len().min(error_capacity - 1);
        while !message.is_char_boundary(length) {
            length -= 1;
        }
        // SAFETY: The caller provides the writable extent; the source belongs to
        // this function and cannot alias it. The terminator is within the extent.
        unsafe {
            ptr::copy_nonoverlapping(message.as_ptr(), error_out.cast(), length);
            error_out.add(length).write(0);
        }
    }
    status
}

#[unsafe(no_mangle)]
pub extern "C" fn spektra_release_calibration_cache() {
    metal::release();
    mobile::release_caches();
}

#[unsafe(no_mangle)]
pub extern "C" fn spektra_trial_density_bytes() -> u64 {
    mobile::trial_density_bytes()
}

#[unsafe(no_mangle)]
pub extern "C" fn spektra_trial_density_hits() -> u64 {
    mobile::trial_density_hits()
}

/// # Safety
/// Input strings must be valid NUL-terminated UTF-8 for the duration of the call.
/// When non-null, error_out must point to capacity bytes of writable memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spektra_write_photo_file(
    input: *const c_char,
    output: *const c_char,
    depth: u8,
    space: *const c_char,
    encoded: u8,
    error_out: *mut c_char,
    capacity: usize,
) -> i32 {
    let result = catch_unwind(|| -> Result<()> {
        ensure!(
            !input.is_null() && !output.is_null() && !space.is_null(),
            "missing export argument"
        );
        let [input, output, space] =
            [input, output, space].map(|v| unsafe { CStr::from_ptr(v) }.to_str());
        mobile::write_photo_file(
            Path::new(input?),
            Path::new(output?),
            depth,
            space?,
            encoded != 0,
        )
    });
    let error = match result {
        Ok(Ok(())) => return 0,
        Ok(Err(error)) => format!("{error:#}"),
        Err(_) => "export encoder panicked".into(),
    };
    if !error_out.is_null() && capacity > 0 {
        let mut length = error.len().min(capacity - 1);
        while !error.is_char_boundary(length) {
            length -= 1;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(error.as_ptr(), error_out.cast::<u8>(), length);
            *error_out.add(length) = 0;
        }
    }
    1
}

/// # Safety
/// A non-null out must have space for four u64 counters. Call on the same
/// thread as the synchronous bridge. Neither override exists in shipping iOS.
#[cfg(all(feature = "stage2a-audit", not(target_os = "ios")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spektra_audit_lut(mode: i32, out: *mut u64) {
    let counts = mobile::audit_lut(mode);
    if !out.is_null() {
        unsafe {
            std::ptr::copy_nonoverlapping(counts.as_ptr(), out, 4);
        }
    }
}

/// # Safety
/// Strings must be live NUL-terminated UTF-8 and out a disjoint writable
/// SpektraMemoryPlan. No pointers or image data are retained.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spektra_plan_memory(
    request: SpektraMemoryRequest,
    film: *const c_char,
    print: *const c_char,
    json: *const c_char,
    out: *mut SpektraMemoryPlan,
) -> i32 {
    unsafe { plan_from_c(request, film, print, json, out, false) }
}

/// # Safety
/// As for spektra_plan_memory. Use only for TIFF file exports.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spektra_plan_tiff_memory(
    request: SpektraMemoryRequest,
    film: *const c_char,
    print: *const c_char,
    json: *const c_char,
    out: *mut SpektraMemoryPlan,
) -> i32 {
    unsafe { plan_from_c(request, film, print, json, out, true) }
}

unsafe fn plan_from_c(
    request: SpektraMemoryRequest,
    film: *const c_char,
    print: *const c_char,
    json: *const c_char,
    out: *mut SpektraMemoryPlan,
    tiff: bool,
) -> i32 {
    if out.is_null() || [film, print, json].iter().any(|p| p.is_null()) {
        return 1;
    }
    let parsed = catch_unwind(|| -> Result<_> {
        let [film, print, json] =
            [film, print, json].map(|p| unsafe { CStr::from_ptr(p) }.to_str());
        if tiff {
            memory::plan_for_format(request, film?, print?, json?, true)
        } else {
            memory::plan(request, film?, print?, json?)
        }
    });
    if let Ok(Ok(p)) = parsed {
        unsafe { out.write(p) }
        0
    } else {
        1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn spektra_memory_fits(required: u64, available: u64) -> bool {
    memory::fits(required, available)
}

#[cfg(all(test, target_pointer_width = "64"))]
#[test]
fn bridge_layout_matches_spektra_headers() {
    use std::mem::{align_of, offset_of, size_of};
    assert_eq!(
        (
            size_of::<SpektraRawOptions>(),
            align_of::<SpektraRawOptions>()
        ),
        (56, 8)
    );
    assert_eq!(offset_of!(SpektraRawOptions, video_aspect), 16);
    assert_eq!(offset_of!(SpektraRawOptions, strength), 32);
    assert_eq!(offset_of!(SpektraRawOptions, grain_seed), 48);
    assert_eq!(size_of::<SpektraMemoryRequest>(), 44);
    assert_eq!(offset_of!(SpektraMemoryRequest, strength), 32);
    assert_eq!(size_of::<SpektraMemoryPlan>(), 56);
    assert_eq!(offset_of!(SpektraMemoryPlan, flags), 48);
    assert_eq!(size_of::<metal::TrialStats>(), 64);
    assert_eq!(size_of::<SpektraExportOptions>(), 24);
    assert_eq!(offset_of!(SpektraExportOptions, dimensions), 16);
}
