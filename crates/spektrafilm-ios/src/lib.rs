mod cache;
mod coast_look;
mod density;
mod file_export;
mod film_edge;
mod gpu_policy;
mod lab_scan;
mod lut_policy;
mod memory;
mod metal;
mod photo_meter;
mod process;
mod strips;
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod trial_storage;

use std::{
    ffi::{CStr, c_char},
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    panic::catch_unwind,
    path::Path,
    ptr,
};

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use spektrafilm_core::{
    params::RuntimeParams,
    pipeline::{Pipeline, RenderTap},
    profile::reorder_channel_density,
};
use spektrafilm_gpu::cpu_backend::CpuBackend;
use spektrafilm_io::{
    raster::{
        ColorTransform, RasterColor, RasterWriteOptions, read_raster, read_source_metadata,
        write_raster,
    },
    raw,
};
use spektrafilm_math::{
    image::ImageBuf,
    precision::{from_f32, to_f32},
    resize::{Interpolation, resize, scaled_dimensions},
};

const NATIVE_RAW: u32 = 0;
const TAGGED_RASTER: u32 = 1;
const LINEAR_SRGB_RGBA: u32 = 2;
const PLATFORM_RAW_LINEAR: u32 = 3;
const MAX_LONG_EDGE: u32 = 16_384;
const MAX_PIXELS: u64 = 50_000_000;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct SpektraRawOptions {
    input_format: u32,
    max_long_edge: u32,
    linear_output: u32,
    video_aspect: f64,
    preview_aspect: f64,
    strength: f32,
    grain: f32,
    halation: f32,
    native_raw_baseline_ev: f32,
    grain_seed: u32,
}

enum RenderFailure {
    Decode(anyhow::Error),
    #[cfg(target_os = "ios")]
    MemoryLimit(u32, u32, memory::SpektraMemoryPlan, u64),
    Other(anyhow::Error),
}

impl From<anyhow::Error> for RenderFailure {
    fn from(error: anyhow::Error) -> Self {
        Self::Other(error)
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
        raw::has_lens_calibration(Path::new(path))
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
    let rendered = catch_unwind(|| {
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
        render_photo(
            Path::new(input?),
            Path::new(output?),
            Path::new(data_dir?),
            film?,
            (!print_stock.is_empty()).then_some(print_stock),
            json?,
            options,
            (!locked_ev.is_nan()).then_some(locked_ev),
            encoding,
            trial,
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
        Ok(Err(RenderFailure::Decode(error))) => (2, format!("{error:#}")),
        #[cfg(target_os = "ios")]
        Ok(Err(RenderFailure::MemoryLimit(w, h, plan, available))) => {
            // Only dimensions and allocation counters, never paths or recipe text.
            (
                3,
                format!(
                    "{w} × {h}|{available}|{}|{}|{}",
                    plan.remaining, plan.flags, plan.fft
                ),
            )
        }
        Ok(Err(RenderFailure::Other(error))) => (1, format!("{error:#}")),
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

fn render_photo(
    input: &Path,
    output: &Path,
    data_dir: &Path,
    film: &str,
    print_stock: Option<&str>,
    json: &str,
    options: SpektraRawOptions,
    locked_ev: Option<f64>,
    encoding: Option<(u8, &str, bool)>,
    trial: bool,
) -> Result<(Option<f64>, [u32; 2]), RenderFailure> {
    let epoch = trial.then(density::epoch);
    let session = trial.then(metal::Trial::new);
    let calibration = cache::request();
    validate_options(output, film, print_stock, options)?;
    let DevelopmentRecipe {
        mut params,
        process,
        raw: decode_options,
        film_channels,
        print_channels,
    } = runtime_params(json, film, print_stock.unwrap_or(""))?;
    // Include the trial input and calibration scratch. Otherwise Darwin can
    // retain the input RGB and 81-band workspace even after calibration.clear().
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    let _proof_pages = (trial
        && matches!(options.max_long_edge, 448 | 2048)
        && params.film_render.grain.grain_version == 2
        && params.settings.use_scanner_lut)
        .then(trial_storage::Scope::enter);
    if process.active() && matches!(film, "original" | coast_look::ID | coast_look::LEGACY_ID) {
        return Err(anyhow::anyhow!("film processes require a native film profile").into());
    }
    let (image, input_color) = match options.input_format {
        NATIVE_RAW => {
            let image = catch_unwind(|| raw::decode_with_options(input, decode_options))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("RAW decoder panicked")))
                .map_err(RenderFailure::Decode)?;
            (image, raw::INPUT_COLOR_SPACE)
        }
        TAGGED_RASTER => {
            let decoded = read_raster(input).map_err(RenderFailure::Decode)?;
            // Give unrecognized camera/display ICC profiles back to ColorSync in the host.
            let color = decoded
                .color
                .context("unrecognized file color space")
                .map_err(RenderFailure::Decode)?;
            let linear =
                RasterColor::new(color.color_space, false).context("unknown raster primaries")?;
            let mut image = decoded.image;
            if color != linear {
                ColorTransform::new(color, linear).apply_image(&mut image);
            }
            (image, linear.color_space)
        }
        PLATFORM_RAW_LINEAR => {
            let mut image = read_linear_srgb(input)?;
            if matches!(
                decode_options.white_balance,
                raw::WhiteBalance::Custom { .. } | raw::WhiteBalance::Tungsten
            ) {
                // CIRAW neutralized the sensor at D65; use precisely the shared decoder's adaptation and tint in ACES.
                ColorTransform::new(
                    RasterColor::new("sRGB", false).unwrap(),
                    RasterColor::new(raw::INPUT_COLOR_SPACE, false).unwrap(),
                )
                .apply_image(&mut image);
                raw::adapt_daylight_aces(&mut image, decode_options.white_balance)?;
                (image, raw::INPUT_COLOR_SPACE)
            } else {
                (image, "sRGB")
            }
        }
        LINEAR_SRGB_RGBA => (read_linear_srgb(input)?, "sRGB"),
        _ => unreachable!("validated input format"),
    };
    let mut image = frame(image, options)?;
    if options.input_format == NATIVE_RAW && options.native_raw_baseline_ev != 0.0 {
        let gain = options.native_raw_baseline_ev.exp2();
        image.data.par_iter_mut().for_each(|v| *v *= from_f32(gain));
    }
    if image.width.max(image.height) > MAX_LONG_EDGE || image.pixel_count() as u64 > MAX_PIXELS {
        return Err(
            anyhow::anyhow!("framed image exceeds the supported 50-megapixel image size").into(),
        );
    }
    let input_rgb = RasterColor::new(input_color, false).expect("known decoder primaries");
    let output_rgb = RasterColor::new("sRGB", options.linear_output == 0).expect("sRGB");
    params.io.input_color_space = input_color.into();
    params.io.input_cctf_decoding = false;
    params.io.scan_film |= print_stock.is_none();
    if process.lab_scan {
        params.io.output_color_space = "sRGB".into();
        params.io.output_gamut_compress.algorithm = "off".into();
        // Sharpening transmissions before the logarithm makes bright fringes.
        params.scanner.unsharp_mask = [0.0; 2];
    }
    // Simulation and strength mixing stay linear. The final writer owns transfer encoding.
    params.io.output_cctf_encoding = false;
    let working_rgb = RasterColor::new(&params.io.output_color_space, false)
        .context("unknown simulation output color space")?;
    let grain = &mut params.film_render.grain;
    grain.frame_seed = options.grain_seed;
    grain.active &= options.grain > 0.0;
    grain.agx_particle_area_um2 *= f64::from(options.grain).powi(2);
    let halation = &mut params.film_render.halation;
    halation.active &= options.halation > 0.0;
    halation.scatter_amount *= f64::from(options.halation);
    halation.halation_amount *= f64::from(options.halation);
    let mut reading = None;
    let mut density = None;
    let (mut result, source_rgb) = if film == "original" {
        (image, input_rgb)
    } else if matches!(film, coast_look::ID | coast_look::LEGACY_ID) {
        if print_stock != Some(coast_look::OUTPUT) {
            return Err(anyhow::anyhow!("invalid coastal look output").into());
        }
        params.camera.locked_autoexposure_ev = locked_ev;
        reading = photo_meter::resolve(&image, &params);
        let gain =
            (reading.unwrap_or(0.0) + f64::from(params.camera.exposure_compensation_ev)).exp2();
        if !gain.is_finite() || gain > f64::from(f32::MAX) {
            return Err(anyhow::anyhow!("invalid look exposure").into());
        }
        let linear_srgb = RasterColor::new("sRGB", false).unwrap();
        if input_rgb != linear_srgb {
            ColorTransform::new(input_rgb, linear_srgb).apply_image(&mut image);
        }
        coast_look::apply(
            &mut image,
            gain as f32,
            options.strength,
            film == coast_look::LEGACY_ID,
        );
        (image, linear_srgb)
    } else {
        memory::working_size(image.width, image.height, &params)?;
        // Meter the exact framed input used by the pipeline, once. Reuse this value for
        // both the clean and textured passes without changing manual EV or print calibration.
        params.camera.locked_autoexposure_ev = locked_ev;
        reading = photo_meter::resolve(&image, &params);
        if reading.is_some_and(|ev| !ev.is_finite() || !ev.exp2().is_finite()) {
            return Err(anyhow::anyhow!("non-finite simulated exposure reading").into());
        }
        params.camera.locked_autoexposure_ev = reading;
        // Do not publish a plane if the developer data set changes
        // between loading the stock/spectral source and constructing the key.
        let trial_plane = memory::trial_density_bytes(
            &params,
            if trial { options.max_long_edge } else { 0 },
            image.width,
            image.height,
            process.latitude,
        );
        let before = epoch.filter(|_| trial_plane > 0).and_then(|_| {
            spektrafilm_core::calibration::EmulsionRevision::read(data_dir, film, &params)
        });
        let mut film_profile = calibration
            .load_profile_by_name(data_dir, film)
            .with_context(|| format!("loading film profile {film}"))?;
        let mut print_profile = match print_stock.filter(|_| !params.io.scan_film) {
            Some(stock) => calibration
                .load_profile_by_name(data_dir, stock)
                .with_context(|| format!("loading print profile {stock}"))?,
            None => film_profile.clone(),
        };
        reorder_channel_density(&mut film_profile, film_channels).map_err(anyhow::Error::from)?;
        if !params.io.scan_film {
            reorder_channel_density(&mut print_profile, print_channels)
                .map_err(anyhow::Error::from)?;
        }
        process.prepare(&mut film_profile, &mut params)?;
        let pipeline = calibration
            .new_with_spectral(film_profile, print_profile, params, data_dir)
            .map_err(anyhow::Error::msg)?;
        let headroom = memory::validate(
            &image,
            &pipeline,
            options.strength,
            process.lab_scan,
            trial_plane,
        )?;
        let rows = strips::row_count(
            trial && headroom,
            options.max_long_edge,
            image.width.max(image.height),
            &pipeline.params,
        );
        let reference = (pipeline.params.film_render.grain.grain_version == 2)
            .then(|| pipeline.color_reference());
        density = epoch
            .filter(|_| headroom && trial_plane > 0 && before.is_some())
            .and_then(|epoch| {
                density::Request::new(
                    epoch,
                    &image,
                    &pipeline,
                    &process,
                    data_dir,
                    film,
                    film_channels,
                    json,
                    options,
                    reference.as_ref()?.filming_exposure_correction,
                    locked_ev,
                )
            })
            .filter(|req| req.same_resources(before.as_ref()));
        let render_v2 = |source,
                         gpu: Option<&dyn spektrafilm_math::preview::Compute>,
                         request: Option<&mut density::Request>| {
            strips::render(
                &pipeline,
                source,
                input_rgb,
                working_rgb,
                options.strength,
                &process,
                gpu,
                rows,
                reference.as_ref().expect("v2 reference"),
                request,
            )
        };
        // Keep the pristine input through the last command. A failed pass or
        // concurrent eviction discards the entire candidate, including strength timing.
        let candidate = session
            .filter(|_| headroom)
            .filter(|_| {
                gpu_policy::eligible(
                    &pipeline.params,
                    options,
                    image.width.max(image.height),
                    film,
                    print_stock,
                    json,
                )
            })
            .filter(|_| pipeline.supports_trial_grain(&image))
            .and_then(|session| {
                session.attempt(|gpu| render_v2(image.clone(), Some(gpu), density.as_mut()))
            });
        let mut rendered = if let Some(result) = candidate {
            result
        } else if pipeline.params.film_render.grain.grain_version == 2 {
            if let Some(req) = &mut density {
                req.finish(false); // discard any failed Metal attempt
            }
            render_v2(image, None, density.as_mut())?
        } else {
            render_legacy(
                &pipeline,
                image,
                input_rgb,
                working_rgb,
                options.strength,
                &process,
            )?
        };
        if let Some(label) = &process.edge {
            film_edge::apply(&mut rendered, &pipeline, label, process.lab_scan);
        }
        #[cfg(all(feature = "stage2a-audit", not(target_os = "ios")))]
        lut_policy::record(pipeline.spectral_lut_usage());
        (rendered, working_rgb)
    };
    if source_rgb != output_rgb {
        ColorTransform::new(source_rgb, output_rgb).apply_image(&mut result);
    }
    let dimensions = [result.width, result.height];
    if options.linear_output == 1 {
        if let Some((depth, space, encoded)) = encoding {
            file_export::encode_image(result, output, depth, space, encoded)?;
        } else {
            write_linear_srgb(output, &result)?;
        }
    } else {
        let metadata = (options.input_format == NATIVE_RAW).then(|| read_source_metadata(input));
        write_raster(
            output,
            &result,
            &RasterWriteOptions {
                bit_depth: Some(8),
                color_space: Some("sRGB"),
                cctf_encoding: true,
                source_metadata: metadata.as_ref(),
            },
        )?;
    }
    // Dropping a request on a failed write cannot publish its pending plane.
    if let Some(req) = &mut density {
        req.finish(true);
    }
    Ok((reading, dimensions))
}

struct DevelopmentRecipe {
    params: RuntimeParams,
    process: process::Process,
    raw: raw::DevelopOptions,
    film_channels: [usize; 3],
    print_channels: [usize; 3],
}

/// Deep overlay keeps the pinned engine defaults, including untouched members of nested groups.
fn runtime_params(json: &str, film: &str, print: &str) -> Result<DevelopmentRecipe> {
    use serde_json::Value;
    fn merge(target: &mut Value, patch: Value) -> Result<()> {
        if let (Some(defaults), Value::Object(fields)) = (target.as_object_mut(), &patch) {
            for (key, value) in fields {
                merge(defaults.entry(key).or_insert(Value::Null), value.clone())?;
            }
        } else {
            *target = patch;
        }
        Ok(())
    }
    let mut patch: Value = serde_json::from_str(json).context("reading development recipe")?;
    let request = patch.clone();
    ensure!(
        patch.pointer("/film_render/grain/grain_version").is_none(),
        "grain version belongs in gilt"
    );
    let object = patch
        .as_object_mut()
        .context("expected development recipe object")?;
    let grain_version = object
        .get_mut("gilt")
        .and_then(Value::as_object_mut)
        .and_then(|g| g.remove("grain_version"))
        .map(|n| {
            n.as_u64()
                .filter(|v| matches!(*v, 1 | 2))
                .context("unsupported grain version")
        })
        .transpose()?
        .unwrap_or(1) as u32;
    let mut order = |name: &str| -> Result<[usize; 3]> {
        let Some(value) = object.remove(name) else {
            return Ok([0, 1, 2]);
        };
        let channels: [f64; 3] =
            serde_json::from_value(value).with_context(|| format!("invalid {name}"))?;
        ensure!(
            channels
                .iter()
                .all(|n| n.fract() == 0.0 && (0.0..=2.0).contains(n)),
            "invalid {name} indices"
        );
        Ok(channels.map(|n| n as usize))
    };
    let film_channels = order("film_channels")?;
    let print_channels = order("print_channels")?;
    let process = object
        .remove("gilt")
        .map(process::Process::parse)
        .transpose()?
        .unwrap_or_default();
    let raw = object.remove("raw").unwrap_or(Value::Null);
    let white_balance = match raw
        .get("white_balance")
        .map(|v| v.as_str().context("invalid RAW WB"))
        .transpose()?
        .unwrap_or("as_shot")
    {
        "as_shot" => raw::WhiteBalance::AsShot,
        "daylight" => raw::WhiteBalance::Daylight,
        "tungsten" => raw::WhiteBalance::Tungsten,
        "custom" => raw::WhiteBalance::Custom {
            kelvin: raw
                .get("kelvin")
                .map(|v| v.as_f64().context("invalid RAW Kelvin"))
                .transpose()?
                .unwrap_or(5500.0),
            tint: raw
                .get("tint")
                .map(|v| v.as_f64().context("invalid RAW tint"))
                .transpose()?
                .unwrap_or(1.0),
        },
        name => anyhow::bail!("unknown RAW white balance {name}"),
    };
    let lens_correction = raw
        .get("lens_correction")
        .map(|v| v.as_bool().context("invalid RAW lens correction"))
        .transpose()?
        .unwrap_or(false);
    fn verify_keys(requested: &Value, decoded: &Value) -> Result<()> {
        if let Some(fields) = requested.as_object() {
            for (key, value) in fields {
                let present = decoded
                    .get(key)
                    .with_context(|| format!("unknown development parameter {key}"))?;
                verify_keys(value, present)?;
            }
        }
        Ok(())
    }
    let mut defaults = serde_json::to_value(RuntimeParams::default())?;
    merge(&mut defaults, patch.clone())?;
    let mut params: RuntimeParams = serde_json::from_value(defaults)?;
    // Optional grain/halation/coupler values are omitted from serialized defaults.
    // Validate against the decoded override, where those fields are populated.
    verify_keys(&patch, &serde_json::to_value(&params)?)?;
    params.film_render.grain.grain_version = grain_version;
    lut_policy::configure(&mut params, film, print, request);
    Ok(DevelopmentRecipe {
        params,
        process,
        raw: raw::DevelopOptions {
            white_balance,
            lens_correction,
        },
        film_channels,
        print_channels,
    })
}

fn render_legacy(
    pipeline: &Pipeline,
    mut image: ImageBuf,
    input_rgb: RasterColor,
    working_rgb: RasterColor,
    strength: f32,
    process: &process::Process,
) -> Result<ImageBuf> {
    if strength == 1.0 {
        process.shape_exposure(pipeline, &mut image);
        let mut rendered = pipeline.process(image, &CpuBackend);
        if process.lab_scan {
            lab_scan::apply(pipeline, &mut rendered, None)?;
        }
        return Ok(rendered);
    }
    let mut original = if pipeline.params.io.crop || pipeline.params.io.upscale_factor != 1.0 {
        let mut geometry = pipeline.clone();
        geometry.params.camera.auto_exposure = false;
        geometry
            .process_with_taps(
                image.clone(),
                RenderTap::RgbIn,
                RenderTap::RgbPre,
                None,
                &CpuBackend,
            )?
            .image
    } else {
        image.clone()
    };
    if input_rgb != working_rgb {
        ColorTransform::new(input_rgb, working_rgb).apply_image(&mut original);
    }
    let effects = &pipeline.params.film_render;
    let retains_effects = effects.grain.active || effects.halation.active;
    if strength == 0.0 && !retains_effects {
        return Ok(original);
    }
    let weight = from_f32(1.0 - strength);
    process.shape_exposure(pipeline, &mut image);
    let mut clean = if retains_effects {
        let mut clean_params = pipeline.params.clone();
        clean_params.film_render.grain.active = false;
        clean_params.film_render.halation.active = false;
        Some(
            pipeline
                .clone()
                .with_params(clean_params)
                .process(image.clone(), &CpuBackend),
        )
    } else {
        None
    };
    let mut filtered = pipeline.process(image, &CpuBackend);
    if process.lab_scan {
        lab_scan::apply(pipeline, &mut filtered, clean.as_mut())?;
    }
    ensure!(
        filtered.data.len() == original.data.len(),
        "development dimensions differ"
    );
    if let Some(clean) = clean {
        filtered
            .data
            .par_iter_mut()
            .zip(original.data)
            .zip(clean.data)
            .for_each(|((film, source), clean)| {
                *film += (source - clean) * weight;
            });
    } else {
        filtered
            .data
            .par_iter_mut()
            .zip(original.data)
            .for_each(|(film, source)| {
                *film += (source - *film) * weight;
            });
    }
    Ok(filtered)
}

fn write_linear_srgb(path: &Path, image: &ImageBuf) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writer.write_all(&image.width.to_le_bytes())?;
    writer.write_all(&image.height.to_le_bytes())?;
    let mut row_bytes = Vec::with_capacity(image.width as usize * 16);
    for row in image.rows() {
        row_bytes.clear();
        for pixel in row.chunks_exact(3) {
            for sample in pixel {
                let value = to_f32(*sample);
                ensure!(value.is_finite(), "non-finite development output");
                row_bytes.extend_from_slice(&value.to_le_bytes());
            }
            row_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        }
        writer.write_all(&row_bytes)?;
    }
    Ok(writer.flush()?)
}

fn validate_options(
    output: &Path,
    film: &str,
    print_stock: Option<&str>,
    options: SpektraRawOptions,
) -> Result<()> {
    let baseline_gain = options.native_raw_baseline_ev.exp2();
    ensure!(
        baseline_gain.is_finite() && baseline_gain > 0.0,
        "invalid ProRAW baseline exposure"
    );
    ensure!(
        matches!(
            options.input_format,
            NATIVE_RAW | TAGGED_RASTER | LINEAR_SRGB_RGBA | PLATFORM_RAW_LINEAR
        ),
        "unsupported RAW input format"
    );
    ensure!(
        options.max_long_edge <= MAX_LONG_EDGE && options.linear_output <= 1,
        "invalid photo size limit"
    );
    ensure!(
        (matches!(options.input_format, LINEAR_SRGB_RGBA | PLATFORM_RAW_LINEAR)
            && options.video_aspect == 0.0
            && options.preview_aspect == 0.0)
            || [options.video_aspect, options.preview_aspect]
                .iter()
                .all(|aspect| aspect.is_finite() && *aspect > 0.0),
        "invalid viewfinder aspect ratios"
    );
    ensure!(
        [options.strength, options.grain, options.halation]
            .iter()
            .all(|amount| (0.0..=1.0).contains(amount)),
        "film effects must be between 0 and 1"
    );
    ensure!(
        std::iter::once(film)
            .chain(print_stock)
            .all(|stock| !stock.is_empty()
                && stock
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')),
        "invalid stock identifier"
    );
    ensure!(
        options.linear_output == 1
            || output
                .extension()
                .and_then(|value| value.to_str())
                .is_some_and(
                    |value| value.eq_ignore_ascii_case("jpg") || value.eq_ignore_ascii_case("jpeg")
                ),
        "the RAW photo output must be a JPEG"
    );
    Ok(())
}

fn read_linear_srgb(path: &Path) -> Result<ImageBuf> {
    let file =
        File::open(path).with_context(|| format!("opening linear RAW input {}", path.display()))?;
    let file_length = file.metadata()?.len();
    let mut reader = BufReader::new(file);
    let mut width = [0; 4];
    let mut height = [0; 4];
    reader.read_exact(&mut width)?;
    reader.read_exact(&mut height)?;
    let width = u32::from_le_bytes(width);
    let height = u32::from_le_bytes(height);
    ensure!(
        (1..=MAX_LONG_EDGE).contains(&width) && (1..=MAX_LONG_EDGE).contains(&height),
        "invalid linear RAW dimensions"
    );
    let pixel_count = width as usize * height as usize;
    ensure!(
        pixel_count as u64 <= MAX_PIXELS && file_length == 8 + pixel_count as u64 * 16,
        "invalid linear RAW file length"
    );

    let mut image = ImageBuf::new(width, height);
    let mut row_bytes = vec![0; width as usize * 16];
    for row in image.data.chunks_exact_mut(width as usize * 3) {
        reader.read_exact(&mut row_bytes)?;
        for (pixel, rgba) in row.chunks_exact_mut(3).zip(row_bytes.chunks_exact(16)) {
            for (sample, bytes) in pixel.iter_mut().zip(rgba.chunks_exact(4)) {
                let value = f32::from_le_bytes(bytes.try_into().expect("fixed sample width"));
                ensure!(value.is_finite(), "non-finite linear RAW sample");
                *sample = from_f32(value);
            }
        }
    }
    Ok(image)
}

fn frame(mut image: ImageBuf, options: SpektraRawOptions) -> Result<ImageBuf> {
    let (mut left, mut top, mut width, mut height) = (0, 0, image.width, image.height);
    for aspect in [options.video_aspect, options.preview_aspect] {
        if aspect == 0.0 {
            continue;
        }
        let new_width = width.min((f64::from(height) * aspect).floor() as u32);
        let new_height = height.min((f64::from(width) / aspect).floor() as u32);
        ensure!(
            new_width > 0 && new_height > 0,
            "RAW viewfinder crop is empty"
        );
        left += (width - new_width) / 2;
        top += (height - new_height) / 2;
        width = new_width;
        height = new_height;
    }
    if (width, height) != (image.width, image.height) {
        let cutoff = left as usize * 3;
        let end = cutoff + width as usize * 3;
        let pixels = image
            .rows()
            .skip(top as usize)
            .take(height as usize)
            .flat_map(|row| row[cutoff..end].iter().copied())
            .collect();
        image = ImageBuf::from_data(width, height, pixels);
    }
    let long_edge = width.max(height);
    if options.max_long_edge != 0 && long_edge > options.max_long_edge {
        let scale = f64::from(options.max_long_edge) / f64::from(long_edge);
        image = resize(
            &image,
            scaled_dimensions(width, height, scale),
            Interpolation::Bilinear,
        );
    }
    Ok(image)
}
