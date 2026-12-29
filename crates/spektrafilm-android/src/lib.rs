//! File-based JNI bridge for com.gilt.engine.SpektraNative.
//! No pixel buffer, Java reference or thread-local Env survives a call.
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use jni::{
    Env, EnvUnowned,
    errors::ThrowRuntimeExAndDefault,
    objects::{JByteArray, JClass, JString},
    sys::{jboolean, jdouble, jfloat, jint, jlong},
};
use serde_json::{Value, json};
use spektrafilm_mobile::{
    self as mobile, RenderFailure, RenderRequest, SpektraRawOptions,
    memory::{self, SpektraMemoryPlan, SpektraMemoryRequest},
};

fn failure(error: RenderFailure) -> Value {
    let limit = match &error {
        RenderFailure::MemoryLimit(w, h, plan, available) => Some((*w, *h, *plan, *available)),
        _ => None,
    };
    let (status, message) = error.status_message();
    let mut value = json!({
        "status": status, "error": message, "meteredEv": null, "width": null, "height": null,
    });
    if let Some((w, h, plan, available)) = limit {
        value["width"] = w.into();
        value["height"] = h.into();
        value["availableMemoryBytes"] = available.into();
        value["remaining"] = plan.remaining.into();
        value["flags"] = plan.flags.into();
        value["fft"] = plan.fft.into();
    }
    value
}

// Engine failures (including panics) are JSON. JNI failures creating the
// response are resolved by jni-rs as Java exceptions, never an FFI unwind.
fn json_call<'a>(
    mut caller: EnvUnowned<'a>,
    call: impl FnOnce(&Env<'a>) -> Result<Value>,
) -> JString<'a> {
    caller
        .with_env(|env| {
            let response = match catch_unwind(AssertUnwindSafe(|| call(env))) {
                Ok(Ok(value)) => value,
                Ok(Err(error)) => failure(error.into()),
                Err(_) => failure(anyhow::anyhow!("native operation panicked").into()),
            };
            env.new_string(response.to_string())
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

fn unsigned(value: jint) -> Result<u32> {
    value.try_into().context("expected a non-negative integer")
}

fn depth(bits: jint) -> Result<u8> {
    ensure!(matches!(bits, 8 | 16 | 32), "invalid output depth");
    Ok(bits as u8)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_gilt_engine_SpektraNative_nativeCompileGlpLut<'a>(
    mut caller: EnvUnowned<'a>,
    _: JClass<'a>,
    profile: JString<'a>,
    sliders: JString<'a>,
) -> JByteArray<'a> {
    caller
        .with_env(|env| {
            let lut = mobile::glp::compile_lut(
                &profile.try_to_string(env)?,
                &sliders.try_to_string(env)?,
            )
            .map_err(|e| jni::errors::Error::ParseFailed(format!("GLP: {e:#}")))?;
            env.byte_array_from_slice(&lut)
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_gilt_engine_SpektraNative_nativeResolveGlpSpace<'a>(
    mut caller: EnvUnowned<'a>,
    _: JClass<'a>,
    profile: JString<'a>,
    sliders: JString<'a>,
) -> JString<'a> {
    caller
        .with_env(|env| {
            let space = mobile::glp::resolve_space(
                &profile.try_to_string(env)?,
                &sliders.try_to_string(env)?,
            )
            .map_err(|e| jni::errors::Error::ParseFailed(format!("GLP: {e:#}")))?;
            env.new_string(space)
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_gilt_engine_SpektraNative_nativeHasLensCalibration<'a>(
    mut caller: EnvUnowned<'a>,
    _: JClass<'a>,
    path: JString<'a>,
) -> jint {
    caller
        .with_env(|env| -> jni::errors::Result<_> {
            let path = path.try_to_string(env)?;
            Ok(mobile::has_lens_calibration(Path::new(&path)).map_or(-1, i32::from))
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

fn plan_json(p: SpektraMemoryPlan) -> Value {
    json!({
        "status": 0, "error": null, "required": p.required, "remaining": p.remaining,
        "decode": p.decode, "render": p.render, "encode": p.encode, "fft": p.fft,
        "flags": p.flags, "stage": p.stage,
    })
}

macro_rules! plan_entry {
    ($name:ident, $tiff:expr) => {
        #[unsafe(no_mangle)]
        pub extern "system" fn $name<'a>(
            caller: EnvUnowned<'a>,
            _: JClass<'a>,
            film: JString<'a>,
            print_stock: JString<'a>,
            recipe: JString<'a>,
            source_width: jint,
            source_height: jint,
            width: jint,
            height: jint,
            output_width: jint,
            output_height: jint,
            route: jint,
            bits: jint,
            strength: jfloat,
            grain: jfloat,
            halation: jfloat,
        ) -> JString<'a> {
            json_call(caller, |env| {
                let request = SpektraMemoryRequest {
                    source_width: unsigned(source_width)?,
                    source_height: unsigned(source_height)?,
                    width: unsigned(width)?,
                    height: unsigned(height)?,
                    output_width: unsigned(output_width)?,
                    output_height: unsigned(output_height)?,
                    route: unsigned(route)?,
                    bits: unsigned(bits)?,
                    strength,
                    grain,
                    halation,
                };
                memory::plan_for_format(
                    request,
                    &film.try_to_string(env)?,
                    &print_stock.try_to_string(env)?,
                    &recipe.try_to_string(env)?,
                    $tiff,
                )
                .map(plan_json)
            })
        }
    };
}

plan_entry!(Java_com_gilt_engine_SpektraNative_nativePlanMemory, false);
plan_entry!(
    Java_com_gilt_engine_SpektraNative_nativePlanTiffMemory,
    true
);

fn render(request: RenderRequest<'_>) -> Value {
    match mobile::render_photo(request, None) {
        Ok((ev, [w, h])) => json!({
            "status": 0, "meteredEv": ev, "width": w, "height": h, "error": null,
        }),
        Err(error) => failure(error),
    }
}

// Film and trial take a linear-output switch. Direct export instead takes
// the sink's depth, color space and transfer encoding.
macro_rules! render_entry {
    ($name:ident, $trial:expr, ($($arg:ident: $ty:ty),*) => ($linear:expr, $sink:expr)) => {
        #[unsafe(no_mangle)]
        pub extern "system" fn $name<'a>(
            caller: EnvUnowned<'a>, _: JClass<'a>,
            input: JString<'a>, output: JString<'a>, data_dir: JString<'a>,
            film: JString<'a>, print_stock: JString<'a>, recipe: JString<'a>,
            scratch_dir: JString<'a>, available_memory_bytes: jlong,
            input_format: jint, max_long_edge: jint,
            video_aspect: jdouble, preview_aspect: jdouble,
            strength: jfloat, grain: jfloat, halation: jfloat, native_raw_baseline_ev: jfloat,
            grain_seed: jint, locked_ev: jdouble, $($arg: $ty),*
        ) -> JString<'a> {
            json_call(caller, |env| {
                let scratch_dir = scratch_dir.try_to_string(env)?;
                let scratch_dir = Path::new(&scratch_dir);
                ensure!(scratch_dir.is_absolute() && scratch_dir.is_dir(),
                    "scratchDir must be an existing absolute directory");
                ensure!(available_memory_bytes >= 0, "negative availableMemoryBytes");
                let print = print_stock.try_to_string(env)?;
                let sink: Option<(jint, JString<'_>, jboolean)> = $sink;
                let encoding = match sink {
                    Some((bits, space, encoded)) => Some((depth(bits)?, space.try_to_string(env)?, encoded)),
                    None => None,
                };
                Ok(render(RenderRequest {
                    input: Path::new(&input.try_to_string(env)?),
                    output: Path::new(&output.try_to_string(env)?),
                    data_dir: Path::new(&data_dir.try_to_string(env)?),
                    film: &film.try_to_string(env)?,
                    print_stock: (!print.is_empty()).then_some(print.as_str()),
                    json: &recipe.try_to_string(env)?,
                    options: SpektraRawOptions {
                        input_format: unsigned(input_format)?,
                        max_long_edge: unsigned(max_long_edge)?,
                        linear_output: u32::from($linear),
                        video_aspect, preview_aspect, strength, grain, halation, native_raw_baseline_ev,
                        grain_seed: grain_seed as u32, // keep all 32 bits of Kotlin Int
                    },
                    locked_ev: (!locked_ev.is_nan()).then_some(locked_ev),
                    encoding: encoding.as_ref().map(|(b, s, e)| (*b, s.as_str(), *e)),
                    trial: $trial,
                    scratch_dir: Some(scratch_dir),
                    available_memory_bytes: Some(available_memory_bytes as u64),
                }))
            })
        }
    };
}

render_entry!(Java_com_gilt_engine_SpektraNative_nativeRenderFilmFile, false,
    (linear: jboolean) => (linear, None));
render_entry!(Java_com_gilt_engine_SpektraNative_nativeRenderTrialFile, true,
    (linear: jboolean) => (linear, None));
render_entry!(Java_com_gilt_engine_SpektraNative_nativeRenderExportFile, false,
    (bits: jint, space: JString<'_>, encoded: jboolean) => (true, Some((bits, space, encoded))));

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_gilt_engine_SpektraNative_nativeWritePhotoFile<'a>(
    caller: EnvUnowned<'a>,
    _: JClass<'a>,
    input: JString<'a>,
    output: JString<'a>,
    bits: jint,
    space: JString<'a>,
    encoded: jboolean,
) -> JString<'a> {
    json_call(caller, |env| {
        mobile::write_photo_file(
            Path::new(&input.try_to_string(env)?),
            Path::new(&output.try_to_string(env)?),
            depth(bits)?,
            &space.try_to_string(env)?,
            encoded,
        )?;
        Ok(json!({"status": 0, "error": null}))
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_gilt_engine_SpektraNative_nativeReleaseCaches<'a>(
    mut caller: EnvUnowned<'a>,
    _: JClass<'a>,
) {
    caller
        .with_env(|_| -> jni::errors::Result<()> {
            mobile::release_caches();
            Ok(())
        })
        .resolve::<ThrowRuntimeExAndDefault>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_preserves_64_bit_counts_and_rejects_negative_sizes() {
        assert!(unsigned(-1).is_err());
        assert!(depth(264).is_err());
        let json = plan_json(SpektraMemoryPlan {
            required: 6 << 30,
            ..Default::default()
        });
        assert_eq!(json["required"].as_u64(), Some(6 << 30));
        assert!(json["error"].is_null());
    }

    #[test]
    fn file_render_checks_explicit_budget_and_does_not_write_on_failure() {
        let dir = std::env::temp_dir().join(format!("gilt-android-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("in.rgba");
        let output = dir.join("out.rgba");
        let mut frame = [16u32.to_le_bytes(), 12u32.to_le_bytes()].concat();
        frame.extend(
            [0.25f32, 0.25, 0.25, 1.0]
                .map(f32::to_le_bytes)
                .concat()
                .repeat(16 * 12),
        );
        std::fs::write(&input, &frame).unwrap();
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let run = |film, trial, available| {
            render(RenderRequest {
                input: &input,
                output: &output,
                data_dir: &data,
                film,
                print_stock: None,
                json: r#"{"gilt":{"grain_version":2}}"#,
                options: SpektraRawOptions {
                    input_format: mobile::LINEAR_SRGB_RGBA,
                    max_long_edge: 2048,
                    linear_output: 1,
                    video_aspect: 0.,
                    preview_aspect: 0.,
                    strength: 1.,
                    grain: 0.3,
                    halation: 0.,
                    native_raw_baseline_ev: 0.,
                    grain_seed: 123,
                },
                locked_ev: None,
                encoding: None,
                trial,
                scratch_dir: Some(&dir),
                available_memory_bytes: Some(available),
            })
        };
        for film in ["original", "kodak_portra_400"] {
            for trial in [true, false] {
                let result = run(film, trial, 1);
                assert_eq!(result["status"], 3, "{result}");
                assert_eq!(result["width"], 16);
                assert_eq!(result["height"], 12);
                assert_eq!(result["availableMemoryBytes"], 1);
                assert!(result["remaining"].as_u64().unwrap() > 1);
                assert!(result["meteredEv"].is_null());
                assert!(!output.exists());
            }
        }
        assert_eq!(run("original", false, 0)["status"], 3);
        let ok = run("original", false, 1 << 30);
        assert_eq!(ok["status"], 0, "{ok}");
        assert_eq!(std::fs::read(&output).unwrap(), frame);
        let trial = || run("kodak_portra_400", true, 1 << 30);
        assert_eq!(trial()["status"], 0);
        let hits = mobile::trial_density_hits();
        assert_eq!(trial()["status"], 0);
        assert_eq!(mobile::trial_density_hits(), hits + 1);
        mobile::release_caches();
        assert_eq!(mobile::trial_density_bytes(), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
