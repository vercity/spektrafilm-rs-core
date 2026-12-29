//! Process-scoped calibration only. The request owns its profiles and parameters;
//! the shared store never holds capture data, file destinations or locked EVs.
use spektrafilm_core::calibration::{CalibrationCache, CalibrationRequest};

// Fits one 192²×81 f32 source, several 192²×3 f64 tables, and pristine profiles.
// Oversized resources still render without being retained.
static CALIBRATION: CalibrationCache = CalibrationCache::new(24 * 1024 * 1024);

pub(super) fn request() -> CalibrationRequest<'static> {
    CALIBRATION.request()
}

/// Safe while rendering. Existing readers finish with their own snapshots,
/// but their request tokens can no longer populate the cache.
#[unsafe(no_mangle)]
pub extern "C" fn spektra_release_calibration_cache() {
    super::metal::release();
    super::density::clear();
    CALIBRATION.clear();
}

#[cfg(test)]
mod tests {
    use super::spektra_release_calibration_cache;
    use crate::{PLATFORM_RAW_LINEAR, SpektraRawOptions, spektra_render_film_file};
    use std::{ffi::CString, fs, path::Path};

    #[test]
    fn ffi_hot_calibration_preserves_recipe_seed_and_saved_meter() {
        let _gate = crate::density::TEST_GATE.lock().unwrap();
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let dir = std::env::temp_dir().join(format!("gilt-cache-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let input = dir.join("input.rgba");
        let output = dir.join("result.rgba");
        let mut frame = Vec::new();
        frame.extend(24u32.to_le_bytes());
        frame.extend(16u32.to_le_bytes());
        for i in 0..384 {
            let x = 0.05 + (i % 24) as f32 / 32.0;
            for c in [x, 0.2, x * 0.6, 1.0] {
                frame.extend(c.to_le_bytes());
            }
        }
        fs::write(&input, frame).unwrap();
        let render = |film: &str, paper: &str, seed: u32, lock: f64, extra: &str| {
            let params = format!(r#"{{"camera":{{"auto_exposure":true}}{extra}}}"#);
            let [input, dest, data, film, paper, recipe] = [
                input.to_str().unwrap(),
                output.to_str().unwrap(),
                data.to_str().unwrap(),
                film,
                paper,
                &params,
            ]
            .map(|s| CString::new(s).unwrap());
            let options = SpektraRawOptions {
                input_format: PLATFORM_RAW_LINEAR,
                max_long_edge: 0,
                linear_output: 1,
                video_aspect: 0.,
                preview_aspect: 0.,
                strength: 1.,
                grain: 0.42,
                halation: 0.018,
                native_raw_baseline_ev: 0.,
                grain_seed: seed,
            };
            let mut ev = f64::NAN;
            let mut error = [0u8; 512];
            // SAFETY: owned input strings and writable output buffers last through the call.
            let rc = unsafe {
                spektra_render_film_file(
                    input.as_ptr(),
                    dest.as_ptr(),
                    data.as_ptr(),
                    film.as_ptr(),
                    paper.as_ptr(),
                    recipe.as_ptr(),
                    options,
                    lock,
                    &mut ev,
                    error.as_mut_ptr().cast(),
                    error.len(),
                )
            };
            assert_eq!(rc, 0, "{}", String::from_utf8_lossy(&error));
            assert_eq!(ev, lock);
            fs::read(&output).unwrap()
        };
        let film = "kodak_portra_800";
        let paper = "kodak_portra_endura";
        let original = || render(film, paper, 17, 0.25, "");
        spektra_release_calibration_cache();
        let a = original();
        assert_eq!(a, original());
        assert_ne!(a, render(film, paper, 18, 0.25, ""));
        assert_ne!(a, render(film, paper, 17, -0.5, ""));
        assert_ne!(
            a,
            render(
                film,
                paper,
                17,
                0.25,
                r#","film_channels":[1,0,2],"gilt":{"expired_years":4}"#
            )
        );
        assert_ne!(a, render(film, "kodak_ultra_endura", 17, 0.25, ""));
        let pushed = || render("kodak_portra_800_push1", paper, 17, 0.25, "");
        let b = pushed();
        assert_ne!(a, b);
        assert_eq!(a, original());
        spektra_release_calibration_cache();
        assert_eq!(b, pushed());
        assert_eq!(a, original());
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            let attempt = |path: &Path| {
                let [input, dest, data, film, paper, json] = [
                    input.to_str().unwrap(),
                    path.to_str().unwrap(),
                    data.to_str().unwrap(),
                    film,
                    paper,
                    r#"{"gilt":{"grain_version":2}}"#,
                ]
                .map(|s| CString::new(s).unwrap());
                let options = SpektraRawOptions {
                    input_format: PLATFORM_RAW_LINEAR,
                    max_long_edge: 448,
                    linear_output: 1,
                    video_aspect: 0.,
                    preview_aspect: 0.,
                    strength: 1.,
                    grain: 0.42,
                    halation: 0.018,
                    native_raw_baseline_ev: 0.,
                    grain_seed: 17,
                };
                let mut ev = f64::NAN;
                let mut error = [0u8; 512];
                // SAFETY: local C strings, meter and error buffer live through this call.
                unsafe {
                    crate::spektra_render_trial_file(
                        input.as_ptr(),
                        dest.as_ptr(),
                        data.as_ptr(),
                        film.as_ptr(),
                        paper.as_ptr(),
                        json.as_ptr(),
                        options,
                        0.25,
                        &mut ev,
                        error.as_mut_ptr().cast(),
                        error.len(),
                    )
                }
            };
            spektra_release_calibration_cache();
            // A directory cannot receive a linear file. A failed write must not publish.
            assert_ne!(attempt(&dir), 0);
            assert_eq!(crate::density::spektra_trial_density_bytes(), 0);
            assert_eq!(attempt(&output), 0);
            assert_eq!(crate::density::spektra_trial_density_bytes(), 24 * 16 * 12);
            spektra_release_calibration_cache();
        }
        fs::remove_file(input).unwrap();
        fs::remove_file(output).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
