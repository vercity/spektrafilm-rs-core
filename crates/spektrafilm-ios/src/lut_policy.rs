//! Qualify a measured film, receiver and development condition, then validate
//! the requested control families. This is NOT a calibration cache key. EV,
//! UV, film gamma, filters, preflash and ageing can change the actual table.
//! spectral_lut::inputs keys the computed projection, including its bounds.
use serde_json::Value;
use spektrafilm_core::params::RuntimeParams;

include!("validated_routes.rs");

fn fields(v: &Value, accept: impl Fn(&str, &Value) -> bool) -> bool {
    v.as_object()
        .is_some_and(|obj| obj.iter().all(|(k, v)| accept(k, v)))
}

fn number(v: &Value, min: f64, max: f64) -> bool {
    v.as_f64().is_some_and(|x| (min..=max).contains(&x))
}

fn integer(v: &Value, min: f64, max: f64) -> bool {
    number(v, min, max) && v.as_f64().is_some_and(|x| x.fract() == 0.)
}

fn vector(v: &Value, limits: &[(f64, f64)]) -> bool {
    v.as_array().is_some_and(|xs| {
        xs.len() == limits.len()
            && xs
                .iter()
                .zip(limits)
                .all(|(x, &(lo, hi))| number(x, lo, hi))
    })
}

fn channels(v: &Value) -> bool {
    v.as_array().is_some_and(|xs| {
        xs.len() == 3
            && [0., 1., 2.]
                .iter()
                .all(|&i| xs.iter().any(|x| x.as_f64() == Some(i)))
    })
}

fn diffusion(k: &str, v: &Value) -> bool {
    match k {
        "active" => v.is_boolean(),
        "filter_family" => matches!(
            v.as_str(),
            Some("black_pro_mist" | "glimmerglass" | "pro_mist" | "cinebloom")
        ),
        "strength" => number(v, 0., 2.),
        "halo_warmth" => number(v, -1., 1.),
        "spatial_scale" | "core_intensity" | "core_size" | "halo_intensity" | "halo_size"
        | "bloom_intensity" | "bloom_size" => number(v, 0.1, 4.),
        _ => false,
    }
}

fn grain(k: &str, v: &Value) -> bool {
    match k {
        "active" | "sublayers_active" => v.is_boolean(),
        "n_sub_layers" => integer(v, 1., 8.),
        "agx_particle_area_um2" => number(v, 0.01, 2.),
        "agx_particle_scale" | "agx_particle_scale_layers" => vector(v, &[(0.1, 6.); 3]),
        "uniformity" => vector(v, &[(0., 1.); 3]),
        "blur" => number(v, 0., 3.),
        "blur_dye_clouds_um" => number(v, 0., 5.),
        "micro_structure" => vector(v, &[(0., 1.), (1., 100.)]),
        // An explicit density_min changes the projection domain. The internal
        // fog floor of Process::prepare is measured separately by matrix.py.
        _ => false,
    }
}

fn halation(k: &str, v: &Value) -> bool {
    match k {
        "active" | "halation_renormalize" => v.is_boolean(),
        "scatter_amount" | "halation_amount" => number(v, 0., 3.),
        "scatter_spatial_scale" | "halation_spatial_scale" => number(v, 0.1, 4.),
        "scatter_core_um" => vector(v, &[(0.1, 15.); 3]),
        "scatter_tail_um" => vector(v, &[(0.1, 30.); 3]),
        "scatter_tail_weight" | "halation_strength" => vector(v, &[(0., 1.); 3]),
        "boost_ev" => number(v, 0., 4.),
        "boost_range" => number(v, 0.05, 2.),
        "protect_ev" => number(v, 0., 8.),
        "halation_first_sigma_um" => vector(v, &[(0., 150.); 3]),
        "halation_n_bounces" => integer(v, 1., 6.),
        "halation_bounce_decay" => number(v, 0., 1.),
        _ => false,
    }
}

fn dir(k: &str, v: &Value) -> bool {
    match k {
        "active" => v.is_boolean(),
        "amount" | "inhibition_samelayer" | "inhibition_interlayer" => number(v, 0., 3.),
        "gamma_samelayer_rgb" => vector(v, &[(0., 1.); 3]),
        "gamma_interlayer_r_to_gb" | "gamma_interlayer_g_to_rb" | "gamma_interlayer_b_to_rg" => {
            vector(v, &[(0., 1.); 2])
        }
        "diffusion_size_um" => number(v, 0., 100.),
        "diffusion_tail_um" => integer(v, 0., 400.),
        "diffusion_tail_weight" => number(v, 0., 1.),
        _ => false,
    }
}

fn enlarger(k: &str, v: &Value) -> bool {
    match k {
        "illuminant" => matches!(
            v.as_str(),
            Some("TH-KG3" | "TH-KG3-L" | "D50" | "D55" | "D65")
        ),
        "normalize_print_exposure" | "print_exposure_compensation" => v.is_boolean(),
        // The calibrated CPU path multiplies by print_exposure after projection.
        "print_exposure" => number(v, 0.1, 4.),
        "y_filter_shift"
        | "m_filter_shift"
        | "preflash_y_filter_shift"
        | "preflash_m_filter_shift" => integer(v, -100., 100.),
        "y_filter_neutral" | "m_filter_neutral" | "c_filter_neutral" => integer(v, 0., 170.),
        "preflash_exposure" => number(v, 0., 1.),
        "lens_blur" => number(v, 0., 5.),
        "diffusion_filter" => fields(v, diffusion),
        _ => false,
    }
}

pub(super) fn qualified(film: &str, print: &str, request: &Value) -> bool {
    let stop = match request.pointer("/film_render/development_stops") {
        None => 0.,
        Some(v) => match v.as_f64() {
            Some(x) => x,
            None => return false,
        },
    };
    if !VALIDATED
        .iter()
        .any(|&(f, outputs, stops)| f == film && outputs.contains(&print) && stops.contains(&stop))
    {
        return false;
    }
    let negative = LAB_SCAN.contains(&film);
    let paper = !print.is_empty();
    // Check every submitted leaf before ignoring a section for selection.
    // Inspect JSON numbers before f32 conversion can round an invalid endpoint.
    fields(request, |section, obj| match section {
        "film_channels" => !MONOCHROME.contains(&film) && channels(obj),
        "print_channels" => paper && !MONOCHROME.contains(&print) && channels(obj),
        "enlarger" => paper && fields(obj, enlarger),
        "settings" => {
            paper
                && fields(obj, |k, v| {
                    k == "neutral_print_filters_from_database" && v.is_boolean()
                })
        }
        "io" => fields(obj, |k, v| {
            k == "output_color_space" && matches!(v.as_str(), Some("sRGB" | "Display P3"))
        }),
        "gilt" => fields(obj, |k, v| match k {
            "grain_version" => v.as_u64() == Some(2),
            "auto_latitude" => v.is_boolean(),
            // Process::parse already checked marking length and alphabet.
            "edge_label" => {
                v.is_string()
                    && request
                        .pointer("/camera/film_format_mm")
                        .is_none_or(|mm| mm.as_f64() == Some(35.))
            }
            "expired_years" => negative && integer(v, 0., 30.),
            "bleach_bypass" => negative && number(v, 0., 1.),
            "lab_scan" => negative && !paper && v.is_boolean(),
            _ => false,
        }),
        "raw" => fields(obj, |k, v| match k {
            "use_proraw_camera_base" | "lens_correction" => v.is_boolean(),
            "white_balance" => matches!(
                v.as_str(),
                Some("as_shot" | "daylight" | "tungsten" | "custom")
            ),
            "kelvin" => integer(v, 1667., 25000.),
            "tint" => number(v, 0.5, 2.),
            _ => false,
        }),
        "camera" => fields(obj, |k, v| match k {
            "auto_exposure" => v.is_boolean(),
            "auto_exposure_method" => matches!(
                v.as_str(),
                Some(
                    "average"
                        | "median"
                        | "center_weighted"
                        | "partial"
                        | "matrix"
                        | "multi_zone"
                        | "highlight_weighted"
                )
            ),
            "exposure_compensation_ev" => number(v, -4., 4.),
            "film_format_mm" => matches!(v.as_f64(), Some(8. | 16. | 24. | 35. | 56. | 70.)),
            "lens_blur_um" => number(v, 0., 40.),
            "filter_uv" => vector(v, &[(0., 1.), (350., 480.), (1., 40.)]),
            "filter_ir" => vector(v, &[(0., 1.), (600., 800.), (1., 40.)]),
            "diffusion_filter" => fields(v, diffusion),
            _ => false,
        }),
        "film_render" | "print_render" => fields(obj, |k, v| match (section, k) {
            (_, "glare") => fields(v, |name, value| match name {
                "active" => value.is_boolean(),
                "percent" => number(value, 0., 2.),
                "roughness" => number(value, 0., 1.),
                "blur" => number(value, 0., 4.),
                _ => false,
            }),
            (_, "density_curve_gamma") => {
                (section == "film_render" || paper) && number(v, 0.4, 2.5)
            }
            ("film_render", "development_stops") => true, // matched above
            ("film_render", "grain") => fields(v, grain),
            ("film_render", "halation") => fields(v, halation),
            ("film_render", "dir_couplers") => fields(v, dir),
            ("print_render", "density_curves_morph") => {
                paper
                    && fields(v, |name, value| match name {
                        "active" => value.is_boolean(),
                        "gamma_factor" | "gamma_factor_fast" | "gamma_factor_slow"
                        | "gamma_factor_red" | "gamma_factor_green" | "gamma_factor_blue" => {
                            number(value, 0.5, 2.)
                        }
                        "developer_exhaustion" => number(value, 0., 1.),
                        _ => false,
                    })
            }
            _ => false,
        }),
        "scanner" => fields(obj, |k, v| match k {
            "lens_blur" => number(v, 0., 5.),
            "unsharp_mask" => vector(v, &[(0., 3.), (0., 2.)]),
            "white_correction" | "black_correction" => v.is_boolean(),
            "white_level" => number(v, 0.5, 1.),
            "black_level" => number(v, 0., 0.5),
            _ => false,
        }),
        _ => false,
    })
}

pub(super) fn configure(params: &mut RuntimeParams, film: &str, print: &str, request: Value) {
    let use_lut = params.film_render.grain.grain_version == 2 && qualified(film, print, &request);
    #[cfg(all(feature = "stage2a-audit", not(target_os = "ios")))]
    let use_lut = match MODE.get() {
        1 => false,
        2 => true,
        _ => use_lut,
    };
    params.settings.use_scanner_lut = use_lut;
    params.settings.use_enlarger_lut = use_lut && !print.is_empty() && !params.io.scan_film;
    if use_lut {
        params.settings.lut_resolution = 33;
    }
}

#[cfg(all(feature = "stage2a-audit", not(target_os = "ios")))]
thread_local! {
    static MODE: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
    static LAST: std::cell::Cell<[u64;4]> = const { std::cell::Cell::new([0;4]) };
}

#[cfg(all(feature = "stage2a-audit", not(target_os = "ios")))]
pub(super) fn record(counters: [u64; 4]) {
    LAST.set(counters);
}

/// # Safety
/// A non-null out must have space for four u64 counters. Call on the same
/// thread as the synchronous bridge. Neither override exists in shipping iOS.
#[cfg(all(feature = "stage2a-audit", not(target_os = "ios")))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn spektra_audit_lut(mode: i32, out: *mut u64) {
    MODE.set(mode);
    let counts = LAST.replace([0; 4]);
    if !out.is_null() {
        unsafe {
            std::ptr::copy_nonoverlapping(counts.as_ptr(), out, 4);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_params;

    #[test]
    fn historical_and_unqualified_settings_never_interpolate() {
        let parse = |json: &str| runtime_params(json, "kodak_portra_400", "kodak_portra_endura");
        for json in ["{}", r#"{"gilt":{"grain_version":1}}"#] {
            let p = parse(json).unwrap().params;
            assert_eq!(p.film_render.grain.grain_version, 1);
            assert!(!p.settings.use_enlarger_lut && !p.settings.use_scanner_lut);
        }
        for json in [
            r#"{"gilt":{"grain_version":0}}"#,
            r#"{"gilt":{"grain_version":3}}"#,
            r#"{"gilt":{"grain_version":null}}"#,
            r#"{"gilt":{"grain_version":true}}"#,
            r#"{"film_render":{"grain":{"grain_version":2}}}"#,
        ] {
            assert!(parse(json).is_err(), "{json}");
        }
        let qualified = parse(
            r#"{"raw":{"tint":1.2},"camera":{"auto_exposure":true},"gilt":{"grain_version":2}}"#,
        )
        .unwrap()
        .params;
        assert!(qualified.settings.use_enlarger_lut && qualified.settings.use_scanner_lut);
        assert_eq!(qualified.settings.lut_resolution, 33);
        for patch in [
            r#""enlarger":{"preflash_exposure":1.01}"#,
            r#""film_render":{"grain":{"density_min":[0.06,0.07,0.05]}}"#,
        ] {
            let json = format!(r#"{{"gilt":{{"grain_version":2}},{patch}}}"#);
            let p = parse(&json).unwrap().params;
            assert_eq!(p.film_render.grain.grain_version, 2);
            assert!(!p.settings.use_enlarger_lut && !p.settings.use_scanner_lut);
        }
        assert!(VALIDATED.windows(2).all(|pair| pair[0] < pair[1]));
    }
    #[test]
    fn common_darkroom_controls_combine_without_pinning_slider_values() {
        let request = r#"{
          "camera":{"exposure_compensation_ev":0.5,"film_format_mm":56,"filter_uv":[0.5,420,8],
                    "diffusion_filter":{"active":true,"filter_family":"cinebloom","strength":0.71}},
          "gilt":{"grain_version":2,"auto_latitude":true,"expired_years":10,"bleach_bypass":0.35},
          "film_render":{"density_curve_gamma":1.12,"dir_couplers":{"amount":1.23}},
          "film_channels":[0,2,1],"print_channels":[1,0,2],
          "settings":{"neutral_print_filters_from_database":false},
          "enlarger":{"y_filter_shift":5,"m_filter_shift":-2,"c_filter_neutral":45,
                      "print_exposure":1.87,"preflash_exposure":0.157},
          "print_render":{"density_curves_morph":{"active":true,"gamma_factor_slow":0.9}},
          "scanner":{"unsharp_mask":[0.7,0.41],"white_correction":true,"black_correction":true},
          "io":{"output_color_space":"Display P3"}
        }"#;
        let p = runtime_params(request, "kodak_portra_400", "kodak_portra_endura")
            .unwrap()
            .params;
        assert!(p.settings.use_enlarger_lut && p.settings.use_scanner_lut);
        // Eligibility must never strip the actual request.
        assert_eq!(p.enlarger.y_filter_shift, 5.);
        assert_eq!(p.enlarger.preflash_exposure, 0.157);
        assert_eq!(p.camera.film_format_mm, 56.);
        assert_eq!(LAB_SCAN.len(), 16);
        assert_eq!(VALIDATED.len(), 22);
        assert_eq!(
            VALIDATED
                .iter()
                .map(|(_, outputs, _)| outputs.len())
                .sum::<usize>(),
            151
        );
        for film in LAB_SCAN {
            let p = runtime_params(
                r#"{"gilt":{"grain_version":2,"lab_scan":true,"edge_label":"GILT 400"}}"#,
                film,
                "",
            )
            .unwrap()
            .params;
            assert!(
                !p.settings.use_enlarger_lut && p.settings.use_scanner_lut,
                "{film}"
            );
        }
    }

    #[test]
    fn unmeasured_routes_unknown_leaves_and_invalid_domains_fail_closed() {
        use serde_json::json;
        let film = "kodak_portra_400";
        let paper = "kodak_portra_endura";
        for patch in [
            json!({"enlarger":{"y_filter_shift":101}}),
            json!({"enlarger":{"m_filter_shift":-101}}),
            json!({"enlarger":{"c_filter_neutral":171}}),
            json!({"enlarger":{"preflash_exposure":1.000000001}}),
            json!({"enlarger":{"c_filter_shift":1}}),
            json!({"enlarger":{"neutral_density":1}}),
            json!({"camera":{"film_format_mm":57}}),
            json!({"camera":{"diffusion_filter":{"unknown":false}}}),
            json!({"film_render":{"grain":{"density_min":[0.03,0.03,0.03]}}}),
            json!({"film_render":{"density_curves_morph":{"active":true}}}),
            json!({"scanner":{"unsharp_mask":[1,2.01]}}),
            json!({"gilt":{"expired_years":31}}),
            json!({"gilt":{"bleach_bypass":-0.1}}),
            json!({"gilt":{"lab_scan":true}}),
            json!({"print_channels":[2,0,2]}),
            json!({"film_channels":[1,0,0.5]}),
            json!({"raw":{"unrecognized":true}}),
            json!({"io":{"output_color_space":"ProPhoto RGB"}}),
        ] {
            assert!(!qualified(film, paper, &patch), "{patch}");
        }
        for (stock, output) in [("future", paper), (film, "future"), (film, "kodak_2302")] {
            assert!(!qualified(stock, output, &json!({})));
        }
        for (ev, expected) in [(0., true), (1., false)] {
            assert_eq!(
                qualified(
                    "kodak_doublex",
                    "kodak_2302",
                    &json!({"film_render":{"development_stops":ev},"camera":{"exposure_compensation_ev":0.5}})
                ),
                expected
            );
        }
    }
}
