//! Always require the Stage 2A projection gate *and* an audited trial route.
//! Neither a small export nor arbitrary new controls qualify by resolution.
use super::{RuntimeParams, SpektraRawOptions};
use serde_json::Value;

pub(super) fn eligible(
    p: &RuntimeParams,
    options: SpektraRawOptions,
    extent: u32,
    film: &str,
    paper: Option<&str>,
    json: &str,
) -> bool {
    if !cfg!(any(target_os = "macos", target_os = "ios"))
        || std::mem::size_of::<spektrafilm_math::Scalar>() != 4
        || !matches!(options.max_long_edge, 448 | 2048)
        || extent == 0
        || extent > options.max_long_edge
        || options.strength <= 0.
        || !p.settings.use_scanner_lut
        || p.settings.lut_resolution != 33
        || (!p.io.scan_film && !p.settings.use_enlarger_lut)
        || p.io.crop
        || p.io.upscale_factor != 1.
        || p.film_render.grain.grain_version != 2
        || p.camera.diffusion_filter.active
        || p.enlarger.diffusion_filter.active
    {
        return false;
    }
    let Ok(request) = serde_json::from_str::<Value>(json) else {
        return false;
    };
    // The CPU has already validated types, ranges and nested keys in lut_policy.
    // RAW decoding, auto exposure and spatial filters still execute on CPU.
    request
        .pointer("/gilt/grain_version")
        .and_then(Value::as_u64)
        == Some(2)
        && super::lut_policy::qualified(film, paper.unwrap_or_default(), &request)
        && request.as_object().is_some_and(|groups| {
            groups.iter().all(|(section, body)| {
                body.as_object().is_some_and(|values| {
                    values.iter().all(|(k, v)| match section.as_str() {
                        "camera" => {
                            matches!(
                                k.as_str(),
                                "auto_exposure"
                                    | "auto_exposure_method"
                                    | "exposure_compensation_ev"
                            ) || (k == "film_format_mm"
                                && matches!(v.as_f64(), Some(16. | 35. | 56.)))
                        }
                        "film_render" => match k.as_str() {
                            "density_curve_gamma" | "development_stops" => true,
                            "glare" => v["active"] == false,
                            "dir_couplers" => v
                                .as_object()
                                .is_some_and(|m| m.keys().all(|s| s == "active" || s == "amount")),
                            _ => false,
                        },
                        "print_render" => {
                            matches!(k.as_str(), "density_curve_gamma" | "density_curves_morph")
                                || (k == "glare" && v["active"] == false)
                        }
                        "io" => k == "output_color_space",
                        "raw" => true,
                        "enlarger" => matches!(
                            k.as_str(),
                            "y_filter_shift"
                                | "m_filter_shift"
                                | "print_exposure"
                                | "preflash_exposure"
                                | "preflash_y_filter_shift"
                                | "preflash_m_filter_shift"
                                | "y_filter_neutral"
                                | "m_filter_neutral"
                                | "c_filter_neutral"
                        ),
                        "gilt" => matches!(
                            k.as_str(),
                            "grain_version"
                                | "lab_scan"
                                | "auto_latitude"
                                | "edge_label"
                                | "expired_years"
                                | "bleach_bypass"
                        ),
                        "scanner" => matches!(
                            k.as_str(),
                            "lens_blur" | "unsharp_mask" | "white_correction" | "black_correction"
                        ),
                        "settings" => k == "neutral_print_filters_from_database",
                        _ => false,
                    })
                })
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_params;

    #[test]
    fn qualify_only_audited_explicit_trials() {
        let admit = |json: &str, edge, extent, film, print| {
            let options = SpektraRawOptions {
                input_format: 3,
                max_long_edge: edge,
                linear_output: 0,
                video_aspect: 0.,
                preview_aspect: 0.,
                strength: 0.6,
                grain: 0.36,
                halation: 0.6,
                native_raw_baseline_ev: 0.,
                grain_seed: 0,
            };
            let mut p = runtime_params(json, film, print).unwrap().params;
            // render_photo resolves a missing receiver before the eligibility check.
            p.io.scan_film |= print.is_empty();
            eligible(
                &p,
                options,
                extent,
                film,
                (!print.is_empty()).then_some(print),
                json,
            )
        };
        let film = "kodak_gold_200";
        let paper = "kodak_portra_endura";
        let v2 = r#"{"gilt":{"grain_version":2}}"#;
        assert!(!runtime_params(v2, film, paper).unwrap().raw.chroma_denoise);
        for enabled in [false, true] {
            let json = serde_json::json!({
                "gilt":{"grain_version":2}, "raw":{"chroma_denoise":enabled}
            })
            .to_string();
            let recipe = runtime_params(&json, film, paper).unwrap();
            assert_eq!(recipe.raw.chroma_denoise, enabled);
            assert!(
                recipe.params.settings.use_scanner_lut && recipe.params.settings.use_enlarger_lut
            );
            assert_eq!(
                admit(&json, 2048, 2048, film, paper),
                admit(v2, 2048, 2048, film, paper)
            );
        }
        assert!(runtime_params(r#"{"raw":{"chroma_denoise":1}}"#, film, paper).is_err());
        let active = cfg!(any(target_os = "macos", target_os = "ios"))
            && size_of::<spektrafilm_math::Scalar>() == 4;
        for edge in [448, 2048] {
            assert_eq!(admit(v2, edge, edge, film, paper), active);
            for method in [
                "average",
                "center_weighted",
                "matrix",
                "multi_zone",
                "median",
                "highlight_weighted",
                "partial",
                "bogus",
            ] {
                let json = serde_json::json!({
                    "gilt":{"grain_version":2},
                    "camera":{"auto_exposure":true,"auto_exposure_method":method}
                })
                .to_string();
                assert_eq!(
                    admit(&json, edge, edge, film, paper),
                    active && method != "bogus"
                );
            }
            assert_eq!(
                admit(
                    r#"{"gilt":{"grain_version":2,"lab_scan":true}}"#,
                    edge,
                    edge,
                    film,
                    ""
                ),
                active
            );
            assert_eq!(
                admit(
                    r#"{"gilt":{"grain_version":2},"camera":{"exposure_compensation_ev":0.5},"enlarger":{"y_filter_shift":5,"m_filter_shift":-2}}"#,
                    edge,
                    edge,
                    film,
                    paper
                ),
                active
            );
        }
        for (edge, extent) in [
            (448, 449),
            (2048, 2049),
            (0, 448),
            (4096, 448),
            (8064, 8064),
        ] {
            assert!(!admit(v2, edge, extent, film, paper));
        }
        for request in [
            "{}",
            r#"{"gilt":{"grain_version":1}}"#,
            r#"{"gilt":{"grain_version":2},"camera":{"diffusion_filter":{"active":true}}}"#,
            r#"{"gilt":{"grain_version":2},"enlarger":{"diffusion_filter":{"active":true}}}"#,
            r#"{"gilt":{"grain_version":2},"film_render":{"grain":{"active":false}}}"#,
            r#"{"gilt":{"grain_version":2},"film_render":{"grain":{"density_min":[0,0,0]}}}"#,
            r#"{"gilt":{"grain_version":2},"camera":{"film_format_mm":24}}"#,
            r#"{"gilt":{"grain_version":2},"film_render":{"development_stops":1}}"#,
            r#"{"gilt":{"grain_version":2},"camera":{"film_format_mm":8}}"#,
        ] {
            assert!(!admit(request, 448, 448, film, paper), "{request}");
        }
        for (stock, output) in [
            ("unknown", paper),
            (film, "unknown"),
            ("kodak_doublex", paper),
        ] {
            assert!(!admit(v2, 448, 448, stock, output));
        }
        for (stock, output, request) in [
            ("kodak_ektar_100", paper, v2),
            (film, "kodak_2383", v2),
            (
                "kodak_portra_800_push2",
                "",
                r#"{"gilt":{"grain_version":2,"lab_scan":true}}"#,
            ),
            ("kodak_doublex", "kodak_2302", v2),
            (
                film,
                paper,
                r#"{
                "gilt":{"grain_version":2,"expired_years":10,"bleach_bypass":0.35,"auto_latitude":true,"edge_label":"GILT 200"},
                "scanner":{"lens_blur":1,"unsharp_mask":[1,0.4],"white_correction":false,"black_correction":true},
                "enlarger":{"preflash_exposure":0.2,"preflash_y_filter_shift":3,"preflash_m_filter_shift":-1,"print_exposure":1.1},
                "settings":{"neutral_print_filters_from_database":false},
                "film_render":{"density_curve_gamma":1.1},
                "print_render":{"density_curve_gamma":0.9,"density_curves_morph":{"active":true,"gamma_factor_red":1.1}}
            }"#,
            ),
        ] {
            assert_eq!(
                admit(request, 2048, 2048, stock, output),
                active,
                "{stock} {output}"
            );
        }
        assert!(!super::super::lut_policy::qualified(
            film,
            paper,
            &serde_json::json!({
                "gilt":{"grain_version":2},"scanner":{"unverified_control":true}
            })
        ));
    }
}
