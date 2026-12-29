use super::*;
use crate::{SpektraExportOptions, SpektraRawOptions, spektra_render_export_file};
use mobile::{PLATFORM_RAW_LINEAR, write_photo_file as encode};
use std::{ffi::CString, fs};

// Single-part EXR: parallel workers can emit tiles in any order.
// Compare every attribute (name, type and raw value), not tile offsets.
fn exr_attributes(mut bytes: &[u8]) -> Vec<&[u8]> {
    let mut attributes = vec![&bytes[..8]]; // magic and version
    bytes = &bytes[8..];
    while bytes[0] != 0 {
        let start = bytes;
        for _ in 0..2 {
            let end = bytes.iter().position(|&b| b == 0).unwrap();
            bytes = &bytes[end + 1..];
        }
        let len = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        bytes = &bytes[4 + len..];
        attributes.push(&start[..start.len() - bytes.len()]);
    }
    attributes.sort_unstable();
    attributes
}

#[test]
fn neutral_export_matches_linear_file_including_tags() -> Result<()> {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let dir = std::env::temp_dir().join(format!("gilt-direct-test-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let input = dir.join("input.rgba");
    let linear = dir.join("linear.rgba");
    let mut bytes = Vec::new();
    bytes.extend(73u32.to_le_bytes());
    bytes.extend(41u32.to_le_bytes());
    for i in 0..(73 * 41) {
        let x = (i % 73) as f32 / 64.0;
        for c in [x, 0.25, 0.1 + x * 0.5, 1.] {
            bytes.extend(c.to_le_bytes());
        }
    }
    fs::write(&input, bytes)?;
    let options = SpektraRawOptions {
        input_format: PLATFORM_RAW_LINEAR,
        max_long_edge: 0,
        linear_output: 1,
        video_aspect: 0.,
        preview_aspect: 0.,
        strength: 1.,
        grain: 0.36,
        halation: 0.018333334,
        native_raw_baseline_ev: 0.,
        grain_seed: 124816,
    };
    let film = "kodak_portra_400";
    let paper = "kodak_portra_endura";
    let recipe = r#"{"camera":{"auto_exposure":false},"io":{"output_color_space":"Display P3"}}"#;
    assert!(
        mobile::render_photo(
            RenderRequest {
                input: &input,
                output: &linear,
                data_dir: &data,
                film,
                print_stock: Some(paper),
                json: recipe,
                options,
                locked_ev: Some(0.),
                encoding: None,
                trial: false,
                scratch_dir: None,
                available_memory_bytes: None,
            },
            None
        )
        .is_ok()
    );
    for (suffix, depth, space, encoded) in [
        ("jpeg", 8, "sRGB", true),
        ("jpeg", 8, "Display P3", true),
        ("tiff", 16, "Adobe RGB (1998)", true),
        ("png", 16, "ProPhoto RGB", false),
        ("exr", 32, "Rec. 2020", false),
    ] {
        let output = dir.join(format!("result.{suffix}"));
        encode(&linear, &output, depth, space, encoded)?;
        let expected = fs::read(&output)?;
        let reference = spektrafilm_io::raster::read_raster(&output)?;
        fs::remove_file(&output)?;
        let [src, dest, dir, stock, print, config, space] = [
            input.to_str().unwrap(),
            output.to_str().unwrap(),
            data.to_str().unwrap(),
            film,
            paper,
            recipe,
            space,
        ]
        .map(|s| CString::new(s).unwrap());
        let mut dims = [0; 2];
        let sink = SpektraExportOptions {
            space: space.as_ptr(),
            depth,
            encoded: u8::from(encoded),
            dimensions: dims.as_mut_ptr(),
        };
        let mut msg = [0; 512];
        let code = unsafe {
            spektra_render_export_file(
                src.as_ptr(),
                dest.as_ptr(),
                dir.as_ptr(),
                stock.as_ptr(),
                print.as_ptr(),
                config.as_ptr(),
                options,
                0.,
                sink,
                msg.as_mut_ptr(),
                msg.len(),
            )
        };
        assert_eq!(code, 0, "{:?}", unsafe { CStr::from_ptr(msg.as_ptr()) });
        assert_eq!(dims, [73, 41]);
        let actual = fs::read(&output)?;
        // EXIF DateTime and the ICC creation time are written at encode
        // time. PNG also compresses the ICC bytes. A second boundary can
        // change the container without changing a single pixel or tag policy.
        if suffix == "exr" {
            assert_eq!(exr_attributes(&expected), exr_attributes(&actual));
        }
        let value = spektrafilm_io::raster::read_raster(&output)?;
        assert!(reference.color.is_some());
        assert_eq!(reference.color, value.color);
        assert_eq!(reference.image.width, value.image.width);
        assert_eq!(reference.image.height, value.image.height);
        assert!(
            reference.image.data.iter().map(|x| x.to_bits()).eq(value
                .image
                .data
                .iter()
                .map(|x| x.to_bits())),
            "{suffix} pixels"
        );
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}
