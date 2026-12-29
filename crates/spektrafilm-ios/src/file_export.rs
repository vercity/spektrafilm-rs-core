//! Final file encoding is shared with the desktop CLI, including ICC profiles and EXR chromaticities.
use std::ffi::{CStr, c_char};
use std::panic::catch_unwind;
use std::path::Path;

use anyhow::{Result, ensure};
use spektrafilm_io::raster::{ColorTransform, RasterColor, RasterWriteOptions, write_raster};

fn encode(input: &Path, output: &Path, depth: u8, space: &str, encoded: bool) -> Result<()> {
    encode_image(
        super::read_linear_srgb(input)?,
        output,
        depth,
        space,
        encoded,
    )
}

/// Input and output colour transforms intentionally remain separate. In particular,
/// this preserves the same ICC, EXIF, linear transfer and quantization policy as the
/// two-call path (where additional capture metadata is applied by the Swift caller).
pub(super) fn encode_image(
    mut image: spektrafilm_math::image::ImageBuf,
    output: &Path,
    depth: u8,
    space: &str,
    encoded: bool,
) -> Result<()> {
    ensure!(
        image.data.iter().all(|v| v.is_finite()),
        "non-finite linear RAW sample"
    );
    let source = RasterColor::new("sRGB", false).expect("known working space");
    let target = RasterColor::new(space, encoded)
        .ok_or_else(|| anyhow::anyhow!("unsupported color space {space}"))?;
    ensure!(
        output.extension().and_then(|v| v.to_str()) != Some("exr") || !encoded,
        "OpenEXR requires linear RGB"
    );
    if source != target {
        ColorTransform::new(source, target).apply_image(&mut image);
    }
    write_raster(
        output,
        &image,
        &RasterWriteOptions {
            bit_depth: Some(depth),
            color_space: Some(space),
            cctf_encoding: encoded,
            source_metadata: None,
        },
    )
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
        encode(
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

#[cfg(test)]
mod tests {
    use super::*;
    use spektrafilm_io::raster::read_raster;
    use spektrafilm_math::precision::to_f64;
    use std::fs;

    #[test]
    fn tiff_strips_preserve_truncation_hdr_and_partial_tail() -> Result<()> {
        // Several complete strips and a short final strip at both depths.
        let (width, height) = (1003, 341);
        let mut image = spektrafilm_math::image::ImageBuf::new(width, height);
        for (i, sample) in image.data.iter_mut().enumerate() {
            *sample = ((i * 211 % 8191) as f32 - 1024.) / 4096.;
        }
        for depth in [16, 32] {
            let path = std::env::temp_dir()
                .join(format!("gilt-strips-{}-{depth}.tiff", std::process::id()));
            encode_image(image.clone(), &path, depth, "sRGB", false)?;
            let decoded = read_raster(&path)?;
            fs::remove_file(path)?;
            assert_eq!((decoded.image.width, decoded.image.height), (width, height));
            assert_eq!(decoded.image.data.len(), image.data.len());
            for (&v, &got) in image.data.iter().zip(&decoded.image.data) {
                let expected = if depth == 16 {
                    let integer = (f64::from(v).clamp(0., 1.) * 65535.) as u16;
                    (f64::from(integer) / 65535.) as f32
                } else {
                    v
                };
                assert_eq!(got.to_bits(), expected.to_bits());
            }
        }
        Ok(())
    }

    #[test]
    fn preserves_precision_and_tags_each_output() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("gilt-export-test-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let input = dir.join("source.rgba");
        let mut pixels = Vec::new();
        pixels.extend_from_slice(&1024_u32.to_le_bytes());
        pixels.extend_from_slice(&1_u32.to_le_bytes());
        for x in 0..1024 {
            let gray = (x as f32 + 0.5) / 1024.0;
            for v in [gray, gray, gray, 1.0_f32] {
                pixels.extend_from_slice(&v.to_le_bytes());
            }
        }
        fs::write(&input, pixels)?;
        for (suffix, depth) in [
            ("png", 16),
            ("tiff", 16),
            ("tiff", 32),
            ("exr", 16),
            ("exr", 32),
        ] {
            let path = dir.join(format!("gray-{depth}.{suffix}"));
            encode(&input, &path, depth, "Display P3", false)?;
            let image = read_raster(&path)?;
            assert_eq!(
                image.color,
                RasterColor::new("Display P3", false),
                "{suffix} {depth}"
            );
            let gray: Vec<_> = image
                .image
                .data
                .chunks_exact(3)
                .map(|v| to_f64(v[0]))
                .collect();
            assert!(
                gray.windows(2).all(|v| v[1] > v[0]),
                "{suffix} {depth} lost source levels"
            );
            assert!((gray[512] - 512.5 / 1024.0).abs() < 0.00026);
            fs::remove_file(&path)?;
        }
        let nonlinear = dir.join("encoded.png");
        encode(&input, &nonlinear, 16, "sRGB", true)?;
        let encoded = read_raster(&nonlinear)?;
        assert_eq!(encoded.color, RasterColor::new("sRGB", true));
        // A linear middle gray of 0.50049 is stored near 0.73568 after the sRGB transfer.
        assert!((to_f64(encoded.image.data[512 * 3]) - 0.73568).abs() < 0.0001);
        // Distinguish actual half and single precision, and exercise out-of-range linear values.
        let extended = [-0.125_f32, 0.500_021, 1.25];
        let mut samples = Vec::new();
        samples.extend_from_slice(&1_u32.to_le_bytes());
        samples.extend_from_slice(&1_u32.to_le_bytes());
        for sample in extended.into_iter().chain([1.0]) {
            samples.extend_from_slice(&sample.to_le_bytes());
        }
        fs::write(&input, samples)?;
        for (suffix, depth) in [("tiff", 32), ("exr", 32), ("exr", 16)] {
            let path = dir.join(format!("hdr-{depth}.{suffix}"));
            encode(&input, &path, depth, "sRGB", false)?;
            let rgba = read_raster(&path)?.image.data;
            assert_eq!(to_f64(rgba[0]), f64::from(extended[0]));
            assert_eq!(to_f64(rgba[2]), f64::from(extended[2]));
            assert_eq!(
                to_f64(rgba[1]),
                if depth == 16 {
                    0.5
                } else {
                    f64::from(extended[1])
                }
            );
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}

#[cfg(test)]
mod direct_tests {
    use super::*;
    use crate::{
        PLATFORM_RAW_LINEAR, SpektraExportOptions, SpektraRawOptions, render_photo,
        spektra_render_export_file,
    };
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
        let recipe =
            r#"{"camera":{"auto_exposure":false},"io":{"output_color_space":"Display P3"}}"#;
        assert!(
            render_photo(
                &input,
                &linear,
                &data,
                film,
                Some(paper),
                recipe,
                options,
                Some(0.),
                None,
                false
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
}
