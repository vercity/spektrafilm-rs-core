//! Final file encoding is shared with the desktop CLI, including ICC profiles and EXR chromaticities.
use std::path::Path;

use anyhow::{Result, ensure};
use spektrafilm_io::raster::{ColorTransform, RasterColor, RasterWriteOptions, write_raster};

pub fn encode(input: &Path, output: &Path, depth: u8, space: &str, encoded: bool) -> Result<()> {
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
