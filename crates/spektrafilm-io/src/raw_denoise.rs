//! Guided chroma filtering in linear AP0, after demosaic, lens and WB.
//! Never called on the default development path.
use rawler::{
    decoders::{RawDecodeParams, WellKnownIFD},
    formats::tiff::Value,
    rawsource::RawSource,
    tags::{DngTag, ExifTag},
};
use rayon::prelude::*;
use spektrafilm_math::{
    colorspace::ACES_TO_XYZ_F64,
    image::ImageBuf,
    precision::{Scalar, from_f64, to_f64},
};

#[derive(Clone, Copy, Debug)]
struct Noise {
    shot: Scalar,
    read: Scalar,
}

impl Noise {
    fn from_pairs(values: &[f64]) -> Option<Self> {
        if values.is_empty()
            || values.len() % 2 != 0
            || !values.iter().all(|v| (0.0..=1.0).contains(v))
        {
            return None;
        }
        // The camera primaries have already been mixed into AP0. Average
        // plane variances, rather than treating the sensor as AP0 RGB.
        let count = (values.len() / 2) as f64;
        let mean = |i| from_f64(values.chunks_exact(2).map(|pair| pair[i]).sum::<f64>() / count);
        Some(Self {
            shot: mean(0),
            read: mean(1),
        })
    }

    fn estimate(iso: u32) -> Self {
        // Conservative mobile fallback: S=0.0016 at ISO 3200, read rms
        // proportional to gain. Cap extrapolation beyond ISO 6400.
        let shot = from_f64(f64::from(iso.min(6400)) * 5e-7);
        Self {
            shot,
            read: shot * shot * 0.1,
        }
    }

    fn read(source: &RawSource) -> Option<Self> {
        let decoder = rawler::get_decoder(source).ok()?;
        let raw = decoder.ifd(WellKnownIFD::Raw).ok().flatten();
        if let Some(Value::Double(pairs)) = raw
            .as_ref()
            .and_then(|ifd| ifd.get_entry(DngTag::NoiseProfile))
            .map(|entry| &entry.value)
            && let Some(noise) = Self::from_pairs(pairs)
        {
            return Some(noise);
        }
        // Some phones put ISO directly in the sensor IFD instead of Exif.
        for ifd in [
            decoder.ifd(WellKnownIFD::Exif).ok().flatten(),
            raw,
            decoder.ifd(WellKnownIFD::Root).ok().flatten(),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(iso) = ifd
                .get_entry(ExifTag::ISOSpeedRatings)
                .and_then(|e| e.get_u32(0).ok().flatten())
                .filter(|&v| v > 0)
            {
                return Some(Self::estimate(iso));
            }
        }
        let exif = decoder
            .raw_metadata(source, &RawDecodeParams::default())
            .ok()?
            .exif;
        exif.iso_speed_ratings
            .map(u32::from)
            .or(exif.iso_speed)
            .map(Self::estimate)
    }

    fn strength(self) -> Scalar {
        let t = ((self.shot - 0.00015) / 0.00135).clamp(0., 1.);
        t * t * (3. - 2. * t)
    }
}

pub(crate) fn apply(source: &RawSource, image: &mut ImageBuf) {
    if let Some(noise) = Noise::read(source) {
        filter(image, noise);
    }
}

const RADIUS: usize = 4;
const TAPS: usize = 2 * RADIUS + 1;
const STRIP: usize = 128;
const Y: [f64; 3] = ACES_TO_XYZ_F64[1];

#[derive(Clone, Copy, Default)]
struct Pixel {
    y: Scalar,
    rg: Scalar,
    by: Scalar,
}

impl Pixel {
    #[inline]
    fn new(rgb: &[Scalar]) -> Self {
        let (r, g, b) = (rgb[0], rgb[1], rgb[2]);
        Self {
            y: Y[0] as Scalar * r + Y[1] as Scalar * g + Y[2] as Scalar * b,
            rg: r - g,
            by: b - (r + g) * 0.5,
        }
    }

    #[inline]
    fn apply_chroma(self, rgb: &mut [Scalar], strength: Scalar) {
        // Change only the two opponent coordinates. Solve Y·Δrgb = 0
        // using the *stored* R and B deltas to avoid accumulating roundoff.
        let old = Self::new(rgb);
        let drg = strength * (self.rg - old.rg);
        let dbg = strength * (self.by - old.by) + drg * 0.5;
        let dg = -(Y[0] as Scalar * drg + Y[2] as Scalar * dbg);
        let r = rgb[0] + (drg + dg);
        let b = rgb[2] + (dbg + dg);
        let correction = Y[0] * (to_f64(r) - to_f64(rgb[0])) + Y[2] * (to_f64(b) - to_f64(rgb[2]));
        let g = from_f64(to_f64(rgb[1]) - correction / Y[1]);

        // Preserve the meter's AP0 dot product rounded to image precision.
        // If G rounding crossed a bin, use the finer Y step of the blue
        // component. Keep the original triplet if neither is representable.
        let target =
            from_f64(Y[0] * to_f64(rgb[0]) + Y[1] * to_f64(rgb[1]) + Y[2] * to_f64(rgb[2]));
        let rg = Y[0] * to_f64(r) + Y[1] * to_f64(g);
        let b = if from_f64(rg + Y[2] * to_f64(b)) == target {
            b
        } else {
            from_f64((to_f64(target) - rg) / Y[2])
        };
        let exact = from_f64(rg + Y[2] * to_f64(b)) == target;
        rgb[0] = if exact { r } else { rgb[0] };
        rgb[1] = if exact { g } else { rgb[1] };
        rgb[2] = if exact { b } else { rgb[2] };
    }
}

#[inline(always)]
fn bilateral(samples: [Pixel; TAPS], noise: Noise) -> Pixel {
    let p = samples[RADIUS];
    let variance = noise.shot * p.y.max(0.) + noise.read;
    // Compact biweight kernel. A 6-sigma luminance step contributes
    // exactly zero. The weaker chroma gate protects isoluminant edges.
    let scale = (36. * variance).max(1e-12);
    let mut weight = scale * scale;
    let (mut rg, mut by) = (0., 0.);
    let mut add = |q: Pixel, spatial: Scalar| {
        let dy = q.y - p.y;
        let a = q.rg - p.rg;
        let b = q.by - p.by;
        let d2 = dy * dy + 0.125 * (a * a + b * b);
        let k = (scale - d2).max(0.);
        let w = k * k * spatial;
        weight += w;
        rg += w * a;
        by += w * b;
    };
    // Unroll the fixed spatial kernel so LLVM can vectorize across pixels.
    add(samples[0], 0.41);
    add(samples[1], 0.61);
    add(samples[2], 0.80);
    add(samples[3], 0.95);
    add(samples[5], 0.95);
    add(samples[6], 0.80);
    add(samples[7], 0.61);
    add(samples[8], 0.41);
    let inv = weight.recip();
    Pixel {
        y: p.y,
        rg: p.rg + rg * inv,
        by: p.by + by * inv,
    }
}

fn horizontal(src: &[Scalar], row: &mut [Pixel], dst: &mut [Pixel], noise: Noise) {
    for (p, rgb) in row[RADIUS..].iter_mut().zip(src.chunks_exact(3)) {
        *p = Pixel::new(rgb);
    }
    let left = row[RADIUS];
    let right = row[RADIUS + dst.len() - 1];
    row[..RADIUS].fill(left);
    row[RADIUS + dst.len()..].fill(right);
    for (out, window) in dst.iter_mut().zip(row.windows(TAPS)) {
        *out = bilateral(window.try_into().unwrap(), noise);
    }
}

fn filter(image: &mut ImageBuf, noise: Noise) {
    let strength = noise.strength();
    if strength == 0. || image.data.is_empty() {
        return;
    }
    let width = image.width as usize;
    let stride = 3 * width;
    let height = image.height as usize;
    // Snapshot just the shared borders before splitting into disjoint
    // strips. Each worker keeps only nine horizontally filtered rows.
    let borders: Vec<_> = (0..height.div_ceil(STRIP))
        .map(|i| {
            let start = i * STRIP;
            let end = (start + STRIP).min(height);
            let mut rows = Vec::with_capacity(2 * RADIUS * stride);
            for j in 0..2 * RADIUS {
                let y = if j < RADIUS {
                    (start + j).saturating_sub(RADIUS)
                } else {
                    (end + j - RADIUS).min(height - 1)
                };
                rows.extend_from_slice(&image.data[y * stride..(y + 1) * stride]);
            }
            rows
        })
        .collect();
    image
        .data
        .par_chunks_mut(STRIP * stride)
        .zip(borders)
        .for_each(|(strip, border)| {
            let mut row = vec![Pixel::default(); width + 2 * RADIUS];
            let mut ring: [Vec<Pixel>; TAPS] =
                std::array::from_fn(|_| vec![Pixel::default(); width]);
            let lines = strip.len() / stride;
            for i in 0..lines + 2 * RADIUS {
                let src = if i < RADIUS {
                    &border[i * stride..(i + 1) * stride]
                } else if i < lines + RADIUS {
                    let j = i - RADIUS;
                    &strip[j * stride..(j + 1) * stride]
                } else {
                    let j = i - lines;
                    &border[j * stride..(j + 1) * stride]
                };
                ring.rotate_left(1);
                horizontal(src, &mut row, &mut ring[TAPS - 1], noise);
                if i >= 2 * RADIUS {
                    let offset = (i - 2 * RADIUS) * stride;
                    let dst = &mut strip[offset..offset + stride];
                    // Reuse the input row so the vertical kernel can vectorize
                    // independently of the f64 luminance correction.
                    for (x, p) in row[..width].iter_mut().enumerate() {
                        let window = std::array::from_fn(|j| ring[j][x]);
                        *p = bilateral(window, noise);
                    }
                    for (p, rgb) in row.iter().zip(dst.chunks_exact_mut(3)) {
                        p.apply_chroma(rgb, strength);
                    }
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensor_subifd_takes_precedence_over_iso_and_preview() {
        // Little-endian TIFF with a quiet preview, a noisy CFA SubIFD,
        // and separate ISO metadata. No image data is needed for probing.
        let mut data = b"II*\0\x08\0\0\0".to_vec();
        let entry = |tag: u16, kind: u16, count: u32, value: u32| {
            [
                tag.to_le_bytes().as_slice(),
                &kind.to_le_bytes(),
                &count.to_le_bytes(),
                &value.to_le_bytes(),
            ]
            .concat()
        };
        data.extend(7u16.to_le_bytes());
        data.extend(entry(254, 4, 1, 1));
        data.extend(entry(259, 3, 1, 1));
        data.extend(entry(262, 3, 1, 2));
        data.extend(entry(330, 4, 1, 128));
        data.extend(entry(34665, 4, 1, 192));
        data.extend(entry(50706, 1, 4, 0x0401));
        data.extend(entry(51041, 12, 2, 224));
        data.resize(128, 0);
        data.extend(3u16.to_le_bytes());
        data.extend(entry(259, 3, 1, 1));
        data.extend(entry(262, 3, 1, 32803));
        data.extend(entry(51041, 12, 2, 240));
        data.resize(192, 0);
        data.extend(1u16.to_le_bytes());
        data.extend(entry(34855, 3, 1, 800));
        data.resize(240, 0);
        data.extend(0.002f64.to_le_bytes());
        data.extend(4e-7f64.to_le_bytes());
        let read = |data: &[u8]| Noise::read(&RawSource::new_from_slice(data)).unwrap();
        assert_eq!(read(&data).shot, from_f64(0.002));
        // Remove the sensor tag, leaving the preview profile in place.
        data[128] = 2;
        data[154..158].fill(0);
        assert_eq!(read(&data).shot, Noise::estimate(800).shot);
    }

    #[test]
    fn profile_and_iso_fallback_fade_to_a_true_no_op() {
        assert!(!crate::raw::DevelopOptions::default().chroma_denoise);
        for bad in [
            &[][..],
            &[1.],
            &[0.1, -0.1],
            &[f64::NAN, 0.],
            &[0., f64::INFINITY],
        ] {
            assert!(Noise::from_pairs(bad).is_none());
        }
        let profile = Noise::from_pairs(&[0.001, 0., 0.003, 8e-7]).unwrap();
        assert_eq!(profile.shot, from_f64(0.002));
        assert_eq!(profile.read, from_f64(4e-7));
        assert_eq!(profile.strength(), 1.);
        assert!((0.0..1.0).contains(&Noise::estimate(1200).strength()));
        let pixels = vec![0.1, -0.02, 0.05, 0.08, 0.03, 0.1];
        for noise in [
            Noise::estimate(200),
            Noise::from_pairs(&[0.000149, 1e-8]).unwrap(),
        ] {
            let mut image = ImageBuf::from_data(2, 1, pixels.clone());
            filter(&mut image, noise);
            assert_eq!(image.data, pixels);
        }
    }

    #[test]
    fn chroma_noise_falls_without_smoothing_luminance_or_crossing_edges() {
        let mut image = ImageBuf::new(25, STRIP as u32 + 1);
        for y in 0..image.height {
            for x in 0..image.width {
                let level = 0.03 + 0.004 * (x % 2) as Scalar;
                let noise = if (x + y) % 2 == 0 { 0.006 } else { -0.006 };
                image.set(
                    x,
                    y,
                    if x < 16 {
                        [level + noise, level, level - noise]
                    } else {
                        [1., 0.6, 0.]
                    },
                );
            }
        }
        let before = image.clone();
        filter(&mut image, Noise::estimate(3559));
        let luma = |p: &[Scalar]| Y[0] * to_f64(p[0]) + Y[1] * to_f64(p[1]) + Y[2] * to_f64(p[2]);
        for (a, b) in before.pixels().zip(image.pixels()) {
            assert_eq!(from_f64(luma(a)), from_f64(luma(b)));
            if a[0] == 1. {
                assert_eq!(a, b);
            } else {
                assert!((b[0] - b[2]).abs() < 0.006);
            }
        }
    }

    #[test]
    fn no_strip_seams_or_bleeding_at_equal_luminance() {
        let mut image = ImageBuf::new(2, 2 * STRIP as u32 + 2);
        let blue = [0.1, 0.1, 1.];
        let gray = [0.1 + 0.9 * Y[2] as Scalar; 3];
        for y in 0..image.height {
            image.set(0, y, gray);
            image.set(1, y, blue);
        }
        let before = image.clone();
        filter(&mut image, Noise::estimate(4000));
        assert_eq!(image.data, before.data);
        let mut single = ImageBuf::from_data(1, 1, blue.to_vec());
        filter(&mut single, Noise::estimate(4000));
        assert_eq!(single.data, blue);
    }
}
