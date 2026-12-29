//! DNG 1.6, chapters 5 and 7. OpcodeList2 runs on the linear, zero-based
//! ActiveArea image, before demosaic. Rawler keeps the full sensor buffer.
use std::ops::Range;

use anyhow::{Result, ensure};
use rawler::{
    RawImage, RawImageData,
    decoders::{FormatHint, WellKnownIFD},
    formats::tiff::{IFD, Value},
    imgop::{Dim2, Rect},
    rawimage::{BlackLevel, WhiteLevel},
    rawsource::RawSource,
    tags::{DngTag, TiffCommonTag},
};
use rayon::prelude::*;

/// Return true only if we replaced RawDevelop's Rescale step.
pub(crate) fn apply(source: &RawSource, raw: &mut RawImage, area: Rect) -> Result<bool> {
    if raw.cpp != 1 {
        return Ok(false);
    }
    // Reuse the decoder's II/MM TIFF traversal of IFD0 and SubIFDs. Raw
    // selects the exact non-preview IFD from which raw_image read the CFA.
    let decoder = rawler::get_decoder(source)?;
    if decoder.format_hint() != FormatHint::DNG {
        return Ok(false);
    }
    let Some(ifd) = decoder.ifd(WellKnownIFD::Raw)? else {
        return Ok(false);
    };
    let photometric = ifd
        .get_entry(TiffCommonTag::PhotometricInt)
        .and_then(|entry| entry.get_u32(0).ok().flatten());
    if photometric != Some(32803) {
        return Ok(false);
    }
    let Some(Value::Undefined(bytes) | Value::Byte(bytes)) =
        ifd.get_entry(DngTag::OpcodeList2).map(|e| &e.value)
    else {
        return Ok(false);
    };
    // Validate the entire list before touching any pixels. Applying a subset
    // of the four phase maps can introduce a severe colour cast.
    let Some(maps) = parse_list(bytes, area.d) else {
        tracing::warn!("ignoring invalid or unsupported DNG OpcodeList2");
        return Ok(false);
    };
    if maps.is_empty() {
        return Ok(false);
    }
    let levels = Levels::new(raw, &ifd, area.d)?;
    let width = raw.width;
    let len = match &raw.data {
        RawImageData::Integer(values) => values.len(),
        RawImageData::Float(values) => values.len(),
    };
    ensure!(
        width.checked_mul(raw.height) == Some(len),
        "invalid CFA data length"
    );
    let mut samples = match &mut raw.data {
        RawImageData::Integer(values) => rawler::imgop::convert_to_f32_unscaled(values),
        RawImageData::Float(values) => std::mem::take(values),
    };
    let [left, top, right, bottom] = area.as_ltrb();
    samples[top * width..bottom * width]
        .par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            let row = &mut row[left..right];
            levels.normalize(y, row);
            for map in &maps {
                map.apply_row(y, row);
            }
        });
    raw.data = RawImageData::Float(samples);
    raw.blacklevel = BlackLevel::default();
    raw.whitelevel = WhiteLevel::new([1]);
    Ok(true)
}

// Rawler already applies LinearizationTable at decode time. Its CFA scaler
// assumes even 2x2 sensor coordinates and doesn't clip above white. DNG uses
// an ActiveArea-relative black pattern and one scale per sample plane.
struct Levels {
    black: Vec<f32>,
    repeat: Dim2,
    horizontal: Vec<f32>,
    vertical: Vec<f32>,
    scale: f32,
}

impl Levels {
    fn new(raw: &RawImage, ifd: &IFD, dim: Dim2) -> Result<Self> {
        fn deltas(ifd: &IFD, tag: DngTag, length: usize) -> Result<Vec<f32>> {
            let Some(entry) = ifd.get_entry(tag) else {
                return Ok(vec![0.0; length]);
            };
            let Value::SRational(values) = &entry.value else {
                anyhow::bail!("invalid DNG black level delta type");
            };
            ensure!(
                values.len() == length && values.iter().all(|v| v.d != 0),
                "invalid DNG black level deltas"
            );
            Ok(values.iter().map(|v| v.n as f32 / v.d as f32).collect())
        }

        let repeat = Dim2::new(raw.blacklevel.width, raw.blacklevel.height);
        let black = raw.blacklevel.as_vec();
        ensure!(
            !repeat.is_empty()
                && repeat.w.checked_mul(repeat.h) == Some(black.len())
                && black.iter().all(|b| b.is_finite()),
            "invalid DNG black level"
        );
        let horizontal = deltas(ifd, DngTag::BlackLevelDeltaH, dim.w)?;
        let vertical = deltas(ifd, DngTag::BlackLevelDeltaV, dim.h)?;
        // The maximum of base[y,x] + V[y] + H[x] is separable within
        // each repetition phase. Avoid another pass over the sensor.
        let maxima = |values: &[f32], period: usize| {
            let mut peaks = vec![f32::NEG_INFINITY; period];
            for (i, &v) in values.iter().enumerate() {
                peaks[i % period] = peaks[i % period].max(v);
            }
            peaks
        };
        let dx = maxima(&horizontal, repeat.w);
        let dy = maxima(&vertical, repeat.h);
        let max_black = black
            .iter()
            .enumerate()
            .map(|(i, b)| b + dx[i % repeat.w] + dy[i / repeat.w])
            .fold(f32::NEG_INFINITY, f32::max);
        let [white] = raw.whitelevel.0.as_slice() else {
            anyhow::bail!("expected one DNG CFA white level");
        };
        let range = *white as f32 - max_black;
        ensure!(range.is_finite() && range > 0.0, "invalid DNG white level");
        Ok(Self {
            black,
            repeat,
            horizontal,
            vertical,
            scale: range.recip(),
        })
    }

    fn normalize(&self, y: usize, row: &mut [f32]) {
        let start = y % self.repeat.h * self.repeat.w;
        let pattern = &self.black[start..start + self.repeat.w];
        let dy = self.vertical[y];
        for ((sample, dx), b) in row
            .iter_mut()
            .zip(&self.horizontal)
            .zip(pattern.iter().cycle())
        {
            // max also maps NaN float input to black.
            let signal = (*sample - (b + dx + dy)).max(0.0);
            *sample = (signal * self.scale).min(1.0);
        }
    }
}

struct BigEndian<'a>(&'a [u8]);

impl<'a> BigEndian<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }

    fn long(&mut self) -> Option<usize> {
        Some(u32::from_be_bytes(self.take(4)?.try_into().ok()?) as usize)
    }

    fn double(&mut self) -> Option<f64> {
        let value = f64::from_be_bytes(self.take(8)?.try_into().ok()?);
        value.is_finite().then_some(value)
    }
}

fn parse_list(bytes: &[u8], dim: Dim2) -> Option<Vec<GainMap>> {
    let mut list = BigEndian(bytes);
    let count = list.long()?;
    if count > list.0.len() / 16 {
        return None;
    }
    let mut maps = Vec::new();
    let mut remaining = 16 * 1024 * 1024_usize;
    for _ in 0..count {
        let id = list.long()?;
        let version = list.long()?;
        let flags = list.long()?;
        let size = list.long()?;
        let params = list.take(size)?;
        if id != 9 || !(0x0103_0000..=0x0106_0000).contains(&version) {
            if flags & 1 == 0 {
                return None; // Cannot safely execute around an unknown required opcode.
            }
            continue;
        }
        // Bound both the aggregate grid storage and the number of passes
        // that a list of tiny, overlapping opcodes can request on mobile.
        remaining = remaining.checked_sub(size)?;
        if maps.len() >= 64 {
            return None;
        }
        maps.push(GainMap::parse(BigEndian(params), dim)?);
    }
    list.0.is_empty().then_some(maps)
}

struct Axis {
    points: usize,
    spacing: f64,
    origin: f64,
    size: usize,
}

impl Axis {
    fn new(points: usize, spacing: f64, origin: f64, size: usize) -> Option<Self> {
        if points == 0 || size == 0 || spacing < 0.0 || (points > 1 && spacing == 0.0) {
            return None;
        }
        Some(Self {
            points,
            spacing,
            origin,
            size,
        })
    }

    fn position(&self, pixel: usize) -> (usize, f32) {
        if self.points == 1 {
            return (0, 0.0);
        }
        // Adobe DNG SDK dng_gain_map_interpolator samples pixel centres.
        // The opcode rectangle and pitches only select which pixels to write.
        let unit = (pixel as f64 + 0.5) / self.size as f64;
        let index = ((unit - self.origin) / self.spacing).clamp(0.0, (self.points - 1) as f64);
        (index as usize, index.fract() as f32)
    }
}

// Columns in a span share two adjacent grid columns. Precompute horizontal
// fractions once, then only interpolate two endpoints vertically per span.
struct Span {
    column: usize,
    weights: Range<usize>,
}

struct GainMap {
    rows: Range<usize>,
    left: usize,
    row_pitch: usize,
    col_pitch: usize,
    vertical: Axis,
    width: usize,
    grid: Vec<f32>,
    spans: Vec<Span>,
    weights: Vec<f32>,
}

impl GainMap {
    fn parse(mut data: BigEndian<'_>, dim: Dim2) -> Option<Self> {
        let top = data.long()?;
        let left = data.long()?;
        let bottom = data.long()?;
        let right = data.long()?;
        let plane = data.long()?;
        let planes = data.long()?;
        let row_pitch = data.long()?;
        let col_pitch = data.long()?;
        let height = data.long()?;
        let width = data.long()?;
        let spacing_v = data.double()?;
        let spacing_h = data.double()?;
        let vertical = Axis::new(height, spacing_v, data.double()?, dim.h)?;
        let horizontal = Axis::new(width, spacing_h, data.double()?, dim.w)?;
        let map_planes = data.long()?;
        // A CFA has one sample plane. Bayer colours are selected by pitch.
        if top >= bottom
            || bottom > dim.h
            || left >= right
            || right > dim.w
            || plane != 0
            || planes != 1
            || row_pitch == 0
            || col_pitch == 0
            || map_planes == 0
        {
            return None;
        }
        let points = height.checked_mul(width)?;
        let size = points.checked_mul(map_planes)?.checked_mul(4)?;
        if size != data.0.len() {
            return None;
        }
        let mut grid = Vec::with_capacity(points);
        for (i, bytes) in data.0.chunks_exact(4).enumerate() {
            let gain = f32::from_be_bytes(bytes.try_into().ok()?);
            if !gain.is_finite() || gain <= 0.0 {
                return None;
            }
            if i % map_planes == 0 {
                grid.push(gain);
            }
        }

        let mut spans: Vec<Span> = Vec::new();
        let mut weights = Vec::with_capacity((right - left).div_ceil(col_pitch));
        for x in (left..right).step_by(col_pitch) {
            let (column, fraction) = horizontal.position(x);
            if let Some(span) = spans.last_mut().filter(|span| span.column == column) {
                span.weights.end += 1;
            } else {
                spans.push(Span {
                    column,
                    weights: weights.len()..weights.len() + 1,
                });
            }
            weights.push(fraction);
        }
        Some(Self {
            rows: top..bottom,
            left,
            row_pitch,
            col_pitch,
            vertical,
            width,
            grid,
            spans,
            weights,
        })
    }

    fn apply_row(&self, y: usize, row: &mut [f32]) {
        if !self.rows.contains(&y) || (y - self.rows.start) % self.row_pitch != 0 {
            return;
        }
        let (iy, fy) = self.vertical.position(y);
        let next = (iy + 1).min(self.vertical.points - 1);
        let interpolate = |x| {
            let a = self.grid[iy * self.width + x];
            let b = self.grid[next * self.width + x];
            a + (b - a) * fy
        };
        for span in &self.spans {
            let base = interpolate(span.column);
            let delta = interpolate((span.column + 1).min(self.width - 1)) - base;
            let start = self.left + span.weights.start * self.col_pitch;
            let weights = &self.weights[span.weights.clone()];
            let mut apply = |pitch| {
                for (pixel, &fx) in row[start..].iter_mut().step_by(pitch).zip(weights) {
                    // DNG clips after EACH opcode, including overlapping maps.
                    *pixel = (*pixel * (base + delta * fx)).min(1.0);
                }
            };
            // Give the vectorizer constant strides for full-plane and Bayer maps.
            match self.col_pitch {
                1 => apply(1),
                2 => apply(2),
                pitch => apply(pitch),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rawler::{
        CFA,
        decoders::Camera,
        imgop::Point,
        rawimage::{CFAConfig, RawPhotometricInterpretation},
    };

    fn opcode(fields: [u32; 10], geometry: [f64; 4], planes: u32, gains: &[f32]) -> Vec<u8> {
        let size = 76 + 4 * gains.len() as u32;
        [9, 0x0103_0000, 1, size]
            .into_iter()
            .chain(fields)
            .flat_map(u32::to_be_bytes)
            .chain(geometry.into_iter().flat_map(f64::to_be_bytes))
            .chain(planes.to_be_bytes())
            .chain(gains.iter().copied().flat_map(f32::to_be_bytes))
            .collect()
    }

    fn constant(gain: f32) -> Vec<u8> {
        opcode([0, 0, 4, 4, 0, 1, 1, 1, 1, 1], [1., 1., 0., 0.], 1, &[gain])
    }

    fn list(ops: &[Vec<u8>]) -> Vec<u8> {
        let mut bytes = (ops.len() as u32).to_be_bytes().to_vec();
        bytes.extend(ops.iter().flatten());
        bytes
    }

    // Minimal TIFF directories for rawler's real DNG IFD selection. The
    // preview is IFD0 in the SubIFD case. Opcode bytes are always big-endian.
    fn dng(le: bool, sub: bool, bytes: Option<&[u8]>) -> RawSource {
        let short = |v: u16| if le { v.to_le_bytes() } else { v.to_be_bytes() };
        let long = |v: u32| if le { v.to_le_bytes() } else { v.to_be_bytes() };
        let entry = |tag, kind, count, value: [u8; 4]| {
            [short(tag).as_slice(), &short(kind), &long(count), &value].concat()
        };
        let inline = |value| [short(value)[0], short(value)[1], 0, 0];
        let mut buf = if le { b"II" } else { b"MM" }.to_vec();
        buf.extend(short(42));
        buf.extend(long(8));
        let version = entry(50706, 1, 4, [1, 4, 0, 0]);
        if sub {
            buf.extend(short(5));
            buf.extend(entry(254, 4, 1, long(1)));
            buf.extend(entry(259, 3, 1, inline(1)));
            buf.extend(entry(262, 3, 1, inline(2)));
            buf.extend(entry(330, 4, 1, long(74)));
            buf.extend(&version);
            buf.extend(long(0));
        }
        buf.extend(short(2 + u16::from(!sub) + u16::from(bytes.is_some())));
        buf.extend(entry(259, 3, 1, inline(1)));
        buf.extend(entry(262, 3, 1, inline(32803)));
        if !sub {
            buf.extend(version);
        }
        if let Some(bytes) = bytes {
            buf.extend(entry(51009, 7, bytes.len() as u32, long(256)));
        }
        buf.extend(long(0));
        buf.resize(256, 0);
        buf.extend(bytes.unwrap_or_default());
        RawSource::new_from_slice(&buf)
    }

    fn sensor() -> (RawImage, Rect) {
        let camera = Camera {
            cfa: CFA::new("BGGR"),
            ..Camera::default()
        };
        let cfa = CFAConfig::new_from_camera(&camera);
        let raw = RawImage::new_with_data(
            camera,
            RawImageData::Integer(vec![65; 36]),
            6,
            6,
            1,
            [1.; 4],
            RawPhotometricInterpretation::Cfa(cfa),
            Some(BlackLevel::new(&[64u16], 1, 1, 1)),
            Some(WhiteLevel::new([80])),
            false,
        );
        (raw, Rect::new(Point::new(1, 1), Dim2::new(4, 4)))
    }

    #[test]
    fn big_endian_grid_uses_pixel_centers_and_replicates_edges() {
        let bytes = list(&[opcode(
            [0, 0, 4, 4, 0, 1, 1, 1, 2, 2],
            [0.5, 0.5, 0.375, 0.125],
            2,
            &[1., 12., 3., 12., 5., 12., 9., 12.],
        )]);
        for (le, sub) in [(true, false), (false, false), (true, true), (false, true)] {
            let (mut raw, area) = sensor();
            assert!(apply(&dng(le, sub, Some(&bytes)), &mut raw, area).unwrap());
            let RawImageData::Float(pixels) = raw.data else {
                panic!()
            };
            let expected = [
                [1., 2., 3., 3.],
                [1., 2., 3., 3.],
                [3., 4.5, 6., 6.],
                [5., 7., 9., 9.],
            ];
            for (i, value) in pixels.into_iter().enumerate() {
                let (y, x) = (i / 6, i % 6);
                if (1..5).contains(&x) && (1..5).contains(&y) {
                    assert_eq!(value, expected[y - 1][x - 1] / 16.);
                } else {
                    assert_eq!(value, 65.);
                }
            }
        }
    }

    #[test]
    fn independent_bggr_phases_follow_active_area_even_at_odd_sensor_offset() {
        let ops: Vec<_> = [3, 1, 2, 0]
            .into_iter()
            .map(|i| {
                opcode(
                    [i / 2, i % 2, 4, 4, 0, 1, 2, 2, 1, 1],
                    [1., 1., 0., 0.],
                    1,
                    &[1. + i as f32],
                )
            })
            .collect();
        let (mut raw, area) = sensor();
        assert!(apply(&dng(true, false, Some(&list(&ops))), &mut raw, area).unwrap());
        let RawImageData::Float(pixels) = raw.data else {
            panic!()
        };
        for y in 0..4 {
            for x in 0..4 {
                let i = (y % 2 * 2 + x % 2) as f32;
                assert_eq!(pixels[(y + 1) * 6 + x + 1], (1. + i) / 16.);
            }
        }
    }

    #[test]
    fn black_deltas_and_pattern_share_one_cfa_plane_scale() {
        use rawler::formats::tiff::{Entry, SRational};
        let (mut raw, area) = sensor();
        raw.blacklevel = BlackLevel::new(&[60u16, 62, 63, 64], 2, 2, 1);
        raw.whitelevel = WhiteLevel::new([83]);
        let mut ifd = IFD::default();
        for (tag, values) in [
            (DngTag::BlackLevelDeltaH, [4, 0, -1, 1]),
            (DngTag::BlackLevelDeltaV, [2, 0, -2, -1]),
        ] {
            let tag = u16::from(tag);
            let value = Value::SRational(values.map(|n| SRational::new(n, 1)).into());
            ifd.entries.insert(
                tag,
                Entry {
                    tag,
                    value,
                    embedded: None,
                },
            );
        }
        // Peak black is 63 + 4 + 0 at (x=0, y=1), hence scale 1/16.
        let levels = Levels::new(&raw, &ifd, area.d).unwrap();
        let mut row = [68.; 4];
        levels.normalize(0, &mut row);
        assert_eq!(row, [2., 4., 7., 3.].map(|v| v / 16.));
    }

    #[test]
    fn pitches_select_pixels_without_changing_grid_coordinates() {
        let bytes = list(&[opcode(
            [1, 1, 4, 4, 0, 1, 2, 2, 2, 2],
            [1., 1., 0., 0.],
            1,
            &[1., 3., 5., 7.],
        )]);
        let maps = parse_list(&bytes, Dim2::new(4, 4)).unwrap();
        let mut row = [0.125; 4];
        maps[0].apply_row(1, &mut row);
        assert_eq!(row, [0.125, 3.25 / 8., 0.125, 4.25 / 8.]);
    }

    #[test]
    fn float_input_and_ordered_clipping_with_optional_opcode() {
        let mut unknown = constant(3.);
        unknown[3] = 77;
        let bytes = list(&[constant(2.), unknown, constant(0.5)]);
        let (mut raw, area) = sensor();
        let mut values = vec![76.; 36];
        values[7..11].copy_from_slice(&[f32::NAN, 60., 66., 100.]);
        raw.data = RawImageData::Float(values);
        assert!(apply(&dng(true, false, Some(&bytes)), &mut raw, area).unwrap());
        assert_eq!(raw.whitelevel.0, [1]);
        assert_eq!(raw.blacklevel.as_vec(), [0.]);
        let RawImageData::Float(pixels) = raw.data else {
            panic!()
        };
        assert_eq!(pixels[7..11], [0., 0., 0.125, 0.5]);
        assert_eq!(pixels[13], 0.5);
    }

    #[test]
    fn missing_unrelated_or_incomplete_list_leaves_integer_data_and_levels_alone() {
        let mut other = constant(5.);
        other[3] = 10;
        let optional = list(&[other.clone()]);
        other[11] = 0;
        let required = list(&[constant(2.), other]);
        let invalid = list(&[constant(2.), constant(f32::NAN)]);
        for bytes in [
            None,
            Some(optional.as_slice()),
            Some(&required),
            Some(&invalid),
        ] {
            let (mut raw, area) = sensor();
            assert!(!apply(&dng(true, false, bytes), &mut raw, area).unwrap());
            assert_eq!(raw.pixels_u16(), &[65; 36]);
            assert_eq!(raw.blacklevel.as_vec(), [64.]);
            assert_eq!(raw.whitelevel.0, [80]);
        }
    }

    #[test]
    fn rejects_truncation_overflow_invalid_geometry_and_gains() {
        let dim = Dim2::new(4, 4);
        let valid = list(&[constant(2.)]);
        for end in 0..valid.len() {
            assert!(parse_list(&valid[..end], dim).is_none());
        }
        for (offset, bad) in [
            (0, u32::MAX),
            (16, u32::MAX),
            (20, 4),
            (32, 5),
            (36, 1),
            (40, 0),
            (44, 0),
            (48, 0),
            (52, 0),
            (56, u32::MAX),
            (92, 0),
        ] {
            let mut bytes = valid.clone();
            bytes[offset..offset + 4].copy_from_slice(&bad.to_be_bytes());
            assert!(parse_list(&bytes, dim).is_none(), "offset {offset}");
        }
        for offset in [60, 68, 76, 84] {
            let mut bytes = valid.clone();
            bytes[offset..offset + 8].copy_from_slice(&f64::NAN.to_be_bytes());
            assert!(parse_list(&bytes, dim).is_none());
        }
        for gain in [0., -1., f32::INFINITY, f32::NAN] {
            assert!(parse_list(&list(&[constant(gain)]), dim).is_none());
        }
    }
}
