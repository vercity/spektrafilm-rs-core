//! Short-lived scan handle, shared immutable table. Only the CPU strip
//! executor opts in. The calibration cache owns the LRU and eviction epoch.
use super::{Kind, N_H, N_L, OutputGamutCompress, RgbSpace, Space};
use crate::{calibration::LutSession, params::RuntimeParams};
use rayon::prelude::*;
use std::sync::Arc;

type Pixel = [f32; 3];
const EDGE: usize = 65;
const COUNT: usize = EDGE * EDGE * EDGE;
const KEY_BYTES: usize = 128 + N_L * N_H * size_of::<f64>();

pub(crate) struct ScanLut {
    values: Vec<Pixel>,
}

/// Charge the resident table and key, plus one transient key during a
/// warm lookup. Arc, path and LRU metadata fit in the existing reserve.
pub fn cam16_scan_bytes(p: &RuntimeParams) -> u64 {
    if cfg!(feature = "precision-f64")
        || p.film_render.grain.grain_version != 2
        || p.io.output_gamut_compress.algorithm != "cam16ucs"
        || !matches!(
            RgbSpace::from_name(&p.io.output_color_space),
            Some(RgbSpace::Srgb | RgbSpace::DisplayP3)
        )
    {
        return 0;
    }
    (COUNT * size_of::<Pixel>() + 2 * KEY_BYTES) as u64
}

impl OutputGamutCompress {
    // Key the resolved compressor, not the spelling of the UI controls.
    // Include every f64 bit of Cmax, never an address or a lossy fingerprint.
    fn scan_key(&self) -> Vec<u8> {
        let mut key = Vec::with_capacity(KEY_BYTES);
        key.extend_from_slice(b"cam65-v1");
        key.extend_from_slice(&(self.target as u64).to_le_bytes());
        key.extend_from_slice(&u64::from(self.lightness.is_some()).to_le_bytes());
        let (a, b, c) = self.knee;
        let (d, e, f) = self.lightness.unwrap_or_default();
        for v in self
            .cam16_white
            .adaptation
            .into_iter()
            .chain([
                self.cam16_white.response,
                a,
                b,
                c,
                d,
                e,
                f,
                self.l_white,
                self.l_min,
                self.l_max,
            ])
            .chain(self.cmax.iter().copied())
        {
            key.extend_from_slice(&v.to_le_bytes());
        }
        debug_assert_eq!(key.len(), KEY_BYTES);
        key
    }

    pub(crate) fn scan_table(
        &self,
        p: &RuntimeParams,
        session: &LutSession,
        metal: bool,
    ) -> Option<Arc<ScanLut>> {
        if metal
            || cam16_scan_bytes(p) == 0
            || self.kind != Kind::Perceptual(Space::Cam16ucs)
            || !matches!(self.target, RgbSpace::Srgb | RgbSpace::DisplayP3)
            || self.cmax.len() != N_L * N_H
        {
            return None;
        }
        session.cam16(|| self.scan_key(), || ScanLut::build(self))
    }
}

impl ScanLut {
    pub(crate) fn bytes(&self) -> usize {
        self.values.capacity() * size_of::<Pixel>()
    }

    fn build(gamut: &OutputGamutCompress) -> Result<Self, ()> {
        let values: Vec<Pixel> = (0..COUNT)
            .into_par_iter()
            .map(|i| {
                let rgb =
                    [i / (EDGE * EDGE), i / EDGE % EDGE, i % EDGE].map(|v| (v * v) as f64 / 4096.);
                gamut.compress_scan(rgb).map(|x| x as f32)
            })
            .collect();
        if !values.iter().flatten().all(|v| v.is_finite()) {
            return Err(());
        }
        Ok(Self { values })
    }

    #[inline]
    fn cell(rgb: Pixel) -> Option<(usize, Pixel)> {
        // Check *before* sqrt or conversion. NaN must miss, as must a
        // single ULP outside the cube. Keep the black singularity exact.
        if !rgb.iter().all(|x| (0.0..=1.0).contains(x)) {
            return None;
        }
        let [r, g, b] = rgb;
        let hi = r.max(g).max(b);
        // Scanner unsharp masking can amplify small chroma-knee errors
        // in saturated shadows even when the raw interpolant is close.
        if hi <= 1. / 256. || r.min(g).min(b) < 0.20 * hi {
            return None;
        }
        // sqrt selects the cell. Interpolate in linear RGB, so even the
        // first interval reproduces an identity transform without bias.
        let scaled = rgb.map(|v| v * 4096.);
        let [r, g, b] = scaled.map(|v| {
            let k = (v.sqrt() as usize).min(EDGE - 2);
            k - usize::from(v < (k * k) as f32)
        });
        let w = std::array::from_fn(|ch| {
            let k = [r, g, b][ch];
            (scaled[ch] - (k * k) as f32) / (2 * k + 1) as f32
        });
        Some(((r * EDGE + g) * EDGE + b, w))
    }

    #[inline]
    fn interpolate(&self, base: usize, [x, y, z]: Pixel) -> Pixel {
        // Descending fraction order selects one of six tetrahedra.
        // Walk its four vertices along the corresponding lattice strides.
        let (mut a, mut b, mut c) = ((x, EDGE * EDGE), (y, EDGE), (z, 1));
        if a.0 < b.0 {
            std::mem::swap(&mut a, &mut b)
        }
        if b.0 < c.0 {
            std::mem::swap(&mut b, &mut c)
        }
        if a.0 < b.0 {
            std::mem::swap(&mut a, &mut b)
        }
        let [p, q, r, s] = [
            base,
            base + a.1,
            base + a.1 + b.1,
            base + EDGE * EDGE + EDGE + 1,
        ]
        .map(|j| self.values[j]);
        std::array::from_fn(|k| {
            p[k] + a.0 * (q[k] - p[k]) + b.0 * (r[k] - q[k]) + c.0 * (s[k] - r[k])
        })
    }

    #[inline]
    pub(crate) fn sample(&self, gamut: &OutputGamutCompress, rgb: Pixel) -> Pixel {
        match Self::cell(rgb) {
            Some((base, w)) => self.interpolate(base, w),
            None => gamut.compress_scan(rgb.map(f64::from)).map(|x| x as f32),
        }
    }
}

#[cfg(all(test, not(feature = "precision-f64")))]
mod tests {
    use super::*;
    use crate::calibration::CalibrationCache;

    fn setup(space: &str) -> (RuntimeParams, OutputGamutCompress) {
        let mut p = RuntimeParams::default();
        p.film_render.grain.grain_version = 2;
        p.io.output_color_space = space.into();
        let g = OutputGamutCompress::build(&p.io.output_gamut_compress, space);
        (p, g)
    }

    #[test]
    fn one_ulp_outside_and_singularities_are_never_clamped() {
        let (_, g) = setup("sRGB");
        let table = ScanLut::build(&g).unwrap();
        let check = |rgb| {
            assert!(ScanLut::cell(rgb).is_none());
            let exact = g
                .compress_scan(rgb.map(f64::from))
                .map(|v| (v as f32).to_bits());
            assert_eq!(table.sample(&g, rgb).map(f32::to_bits), exact);
        };
        for x in [
            -f32::from_bits(1),
            -0.01,
            f32::from_bits(1f32.to_bits() + 1),
            1.2,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            for ch in 0..3 {
                let mut rgb = [0.25; 3];
                rgb[ch] = x;
                check(rgb);
            }
        }
        for rgb in [
            [0.; 3],
            [1e-12; 3],
            [1. / 256.; 3],
            [0.005, 0.008, 0.10],
            [0., 0.4, 1.],
        ] {
            check(rgb);
        }
        // Upper endpoint is the last interval at weight one. Just below
        // each node, a rounded sqrt must never lead to extrapolation.
        assert_eq!(ScanLut::cell([1.; 3]).unwrap().1, [1.; 3]);
        for j in 5..=64 {
            let x = (j * j) as f32 / 4096.;
            for v in [x, f32::from_bits(x.to_bits() - 1)] {
                let (idx, w) = ScanLut::cell([v; 3]).unwrap();
                assert!(
                    idx + EDGE * EDGE + EDGE + 1 < COUNT
                        && w.iter().all(|v| (0.0..=1.).contains(v))
                );
                assert!(
                    (table.sample(&g, [v; 3])[0] - g.compress_scan([v as f64; 3])[0] as f32).abs()
                        < 1e-5
                );
            }
        }
    }

    #[test]
    fn full_key_and_mode_guards() {
        let (mut p, g) = setup("sRGB");
        let cache = CalibrationCache::new(24 << 20);
        let session = LutSession::new(&cache.request(), std::path::Path::new("."));
        let key = g.scan_key();
        assert_eq!(key.len(), KEY_BYTES);
        assert_eq!(cam16_scan_bytes(&p), 4_033_036);
        for i in 0..16 {
            let mut alt = g.clone();
            let change = |v: &mut f64| *v = f64::from_bits(v.to_bits() ^ 1);
            match i {
                0..=2 => change(&mut alt.cam16_white.adaptation[i]),
                3 => change(&mut alt.cam16_white.response),
                4 => change(&mut alt.knee.0),
                5 => change(&mut alt.knee.1),
                6 => change(&mut alt.knee.2),
                7 => change(&mut alt.lightness.as_mut().unwrap().0),
                8 => change(&mut alt.lightness.as_mut().unwrap().1),
                9 => change(&mut alt.lightness.as_mut().unwrap().2),
                10 => alt.lightness = None,
                11 => change(&mut alt.l_white),
                12 => change(&mut alt.l_min),
                13 => change(&mut alt.l_max),
                14 => change(Arc::make_mut(&mut alt.cmax).last_mut().unwrap()),
                _ => alt.target = RgbSpace::DisplayP3,
            }
            assert!(key != alt.scan_key(), "dependency {i}");
        }
        assert!(g.scan_table(&p, &session, true).is_none());
        assert!(
            OutputGamutCompress::identity()
                .scan_table(&p, &session, false)
                .is_none()
        );
        for version in [0, 1, 3] {
            p.film_render.grain.grain_version = version;
            assert!(g.scan_table(&p, &session, false).is_none());
            assert_eq!(cam16_scan_bytes(&p), 0);
        }
        p.film_render.grain.grain_version = 2;
        p.io.output_color_space = "other".into();
        assert_eq!(cam16_scan_bytes(&p), 0);
        p.io.output_color_space = "sRGB".into();
        for method in ["off", "aces_rgc", "oklch", "jzazbz"] {
            p.io.output_gamut_compress.algorithm = method.into();
            assert_eq!(cam16_scan_bytes(&p), 0);
        }
    }

    #[test]
    fn reuse_is_bounded_by_cache_epoch_and_budget() {
        let (p, g) = setup("sRGB");
        let (q, h) = setup("Display P3");
        let session =
            |cache: &CalibrationCache| LutSession::new(&cache.request(), std::path::Path::new("."));
        let a = |s: &LutSession| g.scan_table(&p, s, false).unwrap();
        let b = |s: &LutSession| h.scan_table(&q, s, false).unwrap();
        let cache = CalibrationCache::new(24 << 20);
        let old = session(&cache);
        let first = a(&old);
        assert_eq!(first.bytes(), 3_295_500);
        assert!(!Arc::ptr_eq(&first, &b(&old)));
        assert!(Arc::ptr_eq(&first, &a(&session(&cache))));
        cache.clear();
        let stale = a(&old);
        let fresh = session(&cache);
        let (l, r) = rayon::join(|| a(&fresh), || a(&fresh));
        assert!(Arc::ptr_eq(&l, &r));
        assert!(!Arc::ptr_eq(&first, &l) && !Arc::ptr_eq(&stale, &l));
        let tiny = session(&CalibrationCache::new(first.bytes() + KEY_BYTES - 1));
        assert!(!Arc::ptr_eq(&a(&tiny), &a(&tiny)));
        let small = session(&CalibrationCache::new(4 << 20));
        let keep = a(&small);
        assert!(Arc::ptr_eq(&keep, &a(&small)));
        drop(b(&small));
        assert!(!Arc::ptr_eq(&keep, &a(&small)));
    }
}
