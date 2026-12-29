//! Darkroom-only CAM16-UCS scan pass. Keep the f64 gamut boundary shared with
//! the reference and only convert it to Metal's f32 format for this dispatch.

use super::*;
use rayon::prelude::*;
use spektrafilm_math::{colorspace::mat3_mul3_f64, image::ImageBuf, preview::Compute};

impl OutputGamutCompress {
    pub(crate) fn try_metal(&self, rgb: &mut ImageBuf, gpu: &dyn Compute) -> bool {
        let count = rgb.pixel_count();
        let valid_knee = |(t, limit, power): (f64, f64, f64)| {
            t >= 0. && t < limit && limit.is_finite() && power > 0. && power.is_finite()
        };
        if self.kind != Kind::Perceptual(Space::Cam16ucs)
            || self.cmax.len() != N_L * N_H
            || !valid_knee(self.knee)
            || self.lightness.is_some_and(|k| !valid_knee(k))
            || rgb.width.max(rgb.height) > 2048
            || count == 0
            || rgb.data.len() != 3 * count
        {
            return false;
        }

        // Compose RGB ↔ adapted cones once in double precision. The factor of
        // 100 in XYZ cancels the division by 100 in the response function.
        let mut forward = mat3_mul3_f64(&CAM16_M16, &self.target.to_xyz());
        let mut inverse = mat3_mul3_f64(&self.target.from_xyz(), &CAM16_M16I);
        for (i, adapt) in self.cam16_white.adaptation.iter().enumerate() {
            let gain = adapt * CAM16_F_L;
            for j in 0..3 {
                forward[i][j] *= gain;
                inverse[j][i] /= gain;
            }
        }
        let scale = (1.64 - 0.29f64.powf(CAM16_N)).powf(0.73) * CAM16_F_L.powf(0.25);
        let light = self.lightness.unwrap_or((0., 0., 0.));
        // Match Cam16Params (scalar fields and row-major matrices without padding).
        let mut params = [0f32; 37];
        params[..19].copy_from_slice(&[
            count as f32,
            N_L as f32,
            N_H as f32,
            self.cam16_white.response as f32,
            self.l_min as f32,
            self.l_max as f32,
            self.l_white as f32,
            scale as f32,
            self.knee.0 as f32,
            self.knee.1 as f32,
            self.knee.2 as f32,
            light.0 as f32,
            light.1 as f32,
            light.2 as f32,
            (CAM16_C * CAM16_Z) as f32,
            CAM16_N_BB as f32,
            UCS_C1 as f32,
            UCS_C2 as f32,
            ((50000. / 13.) * CAM16_N_C * CAM16_N_CB * 0.25) as f32,
        ]);
        for (dst, value) in params[19..]
            .iter_mut()
            .zip([forward, inverse].into_iter().flatten().flatten())
        {
            *dst = value as f32;
        }
        let cmax: Vec<_> = self.cmax.iter().map(|v| *v as f32).collect();
        let mut output = vec![0.0; rgb.data.len()];
        if !gpu.run(
            "scan_cam16",
            include_str!("metal.metal"),
            count,
            &[&rgb.data, &params, &cmax],
            &mut output,
        ) {
            return false;
        }

        // Signed/undefined chroma uses the exact CPU conversion. Dispatch and
        // repairs are transactional so the caller can always replay on the CPU.
        if !output
            .par_chunks_exact_mut(3)
            .enumerate()
            .all(|(i, pixel)| {
                if pixel[0] == f32::MAX {
                    let src = &rgb.data[3 * i..];
                    let exact = self.compress_scan([src[0] as f64, src[1] as f64, src[2] as f64]);
                    pixel.copy_from_slice(&exact.map(|v| v as f32));
                    return pixel.iter().all(|v| v.is_finite());
                }
                true
            })
        {
            return false;
        }
        rgb.data = output;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mock(bool);
    impl Compute for Mock {
        fn run(
            &self,
            name: &'static str,
            _: &'static str,
            n: usize,
            inputs: &[&[f32]],
            output: &mut [f32],
        ) -> bool {
            assert_eq!(name, "scan_cam16");
            assert_eq!(inputs[1].len(), 37);
            assert_eq!(&inputs[1][..3], &[n as f32, N_L as f32, N_H as f32]);
            assert_eq!(inputs[2].len(), N_L * N_H);
            output.fill(f32::MAX);
            output[..3].copy_from_slice(&[0.2, 0.4, 0.6]);
            self.0
        }
    }

    #[test]
    fn repairs_only_marked_pixels_and_rejects_partial_results() {
        let comp = OutputGamutCompress::build(&OutputGamutCompressParams::default(), "sRGB");
        let mut image = ImageBuf::from_data(2, 1, vec![0.3, 0.1, 0.2, -0.25, -0.5, -0.125]);
        let original = image.data.clone();
        assert!(!comp.try_metal(&mut image, &Mock(false)));
        assert_eq!(image.data, original);
        assert!(comp.try_metal(&mut image, &Mock(true)));
        assert_eq!(image.get(0, 0), [0.2, 0.4, 0.6]);
        assert_eq!(
            image.get(1, 0),
            comp.compress_scan([-0.25, -0.5, -0.125]).map(|v| v as f32)
        );
        assert!(!comp.try_metal(&mut ImageBuf::new(1, 2049), &Mock(true)));
        assert!(!OutputGamutCompress::identity().try_metal(&mut image, &Mock(true)));
    }
}
