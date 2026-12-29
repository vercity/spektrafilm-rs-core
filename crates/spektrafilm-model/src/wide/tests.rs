use super::*;
use spektrafilm_math::gaussian::{
    exponential_filter_channel_reflect, gaussian_blur_channel_reflect_in_place,
};

fn field(n: usize) -> Vec<Scalar> {
    (0..n)
        .map(|i| ((i * 731 + 994) % 983) as Scalar / 761.)
        .collect()
}

#[test]
fn full_scale_matches_reference_bit_for_bit() {
    for (w, h) in [(1, 1), (3, 2), (273, 73)] {
        let original = field((w * h) as usize);
        for sigma in [0., 0.166, 0.167, 1.23, 2.999, 3., 7.125, 31.99] {
            let mut actual = original.clone();
            let mut expected = original.clone();
            gaussian(&mut actual, w, h, sigma);
            gaussian_blur_channel_reflect_in_place(&mut expected, w, h, from_f32(sigma));
            assert_eq!(actual, expected, "sigma={sigma}");
        }
    }
}

#[test]
fn inhibitor_mixture_and_zero_core_follow_reference() {
    let (w, h) = (95, 37);
    let original = field((w * h) as usize);
    for (core, tail, amount) in [
        (0., 100., 1.),
        (0.5, 0., 0.5),
        (1.2, 5.4, 0.06),
        (9., 10., 1.),
        (3., 5., 0.),
    ] {
        let mut actual = original.clone();
        let mut expected = original.clone();
        inhibit(&mut actual, w, h, core, tail, amount);
        if core > 0. {
            let tails = exponential_filter_channel_reflect(&original, w, h, tail.into());
            gaussian_blur_channel_reflect_in_place(&mut expected, w, h, from_f32(core));
            let k = from_f64(amount);
            for (value, t) in expected.iter_mut().zip(tails) {
                *value = (1. - k) * *value + k * t;
            }
        }
        assert_eq!(actual, expected);
    }
}

#[test]
fn scatter_and_bounces_preserve_per_channel_order() {
    let (w, h) = (77, 49);
    let radii = [65., 0., 45.];
    let weights = [0.31, 0.1, 0.012];
    let core = [2.2, 2., 1.6];
    let tail = [9.3, 9.7, 9.1];
    let mixture = [0.78, 0.65, 0.67];
    for (renorm, scatter) in [(true, 1.), (false, 0.628), (false, 0.)] {
        let mut input = ImageBuf::from_data(w, h, field((w * h * 3) as usize));
        let expected = crate::diffusion::apply_halation_um(
            &input,
            7.4,
            scatter,
            1.,
            core,
            tail,
            mixture,
            0.9,
            1.3,
            weights,
            radii,
            4,
            0.5,
            renorm,
            &spektrafilm_gpu::cpu_backend::CpuBackend,
        );
        halation(
            &mut input, 7.4, scatter, 1., core, tail, mixture, 0.9, 1.3, weights, radii, 4, 0.5,
            renorm,
        );
        assert_eq!(input.data, expected.data);
    }
}

#[test]
fn eight_k_step_and_flat_are_stable_at_every_format() {
    // A narrow horizontal strip exercises a full-width 8K recursive sweep.
    // Include the largest allowed DIR tail and sixth halation bounce.
    let (w, h) = (8064, 13);
    let edge: Vec<_> = (0..w * h)
        .map(|i| if i % w < w / 2 { 0. } else { 1. })
        .collect();
    for mm in [8., 16., 35., 56.] {
        let pixels_per_um = w as f32 / (1000. * mm);
        for um in [2.7684 * 200., 2.7684 * 400., 150. * 4. * 6f32.sqrt()] {
            let sigma = um * pixels_per_um;
            let mut result = edge.clone();
            gaussian(&mut result, w, h, sigma);
            assert!(
                result.iter().all(|&v| (-0.0005..=1.0005).contains(&v)),
                "sigma={sigma}"
            );
            assert!(
                result[..w as usize]
                    .windows(2)
                    .all(|p| p[1] >= p[0] - 0.0001),
                "sigma={sigma}"
            );
            let mut flat = vec![0.18; result.len()];
            gaussian(&mut flat, w, h, sigma);
            assert!(
                flat.iter().all(|&v| (v - 0.18).abs() < 1e-5),
                "sigma={sigma}"
            );
        }
    }
}

#[test]
fn pyramid_keeps_replicated_edge_seed_and_is_thread_independent() {
    let (w, h) = (743, 379);
    let mut input = field((w * h) as usize);
    for row in input.chunks_mut(w as usize) {
        row[0] = 3.;
    }
    input[..w as usize].fill(0.015);
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut plane = input.clone();
                gaussian(&mut plane, w, h, 32.);
                plane
            })
    };
    let serial = run(1);
    assert_eq!(serial, run(4));
    let mut reference = input;
    gaussian_blur_channel_reflect_in_place(&mut reference, w, h, 32.);
    let error = serial
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0., Scalar::max);
    assert!(error < 0.01, "maximum border difference={error}");
}
