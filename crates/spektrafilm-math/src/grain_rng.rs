//! Independent pixel streams for grain version 2. No image/stripe dimensions,
//! scheduling state, or previously sampled densities participate in the key.
//! Philox4x32-10 uses integer arithmetic only. A WGSL implementation can form
//! the high product from four 16-bit partial products and their carries.

/// Domain codes are part of the recipe's v2 sampling contract.
#[derive(Clone, Copy)]
#[repr(u32)]
pub enum Field {
    Emulsion = 0,
    Aggregate = 1,
    Clump = 2,
}

#[inline]
fn unit(word: u32) -> f64 {
    (f64::from(word) + 0.5) / 4294967296.0
}

#[inline]
fn log_factorial(k: f64) -> f64 {
    // k is already a nonnegative, integral PTRS proposal. This read-only
    // 32 KiB table uses the same libm call as the uncached path.
    const LIMIT: usize = 4096;
    if k < LIMIT as f64 {
        static LOG: std::sync::LazyLock<Box<[f64]>> =
            std::sync::LazyLock::new(|| (1..=LIMIT).map(|i| libm::lgamma(i as f64)).collect());
        LOG[k as usize]
    } else {
        libm::lgamma(k + 1.0)
    }
}

#[inline]
fn philox(mut c: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let a = u64::from(c[0]) * 0xd251_1f53;
        let b = u64::from(c[2]) * 0xcd9e_8d57;
        c = [
            (b >> 32) as u32 ^ c[1] ^ key[0],
            b as u32,
            (a >> 32) as u32 ^ c[3] ^ key[1],
            a as u32,
        ];
        key[0] = key[0].wrapping_add(0x9e37_79b9);
        key[1] = key[1].wrapping_add(0xbb67_ae85);
    }
    c
}

/// Stack-local cursor. Each rejection advances only this pixel's counter.
pub struct PixelRng {
    counter: [u32; 4],
    key: [u32; 2],
    words: [u32; 4],
    next: usize,
}

impl PixelRng {
    #[inline]
    pub fn new(seed: u32, x: u32, y: u32, channel: usize, layer: u32, field: Field) -> Self {
        debug_assert!(channel < 3);
        Self {
            counter: [x, y, layer, 0],
            key: [seed, (field as u32) * 4 + channel as u32],
            words: [0; 4],
            next: 4,
        }
    }

    #[inline]
    fn open_unit(&mut self) -> f64 {
        if self.next == 4 {
            self.words = philox(self.counter, self.key);
            self.counter[3] = self.counter[3].wrapping_add(1);
            self.next = 0;
        }
        let word = self.words[self.next];
        self.next += 1;
        unit(word)
    }

    #[inline]
    pub fn normal(self) -> f64 {
        // Box-Muller, used only by the physical log-normal clumping model.
        let [u, v, _, _] = philox(self.counter, self.key);
        (-2.0 * unit(u).ln()).sqrt() * (std::f64::consts::TAU * unit(v)).cos()
    }

    #[inline]
    pub fn poisson(mut self, mean: f64) -> f64 {
        if !mean.is_finite() || mean <= 0.0 {
            return 0.0;
        }
        if mean < 10.0 {
            let threshold = (-mean).exp();
            let mut count = 0;
            let mut product = self.open_unit();
            while product > threshold {
                product *= self.open_unit();
                count += 1;
            }
            return f64::from(count);
        }

        // Hörmann transformed rejection with squeeze (PTRS). Use f64 for the
        // integral count so fine-grain, high-exposure rates cannot wrap u64.
        let b = 0.931 + 2.53 * mean.sqrt();
        let a = -0.059 + 0.02483 * b;
        let v_r = 0.9277 - 3.6224 / (b - 2.0);
        loop {
            // PTRS always consumes pairs. Generate the block once and use
            // the second pair only if the first proposal is rejected.
            let [u0, v0, u1, v1] = philox(self.counter, self.key);
            self.counter[3] = self.counter[3].wrapping_add(1);
            for (x, y) in [(u0, v0), (u1, v1)] {
                let u = unit(x) - 0.5;
                let v = unit(y);
                let us = 0.5 - u.abs();
                let k = ((2.0 * a / us + b) * u + mean + 0.43).floor();
                if us >= 0.07 && v <= v_r {
                    return k;
                }
                if k < 0.0 || (us < 0.013 && v > us) {
                    continue;
                }
                let log_mass = if mean < 1e6 || k < 10.0 {
                    -mean + k * mean.ln() - log_factorial(k)
                } else {
                    // Avoid subtracting two O(mean * log(mean)) quantities when
                    // relative grain is small. Stirling remainder through k^-5.
                    let z = k.recip();
                    let remainder = z * (1.0 / 12.0 - z * z * (1.0 / 360.0 - z * z / 1260.0));
                    (k - mean) + k * ((mean - k) / k).ln_1p()
                        - 0.5 * (std::f64::consts::TAU * k).ln()
                        - remainder
                };
                let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
                if (v * inv_alpha / (a / (us * us) + b)).ln() <= log_mass {
                    return k;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_vectors_and_counter_layout() {
        // Standard Philox4x32-10 test vectors and the last 8K pixel.
        assert_eq!(
            philox([0; 4], [0; 2]),
            [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
        );
        assert_eq!(
            philox([u32::MAX; 4], [u32::MAX; 2]),
            [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]
        );
        let mut rng = PixelRng::new(124816, 8063, 6047, 2, 7, Field::Aggregate);
        let expected: [u32; 8] = [
            0x39fa169a, 0xcde327b2, 0x0eb9fd5f, 0x7d212ecb, 0xdb0f926f, 0xa6e09c4b, 0x663d86f0,
            0x3484f117,
        ];
        for word in expected {
            assert_eq!(rng.open_unit() * 4294967296.0, f64::from(word) + 0.5);
        }
    }

    #[test]
    fn stage_2a_sequences_replay_across_sampling_and_table_boundaries() {
        for (mean, expected) in [
            (0.01, 0x352c1e85f0858b23),
            (0.125, 0x72154e175bb8ed8c),
            (1.0, 0x6e49a696f9094663),
            (9.999, 0x35beac30492765ef),
            (10.0, 0x42c48538033e3370),
            (12.0, 0xa149b6b651b6a6d4),
            (35.0, 0xda380f19d6a78c1a),
            (511.0, 0x18672268483291d9),
            (4095.0, 0x431b0adf23e27ae6),
            (1e5, 0x98a94a06ab6f8f94),
            (1e6, 0xd2451ee08d7e6a2e),
            (1e11, 0x829263e6a7b9aa8a),
        ] {
            let mut tag = 0xcbf29ce484222325u64;
            for i in 0..8192 {
                let rng = PixelRng::new(124816, i % 128, i / 128, 1, 2, Field::Emulsion);
                tag = (tag ^ rng.poisson(mean) as u64).wrapping_mul(0x100000001b3);
            }
            assert_eq!(tag, expected, "mean={mean}");
        }
    }

    #[test]
    fn discrete_poisson_moments_and_zero_mass_across_sampling_boundaries() {
        const N: u32 = 131072;
        for mean in [0.05, 0.5, 2.8, 9.99, 10.0, 12.0, 335.0, 1e6, 1e11] {
            let mut moments = [0.0; 2];
            let mut zeros = 0;
            for i in 0..N {
                let sample =
                    PixelRng::new(124816, i % 512, i / 512, 1, 2, Field::Emulsion).poisson(mean);
                assert!(sample >= 0.0 && sample.fract() == 0.0);
                zeros += u32::from(sample == 0.0);
                let z = (sample - mean) / mean.sqrt();
                moments[0] += z;
                moments[1] += z * z;
            }
            let [bias, second] = moments.map(|x| x / f64::from(N));
            let ratio = second - bias * bias;
            assert!(bias.abs() < 0.02, "{mean} -> bias {bias}");
            assert!(
                (ratio - 1.0).abs() < 0.03,
                "{mean} -> variance ratio {ratio}"
            );
            assert!((f64::from(zeros) / f64::from(N) - (-mean).exp()).abs() < 0.006);
        }
    }
}
