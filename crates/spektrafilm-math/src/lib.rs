pub mod colorspace;
pub mod fft_conv;
pub mod gaussian;
pub mod grain_rng;
pub mod image;
pub mod interp;
pub mod lut;
pub mod npy;
pub mod numpy_rng;
pub mod pchip3d;
pub mod precision;
pub mod resize;
pub mod spectral;
pub mod stats;
pub mod vforce;

pub use precision::Scalar;

/// Optional synchronous, per-trial compute. Only completed finite outputs are accepted.
pub mod preview {
    pub trait Compute: Sync {
        /// Discard this trial and rerender the original input on the CPU.
        fn reject(&self) {}

        fn run(
            &self,
            name: &'static str,
            source: &'static str,
            count: usize,
            inputs: &[&[f32]],
            output: &mut [f32],
        ) -> bool;
    }
}
