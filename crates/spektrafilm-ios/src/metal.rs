//! Native Metal is optional. The serial lock protects only the single queue,
//! not CPU stages. Any error poisons the entire candidate, never the CPU engine.
use rayon::prelude::*;
use spektrafilm_math::{image::ImageBuf, preview::Compute};
use std::sync::{
    Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering::SeqCst},
};

static QUEUE: Mutex<()> = Mutex::new(());
static GENERATION: AtomicU64 = AtomicU64::new(0);
static SUCCESS: AtomicU64 = AtomicU64::new(0);
static FAILURE: AtomicU64 = AtomicU64::new(0);

#[cfg(any(target_os = "macos", target_os = "ios"))]
unsafe extern "C" {
    fn gilt_metal_run(
        name: *const std::ffi::c_char,
        source: *const std::ffi::c_char,
        count: usize,
        n: usize,
        inputs: *const *const f32,
        sizes: *const usize,
        output: *mut f32,
        length: usize,
    ) -> bool;
    fn gilt_metal_clear();
    fn gilt_metal_stats(stats: *mut u64);
}

#[repr(C)]
pub struct TrialStats {
    successful_trials: u64,
    failed_trials: u64,
    native: [u64; 6],
}

#[unsafe(no_mangle)]
pub extern "C" fn spektra_trial_stats() -> TrialStats {
    let _guard = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    #[allow(unused_mut)]
    let mut native = [0; 6];
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    // SAFETY: the queue is locked and the caller owns all six words.
    unsafe {
        gilt_metal_stats(native.as_mut_ptr())
    };
    TrialStats {
        successful_trials: SUCCESS.load(SeqCst),
        failed_trials: FAILURE.load(SeqCst),
        native,
    }
}

pub(super) fn release() {
    let _guard = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    GENERATION.fetch_add(1, SeqCst);
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    // SAFETY: dispatches are synchronous and serialized by QUEUE.
    unsafe {
        gilt_metal_clear()
    };
}

pub(super) struct Trial {
    epoch: u64,
    rejected: AtomicBool,
    calls: AtomicU64,
}

impl Trial {
    pub(super) fn new() -> Self {
        Self {
            epoch: GENERATION.load(SeqCst),
            rejected: AtomicBool::new(false),
            calls: AtomicU64::new(0),
        }
    }

    fn valid(&self) -> bool {
        self.epoch == GENERATION.load(SeqCst) && !self.rejected.load(SeqCst)
    }

    pub(super) fn attempt(
        &self,
        render: impl FnOnce(&dyn Compute) -> anyhow::Result<ImageBuf>,
    ) -> Option<ImageBuf> {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| render(self)))
            .ok()
            .and_then(Result::ok)
            .filter(|out| {
                self.valid()
                    && self.calls.load(SeqCst) > 0
                    && out.data.par_iter().all(|x| x.is_finite())
            });
        if result.is_some() {
            SUCCESS.fetch_add(1, SeqCst);
        } else {
            FAILURE.fetch_add(1, SeqCst);
        }
        result
    }
}

impl Compute for Trial {
    fn reject(&self) {
        self.rejected.store(true, SeqCst);
    }

    fn run(
        &self,
        name: &'static str,
        source: &'static str,
        count: usize,
        inputs: &[&[f32]],
        output: &mut [f32],
    ) -> bool {
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            let _ = (name, source, count, inputs, output);
            false
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            use std::{ffi::CString, mem::size_of_val};
            if !(1..=3 * 2048 * 2048).contains(&count)
                || output.is_empty()
                || inputs.iter().any(|x| x.is_empty())
            {
                return false;
            }
            let (Ok(name), Ok(source)) = (CString::new(name), CString::new(source)) else {
                return false;
            };
            let pointers: Vec<_> = inputs.iter().map(|x| x.as_ptr()).collect();
            let sizes: Vec<_> = inputs.iter().map(|x| size_of_val(*x)).collect();
            {
                let _guard = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                if !self.valid() {
                    return false;
                }
                #[cfg(all(feature = "stage2a-audit", target_os = "macos"))]
                if std::env::var("GILT_FAIL_DISPATCH")
                    .ok()
                    .and_then(|s| s.parse::<u64>().ok())
                    == Some(self.calls.load(SeqCst) + 1)
                {
                    return false;
                }
                // SAFETY: all spans are live for the synchronous call, output has
                // exclusive ownership and the byte sizes match the input slices.
                if !unsafe {
                    gilt_metal_run(
                        name.as_ptr(),
                        source.as_ptr(),
                        count,
                        inputs.len(),
                        pointers.as_ptr(),
                        sizes.as_ptr(),
                        output.as_mut_ptr(),
                        size_of_val(output),
                    )
                } {
                    return false;
                }
                self.calls.fetch_add(1, SeqCst);
            }
            output.par_iter().all(|v| v.is_finite())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_partial_or_nonfinite_candidates_survive() {
        let job = Trial::new();
        job.calls.store(1, SeqCst);
        let mut bad = ImageBuf::new(1, 1);
        bad.data[1] = spektrafilm_math::Scalar::NAN;
        assert!(job.attempt(|_| Ok(bad)).is_none());
        assert!(
            job.attempt(|gpu| {
                gpu.reject();
                Ok(ImageBuf::new(1, 1))
            })
            .is_none()
        );
        let stale = Trial::new();
        stale.calls.store(1, SeqCst);
        release();
        assert!(!stale.valid());
        assert!(stale.attempt(|_| Ok(ImageBuf::new(1, 1))).is_none());
    }
}
