//! Process-scoped calibration only. The request owns its profiles and parameters;
//! the shared store never holds capture data, file destinations or locked EVs.
use spektrafilm_core::calibration::{CalibrationCache, CalibrationRequest};

// Fits one 192²×81 f32 source, several 192²×3 f64 tables, and pristine profiles.
// Oversized resources still render without being retained.
static CALIBRATION: CalibrationCache = CalibrationCache::new(24 * 1024 * 1024);

pub(super) fn request() -> CalibrationRequest<'static> {
    CALIBRATION.request()
}

/// Safe while rendering. Existing readers finish with their own snapshots,
/// but their request tokens can no longer populate the cache.
pub fn release_caches() {
    super::density::clear();
    CALIBRATION.clear();
}
