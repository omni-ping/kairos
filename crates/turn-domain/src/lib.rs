//! Pure, zero-I/O turn-taking domain core.

#![forbid(unsafe_code)]

mod model;
mod policy;
mod reducer;
pub use model::*;
pub use policy::*;
pub use reducer::*;
use serde::{Deserialize, Serialize};

/// Canonical sample rate for domain audio coordinates (16 kHz mono).
pub const CANONICAL_SAMPLE_RATE_HZ: u32 = 16_000;

/// Monotonic sample index within an audio stream epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SampleIndex(pub u64);

impl SampleIndex {
    /// Convert sample index at 16 kHz into deterministic stream milliseconds.
    pub const fn to_stream_ms(&self) -> u64 {
        self.0 / 16
    }

    pub const fn from_stream_ms(ms: u64) -> Self {
        Self(ms.checked_mul(16).expect("sample index overflow"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_index_converts_to_stream_ms_at_16khz() {
        assert_eq!(SampleIndex(0).to_stream_ms(), 0);
        assert_eq!(SampleIndex(16_000).to_stream_ms(), 1_000);
        assert_eq!(SampleIndex(4_800).to_stream_ms(), 300);
    }
}

#[cfg(test)]
mod scenarios;
