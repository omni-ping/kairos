//! Swappable feature-gated infrastructure adapters (Audio, VAD, STT, Decision, Trace).
#![forbid(unsafe_code)]
#[cfg(test)]
mod tests;

use async_trait::async_trait;
use tokio_util::sync::CancellationToken;
use turn_domain::*;
use turn_ports::*;

mod calibration;
mod combiner;
pub use calibration::{CalibratedDecisionAdapter, CalibrationProfile};
pub use combiner::{CombinerConfig, MetaCombinerDecisionAdapter};
#[cfg(feature = "mlx-whisper")]
mod warm_mlx;
#[cfg(feature = "mlx-whisper")]
pub use warm_mlx::WarmMlxWhisperAdapter;
mod decision;
pub use decision::*;
#[cfg(feature = "sdd")]
pub use decision::{SddPromptVersion, SddQuestionMode, SddTransport};
mod recording;
pub use recording::*;
#[cfg(any(feature = "energy-vad", feature = "wav", feature = "onnx"))]
mod audio;
#[cfg(any(feature = "energy-vad", feature = "wav"))]
pub use audio::*;
#[cfg(any(
    feature = "mlx-whisper",
    feature = "whisper-cli",
    feature = "sdd",
    feature = "cache",
    all(test, feature = "jsonl-trace")
))]
mod files;
#[cfg(any(
    feature = "mlx-whisper",
    feature = "whisper-cli",
    feature = "sdd",
    feature = "cache",
    all(test, feature = "jsonl-trace")
))]
use files::*;
#[cfg(any(feature = "mlx-whisper", feature = "whisper-cli"))]
mod stt;
#[cfg(any(feature = "mlx-whisper", feature = "whisper-cli"))]
pub use stt::*;
#[cfg(feature = "cache")]
mod cache;
#[cfg(feature = "cache")]
pub use cache::*;
#[cfg(feature = "onnx")]
mod contained;
#[cfg(feature = "onnx")]
pub use contained::{OpenError, open_contained, open_regular};
#[cfg(feature = "onnx")]
mod onnx;
#[cfg(feature = "onnx")]
pub use onnx::*;

fn backend(e: impl std::fmt::Display) -> PortError {
    PortError::Backend(e.to_string())
}
fn check(cancel: &CancellationToken) -> Result<(), PortError> {
    if cancel.is_cancelled() {
        Err(PortError::Cancelled)
    } else {
        Ok(())
    }
}

mod framer;
pub use framer::ResamplingFramer;
mod prompted;
pub use prompted::{DefaultLanguageSttAdapter, PromptedSttAdapter};
#[cfg(feature = "live-mic")]
mod mic;
#[cfg(feature = "live-mic")]
pub use mic::CpalMicSource;
#[cfg(feature = "wav")]
mod session;
#[cfg(feature = "wav")]
pub use session::{RealtimeWavSource, SessionRecorder};

#[cfg(feature = "gemini-direct")]
mod gemini;
#[cfg(feature = "gemini-direct")]
pub use gemini::{GeminiDirectDecisionAdapter, GeminiThinkingLevel};
