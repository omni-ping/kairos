//! Hexagonal port traits for voice turn-taking.

#![forbid(unsafe_code)]

use async_trait::async_trait;
use thiserror::Error;
use tokio_util::sync::CancellationToken;
use turn_domain::{
    AssistantState, AudioFrame, AudioLevelFeatures, AudioSpan, ConversationTurn, DecisionSchema,
    DomainEvent, Effect, InferenceStage, OperationToken, PredictionRecord, TranscriptRevision,
    TurnId, TurnTiming,
};

#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum PortError {
    #[error("operation cancelled")]
    Cancelled,
    #[error("operation timed out")]
    Timeout,
    #[error("resource unavailable")]
    Unavailable,
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("backend error: {0}")]
    Backend(String),
}

/// Playback notifications ordered with captured audio on a duplex stream.
pub enum SessionInput {
    Audio(AudioFrame),
    PlaybackStarted { epoch: u64 },
    PlaybackFinished { epoch: u64, spoken_text: String },
}

#[async_trait]
pub trait AudioSource: Send {
    async fn next_input(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<Option<SessionInput>, PortError> {
        Ok(self.next_frame(cancel).await?.map(SessionInput::Audio))
    }

    /// Pull next canonical 16 kHz mono frame, or None at EOF.
    async fn next_frame(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<Option<AudioFrame>, PortError>;
}

/// Pins a retained span until explicitly released or dropped, including on cancellation.
#[must_use = "dropping the lease immediately releases the audio"]
pub struct AudioLease {
    pub span: AudioSpan,
    release: Option<Box<dyn FnOnce() + Send + Sync>>,
}

impl AudioLease {
    /// Capture the store's original retention key in the release callback.
    pub fn new(span: AudioSpan, release: impl FnOnce() + Send + Sync + 'static) -> Self {
        Self {
            span,
            release: Some(Box::new(release)),
        }
    }
}

impl Drop for AudioLease {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            release();
        }
    }
}

pub trait AudioStore: Send + Sync {
    fn append(&self, frame: &AudioFrame) -> Result<AudioSpan, PortError>;
    fn read_pcm_i16(&self, span: &AudioSpan) -> Result<Vec<i16>, PortError>;
    fn retain(&self, span: &AudioSpan) -> Result<AudioLease, PortError>;
    fn release(&self, lease: AudioLease) {
        drop(lease);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VadObservation {
    pub span: AudioSpan,
    pub speech_prob: f32, // [0.0, 1.0]
    pub rms_dbfs: f32,
}

pub trait VadPort: Send {
    fn model_id(&self) -> &str;
    fn observe(&mut self, frame: &AudioFrame) -> Result<Vec<VadObservation>, PortError>;
    fn reset(&mut self);
}

#[derive(Debug, Clone, Default)]
pub struct SttOptions {
    pub language_hint: Option<String>,
    pub prompt_hint: Option<String>,
}

#[async_trait]
pub trait BatchSttPort: Send + Sync {
    fn model_id(&self) -> &str;
    /// Load whatever the first `transcribe` would otherwise wait for.
    async fn warmup(&self, _cancel: &CancellationToken) -> Result<(), PortError> {
        Ok(())
    }
    async fn transcribe(
        &self,
        span: &AudioSpan,
        store: &dyn AudioStore,
        opts: &SttOptions,
        cancel: &CancellationToken,
    ) -> Result<TranscriptRevision, PortError>;
}

#[async_trait]
pub trait SttSession: Send {
    async fn push_frame(&mut self, frame: &AudioFrame) -> Result<(), PortError>;
    async fn next_revision(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<Option<TranscriptRevision>, PortError>;
    async fn finalize(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<TranscriptRevision, PortError>;
    async fn abort(&mut self) -> Result<(), PortError>;
}

#[async_trait]
pub trait StreamingSttPort: Send + Sync {
    fn model_id(&self) -> &str;
    fn is_native_streaming(&self) -> bool;
    async fn open_session(
        &self,
        opts: &SttOptions,
        cancel: &CancellationToken,
    ) -> Result<Box<dyn SttSession>, PortError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EvidenceRequirement {
    TextOnly,
    AudioOnly,
    Multimodal, // requires both transcript and audio span
}

#[derive(Debug, Clone)]
pub struct DecisionModelSpec {
    pub model_id: String,
    pub model_version: String,
    pub question_version: String,
    pub required_evidence: EvidenceRequirement,
    pub supported_schemas: Vec<DecisionSchema>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TurnEvidence {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_levels: Option<AudioLevelFeatures>,
    pub transcript: Option<TranscriptRevision>,
    pub audio_span: Option<AudioSpan>, // lazy ref; encoded only inside audio-capable adapters
    /// Optional extended span covering trailing silence up to the current evaluation clock.
    /// STT keeps reading `audio_span` (frozen at speech stop) while audio-only models may
    /// re-score live silence and sub-VAD cues using `live_audio_span`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_audio_span: Option<AudioSpan>,
    pub max_audio_tail_ms: Option<u64>, // e.g., cap raw audio sent to remote deciders to trailing 6-10s
}

#[derive(Debug, Clone)]
pub struct DecisionInput {
    pub token: OperationToken,
    pub stream_ms: u64,
    pub schema: DecisionSchema,
    pub history: Vec<ConversationTurn>,
    pub timing: TurnTiming,
    pub assistant_state: AssistantState,
    pub evidence: TurnEvidence,
}

/// Check required modalities before fetching audio or invoking a model.
/// Extra modalities may be present when multiple models share an input.
pub fn validate_evidence(
    spec: &DecisionModelSpec,
    evidence: &TurnEvidence,
) -> Result<(), PortError> {
    use EvidenceRequirement::*;
    match spec.required_evidence {
        TextOnly | Multimodal if evidence.transcript.is_none() => {
            Err(PortError::InvalidInput("missing transcript".into()))
        }
        AudioOnly | Multimodal if evidence.audio_span.is_none() => {
            Err(PortError::InvalidInput("missing audio span".into()))
        }
        _ => Ok(()),
    }
}

#[async_trait]
pub trait TurnDecisionPort: Send + Sync {
    /// Whether predictions distinguish Ignore from Respond and Wait.
    fn models_ignore(&self) -> bool {
        !self.spec().question_version.contains("ignore-unmodeled")
    }
    fn spec(&self) -> &DecisionModelSpec;
    /// Implementations must call [`validate_evidence`] before inference, pull only
    /// required audio from the store, and return calibrated domain probabilities.
    async fn evaluate(
        &self,
        input: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> Result<PredictionRecord, PortError>;
    /// Optional audio-only prefetch run concurrently with STT on multimodal workflows.
    async fn prefetch_audio(
        &self,
        _input: &DecisionInput,
        _store: &dyn AudioStore,
        _cancel: &CancellationToken,
    ) -> Result<(), PortError> {
        Ok(())
    }
}

#[async_trait]
pub trait ClockPort: Send + Sync {
    fn now_wall_ms(&self) -> u64;
    /// Optional artificial latency injection for virtual-clock replay.
    async fn sleep_ms(&self, ms: u64, cancel: &CancellationToken);
}

#[derive(Debug, Clone)]
pub struct EvaluationOutput {
    pub transcript: Option<TranscriptRevision>,
    pub predictions: Vec<PredictionRecord>,
    pub failures: Vec<(InferenceStage, String)>,
}

#[async_trait]
pub trait WorkflowStrategy: Send + Sync {
    /// The recognizer used during evaluation, if speculative transcription is supported.
    fn evaluation_stt(&self) -> Option<std::sync::Arc<dyn BatchSttPort>> {
        None
    }
    /// Optional transcription for policies that commit without evaluation.
    fn commit_stt(&self) -> Option<&dyn BatchSttPort> {
        None
    }
    fn workflow_id(&self) -> &str;
    async fn execute_evaluation(
        &self,
        req: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> EvaluationOutput;
}

#[async_trait]
pub trait ResponderPort: Send + Sync {
    async fn commit_turn(
        &self,
        turn_id: TurnId,
        transcript: Option<&str>,
        span: &AudioSpan,
    ) -> Result<(), PortError>;
    async fn duck(&self, playback_epoch: u64) -> Result<(), PortError>;
    async fn unduck(&self, playback_epoch: u64) -> Result<(), PortError>;
    async fn stop(&self, playback_epoch: u64) -> Result<String, PortError>; // returns spoken_text_so_far
    /// Speculatively start generating a response that may still be revoked.
    /// Nothing may become audible until `commit_turn` for the same turn.
    async fn prepare_turn(
        &self,
        _turn_id: TurnId,
        _transcript: Option<&str>,
        _span: &AudioSpan,
    ) -> Result<(), PortError> {
        Ok(())
    }
    /// Discard a response started by `prepare_turn` because the user resumed speaking.
    async fn cancel_prepared(&self, _turn_id: TurnId) -> Result<(), PortError> {
        Ok(())
    }
}

pub trait TraceSink: Send + Sync {
    fn record_event(&self, stream_ms: u64, wall_ms: u64, event: &DomainEvent);
    fn record_effect(&self, stream_ms: u64, wall_ms: u64, effect: &Effect);
    fn record_prediction(&self, stream_ms: u64, prediction: &PredictionRecord);
}
