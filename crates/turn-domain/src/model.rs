use crate::SampleIndex;
use serde::{Deserialize, Serialize};
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Eq, Hash, PartialOrd, Ord)]
pub struct StreamId(pub String);
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Eq, Hash, PartialOrd, Ord, Copy)]
pub struct StreamEpoch(pub u64);
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Eq, Hash, PartialOrd, Ord)]
pub struct SessionId(pub String);
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Eq, Hash, PartialOrd, Ord, Copy)]
pub struct TurnId(pub u64);
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Eq, Hash, PartialOrd, Ord, Copy)]
pub struct Generation(pub u64);
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Eq, Hash, PartialOrd, Ord, Copy)]
pub struct SnapshotId(pub u64);
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Eq, Hash, PartialOrd, Ord, Copy)]
pub struct OperationId(pub u64);
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Copy, Eq, Hash)]
pub enum UserTurnState {
    Listening,
    Speaking,
    Paused {
        silence_started_at: SampleIndex,
        rung_index: usize,
    },
    Committed,
    Discarded,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Copy, Eq, Hash)]
pub enum AssistantState {
    Idle,
    Preparing {
        turn_id: TurnId,
        generation: Generation,
    },
    Ready {
        turn_id: TurnId,
        generation: Generation,
    },
    Responding {
        playback_epoch: u64,
        ducked: bool,
    },
    Cancelled {
        playback_epoch: u64,
    },
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Copy, Eq, Hash)]
pub enum DecisionSchema {
    TurnAction,    // Respond | Wait | Ignore
    BargeInAction, // Interrupt | Backchannel | Noise
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Copy, Eq, Hash)]
pub enum TurnAction {
    Respond,
    Wait,
    Ignore,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Copy, Eq, Hash)]
pub enum BargeInAction {
    Interrupt,
    Backchannel,
    Noise,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DomainEvent {
    SpeechStarted {
        at: SampleIndex,
        pre_roll_start: SampleIndex,
    },
    SpeechStopped {
        at: SampleIndex,
        post_roll_end: SampleIndex,
    },
    AudioDiscontinuity {
        at: SampleIndex,
        new_epoch: StreamEpoch,
        dropped_ms: u64,
    },
    SilenceDeadlineReached {
        at: SampleIndex,
        token: OperationToken,
        silence_ms: u64,
    },
    TranscriptRevised {
        at: SampleIndex,
        token: OperationToken,
        transcript: TranscriptRevision,
    },
    DecisionEvaluated {
        at: SampleIndex,
        token: OperationToken,
        prediction: PredictionRecord,
    },
    InferenceFailed {
        at: SampleIndex,
        token: OperationToken,
        stage: InferenceStage,
        reason: String,
    },
    AssistantPlaybackStarted {
        at: SampleIndex,
        playback_epoch: u64,
    },
    AssistantPlaybackFinished {
        at: SampleIndex,
        playback_epoch: u64,
        spoken_text: String,
    },
    AssistantPlaybackStopped {
        at: SampleIndex,
        playback_epoch: u64,
        spoken_text: String,
    },
    /// The revocable prepare window for a committed decision has elapsed.
    CommitDeadlineReached {
        at: SampleIndex,
        token: OperationToken,
        reason: CommitReason,
    },
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Effect {
    EvaluateEvidence {
        token: OperationToken,
        turn_span: AudioSpan,
        silence_ms: u64,
        rung_index: usize,
    },
    ScheduleSilenceDeadline {
        token: OperationToken,
        fire_at: SampleIndex,
        silence_ms: u64,
    },
    CancelOperations {
        turn_id: TurnId,
        stale_generation: Generation,
    },
    CommitTurn {
        turn_id: TurnId,
        generation: Generation,
        transcript: Option<String>,
        turn_span: AudioSpan,
        reason: CommitReason,
    },
    DiscardTurn {
        turn_id: TurnId,
        generation: Generation,
        reason: DiscardReason,
    },
    DuckPlayback {
        playback_epoch: u64,
    },
    UnduckPlayback {
        playback_epoch: u64,
    },
    StopPlayback {
        playback_epoch: u64,
    },
    LogStaleEvent {
        token: OperationToken,
        reason: String,
    },
    /// Speculatively start a response that may still be revoked by resumed speech.
    PrepareTurn {
        turn_id: TurnId,
        generation: Generation,
        transcript: Option<String>,
        turn_span: AudioSpan,
        reason: CommitReason,
    },
    /// Deliver `CommitDeadlineReached` with `token` once `fire_at` is reached.
    ScheduleCommitDeadline {
        token: OperationToken,
        fire_at: SampleIndex,
        reason: CommitReason,
    },
    /// Revoke a speculative response started by `PrepareTurn`.
    CancelPreparedTurn {
        turn_id: TurnId,
        generation: Generation,
    },
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Eq, Hash)]
pub struct OperationToken {
    pub session_id: SessionId,
    pub turn_id: TurnId,
    pub generation: Generation,
    pub snapshot_id: SnapshotId,
    pub operation_id: OperationId,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechSegment {
    pub start: SampleIndex,
    pub end: SampleIndex,
    pub pre_roll_start: SampleIndex,
    pub post_roll_end: SampleIndex,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptRevision {
    pub revision: u64,
    pub covered_audio: AudioSpan,
    pub text: String,
    pub stable_prefix_len: usize,
    pub is_final: bool,
    pub diagnostics: SttDiagnostics,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SttDiagnostics {
    pub no_speech_prob: Option<f32>,
    pub avg_logprob: Option<f32>,
    pub compression_ratio: Option<f32>,
    pub language: Option<String>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversationTurn {
    pub role: ConversationRole,
    pub text: String,
    pub stream_ms: u64,
    pub was_truncated: bool,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnDraft {
    pub turn_id: TurnId,
    pub generation: Generation,
    pub segments: Vec<SpeechSegment>,
    pub latest_transcript: Option<TranscriptRevision>,
    pub latest_predictions: Vec<PredictionRecord>,
    pub started_at: SampleIndex,
    pub last_speech_end: Option<SampleIndex>,
    pub pause_count: u32,
    /// Durations of the most recent completed internal pauses, oldest first.
    #[serde(default)]
    pub completed_pauses_ms: Vec<u64>,
}
/// Maximum number of completed internal pauses retained per turn.
pub const MAX_COMPLETED_PAUSES: usize = 16;
impl TurnDraft {
    /// Record a completed internal pause, evicting the oldest when full.
    pub fn record_pause(&mut self, pause_ms: u64) {
        if self.completed_pauses_ms.len() >= MAX_COMPLETED_PAUSES {
            self.completed_pauses_ms.remove(0);
        }
        self.completed_pauses_ms.push(pause_ms);
    }
    pub fn max_prior_pause_ms(&self) -> u64 {
        self.completed_pauses_ms.iter().copied().max().unwrap_or(0)
    }
    pub fn last_prior_pause_ms(&self) -> u64 {
        self.completed_pauses_ms.last().copied().unwrap_or(0)
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnTiming {
    pub speech_ms: u64,
    pub silence_ms: u64,
    pub pause_count: u32,
    pub ms_since_assistant: Option<u64>,
    #[serde(default)]
    pub max_prior_pause_ms: u64,
    #[serde(default)]
    pub last_prior_pause_ms: u64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionRecord {
    pub model_id: String,
    pub model_version: String,
    pub question_version: String,
    pub modality: EvidenceModality,
    pub schema: DecisionSchema,
    pub distribution: DecisionDistribution,
    pub latency_ms: u64,
    pub is_shadow: bool,
    pub snapshot_id: SnapshotId,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Copy, Eq)]
pub enum ConversationRole {
    User,
    Assistant,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Copy, Eq)]
pub enum EvidenceModality {
    TextOnly,
    AudioOnly,
    Multimodal,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Copy)]
pub enum DecisionDistribution {
    TurnAction(TurnActionDistribution),
    BargeInAction(BargeInDistribution),
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Copy, Eq)]
pub enum InferenceStage {
    Stt,
    Decision,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Copy, Eq)]
pub enum CommitReason {
    FixedSilence,
    RespondThreshold,
    ExpectedCost,
    MaxSilenceCeiling,
    DegradedFallback,
    Interrupt,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Copy, Eq)]
pub enum DiscardReason {
    IgnoreThreshold,
    ExpectedCost,
    MaxSilenceCeiling,
    InferenceFailure,
    Backchannel,
    Noise,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioFrame {
    pub start: SampleIndex,
    pub stream_id: StreamId,
    pub epoch: StreamEpoch,
    pub captured_wall_ms: Option<u64>,
    pub samples: Vec<i16>,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum DomainError {
    #[error("invalid policy: {0}")]
    InvalidPolicy(&'static str),
    #[error("audio span ends before its start")]
    ReversedSpan,
    #[error("weights must be finite, nonnegative and have positive mass")]
    InvalidDistribution,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawSpan")]
pub struct AudioSpan {
    pub stream_id: StreamId,
    pub epoch: StreamEpoch,
    start: SampleIndex,
    end: SampleIndex,
}
#[derive(Deserialize)]
struct RawSpan {
    stream_id: StreamId,
    epoch: StreamEpoch,
    start: SampleIndex,
    end: SampleIndex,
}
impl TryFrom<RawSpan> for AudioSpan {
    type Error = DomainError;
    fn try_from(s: RawSpan) -> Result<Self, DomainError> {
        Self::new(s.stream_id, s.epoch, s.start, s.end)
    }
}
impl AudioSpan {
    pub fn new(
        stream_id: StreamId,
        epoch: StreamEpoch,
        start: SampleIndex,
        end: SampleIndex,
    ) -> Result<Self, DomainError> {
        if end < start {
            return Err(DomainError::ReversedSpan);
        }
        Ok(Self {
            stream_id,
            epoch,
            start,
            end,
        })
    }
    pub fn start(&self) -> SampleIndex {
        self.start
    }
    pub fn end(&self) -> SampleIndex {
        self.end
    }
    pub fn duration_ms(&self) -> u64 {
        SampleIndex(self.end.0 - self.start.0).to_stream_ms()
    }
}

macro_rules! distribution {
    ($name:ident,$raw:ident,$wire:literal,$action:ident,$a:ident:$x:ident,$b:ident:$y:ident,$c:ident:$z:ident) => {
        #[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
        #[serde(try_from= $wire)]
        pub struct $name {
            pub $a: f64,
            pub $b: f64,
            pub $c: f64,
        }
        #[derive(Deserialize)]
        struct $raw {
            $a: f64,
            $b: f64,
            $c: f64,
        }
        impl TryFrom<$raw> for $name {
            type Error = DomainError;
            fn try_from(d: $raw) -> Result<Self, DomainError> {
                Self::new(d.$a, d.$b, d.$c)
            }
        }
        impl $name {
            pub fn new($a: f64, $b: f64, $c: f64) -> Result<Self, DomainError> {
                let weights = [$a, $b, $c];
                let max = $a.max($b).max($c);
                if max == 0. || weights.iter().any(|v| !v.is_finite() || *v < 0.) {
                    return Err(DomainError::InvalidDistribution);
                }
                // Scale before summing when finite weights would overflow.
                let sum = $a + $b + $c;
                let [$a, $b, $c] = if sum.is_finite() {
                    weights.map(|v| v / sum)
                } else {
                    let scaled = weights.map(|v| v / max);
                    let total = scaled.iter().sum::<f64>();
                    scaled.map(|v| v / total)
                };
                Ok(Self { $a, $b, $c })
            }
            pub fn entropy(&self) -> f64 {
                [self.$a, self.$b, self.$c]
                    .into_iter()
                    .filter(|v| *v > 0.)
                    .map(|v| -v * v.ln())
                    .sum()
            }
            pub fn argmax(&self) -> $action {
                if self.$a >= self.$b && self.$a >= self.$c {
                    $action::$x
                } else if self.$b >= self.$c {
                    $action::$y
                } else {
                    $action::$z
                }
            }
        }
    };
}
distribution!(TurnActionDistribution,RawTurn,"RawTurn",TurnAction,respond:Respond,wait:Wait,ignore:Ignore);
distribution!(BargeInDistribution,RawBarge,"RawBarge",BargeInAction,interrupt:Interrupt,backchannel:Backchannel,noise:Noise);

/// Levels relative to full scale and estimated background noise.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AudioLevelFeatures {
    pub rms_dbfs: f32,
    pub peak_dbfs: f32,
    pub snr_db: f32,
}

/// Measure signed 16-bit mono speech using 20 ms frames at 16 kHz.
pub fn extract_audio_levels(
    speech_pcm_16khz: &[i16],
    preroll_pcm_16khz: &[i16],
) -> Option<AudioLevelFeatures> {
    const FRAME: usize = 320;
    fn dbfs(amplitude: f64) -> f32 {
        (20.0 * (amplitude / 32768.0).max(1e-6).log10()).clamp(-90., 0.) as f32
    }
    fn rms(samples: &[i16]) -> f32 {
        let energy = samples.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        dbfs((energy / samples.len() as f64).sqrt())
    }
    let peak = speech_pcm_16khz.iter().map(|x| x.unsigned_abs()).max()?;
    let rms_dbfs = rms(speech_pcm_16khz);
    let floor = if preroll_pcm_16khz.len() >= FRAME {
        rms(preroll_pcm_16khz)
    } else if speech_pcm_16khz.len() < FRAME {
        rms_dbfs
    } else {
        // Nearest-rank tenth percentile of complete frames.
        let mut frames: Vec<_> = speech_pcm_16khz
            .as_chunks::<FRAME>()
            .0
            .iter()
            .map(|frame| rms(frame))
            .collect();
        let rank = (frames.len() - 1) / 10;
        *frames.select_nth_unstable_by(rank, f32::total_cmp).1
    };
    Some(AudioLevelFeatures {
        rms_dbfs,
        peak_dbfs: dbfs(f64::from(peak)),
        snr_db: (rms_dbfs - floor).clamp(0., 60.),
    })
}
