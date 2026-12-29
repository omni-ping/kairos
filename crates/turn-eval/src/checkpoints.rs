//! Causal training-data export: one row per pipeline-replayed decision checkpoint.
//!
//! Rows are captured beside, never inside, the evaluation [`Log`](crate::runner::Log),
//! so enabling the export cannot change commits, outcomes or metrics.
use crate::{Action, Case};
use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::{Arc, Mutex},
};
use tokio_util::sync::CancellationToken;
use turn_domain::{
    AudioLevelFeatures, ConversationTurn, PredictionRecord, TranscriptRevision, TurnTiming,
};
use turn_ports::{AudioStore, DecisionInput, DecisionModelSpec, PortError, TurnDecisionPort};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointRow {
    /// Evaluation cell, so multi-workflow runs stay separable in one file.
    pub workflow: String,
    pub model: String,
    pub policy: String,
    pub case_id: String,
    pub source: String,
    pub category: String,
    pub stream_ms: u64,
    /// Conversation context exactly as the decision model received it.
    pub history: Vec<ConversationTurn>,
    pub transcript_text: Option<String>,
    pub no_speech_prob: Option<f32>,
    pub avg_logprob: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_levels: Option<AudioLevelFeatures>,
    pub timing: TurnTiming,
    /// Per-member predictions for ensembles, otherwise the primary predictions.
    pub member_predictions: Vec<PredictionRecord>,
    /// Label of the annotated pause containing `stream_ms`, or null outside labelled pauses.
    pub expected_action: Option<Action>,
    /// Policy outcome at this checkpoint: RESPOND on commit, IGNORE on discard, else WAIT.
    pub actual_action: Action,
}

pub trait CheckpointSink {
    fn write(&mut self, row: &CheckpointRow) -> Result<()>;
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Newline-delimited JSON writer.
pub struct JsonlCheckpointWriter<W: Write> {
    out: W,
}
impl<W: Write> JsonlCheckpointWriter<W> {
    pub fn new(out: W) -> Self {
        Self { out }
    }
    pub fn into_inner(self) -> W {
        self.out
    }
}
impl JsonlCheckpointWriter<BufWriter<File>> {
    pub fn create(path: &Path) -> Result<Self> {
        let file = File::create(path)
            .with_context(|| format!("creating checkpoint dump {}", path.display()))?;
        Ok(Self::new(BufWriter::new(file)))
    }
}
impl<W: Write> CheckpointSink for JsonlCheckpointWriter<W> {
    fn write(&mut self, row: &CheckpointRow) -> Result<()> {
        serde_json::to_writer(&mut self.out, row)?;
        self.out.write_all(b"\n")?;
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        Ok(self.out.flush()?)
    }
}

/// Collects member predictions from [`RecordingDecision`] wrappers between checkpoints.
#[derive(Default)]
pub struct MemberRecorder {
    records: Mutex<Vec<(usize, PredictionRecord)>>,
}
impl MemberRecorder {
    /// Wrap `inner` as member `index`, preserving its spec and Ignore capability.
    pub fn wrap(
        self: &Arc<Self>,
        index: usize,
        inner: Arc<dyn TurnDecisionPort>,
    ) -> Arc<dyn TurnDecisionPort> {
        Arc::new(RecordingDecision {
            inner,
            index,
            recorder: self.clone(),
        })
    }
    /// Remove recorded predictions in member order.
    pub fn drain(&self) -> Vec<PredictionRecord> {
        let mut records = std::mem::take(&mut *self.records.lock().expect("recorder poisoned"));
        records.sort_by_key(|(index, _)| *index);
        records.into_iter().map(|(_, r)| r).collect()
    }
}

struct RecordingDecision {
    inner: Arc<dyn TurnDecisionPort>,
    index: usize,
    recorder: Arc<MemberRecorder>,
}
#[async_trait]
impl TurnDecisionPort for RecordingDecision {
    fn models_ignore(&self) -> bool {
        self.inner.models_ignore()
    }
    fn spec(&self) -> &DecisionModelSpec {
        self.inner.spec()
    }
    async fn evaluate(
        &self,
        input: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> Result<PredictionRecord, PortError> {
        let record = self.inner.evaluate(input, store, cancel).await?;
        self.recorder
            .records
            .lock()
            .expect("recorder poisoned")
            .push((self.index, record.clone()));
        Ok(record)
    }
}

/// Optional export attached to an evaluation run.
pub struct CheckpointExport<'a> {
    pub sink: &'a mut dyn CheckpointSink,
    /// Set when the primary workflow's members were wrapped by this recorder.
    pub members: Option<Arc<MemberRecorder>>,
}

/// Evidence captured causally inside the replay, before outcome labelling.
#[derive(Debug, Clone)]
pub(crate) struct Pending {
    pub stream_ms: u64,
    pub history: Vec<ConversationTurn>,
    pub transcript: Option<TranscriptRevision>,
    pub audio_levels: Option<AudioLevelFeatures>,
    pub timing: TurnTiming,
    pub member_predictions: Vec<PredictionRecord>,
}

pub(crate) fn label(
    cell: &crate::runner::Cell,
    case: &Case,
    log: &crate::runner::Log,
    p: Pending,
) -> CheckpointRow {
    let actual_action = if log.commits.contains(&p.stream_ms) {
        Action::Respond
    } else if log.discards.contains(&p.stream_ms) {
        Action::Ignore
    } else {
        Action::Wait
    };
    let diagnostics = p.transcript.as_ref().map(|t| &t.diagnostics);
    CheckpointRow {
        workflow: cell.workflow.clone(),
        model: cell.model.clone(),
        policy: cell.policy.clone(),
        case_id: case.id.clone(),
        source: case.source.dataset.clone(),
        category: case.category.clone(),
        stream_ms: p.stream_ms,
        history: p.history,
        no_speech_prob: diagnostics.and_then(|d| d.no_speech_prob),
        avg_logprob: diagnostics.and_then(|d| d.avg_logprob),
        transcript_text: p.transcript.map(|t| t.text),
        audio_levels: p.audio_levels,
        timing: p.timing,
        member_predictions: p.member_predictions,
        expected_action: case
            .checkpoints
            .iter()
            .find(|c| c.contains(p.stream_ms))
            .map(|c| c.expected_action),
        actual_action,
    }
}
