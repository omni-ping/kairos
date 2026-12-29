use super::*;
use async_trait::async_trait;
use turn_runtime::{RingBufferAudioStore, SequentialWorkflow};

pub(super) struct ModelTrace;
impl TraceSink for ModelTrace {
    fn record_event(&self, _: u64, _: u64, _: &DomainEvent) {}
    fn record_effect(&self, _: u64, _: u64, _: &Effect) {}
    fn record_prediction(&self, _: u64, _: &PredictionRecord) {}
}

pub(super) async fn initialize(
    models: listen::LiveModels,
    window: u64,
    cancel: &CancellationToken,
) -> Result<Engine> {
    models.stt.warmup(cancel).await?;
    let store = RingBufferAudioStore::default();
    let frame = AudioFrame {
        start: SampleIndex(0),
        stream_id: StreamId("warmup".into()),
        epoch: StreamEpoch(0),
        captured_wall_ms: None,
        samples: vec![0; 16000],
    };
    (models.vad)().observe(&frame)?;
    let span = store.append(&frame)?;
    let input = DecisionInput {
        token: OperationToken {
            session_id: SessionId("warmup".into()),
            turn_id: TurnId(1),
            generation: Generation(1),
            snapshot_id: SnapshotId(1),
            operation_id: OperationId(1),
        },
        stream_ms: 1000,
        schema: DecisionSchema::TurnAction,
        history: vec![],
        assistant_state: AssistantState::Idle,
        timing: TurnTiming {
            silence_ms: 200,
            speech_ms: 800,
            pause_count: 0,
            ms_since_assistant: None,
            max_prior_pause_ms: 0,
            last_prior_pause_ms: 0,
        },
        evidence: TurnEvidence {
            audio_levels: None,
            audio_span: Some(span.clone()),
            live_audio_span: None,
            max_audio_tail_ms: None,
            transcript: Some(TranscriptRevision {
                revision: 1,
                covered_audio: span,
                text: "hello".into(),
                stable_prefix_len: 5,
                is_final: true,
                diagnostics: Default::default(),
            }),
        },
    };
    for model in &models.local {
        model.evaluate(&input, &store, cancel).await?;
    }
    let fixed = matches!(models.policy, PolicySpec::Fixed);
    let policy: Box<dyn TurnPolicy> = if fixed {
        Box::new(TranscribedSilence)
    } else {
        models.policy.build()
    };
    let workflow: Strategy = if fixed || !models.local.is_empty() {
        Arc::new(LocalWorkflow {
            inner: models.workflow,
            fixed,
            text: SequentialWorkflow {
                stt: models.stt,
                decision: Arc::new(TextDecision(DecisionModelSpec {
                    model_id: "playback-text".into(),
                    model_version: "1".into(),
                    question_version: "1".into(),
                    required_evidence: EvidenceRequirement::TextOnly,
                    supported_schemas: vec![
                        DecisionSchema::TurnAction,
                        DecisionSchema::BargeInAction,
                    ],
                })),
            },
        })
    } else {
        models.workflow
    };
    Ok(Engine {
        policy,
        workflow,
        vad: models.vad,
        eager: models.eager,
        window,
    })
}

// W0 normally transcribes only at commit. Request evidence at its usual
// deadline so that preparation and playback classification also have text.
struct TranscribedSilence;
impl TurnPolicy for TranscribedSilence {
    fn next_rung_ms(&self, rung: usize) -> u64 {
        if rung == 0 {
            SILENCE_MS
        } else {
            self.max_silence_ms()
        }
    }
    fn max_silence_ms(&self) -> u64 {
        SILENCE_MS + 1
    }
    fn decide(&self, _: usize, _: u64, _: TurnActionDistribution) -> PolicyOutcome {
        PolicyOutcome::Commit(CommitReason::FixedSilence)
    }
}

struct LocalWorkflow {
    inner: Strategy,
    fixed: bool,
    text: SequentialWorkflow,
}
#[async_trait]
impl WorkflowStrategy for LocalWorkflow {
    fn workflow_id(&self) -> &str {
        self.inner.workflow_id()
    }
    fn evaluation_stt(&self) -> Option<Arc<dyn BatchSttPort>> {
        self.text.evaluation_stt()
    }
    async fn execute_evaluation(
        &self,
        i: &DecisionInput,
        s: &dyn AudioStore,
        c: &CancellationToken,
    ) -> EvaluationOutput {
        if self.fixed || i.schema == DecisionSchema::BargeInAction {
            self.text.execute_evaluation(i, s, c).await
        } else {
            self.inner.execute_evaluation(i, s, c).await
        }
    }
}

// Local bundles predict Wait/Respond/Ignore only. Never reinterpret those
// probabilities as Interrupt/Backchannel/Noise.
struct TextDecision(DecisionModelSpec);
#[async_trait]
impl TurnDecisionPort for TextDecision {
    fn spec(&self) -> &DecisionModelSpec {
        &self.0
    }
    async fn evaluate(
        &self,
        i: &DecisionInput,
        _: &dyn AudioStore,
        _: &CancellationToken,
    ) -> Result<PredictionRecord, PortError> {
        let t = i
            .evidence
            .transcript
            .as_ref()
            .ok_or_else(|| PortError::InvalidInput("missing transcript".into()))?;
        let distribution = match i.schema {
            DecisionSchema::TurnAction => DecisionDistribution::TurnAction(
                TurnActionDistribution::new(1., 0., 0.).expect("unit distribution"),
            ),
            DecisionSchema::BargeInAction => {
                let text = t
                    .text
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase();
                let (interrupt, ack, noise) = match text.as_str() {
                    "" | "noise" | "silence" | "music" => (0., 0., 1.),
                    "mm" | "mhm" | "mm-hmm" | "uh huh" | "uh-huh" | "yeah" | "okay" | "ok"
                    | "right" => (0., 1., 0.),
                    _ => (1., 0., 0.),
                };
                DecisionDistribution::BargeInAction(
                    BargeInDistribution::new(interrupt, ack, noise).expect("unit distribution"),
                )
            }
        };
        Ok(PredictionRecord {
            model_id: self.0.model_id.clone(),
            model_version: self.0.model_version.clone(),
            question_version: self.0.question_version.clone(),
            modality: EvidenceModality::TextOnly,
            schema: i.schema,
            distribution,
            latency_ms: 0,
            is_shadow: false,
            snapshot_id: i.token.snapshot_id,
        })
    }
}
