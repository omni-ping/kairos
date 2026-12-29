use async_trait::async_trait;
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;
use turn_domain::*;
use turn_ports::*;
use turn_runtime::*;
fn frame(start: u64, n: usize, v: i16) -> AudioFrame {
    AudioFrame {
        stream_id: StreamId("pcm".into()),
        epoch: StreamEpoch(0),
        start: SampleIndex(start),
        samples: vec![v; n],
        captured_wall_ms: None,
    }
}
#[test]
fn wrap_and_pin() {
    let s = RingBufferAudioStore::new(5);
    let a = s.append(&frame(10, 3, 1)).unwrap();
    let l = s.retain(&a).unwrap();
    assert_eq!(s.append(&frame(13, 3, 2)), Err(PortError::Unavailable));
    assert_eq!(s.read_pcm_i16(&a).unwrap(), [1; 3]);
    drop(l);
    s.append(&frame(13, 3, 2)).unwrap();
    assert!(s.read_pcm_i16(&a).is_err());
    let mut b = AudioSpan::new(a.stream_id, a.epoch, SampleIndex(11), SampleIndex(16)).unwrap();
    assert_eq!(s.read_pcm_i16(&b).unwrap(), [1, 1, 2, 2, 2]);
    b.epoch = StreamEpoch(1);
    assert!(s.retain(&b).is_err());
    assert!(s.read_pcm_i16(&b).is_err());
}
#[test]
fn hysteresis() {
    let mut v = VadSegmenter::default();
    let s = RingBufferAudioStore::default();
    let mut t = 0;
    let mut step = |ms: usize, p| {
        let span = s.append(&frame(t, ms * 16, 0)).unwrap();
        t = span.end().0;
        v.observe(&VadObservation {
            span,
            speech_prob: p,
            rms_dbfs: 0.,
        })
        .unwrap()
    };
    assert_eq!(step(40, 0.9), None);
    assert_eq!(step(360, 0.), None);
    assert_eq!(
        step(80, 0.5),
        Some(DomainEvent::SpeechStarted {
            at: SampleIndex(6400),
            pre_roll_start: SampleIndex(1600)
        })
    );
    assert_eq!(step(140, 0.), None);
    assert_eq!(step(20, 0.4), None);
    assert_eq!(
        step(150, 0.),
        Some(DomainEvent::SpeechStopped {
            at: SampleIndex(10240),
            post_roll_end: SampleIndex(12640)
        })
    );
}
use EvidenceRequirement::*;
use tokio::sync::Notify;
#[derive(Default)]
struct Log {
    events: Mutex<Vec<DomainEvent>>,
    effects: Mutex<Vec<Effect>>,
    records: Mutex<Vec<PredictionRecord>>,
    logged: Notify,
    evaluating: Notify,
}
impl TraceSink for Log {
    fn record_event(&self, _: u64, _: u64, e: &DomainEvent) {
        self.events.lock().unwrap().push(e.clone())
    }
    fn record_effect(&self, _: u64, _: u64, e: &Effect) {
        if matches!(e, Effect::EvaluateEvidence { .. }) {
            self.evaluating.notify_one();
        }
        self.effects.lock().unwrap().push(e.clone())
    }
    fn record_prediction(&self, _: u64, p: &PredictionRecord) {
        self.records.lock().unwrap().push(p.clone());
        self.logged.notify_one()
    }
}
struct Source(Vec<AudioFrame>, Option<Arc<Notify>>);
#[async_trait]
impl AudioSource for Source {
    async fn next_frame(&mut self, _: &CancellationToken) -> Result<Option<AudioFrame>, PortError> {
        if self.0.len() == 2
            && let Some(n) = self.1.take()
        {
            n.notified().await
        }
        Ok(self.0.pop())
    }
}
struct Vad;
impl VadPort for Vad {
    fn model_id(&self) -> &str {
        "binary"
    }
    fn reset(&mut self) {}
    fn observe(&mut self, f: &AudioFrame) -> Result<Vec<VadObservation>, PortError> {
        Ok(vec![VadObservation {
            span: RingBufferAudioStore::default().append(f)?,
            speech_prob: f32::from(f.samples[0]),
            rms_dbfs: 0.,
        }])
    }
}
struct Stt(Option<Arc<Mutex<Option<CancellationToken>>>>);
#[async_trait]
impl BatchSttPort for Stt {
    fn model_id(&self) -> &str {
        "batch"
    }
    async fn transcribe(
        &self,
        s: &AudioSpan,
        a: &dyn AudioStore,
        _: &SttOptions,
        c: &CancellationToken,
    ) -> Result<TranscriptRevision, PortError> {
        assert_eq!(a.read_pcm_i16(s)?[0], 1);
        if let Some(slot) = &self.0 {
            *slot.lock().unwrap() = Some(c.clone());
            c.cancelled().await;
            return Err(PortError::Cancelled);
        }
        Ok(TranscriptRevision {
            revision: 1,
            covered_audio: s.clone(),
            text: format!("hi {}", s.duration_ms()),
            stable_prefix_len: 0,
            is_final: true,
            diagnostics: SttDiagnostics {
                avg_logprob: Some(-0.3),
                ..Default::default()
            },
        })
    }
}
struct Model(DecisionModelSpec, [f64; 3], Option<Arc<Notify>>);
fn model(m: EvidenceRequirement, p: [f64; 3]) -> Model {
    Model(
        DecisionModelSpec {
            model_id: format!("{m:?}"),
            model_version: "1".into(),
            question_version: "1".into(),
            required_evidence: m,
            supported_schemas: vec![DecisionSchema::TurnAction],
        },
        p,
        None,
    )
}
#[async_trait]
impl TurnDecisionPort for Model {
    fn spec(&self) -> &DecisionModelSpec {
        &self.0
    }
    async fn evaluate(
        &self,
        i: &DecisionInput,
        a: &dyn AudioStore,
        c: &CancellationToken,
    ) -> Result<PredictionRecord, PortError> {
        validate_evidence(&self.0, &i.evidence)?;
        if self.0.required_evidence != AudioOnly {
            assert_eq!(
                i.evidence
                    .transcript
                    .as_ref()
                    .unwrap()
                    .diagnostics
                    .avg_logprob,
                Some(-0.3)
            )
        }
        if self.0.required_evidence != TextOnly {
            assert_eq!(
                a.read_pcm_i16(i.evidence.audio_span.as_ref().unwrap())?[0],
                1
            )
        }
        if i.token.generation == Generation(1)
            && let Some(n) = &self.2
        {
            n.notify_one();
            c.cancelled().await;
        }
        let [x, y, z] = self.1;
        Ok(PredictionRecord {
            model_id: self.0.model_id.clone(),
            model_version: "1".into(),
            question_version: "1".into(),
            modality: match self.0.required_evidence {
                AudioOnly => EvidenceModality::AudioOnly,
                TextOnly => EvidenceModality::TextOnly,
                Multimodal => EvidenceModality::Multimodal,
            },
            schema: i.schema,
            distribution: DecisionDistribution::TurnAction(
                TurnActionDistribution::new(x, y, z).unwrap(),
            ),
            latency_ms: 0,
            is_shadow: false,
            snapshot_id: i.token.snapshot_id,
        })
    }
}
const YES: [f64; 3] = [1., 0., 0.];
async fn run(
    w: impl WorkflowStrategy + 'static,
    p: &dyn TurnPolicy,
    mode: RunMode,
    resume: Option<Arc<Notify>>,
) -> (SessionState, Arc<Log>) {
    let log = Arc::new(Log::default());
    let mut frames = vec![frame(0, 1600, 1), frame(1600, 3300, 0)];
    if resume.is_some() {
        frames.extend([frame(4900, 1600, 1), frame(6500, 2400, 0)])
    }
    frames.reverse();
    let state = SessionState::new(
        SessionId("s".into()),
        StreamId("pcm".into()),
        StreamEpoch(0),
    );
    let state = SessionRunner::new(state, p, Arc::new(w), log.clone(), mode)
        .run(
            &mut Source(frames, resume),
            &mut Vad,
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    (state, log)
}
#[tokio::test]
async fn w0_commit_only_exact_eof() {
    let (s, l) = run(
        FixedSilenceWorkflow {
            stt: Some(Arc::new(Stt(None))),
        },
        &FixedSilencePolicy {
            commit_silence_ms: 500,
        },
        RunMode::Replay,
        None,
    )
    .await;
    assert_eq!(s.history[0].text, "hi 250");
    assert!(l.events.lock().unwrap().iter().any(|e| matches!(
        e,
        DomainEvent::SilenceDeadlineReached {
            at: SampleIndex(9600),
            ..
        }
    )));
    assert!(
        !l.effects
            .lock()
            .unwrap()
            .iter()
            .any(|e| matches!(e, Effect::EvaluateEvidence { .. }))
    );
}
#[tokio::test]
async fn w1_and_w4() {
    let stt = Arc::new(Stt(None));
    let text = Arc::new(model(TextOnly, YES));
    let log = Arc::new(Log::default());
    let workflows: Vec<Box<dyn WorkflowStrategy>> = vec![
        Box::new(SequentialWorkflow {
            stt: stt.clone(),
            decision: text.clone(),
        }),
        Box::new(MultimodalFusionWorkflow::Single {
            stt: stt.clone(),
            decision: Arc::new(model(Multimodal, YES)),
        }),
        Box::new(MultimodalFusionWorkflow::Dual {
            stt,
            ensemble: EnsembleDecisionAdapter::new(
                vec![(Arc::new(model(AudioOnly, YES)), 1.), (text, 1.)],
                1.,
                log.clone(),
            )
            .unwrap(),
        }),
    ];
    for w in workflows {
        let state = SessionState::new(
            SessionId("s".into()),
            StreamId("pcm".into()),
            StreamEpoch(0),
        );
        let s = SessionRunner::new(
            state,
            &HazardLadderPolicy::default(),
            Arc::from(w),
            Arc::new(Log::default()),
            RunMode::Replay,
        )
        .run(
            &mut Source(vec![frame(1600, 3300, 0), frame(0, 1600, 1)], None),
            &mut Vad,
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(s.history[0].text, "hi 250");
        assert_eq!(s.history[0].stream_ms, 300);
    }
    assert_eq!(log.records.lock().unwrap().len(), 2);
}
#[tokio::test]
async fn w2_ignore() {
    let slot = Arc::new(Mutex::new(None));
    let (s, l) = run(
        ParallelAudioWorkflow {
            stt: Arc::new(Stt(Some(slot.clone()))),
            decision: Arc::new(model(AudioOnly, [0., 0., 1.])),
            early_ignore_threshold: 0.9,
        },
        &HazardLadderPolicy::default(),
        RunMode::Replay,
        None,
    )
    .await;
    assert!(slot.lock().unwrap().as_ref().unwrap().is_cancelled());
    assert!(s.history.is_empty());
    assert!(matches!(
        l.effects.lock().unwrap().last(),
        Some(Effect::DiscardTurn {
            reason: DiscardReason::IgnoreThreshold,
            ..
        })
    ));
}
#[tokio::test]
async fn w3_paths() {
    for (p, count) in [(YES, 1), ([0.5, 0.5, 0.], 2)] {
        let (s, l) = run(
            CascadeWorkflow {
                tier1: Arc::new(model(AudioOnly, p)),
                tier2: Arc::new(model(TextOnly, YES)),
                stt: Some(Arc::new(Stt(None))),
                high_confidence_threshold: 0.9,
                max_entropy: 0.5,
            },
            &HazardLadderPolicy::default(),
            RunMode::Replay,
            None,
        )
        .await;
        assert_eq!(s.history.len(), 1);
        let records = l.records.lock().unwrap();
        assert_eq!(records.len(), count);
        assert_eq!(records[0].is_shadow, count == 2);
    }
}
#[tokio::test]
async fn late_respond() {
    let n = Arc::new(Notify::new());
    let mut m = model(AudioOnly, YES);
    m.2 = Some(n.clone());
    let (s, l) = run(
        ParallelAudioWorkflow {
            stt: Arc::new(Stt(None)),
            decision: Arc::new(m),
            early_ignore_threshold: 0.9,
        },
        &HazardLadderPolicy::default(),
        RunMode::Realtime,
        Some(n),
    )
    .await;
    assert_eq!(s.history.len(), 1);
    let effects = l.effects.lock().unwrap();
    assert!(
        effects.iter().any(
            |e| matches!(e,Effect::LogStaleEvent{token,..} if token.generation==Generation(1))
        )
    );
    assert!(effects.iter().any(|e| matches!(
        e,
        Effect::CommitTurn {
            generation: Generation(2),
            ..
        }
    )));
}
#[tokio::test]
async fn shadow() {
    let log = Arc::new(Log::default());
    let decision = Arc::new(
        ShadowDecisionAdapter::new(
            Arc::new(model(TextOnly, YES)),
            vec![Arc::new(model(TextOnly, [0., 0., 1.]))],
            1,
            log.clone(),
        )
        .unwrap(),
    );
    let (s, _) = run(
        SequentialWorkflow {
            stt: Arc::new(Stt(None)),
            decision,
        },
        &HazardLadderPolicy::default(),
        RunMode::Replay,
        None,
    )
    .await;
    assert_eq!(s.history.len(), 1);
    log.logged.notified().await;
    assert!(log.records.lock().unwrap()[0].is_shadow);
}
#[tokio::test]
async fn windows() {
    let a = WindowedBatchToStreamingAdapter {
        batch: Arc::new(Stt(None)),
        interval_ms: 100,
    };
    assert!(!a.is_native_streaming());
    let c = CancellationToken::new();
    let mut s = a.open_session(&SttOptions::default(), &c).await.unwrap();
    s.push_frame(&frame(0, 3200, 1)).await.unwrap();
    assert_eq!(
        s.next_revision(&c)
            .await
            .unwrap()
            .unwrap()
            .stable_prefix_len,
        0
    );
    assert_eq!(
        s.next_revision(&c)
            .await
            .unwrap()
            .unwrap()
            .stable_prefix_len,
        3
    );
    assert!(s.finalize(&c).await.unwrap().is_final);
}
#[tokio::test]
async fn virtual_time() {
    let clock = VirtualSampleClock::default();
    let c = CancellationToken::new();
    let wait = clock.sleep_ms(10, &c);
    tokio::pin!(wait);
    tokio::select! {biased;_= &mut wait=>panic!(),_=std::future::ready(())=>{}}
    clock.advance_to(SampleIndex(159)).unwrap();
    assert_eq!(clock.now_wall_ms(), 9);
    clock.advance_to(SampleIndex(160)).unwrap();
    wait.await;
    assert!(clock.advance_to(SampleIndex(0)).is_err());
}

#[tokio::test]
async fn injected_latency_fences_first_generation() {
    let resume = Arc::new(Notify::new());
    resume.notify_one();
    let (state, log) = run(
        SequentialWorkflow {
            stt: Arc::new(Stt(None)),
            decision: Arc::new(model(TextOnly, YES)),
        },
        &HazardLadderPolicy::default(),
        RunMode::ReplayWithLatency { latency_ms: 100 },
        Some(resume),
    )
    .await;
    assert_eq!(state.history.len(), 1);
    assert_eq!(state.history[0].stream_ms, 706);
    assert!(log.events.lock().unwrap().iter().any(|e|matches!(e,DomainEvent::DecisionEvaluated{at:SampleIndex(6400),token,..} if token.generation==Generation(1))));
    assert!(
        log.effects.lock().unwrap().iter().any(
            |e| matches!(e,Effect::LogStaleEvent{token,..} if token.generation==Generation(1))
        )
    );
}

#[tokio::test]
async fn eof_pads_post_roll() {
    let state = SessionState::new(
        SessionId("s".into()),
        StreamId("pcm".into()),
        StreamEpoch(0),
    );
    let mut runner = SessionRunner::new(
        state,
        &FixedSilencePolicy {
            commit_silence_ms: 500,
        },
        Arc::new(FixedSilenceWorkflow {
            stt: Some(Arc::new(Stt(None))),
        }),
        Arc::new(Log::default()),
        RunMode::Replay,
    );
    runner.vad_config.post_roll_ms = 300;
    let store = runner.store.clone();
    let s = runner
        .run(
            &mut Source(vec![frame(1600, 2400, 0), frame(0, 1600, 1)], None),
            &mut Vad,
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(s.history[0].text, "hi 400");
    let tail = AudioSpan::new(s.stream_id, s.epoch, SampleIndex(4000), SampleIndex(9600)).unwrap();
    assert_eq!(store.read_pcm_i16(&tail).unwrap(), vec![0; 5600]);
}

#[tokio::test]
async fn onset_across_frames_precedes_deadline() {
    let state = SessionState::new(
        SessionId("s".into()),
        StreamId("pcm".into()),
        StreamEpoch(0),
    );
    let frames = vec![
        frame(5920, 2400, 0),
        frame(5280, 640, 1),
        frame(4640, 640, 1),
        frame(1600, 3040, 0),
        frame(0, 1600, 1),
    ];
    let s = SessionRunner::new(
        state,
        &FixedSilencePolicy {
            commit_silence_ms: 200,
        },
        Arc::new(FixedSilenceWorkflow { stt: None }),
        Arc::new(Log::default()),
        RunMode::Replay,
    )
    .run(
        &mut Source(frames, None),
        &mut Vad,
        &CancellationToken::new(),
    )
    .await
    .unwrap();
    assert_eq!(s.history.len(), 1);
    assert_eq!(s.history[0].stream_ms, 570);
}

#[tokio::test]
async fn weighted_log_pool_and_temperature() {
    let log = Arc::new(Log::default());
    let ensemble = EnsembleDecisionAdapter::new(
        vec![
            (Arc::new(model(TextOnly, [16., 1., 1.])), 3.),
            (Arc::new(model(TextOnly, [1., 16., 1.])), 1.),
        ],
        0.5,
        log.clone(),
    )
    .unwrap();
    let (_, trace) = run(
        SequentialWorkflow {
            stt: Arc::new(Stt(None)),
            decision: Arc::new(ensemble),
        },
        &HazardLadderPolicy::default(),
        RunMode::Replay,
        None,
    )
    .await;
    let records = trace.records.lock().unwrap();
    let DecisionDistribution::TurnAction(p) = records[0].distribution else {
        panic!()
    };
    assert!((p.respond - 64. / 69.).abs() < 1e-12);
    assert!((p.wait - 4. / 69.).abs() < 1e-12);
    assert_eq!(log.records.lock().unwrap().len(), 2);
}

#[test]
fn whisper_diagnostics_flag_risk_without_filtering_text() {
    let mut diagnostics = SttDiagnostics::default();
    assert!(!whisper_hallucination_risk(&diagnostics));
    diagnostics.no_speech_prob = Some(0.92);
    diagnostics.avg_logprob = Some(-1.5);
    assert!(whisper_hallucination_risk(&diagnostics));
    diagnostics.no_speech_prob = None;
    diagnostics.compression_ratio = Some(3.);
    assert!(whisper_hallucination_risk(&diagnostics));
}

#[tokio::test]
async fn cancelled_window_session_rejects_further_audio() {
    let a = WindowedBatchToStreamingAdapter {
        batch: Arc::new(Stt(None)),
        interval_ms: 100,
    };
    let c = CancellationToken::new();
    let mut session = a.open_session(&SttOptions::default(), &c).await.unwrap();
    session.abort().await.unwrap();
    assert_eq!(
        session.push_frame(&frame(0, 1600, 1)).await,
        Err(PortError::Cancelled)
    );
}

#[tokio::test]
async fn wait_only_cascade_requires_confident_low_entropy_wait() {
    let boundary = TurnActionDistribution::new(0., 9., 1.).unwrap().entropy();
    for (p, threshold, max_entropy, local) in [
        ([0., 9., 1.], 0.9, boundary, true),
        ([0., 9., 1.], 0.91, 1., false),
        ([0., 9., 1.], 0.9, 0.1, false),
        ([6., 4., 0.], 0.4, 1., false),
        (YES, 0.9, 0.1, false),
        ([0., 0., 1.], 0.9, 0.1, false),
    ] {
        let workflow = WaitOnlyCascadeWorkflow {
            tier1: Arc::new(model(AudioOnly, p)),
            tier2: Arc::new(model(TextOnly, [0., 0., 1.])),
            stt: Some(Arc::new(Stt(None))),
            high_confidence_threshold: threshold,
            max_entropy,
        };
        assert_eq!(workflow.workflow_id(), "W3-wait-only");
        let (state, log) = run(
            workflow,
            &HazardLadderPolicy::default(),
            RunMode::Replay,
            None,
        )
        .await;
        assert!(state.history.is_empty());
        let records = log.records.lock().unwrap();
        if local {
            // Replay repeats Wait until the silence ceiling. Every rung must stay local.
            assert!(records.len() > 1);
            assert!(
                records
                    .iter()
                    .all(|r| r.modality == EvidenceModality::AudioOnly && !r.is_shadow)
            );
        } else {
            assert_eq!(records.len(), 2);
            assert!(records[0].is_shadow);
            assert_eq!(records[1].modality, EvidenceModality::TextOnly);
            assert!(!records[1].is_shadow);
        }
    }
}

#[tokio::test]
async fn audio_ignore_veto_is_opt_in_and_inclusive() {
    let log = Arc::new(Log::default());
    let ensemble = || {
        EnsembleDecisionAdapter::new(
            vec![
                (Arc::new(model(AudioOnly, [1., 0., 9.])), 1.),
                (Arc::new(model(TextOnly, YES)), 3.),
            ],
            1.,
            log.clone(),
        )
        .unwrap()
    };
    for invalid in [-0.1, 1.1, f64::NAN] {
        assert!(matches!(
            ensemble().with_audio_ignore_veto(invalid),
            Err(PortError::InvalidInput(_))
        ));
    }
    for threshold in [None, Some(0.91), Some(0.9)] {
        let ensemble = match threshold {
            Some(t) => ensemble().with_audio_ignore_veto(t).unwrap(),
            None => ensemble(),
        };
        let (state, trace) = run(
            MultimodalFusionWorkflow::Dual {
                stt: Arc::new(Stt(None)),
                ensemble,
            },
            &HazardLadderPolicy::default(),
            RunMode::Replay,
            None,
        )
        .await;
        let DecisionDistribution::TurnAction(p) = trace.records.lock().unwrap()[0].distribution
        else {
            panic!()
        };
        if threshold == Some(0.9) {
            assert!(p.ignore >= 0.9);
            assert!(state.history.is_empty());
        } else {
            assert_eq!(p.argmax(), TurnAction::Respond);
            assert_eq!(state.history.len(), 1);
        }
    }
    let records = log.records.lock().unwrap();
    assert_eq!(records.len(), 6);
    assert!(records.iter().all(|p| p.is_shadow));
}

/// Reports a fixed inference latency and records the inputs it was asked to evaluate.
struct Slow {
    inner: Model,
    latency_ms: u64,
    inputs: Mutex<Vec<DecisionInput>>,
}
fn slow(inner: Model, latency_ms: u64) -> Arc<Slow> {
    Arc::new(Slow {
        inner,
        latency_ms,
        inputs: Mutex::new(vec![]),
    })
}
#[async_trait]
impl TurnDecisionPort for Slow {
    fn spec(&self) -> &DecisionModelSpec {
        self.inner.spec()
    }
    async fn evaluate(
        &self,
        i: &DecisionInput,
        a: &dyn AudioStore,
        c: &CancellationToken,
    ) -> Result<PredictionRecord, PortError> {
        self.inputs.lock().unwrap().push(i.clone());
        let mut r = self.inner.evaluate(i, a, c).await?;
        r.latency_ms = self.latency_ms;
        Ok(r)
    }
}
#[derive(Default)]
struct Responder(Mutex<Vec<String>>);
#[async_trait]
impl ResponderPort for Responder {
    async fn commit_turn(
        &self,
        turn_id: TurnId,
        _: Option<&str>,
        _: &AudioSpan,
    ) -> Result<(), PortError> {
        self.0.lock().unwrap().push(format!("commit {}", turn_id.0));
        Ok(())
    }
    async fn duck(&self, _: u64) -> Result<(), PortError> {
        Ok(())
    }
    async fn unduck(&self, _: u64) -> Result<(), PortError> {
        Ok(())
    }
    async fn stop(&self, _: u64) -> Result<String, PortError> {
        Ok(String::new())
    }
    async fn prepare_turn(
        &self,
        turn_id: TurnId,
        transcript: Option<&str>,
        _: &AudioSpan,
    ) -> Result<(), PortError> {
        self.0.lock().unwrap().push(format!(
            "prepare {} {}",
            turn_id.0,
            transcript.unwrap_or("-")
        ));
        Ok(())
    }
    async fn cancel_prepared(&self, turn_id: TurnId) -> Result<(), PortError> {
        self.0.lock().unwrap().push(format!("cancel {}", turn_id.0));
        Ok(())
    }
}
/// Runs speech, a ~200 ms pause, then (when `resume`) more speech and a final pause.
async fn run_full(
    w: impl WorkflowStrategy + 'static,
    p: &dyn TurnPolicy,
    mode: RunMode,
    resume: bool,
    prepare_window_ms: u64,
    responder: Option<Arc<Responder>>,
) -> (SessionState, Arc<Log>) {
    let log = Arc::new(Log::default());
    let mut frames = vec![frame(0, 1600, 1), frame(1600, 3300, 0)];
    if resume {
        frames.extend([frame(4900, 1600, 1), frame(6500, 2400, 0)])
    }
    frames.reverse();
    let state = SessionState::new(
        SessionId("s".into()),
        StreamId("pcm".into()),
        StreamEpoch(0),
    )
    .with_prepare_window_ms(prepare_window_ms);
    let mut runner = SessionRunner::new(state, p, Arc::new(w), log.clone(), mode);
    runner.responder = responder.map(|r| r as Arc<dyn ResponderPort>);
    let state = runner
        .run(
            &mut Source(frames, None),
            &mut Vad,
            &CancellationToken::new(),
        )
        .await
        .unwrap();
    (state, log)
}
fn premature_cascade(tier2: Arc<Slow>) -> CascadeWorkflow {
    // Tier 1 is unsure, so its record becomes shadow telemetry with a huge latency
    // that recorded-latency replay must ignore.
    CascadeWorkflow {
        tier1: slow(model(AudioOnly, [0.5, 0.5, 0.]), 60_000),
        tier2,
        stt: Some(Arc::new(Stt(None))),
        high_confidence_threshold: 0.9,
        max_entropy: 0.5,
    }
}

#[tokio::test]
async fn recorded_latency_lets_resumed_speech_cancel_a_slow_premature_evaluation() {
    // Instant replay commits the premature first-pause decision.
    let tier2 = slow(model(TextOnly, YES), 100);
    let (instant, _) = run_full(
        premature_cascade(tier2.clone()),
        &HazardLadderPolicy::default(),
        RunMode::Replay,
        true,
        0,
        None,
    )
    .await;
    assert_eq!(instant.history.len(), 2);

    let tier2 = slow(model(TextOnly, YES), 100);
    let (state, log) = run_full(
        premature_cascade(tier2.clone()),
        &HazardLadderPolicy::default(),
        RunMode::ReplayWithRecordedLatency,
        true,
        0,
        None,
    )
    .await;
    // The 100 ms primary latency outlives the pause, so resumed speech fences generation 1.
    assert_eq!(state.history.len(), 1);
    assert_eq!(state.history[0].stream_ms, 706);
    let events = log.events.lock().unwrap();
    assert!(events.iter().any(|e| matches!(e,
        DomainEvent::DecisionEvaluated { at: SampleIndex(6400), token, prediction }
            if token.generation == Generation(1) && !prediction.is_shadow)));
    drop(events);
    assert!(log.effects.lock().unwrap().iter().any(
        |e| matches!(e, Effect::LogStaleEvent { token, .. } if token.generation == Generation(1))
    ));
    // The resumed turn's inputs carry the completed first pause.
    let inputs = tier2.inputs.lock().unwrap();
    let first = inputs.first().unwrap();
    assert_eq!(first.token.generation, Generation(1));
    assert_eq!(
        (
            first.timing.max_prior_pause_ms,
            first.timing.last_prior_pause_ms
        ),
        (0, 0)
    );
    let resumed = inputs
        .iter()
        .find(|i| i.token.generation == Generation(2))
        .unwrap();
    assert_eq!(resumed.timing.max_prior_pause_ms, 206);
    assert_eq!(
        resumed.timing.max_prior_pause_ms,
        resumed.timing.last_prior_pause_ms
    );
}

#[tokio::test]
async fn revocable_prepare_cancels_on_resumed_speech() {
    let responder = Arc::new(Responder::default());
    let (state, log) = run_full(
        SequentialWorkflow {
            stt: Arc::new(Stt(None)),
            decision: Arc::new(model(TextOnly, YES)),
        },
        &HazardLadderPolicy::default(),
        RunMode::Replay,
        true,
        200,
        Some(responder.clone()),
    )
    .await;
    assert_eq!(
        *responder.0.lock().unwrap(),
        [
            "prepare 1 hi 250",
            "cancel 1",
            "prepare 1 hi 556",
            "commit 1"
        ]
    );
    assert_eq!(state.history.len(), 1);
    assert_eq!(state.history[0].text, "hi 556");
    // The runner dropped the revoked deadline instead of relying on the reducer fence.
    let events = log.events.lock().unwrap();
    let deadlines: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            DomainEvent::CommitDeadlineReached { token, .. } => Some(token.generation),
            _ => None,
        })
        .collect();
    assert_eq!(deadlines, [Generation(2)]);
}

#[tokio::test]
async fn revocable_prepare_commits_on_deadline() {
    let responder = Arc::new(Responder::default());
    let (state, log) = run_full(
        SequentialWorkflow {
            stt: Arc::new(Stt(None)),
            decision: Arc::new(model(TextOnly, YES)),
        },
        &HazardLadderPolicy::default(),
        RunMode::Replay,
        false,
        200,
        Some(responder.clone()),
    )
    .await;
    assert_eq!(
        *responder.0.lock().unwrap(),
        ["prepare 1 hi 250", "commit 1"]
    );
    assert_eq!(state.history.len(), 1);
    let events = log.events.lock().unwrap();
    let evaluated = events
        .iter()
        .find_map(|e| match e {
            DomainEvent::DecisionEvaluated { at, .. } => Some(*at),
            _ => None,
        })
        .unwrap();
    assert!(events.iter().any(|e| matches!(e,
        DomainEvent::CommitDeadlineReached { at, .. } if at.0 == evaluated.0 + 3200)));
    assert_eq!(state.history[0].stream_ms, (evaluated.0 + 3200) / 16);
}

struct CountingStt(Stt, Mutex<Vec<AudioSpan>>);
#[async_trait]
impl BatchSttPort for CountingStt {
    fn model_id(&self) -> &str {
        "counting"
    }
    async fn transcribe(
        &self,
        s: &AudioSpan,
        a: &dyn AudioStore,
        o: &SttOptions,
        c: &CancellationToken,
    ) -> Result<TranscriptRevision, PortError> {
        self.1.lock().unwrap().push(s.clone());
        self.0.transcribe(s, a, o, c).await
    }
}

#[tokio::test]
async fn stt_is_reused_across_rungs_of_one_pause() {
    for (resume, pauses) in [(false, 1), (true, 2)] {
        let stt = Arc::new(CountingStt(Stt(None), Mutex::new(vec![])));
        let decision = slow(model(TextOnly, [0., 1., 0.]), 0);
        let (_, log) = run_full(
            SequentialWorkflow {
                stt: stt.clone(),
                decision: decision.clone(),
            },
            &HazardLadderPolicy::default(),
            RunMode::Replay,
            resume,
            0,
            None,
        )
        .await;
        let spans = stt.1.lock().unwrap();
        let evaluations = decision.inputs.lock().unwrap();
        assert!(evaluations.len() >= 2 * pauses, "{}", evaluations.len());
        // One transcription per distinct pause span, however many rungs evaluated it.
        assert_eq!(spans.len(), pauses);
        if pauses == 2 {
            assert_ne!(spans[0], spans[1]);
        }
        // Every rung saw the transcript of its own pause span.
        for i in evaluations.iter() {
            let covered = &i.evidence.transcript.as_ref().unwrap().covered_audio;
            assert_eq!(
                covered,
                &spans[usize::from(i.token.generation == Generation(2))]
            );
        }
        assert!(log.records.lock().unwrap().len() >= 2 * pauses);
    }
}

struct GatedStt {
    calls: Mutex<Vec<(AudioSpan, CancellationToken)>>,
    started: Arc<Notify>,
    release: Notify,
}
#[async_trait]
impl BatchSttPort for GatedStt {
    fn model_id(&self) -> &str {
        "gated"
    }
    async fn transcribe(
        &self,
        s: &AudioSpan,
        a: &dyn AudioStore,
        o: &SttOptions,
        c: &CancellationToken,
    ) -> Result<TranscriptRevision, PortError> {
        a.read_pcm_i16(s)?;
        self.calls.lock().unwrap().push((s.clone(), c.clone()));
        self.started.notify_one();
        self.release.notified().await;
        Stt(None).transcribe(s, a, o, c).await
    }
}
#[tokio::test]
async fn eager_inflight_matches_only_exact_spans() {
    let no_pre_roll = |post_roll_ms| VadSegmenterConfig {
        pre_roll_ms: 0,
        post_roll_ms,
        ..Default::default()
    };
    for (config, expected_calls, eager_end) in [
        (VadSegmenterConfig::default(), 1, 10400),
        (no_pre_roll(0), 1, 8000),
        (no_pre_roll(180), 2, 10400),
    ] {
        let stt = Arc::new(GatedStt {
            calls: Default::default(),
            started: Arc::new(Notify::new()),
            release: Notify::new(),
        });
        let decision = slow(model(TextOnly, [0., 1., 0.]), 0);
        let policy = HazardLadderPolicy::default();
        let log = Arc::new(Log::default());
        let mut runner = SessionRunner::new(
            SessionState::new(
                SessionId("s".into()),
                StreamId("pcm".into()),
                StreamEpoch(0),
            ),
            &policy,
            Arc::new(SequentialWorkflow {
                stt: stt.clone(),
                decision: decision.clone(),
            }),
            log.clone(),
            RunMode::Replay,
        );
        assert!(!runner.eager_stt_on_speech_stop);
        runner.eager_stt_on_speech_stop = true;
        let post = config.post_roll_ms;
        let start = 6400 - usize::try_from(config.pre_roll_ms * 16).unwrap();
        runner.vad_config = config;
        let mut speech = frame(6400, 1600, 1);
        speech.samples[1..].fill(3000);
        let mut background = frame(0, 6400, 0);
        background.samples[1600..].fill(100);
        // Mark the first sample expected by the STT double, including VAD pre-roll.
        if start < background.samples.len() {
            background.samples[start] = 1;
        }
        let expected = extract_audio_levels(
            &[&background.samples[start..], &speech.samples].concat(),
            &background.samples[start.saturating_sub(4800)..start],
        );
        let mut source = Source(
            vec![
                frame(12000, 1600, 0),
                frame(10400, 1600, 0),
                frame(8000, 2400, 0),
                speech,
                background,
            ],
            Some(stt.started.clone()),
        );
        let cancel = CancellationToken::new();
        let mut vad = Vad;
        let run = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            runner.run(&mut source, &mut vad, &cancel),
        );
        tokio::pin!(run);
        tokio::select! {
            result=&mut run=>panic!("finished before STT {result:?}"),
            _=log.evaluating.notified()=>{}
        }
        assert!(decision.inputs.lock().unwrap().is_empty());
        assert_eq!(stt.calls.lock().unwrap().len(), expected_calls);
        stt.release.notify_waiters();
        run.await.unwrap().unwrap();
        let calls = stt.calls.lock().unwrap();
        assert_eq!(calls.len(), expected_calls);
        assert_eq!(calls[0].0.end(), SampleIndex(eager_end));
        let inputs = decision.inputs.lock().unwrap();
        assert!(inputs.len() > 1);
        for i in inputs.iter() {
            assert_eq!(i.evidence.audio_levels, expected);
            assert_eq!(
                i.evidence.transcript.as_ref().unwrap().covered_audio.end(),
                SampleIndex(8000 + post * 16)
            );
        }
    }
}
