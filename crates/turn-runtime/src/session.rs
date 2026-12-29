use crate::*;
use futures::{
    FutureExt,
    future::{BoxFuture, Shared},
};
use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;
use turn_domain::*;
use turn_ports::*;

#[derive(Clone, Copy, Debug)]
pub enum RunMode {
    Replay,
    ReplayWithLatency {
        latency_ms: u64,
    },
    /// Deliver each result after the largest `latency_ms` its non-shadow predictions
    /// recorded, so speech arriving during inference fences stale evaluations.
    ReplayWithRecordedLatency,
    Realtime,
}
struct Completion {
    token: OperationToken,
    output: EvaluationOutput,
}
enum Delivery {
    Deadline(DomainEvent),
    Result(Completion),
}
type PauseId = (TurnId, Generation);
type PendingStt = Shared<BoxFuture<'static, Result<TranscriptRevision, PortError>>>;
struct EagerStt {
    id: PauseId,
    span: AudioSpan,
    stt: Arc<dyn BatchSttPort>,
    pending: PendingStt,
    _cancel: tokio_util::sync::DropGuard,
}
// Scope the shared result to one evaluation. Parallel audio and cascade stages
// can still finish without waiting for (or even needing) the transcript.
tokio::task_local! {static EAGER: EagerStt;}
pub(crate) fn matching_stt(
    stt: &Arc<dyn BatchSttPort>,
    span: &AudioSpan,
    token: &OperationToken,
) -> Option<PendingStt> {
    EAGER
        .try_with(|e| {
            (e.id == (token.turn_id, token.generation)
                && &e.span == span
                && Arc::ptr_eq(stt, &e.stt))
            .then(|| e.pending.clone())
        })
        .ok()
        .flatten()
}

pub struct SessionRunner<'a> {
    state: SessionState,
    policy: &'a dyn TurnPolicy,
    workflow: Arc<dyn WorkflowStrategy>,
    trace: Arc<dyn TraceSink>,
    mode: RunMode,
    pub eager_stt_on_speech_stop: bool,
    eager: Option<EagerStt>,
    levels: Option<(PauseId, Option<AudioLevelFeatures>)>,
    pub vad_config: VadSegmenterConfig,
    pub store: RingBufferAudioStore,
    pub responder: Option<Arc<dyn ResponderPort>>,
    clock: VirtualSampleClock,
    wall: RealtimeClock,
    active: HashMap<(TurnId, Generation), CancellationToken>,
    jobs: JoinSet<Completion>,
    scheduled: Vec<(SampleIndex, Delivery)>,
    root: CancellationToken,
}
impl<'a> SessionRunner<'a> {
    pub fn new(
        state: SessionState,
        policy: &'a dyn TurnPolicy,
        workflow: Arc<dyn WorkflowStrategy>,
        trace: Arc<dyn TraceSink>,
        mode: RunMode,
    ) -> Self {
        Self {
            state,
            policy,
            workflow,
            trace,
            mode,
            eager_stt_on_speech_stop: false,
            eager: None,
            levels: None,
            vad_config: Default::default(),
            store: Default::default(),
            responder: None,
            clock: Default::default(),
            wall: Default::default(),
            active: Default::default(),
            jobs: JoinSet::new(),
            scheduled: vec![],
            root: CancellationToken::new(),
        }
    }
    fn time(&self) -> (u64, u64) {
        let stream = self.clock.now_wall_ms();
        (
            stream,
            if matches!(self.mode, RunMode::Realtime) {
                self.wall.now_wall_ms()
            } else {
                stream
            },
        )
    }
    pub async fn run(
        mut self,
        source: &mut dyn AudioSource,
        vad: &mut dyn VadPort,
        cancel: &CancellationToken,
    ) -> Result<SessionState, PortError> {
        self.root = cancel.child_token();
        let guard = self.root.clone().drop_guard();
        tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(PortError::Cancelled),
            result = self.drive(source, vad) => result?,
        }
        guard.disarm();
        Ok(self.state)
    }
    async fn drive(
        &mut self,
        source: &mut dyn AudioSource,
        vad: &mut dyn VadPort,
    ) -> Result<(), PortError> {
        let mut segmenter = VadSegmenter::new(self.vad_config.clone());
        let root = self.root.clone();
        let mut audio_end = SampleIndex(0);
        loop {
            // Keep a pending source read alive across completions, even for non-cancel-safe sources.
            let next = source.next_input(&root);
            tokio::pin!(next);
            let frame = loop {
                tokio::select! {
                    biased;
                    done = self.jobs.join_next(),
                        if !self.jobs.is_empty() && segmenter.pending_onset().is_none() =>
                            self.joined(done).await?,
                    f = &mut next => break f?,
                }
            };
            let f = match frame {
                None => break,
                Some(SessionInput::Audio(f)) => f,
                Some(SessionInput::PlaybackStarted { epoch }) => {
                    self.dispatch(DomainEvent::AssistantPlaybackStarted {
                        at: self.clock.now(),
                        playback_epoch: epoch,
                    })
                    .await?;
                    continue;
                }
                Some(SessionInput::PlaybackFinished { epoch, spoken_text }) => {
                    self.dispatch(DomainEvent::AssistantPlaybackFinished {
                        at: self.clock.now(),
                        playback_epoch: epoch,
                        spoken_text,
                    })
                    .await?;
                    continue;
                }
            };
            if f.stream_id != self.state.stream_id || f.epoch != self.state.epoch {
                return Err(invalid("unexpected session stream"));
            }
            let span = self.store.append(&f)?;
            for o in vad.observe(&f)? {
                if o.span.stream_id != span.stream_id
                    || o.span.epoch != span.epoch
                    || o.span.end() > span.end()
                {
                    return Err(invalid("VAD outside stream"));
                }
                if let Some(event) = segmenter.observe(&o)? {
                    let at = match event {
                        DomainEvent::SpeechStarted { at, .. }
                        | DomainEvent::SpeechStopped { at, .. } => at,
                        _ => unreachable!(),
                    };
                    self.advance(at, false).await?;
                    self.dispatch(event).await?;
                }
            }
            audio_end = span.end();
            // Hold deliveries from the tentative onset until hysteresis resolves.
            if let Some(at) = segmenter.pending_onset() {
                self.advance(at, false).await?;
            } else {
                self.advance(audio_end, true).await?;
            }
        }
        self.advance(audio_end, true).await?;
        // At EOF drive pending silence rungs and delayed results without a wall-time wait.
        while !self.scheduled.is_empty() || !self.jobs.is_empty() {
            if let Some(next) = self.scheduled.iter().map(|(at, _)| *at).min() {
                if matches!(self.state.user, UserTurnState::Paused { .. }) {
                    while audio_end < next {
                        let count =
                            usize::try_from((next.0 - audio_end.0).min(1600)).expect("100ms block");
                        audio_end = self
                            .store
                            .append(&AudioFrame {
                                stream_id: self.state.stream_id.clone(),
                                epoch: self.state.epoch,
                                start: audio_end,
                                captured_wall_ms: None,
                                samples: vec![0; count],
                            })?
                            .end();
                    }
                }
                self.advance(next, true).await?;
            } else {
                let done = self.jobs.join_next().await;
                self.joined(done).await?;
            }
        }
        Ok(())
    }
    async fn joined(
        &mut self,
        done: Option<Result<Completion, tokio::task::JoinError>>,
    ) -> Result<(), PortError> {
        let result = done
            .expect("nonempty job set")
            .map_err(|e| PortError::Backend(e.to_string()))?;
        self.complete(result).await
    }
    async fn advance(&mut self, to: SampleIndex, inclusive: bool) -> Result<(), PortError> {
        while let Some((idx, at)) = self
            .scheduled
            .iter()
            .enumerate()
            .map(|(i, (at, _))| (i, *at))
            .min_by_key(|(_, at)| *at)
        {
            if at > to || (!inclusive && at == to) {
                break;
            }
            self.clock.advance_to(at.max(self.clock.now()))?;
            match self.scheduled.remove(idx).1 {
                Delivery::Deadline(e) => self.dispatch(e).await?,
                Delivery::Result(r) => self.complete(r).await?,
            }
        }
        self.clock.advance_to(to.max(self.clock.now()))
    }
    async fn complete(
        &mut self,
        Completion { token, output }: Completion,
    ) -> Result<(), PortError> {
        self.active.remove(&(token.turn_id, token.generation));
        let at = self.clock.now();
        if let Some(transcript) = output.transcript {
            self.dispatch(DomainEvent::TranscriptRevised {
                token: token.clone(),
                at,
                transcript,
            })
            .await?;
        }
        let mut primary = false;
        for prediction in output.predictions {
            primary |= !prediction.is_shadow;
            self.trace.record_prediction(at.to_stream_ms(), &prediction);
            self.dispatch(DomainEvent::DecisionEvaluated {
                token: token.clone(),
                at,
                prediction,
            })
            .await?;
        }
        for (stage, reason) in output.failures {
            self.dispatch(DomainEvent::InferenceFailed {
                token: token.clone(),
                at,
                stage,
                reason,
            })
            .await?;
            primary = true;
        }
        if !primary {
            self.dispatch(DomainEvent::InferenceFailed {
                at,
                token,
                stage: InferenceStage::Decision,
                reason: "missing primary prediction".into(),
            })
            .await?
        }
        Ok(())
    }
    async fn dispatch(&mut self, event: DomainEvent) -> Result<(), PortError> {
        let mut queue = VecDeque::from([event]);
        let (stream, wall) = self.time();
        while let Some(e) = queue.pop_front() {
            self.trace.record_event(stream, wall, &e);
            let stopped = matches!(e, DomainEvent::SpeechStopped { .. });
            let (state, effects) = TurnReducer::reduce(self.state.clone(), e, self.policy);
            self.state = state;
            if stopped
                && matches!(self.state.user, UserTurnState::Paused { .. })
                && effects
                    .iter()
                    .any(|e| matches!(e, Effect::ScheduleSilenceDeadline { .. }))
            {
                self.begin_pause()?;
            }
            for mut effect in effects {
                if let Effect::CommitTurn {
                    turn_span,
                    transcript,
                    ..
                } = &mut effect
                    && let Some(stt) = self.workflow.commit_stt()
                {
                    let _lease = self.store.retain(turn_span)?;
                    let t = stt
                        .transcribe(turn_span, &self.store, &SttOptions::default(), &self.root)
                        .await?;
                    self.state.history.last_mut().expect("user commit").text = t.text.clone();
                    *transcript = Some(t.text);
                }
                self.trace.record_effect(stream, wall, &effect);
                match effect {
                    Effect::ScheduleSilenceDeadline {
                        token,
                        fire_at,
                        silence_ms,
                    } => self.scheduled.push((
                        fire_at,
                        Delivery::Deadline(DomainEvent::SilenceDeadlineReached {
                            at: fire_at,
                            token,
                            silence_ms,
                        }),
                    )),
                    Effect::CancelOperations {
                        turn_id,
                        stale_generation,
                    } => {
                        let id = (turn_id, stale_generation);
                        if self.eager.as_ref().is_some_and(|e| e.id == id) {
                            self.eager = None;
                        }
                        if self.levels.is_some_and(|(key, _)| key == id) {
                            self.levels = None;
                        }
                        if let Some(c) = self.active.remove(&(turn_id, stale_generation)) {
                            c.cancel()
                        }
                        // Drop obsolete timers but deliver late results to the reducer for tracing.
                        self.scheduled.retain(|(_, item)| {
                            !matches!(item,
                                Delivery::Deadline(
                                    DomainEvent::SilenceDeadlineReached { token, .. }
                                    | DomainEvent::CommitDeadlineReached { token, .. }
                                )
                                if (token.turn_id, token.generation) == (turn_id, stale_generation)
                            )
                        });
                    }
                    Effect::EvaluateEvidence {
                        token,
                        turn_span,
                        silence_ms,
                        ..
                    } => self.launch(token, turn_span, silence_ms).await?,
                    Effect::CommitTurn {
                        turn_id,
                        transcript,
                        turn_span,
                        ..
                    } => {
                        if let Some(r) = &self.responder {
                            r.commit_turn(turn_id, transcript.as_deref(), &turn_span)
                                .await?
                        }
                    }
                    Effect::DuckPlayback { playback_epoch } => {
                        if let Some(r) = &self.responder {
                            r.duck(playback_epoch).await?
                        }
                    }
                    Effect::UnduckPlayback { playback_epoch } => {
                        if let Some(r) = &self.responder {
                            r.unduck(playback_epoch).await?
                        }
                    }
                    Effect::StopPlayback { playback_epoch } => {
                        if let Some(r) = &self.responder {
                            queue.push_back(DomainEvent::AssistantPlaybackStopped {
                                at: self.clock.now(),
                                playback_epoch,
                                spoken_text: r.stop(playback_epoch).await?,
                            })
                        }
                    }
                    Effect::LogStaleEvent { .. } | Effect::DiscardTurn { .. } => {}
                    Effect::ScheduleCommitDeadline {
                        token,
                        fire_at,
                        reason,
                    } => self.scheduled.push((
                        fire_at,
                        Delivery::Deadline(DomainEvent::CommitDeadlineReached {
                            at: fire_at,
                            token,
                            reason,
                        }),
                    )),
                    Effect::PrepareTurn {
                        turn_id,
                        transcript,
                        turn_span,
                        ..
                    } => {
                        if let Some(r) = &self.responder {
                            r.prepare_turn(turn_id, transcript.as_deref(), &turn_span)
                                .await?
                        }
                    }
                    Effect::CancelPreparedTurn { turn_id, .. } => {
                        if let Some(r) = &self.responder {
                            r.cancel_prepared(turn_id).await?
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn begin_pause(&mut self) -> Result<(), PortError> {
        let d = self.state.draft.as_ref().expect("paused draft");
        let id = (d.turn_id, d.generation);
        let retained = self.store.retained_span()?;
        let end = d
            .last_speech_end
            .expect("stopped speech")
            .min(retained.end());
        let start = d.segments[0]
            .pre_roll_start
            .max(retained.start())
            .min(end);
        let span = |a, b| {
            AudioSpan::new(self.state.stream_id.clone(), self.state.epoch, a, b)
                .map_err(|_| invalid("invalid speech range"))
        };
        let speech = span(start, end)?;
        let pre = span(
            SampleIndex(start.0.saturating_sub(4800)).max(retained.start()),
            start,
        )?;
        self.levels = Some((
            id,
            extract_audio_levels(
                &self.store.read_pcm_i16(&speech)?,
                &self.store.read_pcm_i16(&pre)?,
            ),
        ));
        if self.eager_stt_on_speech_stop
            && let Some(stt) = self.workflow.evaluation_stt()
        {
            let store = self.store.clone();
            // Stop confirmation may already have captured the full post-roll.
            let post_roll_end = d.segments.last().expect("paused turn").post_roll_end;
            let eager_span = span(start, post_roll_end.min(retained.end()).max(start))?;
            let lease = store.retain(&eager_span)?;
            let span = eager_span.clone();
            let recognizer = stt.clone();
            // CancelOperations must reach the recognizer even after rung zero
            // has taken ownership of the shared future.
            let operation = self.root.child_token();
            let c = operation.child_token();
            self.active.insert(id, operation);
            let guard = c.clone().drop_guard();
            let job = tokio::spawn(async move {
                let _lease = lease;
                let opts = SttOptions::default();
                tokio::select! {biased;
                    _=c.cancelled()=>Err(PortError::Cancelled),
                    result=recognizer.transcribe(&span,&store,&opts,&c)=>result,
                }
            });
            let pending = async move { job.await.map_err(|e| PortError::Backend(e.to_string()))? }
                .boxed()
                .shared();
            self.eager = Some(EagerStt {
                id,
                span: eager_span,
                stt,
                pending,
                _cancel: guard,
            });
        }
        Ok(())
    }
    async fn launch(
        &mut self,
        token: OperationToken,
        span: AudioSpan,
        silence_ms: u64,
    ) -> Result<(), PortError> {
        let d = self
            .state
            .draft
            .as_ref()
            .expect("evaluation requires paused draft");
        let stream_ms = self.clock.now_wall_ms();
        let retained = self.store.retained_span()?;
        let clamped_start = span.start().max(retained.start()).min(retained.end());
        let clamped_end = span.end().max(clamped_start).min(retained.end());
        let span = AudioSpan::new(
            span.stream_id.clone(),
            span.epoch,
            clamped_start,
            clamped_end,
        )
        .unwrap_or(span);
        let live_end = self.clock.now().min(retained.end()).max(span.end());
        let live_span = AudioSpan::new(span.stream_id.clone(), span.epoch, span.start(), live_end)
            .unwrap_or_else(|_| span.clone());
        let input = DecisionInput {
            token: token.clone(),
            stream_ms,
            schema: if matches!(self.state.assistant, AssistantState::Responding { .. }) {
                DecisionSchema::BargeInAction
            } else {
                DecisionSchema::TurnAction
            },
            history: self.state.history.clone(),
            assistant_state: self.state.assistant,
            timing: TurnTiming {
                speech_ms: SampleIndex(d.segments.iter().map(|s| s.end.0 - s.start.0).sum())
                    .to_stream_ms(),
                silence_ms,
                pause_count: d.pause_count,
                ms_since_assistant: self
                    .state
                    .history
                    .iter()
                    .rev()
                    .find(|t| t.role == ConversationRole::Assistant)
                    .map(|t| stream_ms.saturating_sub(t.stream_ms)),
                max_prior_pause_ms: d.max_prior_pause_ms(),
                last_prior_pause_ms: d.last_prior_pause_ms(),
            },
            evidence: TurnEvidence {
                audio_levels: self
                    .levels
                    .filter(|(id, _)| *id == (token.turn_id, token.generation))
                    .and_then(|(_, v)| v),
                transcript: d.latest_transcript.clone(),
                audio_span: Some(span.clone()),
                live_audio_span: Some(live_span.clone()),
                max_audio_tail_ms: None,
            },
        };
        let store = self.store.clone();
        let lease = store.retain(&live_span)?;
        let workflow = self.workflow.clone();
        let c = self
            .active
            .entry((token.turn_id, token.generation))
            .or_insert_with(|| self.root.child_token())
            .clone();
        let eager = self
            .eager
            .take()
            .filter(|e| e.id == (token.turn_id, token.generation) && e.span == span);
        let work = async move {
            let _lease = lease;
            let evaluation = workflow.execute_evaluation(&input, &store, &c);
            let output = if let Some(e) = eager {
                EAGER.scope(e, evaluation).await
            } else {
                evaluation.await
            };
            Completion { token, output }
        };
        if matches!(self.mode, RunMode::Realtime) {
            self.jobs.spawn(work);
        } else {
            let completion = work.await;
            let delay = match self.mode {
                RunMode::ReplayWithLatency { latency_ms } => latency_ms,
                RunMode::ReplayWithRecordedLatency => completion
                    .output
                    .predictions
                    .iter()
                    .filter(|p| !p.is_shadow)
                    .map(|p| p.latency_ms)
                    .max()
                    .unwrap_or(0),
                RunMode::Replay | RunMode::Realtime => 0,
            };
            let at = SampleIndex(
                delay
                    .checked_mul(16)
                    .and_then(|n| self.clock.now().0.checked_add(n))
                    .ok_or_else(|| invalid("latency overflow"))?,
            );
            self.scheduled.push((at, Delivery::Result(completion)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    struct Pending(tokio::sync::mpsc::UnboundedSender<CancellationToken>);
    impl TraceSink for Pending {
        fn record_event(&self, _: u64, _: u64, _: &DomainEvent) {}
        fn record_effect(&self, _: u64, _: u64, _: &Effect) {}
        fn record_prediction(&self, _: u64, _: &PredictionRecord) {}
    }
    #[async_trait]
    impl BatchSttPort for Pending {
        fn model_id(&self) -> &str {
            "pending"
        }
        async fn transcribe(
            &self,
            _: &AudioSpan,
            _: &dyn AudioStore,
            _: &SttOptions,
            c: &CancellationToken,
        ) -> Result<TranscriptRevision, PortError> {
            self.0.send(c.clone()).unwrap();
            std::future::pending().await
        }
    }
    #[async_trait]
    impl WorkflowStrategy for Pending {
        fn workflow_id(&self) -> &str {
            "test"
        }
        fn evaluation_stt(&self) -> Option<Arc<dyn BatchSttPort>> {
            Some(Arc::new(Pending(self.0.clone())))
        }
        async fn execute_evaluation(
            &self,
            _: &DecisionInput,
            _: &dyn AudioStore,
            _: &CancellationToken,
        ) -> EvaluationOutput {
            panic!("no deadline yet")
        }
    }
    #[tokio::test]
    async fn eager_cancelled_before_first_deadline() {
        let at = SampleIndex(2000);
        for event in [
            DomainEvent::SpeechStarted {
                at,
                pre_roll_start: at,
            },
            DomainEvent::AudioDiscontinuity {
                at,
                new_epoch: StreamEpoch(1),
                dropped_ms: 50,
            },
        ] {
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            let workflow = Arc::new(Pending(tx));
            let policy = HazardLadderPolicy::default();
            let stream_id = StreamId("pcm".into());
            let state = SessionState::new(SessionId("s".into()), stream_id.clone(), StreamEpoch(0));
            let mut runner = SessionRunner::new(
                state,
                &policy,
                workflow.clone(),
                workflow,
                RunMode::Realtime,
            );
            runner.eager_stt_on_speech_stop = true;
            runner
                .store
                .append(&AudioFrame {
                    stream_id,
                    epoch: StreamEpoch(0),
                    start: SampleIndex(0),
                    captured_wall_ms: None,
                    samples: vec![42; 2000],
                })
                .unwrap();
            runner
                .dispatch(DomainEvent::SpeechStarted {
                    at: SampleIndex(0),
                    pre_roll_start: SampleIndex(0),
                })
                .await
                .unwrap();
            runner
                .dispatch(DomainEvent::SpeechStopped {
                    at: SampleIndex(1600),
                    post_roll_end: SampleIndex(4000),
                })
                .await
                .unwrap();
            assert_eq!(runner.eager.as_ref().unwrap().span.end(), SampleIndex(2000));
            let cancel = rx.recv().await.unwrap();
            assert!(!cancel.is_cancelled());
            runner.dispatch(event).await.unwrap();
            assert!(cancel.is_cancelled());
            assert!(runner.eager.is_none() && runner.levels.is_none() && runner.active.is_empty());
        }
    }
}
