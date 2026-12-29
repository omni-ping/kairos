use crate::*;
use DomainEvent::*;
use UserTurnState::*;

struct Resolution {
    at: SampleIndex,
    elapsed_silence_ms: u64,
    p: Option<TurnActionDistribution>,
    ctx: PolicyContext,
    outcome: PolicyOutcome,
}

pub type ConversationHistory = Vec<ConversationTurn>;

#[derive(Debug, Clone, PartialEq)]
pub struct SessionState {
    pub session_id: SessionId,
    pub stream_id: StreamId,
    pub epoch: StreamEpoch,
    pub user: UserTurnState,
    pub assistant: AssistantState,
    pub draft: Option<TurnDraft>,
    pub history: ConversationHistory,
    /// Default revocable delay in milliseconds. Policies may override it at commit time.
    pub prepare_window_ms: u64,
    last_turn: u64,
    last_operation: u64,
    last_evidence: Option<TurnActionDistribution>,
    /// Silence rung currently awaiting a primary prediction.
    evaluating_ms: Option<u64>,
    /// Speculative response awaiting its commit deadline. Tracked apart from
    /// `assistant` because playback events may overwrite that state.
    prepared: Option<(TurnId, Generation)>,
}

impl SessionState {
    pub fn new(session_id: SessionId, stream_id: StreamId, epoch: StreamEpoch) -> Self {
        Self {
            session_id,
            stream_id,
            epoch,
            user: Listening,
            assistant: AssistantState::Idle,
            draft: None,
            history: vec![],
            prepare_window_ms: 0,
            last_turn: 0,
            last_operation: 0,
            last_evidence: None,
            evaluating_ms: None,
            prepared: None,
        }
    }

    pub fn with_prepare_window_ms(mut self, ms: u64) -> Self {
        self.prepare_window_ms = ms;
        self
    }

    fn token(&mut self) -> OperationToken {
        self.last_operation = self
            .last_operation
            .checked_add(1)
            .expect("operation id exhausted");
        OperationToken {
            session_id: self.session_id.clone(),
            turn_id: self.active().turn_id,
            generation: self.active().generation,
            snapshot_id: SnapshotId(self.last_operation),
            operation_id: OperationId(self.last_operation),
        }
    }

    fn context(&self) -> PolicyContext {
        let d = self.active();
        PolicyContext {
            pause_count: d.pause_count,
            max_prior_pause_ms: d.max_prior_pause_ms(),
            last_prior_pause_ms: d.last_prior_pause_ms(),
            has_assistant_prompt: self
                .history
                .last()
                .is_some_and(|t| t.role == ConversationRole::Assistant),
        }
    }

    /// Revoke an in-flight speculative response, if any.
    fn cancel_prepared(&mut self, out: &mut Vec<Effect>) {
        if let Some((turn_id, generation)) = self.prepared.take() {
            self.finish_preparing();
            out.push(Effect::CancelPreparedTurn {
                turn_id,
                generation,
            });
        }
    }

    fn finish_preparing(&mut self) {
        if matches!(self.assistant, AssistantState::Preparing { .. }) {
            self.assistant = AssistantState::Idle;
        }
    }

    fn active(&self) -> &TurnDraft {
        self.draft.as_ref().expect("active turn")
    }
    fn span(&self) -> AudioSpan {
        let segments = &self.active().segments;
        AudioSpan::new(
            self.stream_id.clone(),
            self.epoch,
            segments[0].pre_roll_start,
            segments.last().expect("paused turn").post_roll_end,
        )
        .expect("ordered speech segments")
    }

    fn schedule(&mut self, start: SampleIndex, rung_index: usize, silence_ms: u64) -> Effect {
        self.user = Paused {
            silence_started_at: start,
            rung_index,
        };
        let token = self.token();
        let fire_at = SampleIndex(
            start
                .0
                .checked_add(SampleIndex::from_stream_ms(silence_ms).0)
                .expect("deadline overflow"),
        );
        Effect::ScheduleSilenceDeadline {
            token,
            fire_at,
            silence_ms,
        }
    }

    fn start(&mut self, at: SampleIndex, pre_roll_start: SampleIndex, out: &mut Vec<Effect>) {
        match self.user {
            Listening => {
                self.last_turn = self.last_turn.checked_add(1).expect("turn id exhausted");
                self.draft = Some(TurnDraft {
                    turn_id: TurnId(self.last_turn),
                    generation: Generation(1),
                    started_at: at,
                    segments: vec![],
                    latest_transcript: None,
                    latest_predictions: vec![],
                    last_speech_end: None,
                    pause_count: 0,
                    completed_pauses_ms: vec![],
                });
                if let AssistantState::Responding {
                    playback_epoch,
                    ducked: false,
                } = self.assistant
                {
                    self.assistant = AssistantState::Responding {
                        playback_epoch,
                        ducked: true,
                    };
                    out.push(Effect::DuckPlayback { playback_epoch });
                }
            }
            Paused {
                silence_started_at, ..
            } if at >= silence_started_at => {
                self.cancel_prepared(out);
                let d = self.draft.as_mut().expect("paused turn");
                out.push(d.cancel());
                d.record_pause(
                    SampleIndex(at.0.saturating_sub(silence_started_at.0)).to_stream_ms(),
                );
                d.generation =
                    Generation(d.generation.0.checked_add(1).expect("generation exhausted"));
                d.pause_count = d.pause_count.checked_add(1).expect("pause count exhausted");
                // Earlier evidence cannot describe the new utterance in full.
                d.latest_transcript = None;
                d.latest_predictions.clear();
            }
            _ => return,
        }
        self.draft
            .as_mut()
            .expect("started turn")
            .segments
            .push(SpeechSegment {
                start: at,
                end: at,
                pre_roll_start,
                post_roll_end: at,
            });
        self.last_evidence = None;
        self.evaluating_ms = None;
        self.user = Speaking;
    }

    fn release_playback(&mut self, interrupt: bool, out: &mut Vec<Effect>) {
        if let AssistantState::Responding {
            playback_epoch,
            ducked: true,
        } = self.assistant
        {
            if interrupt {
                out.push(Effect::StopPlayback { playback_epoch });
            } else {
                self.assistant = AssistantState::Responding {
                    playback_epoch,
                    ducked: false,
                };
                out.push(Effect::UnduckPlayback { playback_epoch });
            }
        }
    }

    fn resolve(&mut self, policy: &dyn TurnPolicy, resolution: Resolution, out: &mut Vec<Effect>) {
        self.evaluating_ms = None;
        let Resolution {
            at,
            elapsed_silence_ms,
            p,
            ctx,
            outcome,
        } = resolution;
        let Paused {
            silence_started_at,
            rung_index,
        } = self.user
        else {
            return;
        };
        let TurnDraft {
            turn_id,
            generation,
            ..
        } = *self.active();
        let window = if matches!(outcome, PolicyOutcome::Commit(_))
            && !matches!(self.assistant, AssistantState::Responding { .. })
        {
            policy.prepare_window_ms(self.prepare_window_ms, elapsed_silence_ms, p, ctx)
        } else {
            0
        };
        match outcome {
            PolicyOutcome::Wait { next_rung_ms } => {
                // A slow completion may have crossed one or more scheduled rungs.

                let mut index = rung_index + 1;
                let mut target = next_rung_ms;
                while target <= elapsed_silence_ms && target < policy.max_silence_ms() {
                    index += 1;
                    let next = policy.next_rung_ms(index);
                    assert!(
                        next > target,
                        "silence ladder must increase until the ceiling"
                    );
                    target = next;
                }
                out.push(self.schedule(silence_started_at, index, target));
                return;
            }
            PolicyOutcome::Commit(reason) if window > 0 => {
                // Stay paused so resumed speech can still revoke the response.
                self.assistant = AssistantState::Preparing {
                    turn_id,
                    generation,
                };
                self.prepared = Some((turn_id, generation));
                let token = self.token();
                let fire_at = SampleIndex(
                    at.0.checked_add(SampleIndex::from_stream_ms(window).0)
                        .expect("deadline overflow"),
                );
                out.push(Effect::PrepareTurn {
                    turn_id,
                    generation,
                    transcript: self.transcript(),
                    turn_span: self.span(),
                    reason,
                });
                out.push(Effect::ScheduleCommitDeadline {
                    token,
                    fire_at,
                    reason,
                });
                self.last_evidence = None;
                return;
            }
            PolicyOutcome::Commit(reason) => {
                self.commit(at, reason, out);
            }
            PolicyOutcome::Ignore(reason) => {
                self.user = Discarded;
                self.release_playback(false, out);
                out.push(Effect::DiscardTurn {
                    turn_id,
                    generation,
                    reason,
                });
            }
        }
        self.last_evidence = None;
        self.draft = None;
        self.user = Listening;
    }

    fn transcript(&self) -> Option<String> {
        self.active()
            .latest_transcript
            .as_ref()
            .map(|t| t.text.clone())
    }

    /// Emit an irreversible `CommitTurn` for the active draft.
    fn commit(&mut self, at: SampleIndex, reason: CommitReason, out: &mut Vec<Effect>) {
        // Playback may have started during preparation. Stop it before
        // releasing the new reply, just as for an immediate interruption.
        self.release_playback(true, out);
        let TurnDraft {
            turn_id,
            generation,
            ..
        } = *self.active();
        self.user = Committed;
        let transcript = self.transcript();
        self.history.push(ConversationTurn {
            role: ConversationRole::User,
            text: transcript.clone().unwrap_or_default(),
            stream_ms: at.to_stream_ms(),
            was_truncated: false,
        });
        out.push(Effect::CommitTurn {
            turn_id,
            generation,
            transcript,
            turn_span: self.span(),
            reason,
        });
    }

    fn playback_end(&mut self, at: SampleIndex, epoch: u64, text: String, was_truncated: bool) {
        if matches!(self.assistant,AssistantState::Responding{playback_epoch,..} if playback_epoch==epoch)
        {
            self.history.push(ConversationTurn {
                role: ConversationRole::Assistant,
                text,
                stream_ms: at.to_stream_ms(),
                was_truncated,
            });
            self.assistant = if was_truncated {
                AssistantState::Cancelled {
                    playback_epoch: epoch,
                }
            } else {
                AssistantState::Idle
            };
        }
    }
}

impl TurnDraft {
    fn cancel(&self) -> Effect {
        Effect::CancelOperations {
            turn_id: self.turn_id,
            stale_generation: self.generation,
        }
    }
}

impl DomainEvent {
    fn completion(&self) -> Option<&OperationToken> {
        match self {
            SilenceDeadlineReached { token, .. }
            | DecisionEvaluated { token, .. }
            | TranscriptRevised { token, .. }
            | InferenceFailed { token, .. }
            | CommitDeadlineReached { token, .. } => Some(token),
            _ => None,
        }
    }
}

pub struct TurnReducer;
impl TurnReducer {
    pub fn reduce(
        mut state: SessionState,
        event: DomainEvent,
        policy: &dyn TurnPolicy,
    ) -> (SessionState, Vec<Effect>) {
        if let Some(token) = event.completion() {
            let current = token.session_id == state.session_id
                && state.draft.as_ref().is_some_and(|d| {
                    d.turn_id == token.turn_id && d.generation == token.generation
                });
            // Streaming revisions and shadow telemetry can outlive an individual rung.
            let independent = matches!(&event, TranscriptRevised { .. })
                || matches!(&event,DecisionEvaluated{prediction,..} if prediction.is_shadow);
            if !current || (!independent && token.snapshot_id != SnapshotId(state.last_operation)) {
                return (
                    state,
                    vec![Effect::LogStaleEvent {
                        token: token.clone(),
                        reason: "inactive session, turn, generation or snapshot".into(),
                    }],
                );
            }
        }
        let mut out = vec![];
        match event {
            SpeechStarted { at, pre_roll_start } if pre_roll_start <= at => {
                state.start(at, pre_roll_start, &mut out)
            }
            SpeechStopped { at, post_roll_end }
                if state.user == Speaking && post_roll_end >= at =>
            {
                let d = state.draft.as_mut().expect("speaking turn");
                let segment = d.segments.last_mut().expect("open segment");
                if at >= segment.start {
                    segment.end = at;
                    segment.post_roll_end = post_roll_end;
                    d.last_speech_end = Some(at);
                    out.push(state.schedule(at, 0, policy.next_rung_ms(0)));
                }
            }
            AudioDiscontinuity { new_epoch, .. } => {
                state.cancel_prepared(&mut out);
                if let Some(d) = state.draft.take() {
                    out.push(d.cancel())
                }
                state.release_playback(false, &mut out);
                state.user = Listening;
                state.last_evidence = None;
                state.evaluating_ms = None;
                state.epoch = new_epoch;
            }
            AssistantPlaybackStarted { playback_epoch, .. } => {
                // The speaker keeps the floor through the revocable prepare window.
                let ducked = matches!(state.user, Speaking | Paused { .. });
                state.assistant = AssistantState::Responding {
                    playback_epoch,
                    ducked,
                };
                if ducked {
                    out.push(Effect::DuckPlayback { playback_epoch });
                    state.last_evidence = None;
                    // An ordinary turn prediction cannot classify overlap.
                    // Fence its completions and evaluate the same audio again
                    // with the new playback epoch, without waiting for more PCM.
                    if let (Paused { rung_index, .. }, Some(silence_ms)) =
                        (state.user, state.evaluating_ms)
                    {
                        let draft = state.draft.as_mut().expect("paused turn");
                        out.push(draft.cancel());
                        draft.generation = Generation(
                            draft
                                .generation
                                .0
                                .checked_add(1)
                                .expect("generation exhausted"),
                        );
                        out.push(Effect::EvaluateEvidence {
                            token: state.token(),
                            turn_span: state.span(),
                            silence_ms,
                            rung_index,
                        });
                    }
                }
            }
            AssistantPlaybackStopped {
                at,
                playback_epoch,
                spoken_text,
            } => state.playback_end(at, playback_epoch, spoken_text, true),
            AssistantPlaybackFinished {
                at,
                playback_epoch,
                spoken_text,
            } => state.playback_end(at, playback_epoch, spoken_text, false),
            // Playback can replace Preparing while the same draft awaits commit.
            TranscriptRevised { .. } if state.prepared.is_some() => {}
            TranscriptRevised { transcript, .. } => {
                let d = state.draft.as_mut().expect("fenced turn");
                if transcript.covered_audio.epoch == state.epoch
                    && transcript.covered_audio.stream_id == state.stream_id
                    && d.latest_transcript
                        .as_ref()
                        .is_none_or(|old| old.revision < transcript.revision)
                {
                    d.latest_transcript = Some(transcript);
                }
            }
            CommitDeadlineReached { token, .. }
                if state.prepared != Some((token.turn_id, token.generation)) =>
            {
                out.push(Effect::LogStaleEvent {
                    token,
                    reason: "commit deadline without a matching prepared turn".into(),
                });
            }
            CommitDeadlineReached { at, reason, .. } if matches!(state.user, Paused { .. }) => {
                // The fence guarantees this deadline belongs to the active draft and
                // that no newer operation superseded it.
                state.prepared = None;
                state.finish_preparing();
                state.commit(at, reason, &mut out);
                state.last_evidence = None;
                state.draft = None;
                state.user = Listening;
            }
            event if matches!(state.user, Paused { .. }) => {
                state.paused_event(event, policy, &mut out)
            }
            _ => {}
        }
        (state, out)
    }
}

impl SessionState {
    fn paused_event(&mut self, event: DomainEvent, policy: &dyn TurnPolicy, out: &mut Vec<Effect>) {
        let Paused {
            silence_started_at,
            rung_index,
        } = self.user
        else {
            return;
        };
        let elapsed =
            |at: SampleIndex| SampleIndex(at.0.saturating_sub(silence_started_at.0)).to_stream_ms();
        let ctx = self.context();
        let resolution = |at, p, outcome| Resolution {
            at,
            elapsed_silence_ms: elapsed(at),
            p,
            ctx,
            outcome,
        };
        let has_text = self
            .active()
            .latest_transcript
            .as_ref()
            .is_some_and(|t| !t.text.trim().is_empty());
        match event {
            SilenceDeadlineReached {
                at,
                token,
                silence_ms,
            } => {
                if let Some(result) = policy.on_deadline(elapsed(at)) {
                    self.resolve(policy, resolution(at, None, result), out);
                } else if elapsed(at) >= policy.max_silence_ms() {
                    let result = match self.last_evidence {
                        Some(p) => policy.decide_with_context(rung_index, elapsed(at), p, ctx),
                        None => policy.on_inference_failure(rung_index, elapsed(at), has_text),
                    };
                    self.resolve(policy, resolution(at, self.last_evidence, result), out);
                } else {
                    self.evaluating_ms = Some(silence_ms);
                    out.push(Effect::EvaluateEvidence {
                        token,
                        turn_span: self.span(),
                        silence_ms,
                        rung_index,
                    });
                }
            }
            DecisionEvaluated {
                at,
                prediction,
                token,
            } => {
                let distribution = prediction.distribution;
                let shadow = prediction.is_shadow;
                if prediction.snapshot_id != token.snapshot_id
                    || !matches!(
                        (prediction.schema, distribution),
                        (
                            DecisionSchema::TurnAction,
                            DecisionDistribution::TurnAction(_)
                        ) | (
                            DecisionSchema::BargeInAction,
                            DecisionDistribution::BargeInAction(_)
                        )
                    )
                {
                    out.push(Effect::LogStaleEvent {
                        token,
                        reason: "prediction snapshot or schema mismatch".into(),
                    });
                    return;
                }
                self.draft
                    .as_mut()
                    .expect("paused turn")
                    .latest_predictions
                    .push(prediction);
                if shadow {
                    return;
                }
                let outcome = match distribution {
                    DecisionDistribution::TurnAction(p) => {
                        self.last_evidence = Some(p);
                        policy.decide_with_context(rung_index, elapsed(at), p, ctx)
                    }
                    DecisionDistribution::BargeInAction(p) => {
                        self.last_evidence = None;
                        policy.decide_barge_in(self.assistant, rung_index, elapsed(at), p, has_text)
                    }
                };
                self.resolve(policy, resolution(at, self.last_evidence, outcome), out);
            }
            InferenceFailed { at, .. } => {
                self.last_evidence = None;
                self.resolve(
                    policy,
                    resolution(
                        at,
                        None,
                        policy.on_inference_failure(rung_index, elapsed(at), has_text),
                    ),
                    out,
                );
            }
            _ => {}
        }
    }
}
