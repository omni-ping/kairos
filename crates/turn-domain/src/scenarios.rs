use super::*;
use DomainEvent::*;
use PolicyOutcome::*;

fn ms(n: u64) -> SampleIndex {
    SampleIndex::from_stream_ms(n)
}
fn span(a: u64, b: u64) -> AudioSpan {
    AudioSpan::new(StreamId("mic".into()), StreamEpoch(0), ms(a), ms(b)).unwrap()
}
#[test]
fn coordinates() {
    for n in [0, 1, 60, 1000, u64::MAX / 16] {
        assert_eq!(ms(n).to_stream_ms(), n);
    }
    assert_eq!(SampleIndex(31).to_stream_ms(), 1);
    assert_eq!(span(5, 5).duration_ms(), 0);
    let s = |a, b| {
        AudioSpan::new(
            StreamId("".into()),
            StreamEpoch(0),
            SampleIndex(a),
            SampleIndex(b),
        )
    };
    assert!(s(2, 1).is_err());
    assert_eq!(s(15, 32).unwrap().duration_ms(), 1);
}
fn p(r: f64, w: f64, i: f64) -> TurnActionDistribution {
    TurnActionDistribution::new(r, w, i).unwrap()
}
#[test]
fn distributions() {
    for x in [f64::NAN, f64::INFINITY, -0.01] {
        assert!(TurnActionDistribution::new(1., x, 0.).is_err());
        assert!(BargeInDistribution::new(x, 1., 0.).is_err());
    }
    assert!(TurnActionDistribution::new(0., 0., 0.).is_err());
    assert!(BargeInDistribution::new(0., 0., 0.).is_err());
    assert_eq!(p(0., 1., 0.).entropy(), 0.);
    assert_eq!(p(0., 0., 2.).argmax(), TurnAction::Ignore);
    let b = BargeInDistribution::new(0., 2., 1.).unwrap();
    assert_eq!(b.argmax(), BargeInAction::Backchannel);
    assert!(b.entropy() > 0.);
    assert!((p(1., 1., 1.).entropy() - 3f64.ln()).abs() < 1e-12);
    for n in 0..=100 {
        let d = p(f64::from(n), f64::from(100 - n), 0.);
        assert!((d.respond + d.wait + d.ignore - 1.).abs() < 1e-12);
    }
}
#[test]
fn policies() {
    let h = HazardLadderPolicy::default();
    let c = ExpectedCostPolicy::default();
    for policy in [&h as &dyn TurnPolicy, &c] {
        assert!(matches!(policy.decide(0, 200, p(1., 0., 0.)), Commit(_)));
        assert!(matches!(policy.decide(0, 200, p(0., 0., 1.)), Ignore(_)));
        assert_eq!(
            policy.decide(0, 200, p(0., 1., 0.)),
            Wait { next_rung_ms: 450 }
        );
        assert!(!matches!(
            policy.decide(4, 3000, p(0., 1., 0.)),
            Wait { .. }
        ));
    }
    assert_eq!(
        h.decide(0, 200, p(0.7, 0.3, 0.)),
        Wait { next_rung_ms: 450 }
    );
    assert!(matches!(h.decide(2, 800, p(0.7, 0.3, 0.)), Commit(_)));
    assert_eq!(
        h.decide(3, 1400, p(0., 1., 0.)),
        Wait { next_rung_ms: 3000 }
    );
    assert_eq!(
        h.decide(4, 3000, p(0., 1., 0.)),
        Commit(CommitReason::MaxSilenceCeiling)
    );
    assert_eq!(
        h.decide(4, 3000, p(0., 0.9, 0.1)),
        Ignore(DiscardReason::MaxSilenceCeiling)
    );
    let custom = ExpectedCostPolicy {
        cost: [[0., 0., 8.], [10., 0., 9.], [12., 0., 0.]],
        base_wait: 0.,
        slope: 2.,
        ..c
    };
    assert!(matches!(
        custom.decide(0, 200, p(0.7, 0.3, 0.)),
        Wait { .. }
    ));
    assert!(matches!(custom.decide(3, 2000, p(0.7, 0.3, 0.)), Commit(_)));
}
fn session() -> SessionState {
    SessionState::new(
        SessionId("s".into()),
        StreamId("mic".into()),
        StreamEpoch(0),
    )
}
fn start(t: u64) -> DomainEvent {
    SpeechStarted {
        at: ms(t),
        pre_roll_start: ms(t - 10),
    }
}
fn stop(t: u64) -> DomainEvent {
    SpeechStopped {
        at: ms(t),
        post_roll_end: ms(t + 20),
    }
}
fn step(s: &mut SessionState, e: DomainEvent) -> Vec<Effect> {
    let (next, effects) = TurnReducer::reduce(s.clone(), e, &HazardLadderPolicy::default());
    *s = next;
    effects
}
fn deadline(e: Vec<Effect>, t: u64) -> DomainEvent {
    let [
        Effect::ScheduleSilenceDeadline {
            token,
            fire_at,
            silence_ms,
        },
    ] = e.as_slice()
    else {
        panic!("{e:?}")
    };
    assert_eq!(*fire_at, ms(t));
    SilenceDeadlineReached {
        token: token.clone(),
        at: *fire_at,
        silence_ms: *silence_ms,
    }
}
fn evaluate(s: &mut SessionState, t: u64) -> OperationToken {
    let d = deadline(step(s, stop(t)), t + 200);
    let e = step(s, d);
    let [
        Effect::EvaluateEvidence {
            token,
            silence_ms: 200,
            rung_index: 0,
            ..
        },
    ] = e.as_slice()
    else {
        panic!("{e:?}")
    };
    token.clone()
}
fn decision(
    token: &OperationToken,
    t: u64,
    d: TurnActionDistribution,
    shadow: bool,
) -> DomainEvent {
    DecisionEvaluated {
        at: ms(t),
        token: token.clone(),
        prediction: PredictionRecord {
            model_id: "m".into(),
            model_version: "1".into(),
            question_version: "1".into(),
            modality: EvidenceModality::AudioOnly,
            schema: DecisionSchema::TurnAction,
            distribution: DecisionDistribution::TurnAction(d),
            latency_ms: 0,
            is_shadow: shadow,
            snapshot_id: token.snapshot_id,
        },
    }
}
fn revision(token: &OperationToken) -> DomainEvent {
    TranscriptRevised {
        at: ms(900),
        token: token.clone(),
        transcript: TranscriptRevision {
            revision: 1,
            covered_audio: span(0, 700),
            text: "hello".into(),
            stable_prefix_len: 5,
            is_final: true,
            diagnostics: SttDiagnostics::default(),
        },
    }
}
fn failure(token: &OperationToken, t: u64) -> DomainEvent {
    InferenceFailed {
        at: ms(t),
        token: token.clone(),
        stage: InferenceStage::Decision,
        reason: "timeout".into(),
    }
}
#[test]
fn multi_pause_and_all_stale_completions() {
    let mut s = session();
    step(&mut s, start(10));
    let a = evaluate(&mut s, 100);
    let late = deadline(step(&mut s, decision(&a, 330, p(0., 1., 0.), false)), 550);
    assert!(matches!(
        step(&mut s, start(400)).as_slice(),
        [Effect::CancelOperations {
            stale_generation: Generation(1),
            ..
        }]
    ));
    assert_eq!(s.user, UserTurnState::Speaking);
    let b = evaluate(&mut s, 700);
    assert_eq!(a.turn_id, b.turn_id);
    assert_eq!(b.generation, Generation(2));
    let draft = s.draft.as_ref().unwrap();
    assert_eq!(draft.pause_count, 1);
    assert_eq!(draft.segments.len(), 2);
    for event in [
        late,
        revision(&a),
        failure(&a, 900),
        decision(&a, 900, p(1., 0., 0.), false),
    ] {
        let before = s.clone();
        assert!(matches!(
            step(&mut s, event).as_slice(),
            [Effect::LogStaleEvent { .. }]
        ));
        assert_eq!(s, before);
    }
    step(&mut s, revision(&b));
    assert!(
        matches!(step(&mut s,decision(&b,900,p(1.,0.,0.),false)).as_slice(),[Effect::CommitTurn{turn_span,transcript:Some(text),..}] if *turn_span==span(0,720)&&text=="hello")
    );
    assert_eq!(s.user, UserTurnState::Listening);
    assert_eq!(s.history[0].text, "hello");
    step(&mut s, start(950));
    assert_eq!(s.draft.unwrap().turn_id, TurnId(2));
}
#[test]
fn shadow_and_ignore() {
    let mut s = session();
    step(&mut s, start(20));
    let a = evaluate(&mut s, 100);
    assert!(step(&mut s, decision(&a, 300, p(1., 0., 0.), true)).is_empty());
    assert_eq!(s.draft.as_ref().unwrap().latest_predictions.len(), 1);
    assert!(matches!(
        step(&mut s, decision(&a, 300, p(0., 0., 1.), false)).as_slice(),
        [Effect::DiscardTurn { .. }]
    ));
    assert!(s.history.is_empty());
}
#[test]
fn playback_and_gap() {
    let mut s = session();
    step(
        &mut s,
        AssistantPlaybackStarted {
            at: ms(0),
            playback_epoch: 3,
        },
    );
    assert_eq!(
        step(&mut s, start(20)),
        vec![Effect::DuckPlayback { playback_epoch: 3 }]
    );
    step(
        &mut s,
        AssistantPlaybackStopped {
            at: ms(40),
            playback_epoch: 3,
            spoken_text: "partial".into(),
        },
    );
    assert_eq!(
        s.history,
        vec![ConversationTurn {
            role: ConversationRole::Assistant,
            text: "partial".into(),
            was_truncated: true,
            stream_ms: 40
        }]
    );
    let a = evaluate(&mut s, 100);
    assert!(matches!(
        step(
            &mut s,
            AudioDiscontinuity {
                at: ms(301),
                new_epoch: StreamEpoch(1),
                dropped_ms: 5000
            }
        )
        .as_slice(),
        [Effect::CancelOperations { .. }]
    ));
    assert_eq!(s.epoch, StreamEpoch(1));
    assert!(s.draft.is_none());
    assert!(matches!(
        step(&mut s, failure(&a, 4000)).as_slice(),
        [Effect::LogStaleEvent { .. }]
    ));
}
#[test]
fn failures_retry_then_resolve() {
    let mut s = session();
    step(&mut s, start(20));
    let a = evaluate(&mut s, 100);
    let d = deadline(step(&mut s, failure(&a, 320)), 550);
    let e = step(&mut s, d);
    let [Effect::EvaluateEvidence { token, .. }] = e.as_slice() else {
        panic!()
    };
    assert!(matches!(
        step(&mut s, failure(token, 3100)).as_slice(),
        [Effect::DiscardTurn {
            reason: DiscardReason::InferenceFailure,
            ..
        }]
    ));
}
#[test]
fn fixed_needs_no_model() {
    let f = FixedSilencePolicy {
        commit_silence_ms: 500,
    };
    let (s, _) = TurnReducer::reduce(session(), start(20), &f);
    let (s, e) = TurnReducer::reduce(s, stop(100), &f);
    let (_, e) = TurnReducer::reduce(s, deadline(e, 600), &f);
    assert!(matches!(e.as_slice(), [Effect::CommitTurn { .. }]));
}

#[test]
fn delayed_results_skip_expired_deadlines() {
    let mut s = session();
    step(&mut s, start(10));
    let token = evaluate(&mut s, 100);
    let d = deadline(
        step(&mut s, decision(&token, 600, p(0., 1., 0.), false)),
        900,
    );
    assert!(matches!(
        step(&mut s, d).as_slice(),
        [Effect::EvaluateEvidence {
            rung_index: 2,
            silence_ms: 800,
            ..
        }]
    ));
}
#[test]
fn degraded_commit_requires_current_text() {
    let mut s = session();
    step(&mut s, start(10));
    let a = evaluate(&mut s, 700);
    step(&mut s, revision(&a));
    assert!(
        matches!(step(&mut s,failure(&a,3700)).as_slice(),[Effect::CommitTurn{reason:CommitReason::DegradedFallback,transcript:Some(text),..}] if text=="hello")
    );
}
#[test]
fn playback_actions_and_epoch_fence() {
    for interrupt in [false, true] {
        let mut s = session();
        step(
            &mut s,
            AssistantPlaybackStarted {
                at: ms(0),
                playback_epoch: 2,
            },
        );
        step(&mut s, start(20));
        let a = evaluate(&mut s, 100);
        let mut event = decision(&a, 300, p(1., 0., 0.), false);
        if let DecisionEvaluated { prediction, .. } = &mut event {
            prediction.schema = DecisionSchema::BargeInAction;
            prediction.distribution = DecisionDistribution::BargeInAction(
                if interrupt {
                    BargeInDistribution::new(1., 0., 0.)
                } else {
                    BargeInDistribution::new(0., 1., 0.)
                }
                .unwrap(),
            );
        }
        let effects = step(&mut s, event);
        if interrupt {
            assert!(matches!(
                effects.as_slice(),
                [
                    Effect::StopPlayback { playback_epoch: 2 },
                    Effect::CommitTurn {
                        reason: CommitReason::Interrupt,
                        ..
                    }
                ]
            ));
        } else {
            assert!(matches!(
                effects.as_slice(),
                [
                    Effect::UnduckPlayback { playback_epoch: 2 },
                    Effect::DiscardTurn {
                        reason: DiscardReason::Backchannel,
                        ..
                    }
                ]
            ));
            let finished = |playback_epoch| AssistantPlaybackFinished {
                at: ms(350),
                playback_epoch,
                spoken_text: "complete".into(),
            };
            step(&mut s, finished(1));
            assert!(s.history.is_empty());
            step(&mut s, finished(2));
            assert!(!s.history[0].was_truncated);
            assert_eq!(s.assistant, AssistantState::Idle);
        }
    }
}
#[test]
fn policy_boundaries() {
    let f = FixedSilencePolicy {
        commit_silence_ms: 400,
    };
    assert_eq!(f.decide(0, 399, p(1., 0., 0.)), Wait { next_rung_ms: 400 });
    assert_eq!(
        f.decide(0, 400, p(0., 0., 1.)),
        Commit(CommitReason::FixedSilence)
    );
    let h = HazardLadderPolicy {
        max_silence_ms: 600,
        ..Default::default()
    };
    assert_eq!(h.next_rung_ms(2), 600);
    assert_eq!(
        h.decide(0, 200, p(0.85, 0.15, 0.)),
        Commit(CommitReason::RespondThreshold)
    );
    assert_eq!(
        h.decide(1, 450, p(0., 0.2, 0.8)),
        Ignore(DiscardReason::IgnoreThreshold)
    );
    let c = ExpectedCostPolicy::default();
    assert_eq!(
        c.decide(4, 3000, p(0.6, 0.4, 0.)),
        Commit(CommitReason::MaxSilenceCeiling)
    );
    assert_eq!(
        c.decide(4, 3000, p(0., 0.4, 0.6)),
        Ignore(DiscardReason::MaxSilenceCeiling)
    );
}

#[test]
fn ceiling_uses_primary_or_failure_without_another_call() {
    for failed in [true, false] {
        let mut s = session();
        step(&mut s, start(10));
        let a = evaluate(&mut s, 100);
        let event = if failed {
            failure(&a, 1600)
        } else {
            decision(&a, 1600, p(0.3, 0.6, 0.1), false)
        };
        let d = deadline(step(&mut s, event), 3100);
        step(&mut s, decision(&a, 1700, p(0., 0., 1.), true));
        let e = step(&mut s, d);
        if failed {
            assert!(matches!(
                e.as_slice(),
                [Effect::DiscardTurn {
                    reason: DiscardReason::InferenceFailure,
                    ..
                }]
            ))
        } else {
            assert!(matches!(
                e.as_slice(),
                [Effect::CommitTurn {
                    reason: CommitReason::MaxSilenceCeiling,
                    ..
                }]
            ))
        }
    }
}
#[test]
fn idle_playback_cannot_be_interrupted() {
    let mut s = session();
    step(&mut s, start(10));
    let a = evaluate(&mut s, 100);
    let mut event = decision(&a, 300, p(1., 0., 0.), false);
    if let DecisionEvaluated { prediction, .. } = &mut event {
        prediction.schema = DecisionSchema::BargeInAction;
        prediction.distribution =
            DecisionDistribution::BargeInAction(BargeInDistribution::new(1., 0., 0.).unwrap());
    }
    deadline(step(&mut s, event), 550);
}

#[test]
fn expected_cost_commits_clear_responses_by_the_target_rung() {
    let policy = ExpectedCostPolicy::default();
    for (rung, silence_ms, respond, remaining) in [(1, 450, 0.78, 0.22), (2, 800, 0.65, 0.35)] {
        for evidence in [p(respond, remaining, 0.), p(respond, 0., remaining)] {
            assert_eq!(
                policy.decide(rung, silence_ms, evidence),
                Commit(CommitReason::ExpectedCost),
                "{silence_ms} ms with {evidence:?}"
            );
        }
    }
}

#[test]
fn expected_cost_waits_through_ambiguous_mid_turn_pause() {
    let policy = ExpectedCostPolicy::default();
    let pause = p(0.6, 0.4, 0.);
    for (rung, silence_ms, next_rung_ms) in [(0, 200, 450), (1, 450, 800), (2, 800, 1400)] {
        assert_eq!(
            policy.decide(rung, silence_ms, pause),
            Wait { next_rung_ms }
        );
    }
}

#[test]
fn expected_cost_ignores_likely_background_speech() {
    let policy = ExpectedCostPolicy::default();
    assert_eq!(
        policy.decide(1, 450, p(0.15, 0.05, 0.8)),
        Ignore(DiscardReason::ExpectedCost)
    );
}

// ---- Spec 08 Wave 1: pause history, adaptive policy and revocable prepare ----

fn step_with(s: &mut SessionState, e: DomainEvent, policy: &dyn TurnPolicy) -> Vec<Effect> {
    let (next, effects) = TurnReducer::reduce(s.clone(), e, policy);
    *s = next;
    effects
}
/// Stop speech at `t`, fire the first rung and return the evaluation token.
fn evaluate_with(s: &mut SessionState, t: u64, policy: &dyn TurnPolicy) -> OperationToken {
    let d = deadline(step_with(s, stop(t), policy), t + 200);
    let e = step_with(s, d, policy);
    let [Effect::EvaluateEvidence { token, .. }] = e.as_slice() else {
        panic!("{e:?}")
    };
    token.clone()
}
fn ctx(pause_count: u32, max_prior_pause_ms: u64, has_assistant_prompt: bool) -> PolicyContext {
    PolicyContext {
        pause_count,
        max_prior_pause_ms,
        last_prior_pause_ms: max_prior_pause_ms,
        has_assistant_prompt,
    }
}
fn prompted(s: &mut SessionState) {
    step(
        s,
        AssistantPlaybackStarted {
            at: ms(0),
            playback_epoch: 1,
        },
    );
    step(
        s,
        AssistantPlaybackFinished {
            at: ms(5),
            playback_epoch: 1,
            spoken_text: "Which hotel?".into(),
        },
    );
    assert_eq!(s.assistant, AssistantState::Idle);
}

#[test]
fn pause_history_records_resumed_pauses_and_keeps_the_newest_sixteen() {
    let mut s = session();
    step(&mut s, start(10));
    let mut t = 100;
    for n in 1..=18u64 {
        step(&mut s, stop(t));
        // Pause n lasts 100 + n ms before speech resumes.
        t += 100 + n;
        step(&mut s, start(t));
        t += 50;
    }
    let d = s.draft.as_ref().unwrap();
    assert_eq!(d.pause_count, 18);
    assert_eq!(d.completed_pauses_ms.len(), MAX_COMPLETED_PAUSES);
    let expected: Vec<u64> = (3..=18).map(|n| 100 + n).collect();
    assert_eq!(d.completed_pauses_ms, expected);
    assert_eq!(d.max_prior_pause_ms(), 118);
    assert_eq!(d.last_prior_pause_ms(), 118);
}

#[test]
fn pause_history_is_empty_for_a_fresh_turn_and_ignores_unpaused_onsets() {
    let mut s = session();
    step(&mut s, start(10));
    // A second onset while already speaking is not a pause.
    step(&mut s, start(30));
    let d = s.draft.as_ref().unwrap();
    assert!(d.completed_pauses_ms.is_empty());
    assert_eq!((d.max_prior_pause_ms(), d.last_prior_pause_ms()), (0, 0));
    step(&mut s, stop(100));
    step(&mut s, start(400));
    step(&mut s, stop(500));
    step(&mut s, start(620));
    assert_eq!(s.draft.as_ref().unwrap().completed_pauses_ms, [300, 120]);
    assert_eq!(s.draft.as_ref().unwrap().max_prior_pause_ms(), 300);
    assert_eq!(s.draft.as_ref().unwrap().last_prior_pause_ms(), 120);
}

#[test]
fn reducer_passes_pause_history_and_prompt_to_the_policy() {
    struct Spy(std::cell::Cell<Option<PolicyContext>>);
    impl TurnPolicy for Spy {
        fn next_rung_ms(&self, rung: usize) -> u64 {
            HazardLadderPolicy::default().next_rung_ms(rung)
        }
        fn max_silence_ms(&self) -> u64 {
            3000
        }
        fn decide(&self, _: usize, _: u64, _: TurnActionDistribution) -> PolicyOutcome {
            panic!("reducer must call decide_with_context")
        }
        fn decide_with_context(
            &self,
            _: usize,
            _: u64,
            _: TurnActionDistribution,
            ctx: PolicyContext,
        ) -> PolicyOutcome {
            self.0.set(Some(ctx));
            Commit(CommitReason::ExpectedCost)
        }
    }
    for prompt in [false, true] {
        let spy = Spy(Default::default());
        let mut s = session();
        if prompt {
            prompted(&mut s);
        }
        step_with(&mut s, start(10), &spy);
        step_with(&mut s, stop(100), &spy);
        step_with(&mut s, start(700), &spy);
        step_with(&mut s, stop(800), &spy);
        step_with(&mut s, start(1050), &spy);
        let token = evaluate_with(&mut s, 1200, &spy);
        step_with(&mut s, decision(&token, 1400, p(1., 0., 0.), false), &spy);
        assert_eq!(
            spy.0.get(),
            Some(PolicyContext {
                pause_count: 2,
                max_prior_pause_ms: 600,
                last_prior_pause_ms: 250,
                has_assistant_prompt: prompt,
            })
        );
    }
}

#[test]
fn default_decide_with_context_matches_decide_for_every_policy() {
    let fixed = FixedSilencePolicy {
        commit_silence_ms: 500,
    };
    let hazard = HazardLadderPolicy::default();
    let cost = ExpectedCostPolicy::default();
    for policy in [&fixed as &dyn TurnPolicy, &hazard, &cost] {
        for (rung, silence) in [(0, 200), (1, 450), (2, 800), (3, 1400), (4, 3000)] {
            for d in [
                p(0.85, 0.15, 0.),
                p(0.6, 0.4, 0.),
                p(0.38, 0.15, 0.47),
                p(0.3, 0., 0.7),
            ] {
                assert_eq!(
                    policy.decide_with_context(rung, silence, d, ctx(9, 2500, true)),
                    policy.decide(rung, silence, d)
                );
            }
        }
    }
}

fn adaptive() -> ExpectedCostPolicy {
    ExpectedCostPolicy {
        pause_history_scale: 1.,
        pause_history_cap_ms: 2000,
        ..Default::default()
    }
}

#[test]
fn adaptive_pause_protection_holds_until_the_prior_pause_length() {
    let c = adaptive();
    c.validate().unwrap();
    let clear = p(0.85, 0.15, 0.);
    assert_eq!(c.decide(0, 200, clear), Commit(CommitReason::ExpectedCost));
    let history = ctx(1, 1000, false);
    for (rung, silence, next_rung_ms) in [(0, 200, 450), (1, 450, 800), (2, 800, 1000)] {
        assert_eq!(
            c.decide_with_context(rung, silence, clear, history),
            Wait { next_rung_ms }
        );
    }
    assert_eq!(
        c.decide_with_context(3, 1000, clear, history),
        Commit(CommitReason::ExpectedCost)
    );
    // Never schedules a deadline at or before the current silence.
    assert_eq!(
        c.decide_with_context(0, 450, clear, history),
        Wait { next_rung_ms: 451 }
    );
}

#[test]
fn adaptive_pause_protection_respects_override_scale_cap_and_minimum() {
    let c = adaptive();
    let clear = p(0.85, 0.15, 0.);
    let history = ctx(1, 1000, false);
    // Near-certain responses bypass protection.
    assert_eq!(
        c.decide_with_context(0, 200, p(0.96, 0.04, 0.), history),
        Commit(CommitReason::ExpectedCost)
    );
    // No completed pause yet, or a prior pause shorter than the current one.
    for h in [ctx(0, 0, false), ctx(0, 1000, false), ctx(1, 150, false)] {
        assert_eq!(
            c.decide_with_context(0, 200, clear, h),
            Commit(CommitReason::ExpectedCost)
        );
    }
    let min_two = ExpectedCostPolicy {
        pause_history_min_pauses: 2,
        ..adaptive()
    };
    assert_eq!(
        min_two.decide_with_context(0, 200, clear, history),
        Commit(CommitReason::ExpectedCost)
    );
    assert_eq!(
        min_two.decide_with_context(0, 200, clear, ctx(2, 1000, false)),
        Wait { next_rung_ms: 450 }
    );
    let zero_min = ExpectedCostPolicy {
        pause_history_min_pauses: 0,
        ..adaptive()
    };
    assert_eq!(
        zero_min.decide_with_context(0, 200, clear, ctx(0, 1000, false)),
        Commit(CommitReason::ExpectedCost)
    );
    let capped = ExpectedCostPolicy {
        pause_history_scale: 1.5,
        pause_history_cap_ms: 600,
        ..Default::default()
    };
    assert_eq!(
        capped.decide_with_context(1, 450, clear, history),
        Wait { next_rung_ms: 600 }
    );
    assert_eq!(
        capped.decide_with_context(2, 600, clear, history),
        Commit(CommitReason::ExpectedCost)
    );
    let scaled = ExpectedCostPolicy {
        pause_history_scale: 0.5,
        ..adaptive()
    };
    assert_eq!(
        scaled.decide_with_context(0, 200, clear, history),
        Wait { next_rung_ms: 450 }
    );
    assert_eq!(
        scaled.decide_with_context(1, 500, clear, history),
        Commit(CommitReason::ExpectedCost)
    );
    // Disabled by default.
    assert_eq!(
        ExpectedCostPolicy::default().decide_with_context(0, 200, clear, ctx(5, 2900, true)),
        Commit(CommitReason::ExpectedCost)
    );
    // Only expected-cost commits are protected, never ignores or ceilings.
    assert_eq!(
        c.decide_with_context(1, 450, p(0.15, 0.05, 0.8), history),
        Ignore(DiscardReason::ExpectedCost)
    );
    assert_eq!(
        c.decide_with_context(4, 3000, clear, ctx(1, 2900, false)),
        Commit(CommitReason::MaxSilenceCeiling)
    );
}

#[test]
fn reducer_waits_out_a_speakers_prior_pause_before_committing() {
    let c = adaptive();
    let clear = p(0.85, 0.15, 0.);
    for decisive in [false, true] {
        let mut s = session();
        step_with(&mut s, start(10), &c);
        step_with(&mut s, stop(100), &c);
        step_with(&mut s, start(1100), &c);
        assert_eq!(s.draft.as_ref().unwrap().completed_pauses_ms, [1000]);
        let a = evaluate_with(&mut s, 1500, &c);
        if decisive {
            assert!(matches!(
                step_with(&mut s, decision(&a, 1700, p(0.97, 0.03, 0.), false), &c).as_slice(),
                [Effect::CommitTurn {
                    reason: CommitReason::ExpectedCost,
                    ..
                }]
            ));
            continue;
        }
        let mut token = a;
        let mut at = 1700;
        for fire in [1950, 2300, 2500] {
            let d = deadline(
                step_with(&mut s, decision(&token, at, clear, false), &c),
                fire,
            );
            let e = step_with(&mut s, d, &c);
            let [Effect::EvaluateEvidence { token: next, .. }] = e.as_slice() else {
                panic!("{e:?}")
            };
            token = next.clone();
            at = fire;
        }
        assert!(matches!(
            step_with(&mut s, decision(&token, 2500, clear, false), &c).as_slice(),
            [Effect::CommitTurn {
                reason: CommitReason::ExpectedCost,
                ..
            }]
        ));
        assert_eq!(s.user, UserTurnState::Listening);
    }
}

fn uncertain() -> ExpectedCostPolicy {
    ExpectedCostPolicy {
        uncertain_ignore_max: 0.6,
        ..Default::default()
    }
}

#[test]
fn uncertain_ignore_defers_before_the_ceiling_and_recovers_answers_at_it() {
    let c = uncertain();
    c.validate().unwrap();
    let hotel = p(0.38, 0.15, 0.47);
    assert_eq!(c.decide(2, 800, hotel), Ignore(DiscardReason::ExpectedCost));
    assert_eq!(
        c.decide_with_context(2, 800, hotel, ctx(0, 0, true)),
        Wait { next_rung_ms: 1400 }
    );
    assert_eq!(
        c.decide_with_context(3, 1400, hotel, ctx(0, 0, false)),
        Wait { next_rung_ms: 3000 }
    );
    assert_eq!(
        c.decide(4, 3000, hotel),
        Ignore(DiscardReason::MaxSilenceCeiling)
    );
    assert_eq!(
        c.decide_with_context(4, 3000, hotel, ctx(0, 0, true)),
        Commit(CommitReason::MaxSilenceCeiling)
    );
    // Without a preceding assistant prompt the ceiling still discards.
    assert_eq!(
        c.decide_with_context(4, 3000, hotel, ctx(0, 0, false)),
        Ignore(DiscardReason::MaxSilenceCeiling)
    );
    // Wait-dominant evidence is not promoted to a response at the ceiling.
    assert_eq!(
        c.decide_with_context(4, 3000, p(0.3, 0.35, 0.35), ctx(0, 0, true)),
        Ignore(DiscardReason::MaxSilenceCeiling)
    );
}

#[test]
fn uncertain_ignore_never_rescues_confident_noise() {
    let c = uncertain();
    let prompt = ctx(0, 0, true);
    for (noise, rung, silence) in [
        // High P(ignore) matching measured bystander/noise peaks.
        (p(0.3, 0., 0.7), 1, 450),
        (p(0.1, 0.001, 0.899), 1, 450),
        (p(0.383, 0., 0.617), 1, 450),
        // Too little respond mass to be a plausible answer.
        (p(0.2, 0.3, 0.5), 2, 800),
    ] {
        let base = c.decide(rung, silence, noise);
        assert!(matches!(base, Ignore(_)), "{noise:?} {base:?}");
        assert_eq!(c.decide_with_context(rung, silence, noise, prompt), base);
        assert_eq!(
            c.decide_with_context(4, 3000, noise, prompt),
            Ignore(DiscardReason::MaxSilenceCeiling)
        );
    }
    // Disabled by default.
    assert_eq!(
        ExpectedCostPolicy::default().decide_with_context(2, 800, p(0.38, 0.15, 0.47), prompt),
        Ignore(DiscardReason::ExpectedCost)
    );
}

#[test]
fn reducer_recovers_a_deferred_short_answer_only_after_a_prompt() {
    let c = uncertain();
    let hotel = p(0.38, 0.15, 0.47);
    for prompt in [true, false] {
        let mut s = session();
        if prompt {
            prompted(&mut s);
        }
        step_with(&mut s, start(10), &c);
        let a = evaluate_with(&mut s, 100, &c);
        // A slow first result lands at 800 ms of silence and is deferred to 1400.
        let d = deadline(step_with(&mut s, decision(&a, 900, hotel, false), &c), 1500);
        let e = step_with(&mut s, d, &c);
        let [Effect::EvaluateEvidence { token, .. }] = e.as_slice() else {
            panic!("{e:?}")
        };
        let ceiling = deadline(
            step_with(&mut s, decision(token, 1500, hotel, false), &c),
            3100,
        );
        let e = step_with(&mut s, ceiling, &c);
        if prompt {
            assert!(matches!(
                e.as_slice(),
                [Effect::CommitTurn {
                    reason: CommitReason::MaxSilenceCeiling,
                    ..
                }]
            ));
            assert_eq!(s.history.last().unwrap().role, ConversationRole::User);
        } else {
            assert!(matches!(
                e.as_slice(),
                [Effect::DiscardTurn {
                    reason: DiscardReason::MaxSilenceCeiling,
                    ..
                }]
            ));
        }
    }
}

#[test]
fn new_policy_fields_are_validated() {
    for bad in [
        ExpectedCostPolicy {
            pause_history_scale: -0.1,
            pause_history_cap_ms: 1000,
            ..Default::default()
        },
        ExpectedCostPolicy {
            pause_history_scale: f64::NAN,
            pause_history_cap_ms: 1000,
            ..Default::default()
        },
        ExpectedCostPolicy {
            pause_history_scale: f64::INFINITY,
            pause_history_cap_ms: 1000,
            ..Default::default()
        },
        // An enabled scale with a zero cap would silently protect nothing.
        ExpectedCostPolicy {
            pause_history_scale: 1.,
            pause_history_cap_ms: 0,
            ..Default::default()
        },
        ExpectedCostPolicy {
            pause_history_override_respond: 1.01,
            ..Default::default()
        },
        ExpectedCostPolicy {
            uncertain_ignore_max: -0.01,
            ..Default::default()
        },
        ExpectedCostPolicy {
            uncertain_ignore_max: f64::NAN,
            ..Default::default()
        },
        ExpectedCostPolicy {
            uncertain_ignore_min_respond: 2.,
            ..Default::default()
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
    adaptive().validate().unwrap();
    uncertain().validate().unwrap();
}

#[test]
fn legacy_json_deserializes_with_features_disabled() {
    let mut json = serde_json::to_value(ExpectedCostPolicy::default()).unwrap();
    let object = json.as_object_mut().unwrap();
    for key in [
        "prepare_window_min_ms",
        "prepare_window_max_ms",
        "prepare_window_fallback_ms",
        "prepare_confident_respond",
        "prepare_uncertain_respond",
        "pause_history_scale",
        "pause_history_cap_ms",
        "pause_history_min_pauses",
        "pause_history_override_respond",
        "uncertain_ignore_max",
        "uncertain_ignore_min_respond",
    ] {
        assert!(object.remove(key).is_some(), "{key}");
    }
    let legacy: ExpectedCostPolicy = serde_json::from_value(json).unwrap();
    legacy.validate().unwrap();
    let default = ExpectedCostPolicy::default();
    assert_eq!(
        serde_json::to_value(&legacy).unwrap(),
        serde_json::to_value(&default).unwrap()
    );
    assert_eq!(legacy.pause_history_min_pauses, 1);
    assert_eq!(legacy.pause_history_override_respond, 0.95);
    assert_eq!(legacy.uncertain_ignore_min_respond, 0.25);
    for (rung, silence) in [(0, 200), (1, 450), (2, 800), (3, 1400), (4, 3000)] {
        for d in [p(0.85, 0.15, 0.), p(0.38, 0.15, 0.47), p(0.15, 0.05, 0.8)] {
            assert_eq!(
                legacy.decide_with_context(rung, silence, d, ctx(3, 2000, true)),
                default.decide(rung, silence, d)
            );
        }
    }
    let timing: TurnTiming = serde_json::from_value(serde_json::json!({
        "speech_ms": 1, "silence_ms": 2, "pause_count": 3, "ms_since_assistant": null
    }))
    .unwrap();
    assert_eq!(
        (timing.max_prior_pause_ms, timing.last_prior_pause_ms),
        (0, 0)
    );
    let mut s = session();
    step(&mut s, start(10));
    let mut draft = serde_json::to_value(s.draft.unwrap()).unwrap();
    draft.as_object_mut().unwrap().remove("completed_pauses_ms");
    let draft: TurnDraft = serde_json::from_value(draft).unwrap();
    assert!(draft.completed_pauses_ms.is_empty());
}

// ---- Revocable prepare window ----

fn prepared(window: u64) -> (SessionState, OperationToken, DomainEvent) {
    let mut s = session().with_prepare_window_ms(window);
    step(&mut s, start(10));
    let a = evaluate(&mut s, 100);
    let e = step(&mut s, decision(&a, 300, p(1., 0., 0.), false));
    let [
        Effect::PrepareTurn {
            turn_id,
            generation,
            transcript: None,
            turn_span,
            reason: CommitReason::RespondThreshold,
        },
        Effect::ScheduleCommitDeadline {
            token,
            fire_at,
            reason: CommitReason::RespondThreshold,
        },
    ] = e.as_slice()
    else {
        panic!("{e:?}")
    };
    assert_eq!((*turn_id, *generation), (TurnId(1), Generation(1)));
    assert_eq!(*turn_span, span(0, 120));
    assert_eq!(*fire_at, ms(300 + window));
    assert_eq!(
        (token.turn_id, token.generation),
        (TurnId(1), Generation(1))
    );
    assert_ne!(token.snapshot_id, a.snapshot_id);
    assert_eq!(
        s.assistant,
        AssistantState::Preparing {
            turn_id: TurnId(1),
            generation: Generation(1)
        }
    );
    assert!(matches!(s.user, UserTurnState::Paused { .. }));
    assert!(s.draft.is_some());
    assert!(s.history.is_empty());
    let fire = CommitDeadlineReached {
        at: *fire_at,
        token: token.clone(),
        reason: CommitReason::RespondThreshold,
    };
    (s, a, fire)
}

#[test]
fn zero_prepare_window_commits_immediately_as_before() {
    let mut legacy = session();
    let mut zero = session().with_prepare_window_ms(0);
    assert_eq!(legacy, zero);
    for s in [&mut legacy, &mut zero] {
        step(s, start(10));
        let a = evaluate(s, 100);
        assert!(matches!(
            step(s, decision(&a, 300, p(1., 0., 0.), false)).as_slice(),
            [Effect::CommitTurn {
                reason: CommitReason::RespondThreshold,
                ..
            }]
        ));
    }
    assert_eq!(legacy, zero);
    assert_eq!(legacy.assistant, AssistantState::Idle);
}

#[test]
fn prepare_then_commit_preserves_absent_transcript() {
    let (mut s, a, fire) = prepared(300);
    // Superseded evaluation results cannot resolve the turn again.
    let before = s.clone();
    assert!(matches!(
        step(&mut s, decision(&a, 400, p(0., 0., 1.), false)).as_slice(),
        [Effect::LogStaleEvent { .. }]
    ));
    assert!(matches!(
        step(&mut s, failure(&a, 400)).as_slice(),
        [Effect::LogStaleEvent { .. }]
    ));
    assert_eq!(s, before);
    // A late revision cannot change the prepared payload.
    assert!(step(&mut s, revision(&a)).is_empty());
    let e = step(&mut s, fire.clone());
    assert!(
        matches!(
            e.as_slice(),
            [Effect::CommitTurn {
                turn_id: TurnId(1),
                generation: Generation(1),
                transcript: None,
                reason: CommitReason::RespondThreshold,
                ..
            }]
        ),
        "{e:?}"
    );
    assert_eq!(s.assistant, AssistantState::Idle);
    assert_eq!(s.user, UserTurnState::Listening);
    assert!(s.draft.is_none());
    assert_eq!(s.history.len(), 1);
    assert_eq!(s.history[0].stream_ms, 600);
    // A duplicate deadline after finalizing is stale.
    let before = s.clone();
    assert!(matches!(
        step(&mut s, fire).as_slice(),
        [Effect::LogStaleEvent { .. }]
    ));
    assert_eq!(s, before);
}

#[test]
fn resumed_speech_cancels_a_prepared_turn_and_rejects_its_deadline() {
    let (mut s, _, fire) = prepared(300);
    assert_eq!(
        step(&mut s, start(450)),
        vec![
            Effect::CancelPreparedTurn {
                turn_id: TurnId(1),
                generation: Generation(1)
            },
            Effect::CancelOperations {
                turn_id: TurnId(1),
                stale_generation: Generation(1)
            },
        ]
    );
    assert_eq!(s.assistant, AssistantState::Idle);
    assert_eq!(s.user, UserTurnState::Speaking);
    let d = s.draft.as_ref().unwrap();
    assert_eq!((d.generation, d.pause_count), (Generation(2), 1));
    // The pause is measured from the original silence onset.
    assert_eq!(d.completed_pauses_ms, [350]);
    assert!(s.history.is_empty());
    let before = s.clone();
    assert!(matches!(
        step(&mut s, fire.clone()).as_slice(),
        [Effect::LogStaleEvent { .. }]
    ));
    assert_eq!(s, before);
    // The next pause can prepare and commit the continued turn.
    let b = evaluate(&mut s, 700);
    let e = step(&mut s, decision(&b, 900, p(1., 0., 0.), false));
    let [
        Effect::PrepareTurn {
            generation: Generation(2),
            ..
        },
        Effect::ScheduleCommitDeadline { token, fire_at, .. },
    ] = e.as_slice()
    else {
        panic!("{e:?}")
    };
    // The earlier deadline remains stale against the new prepare.
    assert!(matches!(
        step(&mut s, fire).as_slice(),
        [Effect::LogStaleEvent { .. }]
    ));
    let commit = CommitDeadlineReached {
        at: *fire_at,
        token: token.clone(),
        reason: CommitReason::RespondThreshold,
    };
    assert!(matches!(
        step(&mut s, commit).as_slice(),
        [Effect::CommitTurn {
            generation: Generation(2),
            ..
        }]
    ));
    assert_eq!(s.assistant, AssistantState::Idle);
}

#[test]
fn discontinuity_cancels_a_prepared_turn() {
    let (mut s, _, fire) = prepared(250);
    assert_eq!(
        step(
            &mut s,
            AudioDiscontinuity {
                at: ms(400),
                new_epoch: StreamEpoch(1),
                dropped_ms: 100,
            }
        ),
        vec![
            Effect::CancelPreparedTurn {
                turn_id: TurnId(1),
                generation: Generation(1)
            },
            Effect::CancelOperations {
                turn_id: TurnId(1),
                stale_generation: Generation(1)
            },
        ]
    );
    assert_eq!(s.assistant, AssistantState::Idle);
    assert_eq!(s.user, UserTurnState::Listening);
    assert!(s.draft.is_none());
    assert!(matches!(
        step(&mut s, fire).as_slice(),
        [Effect::LogStaleEvent { .. }]
    ));
    assert!(s.history.is_empty());
}

#[test]
fn barge_in_interrupts_bypass_the_prepare_window() {
    let mut s = session().with_prepare_window_ms(300);
    step(
        &mut s,
        AssistantPlaybackStarted {
            at: ms(0),
            playback_epoch: 2,
        },
    );
    step(&mut s, start(20));
    let a = evaluate(&mut s, 100);
    let mut event = decision(&a, 300, p(1., 0., 0.), false);
    if let DecisionEvaluated { prediction, .. } = &mut event {
        prediction.schema = DecisionSchema::BargeInAction;
        prediction.distribution =
            DecisionDistribution::BargeInAction(BargeInDistribution::new(1., 0., 0.).unwrap());
    }
    assert!(matches!(
        step(&mut s, event).as_slice(),
        [
            Effect::StopPlayback { playback_epoch: 2 },
            Effect::CommitTurn {
                reason: CommitReason::Interrupt,
                ..
            }
        ]
    ));
    assert_eq!(s.user, UserTurnState::Listening);
}

#[test]
fn ceiling_and_fixed_silence_commits_are_also_revocable() {
    let fixed = FixedSilencePolicy {
        commit_silence_ms: 500,
    };
    let mut s = session().with_prepare_window_ms(200);
    step_with(&mut s, start(20), &fixed);
    let d = deadline(step_with(&mut s, stop(100), &fixed), 600);
    let e = step_with(&mut s, d, &fixed);
    let [
        Effect::PrepareTurn {
            reason: CommitReason::FixedSilence,
            ..
        },
        Effect::ScheduleCommitDeadline { token, fire_at, .. },
    ] = e.as_slice()
    else {
        panic!("{e:?}")
    };
    assert_eq!(*fire_at, ms(800));
    let fire = CommitDeadlineReached {
        at: *fire_at,
        token: token.clone(),
        reason: CommitReason::FixedSilence,
    };
    assert!(matches!(
        step_with(&mut s, fire, &fixed).as_slice(),
        [Effect::CommitTurn {
            reason: CommitReason::FixedSilence,
            ..
        }]
    ));
}

#[test]
fn playback_starting_during_prepare_cannot_strand_the_turn() {
    for resume in [false, true] {
        let (mut s, _, fire) = prepared(300);
        let effects = step(
            &mut s,
            AssistantPlaybackStarted {
                at: ms(350),
                playback_epoch: 9,
            },
        );
        assert_eq!(effects, vec![Effect::DuckPlayback { playback_epoch: 9 }]);
        if resume {
            // The prepared response is still revoked even though playback
            // replaced the Preparing state.
            assert_eq!(
                step(&mut s, start(400)),
                vec![
                    Effect::CancelPreparedTurn {
                        turn_id: TurnId(1),
                        generation: Generation(1)
                    },
                    Effect::CancelOperations {
                        turn_id: TurnId(1),
                        stale_generation: Generation(1)
                    },
                ]
            );
            assert!(matches!(
                step(&mut s, fire).as_slice(),
                [Effect::LogStaleEvent { .. }]
            ));
        } else {
            assert!(matches!(
                step(&mut s, fire).as_slice(),
                [
                    Effect::StopPlayback { playback_epoch: 9 },
                    Effect::CommitTurn {
                        turn_id: TurnId(1),
                        generation: Generation(1),
                        ..
                    }
                ]
            ));
            assert_eq!(s.user, UserTurnState::Listening);
            assert_eq!(
                s.assistant,
                AssistantState::Responding {
                    playback_epoch: 9,
                    ducked: true,
                }
            );
            step(
                &mut s,
                AssistantPlaybackStopped {
                    at: ms(700),
                    playback_epoch: 9,
                    spoken_text: "So far".into(),
                },
            );
            assert_eq!(s.assistant, AssistantState::Cancelled { playback_epoch: 9 });
            let interrupted = s.history.last().unwrap();
            assert_eq!(interrupted.text, "So far");
            assert!(interrupted.was_truncated);
        }
    }
}

#[test]
fn commit_deadline_without_a_prepare_is_rejected() {
    for window in [0, 300] {
        let mut s = session().with_prepare_window_ms(window);
        step(&mut s, start(10));
        let a = evaluate(&mut s, 100);
        let before = s.clone();
        let forged = CommitDeadlineReached {
            at: ms(400),
            token: a,
            reason: CommitReason::RespondThreshold,
        };
        assert!(matches!(
            step(&mut s, forged).as_slice(),
            [Effect::LogStaleEvent { .. }]
        ));
        assert_eq!(s, before);
    }
}

#[test]
fn reducer_discards_confident_noise_even_after_a_prompt() {
    let c = uncertain();
    let mut s = session();
    prompted(&mut s);
    step_with(&mut s, start(10), &c);
    let a = evaluate_with(&mut s, 100, &c);
    assert!(matches!(
        step_with(&mut s, decision(&a, 550, p(0.1, 0.001, 0.899), false), &c).as_slice(),
        [Effect::DiscardTurn {
            reason: DiscardReason::ExpectedCost,
            ..
        }]
    ));
    assert_eq!(s.history.last().unwrap().role, ConversationRole::Assistant);
}

#[test]
fn adaptive_window_bounds_and_defaults() {
    let mut c = ExpectedCostPolicy::default();
    assert_eq!(
        (c.prepare_confident_respond, c.prepare_uncertain_respond),
        (0.90, 0.55)
    );
    assert_eq!(
        c.prepare_window_ms(333, 4000, None, ctx(1, 200, false)),
        333
    );
    c.prepare_window_min_ms = 100;
    for max in [0, 99] {
        c.prepare_window_max_ms = max;
        assert!(c.validate().is_err());
    }
    c.prepare_window_max_ms = 100;
    for (low, high) in [
        (0., 0.),
        (-0.1, 0.9),
        (0.6, 0.6),
        (0.8, 0.7),
        (0., 1.1),
        (f64::NAN, 1.),
        (0., f64::NAN),
    ] {
        c.prepare_uncertain_respond = low;
        c.prepare_confident_respond = high;
        assert!(c.validate().is_err());
    }
    c.prepare_uncertain_respond = 0.;
    c.prepare_confident_respond = 1.;
    c.validate().unwrap();
}

#[test]
fn active_confidence_and_fallback_share_the_silence_budget() {
    let mut c = ExpectedCostPolicy {
        prepare_window_min_ms: 100,
        prepare_window_max_ms: 400,
        ..Default::default()
    };
    let fresh = ctx(0, 0, false);
    assert_eq!(
        c.prepare_window_ms(0, 200, Some(p(0.46, 0.04, 0.5)), fresh),
        100
    );
    assert_eq!(
        c.prepare_window_ms(0, 200, Some(p(0.725, 0.275, 0.)), fresh),
        250
    );
    assert_eq!(c.prepare_window_ms(0, 200, Some(p(0., 0., 1.)), fresh), 400);
    assert_eq!(
        c.prepare_window_ms(0, 200, Some(p(1., 0., 0.)), ctx(1, 2000, false)),
        400
    );
    assert_eq!(c.prepare_window_ms(20, 200, None, fresh), 100);
    assert_eq!(c.prepare_window_ms(800, 200, None, fresh), 400);
    c.prepare_window_fallback_ms = Some(180);
    assert_eq!(c.prepare_window_ms(0, 200, None, fresh), 180);
    assert_eq!(c.prepare_window_ms(0, 2950, None, fresh), 50);
    assert_eq!(c.prepare_window_ms(0, 3100, None, fresh), 0);
}

#[test]
fn adaptive_reducer_uses_prior_pause_and_freezes_text_until_commit() {
    let c = ExpectedCostPolicy {
        prepare_window_max_ms: 400,
        ..Default::default()
    };
    let mut s = session();
    step(&mut s, start(10));
    step(&mut s, stop(100));
    step(&mut s, start(500));
    let token = evaluate_with(&mut s, 700, &c);
    step(&mut s, revision(&token));
    let effects = step_with(&mut s, decision(&token, 900, p(1., 0., 0.), false), &c);
    let [
        Effect::PrepareTurn {
            transcript: Some(text),
            ..
        },
        Effect::ScheduleCommitDeadline {
            token: commit,
            fire_at,
            reason,
        },
    ] = effects.as_slice()
    else {
        panic!("{effects:?}")
    };
    assert_eq!(text, "hello");
    assert_eq!(*fire_at, ms(1000));
    let mut late = revision(&token);
    if let TranscriptRevised { transcript, .. } = &mut late {
        transcript.revision = 2;
        transcript.text = "changed".into();
    }
    step(&mut s, late);
    let result = step_with(
        &mut s,
        CommitDeadlineReached {
            at: *fire_at,
            token: commit.clone(),
            reason: *reason,
        },
        &c,
    );
    assert!(matches!(result.as_slice(),[Effect::CommitTurn{transcript:Some(t),..}] if t==text));
    assert_eq!(s.history[0].text, "hello");
}

#[test]
fn adaptive_reducer_can_skip_or_shorten_a_fixed_window() {
    for (at, respond, window) in [(300, 1., 0), (3070, 0.8, 30)] {
        let c = ExpectedCostPolicy {
            prepare_window_max_ms: 400,
            ..Default::default()
        };
        let mut s = session().with_prepare_window_ms(300);
        step(&mut s, start(10));
        let token = evaluate_with(&mut s, 100, &c);
        let effects = step_with(
            &mut s,
            decision(&token, at, p(respond, 1. - respond, 0.), false),
            &c,
        );
        if window == 0 {
            assert!(matches!(effects.as_slice(), [Effect::CommitTurn { .. }]));
        } else {
            assert!(
                matches!(effects.as_slice(),[Effect::PrepareTurn{..},Effect::ScheduleCommitDeadline{fire_at,..}] if *fire_at==ms(at+window))
            );
        }
    }
}

#[test]
fn levels_use_preroll_then_quiet_frames_and_handle_extremes() {
    assert_eq!(extract_audio_levels(&[], &[]), None);
    let silent = extract_audio_levels(&[0], &[]).unwrap();
    assert_eq!(
        (silent.rms_dbfs, silent.peak_dbfs, silent.snr_db),
        (-90., -90., 0.)
    );
    let loud = extract_audio_levels(&[i16::MIN, 0], &[0; 320]).unwrap();
    assert_eq!((loud.peak_dbfs, loud.snr_db), (0., 60.));
    assert!((loud.rms_dbfs + 3.0103).abs() < 0.001);
    let mut speech = [16384; 3200];
    assert_eq!(extract_audio_levels(&speech, &[1; 319]).unwrap().snr_db, 0.);
    let levels = extract_audio_levels(&speech, &[1638; 320]).unwrap();
    assert!((levels.snr_db - 20.).abs() < 0.01);
    speech[..320].fill(1638);
    let fallback = extract_audio_levels(&speech, &[]).unwrap();
    assert!((fallback.snr_db - 19.55).abs() < 0.02);
}

#[test]
fn fallback_commits_pass_elapsed_time_and_context_without_evidence() {
    struct Fallback;
    impl TurnPolicy for Fallback {
        fn next_rung_ms(&self, _: usize) -> u64 {
            200
        }
        fn max_silence_ms(&self) -> u64 {
            3000
        }
        fn decide(&self, _: usize, _: u64, _: TurnActionDistribution) -> PolicyOutcome {
            panic!("unexpected prediction")
        }
        fn on_deadline(&self, _: u64) -> Option<PolicyOutcome> {
            Some(Commit(CommitReason::DegradedFallback))
        }
        fn on_inference_failure(&self, _: usize, _: u64, _: bool) -> PolicyOutcome {
            Commit(CommitReason::DegradedFallback)
        }
        fn prepare_window_ms(
            &self,
            default: u64,
            elapsed: u64,
            distribution: Option<TurnActionDistribution>,
            context: PolicyContext,
        ) -> u64 {
            assert_eq!(default, 300);
            assert!(distribution.is_none());
            assert_eq!(context, ctx(1, 400, false));
            500 - elapsed
        }
    }
    for failed in [false, true] {
        let mut s = session().with_prepare_window_ms(300);
        step(&mut s, start(10));
        step(&mut s, stop(100));
        step(&mut s, start(500));
        let event = if failed {
            failure(&evaluate(&mut s, 700), 1050)
        } else {
            deadline(step(&mut s, stop(700)), 900)
        };
        let effects = step_with(&mut s, event, &Fallback);
        assert!(
            matches!(effects.as_slice(),[Effect::PrepareTurn{..},Effect::ScheduleCommitDeadline{fire_at,..}] if *fire_at==ms(1200))
        );
    }
}
