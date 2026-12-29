use crate::{args::*, calibration::Profiles, pipeline::*, presets};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{
    io::{self, IsTerminal, Write},
    path::Path,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio_util::sync::CancellationToken;
use turn_adapters::{CpalMicSource, RealtimeWavSource, SessionRecorder};
use turn_domain::*;
use turn_ports::{AudioSource, BatchSttPort, PortError, TraceSink};
use turn_runtime::{FixedSilenceWorkflow, RunMode, SessionRunner};

fn policy(args: &Live) -> Result<PolicySpec> {
    let w = args.workflow;
    ensure!(
        (w == Workflow::W0) == (args.policy == Policy::Fixed),
        "w0 requires --policy fixed and all other workflows require cost or hazard"
    );
    match &args.policy_config {
        Some(_) if w == Workflow::W0 => {
            anyhow::bail!("--policy-config requires an inference workflow, not w0")
        }
        Some(path) => PolicySpec::load(path),
        None => Ok(PolicySpec::preset(args.policy)),
    }
}

fn strategy(
    args: &Live,
    stt: Arc<dyn BatchSttPort>,
    trace: Arc<dyn TraceSink>,
    local: &std::cell::RefCell<Vec<Model>>,
) -> Result<Strategy> {
    let w = args.workflow;
    let hybrid_flags = args.models.hybrid_flags();
    ensure!(
        hybrid_flags.is_empty() || w == Workflow::W5Hybrid,
        "{} requires --workflow w5-hybrid",
        hybrid_flags.join(", ")
    );
    let plan = HybridPlan::from_args(&args.models)?;
    let default = match w {
        Workflow::W0 => Decision::Fixed,
        Workflow::W1 => Decision::SddText,
        Workflow::W2 => Decision::SddAudio,
        Workflow::W3 | Workflow::W4 => Decision::SddMultimodal,
        Workflow::W4Dual => {
            ensure!(
                args.decision.is_none(),
                "w4-dual pairs sdd-audio and sdd-text automatically, omit --decision"
            );
            Decision::SddAudio
        }
        Workflow::W5Hybrid => Decision::GeminiDirectMultimodal,
        Workflow::Shadow => anyhow::bail!("shadow is only available in eval"),
    };
    let d = args.decision.unwrap_or(default);
    ensure!(
        compatible(w, d) && (w != Workflow::W0 || d == Decision::Fixed),
        "incompatible --decision {} for {}",
        label(d),
        label(w)
    );
    ensure!(
        w != Workflow::W0 || args.calibration.is_none(),
        "w0 has no predictions to calibrate"
    );
    let profiles = Profiles::load(args.calibration.as_deref())?;
    let options = DecisionOptions {
        models: &args.models,
        prompt_version: args.prompt_version,
        question_mode: args.question_mode,
        sdd_transport: args.sdd_transport,
        audio_tail_ms: args.audio_tail_ms,
    };
    let model = |d| {
        let m = decision(&options, d, &profiles, None)?;
        if !m
            .spec()
            .supported_schemas
            .contains(&DecisionSchema::BargeInAction)
        {
            local.borrow_mut().push(m.clone());
        }
        Ok(m)
    };
    Ok(match w {
        Workflow::W0 => Arc::new(FixedSilenceWorkflow { stt: Some(stt) }),
        Workflow::W3 => cascade(
            CascadeMode::WaitOnly,
            model(args.models.cascade_tier1.decision())?,
            model(d)?,
            stt,
        ),
        Workflow::W5Hybrid => {
            let eot = |dir: &Path| {
                local_eot(dir, &profiles).inspect(|m| local.borrow_mut().push(m.clone()))
            };
            hybrid(stt, model, eot, d, &plan, trace, None)?.1
        }
        Workflow::W4Dual => dual(stt, model, trace)?,
        _ => workflow(stt, model(d)?),
    })
}

fn preset_strategy(
    resolved: &presets::ResolvedPreset,
    stt: Arc<dyn BatchSttPort>,
    trace: Arc<dyn TraceSink>,
    local: &std::cell::RefCell<Vec<Model>>,
) -> Result<Strategy> {
    let profiles = Profiles::load(None)?;
    let model = |d| match d {
        Decision::SmartTurn => local_audio_preflighted(
            resolved.audio_preflighted.clone(),
            &resolved.audio_bundle,
            &profiles,
        ),
        other => anyhow::bail!(
            "preset {} does not support decision {}",
            resolved.name(),
            label(other)
        ),
    };
    let model = |d| model(d).inspect(|m| local.borrow_mut().push(m.clone()));
    let eot = |dir: &Path| {
        let bundle = resolved
            .eot_preflighted(dir)
            .with_context(|| format!("missing preflighted EOT bundle for {}", dir.display()))?
            .clone();
        local_eot_preflighted(bundle, dir, &profiles)
            .inspect(|m| local.borrow_mut().push(m.clone()))
    };
    let plan = resolved.hybrid_plan();
    Ok(hybrid(stt, model, eot, Decision::LocalEotOnnx, &plan, trace, None)?.1)
}

pub struct LiveModels {
    pub policy: PolicySpec,
    pub workflow: Strategy,
    pub stt: Arc<dyn BatchSttPort>,
    pub vad: VadFactory,
    pub local: Vec<Model>,
    pub eager: bool,
    pub preset: Option<&'static str>,
}

pub fn load(args: &Live, trace: Arc<dyn TraceSink>) -> Result<LiveModels> {
    let local = std::cell::RefCell::new(Vec::new());
    args.validate_preset_conflicts()?;
    let stt_spec = presets::stt_spec(args)?;
    let resolved = args
        .preset
        .map(|preset| presets::resolve(preset, args.models_dir.as_deref()))
        .transpose()?;
    if let (Some(resolved), Vad::Silero) = (&resolved, args.vad) {
        presets::resolve_silero_vad(&resolved.models_dir, presets::silero_vad_env_override())?;
    }
    let policy = match &resolved {
        Some(resolved) => resolved.policy_spec(),
        None => policy(args)?,
    };
    let stt = prompted(stt(stt_spec, None)?, args.whisper_prompt.as_deref())?;
    let workflow = match &resolved {
        Some(resolved) => preset_strategy(resolved, stt.clone(), trace, &local)?,
        None => strategy(args, stt.clone(), trace, &local)?,
    };
    let vad = vad_factory(args.vad, resolved.as_ref().map(|r| r.models_dir.as_path()))?;
    Ok(LiveModels {
        policy,
        workflow,
        stt,
        vad,
        local: local.into_inner(),
        eager: resolved.as_ref().map_or(args.eager_stt, |r| r.eager_stt),
        preset: resolved.as_ref().map(|r| r.name()),
    })
}

pub async fn run(args: Listen) -> Result<()> {
    let cancel = CancellationToken::new();
    let trace = Arc::new(LiveTrace {
        cancel: cancel.clone(),
        output: Mutex::new(Output {
            json: args.json_events,
            beep: args.beep,
            terminal: io::stdout().is_terminal(),
            ..Output::new(Box::new(io::stdout()), Box::new(io::stderr()))
        }),
    });
    let LiveModels {
        policy,
        workflow,
        stt,
        vad,
        eager,
        preset,
        ..
    } = load(&args, trace.clone())?;
    let policy = policy.build();
    let mut detector = vad();
    let ctrl_c = tokio::signal::ctrl_c();
    tokio::pin!(ctrl_c);
    if !args.json_events && io::stderr().is_terminal() {
        eprintln!("Warming up STT...");
    }
    // Before the microphone opens, because its queue holds only a fraction of a second.
    tokio::select! {
        biased;
        signal = &mut ctrl_c => {
            cancel.cancel();
            return signal.map_err(Into::into);
        }
        result = stt.warmup(&cancel) => result.context("STT warmup failed")?,
    }
    let (inner, stream): (Box<dyn AudioSource>, _) = match &args.from_wav {
        Some(path) => (
            Box::new(RealtimeWavSource::open(path, args.realtime)?),
            path.to_string_lossy().into_owned(),
        ),
        None => (
            Box::new(CpalMicSource::open(args.device.as_deref())?),
            String::from("mic"),
        ),
    };
    let mode = if args.from_wav.is_some() && !args.realtime {
        RunMode::Replay
    } else {
        RunMode::Realtime
    };
    let id = format!(
        "session-{}",
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    );
    let state = SessionState::new(SessionId(id.clone()), StreamId(stream), StreamEpoch(0));
    let mut runner = SessionRunner::new(state, policy.as_ref(), workflow, trace.clone(), mode);
    runner.eager_stt_on_speech_stop = eager;
    if !args.json_events {
        match preset {
            Some(name) => writeln!(
                io::stdout(),
                "Listening (preset: {}) · Ctrl-C to stop",
                name
            )?,
            None => writeln!(io::stdout(), "Listening · Ctrl-C to stop")?,
        }
    }
    let mut source = Capture {
        inner,
        trace: trace.clone(),
        pending_recording: args.record_dir.map(|root| (root, id)),
    };
    let result = {
        let session = runner.run(&mut source, detector.as_mut(), &cancel);
        tokio::pin!(session);
        tokio::select! {
            biased;
            signal = &mut ctrl_c => {
                cancel.cancel();
                match session.await {
                    Ok(_) | Err(PortError::Cancelled) => signal.map_err(anyhow::Error::from),
                    Err(e) => Err(e.into()),
                }
            }
            result = &mut session => result.map(|_|()).map_err(anyhow::Error::from),
        }
    };
    drop(source);
    let mut out = trace.output.lock().unwrap();
    if let Some(recorder) = out.recorder.take() {
        let dir = recorder.finish()?;
        eprintln!("Saved {}", dir.display());
    }
    if out.terminal && !out.json && out.paused.is_some() {
        writeln!(io::stdout())?;
    }
    if let Some(error) = out.error.take() {
        return Err(error);
    }
    result
}

// Tap canonical frames before VAD so runtime-generated EOF silence is never recorded.
struct Capture {
    inner: Box<dyn AudioSource>,
    trace: Arc<LiveTrace>,
    // Ctrl-C before the first frame must not publish an empty fixture.
    pending_recording: Option<(std::path::PathBuf, String)>,
}
#[async_trait::async_trait]
impl AudioSource for Capture {
    async fn next_frame(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<Option<AudioFrame>, PortError> {
        // Unpaced WAV reads are always ready. Give the signal handler time to run.
        tokio::task::consume_budget().await;
        let frame = self.inner.next_frame(cancel).await?;
        if let Some(frame) = &frame {
            let mut out = self.trace.output.lock().unwrap();
            if let Some((root, id)) = self.pending_recording.take() {
                out.recorder = Some(SessionRecorder::create(root, &id)?);
            }
            if let Some(recorder) = &mut out.recorder {
                recorder.record_frame(frame)?;
            }
            let ms = frame.start.to_stream_ms();
            if !out.json && out.terminal && out.paused.is_some() && ms % 100 == 0 {
                out.draw(ms, "WAIT", false)
                    .map_err(|e| PortError::Backend(e.to_string()))?;
            }
        }
        Ok(frame)
    }
}

struct LiveTrace {
    cancel: CancellationToken,
    output: Mutex<Output>,
}
impl LiveTrace {
    // TraceSink callbacks are infallible. Stop the session and report the first I/O error.
    fn update(&self, write: impl FnOnce(&mut Output) -> Result<()>) {
        let mut out = self.output.lock().unwrap();
        if out.error.is_none()
            && let Err(error) = write(&mut out)
        {
            out.error = Some(error);
            self.cancel.cancel();
        }
    }
}

struct Output {
    stdout: Box<dyn Write + Send>,
    stderr: Box<dyn Write + Send>,
    json: bool,
    beep: bool,
    terminal: bool,
    paused: Option<u64>,
    active: Option<OperationToken>,
    transcript: String,
    probabilities: Option<TurnActionDistribution>,
    recorder: Option<SessionRecorder>,
    error: Option<anyhow::Error>,
}

impl Output {
    fn new(stdout: Box<dyn Write + Send>, stderr: Box<dyn Write + Send>) -> Self {
        Self {
            stdout,
            stderr,
            json: false,
            beep: false,
            terminal: false,
            paused: None,
            active: None,
            transcript: String::new(),
            probabilities: None,
            recorder: None,
            error: None,
        }
    }
    fn draw(&mut self, ms: u64, state: &str, permanent: bool) -> io::Result<()> {
        let stdout = &mut self.stdout;
        if self.terminal {
            write!(stdout, "\r\x1b[2K")?;
        }
        let pause = self.paused.map_or(0, |start| ms.saturating_sub(start));
        write!(stdout, "{state:<8}  pause {pause:>4} ms  P(R/W/I) ")?;
        if let Some(p) = self.probabilities {
            write!(stdout, "{:.2}/{:.2}/{:.2}", p.respond, p.wait, p.ignore)?;
        } else {
            write!(stdout, "—")?;
        }
        if permanent {
            writeln!(
                stdout,
                "  {}",
                self.transcript.replace(char::is_control, " ")
            )?;
        }
        stdout.flush()
    }
}
impl TraceSink for LiveTrace {
    fn record_event(&self, ms: u64, wall: u64, event: &DomainEvent) {
        self.update(|out| {
            if let Some(r) = &mut out.recorder {
                r.record_event(ms, event)?;
            }
            if out.json {
                writeln!(
                    out.stdout,
                    "{}",
                    json!({"stream_ms":ms,"wall_ms":wall,"event":event})
                )?;
                return Ok(());
            }
            let status = match event {
                DomainEvent::SpeechStarted { .. } => {
                    out.paused = None;
                    out.active = None;
                    out.transcript.clear();
                    out.probabilities = None;
                    "SPEECH"
                }
                DomainEvent::SpeechStopped { at, .. } => {
                    out.paused = Some(at.to_stream_ms());
                    "PAUSED"
                }
                DomainEvent::TranscriptRevised {
                    token, transcript, ..
                } if out.active.as_ref() == Some(token) => {
                    out.transcript.clone_from(&transcript.text);
                    return Ok(());
                }
                DomainEvent::DecisionEvaluated {
                    token, prediction, ..
                } if !prediction.is_shadow && out.active.as_ref() == Some(token) => {
                    if let DecisionDistribution::TurnAction(p) = prediction.distribution {
                        out.probabilities = Some(p);
                    }
                    return Ok(());
                }
                // Resumed speech cancels stale inference, which is not a failure.
                DomainEvent::InferenceFailed { reason, .. }
                    if *reason == PortError::Cancelled.to_string() =>
                {
                    return Ok(());
                }
                DomainEvent::InferenceFailed { stage, reason, .. } => {
                    writeln!(out.stderr, "{stage:?} failed: {reason}")?;
                    "FAILED"
                }
                _ => return Ok(()),
            };
            out.draw(ms, status, true)?;
            Ok(())
        })
    }

    fn record_effect(&self, ms: u64, wall: u64, effect: &Effect) {
        self.update(|out| {
            if let Effect::CommitTurn {
                turn_id,
                transcript,
                ..
            } = effect
                && let Some(r) = &mut out.recorder
            {
                r.record_commit(ms, *turn_id, transcript.as_deref());
            }
            if out.json {
                writeln!(
                    out.stdout,
                    "{}",
                    json!({"stream_ms":ms,"wall_ms":wall,"effect":effect})
                )?;
                return Ok(());
            }
            let status = match effect {
                Effect::EvaluateEvidence { token, .. } => {
                    out.active = Some(token.clone());
                    return Ok(());
                }
                Effect::ScheduleSilenceDeadline { .. } => "WAIT",
                Effect::PrepareTurn { transcript, .. } => {
                    if let Some(text) = transcript {
                        out.transcript.clone_from(text);
                    }
                    "PREPARE"
                }
                Effect::CommitTurn { transcript, .. } => {
                    if let Some(text) = transcript {
                        out.transcript.clone_from(text);
                    }
                    "COMMIT"
                }
                Effect::DiscardTurn { .. } => "IGNORE",
                _ => return Ok(()),
            };
            out.active = None;
            out.draw(ms, status, true)?;
            if out.beep && matches!(effect, Effect::CommitTurn { .. }) {
                out.stdout.write_all(b"\x07")?;
                out.stdout.flush()?;
            }
            // The pause continues until the turn commits, is ignored, or speech resumes.
            if !matches!(
                effect,
                Effect::ScheduleSilenceDeadline { .. } | Effect::PrepareTurn { .. }
            ) {
                out.paused = None;
            }
            Ok(())
        })
    }

    fn record_prediction(&self, ms: u64, p: &PredictionRecord) {
        self.update(|out| {
            if out.json {
                writeln!(out.stdout, "{}", json!({"stream_ms":ms,"prediction":p}))?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Vec<u8>>>);
    impl Write for Shared {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().write(bytes)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    impl Shared {
        /// Everything written since the last call.
        fn take(&self) -> String {
            String::from_utf8(std::mem::take(&mut self.0.lock().unwrap())).unwrap()
        }
    }

    fn live(json: bool, beep: bool) -> (LiveTrace, Shared, Shared) {
        let (stdout, stderr) = (Shared::default(), Shared::default());
        let output = Output {
            json,
            beep,
            ..Output::new(Box::new(stdout.clone()), Box::new(stderr.clone()))
        };
        let trace = LiveTrace {
            cancel: CancellationToken::new(),
            output: Mutex::new(output),
        };
        (trace, stdout, stderr)
    }

    fn failure(reason: &str) -> DomainEvent {
        DomainEvent::InferenceFailed {
            at: SampleIndex(0),
            token: OperationToken {
                session_id: SessionId("s".into()),
                turn_id: TurnId(1),
                generation: Generation(0),
                snapshot_id: SnapshotId(0),
                operation_id: OperationId(0),
            },
            stage: InferenceStage::Stt,
            reason: reason.into(),
        }
    }

    fn span() -> AudioSpan {
        let (start, end) = (SampleIndex(0), SampleIndex(320));
        AudioSpan::new(StreamId("x".into()), StreamEpoch(0), start, end).unwrap()
    }
    fn prepare(transcript: Option<&str>) -> Effect {
        Effect::PrepareTurn {
            turn_id: TurnId(1),
            generation: Generation(0),
            transcript: transcript.map(String::from),
            turn_span: span(),
            reason: CommitReason::ExpectedCost,
        }
    }
    fn commit() -> Effect {
        Effect::CommitTurn {
            turn_id: TurnId(1),
            generation: Generation(0),
            transcript: None,
            turn_span: span(),
            reason: CommitReason::ExpectedCost,
        }
    }

    #[test]
    fn cancelled_inference_is_recorded_but_not_reported() {
        let (trace, stdout, stderr) = live(false, false);
        let dir = tempfile::tempdir().unwrap();
        let mut recorder = SessionRecorder::create(dir.path(), "session").unwrap();
        recorder
            .record_frame(&AudioFrame {
                stream_id: StreamId("x".into()),
                epoch: StreamEpoch(0),
                start: SampleIndex(0),
                samples: vec![0; 320],
                captured_wall_ms: None,
            })
            .unwrap();
        trace.output.lock().unwrap().recorder = Some(recorder);
        trace.record_event(1, 1, &failure("operation cancelled"));
        assert_eq!((stdout.take(), stderr.take()), Default::default());
        let recorder = trace.output.lock().unwrap().recorder.take().unwrap();
        let case = std::fs::read(recorder.finish().unwrap().join("case.json")).unwrap();
        let case: serde_json::Value = serde_json::from_slice(&case).unwrap();
        let recorded = &case["metadata"]["events"][0]["event"]["InferenceFailed"];
        assert_eq!(recorded["reason"], "operation cancelled");

        // A real failure stays visible, even one that mentions a cancellation.
        let reason = "backend error: operation cancelled";
        trace.record_event(2, 2, &failure(reason));
        assert!(stdout.take().starts_with("FAILED"));
        assert_eq!(stderr.take(), format!("Stt failed: {reason}\n"));

        let (trace, stdout, _) = live(true, false);
        trace.record_event(1, 1, &failure("operation cancelled"));
        let row: serde_json::Value = serde_json::from_str(&stdout.take()).unwrap();
        let reported = &row["event"]["InferenceFailed"];
        assert_eq!(reported["reason"], "operation cancelled");
    }

    #[test]
    fn prepare_shows_the_transcript_and_keeps_the_pause() {
        let (trace, stdout, _) = live(false, false);
        let stopped = DomainEvent::SpeechStopped {
            at: SampleIndex::from_stream_ms(100),
            post_roll_end: SampleIndex::from_stream_ms(100),
        };
        trace.record_event(100, 100, &stopped);
        stdout.take();
        trace.record_effect(400, 400, &prepare(Some("hello there")));
        let line = stdout.take();
        assert!(line.starts_with("PREPARE "), "{line}");
        assert!(line.contains("pause  300 ms") && line.ends_with("hello there\n"));
        // Without a transcript the last one stays.
        trace.record_effect(450, 450, &prepare(None));
        assert!(stdout.take().ends_with("hello there\n"));
        trace.record_effect(600, 600, &commit());
        let line = stdout.take();
        assert!(line.starts_with("COMMIT ") && line.contains("pause  500 ms"));
        assert!(line.ends_with("hello there\n"), "{line:?}");
    }

    #[test]
    fn beep_rings_once_per_commit_outside_json() {
        for (json, beep, bells) in [(false, true, 1), (false, false, 0), (true, true, 0)] {
            let (trace, stdout, stderr) = live(json, beep);
            trace.record_effect(1, 1, &prepare(None));
            assert!(!stdout.take().contains('\x07'));
            trace.record_effect(2, 2, &commit());
            assert_eq!(stdout.take().matches('\x07').count(), bells);
            assert_eq!(stderr.take(), "");
        }
    }
}
