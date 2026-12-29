use super::*;
#[cfg(feature = "cache")]
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio_util::sync::CancellationToken;
use turn_domain::*;
use turn_ports::*;

pub(crate) struct Store(pub i16);
impl AudioStore for Store {
    fn append(&self, _: &AudioFrame) -> Result<AudioSpan, PortError> {
        unreachable!()
    }
    fn retain(&self, _: &AudioSpan) -> Result<AudioLease, PortError> {
        unreachable!()
    }
    fn read_pcm_i16(&self, s: &AudioSpan) -> Result<Vec<i16>, PortError> {
        Ok(vec![
            self.0;
            usize::try_from(s.end().0 - s.start().0).unwrap()
        ])
    }
}
pub(crate) fn input() -> DecisionInput {
    let span = AudioSpan::new(
        StreamId("x".into()),
        StreamEpoch(0),
        SampleIndex(0),
        SampleIndex(640),
    )
    .unwrap();
    DecisionInput {
        token: OperationToken {
            session_id: SessionId("s".into()),
            turn_id: TurnId(1),
            generation: Generation(0),
            snapshot_id: SnapshotId(4),
            operation_id: OperationId(0),
        },
        stream_ms: 42,
        schema: DecisionSchema::TurnAction,
        history: vec![],
        assistant_state: AssistantState::Idle,
        timing: TurnTiming {
            silence_ms: 500,
            speech_ms: 40,
            pause_count: 1,
            ms_since_assistant: None,
            max_prior_pause_ms: 0,
            last_prior_pause_ms: 0,
        },
        evidence: TurnEvidence {
            audio_levels: None,
            audio_span: Some(span.clone()),
            live_audio_span: None,
            max_audio_tail_ms: Some(10),
            transcript: Some(TranscriptRevision {
                revision: 1,
                covered_audio: span,
                text: "hello".into(),
                stable_prefix_len: 5,
                is_final: true,
                diagnostics: SttDiagnostics {
                    no_speech_prob: Some(0.2),
                    ..Default::default()
                },
            }),
        },
    }
}
#[tokio::test]
async fn baseline_and_recording() {
    let i = input();
    let token = CancellationToken::new();
    for (ms, p) in [(500, 1.), (501, 0.)] {
        let r = FixedSilenceDecision::new(ms)
            .evaluate(&i, &Store(0), &token)
            .await
            .unwrap();
        assert_eq!(
            r.distribution,
            DecisionDistribution::TurnAction(TurnActionDistribution::new(p, 1. - p, 0.).unwrap())
        );
    }
    let r = RecordingStubResponder::default();
    r.commit_turn(
        TurnId(1),
        Some("hello"),
        i.evidence.audio_span.as_ref().unwrap(),
    )
    .await
    .unwrap();
    r.duck(1).await.unwrap();
    r.unduck(1).await.unwrap();
    r.stop(1).await.unwrap();
    assert_eq!(r.calls().unwrap().len(), 4);
}
#[cfg(feature = "wav")]
#[tokio::test]
async fn frames() {
    for name in ["rate", "stereo"] {
        assert!(
            matches!(WavFileSource::open(format!("fixtures/{name}.wav")),Err(PortError::InvalidInput(e)) if e.contains("ffmpeg"))
        );
    }
    let token = CancellationToken::new();
    let mut w = WavFileSource::open("fixtures/tone.wav").unwrap();
    for n in 0..102 {
        let f = w.next_frame(&token).await.unwrap().unwrap();
        assert_eq!(f.start, SampleIndex(n * 320));
        assert_eq!(f.samples.len(), 320);
        assert_eq!(f.samples[1], if n < 2 { 16384 } else { 0 });
    }
    assert!(w.next_frame(&token).await.unwrap().is_none());
    let mut w = WavFileSource::with_options("fixtures/tone.wav", 32, 0).unwrap();
    assert_eq!(
        w.next_frame(&token).await.unwrap().unwrap().samples.len(),
        512
    );
    assert_eq!(
        w.next_frame(&token).await.unwrap().unwrap().start,
        SampleIndex(512)
    );
}
#[cfg(feature = "energy-vad")]
#[test]
fn energy() {
    let mut vad = EnergyVad::default();
    let mut f = AudioFrame {
        stream_id: StreamId("x".into()),
        epoch: StreamEpoch(0),
        start: SampleIndex(0),
        samples: vec![0; 320],
        captured_wall_ms: None,
    };
    assert!(vad.observe(&f).unwrap()[0].speech_prob < 0.1);
    f.samples = [0, 8000, 0, -8000].repeat(80);
    assert!(vad.observe(&f).unwrap()[0].speech_prob > 0.9);
}
#[cfg(feature = "cache")]
#[tokio::test]
async fn cache() {
    struct Fake<'a>(&'a str, &'a AtomicUsize);
    #[async_trait]
    impl BatchSttPort for Fake<'_> {
        fn model_id(&self) -> &str {
            self.0
        }
        async fn transcribe(
            &self,
            _: &AudioSpan,
            _: &dyn AudioStore,
            _: &SttOptions,
            _: &CancellationToken,
        ) -> Result<TranscriptRevision, PortError> {
            self.1.fetch_add(1, Ordering::SeqCst);
            Ok(input().evidence.transcript.unwrap())
        }
    }
    let dir = TempDir::new().unwrap();
    let count = AtomicUsize::new(0);
    for (model, pcm, n) in [("a", 1, 1), ("a", 1, 1), ("b", 1, 2), ("b", 2, 3)] {
        let c = CachedSttAdapter::new(Fake(model, &count), &dir.0);
        c.transcribe(
            &input().evidence.audio_span.unwrap(),
            &Store(pcm),
            &SttOptions::default(),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(count.load(Ordering::SeqCst), n);
    }
}
#[cfg(any(feature = "whisper-cli", feature = "mlx-whisper"))]
#[test]
fn diagnostics() {
    for field in ["segments", "transcription"] {
        let data = serde_json::json!({(field):[{"text":" Hello"},{"text":" there","no_speech_prob":0.2,"avg_logprob":-0.3,"compression_ratio":1.1}]});
        let t = stt::parse(&data, &input().evidence.audio_span.unwrap()).unwrap();
        assert_eq!(t.text, "Hello there");
        assert_eq!(t.diagnostics.no_speech_prob, Some(0.2));
        assert_eq!(t.diagnostics.avg_logprob, Some(-0.3));
        assert_eq!(t.diagnostics.compression_ratio, Some(1.1));
    }
}
#[cfg(feature = "jsonl-trace")]
#[tokio::test]
async fn trace() {
    let dir = TempDir::new().unwrap();
    let path = dir.0.join("trace");
    let sink = JsonlTraceSink::open(&path).unwrap();
    let e = DomainEvent::AssistantPlaybackStarted {
        at: SampleIndex(1),
        playback_epoch: 2,
    };
    sink.record_event(1, 2, &e);
    sink.record_effect(2, 3, &Effect::DuckPlayback { playback_epoch: 2 });
    let p = FixedSilenceDecision::new(1)
        .evaluate(&input(), &Store(0), &CancellationToken::new())
        .await
        .unwrap();
    sink.record_prediction(3, &p);
    sink.flush().unwrap();
    let lines: Vec<serde_json::Value> = std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["wall_ms"], 2);
    assert_eq!(
        serde_json::from_value::<DomainEvent>(lines[0]["event"].clone()).unwrap(),
        e
    );
    assert_eq!(lines[2]["prediction"], serde_json::json!(p));
}

#[tokio::test]
async fn calibration_preserves_metadata_and_zero_mass() {
    struct Scores(FixedSilenceDecision);
    #[async_trait]
    impl TurnDecisionPort for Scores {
        fn spec(&self) -> &DecisionModelSpec {
            self.0.spec()
        }
        async fn evaluate(
            &self,
            i: &DecisionInput,
            _: &dyn AudioStore,
            _: &CancellationToken,
        ) -> Result<PredictionRecord, PortError> {
            Ok(decision::prediction(
                self.spec(),
                i,
                match i.schema {
                    DecisionSchema::TurnAction => DecisionDistribution::TurnAction(
                        TurnActionDistribution::new(1., 4., 0.).unwrap(),
                    ),
                    DecisionSchema::BargeInAction => DecisionDistribution::BargeInAction(
                        BargeInDistribution::new(1., 4., 9.).unwrap(),
                    ),
                },
                17,
            ))
        }
    }
    let profile = CalibrationProfile {
        temperature: 2.,
        class_bias: [4_f64.ln(), 0., 0.],
    };
    let a = CalibratedDecisionAdapter::new(Scores(FixedSilenceDecision::new(1)), profile);
    let mut i = input();
    let token = CancellationToken::new();
    let r = a.evaluate(&i, &Store(0), &token).await.unwrap();
    assert_eq!(r.latency_ms, 17);
    let DecisionDistribution::TurnAction(t) = r.distribution else {
        panic!()
    };
    assert!((t.respond - 0.5).abs() < 1e-12);
    assert_eq!(t.ignore, 0.);
    i.schema = DecisionSchema::BargeInAction;
    let r = a.evaluate(&i, &Store(0), &token).await.unwrap();
    let DecisionDistribution::BargeInAction(b) = r.distribution else {
        panic!()
    };
    assert!((b.interrupt - 2. / 7.).abs() < 1e-12);
    assert!((b.noise - 3. / 7.).abs() < 1e-12);
    let invalid = CalibratedDecisionAdapter::new(
        FixedSilenceDecision::new(1),
        CalibrationProfile {
            temperature: 0.,
            ..profile
        },
    );
    assert!(matches!(
        invalid.evaluate(&input(), &Store(0), &token).await,
        Err(PortError::InvalidInput(_))
    ));
}

/// A `python` in `dir` that finds only the packages that lie beside it: -S hides the installed ones.
///
/// Another process writes it. Held open for writing here, it could be inherited by a child that a parallel
/// test starts, and Linux runs no file that is open for writing ("Text file busy").
#[cfg(all(feature = "mlx-whisper", unix))]
pub(crate) fn stub_python(dir: &std::path::Path) -> std::path::PathBuf {
    let python = dir.join("python");
    let script = "#!/bin/sh\ncd \"$(dirname \"$0\")\" || exit 1\nexec python3 -E -S \"$@\"\n";
    let written = std::process::Command::new("/bin/sh")
        .args([
            "-c",
            "printf %s \"$1\" > \"$2\" && chmod 700 \"$2\"",
            "sh",
            script,
        ])
        .arg(&python)
        .status()
        .unwrap();
    assert!(written.success());
    python
}

#[cfg(all(feature = "mlx-whisper", unix))]
#[tokio::test]
async fn warm_mlx_reuses_python_and_reports_failures() {
    let dir = TempDir::new().unwrap();
    let python = stub_python(&dir.0);
    std::fs::write(dir.0.join("mlx_whisper.py"),r#"
import os
calls = 0
def transcribe(path, path_or_hf_repo, initial_prompt, language, condition_on_previous_text, **kwargs):
    global calls
    calls += 1
    assert open(path,'rb').read(4) == b'RIFF'
    assert path_or_hf_repo == 'fixture' and not condition_on_previous_text
    if initial_prompt == 'block':
        import time
        time.sleep(60)
    if calls == 3: raise ValueError('fixture error')
    if calls == 4: os._exit(1)
    print('progress')
    return dict(text=initial_prompt+str(calls), language=language, segments=[dict(avg_logprob=-0.5)])
"#).unwrap();
    let mut a = WarmMlxWhisperAdapter::new("fixture").with_python_bin(python);
    // The cancelled request blocks for a minute, so the next one replaces the worker.
    a.drain_timeout = std::time::Duration::from_millis(100);
    let span = input().evidence.audio_span.unwrap();
    let opts = SttOptions {
        language_hint: Some("en".into()),
        prompt_hint: Some("test".into()),
    };
    let token = CancellationToken::new();
    let blocked = SttOptions {
        prompt_hint: Some("block".into()),
        ..opts.clone()
    };
    let cancel = CancellationToken::new();
    let store = Store(1);
    let pending = a.transcribe(&span, &store, &blocked, &cancel);
    tokio::pin!(pending);
    tokio::select! {
        biased;
        result = &mut pending => panic!("unexpected result: {result:?}"),
        _ = tokio::task::yield_now() => cancel.cancel(),
    }
    assert!(matches!(pending.await, Err(PortError::Cancelled)));
    for expected in ["test1", "test2"] {
        let r = a.transcribe(&span, &Store(1), &opts, &token).await.unwrap();
        assert_eq!(r.text, expected);
        assert_eq!(r.diagnostics.avg_logprob, Some(-0.5));
        assert_eq!(r.diagnostics.language.as_deref(), Some("en"));
    }
    assert!(
        matches!(a.transcribe(&span,&Store(1),&opts,&token).await,Err(PortError::Backend(e)) if e.contains("fixture error"))
    );
    assert!(matches!(
        a.transcribe(&span, &Store(1), &opts, &token).await,
        Err(PortError::Backend(_))
    ));
}

#[test]
fn hardware_audio_is_chunk_independent() {
    for (rate, channels) in [(48000, 2), (44100, 1), (24000, 1), (16000, 1)] {
        let mut framer =
            ResamplingFramer::new(rate, channels, StreamId("input".into()), 123).unwrap();
        let input = if channels == 2 {
            [100i16, -200].repeat(48000)
        } else {
            vec![-50; usize::try_from(rate).unwrap()]
        };
        let frames: Vec<_> = input
            .chunks(127)
            .flat_map(|chunk| framer.push(chunk))
            .collect();
        assert_eq!(frames.len(), 50);
        for (i, frame) in (0u64..).zip(frames) {
            assert_eq!(frame.samples, vec![-50; 320]);
            assert_eq!(frame.start, SampleIndex(i * 320));
            assert_eq!(frame.captured_wall_ms, Some(123 + i * 20));
        }
    }
}

#[test]
fn passthrough_preserves_pcm_and_partial_frames() {
    let mut f = ResamplingFramer::new(16000, 1, StreamId("x".into()), 0).unwrap();
    let pcm = [i16::MIN, 0, 1, i16::MAX].repeat(80);
    assert!(f.push(&pcm[..319]).is_empty());
    assert_eq!(f.push(&pcm[319..])[0].samples, pcm);
}

#[cfg(feature = "wav")]
#[tokio::test(start_paused = true)]
async fn recorded_session_replays_with_optional_pacing() {
    let root = tempfile::tempdir().unwrap();
    assert!(SessionRecorder::create(root.path(), "../bad").is_err());
    let mut rec = SessionRecorder::create(root.path(), "session").unwrap();
    let mut f = ResamplingFramer::new(16000, 1, StreamId("x".into()), 0).unwrap();
    let frames = f.push(&[7; 640]);
    for frame in &frames {
        rec.record_frame(frame).unwrap();
    }
    rec.record_event(
        0,
        &DomainEvent::SpeechStarted {
            at: SampleIndex(0),
            pre_roll_start: SampleIndex(0),
        },
    )
    .unwrap();
    rec.record_commit(40, TurnId(1), Some("hello"));
    let dir = rec.finish().unwrap();
    assert_eq!(dir, root.path().join("session"));
    let case: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("case.json")).unwrap()).unwrap();
    assert_eq!(case["duration_ms"], 40);
    assert_eq!(case["metadata"]["commits"][0]["transcript"], "hello");
    assert_eq!(
        case["metadata"]["events"][0]["event"]["SpeechStarted"]["at"],
        0
    );
    assert_eq!(case["checkpoints"][0]["expected_action"], "RESPOND");
    for paced in [false, true] {
        let mut src = RealtimeWavSource::open(dir.join("audio.wav"), paced).unwrap();
        let cancel = CancellationToken::new();
        let start = tokio::time::Instant::now();
        for expected in &frames {
            let got = src.next_frame(&cancel).await.unwrap().unwrap();
            assert_eq!(got.samples, expected.samples);
            assert_eq!(got.start, expected.start);
        }
        assert_eq!(start.elapsed().as_millis(), if paced { 40 } else { 0 });
        assert!(src.next_frame(&cancel).await.unwrap().is_none());
        cancel.cancel();
        assert_eq!(src.next_frame(&cancel).await, Err(PortError::Cancelled));
    }
}

#[test]
fn fractional_resampling_shares_boundary_samples() {
    let mut f = ResamplingFramer::new(44100, 1, StreamId("x".into()), 0).unwrap();
    let mut input = [0i16; 882];
    input[2] = 441;
    assert!(f.push(&input[..2]).is_empty());
    let frame = f.push(&input[2..]).pop().unwrap();
    assert_eq!(&frame.samples[..3], &[121, 39, 0]);
}

#[cfg(feature = "wav")]
#[test]
fn wav_pcm_is_exact() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.wav");
    let write = |rate, samples: &[i16]| {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&path, spec).unwrap();
        for &s in samples {
            w.write_sample(s).unwrap();
        }
        w.finalize().unwrap();
    };
    // Not a multiple of a frame, so padding would show.
    let samples: Vec<i16> = (0..321).collect();
    write(16000, &samples);
    assert_eq!(read_wav_pcm16_tail(&path, u32::MAX).unwrap(), samples);
    for (max, start) in [(400, 0), (321, 0), (320, 1), (1, 320), (0, 321)] {
        assert_eq!(read_wav_pcm16_tail(&path, max).unwrap(), samples[start..]);
    }
    write(8000, &samples);
    assert!(matches!(
        read_wav_pcm16_tail(&path, u32::MAX),
        Err(PortError::InvalidInput(_))
    ));
}

#[cfg(feature = "wav")]
#[test]
fn wav_tail_of_a_long_recording_is_the_trailing_window() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("long.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    // Ten seconds whose values never repeat within the file's first 30000 samples.
    let samples: Vec<i16> = (0..30000).cycle().take(160_000).collect();
    let mut w = hound::WavWriter::create(&path, spec).unwrap();
    for &s in &samples {
        w.write_sample(s).unwrap();
    }
    w.finalize().unwrap();
    let tail = read_wav_pcm16_tail(&path, 128_000).unwrap();
    assert_eq!(tail, samples[32_000..]);
    // A file cut short of its declared length fails instead of returning less audio.
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(200_000).unwrap();
    assert!(read_wav_pcm16_tail(&path, 128_000).is_err());
}
