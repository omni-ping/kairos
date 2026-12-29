use super::*;
use crate::args::{Cli, Command};
use async_trait::async_trait;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::{rc::Rc, time::Duration};
use tokio::{net::TcpStream, time::timeout};
use tokio_tungstenite::{WebSocketStream, client_async, tungstenite::Message};

struct Mock;
#[async_trait]
impl WorkflowStrategy for Mock {
    fn workflow_id(&self) -> &str {
        "mock"
    }
    async fn execute_evaluation(
        &self,
        i: &DecisionInput,
        store: &dyn AudioStore,
        _: &CancellationToken,
    ) -> EvaluationOutput {
        let span = i.evidence.audio_span.clone().unwrap();
        assert!(store.read_pcm_i16(&span).unwrap().contains(&-12345));
        let distribution = match i.schema {
            DecisionSchema::TurnAction => {
                DecisionDistribution::TurnAction(TurnActionDistribution::new(1., 0., 0.).unwrap())
            }
            DecisionSchema::BargeInAction => {
                let AssistantState::Responding {
                    ducked: true,
                    playback_epoch,
                } = i.assistant_state
                else {
                    panic!("expected ducked playback")
                };
                let (a, b, c) = match playback_epoch {
                    1 => (0., 1., 0.),
                    2 => (0., 0., 1.),
                    _ => (1., 0., 0.),
                };
                DecisionDistribution::BargeInAction(BargeInDistribution::new(a, b, c).unwrap())
            }
        };
        EvaluationOutput {
            failures: vec![],
            transcript: Some(TranscriptRevision {
                covered_audio: span,
                text: format!("history {}", i.history.len()),
                revision: 1,
                is_final: true,
                stable_prefix_len: 0,
                diagnostics: Default::default(),
            }),
            predictions: vec![PredictionRecord {
                model_id: "mock".into(),
                model_version: "1".into(),
                question_version: "1".into(),
                schema: i.schema,
                distribution,
                snapshot_id: i.token.snapshot_id,
                is_shadow: false,
                modality: EvidenceModality::AudioOnly,
                latency_ms: 0,
            }],
        }
    }
}

struct Client(WebSocketStream<TcpStream>);
impl Client {
    async fn send(&mut self, v: Value) {
        self.0.send(Message::text(v.to_string())).await.unwrap()
    }
    async fn event(&mut self, kind: &str) -> Value {
        let m = self.0.next().await.unwrap().unwrap();
        let v: Value = serde_json::from_str(m.to_text().unwrap()).unwrap();
        assert_eq!(v["type"], kind, "{v}");
        v
    }
    async fn start(&mut self) {
        self.send(json!({"type":"session_start","room_id":"room","sample_rate":16000}))
            .await;
        assert_eq!(self.event("ready").await["room_id"], "room");
    }
    async fn pcm(&mut self, sample: i16, ms: usize) {
        self.0
            .send(Message::binary(sample.to_le_bytes().repeat(ms * 16)))
            .await
            .unwrap();
    }
    async fn speak(&mut self) {
        self.pcm(-12345, 200).await;
        assert_eq!(self.event("vad").await["speech"], true);
    }
    async fn pause(&mut self) -> Value {
        self.pcm(0, 460).await;
        assert_eq!(self.event("vad").await["speech"], false);
        self.event("transcript").await
    }
}

fn engine() -> Rc<Engine> {
    Rc::new(Engine {
        policy: Box::new(HazardLadderPolicy::default()),
        workflow: Arc::new(Mock),
        vad: vad_factory(crate::args::Vad::Energy, None).unwrap(),
        eager: false,
        window: 400,
    })
}
async fn session<F: AsyncFnOnce(Client)>(engine: Rc<Engine>, serial: u64, client: F) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = async {
        let (stream, _) = listener.accept().await.unwrap();
        ws::connection(stream, engine, serial).await.unwrap();
    };
    let peer = async {
        let stream = TcpStream::connect(addr).await.unwrap();
        stream.set_nodelay(true).unwrap();
        let (ws, _) = client_async(format!("ws://{addr}/"), stream).await.unwrap();
        client(Client(ws)).await;
    };
    timeout(Duration::from_secs(5), async {
        tokio::join!(server, peer);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn revoke_then_release() {
    session(engine(), 1, async |mut c| {
        c.start().await;
        c.speak().await;
        c.pause().await;
        let draft = c.event("prepare_turn").await;
        c.speak().await;
        assert_eq!(
            c.event("cancel_prepared").await["turn_id"],
            draft["turn_id"]
        );
        c.pause().await;
        let draft = c.event("prepare_turn").await;
        c.pcm(0, 500).await;
        let commit = c.event("commit_turn").await;
        assert_eq!(commit["turn_id"], draft["turn_id"]);
        assert_eq!(commit["transcript"], draft["transcript"]);
        c.send(json!({"type":"session_end"})).await;
        assert!(c.0.next().await.unwrap().unwrap().is_close());
    })
    .await;
}

#[tokio::test]
async fn playback_and_disconnect() {
    let shared = engine();
    session(shared.clone(), 1, async |mut c| {
        c.start().await;
        for (epoch, action) in [(1, "backchannel"), (2, "noise"), (3, "interrupt")] {
            c.send(json!({"type":"playback_started","epoch":epoch}))
                .await;
            for (id, text) in [(epoch, "Hello "), (epoch - 1, "stale"), (epoch, "there!")] {
                c.send(json!({"type":"playback_spoken","epoch":id,"text":text}))
                    .await;
            }
            c.speak().await;
            assert_eq!(c.event("duck").await["epoch"], epoch);
            assert_eq!(c.pause().await["text"], format!("history {}", epoch - 1));
            if epoch == 3 {
                c.event("stop").await;
                let event = c.event("barge_in").await;
                assert_eq!(event["action"], action);
                assert_eq!(event["spoken_text_so_far"], "Hello there!");
                c.event("commit_turn").await;
            } else {
                c.event("unduck").await;
                assert_eq!(c.event("barge_in").await["action"], action);
                c.event("ignored").await;
                c.send(json!({"type":"playback_ended","epoch":epoch})).await;
            }
        }
    })
    .await;
    session(shared, 2, async |mut c| {
        c.start().await;
        c.speak().await;
        assert_eq!(c.pause().await["text"], "history 0");
        c.event("prepare_turn").await;
        // Abrupt disconnect while a release timer is pending.
    })
    .await;
}

#[tokio::test]
async fn reject_invalid_input() {
    session(engine(), 1, async |mut c| {
        c.send(json!({"type":"session_start","room_id":"room","sample_rate":8000}))
            .await;
        c.event("error").await;
    })
    .await;
    session(engine(), 2, async |mut c| {
        c.start().await;
        c.0.send(Message::binary(vec![1])).await.unwrap();
        c.event("error").await;
    })
    .await;
}

fn parse(flags: &str) -> Serve {
    let Command::Serve(args) = Cli::try_parse_from_args(
        [crate::branding::APP_NAME, "serve"]
            .into_iter()
            .chain(flags.split_whitespace()),
    )
    .unwrap()
    .command
    else {
        unreachable!()
    };
    args
}
#[tokio::test]
async fn bind_and_models() {
    assert_eq!(
        parse("").live.preset,
        Some(crate::args::ListenPreset::Assistant)
    );
    assert_eq!(
        parse("--turnnet-bundle bundle").live.decision,
        Some(crate::args::Decision::TurnNetOnnx)
    );
    assert!(parse("--allow-lan --listen 0.0.0.0:8192").allow_lan);
    let args = parse("--preset assistant --models-dir models --vad energy --stt fake");
    assert_eq!(args.listen.to_string(), "127.0.0.1:8192");
    assert!(!args.allow_lan);
    args.live.validate_preset_conflicts().unwrap();
    assert!(
        parse("--decision turn-net-onnx --turnnet-bundle bundle")
            .live
            .models
            .turnnet_bundle
            .is_some()
    );
    for bind in ["0.0.0.0:8192", "[::]:8192", "192.168.1.1:8192"] {
        assert!(
            run(parse(&format!("--listen {bind}")))
                .await
                .unwrap_err()
                .to_string()
                .contains("--allow-lan")
        );
    }
}

#[derive(Default)]
struct Recognizer {
    warmups: std::sync::atomic::AtomicUsize,
    calls: std::sync::atomic::AtomicUsize,
}
#[async_trait]
impl BatchSttPort for Recognizer {
    fn model_id(&self) -> &str {
        "counted"
    }
    async fn warmup(&self, _: &CancellationToken) -> Result<(), PortError> {
        self.warmups
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
    async fn transcribe(
        &self,
        span: &AudioSpan,
        _: &dyn AudioStore,
        _: &SttOptions,
        _: &CancellationToken,
    ) -> Result<TranscriptRevision, PortError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let text = match span.stream_id.0.as_str() {
            "ws-1" => "First",
            "ws-2" => "Uh-huh!",
            "ws-3" => "[noise]",
            _ => "Stop here",
        };
        Ok(TranscriptRevision {
            covered_audio: span.clone(),
            text: text.into(),
            revision: 1,
            is_final: true,
            stable_prefix_len: 0,
            diagnostics: Default::default(),
        })
    }
}

#[tokio::test]
async fn fixed_workflow_shares_warm_recognizer_and_isolates_playback() {
    use std::sync::atomic::Ordering;
    let args = parse("--workflow w0 --stt fake --vad energy");
    let mut models = listen::load(&args.live, Arc::new(models::ModelTrace)).unwrap();
    let stt = Arc::new(Recognizer::default());
    models.stt = stt.clone();
    let engine = Rc::new(
        models::initialize(models, 300, &CancellationToken::new())
            .await
            .unwrap(),
    );
    let ordinary = session(engine.clone(), 1, async |mut c| {
        c.start().await;
        c.speak().await;
        assert_eq!(c.pause().await["text"], "First");
        c.event("prepare_turn").await;
        c.pcm(0, 400).await;
        assert_eq!(c.event("commit_turn").await["transcript"], "First");
    });
    let during_playback = async |serial, action: &str| {
        session(engine.clone(), serial, async |mut c| {
            c.start().await;
            c.speak().await;
            c.send(json!({"type":"playback_started","epoch":1})).await;
            c.event("duck").await;
            c.send(json!({"type":"playback_spoken","epoch":1,"text":format!("session {serial}")}))
                .await;
            c.pause().await;
            if action == "interrupt" {
                assert_eq!(c.event("stop").await["spoken_text_so_far"], "session 4");
            } else {
                c.event("unduck").await;
            }
            assert_eq!(c.event("barge_in").await["action"], action);
        })
        .await
    };
    tokio::join!(
        ordinary,
        during_playback(2, "backchannel"),
        during_playback(3, "noise"),
        during_playback(4, "interrupt")
    );
    assert_eq!(stt.warmups.load(Ordering::SeqCst), 1);
    assert_eq!(stt.calls.load(Ordering::SeqCst), 4);
}

#[tokio::test]
async fn disconnect_cancels_inflight_inference() {
    struct Pending(tokio::sync::mpsc::Sender<CancellationToken>);
    #[async_trait]
    impl WorkflowStrategy for Pending {
        fn workflow_id(&self) -> &str {
            "pending"
        }
        async fn execute_evaluation(
            &self,
            _: &DecisionInput,
            _: &dyn AudioStore,
            cancel: &CancellationToken,
        ) -> EvaluationOutput {
            self.0.send(cancel.clone()).await.unwrap();
            std::future::pending().await
        }
    }
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let mut server = engine();
    Rc::get_mut(&mut server).unwrap().workflow = Arc::new(Pending(tx));
    let mut operation = None;
    session(server, 1, async |mut c| {
        c.start().await;
        c.speak().await;
        c.pcm(0, 460).await;
        assert_eq!(c.event("vad").await["stream_ms"], 200);
        operation = rx.recv().await;
    })
    .await;
    assert!(operation.unwrap().is_cancelled());
}

#[tokio::test]
async fn playback_during_unresolved_pause() {
    session(engine(), 1, async |mut c| {
        c.start().await;
        for (epoch, action) in [(1, "backchannel"), (2, "noise"), (3, "interrupt")] {
            c.speak().await;
            // VAD has closed the segment but the first silence rung is at 200 ms.
            c.pcm(0, 160).await;
            assert_eq!(c.event("vad").await["speech"], false);
            c.send(json!({"type":"playback_started","epoch":epoch}))
                .await;
            assert_eq!(c.event("duck").await["epoch"], epoch);
            c.send(json!({"type":"playback_spoken","epoch":epoch,"text":"Just this."}))
                .await;
            c.pcm(0, 300).await;
            c.event("transcript").await;
            if action == "interrupt" {
                assert_eq!(c.event("stop").await["epoch"], epoch);
                let report = c.event("barge_in").await;
                assert_eq!(report["action"], action);
                assert_eq!(report["spoken_text_so_far"], "Just this.");
                c.event("commit_turn").await;
            } else {
                assert_eq!(c.event("unduck").await["epoch"], epoch);
                assert_eq!(c.event("barge_in").await["action"], action);
                c.event("ignored").await;
                c.send(json!({"type":"playback_ended","epoch":epoch})).await;
            }
        }
    })
    .await;
}

#[tokio::test]
async fn prepare_deadline_stops_overlapping_playback_before_commit() {
    session(engine(), 1, async |mut c| {
        c.start().await;
        c.speak().await;
        c.pause().await;
        let draft = c.event("prepare_turn").await;
        c.send(json!({"type":"playback_started","epoch":3})).await;
        assert_eq!(c.event("duck").await["epoch"], 3);
        for text in ["So ", "far"] {
            c.send(json!({"type":"playback_spoken","epoch":3,"text":text}))
                .await;
        }
        c.pcm(0, 500).await;
        let stop = c.event("stop").await;
        assert_eq!(stop["epoch"], 3);
        assert_eq!(stop["spoken_text_so_far"], "So far");
        let report = c.event("barge_in").await;
        assert_eq!(report["epoch"], 3);
        assert_eq!(report["action"], "interrupt");
        assert_eq!(report["spoken_text_so_far"], "So far");
        let commit = c.event("commit_turn").await;
        assert_eq!(commit["turn_id"], draft["turn_id"]);
        assert_eq!(commit["transcript"], draft["transcript"]);
    })
    .await;
}

#[tokio::test]
async fn playback_during_prepare_is_interrupted_by_resumed_speech() {
    session(engine(), 1, async |mut c| {
        c.start().await;
        c.speak().await;
        c.pause().await;
        let draft = c.event("prepare_turn").await;
        c.send(json!({"type":"playback_started","epoch":3})).await;
        assert_eq!(c.event("duck").await["epoch"], 3);
        c.send(json!({"type":"playback_spoken","epoch":3,"text":"So far"}))
            .await;
        c.speak().await;
        assert_eq!(
            c.event("cancel_prepared").await["turn_id"],
            draft["turn_id"]
        );
        assert_eq!(c.pause().await["turn_id"], draft["turn_id"]);
        let stop = c.event("stop").await;
        assert_eq!(stop["epoch"], 3);
        assert_eq!(stop["spoken_text_so_far"], "So far");
        let report = c.event("barge_in").await;
        assert_eq!(report["action"], "interrupt");
        assert_eq!(report["spoken_text_so_far"], "So far");
        assert_eq!(c.event("commit_turn").await["turn_id"], draft["turn_id"]);
    })
    .await;
}

#[tokio::test]
async fn playback_replaces_inflight_turn_evaluation() {
    struct Delayed(tokio::sync::mpsc::Sender<CancellationToken>);
    #[async_trait]
    impl WorkflowStrategy for Delayed {
        fn workflow_id(&self) -> &str {
            "delayed"
        }
        async fn execute_evaluation(
            &self,
            i: &DecisionInput,
            store: &dyn AudioStore,
            cancel: &CancellationToken,
        ) -> EvaluationOutput {
            if i.schema == DecisionSchema::TurnAction {
                self.0.send(cancel.clone()).await.unwrap();
                cancel.cancelled().await;
            }
            Mock.execute_evaluation(i, store, cancel).await
        }
    }
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let mut server = engine();
    Rc::get_mut(&mut server).unwrap().workflow = Arc::new(Delayed(tx));
    session(server, 1, async |mut c| {
        c.start().await;
        c.speak().await;
        c.pcm(0, 460).await;
        c.event("vad").await;
        let old = rx.recv().await.unwrap();
        c.send(json!({"type":"playback_started","epoch":1})).await;
        c.event("duck").await;
        assert!(old.is_cancelled());
        c.event("transcript").await;
        c.event("unduck").await;
        assert_eq!(c.event("barge_in").await["action"], "backchannel");
        c.event("ignored").await;
    })
    .await;
}

#[tokio::test]
async fn reports_oversized_frame_and_playback() {
    session(engine(), 1, async |mut c| {
        c.start().await;
        c.0.send(Message::binary(vec![0; 256 * 1024 + 2]))
            .await
            .unwrap();
        c.event("error").await;
    })
    .await;
    session(engine(), 2, async |mut c| {
        c.start().await;
        c.send(json!({"type":"playback_started","epoch":1})).await;
        for _ in 0..2 {
            c.send(json!({"type":"playback_spoken","epoch":1,"text":"a".repeat(130 * 1024)}))
                .await;
        }
        assert!(
            c.event("error").await["message"]
                .as_str()
                .unwrap()
                .contains("playback text too long")
        );
    })
    .await;
}

struct DiagnosticWorkflow(
    std::sync::Mutex<std::collections::VecDeque<(&'static str, SttDiagnostics)>>,
);
#[async_trait]
impl WorkflowStrategy for DiagnosticWorkflow {
    fn workflow_id(&self) -> &str {
        "diagnostic-mock"
    }
    async fn execute_evaluation(
        &self,
        i: &DecisionInput,
        _: &dyn AudioStore,
        _: &CancellationToken,
    ) -> EvaluationOutput {
        let span = i.evidence.audio_span.clone().unwrap();
        let (text, diagnostics) = self.0.lock().unwrap().pop_front().unwrap();
        EvaluationOutput {
            failures: vec![],
            transcript: Some(TranscriptRevision {
                covered_audio: span,
                text: text.into(),
                revision: 1,
                is_final: true,
                stable_prefix_len: 0,
                diagnostics,
            }),
            predictions: vec![PredictionRecord {
                model_id: "diagnostic-mock".into(),
                model_version: "1".into(),
                question_version: "1".into(),
                schema: i.schema,
                distribution: DecisionDistribution::TurnAction(
                    TurnActionDistribution::new(1., 0., 0.).unwrap(),
                ),
                snapshot_id: i.token.snapshot_id,
                is_shadow: false,
                modality: EvidenceModality::Multimodal,
                latency_ms: 0,
            }],
        }
    }
}

fn assert_diagnostics(
    event: &Value,
    expected_logprob: Option<f64>,
    expected_no_speech: Option<f64>,
) {
    match expected_logprob {
        Some(expected) => {
            let actual = event["avg_logprob"]
                .as_f64()
                .unwrap_or_else(|| panic!("missing avg_logprob in {event}"));
            assert!(
                (actual - expected).abs() < 1e-6,
                "{actual} != {expected} in {event}"
            );
        }
        None => assert!(
            event.get("avg_logprob").is_none(),
            "unexpected avg_logprob in {event}"
        ),
    }
    match expected_no_speech {
        Some(expected) => {
            let actual = event["no_speech_prob"]
                .as_f64()
                .unwrap_or_else(|| panic!("missing no_speech_prob in {event}"));
            assert!(
                (actual - expected).abs() < 1e-6,
                "{actual} != {expected} in {event}"
            );
        }
        None => assert!(
            event.get("no_speech_prob").is_none(),
            "unexpected no_speech_prob in {event}"
        ),
    }
}

#[tokio::test]
async fn asr_diagnostics_forwarded_and_omitted_when_missing() {
    let cases = [
        (
            "both present",
            SttDiagnostics {
                avg_logprob: Some(-0.25),
                no_speech_prob: Some(0.125),
                ..Default::default()
            },
            Some(-0.25),
            Some(0.125),
        ),
        ("both missing", SttDiagnostics::default(), None, None),
        (
            "only logprob",
            SttDiagnostics {
                avg_logprob: Some(-0.5),
                no_speech_prob: None,
                ..Default::default()
            },
            Some(-0.5),
            None,
        ),
        (
            "only no speech",
            SttDiagnostics {
                avg_logprob: None,
                no_speech_prob: Some(0.75),
                ..Default::default()
            },
            None,
            Some(0.75),
        ),
    ];
    let workflow = Arc::new(DiagnosticWorkflow(std::sync::Mutex::new(
        cases
            .iter()
            .map(|(text, diag, _, _)| (*text, diag.clone()))
            .collect(),
    )));
    let mut server = engine();
    Rc::get_mut(&mut server).unwrap().workflow = workflow;
    session(server, 1, async |mut c| {
        c.start().await;
        for (text, _, expected_logprob, expected_no_speech) in cases {
            c.speak().await;
            let transcript = c.pause().await;
            assert_eq!(transcript["text"], text);
            assert_diagnostics(&transcript, expected_logprob, expected_no_speech);
            let prepare = c.event("prepare_turn").await;
            assert_eq!(prepare["transcript"], text);
            assert_diagnostics(&prepare, expected_logprob, expected_no_speech);
            c.pcm(0, 500).await;
            let commit = c.event("commit_turn").await;
            assert_eq!(commit["transcript"], text);
            assert_diagnostics(&commit, expected_logprob, expected_no_speech);
        }
    })
    .await;
}

#[tokio::test]
async fn asr_diagnostics_reset_when_prepared_turn_is_revoked() {
    let workflow = Arc::new(DiagnosticWorkflow(std::sync::Mutex::new(
        std::collections::VecDeque::from([
            (
                "first draft",
                SttDiagnostics {
                    avg_logprob: Some(-0.25),
                    no_speech_prob: Some(0.125),
                    ..Default::default()
                },
            ),
            ("second draft", SttDiagnostics::default()),
        ]),
    )));
    let mut server = engine();
    Rc::get_mut(&mut server).unwrap().workflow = workflow;
    session(server, 1, async |mut c| {
        c.start().await;
        c.speak().await;
        let first_t = c.pause().await;
        assert_diagnostics(&first_t, Some(-0.25), Some(0.125));
        let first_prepare = c.event("prepare_turn").await;
        assert_diagnostics(&first_prepare, Some(-0.25), Some(0.125));
        c.speak().await;
        assert_eq!(
            c.event("cancel_prepared").await["turn_id"],
            first_prepare["turn_id"]
        );
        let second_t = c.pause().await;
        assert_diagnostics(&second_t, None, None);
        let second_prepare = c.event("prepare_turn").await;
        assert_diagnostics(&second_prepare, None, None);
        c.pcm(0, 500).await;
        let commit = c.event("commit_turn").await;
        assert_eq!(commit["transcript"], "second draft");
        assert_diagnostics(&commit, None, None);
    })
    .await;
}

#[tokio::test]
async fn turnnet_bundle_cli_selection_and_startup_validation() {
    let selected = parse("--turnnet-bundle my_turnnet --stt fake --vad energy");
    assert_eq!(selected.live.preset, None);
    assert_eq!(
        selected.live.decision,
        Some(crate::args::Decision::TurnNetOnnx)
    );
    assert!(matches!(selected.live.workflow, crate::args::Workflow::W4));
    assert!(matches!(selected.live.policy, crate::args::Policy::Cost));
    assert_eq!(
        selected.live.models.turnnet_bundle.as_deref(),
        Some(std::path::Path::new("my_turnnet"))
    );
    selected.live.validate_preset_conflicts().unwrap();

    let conflict = parse("--preset assistant --turnnet-bundle my_turnnet");
    assert!(
        conflict
            .live
            .validate_preset_conflicts()
            .unwrap_err()
            .to_string()
            .contains("--turnnet-bundle")
    );

    let bad_workflow = parse("--turnnet-bundle my_turnnet --workflow w1 --stt fake --vad energy");
    assert!(
        listen::load(&bad_workflow.live, Arc::new(models::ModelTrace))
            .err()
            .unwrap()
            .to_string()
            .contains("incompatible --decision turn-net-onnx for w1")
    );

    // Bind a loopback port first: invalid bundles must fail before TcpListener::bind,
    // so run() returns a TurnNet loading error rather than AddressInUse.
    let occupied = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = occupied.local_addr().unwrap();
    let dir = tempfile::tempdir().unwrap();

    let missing = dir.path().join("does-not-exist");
    let empty = dir.path().join("empty");
    std::fs::create_dir(&empty).unwrap();

    let bad_manifest = dir.path().join("bad-manifest");
    std::fs::create_dir(&bad_manifest).unwrap();
    std::fs::write(bad_manifest.join("turnnet_manifest.json"), "{not json").unwrap();

    let missing_onnx = dir.path().join("missing-onnx");
    std::fs::create_dir(&missing_onnx).unwrap();
    std::fs::write(
        missing_onnx.join("turnnet_manifest.json"),
        json!({
            "manifest_version": 1,
            "model_id": "kairos-turnnet-v1",
            "model_version": "v1",
            "license": "apache-2.0",
            "audio_onnx_file": "audio_encoder_q8.onnx",
            "text_onnx_file": "text_encoder_q8.onnx",
            "fusion_onnx_file": "fusion_head.onnx",
            "tokenizer_file": "tokenizer.json",
            "embedding_dim": 512,
            "max_text_tokens": 192,
            "sample_rate_hz": 16000,
            "window_ms": 8000
        })
        .to_string(),
    )
    .unwrap();

    for bundle in [&missing, &empty, &bad_manifest, &missing_onnx] {
        let mut args = parse("--stt fake --vad energy");
        args.listen = addr;
        args.live.preset = None;
        args.live.decision = Some(crate::args::Decision::TurnNetOnnx);
        args.live.models.turnnet_bundle = Some(bundle.clone());
        let err = run(args).await.unwrap_err().to_string();
        assert!(
            err.contains("loading TurnNet bundle"),
            "expected TurnNet bundle error for {}, got: {err}",
            bundle.display()
        );
    }
}

#[tokio::test]
async fn turnnet_workflow_warms_up_once_and_shares_across_sessions() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingTurnNet {
        spec: DecisionModelSpec,
        eval_calls: AtomicUsize,
        prefetch_calls: AtomicUsize,
        seen_streams: std::sync::Mutex<Vec<String>>,
    }
    #[async_trait]
    impl TurnDecisionPort for CountingTurnNet {
        fn models_ignore(&self) -> bool {
            true
        }
        fn spec(&self) -> &DecisionModelSpec {
            &self.spec
        }
        async fn prefetch_audio(
            &self,
            _: &DecisionInput,
            _: &dyn AudioStore,
            _: &CancellationToken,
        ) -> Result<(), PortError> {
            self.prefetch_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        async fn evaluate(
            &self,
            i: &DecisionInput,
            _: &dyn AudioStore,
            _: &CancellationToken,
        ) -> Result<PredictionRecord, PortError> {
            assert_eq!(i.schema, DecisionSchema::TurnAction);
            self.eval_calls.fetch_add(1, Ordering::SeqCst);
            let stream = i.evidence.audio_span.as_ref().unwrap().stream_id.0.clone();
            self.seen_streams.lock().unwrap().push(stream);
            Ok(PredictionRecord {
                model_id: self.spec.model_id.clone(),
                model_version: self.spec.model_version.clone(),
                question_version: self.spec.question_version.clone(),
                modality: EvidenceModality::Multimodal,
                schema: i.schema,
                distribution: DecisionDistribution::TurnAction(
                    TurnActionDistribution::new(1., 0., 0.).unwrap(),
                ),
                latency_ms: 0,
                is_shadow: false,
                snapshot_id: i.token.snapshot_id,
            })
        }
    }

    struct DiagnosticRecognizer {
        warmups: AtomicUsize,
        calls: AtomicUsize,
    }
    #[async_trait]
    impl BatchSttPort for DiagnosticRecognizer {
        fn model_id(&self) -> &str {
            "diag-counted"
        }
        async fn warmup(&self, _: &CancellationToken) -> Result<(), PortError> {
            self.warmups.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        async fn transcribe(
            &self,
            span: &AudioSpan,
            _: &dyn AudioStore,
            _: &SttOptions,
            _: &CancellationToken,
        ) -> Result<TranscriptRevision, PortError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let (text, diagnostics) = match span.stream_id.0.as_str() {
                "ws-1" => (
                    "Turn one",
                    SttDiagnostics {
                        avg_logprob: Some(-0.25),
                        no_speech_prob: Some(0.0625),
                        ..Default::default()
                    },
                ),
                "ws-2" => ("Turn two", SttDiagnostics::default()),
                _ => ("Uh-huh!", SttDiagnostics::default()),
            };
            Ok(TranscriptRevision {
                covered_audio: span.clone(),
                text: text.into(),
                revision: 1,
                is_final: true,
                stable_prefix_len: 0,
                diagnostics,
            })
        }
    }

    let stt = Arc::new(DiagnosticRecognizer {
        warmups: AtomicUsize::new(0),
        calls: AtomicUsize::new(0),
    });
    let turnnet = Arc::new(CountingTurnNet {
        spec: DecisionModelSpec {
            model_id: "kairos-turnnet-v1".into(),
            model_version: "v1".into(),
            question_version: "local-turnnet-v1".into(),
            required_evidence: EvidenceRequirement::Multimodal,
            supported_schemas: vec![DecisionSchema::TurnAction],
        },
        eval_calls: AtomicUsize::new(0),
        prefetch_calls: AtomicUsize::new(0),
        seen_streams: std::sync::Mutex::new(Vec::new()),
    });
    let stt_port: Arc<dyn BatchSttPort> = stt.clone();
    let model_port: Model = turnnet.clone();
    let live_models = listen::LiveModels {
        policy: PolicySpec::Cost(ExpectedCostPolicy::default()),
        workflow: workflow(stt_port.clone(), model_port.clone()),
        stt: stt_port,
        vad: vad_factory(crate::args::Vad::Energy, None).unwrap(),
        local: vec![model_port],
        eager: false,
        preset: None,
    };

    let engine = Rc::new(
        models::initialize(live_models, 300, &CancellationToken::new())
            .await
            .unwrap(),
    );
    assert_eq!(stt.warmups.load(Ordering::SeqCst), 1);
    assert_eq!(turnnet.eval_calls.load(Ordering::SeqCst), 1);
    assert_eq!(turnnet.seen_streams.lock().unwrap().as_slice(), ["warmup"]);

    let s1 = session(engine.clone(), 1, async |mut c| {
        c.start().await;
        c.speak().await;
        let t = c.pause().await;
        assert_eq!(t["text"], "Turn one");
        assert_diagnostics(&t, Some(-0.25), Some(0.0625));
        let p = c.event("prepare_turn").await;
        assert_eq!(p["transcript"], "Turn one");
        assert_diagnostics(&p, Some(-0.25), Some(0.0625));
        c.pcm(0, 400).await;
        let commit = c.event("commit_turn").await;
        assert_eq!(commit["transcript"], "Turn one");
        assert_diagnostics(&commit, Some(-0.25), Some(0.0625));
    });
    let s2 = session(engine.clone(), 2, async |mut c| {
        c.start().await;
        c.speak().await;
        let t = c.pause().await;
        assert_eq!(t["text"], "Turn two");
        assert_diagnostics(&t, None, None);
        let p = c.event("prepare_turn").await;
        assert_eq!(p["transcript"], "Turn two");
        assert_diagnostics(&p, None, None);
        c.pcm(0, 400).await;
        let commit = c.event("commit_turn").await;
        assert_eq!(commit["transcript"], "Turn two");
        assert_diagnostics(&commit, None, None);
    });
    let s3 = session(engine, 3, async |mut c| {
        c.start().await;
        c.speak().await;
        c.send(json!({"type":"playback_started","epoch":1})).await;
        c.event("duck").await;
        c.pause().await;
        c.event("unduck").await;
        assert_eq!(c.event("barge_in").await["action"], "backchannel");
        c.event("ignored").await;
    });
    tokio::join!(s1, s2, s3);

    assert_eq!(stt.warmups.load(Ordering::SeqCst), 1);
    assert_eq!(stt.calls.load(Ordering::SeqCst), 3);
    assert_eq!(turnnet.eval_calls.load(Ordering::SeqCst), 3);
    assert_eq!(turnnet.prefetch_calls.load(Ordering::SeqCst), 2);
    let mut streams = turnnet.seen_streams.lock().unwrap().clone();
    streams.sort();
    assert_eq!(streams, vec!["warmup", "ws-1", "ws-2"]);
}
