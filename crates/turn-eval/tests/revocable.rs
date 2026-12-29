//! Offline latency-aware replay and revocable prepare accounting on synthetic tones.
use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use turn_domain::*;
use turn_eval::{Action::*, runner::*, *};

/// Speech `segments` (ms) are a loud tone; everything else is digital silence.
fn fixture(
    root: &Path,
    id: &str,
    segments: &[(u64, u64)],
    duration_ms: u64,
    checkpoints: Vec<Checkpoint>,
) -> Fixture {
    let dir = root.join(id);
    std::fs::create_dir_all(&dir).unwrap();
    let mut wav = hound::WavWriter::create(
        dir.join("audio.wav"),
        hound::WavSpec {
            channels: 1,
            sample_rate: 16000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )
    .unwrap();
    for n in 0..duration_ms * 16 {
        let speaking = segments.iter().any(|&(a, b)| (a * 16..b * 16).contains(&n));
        let phase = (n % 80) as f64 / 80. * std::f64::consts::TAU;
        wav.write_sample(if speaking {
            (phase.sin() * 8000.) as i16
        } else {
            0
        })
        .unwrap();
    }
    wav.finalize().unwrap();
    let real = Fixture::load(Path::new("tests/data/yes")).unwrap();
    let mut case = real.case;
    case.id = id.into();
    case.duration_ms = duration_ms;
    case.checkpoints = checkpoints;
    std::fs::write(dir.join("case.json"), serde_json::to_vec(&case).unwrap()).unwrap();
    Fixture::load(&dir).unwrap()
}

/// Always RESPOND-confident, recording `latency_ms` as its inference time.
struct Confident {
    latency_ms: u64,
    stt_requested: AtomicBool,
}
#[async_trait::async_trait]
impl turn_ports::WorkflowStrategy for Confident {
    fn evaluation_stt(&self) -> Option<Arc<dyn turn_ports::BatchSttPort>> {
        self.stt_requested.store(true, Ordering::Relaxed);
        Some(Arc::new(turn_adapters::FakeStt))
    }
    fn workflow_id(&self) -> &str {
        "confident"
    }
    async fn execute_evaluation(
        &self,
        input: &turn_ports::DecisionInput,
        _: &dyn turn_ports::AudioStore,
        _: &tokio_util::sync::CancellationToken,
    ) -> turn_ports::EvaluationOutput {
        turn_ports::EvaluationOutput {
            transcript: None,
            predictions: vec![PredictionRecord {
                model_id: "confident".into(),
                model_version: "1".into(),
                question_version: "v1".into(),
                modality: EvidenceModality::AudioOnly,
                schema: input.schema,
                distribution: DecisionDistribution::TurnAction(
                    TurnActionDistribution::new(0.9, 0.05, 0.05).unwrap(),
                ),
                latency_ms: self.latency_ms,
                is_shadow: false,
                snapshot_id: input.token.snapshot_id,
            }],
            failures: vec![],
        }
    }
}

fn pipeline(latency_ms: u64) -> Pipeline {
    Pipeline {
        shadows: vec![],
        workflow: Arc::new(Confident {
            latency_ms,
            stt_requested: AtomicBool::new(false),
        }),
        policy: Box::new(HazardLadderPolicy {
            respond_thresholds: vec![0.7],
            ..Default::default()
        }),
        vad: Box::new(turn_adapters::EnergyVad::default()),
    }
}

fn clean(root: &Path) -> Fixture {
    fixture(
        root,
        "clean",
        &[(100, 600)],
        3000,
        vec![Checkpoint::new("eot", 600, 3000, Respond)],
    )
}

/// One internal pause at 600–900 ms, then the final turn end at 1400 ms.
fn hold(root: &Path) -> Fixture {
    fixture(
        root,
        "hold",
        &[(100, 600), (900, 1400)],
        4000,
        vec![
            Checkpoint::new("hold", 600, 900, Wait),
            Checkpoint::new("eot", 1400, 4000, Respond),
        ],
    )
}

async fn log(f: &Fixture, latency_ms: u64, config: ReplayConfig) -> Log {
    replay_with_config(f, pipeline(latency_ms), config)
        .await
        .unwrap()
}

const fn config(run_mode: EvalRunMode, prepare_window_ms: u64) -> ReplayConfig {
    ReplayConfig {
        run_mode,
        prepare_window_ms,
        eager_stt_on_speech_stop: false,
    }
}

#[tokio::test]
async fn replay_requests_speech_stop_stt_only_when_enabled() {
    let dir = tempfile::tempdir().unwrap();
    let f = clean(dir.path());
    for enabled in [false, true] {
        let workflow = Arc::new(Confident {
            latency_ms: 0,
            stt_requested: AtomicBool::new(false),
        });
        let pipeline = Pipeline {
            workflow: workflow.clone(),
            ..pipeline(0)
        };
        let config = ReplayConfig {
            eager_stt_on_speech_stop: enabled,
            ..Default::default()
        };
        let log = replay_with_config(&f, pipeline, config).await.unwrap();
        assert_eq!(log.commits, [800]);
        assert_eq!(workflow.stt_requested.load(Ordering::Relaxed), enabled);
    }
}

#[tokio::test]
async fn default_config_reproduces_instant_replay() {
    let dir = tempfile::tempdir().unwrap();
    let f = hold(dir.path());
    let old = replay(&f, pipeline(120)).await.unwrap();
    let new = log(&f, 120, ReplayConfig::default()).await;
    assert_eq!(old.commits, [800, 1600]);
    assert_eq!(new.commits, old.commits);
    assert!(new.prepared.is_empty() && new.cancelled_prepares.is_empty());
    assert_eq!(ReplayConfig::default(), config(EvalRunMode::Instant, 0));
}

#[tokio::test]
async fn recorded_latency_delays_results_and_fences_resumed_speech() {
    let dir = tempfile::tempdir().unwrap();
    let f = clean(dir.path());
    assert_eq!(log(&f, 120, ReplayConfig::default()).await.commits, [800]);
    let recorded = log(&f, 120, config(EvalRunMode::RecordedLatency, 0)).await;
    assert_eq!(recorded.commits, [920]);
    assert_eq!(recorded.predictions[0].0, 920);
    assert_eq!(
        log(&f, 120, config(EvalRunMode::FixedLatency(250), 0))
            .await
            .commits,
        [1050]
    );
    // A zero recorded latency is exactly instant delivery.
    assert_eq!(
        log(&f, 0, config(EvalRunMode::RecordedLatency, 0))
            .await
            .commits,
        [800]
    );

    // Instant replay cuts the 600–900 ms hold. With 120 ms of recorded inference
    // the result lands at 920 ms, after speech resumed at 900 ms, so it is fenced.
    let f = hold(dir.path());
    assert_eq!(
        log(&f, 120, ReplayConfig::default()).await.commits,
        [800, 1600]
    );
    let healed = log(&f, 120, config(EvalRunMode::RecordedLatency, 0)).await;
    assert_eq!(healed.commits, [1720]);
    assert_eq!(healed.predictions.len(), 2, "stale result is still traced");
    // 80 ms of latency arrives before resumption and still cuts the hold.
    assert_eq!(
        log(&f, 80, config(EvalRunMode::RecordedLatency, 0))
            .await
            .commits,
        [880, 1680]
    );
}

#[tokio::test]
async fn prepare_window_revokes_hold_cutoffs() {
    let dir = tempfile::tempdir().unwrap();
    let f = hold(dir.path());
    let l = log(&f, 120, config(EvalRunMode::Instant, 300)).await;
    assert_eq!(l.prepared, [800, 1600]);
    assert_eq!(l.cancelled_prepares, [900]);
    assert_eq!(l.commits, [1900]);
    assert_eq!(
        metrics::prepare_fates(&l.prepared, &l.cancelled_prepares, &l.commits),
        [
            (800, metrics::PrepareFate::Cancelled { at: 900 }),
            (1600, metrics::PrepareFate::Committed { at: 1900 }),
        ]
    );
    let both = log(&f, 120, config(EvalRunMode::RecordedLatency, 400)).await;
    assert_eq!((both.prepared, both.commits), (vec![1720], vec![2120]));
}

fn matrix() -> Matrix {
    toml::from_str("workflows=['w']\nmodels=['confident']\npolicies=['ladder']").unwrap()
}

async fn report(fixtures: &[Fixture], config: ReplayConfig) -> Report {
    run_matrix_with_config(&matrix(), fixtures, |_| Ok(pipeline(120)), None, config)
        .await
        .unwrap()
        .remove(0)
}

#[tokio::test]
async fn revocable_metrics_are_reported_beside_eot_bench() {
    let dir = tempfile::tempdir().unwrap();
    let fixtures = [clean(dir.path()), hold(dir.path())];

    let baseline = report(&fixtures, ReplayConfig::default()).await;
    assert!(baseline.metrics.revocable.is_none());
    let e = &baseline.metrics.eot_bench;
    assert_eq!(e.hold_false_cutoff_rate, 1.);
    assert_eq!(
        (e.mean_dead_air_ms, e.mean_end_to_end_ms),
        (Some(200), Some(320))
    );
    // The default report serializes exactly as before this feature.
    let json = serde_json::to_value(&baseline).unwrap();
    assert!(json.get("replay").is_none());
    assert!(json["metrics"].get("revocable").is_none());
    let legacy = run(&matrix(), &fixtures, |_| Ok(pipeline(120)))
        .await
        .unwrap();
    assert_eq!(
        serde_json::to_value(&legacy[0].metrics).unwrap(),
        json["metrics"]
    );

    let revocable = report(&fixtures, config(EvalRunMode::Instant, 300)).await;
    assert_eq!(revocable.replay, config(EvalRunMode::Instant, 300));
    assert!(revocable.cases.iter().all(|c| c.passed));
    let r = revocable.metrics.revocable.clone().unwrap();
    assert_eq!(
        (
            r.prepares_started,
            r.prepares_cancelled,
            r.prepares_committed
        ),
        (3, 1, 2)
    );
    assert!((r.cancel_rate - 1. / 3.).abs() < 1e-12);
    assert_eq!(r.mean_prepare_dead_air_ms, Some(200));
    assert_eq!(r.mean_audible_dead_air_ms, Some(500));
    let e = &revocable.metrics.eot_bench;
    assert_eq!(e.hold_false_cutoff_rate, 0.);
    assert_eq!(e.mean_dead_air_ms, Some(500));
    // The prepare's triggering inference latency is still added to audible dead air.
    assert_eq!(e.mean_end_to_end_ms, Some(620));
    let reloaded: Report =
        serde_json::from_slice(&serde_json::to_vec(&revocable).unwrap()).unwrap();
    assert_eq!(reloaded.metrics.revocable, Some(r));
    assert_eq!(reloaded.replay, revocable.replay);
    assert_eq!(reloaded.cases[1].log.cancelled_prepares, [900]);

    // Recorded latency already sits on the stream clock, so it is not counted twice.
    let delayed = report(&fixtures[..1], config(EvalRunMode::RecordedLatency, 0)).await;
    let e = &delayed.metrics.eot_bench;
    assert_eq!(
        (e.mean_dead_air_ms, e.mean_end_to_end_ms),
        (Some(320), Some(320))
    );
    assert!(delayed.metrics.revocable.is_none());
}

#[test]
fn prepare_fates_pair_each_prepare_once() {
    use metrics::{PrepareFate::*, prepare_fates};
    assert!(prepare_fates(&[], &[5], &[7]).is_empty());
    assert_eq!(
        prepare_fates(&[100, 300, 600], &[200], &[50, 450, 900]),
        [
            (100, Cancelled { at: 200 }),
            (300, Committed { at: 450 }),
            (600, Committed { at: 900 }),
        ]
    );
    assert_eq!(prepare_fates(&[100], &[], &[]), [(100, Unresolved)]);
    assert_eq!(
        prepare_fates(&[100], &[150], &[150]),
        [(100, Committed { at: 150 })]
    );
    // A commit after a cancellation but before the next prepare is not this prepare's.
    assert_eq!(
        prepare_fates(&[100], &[120], &[180]),
        [(100, Cancelled { at: 120 })]
    );
}

#[test]
fn logs_and_scorecards_without_revocable_fields_still_load() {
    let log: Log = serde_json::from_str(
        r#"{"commits":[1],"discards":[],"transcripts":[],"predictions":[],"failures":[]}"#,
    )
    .unwrap();
    assert!(log.prepared.is_empty() && log.cancelled_prepares.is_empty());
    let replay: ReplayConfig =
        serde_json::from_str(r#"{"run_mode":{"fixed_latency":250},"prepare_window_ms":0}"#)
            .unwrap();
    assert!(!replay.eager_stt_on_speech_stop);
    assert_eq!(replay.run_mode, EvalRunMode::FixedLatency(250));
}
