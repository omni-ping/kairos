use Action::*;
use serde_json::json;
use std::sync::Arc;
use turn_eval::{calibration::*, fetcher::*, metrics::*, mixer::*, runner::*, *};

#[test]
fn rows() {
    let audio = json!([{"src":"https://example.org/a"}]);
    let mut r = json!({"audio":audio,"id":"a","language":"eng","endpoint_bool":false,"midfiller":true,"endfiller":false});
    for flag in [json!(true), json!(null), json!("false"), json!(0)] {
        r["synthetic"] = flag;
        assert!(parse_row(Pack::SmartTurn, 1, &r).unwrap().is_none());
    }
    r["synthetic"] = json!(false);
    let c = parse_row(Pack::SmartTurn, 1, &r)
        .unwrap()
        .unwrap()
        .manifest(2000)
        .unwrap();
    assert_eq!(c.checkpoints[0].expected_action, Wait);
    assert_eq!(c.metadata["midfiller"], true);
    r["language"] = json!("fra");
    assert!(parse_row(Pack::SmartTurn, 1, &r).unwrap().is_none());
    let l = json!({"audio":audio,"id":"a","silence_spans":[{"label":"hold","start":0.2,"end":0.4},{"label":"eot","start":1,"end":2}],"messages":[{"role":"assistant","content":"ok?"}],"words":[{"word":"Yes."}]});
    let c = parse_row(Pack::LiveKit, 0, &l)
        .unwrap()
        .unwrap()
        .manifest(2000)
        .unwrap();
    assert_eq!(c.checkpoints[0].pause_start_ms, 200);
    assert_eq!(c.checkpoints[1].acceptable_window_ms, Some([1000, 2000]));
    assert_eq!(c.words, l["words"]);
    assert_eq!(c.conversation_history[0].text, "ok?");
    let d = json!({"audio":audio,"transcript_annotated":"um ok","transcript_c":"ok"});
    let c = parse_row(Pack::Disfluency, 0, &d)
        .unwrap()
        .unwrap()
        .manifest(2000)
        .unwrap();
    assert_eq!(c.reference_transcript, "um ok");
    assert_eq!(c.metadata["transcript_c"], "ok");
    assert_eq!(esc().checkpoints[0].expected_action, Ignore);
}
fn esc() -> Case {
    parse_esc("filename,fold,target,category,esc10,src_file,take\na.wav,1,2,coughing,False,1,A\nb.wav,2,3,dog,False,1,A").unwrap().remove(0).manifest(500).unwrap()
}
fn fixture(root: &std::path::Path, id: &str, action: Action, offset: usize) -> Fixture {
    let real = Fixture::load(std::path::Path::new("tests/data/yes")).unwrap();
    let mut c = real.case;
    c.id = id.into();
    c.checkpoints = vec![Checkpoint::new(
        "p",
        if action == Ignore { 0 } else { 200 },
        500,
        action,
    )];
    let dir = root.join(id);
    std::fs::create_dir(&dir).unwrap();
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
    let samples = hound::WavReader::open(real.audio)
        .unwrap()
        .into_samples::<i16>()
        .skip(offset)
        .take(3200);
    for sample in samples {
        wav.write_sample(sample.unwrap()).unwrap();
    }
    for _ in 3200..8000 {
        wav.write_sample(0i16).unwrap();
    }
    wav.finalize().unwrap();
    std::fs::write(dir.join("case.json"), serde_json::to_vec(&c).unwrap()).unwrap();
    Fixture::load(&dir).unwrap()
}
#[test]
fn real_mix() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let clips = [
        fixture(root, "a", Respond, 16),
        fixture(root, "b", Ignore, 8),
    ];
    let mut recipe:MixRecipe=serde_json::from_value(json!({"output_id":"ab","category":"noise","primary_case_id":"a","overlays":[{"source_case_id":"b","role":"BackgroundNoise","snr_db":10,"start_offset_ms":0,"loop_to_primary":true}]})).unwrap();
    let plan = plan(&clips, &recipe).unwrap();
    assert!(plan.graph.contains("amix"));
    let out = mix(root, &clips, &recipe).unwrap();
    assert_eq!(out.case.duration_ms, 500);
    let s = hound::WavReader::open(out.audio)
        .unwrap()
        .into_samples::<i16>()
        .map(|x| f64::from(x.unwrap()))
        .collect::<Vec<_>>();
    let primary = hound::WavReader::open(&clips[0].audio)
        .unwrap()
        .into_samples::<i16>()
        .map(|x| f64::from(x.unwrap()))
        .collect::<Vec<_>>();
    let power = primary.iter().map(|x| x * x).sum::<f64>();
    let noise = s
        .iter()
        .zip(primary)
        .map(|(y, x)| (y - x).powi(2))
        .sum::<f64>();
    assert!((10. * (power / noise).log10() - 10.).abs() < 0.01);
    assert!(mix(root, &clips, &recipe).is_err());
    recipe.output_id = "join".into();
    recipe.primary_case_id = None;
    recipe.overlays.clear();
    recipe.stitched_sequence = Some(vec![
        StitchedSegment {
            source_case_id: "b".into(),
            gap_after_ms: 100,
        },
        StitchedSegment {
            source_case_id: "a".into(),
            gap_after_ms: 0,
        },
    ]);
    let out = mix(root, &clips, &recipe).unwrap();
    assert_eq!(out.case.duration_ms, 1100);
    assert_eq!(
        out.case.checkpoints[1].acceptable_window_ms,
        Some([800, 1100])
    );
}
#[test]
fn diagnostics() {
    let c = calibrate(&[(Respond, [0.8, 0.1, 0.1]), (Wait, [0.8, 0.1, 0.1])]).unwrap();
    assert!((c.ece - 0.3).abs() < 1e-8);
    assert!((c.brier - 0.76).abs() < 1e-8);
    assert!((c.log_loss + 0.08f64.ln() / 2.).abs() < 1e-8);
    let mut c = esc();
    c.checkpoints = vec![
        Checkpoint::new("x", 0, 100, Wait),
        Checkpoint::new("y", 150, 300, Respond),
        Checkpoint::new("z", 350, 500, Respond),
    ];
    let m = score(&[(&c, &[100, 200, 490]), (&esc(), &[400])]);
    assert_eq!(
        (
            m.premature_interruption_rate,
            m.false_trigger_rate,
            m.missed_turn_rate
        ),
        (1., 1., 0.)
    );
    assert_eq!(m.false_triggers_per_hour, 7200.);
    assert_eq!(m.dead_air_latency_ms.unwrap().p90, 140);
}
#[tokio::test]
async fn matrix() {
    let dir = tempfile::tempdir().unwrap();
    let mut cases = [
        fixture(dir.path(), "x", Wait, 16),
        fixture(dir.path(), "y", Respond, 8),
        fixture(dir.path(), "z", Ignore, 16),
    ];
    cases[2].case.category = "ambient".into();
    cases[0].case.source.dataset = "other".into();
    let matrix:Matrix=toml::from_str("workflows=['w0-fixed-silence']\nmodels=['fixed','other']\npolicies=['fast','slow']\nthresholds=[0.5,0.9]").unwrap();
    let logs = run(&matrix, &cases, |cell| {
        Ok(Pipeline {
            shadows: vec![],
            policy: Box::new(turn_domain::FixedSilencePolicy {
                commit_silence_ms: if cell.policy == "fast" { 200 } else { 600 },
            }),
            workflow: Arc::new(turn_runtime::FixedSilenceWorkflow { stt: None }),
            vad: Box::new(turn_adapters::EnergyVad::default()),
        })
    })
    .await
    .unwrap();
    assert_eq!(logs.len(), 4);
    let source = &logs[0].by_source["livekit/eot-bench-data"];
    assert_eq!(
        (
            source.passed,
            source.total,
            source.pir,
            source.ftr,
            source.mir
        ),
        (1, 2, 0., 1., 0.)
    );
    let category = &logs[0].by_category["short_answer"];
    assert_eq!(
        (category.passed, category.total, category.pir, category.ftr),
        (1, 2, 1., 0.)
    );
    assert_eq!(logs[1].by_category["short_answer"].mir, 1.);
    let mut old = serde_json::to_value(&logs[0]).unwrap();
    for field in ["by_source", "by_category"] {
        old.as_object_mut().unwrap().remove(field);
    }
    assert!(
        serde_json::from_value::<Report>(old)
            .unwrap()
            .by_source
            .is_empty()
    );
    let m = &logs[0].metrics;
    assert_eq!(
        (
            m.premature_interruption_rate,
            m.false_trigger_rate,
            m.missed_turn_rate
        ),
        (1., 1., 0.)
    );
    assert_eq!(m.dead_air_latency_ms.unwrap().p50, 200);
    assert_eq!(logs[1].metrics.missed_turn_rate, 1.);
    assert!(
        write_report(dir.path(), &logs)
            .unwrap()
            .contains("short_answer")
    );
}

struct Cassette(bool);
#[async_trait::async_trait]
impl turn_ports::WorkflowStrategy for Cassette {
    fn workflow_id(&self) -> &str {
        "cassette"
    }
    async fn execute_evaluation(
        &self,
        input: &turn_ports::DecisionInput,
        store: &dyn turn_ports::AudioStore,
        _: &tokio_util::sync::CancellationToken,
    ) -> turn_ports::EvaluationOutput {
        use turn_domain::*;
        let s = input.evidence.audio_span.as_ref().unwrap();
        assert!(s.end().to_stream_ms() <= input.stream_ms);
        assert!(!store.read_pcm_i16(s).unwrap().is_empty());
        let future = AudioSpan::new(
            s.stream_id.clone(),
            s.epoch,
            s.start(),
            SampleIndex(input.stream_ms * 16 + 1),
        )
        .unwrap();
        assert!(
            matches!(store.read_pcm_i16(&future),Err(turn_ports::PortError::InvalidInput(e)) if e=="future audio")
        );
        assert!(store.retain(&future).is_err());
        let prediction = |shadow| PredictionRecord {
            model_id: if shadow { "shadow" } else { "primary" }.into(),
            model_version: "1".into(),
            question_version: "v1".into(),
            modality: EvidenceModality::AudioOnly,
            schema: input.schema,
            distribution: DecisionDistribution::TurnAction(if shadow {
                TurnActionDistribution::new(1., 0., 0.).unwrap()
            } else {
                TurnActionDistribution::new(0.8, 0.1, 0.1).unwrap()
            }),
            latency_ms: 0,
            is_shadow: shadow,
            snapshot_id: input.token.snapshot_id,
        };
        turn_ports::EvaluationOutput {
            transcript: None,
            predictions: vec![turn_domain::PredictionRecord {
                is_shadow: false,
                ..prediction(self.0)
            }],
            failures: vec![],
        }
    }
}
#[tokio::test]
async fn cached_and_causal() {
    let cases = Fixture::discover(std::path::Path::new("tests/data")).unwrap();
    let m: Matrix = toml::from_str(
        "workflows=['shadow']\nmodels=['cassette']\npolicies=['ladder']\nthresholds=[0.5,0.95]",
    )
    .unwrap();
    let reports = run(&m, &cases, |_| {
        Ok(Pipeline {
            shadows: vec![Arc::new(Cassette(true))],
            workflow: Arc::new(Cassette(false)),
            policy: Box::new(turn_domain::HazardLadderPolicy {
                respond_thresholds: vec![0.7],
                ..Default::default()
            }),
            vad: Box::new(turn_adapters::EnergyVad::default()),
        })
    })
    .await
    .unwrap();
    let r = &reports[0];
    assert_eq!(r.metrics.missed_turn_rate, 0., "{:?}", r.cases[0].log);
    assert_eq!(r.calibration.len(), 2);
    let fits = fit_from_reports(&reports).unwrap();
    assert_eq!(fits.len(), 2);
    for (key, fit) in fits {
        assert_eq!(fit.before.log_loss, r.calibration[&key].log_loss);
    }
    assert_eq!(
        r.cases[0]
            .log
            .predictions
            .iter()
            .filter(|(_, _, p)| p.is_shadow)
            .count(),
        1
    );
    assert!((r.calibration["primary@1:AudioOnly"].ece - 0.2).abs() < 1e-8);
    assert!(r.sweep[0].frontier);
    assert!(!r.sweep[1].frontier);
    assert_eq!(r.sweep[1].metrics.missed_turn_rate, 1.);
    let cached: Vec<CaseReport> =
        serde_json::from_slice(&serde_json::to_vec(&r.cases).unwrap()).unwrap();
    assert_eq!(
        sweep(&cached, &[0.85]).unwrap()[0].metrics.missed_turn_rate,
        1.
    );
}

#[test]
fn eof_and_bad_manifests() {
    let mut c = esc();
    // Runtime drains already scheduled deadlines after the last sample.
    assert_eq!(score(&[(&c, &[501, 510])]).false_commits, 2);
    c.source.synthetic = true;
    assert!(c.validate().is_err());
    c.source.synthetic = false;
    c.audio_file = "../audio.wav".into();
    assert!(c.validate().is_err());
    c.audio_file = "audio.wav".into();
    c.checkpoints[0].pause_end_ms = 501;
    assert!(c.validate().is_err());
}
#[test]
fn offline_fetch() {
    struct Rows;
    impl Download for Rows {
        fn get(&self, url: &str) -> anyhow::Result<Vec<u8>> {
            if url.starts_with("https://datasets-server.huggingface.co/rows?") {
                let row = json!({"language":"eng","synthetic":false,"id":"voice","audio":[{"src":"https://example.org/real"}],"endpoint_bool":true});
                let mut bad = row.clone();
                bad["synthetic"] = json!(true);
                bad["audio"][0]["src"] = json!("https://example.org/bad");
                return Ok(serde_json::to_vec(
                    &json!({"num_rows_total":2,"rows":[{"row":bad},{"row":row}]}),
                )?);
            }
            assert_eq!(url, "https://example.org/real");
            Ok(include_bytes!("data/yes/audio.wav").to_vec())
        }
    }
    let root = tempfile::tempdir().unwrap();
    let clips = fetch(&Rows, root.path(), Pack::SmartTurn, 1).unwrap();
    assert_eq!(
        clips[0].case.checkpoints[0].acceptable_window_ms,
        Some([120, 2000])
    );
}

struct CommitStt;
#[async_trait::async_trait]
impl turn_ports::BatchSttPort for CommitStt {
    fn model_id(&self) -> &str {
        "commit"
    }
    async fn transcribe(
        &self,
        s: &turn_domain::AudioSpan,
        _: &dyn turn_ports::AudioStore,
        _: &turn_ports::SttOptions,
        _: &tokio_util::sync::CancellationToken,
    ) -> Result<turn_domain::TranscriptRevision, turn_ports::PortError> {
        Ok(turn_domain::TranscriptRevision {
            revision: 1,
            covered_audio: s.clone(),
            text: "Yes.".into(),
            stable_prefix_len: 4,
            is_final: true,
            diagnostics: turn_domain::SttDiagnostics {
                no_speech_prob: Some(0.1),
                ..Default::default()
            },
        })
    }
}
#[tokio::test]
async fn commit_diagnostics() {
    let f = Fixture::load(std::path::Path::new("tests/data/yes")).unwrap();
    let log = replay(
        &f,
        Pipeline {
            shadows: vec![],
            workflow: Arc::new(turn_runtime::FixedSilenceWorkflow {
                stt: Some(Arc::new(CommitStt)),
            }),
            policy: Box::new(turn_domain::FixedSilencePolicy {
                commit_silence_ms: 200,
            }),
            vad: Box::new(turn_adapters::EnergyVad::default()),
        },
    )
    .await
    .unwrap();
    assert_eq!(
        log.transcripts,
        vec![(log.commits[0], "Yes.".to_string(), Some(0.1))]
    );
}

#[test]
fn burst_and_bystander() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let clips = [fixture(root, "a", Wait, 0), fixture(root, "b", Ignore, 8)];
    let mut recipe:MixRecipe=serde_json::from_value(json!({"output_id":"burst","category":"cough","primary_case_id":"a","overlays":[{"source_case_id":"b","role":"MidPauseDistractor","snr_db":5,"start_offset_ms":350,"loop_to_primary":false}]})).unwrap();
    let out = mix(root, &clips, &recipe).unwrap();
    let pcm = hound::WavReader::open(out.audio)
        .unwrap()
        .into_samples::<i16>()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert!(pcm[3200..5600].iter().all(|&x| x == 0));
    assert!(pcm[5600..].iter().any(|&x| x != 0));
    recipe.overlays[0].start_offset_ms = 100;
    assert!(plan(&clips, &recipe).is_err());
    recipe.overlays[0].role = OverlayRole::CompetingChat;
    recipe.overlays[0].bandpass_hz = Some((300, 3400));
    recipe.overlays[0].snr_db = -12.;
    recipe.output_id = "ambient".into();
    recipe.primary_case_id = None;
    let graph = plan(&clips, &recipe).unwrap().graph;
    assert!(graph.contains("highpass=f=300,lowpass=f=3400"));
    let out = mix(root, &clips, &recipe).unwrap();
    assert_eq!(out.case.duration_ms, 600);
    assert_eq!(out.case.checkpoints[0].expected_action, Ignore);
}

#[test]
fn temperature_fit() {
    let rows = [Respond, Respond, Wait, Ignore].map(|a| (a, [0.8, 0.1, 0.1]));
    let fit = fit_temperature(&rows).unwrap();
    assert!((fit.temperature - 3.).abs() < 1e-5);
    assert_eq!(fit.temperature, fit_temperature(&rows).unwrap().temperature);
    assert_eq!(fit.class_bias, [0.; 3]);
    assert!(fit.after.log_loss < fit.before.log_loss);
    assert_eq!(fit_temperature(&rows[2..]).unwrap().temperature, 5.);
    assert!(fit_temperature(&[]).is_err());
    assert!(fit_temperature(&[(Wait, [0.; 3])]).is_err());
}

struct HistoryProbe;
#[async_trait::async_trait]
impl turn_ports::WorkflowStrategy for HistoryProbe {
    fn workflow_id(&self) -> &str {
        "history-probe"
    }
    async fn execute_evaluation(
        &self,
        input: &turn_ports::DecisionInput,
        store: &dyn turn_ports::AudioStore,
        c: &tokio_util::sync::CancellationToken,
    ) -> turn_ports::EvaluationOutput {
        let question = input
            .history
            .iter()
            .find(|m| m.role == turn_domain::ConversationRole::Assistant);
        assert_eq!(
            question.map(|m| m.stream_ms),
            (input.stream_ms >= 1000).then_some(1000)
        );
        Cassette(false).execute_evaluation(input, store, c).await
    }
}

#[tokio::test]
async fn stress_mixes() {
    let dir = tempfile::tempdir().unwrap();
    // Exercise recipe selection and rendering with excerpts of the bundled recording.
    let mut clips = Vec::new();
    for cat in [
        "multi_hold",
        "short_answer",
        "disfluency",
        "keyboard_typing",
        "clapping",
        "coughing",
        "breathing",
    ] {
        let mut f = fixture(dir.path(), cat, Respond, 8);
        f.case.category = cat.into();
        if cat == "multi_hold" {
            f.case
                .checkpoints
                .insert(0, Checkpoint::new("h1", 10, 40, Wait));
            f.case
                .checkpoints
                .insert(1, Checkpoint::new("h2", 50, 190, Wait));
        } else if !matches!(cat, "short_answer" | "disfluency") {
            f.case.source.dataset = "karolpiczak/ESC-50".into();
            f.case.checkpoints = vec![Checkpoint::new("ambient", 0, 500, Ignore)];
        }
        clips.push(f);
    }
    let base = standard(&clips).unwrap();
    let all = extended(&clips).unwrap();
    assert_eq!(
        serde_json::to_value(&all[..base.len()]).unwrap(),
        serde_json::to_value(&base).unwrap()
    );
    let [burst, noisy, context, ambient] = &all[base.len()..] else {
        panic!()
    };
    assert_eq!(burst.output_id, "bystander_interrupt_during_hold");
    assert_eq!(burst.overlays[0].source_case_id, "disfluency");
    assert_eq!(burst.overlays[0].role, OverlayRole::MidPauseDistractor);
    assert!(clips[0].case.checkpoints[1].contains(burst.overlays[0].start_offset_ms));
    assert_eq!(noisy.output_id, "low_snr_noisy_complete");
    assert_eq!(noisy.overlays[0].snr_db, 2.);
    assert_eq!(context.output_id, "multi_turn_with_context");
    assert_eq!(ambient.output_id, "whisper_hallucination_silence");
    for r in [burst, noisy, context, ambient] {
        let rendered = mix(dir.path(), &clips, r).unwrap();
        let c = &rendered.case;
        if r.output_id == context.output_id {
            let log = replay(
                &rendered,
                Pipeline {
                    shadows: vec![],
                    workflow: Arc::new(HistoryProbe),
                    policy: Box::new(turn_domain::HazardLadderPolicy {
                        respond_thresholds: vec![0.7],
                        ..Default::default()
                    }),
                    vad: Box::new(turn_adapters::EnergyVad::default()),
                },
            )
            .await
            .unwrap();
            assert!(log.predictions.iter().any(|(t, _, _)| *t < 1000));
            assert!(log.predictions.iter().any(|(t, _, _)| *t >= 1000));
            assert_eq!(c.checkpoints.last().unwrap().pause_start_ms, 1200);
            assert!(matches!(
                c.conversation_history.last().unwrap().role,
                Role::Assistant
            ));
        }
        if r.output_id == ambient.output_id {
            assert_eq!(c.duration_ms, 6000);
            assert_eq!(c.checkpoints[0].expected_action, Ignore);
            assert_eq!(c.checkpoints[0].pause_end_ms, 6000);
        }
    }
    clips.pop();
    assert!(extended(&clips).is_err());
}

#[tokio::test]
async fn checkpoint_export_is_causal_and_metric_neutral() {
    use turn_eval::checkpoints::*;
    let cases = Fixture::discover(std::path::Path::new("tests/data")).unwrap();
    let m: Matrix =
        toml::from_str("workflows=['cassette']\nmodels=['primary']\npolicies=['ladder']").unwrap();
    let build = |_: &Cell| {
        Ok(Pipeline {
            shadows: vec![Arc::new(Cassette(true))],
            workflow: Arc::new(Cassette(false)),
            policy: Box::new(turn_domain::HazardLadderPolicy {
                respond_thresholds: vec![0.7],
                ..Default::default()
            }),
            vad: Box::new(turn_adapters::EnergyVad::default()),
        })
    };
    let plain = run(&m, &cases, build).await.unwrap();
    let mut sink = JsonlCheckpointWriter::new(Vec::new());
    let exported = run_with_checkpoints(
        &m,
        &cases,
        build,
        Some(CheckpointExport {
            sink: &mut sink,
            members: None,
        }),
    )
    .await
    .unwrap();
    assert_eq!(
        serde_json::to_value(&plain).unwrap(),
        serde_json::to_value(&exported).unwrap()
    );
    let rows: Vec<CheckpointRow> = String::from_utf8(sink.into_inner())
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let mut legacy = serde_json::to_value(&rows[0]).unwrap();
    let levels = legacy
        .as_object_mut()
        .unwrap()
        .remove("audio_levels")
        .unwrap();
    for key in ["rms_dbfs", "peak_dbfs", "snr_db"] {
        assert!(levels[key].is_number());
    }
    let old: CheckpointRow = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(old.audio_levels, None);
    assert_eq!(serde_json::to_value(old).unwrap(), legacy);
    let primary: usize = exported[0]
        .cases
        .iter()
        .map(|c| {
            c.log
                .predictions
                .iter()
                .filter(|(_, _, p)| !p.is_shadow)
                .count()
        })
        .sum();
    assert_eq!(rows.len(), primary);
    for (case, row) in exported[0].cases.iter().flat_map(|c| {
        rows.iter()
            .filter(move |r| r.case_id == c.case.id)
            .map(move |r| (c, r))
    }) {
        assert_eq!(
            (row.workflow.as_str(), row.model.as_str()),
            ("cassette", "primary")
        );
        assert_eq!(row.source, case.case.source.dataset);
        assert_eq!(row.category, case.case.category);
        // Shadows never appear as members, and every row reflects the primary prediction.
        assert!(
            row.member_predictions
                .iter()
                .all(|p| p.model_id == "primary")
        );
        assert_eq!(row.member_predictions.len(), 1);
        assert_eq!(
            row.actual_action == Respond,
            case.log.commits.contains(&row.stream_ms)
        );
        assert_eq!(
            row.expected_action,
            case.case
                .checkpoints
                .iter()
                .find(|p| p.contains(row.stream_ms))
                .map(|p| p.expected_action)
        );
        assert!(row.timing.silence_ms > 0);
    }
    assert!(rows.iter().any(|r| r.actual_action == Respond));
    assert!(rows.iter().any(|r| r.expected_action.is_some()));
}
