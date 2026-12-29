use crate::{args::*, branding, calibration::Profiles, output, pipeline::*};
use anyhow::{Context, Result, bail, ensure};
use std::{
    path::Path,
    sync::{Arc, Mutex},
};
use turn_adapters::Estimate;
use turn_eval::{
    Fixture,
    checkpoints::{CheckpointExport, JsonlCheckpointWriter, MemberRecorder},
    runner::{self, EvalRunMode, Matrix, Pipeline, ReplayConfig},
};
use turn_runtime::FixedSilenceWorkflow;
struct EnsembleTrace;

impl turn_ports::TraceSink for EnsembleTrace {
    fn record_event(&self, stream_ms: u64, wall_ms: u64, event: &turn_domain::DomainEvent) {
        tracing::trace!(stream_ms, wall_ms, ?event);
    }

    fn record_effect(&self, stream_ms: u64, wall_ms: u64, effect: &turn_domain::Effect) {
        tracing::trace!(stream_ms, wall_ms, ?effect);
    }

    fn record_prediction(&self, stream_ms: u64, prediction: &turn_domain::PredictionRecord) {
        tracing::trace!(stream_ms, ?prediction);
    }
}

/// Validate the replay flags into the evaluation harness configuration.
pub fn replay_config(args: &Eval) -> Result<ReplayConfig> {
    let run_mode = match (args.replay_mode, args.replay_latency_ms) {
        (ReplayMode::FixedLatency, Some(ms)) => EvalRunMode::FixedLatency(ms),
        (ReplayMode::FixedLatency, None) => {
            bail!("--replay-mode fixed-latency requires --replay-latency-ms")
        }
        (_, Some(_)) => bail!("--replay-latency-ms requires --replay-mode fixed-latency"),
        (ReplayMode::Instant, None) => EvalRunMode::Instant,
        (ReplayMode::RecordedLatency, None) => EvalRunMode::RecordedLatency,
    };
    Ok(ReplayConfig {
        run_mode,
        prepare_window_ms: args.prepare_window_ms,
        eager_stt_on_speech_stop: args.eager_stt,
    })
}

pub async fn run(args: Eval) -> Result<()> {
    let replay = replay_config(&args)?;
    let inference = args.workflows.iter().any(|&w| w != Workflow::W0);
    let configured = match &args.policy_config {
        Some(path) => {
            ensure!(inference, "--policy-config requires an inference workflow");
            Some(PolicySpec::load(path)?)
        }
        None => None,
    };
    let hybrid_flags = args.models.hybrid_flags();
    ensure!(
        hybrid_flags.is_empty() || args.workflows.contains(&Workflow::W5Hybrid),
        "{} requires --workflows w5-hybrid",
        hybrid_flags.join(", ")
    );
    let plan = HybridPlan::from_args(&args.models)?;
    let mut fixtures = Vec::new();
    for root in &args.fixtures {
        let clips =
            Fixture::discover(root).with_context(|| format!("loading {}", root.display()))?;
        ensure!(!clips.is_empty(), "no fixtures in {}", root.display());
        fixtures.extend(clips);
    }
    for &w in &args.workflows {
        ensure!(
            args.decision.iter().any(|&d| compatible(w, d)),
            "no compatible --decision for {}",
            label(w)
        );
        ensure!(
            w == Workflow::W0 || args.policy != Some(Policy::Fixed),
            "--policy fixed bypasses inference and requires w0"
        );
    }
    for &d in &args.decision {
        ensure!(
            args.workflows
                .iter()
                .any(|&w| w != Workflow::W0 && compatible(w, d))
                || d == Decision::Fixed,
            "no compatible inference workflow for {}",
            label(d)
        );
    }
    let dir = match &args.cache_dir {
        Some(dir) => dir.clone(),
        None => std::env::home_dir()
            .context("no home directory, specify --cache-dir")?
            .join(".cache")
            .join(branding::CONFIG_DIR_NAME),
    };
    let spec = SttSpec {
        kind: args.stt,
        model: args.stt_model.clone(),
        language: args.stt_language.clone(),
    };
    let stt = prompted(stt(spec, Some(dir))?, args.whisper_prompt.as_deref())?;
    let options = DecisionOptions {
        models: &args.models,
        prompt_version: args.prompt_version,
        question_mode: args.question_mode,
        sdd_transport: args.sdd_transport,
        audio_tail_ms: args.audio_tail_ms,
    };
    let totals = args
        .dry_run
        .then(|| Arc::new(Mutex::new(Estimate::default())));
    let profiles = Profiles::load(args.calibration.as_deref())?;
    let model = |d| decision(&options, d, &profiles, totals.as_ref());
    let eot = |dir: &Path| local_eot(dir, &profiles);
    let mut dump = match &args.dump_checkpoints {
        Some(path) => Some(JsonlCheckpointWriter::create(path)?),
        None => None,
    };
    let recorder = dump.as_ref().map(|_| Arc::new(MemberRecorder::default()));
    let mut reports = Vec::new();
    for &w in &args.workflows {
        let policy = match (&configured, w) {
            (_, Workflow::W0) => PolicySpec::Fixed,
            (Some(p), _) => p.clone(),
            (None, _) => PolicySpec::preset(args.policy.unwrap_or(Policy::Hazard)),
        };
        let mut choices: Vec<_> = args
            .decision
            .iter()
            .copied()
            .filter(|&d| compatible(w, d))
            .collect();
        let mut shadows = Vec::new();
        // (name, strategy, members recorded for the checkpoint dump)
        let mut strategies = Vec::new();
        if w == Workflow::W4Dual {
            let dual = dual(stt.clone(), model, Arc::new(EnsembleTrace))?;
            strategies.push((
                format!("{}+{}", label(Decision::SddAudio), label(Decision::SddText)),
                dual,
                None,
            ));
            choices.clear();
        } else if w == Workflow::W0 {
            choices = vec![Decision::Fixed];
        } else if w == Workflow::Shadow {
            if choices.len() == 1 {
                choices.insert(0, Decision::Fixed);
            }
            for d in choices.drain(1..) {
                shadows.push(workflow(stt.clone(), model(d)?));
            }
        }
        for d in choices {
            if w == Workflow::W5Hybrid {
                let (name, strategy) = hybrid(
                    stt.clone(),
                    model,
                    eot,
                    d,
                    &plan,
                    Arc::new(EnsembleTrace),
                    recorder.as_ref(),
                )?;
                strategies.push((name, strategy, recorder.clone()));
                continue;
            }
            let strategy: Strategy = match w {
                Workflow::W0 => Arc::new(FixedSilenceWorkflow {
                    stt: Some(stt.clone()),
                }),
                Workflow::W3 => cascade(
                    args.cascade_mode,
                    model(args.models.cascade_tier1.decision())?,
                    model(d)?,
                    stt.clone(),
                ),
                _ => workflow(stt.clone(), model(d)?),
            };
            strategies.push((label(d), strategy, None));
        }
        for (name, strategy, members) in strategies {
            let matrix = Matrix {
                workflows: vec![label(w)],
                models: vec![name],
                policies: vec![policy.label()],
                thresholds: vec![],
            };
            tracing::debug!(?matrix, "running evaluation");
            let export = dump.as_mut().map(|sink| CheckpointExport { sink, members });
            reports.extend(
                runner::run_matrix_with_config(
                    &matrix,
                    &fixtures,
                    |_| {
                        Ok(Pipeline {
                            workflow: strategy.clone(),
                            shadows: shadows.clone(),
                            policy: policy.build(),
                            vad: vad(args.vad)?,
                        })
                    },
                    export,
                    replay,
                )
                .await?,
            );
        }
    }
    output::results(&args, &reports, totals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use turn_adapters::{FakeStt, SddDecisionAdapter};
    use turn_ports::EvidenceRequirement::*;

    fn eval_args(flags: &str) -> Eval {
        use clap::Parser;
        let cli = Cli::try_parse_from(
            [branding::APP_NAME, "eval", "--fixtures", "a"]
                .into_iter()
                .chain(flags.split_whitespace()),
        )
        .unwrap();
        let Command::Eval(args) = cli.command else {
            unreachable!()
        };
        args
    }

    #[test]
    fn replay_flags_map_onto_the_harness_config() {
        assert_eq!(
            replay_config(&eval_args("")).unwrap(),
            ReplayConfig::default()
        );
        assert_eq!(
            replay_config(&eval_args(
                "--replay-mode recorded-latency --prepare-window-ms 300 --eager-stt"
            ))
            .unwrap(),
            ReplayConfig {
                run_mode: EvalRunMode::RecordedLatency,
                prepare_window_ms: 300,
                eager_stt_on_speech_stop: true,
            }
        );
        assert_eq!(
            replay_config(&eval_args(
                "--replay-mode fixed-latency --replay-latency-ms 250"
            ))
            .unwrap()
            .run_mode,
            EvalRunMode::FixedLatency(250)
        );
        for flags in [
            "--replay-latency-ms 250",
            "--replay-mode recorded-latency --replay-latency-ms 1",
        ] {
            let error = replay_config(&eval_args(flags)).unwrap_err().to_string();
            assert!(
                error.contains("requires --replay-mode fixed-latency"),
                "{error}"
            );
        }
    }

    /// Records the options of every transcription request.
    #[derive(Default)]
    struct Recorder(Mutex<Vec<turn_ports::SttOptions>>);
    #[async_trait::async_trait]
    impl turn_ports::BatchSttPort for Recorder {
        fn model_id(&self) -> &str {
            "recorder"
        }
        async fn transcribe(
            &self,
            span: &turn_domain::AudioSpan,
            _: &dyn turn_ports::AudioStore,
            opts: &turn_ports::SttOptions,
            _: &tokio_util::sync::CancellationToken,
        ) -> Result<turn_domain::TranscriptRevision, turn_ports::PortError> {
            self.0.lock().unwrap().push(opts.clone());
            Ok(turn_domain::TranscriptRevision {
                revision: 1,
                covered_audio: span.clone(),
                text: "ok".into(),
                stable_prefix_len: 0,
                is_final: true,
                diagnostics: Default::default(),
            })
        }
    }

    #[tokio::test]
    async fn whisper_prompt_reaches_the_stt_backend() {
        use turn_domain::*;
        let recorder = Arc::new(Recorder::default());
        let span = AudioSpan::new(
            StreamId("s".into()),
            StreamEpoch(0),
            SampleIndex(0),
            SampleIndex(160),
        )
        .unwrap();
        let store = turn_runtime::RingBufferAudioStore::default();
        let cancel = tokio_util::sync::CancellationToken::new();
        let default = turn_ports::SttOptions::default();
        let plain = prompted(recorder.clone(), None).unwrap();
        plain
            .transcribe(&span, &store, &default, &cancel)
            .await
            .unwrap();
        let hinted = prompted(recorder.clone(), Some("hotel booking")).unwrap();
        assert_eq!(hinted.model_id(), "recorder");
        hinted
            .transcribe(&span, &store, &default, &cancel)
            .await
            .unwrap();
        let seen = recorder.0.lock().unwrap();
        assert_eq!(seen[0].prompt_hint, None);
        assert_eq!(seen[1].prompt_hint.as_deref(), Some("hotel booking"));
        assert!(prompted(recorder.clone(), Some("  ")).is_err());
    }

    #[test]
    fn multimodal_fusion_keeps_w4_id() {
        let strategy = crate::pipeline::workflow(
            Arc::new(FakeStt),
            Arc::new(SddDecisionAdapter::new(Multimodal)),
        );
        assert_eq!(strategy.workflow_id(), "W4");
    }

    #[test]
    fn hybrid_builds_three_members_with_multimodal_evidence() {
        for selected in [
            Decision::GeminiDirectText,
            Decision::GeminiDirectMultimodal,
            Decision::SddText,
            Decision::SddMultimodal,
        ] {
            let members = std::cell::RefCell::new(Vec::new());
            let build = |d| -> Result<Model> {
                members.borrow_mut().push(label(d));
                let evidence = match d {
                    Decision::LivekitOnnx | Decision::GeminiDirectText | Decision::SddText => {
                        TextOnly
                    }
                    Decision::SmartTurn => AudioOnly,
                    Decision::GeminiDirectMultimodal | Decision::SddMultimodal => Multimodal,
                    _ => panic!("unexpected hybrid member"),
                };
                Ok(Arc::new(SddDecisionAdapter::new(evidence)))
            };
            let plan = HybridPlan {
                text: HybridText::Livekit,
                bundles: vec![],
                weights: [1.; 3],
                combiner: None,
            };
            let (_, strategy) = hybrid(
                Arc::new(FakeStt),
                build,
                |_| panic!("unexpected EOT bundle"),
                selected,
                &plan,
                Arc::new(EnsembleTrace),
                None,
            )
            .unwrap();
            let mut actual = members.into_inner();
            actual.sort();
            let mut expected = [
                label(Decision::LivekitOnnx),
                label(Decision::SmartTurn),
                label(selected),
            ];
            expected.sort();
            assert_eq!(actual, expected);
            assert_eq!(strategy.workflow_id(), "W5-hybrid");
        }
    }

    fn evidence(d: Decision) -> turn_ports::EvidenceRequirement {
        match d {
            Decision::LivekitOnnx
            | Decision::LocalEotOnnx
            | Decision::GeminiDirectText
            | Decision::SddText => TextOnly,
            Decision::SmartTurn => AudioOnly,
            _ => Multimodal,
        }
    }

    fn loaded(plan: &HybridPlan, selected: Decision) -> Result<(Vec<String>, String)> {
        let members = std::cell::RefCell::new(Vec::new());
        let build = |d| -> Result<Model> {
            members.borrow_mut().push(label(d));
            Ok(Arc::new(SddDecisionAdapter::new(evidence(d))))
        };
        // Bundles log their path so tests can check what loads and in which order.
        let eot = |dir: &Path| -> Result<Model> {
            members.borrow_mut().push(dir.display().to_string());
            Ok(Arc::new(SddDecisionAdapter::new(TextOnly)))
        };
        let (name, strategy) = hybrid(
            Arc::new(FakeStt),
            build,
            eot,
            selected,
            plan,
            Arc::new(EnsembleTrace),
            None,
        )?;
        assert_eq!(strategy.workflow_id(), "W5-hybrid");
        Ok((members.into_inner(), name))
    }

    #[test]
    fn zero_weight_experts_are_never_constructed() {
        let plan = |text, weights| HybridPlan {
            text,
            bundles: vec!["x/a".into()],
            weights,
            combiner: None,
        };
        let (members, name) =
            loaded(&plan(HybridText::LocalEot, [1., 0., 2.]), Decision::SddText).unwrap();
        // The cloud decider builds first so remote configuration errors surface first.
        assert_eq!(members, ["sdd-text", "x/a"]);
        assert_eq!(name, "local-eot-onnx+sdd-text");
        let (members, name) = loaded(
            &plan(HybridText::LocalEot, [1., 1., 0.]),
            Decision::LocalEotOnnx,
        )
        .unwrap();
        assert_eq!(members, ["x/a", "smart-turn"]);
        assert_eq!(name, "local-eot-onnx+smart-turn");
        let (members, _) = loaded(
            &plan(HybridText::Livekit, [1., 1., 1.]),
            Decision::LocalEotOnnx,
        )
        .unwrap();
        assert_eq!(members, ["local-eot-onnx", "livekit-onnx", "smart-turn"]);
        let error = loaded(
            &plan(HybridText::LocalEot, [1., 1., 1.]),
            Decision::LocalEotOnnx,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("already the W5 text expert"), "{error}");
        assert!(loaded(&plan(HybridText::LocalEot, [0.; 3]), Decision::SddText).is_err());
    }

    #[test]
    fn combiner_requires_one_weight_per_active_expert() {
        let config: turn_adapters::CombinerConfig = serde_json::from_str(
            r#"{"member_weights":[1,1],"bias":0,"w_log_silence_ms":0,"w_log_speech_ms":0,"w_pause_count":0,"w_no_speech_prob":0,"w_avg_logprob":0,"audio_ignore_veto":null}"#,
        )
        .unwrap();
        let plan = |weights| HybridPlan {
            text: HybridText::LocalEot,
            bundles: vec!["x/a".into()],
            weights,
            combiner: Some(config.clone()),
        };
        let (members, name) = loaded(&plan([1., 0., 1.]), Decision::SddText).unwrap();
        assert_eq!(members.len(), 2);
        assert_eq!(name, "meta-combiner(local-eot-onnx+sdd-text)");
        let error = loaded(&plan([1., 1., 1.]), Decision::SddText)
            .unwrap_err()
            .to_string();
        assert!(error.contains("2 member weights but W5 has 3"), "{error}");
    }

    #[test]
    fn hybrid_expands_the_text_slot_per_bundle() {
        let plan = |bundles: &[&str], weights, combiner| HybridPlan {
            text: HybridText::LocalEot,
            bundles: bundles.iter().map(Into::into).collect(),
            weights,
            combiner,
        };
        let config = |count: usize| {
            let config: turn_adapters::CombinerConfig = serde_json::from_value(serde_json::json!({
                "member_weights": vec![1.; count], "bias": 0, "w_log_silence_ms": 0,
                "w_log_speech_ms": 0, "w_pause_count": 0, "w_no_speech_prob": 0,
                "w_avg_logprob": 0, "audio_ignore_veto": null
            }))
            .unwrap();
            Some(config)
        };
        let two = ["x/b", "y/a"];
        let all = "local-eot-onnx:b+local-eot-onnx:a+smart-turn+sdd-text";
        let (members, name) = loaded(&plan(&two, [1.; 3], None), Decision::SddText).unwrap();
        assert_eq!(members, ["sdd-text", "x/b", "y/a", "smart-turn"]);
        assert_eq!(name, all);
        let (members, name) = loaded(&plan(&two, [1.; 3], config(4)), Decision::SddText).unwrap();
        assert_eq!(members, ["sdd-text", "x/b", "y/a", "smart-turn"]);
        assert_eq!(name, format!("meta-combiner({all})"));
        let (members, name) =
            loaded(&plan(&two, [1., 0., 0.], config(2)), Decision::LocalEotOnnx).unwrap();
        assert_eq!(members, two);
        assert_eq!(name, "meta-combiner(local-eot-onnx:b+local-eot-onnx:a)");
        for count in [3, 5] {
            let error = loaded(&plan(&two, [1.; 3], config(count)), Decision::SddText)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(&format!("{count} member weights but W5 has 4"))
                    && error.contains("local-eot-onnx:b, local-eot-onnx:a, smart-turn, sdd-text"),
                "{error}"
            );
        }
        // Without bundles an active text slot fails, and a disabled one is irrelevant.
        for combiner in [None, config(3)] {
            let error = loaded(&plan(&[], [1.; 3], combiner), Decision::SddText)
                .unwrap_err()
                .to_string();
            assert!(error.contains("needs --eot-bundle"), "{error}");
        }
        for bundles in [&[][..], &two] {
            let (members, name) =
                loaded(&plan(bundles, [0., 0., 1.], None), Decision::SddText).unwrap();
            assert_eq!(members, ["sdd-text"]);
            assert_eq!(name, "sdd-text");
        }
    }
}
