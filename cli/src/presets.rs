use crate::{
    args::{HybridText, ListenPreset, Live, Stt},
    branding,
    pipeline::{HybridPlan, PolicySpec, SttSpec},
};
use anyhow::{Context, Result, anyhow, ensure};
use std::path::{Path, PathBuf};
use turn_adapters::{CombinerConfig, PreflightedAudioBundle, PreflightedEotBundle};
use turn_domain::ExpectedCostPolicy;

pub const DEFAULT_MODELS_DIR: &str = ".cache/models";
pub const SILERO_VAD_FILENAME: &str = "silero_vad.onnx";

/// Presets trade the accuracy of the turbo default for live latency.
const WARM_MLX_MODEL: &str = "mlx-community/whisper-small.en-mlx";
const LANGUAGE: &str = "en";
/// Suggested when the preset model cannot serve the requested language.
const MULTILINGUAL_MODEL: &str = "mlx-community/whisper-large-v3-turbo";

const SILERO_VAD_ENV_KEY: &str = "SILERO_VAD_MODEL_PATH";

#[derive(Debug, Clone)]
pub struct PresetSpec {
    pub eot_bundle_names: [String; 2],
    pub audio_bundle_name: String,
    pub combiner: CombinerConfig,
    pub policy: ExpectedCostPolicy,
    pub eager_stt: bool,
}

#[derive(Debug, Clone)]
pub struct ResolvedPreset {
    pub preset: ListenPreset,
    pub models_dir: PathBuf,
    pub eot_bundles: Vec<PathBuf>,
    pub eot_preflighted: Vec<PreflightedEotBundle>,
    pub audio_bundle: PathBuf,
    pub audio_preflighted: PreflightedAudioBundle,
    pub combiner: CombinerConfig,
    pub policy: ExpectedCostPolicy,
    pub eager_stt: bool,
}

impl ResolvedPreset {
    pub fn name(&self) -> &'static str {
        self.preset.as_str()
    }

    pub fn policy_spec(&self) -> PolicySpec {
        PolicySpec::Cost(self.policy.clone())
    }

    pub fn hybrid_plan(&self) -> HybridPlan {
        HybridPlan {
            text: HybridText::LocalEot,
            bundles: self.eot_bundles.clone(),
            weights: [1.0, 1.0, 0.0],
            combiner: Some(self.combiner.clone()),
        }
    }

    pub fn eot_preflighted(&self, dir: &Path) -> Option<&PreflightedEotBundle> {
        self.eot_bundles
            .iter()
            .zip(&self.eot_preflighted)
            .find_map(|(bundle, preflighted)| (bundle == dir).then_some(preflighted))
    }
}

fn base_policy(cost: [[f64; 3]; 3]) -> ExpectedCostPolicy {
    ExpectedCostPolicy {
        cost,
        base_wait: 1.5,
        slope: 4.2,
        step_wait_cost_slope: 3.0,
        max_silence_ms: 2200,
        rungs_ms: vec![150, 300, 500, 700, 1000, 1400, 1800],
        pause_history_scale: 0.85,
        pause_history_cap_ms: 1000,
        pause_history_min_pauses: 1,
        pause_history_override_respond: 0.92,
        uncertain_ignore_max: 0.45,
        uncertain_ignore_min_respond: 0.20,
        prepare_window_min_ms: 80,
        prepare_window_max_ms: 300,
        prepare_window_fallback_ms: Some(260),
        prepare_confident_respond: 0.85,
        prepare_uncertain_respond: 0.55,
        uncertain_ignore_max_with_prompt: Some(0.65),
        require_respond_ge_wait: false,
        hold_max_silence_ms: None,
        hold_gate_from_ms: 0,
    }
}

pub fn spec(preset: ListenPreset) -> PresetSpec {
    match preset {
        ListenPreset::Phone => PresetSpec {
            eot_bundle_names: [
                branding::bundle_dir("eot-qwen25-0.5b-v5_3-3class"),
                branding::bundle_dir("eot-modernbert-large-v6-3class"),
            ],
            audio_bundle_name: branding::bundle_dir("audio-small-v3"),
            combiner: CombinerConfig {
                member_weights: vec![0.105, 0.165, 0.455],
                bias: -6.50,
                w_log_silence_ms: 1.10,
                w_log_speech_ms: 0.0,
                w_pause_count: 0.0,
                w_log_max_prior_pause_ms: 0.0,
                w_no_speech_prob: 0.0,
                w_avg_logprob: 0.0,
                audio_ignore_veto: None,
                cache_members_per_pause: true,
                clamp_member_probs: Some(0.0001),
                attenuate_eot_by_active: false,
                ignore_member_weights: Some(vec![0.0, 0.0, 1.0]),
                ignore_bias: -15.0,
                w_ignore_rms_dbfs: 0.0,
                w_ignore_snr_db: 0.0,
                rms_dbfs_center: -25.0,
                snr_db_center: 15.0,
                w_ignore_has_assistant_prompt: 0.0,
                silence_gate_threshold: None,
                silence_gate_scale: 1.0,
                live_audio_rescore_min_ms: None,
            },
            policy: ExpectedCostPolicy {
                uncertain_ignore_max_with_prompt: None,
                uncertain_ignore_min_respond: 0.25,
                ..base_policy([[0.0, 0.0, 20.0], [12.0, 0.0, 20.0], [12.0, 0.0, 0.0]])
            },
            eager_stt: true,
        },
        ListenPreset::Assistant => PresetSpec {
            eot_bundle_names: [
                branding::bundle_dir("eot-qwen25-0.5b-v5_3-3class"),
                branding::bundle_dir("eot-modernbert-large-v6-3class"),
            ],
            audio_bundle_name: branding::bundle_dir("audio-small-v3"),
            combiner: CombinerConfig {
                member_weights: vec![0.12, 0.19, 0.52],
                bias: -6.60,
                w_log_silence_ms: 1.10,
                w_log_speech_ms: 0.0,
                w_pause_count: 0.0,
                w_log_max_prior_pause_ms: 0.0,
                w_no_speech_prob: 0.0,
                w_avg_logprob: 0.0,
                audio_ignore_veto: None,
                cache_members_per_pause: true,
                clamp_member_probs: Some(0.0001),
                attenuate_eot_by_active: true,
                ignore_member_weights: Some(vec![1.0, 0.0, 0.0]),
                ignore_bias: -0.85,
                w_ignore_rms_dbfs: -0.06,
                w_ignore_snr_db: 0.0,
                rms_dbfs_center: -25.0,
                snr_db_center: 15.0,
                w_ignore_has_assistant_prompt: -1.5,
                silence_gate_threshold: None,
                silence_gate_scale: 1.0,
                live_audio_rescore_min_ms: None,
            },
            policy: base_policy([[0.0, 0.0, 16.0], [12.0, 0.0, 14.0], [12.0, 0.0, 0.0]]),
            eager_stt: true,
        },
        ListenPreset::Glasses => PresetSpec {
            eot_bundle_names: [
                branding::bundle_dir("eot-qwen25-0.5b-v5_3-3class"),
                branding::bundle_dir("eot-modernbert-large-v6-3class"),
            ],
            audio_bundle_name: branding::bundle_dir("audio-small-v3"),
            combiner: CombinerConfig {
                member_weights: vec![0.12, 0.19, 0.52],
                bias: -6.60,
                w_log_silence_ms: 1.10,
                w_log_speech_ms: 0.0,
                w_pause_count: 0.0,
                w_log_max_prior_pause_ms: 0.0,
                w_no_speech_prob: 0.0,
                w_avg_logprob: 0.0,
                audio_ignore_veto: None,
                cache_members_per_pause: true,
                clamp_member_probs: Some(0.0001),
                attenuate_eot_by_active: true,
                ignore_member_weights: Some(vec![1.0, 0.0, 0.0]),
                ignore_bias: 5.6,
                w_ignore_rms_dbfs: -0.06,
                w_ignore_snr_db: 0.0,
                rms_dbfs_center: -25.0,
                snr_db_center: 15.0,
                w_ignore_has_assistant_prompt: -1.5,
                silence_gate_threshold: None,
                silence_gate_scale: 1.0,
                live_audio_rescore_min_ms: None,
            },
            policy: ExpectedCostPolicy {
                rungs_ms: vec![150, 300, 500, 900, 1500],
                pause_history_scale: 0.70,
                pause_history_cap_ms: 600,
                pause_history_override_respond: 0.94,
                ..base_policy([[0.0, 0.0, 16.0], [12.0, 0.0, 14.0], [12.0, 0.0, 0.0]])
            },
            eager_stt: true,
        },
    }
}

fn is_english(language: &str) -> bool {
    ["en", "english"]
        .iter()
        .any(|name| language.eq_ignore_ascii_case(name))
}

/// Resolve the recognizer for `listen`. Explicit flags win over preset defaults, and
/// without a preset nothing changes the backend's own. Fails if the English-only preset
/// model would have to transcribe another language.
pub fn stt_spec(args: &Live) -> Result<SttSpec> {
    let mut spec = SttSpec {
        kind: args.stt,
        model: args.stt_model.clone(),
        language: args.stt_language.clone(),
    };
    if let Some(preset) = args.preset {
        let language = spec.language.get_or_insert_with(|| LANGUAGE.into());
        if spec.kind == Stt::WarmMlx && spec.model.is_none() {
            ensure!(
                is_english(language),
                "preset {} defaults to the English-only model {WARM_MLX_MODEL}, which cannot transcribe --stt-language {language}; pass --stt-model with a multilingual model such as {MULTILINGUAL_MODEL}",
                preset.as_str(),
            );
            spec.model = Some(WARM_MLX_MODEL.into());
        }
    }
    Ok(spec)
}

pub fn default_models_dir(models_dir: Option<&Path>) -> PathBuf {
    models_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_MODELS_DIR))
}

fn models_dir_hint() -> String {
    format!("pass --models-dir or set {}", branding::key("MODELS_DIR"))
}

fn require_dir(preset: ListenPreset, kind: &str, path: &Path) -> Result<()> {
    ensure!(
        path.is_dir(),
        "preset {} requires {kind} bundle directory at {}; {}",
        preset.as_str(),
        path.display(),
        models_dir_hint(),
    );
    Ok(())
}

fn preflight_eot_bundle(preset: ListenPreset, dir: &Path) -> Result<PreflightedEotBundle> {
    require_dir(preset, "EOT", dir)?;
    PreflightedEotBundle::open(dir).map_err(|e| {
        anyhow!(
            "preset {} failed EOT bundle preflight in {}: {e}; {}",
            preset.as_str(),
            dir.display(),
            models_dir_hint(),
        )
    })
}

fn preflight_audio_bundle(preset: ListenPreset, dir: &Path) -> Result<PreflightedAudioBundle> {
    require_dir(preset, "audio", dir)?;
    PreflightedAudioBundle::open(dir).map_err(|e| {
        anyhow!(
            "preset {} failed audio bundle preflight in {}: {e}; {}",
            preset.as_str(),
            dir.display(),
            models_dir_hint(),
        )
    })
}

pub fn resolve(preset: ListenPreset, models_dir: Option<&Path>) -> Result<ResolvedPreset> {
    let spec = spec(preset);
    spec.policy
        .validate()
        .with_context(|| format!("invalid policy for preset {}", preset.as_str()))?;
    spec.combiner
        .validate(spec.combiner.member_weights.len())
        .with_context(|| format!("invalid combiner for preset {}", preset.as_str()))?;

    let root = default_models_dir(models_dir);
    let mut eot_bundles = Vec::with_capacity(spec.eot_bundle_names.len());
    let mut eot_preflighted = Vec::with_capacity(spec.eot_bundle_names.len());
    for name in &spec.eot_bundle_names {
        let dir = root.join(name);
        let preflighted = preflight_eot_bundle(preset, &dir)?;
        eot_bundles.push(dir);
        eot_preflighted.push(preflighted);
    }
    let audio_bundle = root.join(&spec.audio_bundle_name);
    let audio_preflighted = preflight_audio_bundle(preset, &audio_bundle)?;

    Ok(ResolvedPreset {
        preset,
        models_dir: root,
        eot_bundles,
        eot_preflighted,
        audio_bundle,
        audio_preflighted,
        combiner: spec.combiner,
        policy: spec.policy,
        eager_stt: spec.eager_stt,
    })
}

/// Read the active Silero VAD model path override from the environment, preserving
/// branded-key precedence and returning the exact variable name that was set.
pub fn silero_vad_env_override() -> Option<(String, PathBuf)> {
    let branded = branding::key(SILERO_VAD_ENV_KEY);
    if let Some(val) = std::env::var_os(&branded).filter(|v| !v.is_empty()) {
        return Some((branded, PathBuf::from(val)));
    }
    std::env::var_os(SILERO_VAD_ENV_KEY)
        .filter(|v| !v.is_empty())
        .map(|val| (SILERO_VAD_ENV_KEY.to_owned(), PathBuf::from(val)))
}

/// Resolve the Silero VAD ONNX path under a preset: an explicit env var wins,
/// otherwise fall back to `<models_dir>/silero_vad.onnx`. Validates that the
/// resolved path is an existing file in either case.
pub fn resolve_silero_vad(
    models_dir: &Path,
    env_override: Option<(String, PathBuf)>,
) -> Result<PathBuf> {
    if let Some((var_name, path)) = env_override {
        ensure!(
            path.is_file(),
            "Silero VAD model from {var_name} not found at {}",
            path.display(),
        );
        return Ok(path);
    }
    let fallback = models_dir.join(SILERO_VAD_FILENAME);
    ensure!(
        fallback.is_file(),
        "Silero VAD model not found at {}; pass --models-dir, set {}, or set {}",
        fallback.display(),
        branding::key("MODELS_DIR"),
        branding::key(SILERO_VAD_ENV_KEY),
    );
    Ok(fallback)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{args::Decision, pipeline};
    use std::{
        fs,
        sync::{Arc, Mutex},
    };
    use turn_adapters::{FakeStt, FixedSilenceDecision};
    use turn_domain::{DomainEvent, Effect, PredictionRecord};
    use turn_ports::TraceSink;

    const EOT_MANIFEST_FILE: &str = "eot_manifest.json";
    const AUDIO_MANIFEST_FILE: &str = "audio_manifest.json";

    fn write_stub_eot_bundle(dir: &Path, with_onnx: bool, with_tokenizer: bool) {
        fs::create_dir_all(dir.join("onnx")).unwrap();
        let manifest = serde_json::json!({
            "manifest_version": 1,
            "model_id": "test-eot",
            "model_version": "1",
            "license": "Apache-2.0",
            "onnx_file": "onnx/model.onnx",
            "tokenizer_file": "tokenizer.json",
            "models_ignore": false,
            "format": "probabilities_2",
            "respond_index": 1,
            "wait_index": 0,
            "prompt_template": "turnsense_user",
            "normalize_text": "none",
            "add_special_tokens": false,
            "truncation_side": "left",
            "max_history_turns": 0,
            "max_tokens": 4,
            "pad_to_max_length": true,
            "pad_token_id": 0,
            "threshold": 0.5
        });
        fs::write(dir.join(EOT_MANIFEST_FILE), manifest.to_string()).unwrap();
        if with_onnx {
            fs::write(dir.join("onnx/model.onnx"), b"stub").unwrap();
        }
        if with_tokenizer {
            fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        }
    }

    fn write_stub_audio_bundle(dir: &Path, with_onnx: bool) {
        fs::create_dir_all(dir).unwrap();
        let manifest = serde_json::json!({
            "manifest_version": 1,
            "model_id": "test-audio",
            "model_version": "1",
            "license": "Apache-2.0",
            "onnx_file": "model.onnx",
            "models_ignore": true,
            "format": "factored_2",
            "respond_index": 1,
            "ignore_index": 0,
            "temperature": 1.0,
            "threshold": 0.5,
            "sample_rate_hz": 16000,
            "window_ms": 8000
        });
        fs::write(dir.join(AUDIO_MANIFEST_FILE), manifest.to_string()).unwrap();
        if with_onnx {
            fs::write(dir.join("model.onnx"), b"stub").unwrap();
        }
    }

    fn write_all_preset_bundles(root: &Path, preset: ListenPreset) {
        let s = spec(preset);
        for name in &s.eot_bundle_names {
            write_stub_eot_bundle(&root.join(name), true, true);
        }
        write_stub_audio_bundle(&root.join(&s.audio_bundle_name), true);
    }

    struct NullTrace;
    impl TraceSink for NullTrace {
        fn record_event(&self, _: u64, _: u64, _: &DomainEvent) {}
        fn record_effect(&self, _: u64, _: u64, _: &Effect) {}
        fn record_prediction(&self, _: u64, _: &PredictionRecord) {}
    }

    #[test]
    fn all_presets_validate_and_match_expected_definitions() {
        let cases = [
            (
                ListenPreset::Phone,
                [
                    branding::bundle_dir("eot-qwen25-0.5b-v5_3-3class"),
                    branding::bundle_dir("eot-modernbert-large-v6-3class"),
                ],
                branding::bundle_dir("audio-small-v3"),
                -15.0,
                false,
                0.0,
                0.0,
                [[0.0, 0.0, 20.0], [12.0, 0.0, 20.0], [12.0, 0.0, 0.0]],
                vec![0.0, 0.0, 1.0],
                vec![0.105, 0.165, 0.455],
                -6.50,
                0.0,
                vec![150, 300, 500, 700, 1000, 1400, 1800],
                0.85,
                1000,
                0.92,
                None,
                0.25,
            ),
            (
                ListenPreset::Assistant,
                [
                    branding::bundle_dir("eot-qwen25-0.5b-v5_3-3class"),
                    branding::bundle_dir("eot-modernbert-large-v6-3class"),
                ],
                branding::bundle_dir("audio-small-v3"),
                -0.85,
                true,
                -0.06,
                -1.5,
                [[0.0, 0.0, 16.0], [12.0, 0.0, 14.0], [12.0, 0.0, 0.0]],
                vec![1.0, 0.0, 0.0],
                vec![0.12, 0.19, 0.52],
                -6.60,
                0.0,
                vec![150, 300, 500, 700, 1000, 1400, 1800],
                0.85,
                1000,
                0.92,
                Some(0.65),
                0.20,
            ),
            (
                ListenPreset::Glasses,
                [
                    branding::bundle_dir("eot-qwen25-0.5b-v5_3-3class"),
                    branding::bundle_dir("eot-modernbert-large-v6-3class"),
                ],
                branding::bundle_dir("audio-small-v3"),
                5.6,
                true,
                -0.06,
                -1.5,
                [[0.0, 0.0, 16.0], [12.0, 0.0, 14.0], [12.0, 0.0, 0.0]],
                vec![1.0, 0.0, 0.0],
                vec![0.12, 0.19, 0.52],
                -6.60,
                0.0,
                vec![150, 300, 500, 900, 1500],
                0.70,
                600,
                0.94,
                Some(0.65),
                0.20,
            ),
        ];

        // Guard against accidental bundle directory prefix drift on disk.
        let phone = spec(ListenPreset::Phone);
        assert_eq!(
            phone.eot_bundle_names[0],
            format!("{}-eot-qwen25-0.5b-v5_3-3class", branding::APP_NAME)
        );
        assert_eq!(
            phone.audio_bundle_name,
            format!("{}-audio-small-v3", branding::APP_NAME)
        );

        for (
            preset,
            eot_names,
            audio_name,
            ignore_bias,
            attenuate,
            w_ignore_rms_dbfs,
            w_ignore_has_assistant_prompt,
            cost,
            ignore_weights,
            member_weights,
            bias,
            w_log_max_prior_pause_ms,
            rungs_ms,
            pause_history_scale,
            pause_history_cap_ms,
            pause_history_override_respond,
            uncertain_ignore_max_with_prompt,
            uncertain_ignore_min_respond,
        ) in cases
        {
            let s = spec(preset);
            assert!(s.policy.validate().is_ok(), "{preset:?} policy invalid");
            assert!(
                s.combiner.validate(s.combiner.member_weights.len()).is_ok(),
                "{preset:?} combiner invalid"
            );
            assert_eq!(s.eot_bundle_names, eot_names);
            assert_eq!(s.audio_bundle_name, audio_name);
            assert!(s.eager_stt);

            // CombinerConfig constants.
            assert_eq!(s.combiner.member_weights, member_weights);
            assert_eq!(s.combiner.bias, bias);
            assert_eq!(s.combiner.w_log_silence_ms, 1.10);
            assert_eq!(s.combiner.w_log_speech_ms, 0.0);
            assert_eq!(s.combiner.w_pause_count, 0.0);
            assert_eq!(
                s.combiner.w_log_max_prior_pause_ms,
                w_log_max_prior_pause_ms
            );
            assert_eq!(s.combiner.w_no_speech_prob, 0.0);
            assert_eq!(s.combiner.w_avg_logprob, 0.0);
            assert_eq!(s.combiner.audio_ignore_veto, None);
            assert!(s.combiner.cache_members_per_pause);
            assert_eq!(s.combiner.clamp_member_probs, Some(0.0001));
            assert_eq!(s.combiner.attenuate_eot_by_active, attenuate);
            assert_eq!(s.combiner.ignore_member_weights, Some(ignore_weights));
            assert_eq!(s.combiner.ignore_bias, ignore_bias);
            assert_eq!(s.combiner.w_ignore_rms_dbfs, w_ignore_rms_dbfs);
            assert_eq!(s.combiner.w_ignore_snr_db, 0.0);
            assert_eq!(s.combiner.rms_dbfs_center, -25.0);
            assert_eq!(s.combiner.snr_db_center, 15.0);
            assert_eq!(
                s.combiner.w_ignore_has_assistant_prompt,
                w_ignore_has_assistant_prompt
            );

            // ExpectedCostPolicy constants.
            assert_eq!(s.policy.cost, cost);
            assert_eq!(s.policy.base_wait, 1.5);
            assert_eq!(s.policy.slope, 4.2);
            assert_eq!(s.policy.step_wait_cost_slope, 3.0);
            assert_eq!(s.policy.max_silence_ms, 2200);
            assert_eq!(s.policy.rungs_ms, rungs_ms);
            assert_eq!(s.policy.pause_history_scale, pause_history_scale);
            assert_eq!(s.policy.pause_history_cap_ms, pause_history_cap_ms);
            assert_eq!(s.policy.pause_history_min_pauses, 1);
            assert_eq!(
                s.policy.pause_history_override_respond,
                pause_history_override_respond
            );
            assert_eq!(s.policy.uncertain_ignore_max, 0.45);
            assert_eq!(
                s.policy.uncertain_ignore_max_with_prompt,
                uncertain_ignore_max_with_prompt
            );
            assert_eq!(
                s.policy.uncertain_ignore_min_respond,
                uncertain_ignore_min_respond
            );
            assert_eq!(s.policy.prepare_window_min_ms, 80);
            assert_eq!(s.policy.prepare_window_max_ms, 300);
            assert_eq!(s.policy.prepare_window_fallback_ms, Some(260));
            assert_eq!(s.policy.prepare_confident_respond, 0.85);
            assert_eq!(s.policy.prepare_uncertain_respond, 0.55);
        }
    }

    #[test]
    fn presets_default_the_recognizer_and_flags_override_it() {
        use crate::args::{Cli, Command};
        const SMALL: Option<&str> = Some("mlx-community/whisper-small.en-mlx");
        const TURBO: Option<&str> = Some("mlx-community/whisper-large-v3-turbo");
        let resolve = |flags: &str| {
            let args = [branding::APP_NAME, "listen"].into_iter();
            let cli = Cli::try_parse_from_args(args.chain(flags.split_whitespace())).unwrap();
            let Command::Listen(args) = cli.command else {
                unreachable!()
            };
            stt_spec(&args)
        };
        let check = |flags: &str, kind, model: Option<&str>, language: Option<&str>| {
            let expected = SttSpec {
                kind,
                model: model.map(String::from),
                language: language.map(String::from),
            };
            assert_eq!(resolve(flags).unwrap(), expected, "{flags}");
        };
        for preset in ["phone", "assistant", "glasses"] {
            let check = |flags: &str, kind, model, language| {
                check(&format!("--preset {preset} {flags}"), kind, model, language);
            };
            check("", Stt::WarmMlx, SMALL, Some("en"));
            for english in ["en", "EN", "English"] {
                let flags = format!("--stt-language {english}");
                check(&flags, Stt::WarmMlx, SMALL, Some(english));
            }
            for other in ["de", "german", "eng"] {
                let flags = format!("--preset {preset} --stt-language {other}");
                let error = resolve(&flags).unwrap_err().to_string();
                for part in [preset, other, "--stt-model", SMALL.unwrap(), TURBO.unwrap()] {
                    assert!(error.contains(part), "{error}");
                }
            }
            let flags = "--stt-language de --stt-model mlx-community/whisper-large-v3-turbo";
            check(flags, Stt::WarmMlx, TURBO, Some("de"));
            check("--stt-model org/m", Stt::WarmMlx, Some("org/m"), Some("en"));
            // The small model is only the warm-mlx default.
            check("--stt mlx-whisper", Stt::MlxWhisper, None, Some("en"));
            let flags = "--stt mlx-whisper --stt-language de";
            check(flags, Stt::MlxWhisper, None, Some("de"));
        }
        check("", Stt::WarmMlx, None, None);
        check("--stt-language de", Stt::WarmMlx, None, Some("de"));
        check(
            "--stt-model org/m --stt-language de",
            Stt::WarmMlx,
            Some("org/m"),
            Some("de"),
        );
    }

    #[test]
    fn default_models_dir_falls_back_to_cache_models() {
        assert_eq!(default_models_dir(None), PathBuf::from(".cache/models"));
        assert_eq!(
            default_models_dir(Some(Path::new("/tmp/custom"))),
            PathBuf::from("/tmp/custom")
        );
    }

    #[test]
    fn resolve_checks_bundle_directories_manifests_and_files() {
        let dir = tempfile::tempdir().unwrap();
        let eot1 = branding::bundle_dir("eot-qwen25-0.5b-v5_3-3class");
        let eot2 = branding::bundle_dir("eot-modernbert-large-v6-3class");
        let audio = branding::bundle_dir("audio-small-v3");

        // Missing EOT directory.
        let err = resolve(ListenPreset::Phone, Some(dir.path()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&eot1)
                && err.contains("--models-dir")
                && err.contains(&branding::key("MODELS_DIR")),
            "{err}"
        );

        // Empty EOT directory (missing manifest).
        fs::create_dir(dir.path().join(&eot1)).unwrap();
        let err = resolve(ListenPreset::Phone, Some(dir.path()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&eot1)
                && err.contains(EOT_MANIFEST_FILE)
                && err.contains("--models-dir")
                && err.contains(&branding::key("MODELS_DIR")),
            "{err}"
        );

        // Incomplete EOT directory (missing onnx_file).
        write_stub_eot_bundle(&dir.path().join(&eot1), false, true);
        let err = resolve(ListenPreset::Phone, Some(dir.path()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("onnx/model.onnx")
                && err.contains("--models-dir")
                && err.contains(&branding::key("MODELS_DIR")),
            "{err}"
        );

        // Incomplete EOT directory (missing tokenizer_file).
        fs::remove_dir_all(dir.path().join(&eot1)).unwrap();
        write_stub_eot_bundle(&dir.path().join(&eot1), true, false);
        let err = resolve(ListenPreset::Phone, Some(dir.path()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("tokenizer.json")
                && err.contains("--models-dir")
                && err.contains(&branding::key("MODELS_DIR")),
            "{err}"
        );

        // Valid EOT bundles, missing audio directory.
        write_stub_eot_bundle(&dir.path().join(&eot1), true, true);
        write_stub_eot_bundle(&dir.path().join(&eot2), true, true);
        let err = resolve(ListenPreset::Phone, Some(dir.path()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&audio)
                && err.contains("--models-dir")
                && err.contains(&branding::key("MODELS_DIR")),
            "{err}"
        );

        // Empty audio directory (missing manifest).
        fs::create_dir(dir.path().join(&audio)).unwrap();
        let err = resolve(ListenPreset::Phone, Some(dir.path()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&audio)
                && err.contains(AUDIO_MANIFEST_FILE)
                && err.contains("--models-dir")
                && err.contains(&branding::key("MODELS_DIR")),
            "{err}"
        );

        // Incomplete audio directory (missing onnx_file).
        write_stub_audio_bundle(&dir.path().join(&audio), false);
        let err = resolve(ListenPreset::Phone, Some(dir.path()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("model.onnx")
                && err.contains("--models-dir")
                && err.contains(&branding::key("MODELS_DIR")),
            "{err}"
        );

        // All bundles complete -> resolves cleanly.
        write_stub_audio_bundle(&dir.path().join(&audio), true);
        let resolved = resolve(ListenPreset::Phone, Some(dir.path())).unwrap();
        assert_eq!(resolved.name(), "phone");
        assert!(resolved.eager_stt);
        let plan = resolved.hybrid_plan();
        assert_eq!(plan.text, HybridText::LocalEot);
        assert_eq!(plan.weights, [1.0, 1.0, 0.0]);
        assert_eq!(plan.bundles.len(), 2);
        assert!(plan.combiner.is_some());
    }

    #[test]
    fn preflight_rejects_oversized_and_non_regular_manifests() {
        let dir = tempfile::tempdir().unwrap();
        write_all_preset_bundles(dir.path(), ListenPreset::Phone);
        let s = spec(ListenPreset::Phone);
        let eot_dir = dir.path().join(&s.eot_bundle_names[0]);
        let audio_dir = dir.path().join(&s.audio_bundle_name);

        // Oversized (> 1 MiB) EOT manifest is rejected by bounded loader.
        let eot_manifest = eot_dir.join(EOT_MANIFEST_FILE);
        let orig_eot = fs::read_to_string(&eot_manifest).unwrap();
        let oversized_eot = format!("{orig_eot}{}", " ".repeat((1 << 20) + 1));
        fs::write(&eot_manifest, &oversized_eot).unwrap();
        let err = resolve(ListenPreset::Phone, Some(dir.path()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("exceeds 1048576 bytes")
                && err.contains("--models-dir")
                && err.contains(&branding::key("MODELS_DIR")),
            "{err}"
        );

        // Directory in place of EOT manifest is rejected.
        fs::remove_file(&eot_manifest).unwrap();
        fs::create_dir(&eot_manifest).unwrap();
        let err = resolve(ListenPreset::Phone, Some(dir.path()))
            .unwrap_err()
            .to_string();
        assert!(err.contains("invalid bundle file"), "{err}");
        fs::remove_dir(&eot_manifest).unwrap();

        #[cfg(unix)]
        {
            use std::{process::Command, sync::mpsc, thread, time::Duration};
            // Symlink escaping the bundle directory is rejected.
            let outside = dir.path().join("outside-eot.json");
            fs::write(&outside, &orig_eot).unwrap();
            std::os::unix::fs::symlink(&outside, &eot_manifest).unwrap();
            let err = resolve(ListenPreset::Phone, Some(dir.path()))
                .unwrap_err()
                .to_string();
            assert!(err.contains("symlink escape"), "{err}");
            fs::remove_file(&eot_manifest).unwrap();

            // FIFO in place of EOT manifest is rejected without blocking.
            assert!(
                Command::new("mkfifo")
                    .arg(&eot_manifest)
                    .status()
                    .unwrap()
                    .success()
            );
            let root = dir.path().to_path_buf();
            let (tx, rx) = mpsc::channel();
            thread::spawn(move || {
                tx.send(resolve(ListenPreset::Phone, Some(&root)).map(drop))
                    .unwrap();
            });
            let err = rx
                .recv_timeout(Duration::from_secs(10))
                .expect("FIFO preflight must not block")
                .unwrap_err()
                .to_string();
            assert!(err.contains("invalid bundle file"), "{err}");
            fs::remove_file(&eot_manifest).unwrap();
        }

        // Restore valid EOT manifest, then test oversized audio manifest.
        fs::write(&eot_manifest, &orig_eot).unwrap();
        let audio_manifest = audio_dir.join(AUDIO_MANIFEST_FILE);
        let orig_audio = fs::read_to_string(&audio_manifest).unwrap();
        let oversized_audio = format!("{orig_audio}{}", " ".repeat((1 << 20) + 1));
        fs::write(&audio_manifest, &oversized_audio).unwrap();
        let err = resolve(ListenPreset::Phone, Some(dir.path()))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("exceeds 1048576 bytes")
                && err.contains("--models-dir")
                && err.contains(&branding::key("MODELS_DIR")),
            "{err}"
        );
    }

    #[test]
    fn resolve_silero_vad_prefers_env_and_validates_files() {
        let dir = tempfile::tempdir().unwrap();

        // Missing explicit SILERO_VAD_MODEL_PATH fails preflight with env var name and path.
        let missing = dir.path().join("does-not-exist.onnx");
        let err = resolve_silero_vad(
            dir.path(),
            Some((SILERO_VAD_ENV_KEY.to_owned(), missing.clone())),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains(SILERO_VAD_ENV_KEY) && err.contains(&missing.display().to_string()),
            "{err}"
        );

        // Missing branded override fails preflight with branded env var name and path.
        let branded = branding::key(SILERO_VAD_ENV_KEY);
        let err = resolve_silero_vad(dir.path(), Some((branded.clone(), missing.clone())))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&branded) && err.contains(&missing.display().to_string()),
            "{err}"
        );

        // Existing env override wins over models_dir.
        let env_override = dir.path().join("explicit-silero.onnx");
        fs::write(&env_override, b"stub").unwrap();
        assert_eq!(
            resolve_silero_vad(
                dir.path(),
                Some((SILERO_VAD_ENV_KEY.to_owned(), env_override.clone()))
            )
            .unwrap(),
            env_override
        );

        // Missing fallback under models_dir gives clear guidance.
        let err = resolve_silero_vad(dir.path(), None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(SILERO_VAD_FILENAME)
                && err.contains("--models-dir")
                && err.contains(&branding::key("MODELS_DIR")),
            "{err}"
        );

        // Existing fallback under models_dir succeeds.
        let fallback = dir.path().join(SILERO_VAD_FILENAME);
        fs::write(&fallback, b"stub").unwrap();
        assert_eq!(resolve_silero_vad(dir.path(), None).unwrap(), fallback);
    }

    #[test]
    fn resolved_presets_wire_through_hybrid_pipeline_in_order() {
        for preset in [
            ListenPreset::Phone,
            ListenPreset::Assistant,
            ListenPreset::Glasses,
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_all_preset_bundles(dir.path(), preset);
            let resolved = resolve(preset, Some(dir.path())).unwrap();
            let plan = resolved.hybrid_plan();
            let loaded = Arc::new(Mutex::new(Vec::<String>::new()));

            let loaded_eot = loaded.clone();
            let eot = move |bundle: &Path| {
                loaded_eot.lock().unwrap().push(format!(
                    "eot:{}",
                    bundle.file_name().unwrap().to_string_lossy()
                ));
                Ok(Arc::new(FixedSilenceDecision::new(pipeline::SILENCE_MS)) as pipeline::Model)
            };
            let loaded_model = loaded.clone();
            let model = move |d: Decision| {
                loaded_model
                    .lock()
                    .unwrap()
                    .push(format!("model:{}", pipeline::label(d)));
                Ok(Arc::new(FixedSilenceDecision::new(pipeline::SILENCE_MS)) as pipeline::Model)
            };

            let (name, _strategy) = pipeline::hybrid(
                Arc::new(FakeStt),
                model,
                eot,
                Decision::LocalEotOnnx,
                &plan,
                Arc::new(NullTrace),
                None,
            )
            .unwrap();

            let s = spec(preset);
            let expected_name = format!(
                "meta-combiner(local-eot-onnx:{}+local-eot-onnx:{}+smart-turn)",
                s.eot_bundle_names[0], s.eot_bundle_names[1]
            );
            assert_eq!(name, expected_name);
            assert_eq!(
                *loaded.lock().unwrap(),
                vec![
                    format!("eot:{}", s.eot_bundle_names[0]),
                    format!("eot:{}", s.eot_bundle_names[1]),
                    "model:smart-turn".to_owned(),
                ]
            );
        }
    }
}
