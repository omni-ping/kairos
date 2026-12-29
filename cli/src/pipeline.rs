use crate::{args::*, branding, calibration::Profiles, model, sdd};
use anyhow::{Context, Result};
use clap::ValueEnum;
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};
use turn_adapters::*;
use turn_domain::{ExpectedCostPolicy, FixedSilencePolicy, HazardLadderPolicy, TurnPolicy};
use turn_eval::checkpoints::MemberRecorder;

use turn_ports::{BatchSttPort, EvidenceRequirement::*, TurnDecisionPort, WorkflowStrategy};
use turn_runtime::*;

pub const SILENCE_MS: u64 = 450;
pub type Strategy = Arc<dyn WorkflowStrategy>;
pub type Model = Arc<dyn TurnDecisionPort>;
type SttPort = Arc<dyn BatchSttPort>;

pub fn label(value: impl ValueEnum) -> String {
    value
        .to_possible_value()
        .expect("visible CLI value")
        .get_name()
        .to_owned()
}

fn path(key: &str) -> Result<PathBuf> {
    model(key).with_context(|| format!("set {}", branding::key(key)))
}

/// A speech recognizer and its settings. `None` keeps the backend's own default.
#[derive(Clone, Debug, PartialEq)]
pub struct SttSpec {
    pub kind: Stt,
    pub model: Option<String>,
    pub language: Option<String>,
}

pub fn stt(spec: SttSpec, cache: Option<PathBuf>) -> Result<SttPort> {
    fn wrap<T: BatchSttPort + 'static>(adapter: T, cache: Option<PathBuf>) -> SttPort {
        match cache {
            Some(dir) => Arc::new(CachedSttAdapter::new(adapter, dir)),
            None => Arc::new(adapter),
        }
    }
    let model = spec.model;
    let stt = match spec.kind {
        // Its transcript is canned, so there is no model to select.
        Stt::Fake => wrap(FakeStt, cache),
        Stt::WhisperCli => wrap(
            WhisperCliAdapter {
                model: match model {
                    Some(model) => model,
                    None => path("WHISPER_MODEL_PATH")?
                        .into_os_string()
                        .into_string()
                        .map_err(|_| anyhow::anyhow!("invalid UTF-8 model path"))?,
                },
            },
            cache,
        ),
        // Its warmup takes no options, so it must know the language itself.
        Stt::WarmMlx => wrap(
            model
                .map_or_else(WarmMlxWhisperAdapter::default, WarmMlxWhisperAdapter::new)
                .with_default_language(spec.language.clone()),
            cache,
        ),
        Stt::MlxWhisper => wrap(
            model.map_or_else(MlxWhisperAdapter::default, |model| MlxWhisperAdapter {
                model,
            }),
            cache,
        ),
    };
    // Outside the cache, so transcripts are keyed by the language.
    Ok(match spec.language {
        Some(language) => Arc::new(DefaultLanguageSttAdapter::new(stt, language)),
        None => stt,
    })
}

/// Apply `--whisper-prompt` outermost, so cached transcripts are keyed by the prompt.
pub fn prompted(stt: SttPort, prompt: Option<&str>) -> Result<SttPort> {
    Ok(match prompt {
        None => stt,
        Some(text) => {
            anyhow::ensure!(
                !text.trim().is_empty(),
                "--whisper-prompt must not be empty"
            );
            Arc::new(PromptedSttAdapter::new(stt, text))
        }
    })
}

fn livekit() -> Result<LiveKitOnnxDecision> {
    let model = path("LIVEKIT_MODEL_PATH")?;
    let tokenizer = path("LIVEKIT_TOKENIZER_PATH")?;
    let root = model
        .parent()
        .and_then(|dir| dir.parent())
        .context("expected onnx/model_q8.onnx under the LiveKit root")?;
    anyhow::ensure!(
        model == root.join("onnx/model_q8.onnx") && tokenizer == root.join("tokenizer.json"),
        "{} and {} must point to onnx/model_q8.onnx and tokenizer.json under the same LiveKit root",
        branding::key("LIVEKIT_MODEL_PATH"),
        branding::key("LIVEKIT_TOKENIZER_PATH")
    );
    Ok(LiveKitOnnxDecision::new(root)?)
}

fn resolve_thinking(models: &ModelArgs) -> Result<GeminiThinkingLevel> {
    let model = &models.gemini_model;
    let is_25 = model.starts_with("gemini-2.5-");
    let default = if is_25 {
        ThinkingLevel::None
    } else if model.starts_with("gemini-3.5") {
        ThinkingLevel::Minimal
    } else {
        ThinkingLevel::Low
    };
    let level = models.thinking_level.unwrap_or(default);
    anyhow::ensure!(
        is_25 == matches!(level, ThinkingLevel::None),
        "--thinking-level {} is incompatible with {model}. Use none for Gemini 2.5 and minimal, low or medium for later models.",
        label(level)
    );
    tracing::info!("Gemini model={model} thinking-level={}", label(level));
    Ok(match level {
        ThinkingLevel::None => GeminiThinkingLevel::None,
        ThinkingLevel::Minimal => GeminiThinkingLevel::Minimal,
        ThinkingLevel::Low => GeminiThinkingLevel::Low,
        ThinkingLevel::Medium => GeminiThinkingLevel::Medium,
    })
}

/// Load one local EOT bundle with its calibration profile.
pub fn local_eot(bundle: &Path, profiles: &Profiles) -> Result<Model> {
    let eot = LocalOnnxEotDecision::new(bundle)
        .with_context(|| format!("loading EOT bundle {}", bundle.display()))?;
    profiles.wrap_eot(eot)
}

/// Load one preflighted local EOT bundle with its calibration profile.
pub fn local_eot_preflighted(
    bundle: PreflightedEotBundle,
    display_path: &Path,
    profiles: &Profiles,
) -> Result<Model> {
    let eot = bundle
        .load()
        .with_context(|| format!("loading EOT bundle {}", display_path.display()))?;
    profiles.wrap_eot(eot)
}

/// Load one preflighted local audio bundle with its calibration profile.
pub fn local_audio_preflighted(
    bundle: PreflightedAudioBundle,
    display_path: &Path,
    profiles: &Profiles,
) -> Result<Model> {
    let audio = bundle
        .load()
        .with_context(|| format!("loading audio bundle {}", display_path.display()))?;
    profiles.wrap_audio(audio)
}

/// What serves `smart-turn`: a manifest-driven audio bundle or a bare Smart Turn model.
#[derive(Debug, PartialEq)]
enum AudioModel {
    Bundle(PathBuf),
    SmartTurn(PathBuf),
}

/// `--audio-bundle` wins over the environment path, which selects a bundle only when it
/// is a directory with an audio manifest.
fn audio_model(flag: Option<&Path>, env: Option<PathBuf>) -> Option<AudioModel> {
    match (flag, env) {
        (Some(dir), _) => Some(AudioModel::Bundle(dir.to_owned())),
        (None, Some(path)) if AudioManifest::is_bundle(&path) => Some(AudioModel::Bundle(path)),
        (None, path) => path.map(AudioModel::SmartTurn),
    }
}

fn smart_turn(models: &ModelArgs, profiles: &Profiles) -> Result<Model> {
    const KEY: &str = "SMART_TURN_MODEL_PATH";
    match audio_model(models.audio_bundle.as_deref(), model(KEY)) {
        Some(AudioModel::Bundle(dir)) => profiles.wrap_audio(
            LocalOnnxAudioDecision::from_bundle(&dir)
                .with_context(|| format!("loading audio bundle {}", dir.display()))?,
        ),
        Some(AudioModel::SmartTurn(path)) => profiles.wrap(SmartTurnOnnxDecision::new(path)?),
        None => anyhow::bail!("set {} or pass --audio-bundle", branding::key(KEY)),
    }
}

fn turnnet(models: &ModelArgs, profiles: &Profiles) -> Result<Model> {
    const KEY: &str = "TURNNET_BUNDLE_DIR";
    let dir = models
        .turnnet_bundle
        .clone()
        .or_else(|| model(KEY))
        .with_context(|| format!("set {} or pass --turnnet-bundle", branding::key(KEY)))?;
    profiles.wrap_turnnet(
        LocalOnnxTurnNetDecision::from_bundle(&dir)
            .with_context(|| format!("loading TurnNet bundle {}", dir.display()))?,
    )
}

fn missing_bundle() -> anyhow::Error {
    anyhow::anyhow!(
        "local-eot-onnx needs --eot-bundle or {}",
        branding::key("EOT_BUNDLE_DIR")
    )
}

/// The bundle for `local-eot-onnx` as a single model, outside the W5 text slot.
fn single_bundle(bundles: &[PathBuf]) -> Result<&Path> {
    match bundles {
        [] => Err(missing_bundle()),
        [bundle] => Ok(bundle),
        _ => anyhow::bail!(
            "local-eot-onnx takes exactly one --eot-bundle but got {}. Only the w5-hybrid text expert (--hybrid-text local-eot) combines several",
            bundles.len()
        ),
    }
}

pub struct DecisionOptions<'a> {
    pub models: &'a ModelArgs,
    pub prompt_version: PromptVersion,
    pub question_mode: QuestionMode,
    pub sdd_transport: Transport,
    pub audio_tail_ms: u64,
}
pub fn decision(
    args: &DecisionOptions<'_>,
    d: Decision,
    profiles: &Profiles,
    totals: Option<&Arc<Mutex<Estimate>>>,
) -> Result<Model> {
    let direct = |mode| {
        anyhow::ensure!(
            totals.is_none(),
            "--dry-run estimates SDD only and cannot run direct Gemini"
        );
        let mut gemini = GeminiDirectDecisionAdapter::new(&args.models.gemini_model, mode)?
            .with_thinking_level(resolve_thinking(args.models)?);
        gemini.max_audio_tail_ms = args.audio_tail_ms;
        profiles.wrap(gemini)
    };
    let mut adapter = sdd(match d {
        Decision::Fixed => return profiles.wrap(FixedSilenceDecision::new(SILENCE_MS)),
        Decision::SmartTurn => return smart_turn(args.models, profiles),
        Decision::LivekitOnnx => return profiles.wrap(livekit()?),
        Decision::LocalEotOnnx => {
            return local_eot(single_bundle(&args.models.eot_bundle)?, profiles);
        }
        Decision::TurnNetOnnx => return turnnet(args.models, profiles),
        Decision::GeminiDirectText => return direct(TextOnly),
        Decision::GeminiDirectAudio => return direct(AudioOnly),
        Decision::GeminiDirectMultimodal => return direct(Multimodal),
        Decision::SddText => TextOnly,
        Decision::SddAudio => AudioOnly,
        Decision::SddMultimodal => Multimodal,
    })
    .with_prompt_version(match args.prompt_version {
        PromptVersion::V1 => SddPromptVersion::V1Bare,
        PromptVersion::V2 => SddPromptVersion::V2Rubric,
    })
    .with_question_mode(match args.question_mode {
        QuestionMode::Single => SddQuestionMode::SingleChoice,
        QuestionMode::MultiBool => SddQuestionMode::MultiBoolean,
    })
    .with_transport(match args.sdd_transport {
        Transport::Cli => SddTransport::Cli,
        Transport::Bridge => SddTransport::WarmBridge,
    });
    adapter.max_audio_tail_ms = args.audio_tail_ms;
    match totals {
        Some(totals) => profiles.wrap(SddEstimator {
            adapter,
            totals: totals.clone(),
        }),
        None => profiles.wrap(adapter),
    }
}

pub fn workflow(stt: SttPort, decision: Model) -> Strategy {
    match decision.spec().required_evidence {
        TextOnly => Arc::new(SequentialWorkflow { stt, decision }),
        AudioOnly => Arc::new(ParallelAudioWorkflow {
            stt,
            decision,
            early_ignore_threshold: 0.9,
        }),
        Multimodal => Arc::new(MultimodalFusionWorkflow::Single { stt, decision }),
    }
}

pub fn cascade(mode: CascadeMode, tier1: Model, tier2: Model, stt: SttPort) -> Strategy {
    let stt = Some(stt);
    let high_confidence_threshold = 0.9;
    let max_entropy = 0.5;
    match mode {
        CascadeMode::WaitOnly => Arc::new(WaitOnlyCascadeWorkflow {
            tier1,
            tier2,
            stt,
            high_confidence_threshold,
            max_entropy,
        }),
        CascadeMode::Any => Arc::new(CascadeWorkflow {
            tier1,
            tier2,
            stt,
            high_confidence_threshold,
            max_entropy,
        }),
    }
}

pub fn compatible(w: Workflow, d: Decision) -> bool {
    match w {
        Workflow::W0 | Workflow::Shadow => true,
        Workflow::W1 => matches!(
            d,
            Decision::Fixed
                | Decision::SddText
                | Decision::LivekitOnnx
                | Decision::LocalEotOnnx
                | Decision::GeminiDirectText
        ),
        Workflow::W2 => matches!(
            d,
            Decision::SddAudio | Decision::SmartTurn | Decision::GeminiDirectAudio
        ),
        // Local experts belong in tier one (--cascade-tier1), not tier two.
        Workflow::W3 => !matches!(
            d,
            Decision::SmartTurn
                | Decision::LivekitOnnx
                | Decision::LocalEotOnnx
                | Decision::TurnNetOnnx
        ),
        Workflow::W4Dual => matches!(d, Decision::Fixed | Decision::SddAudio | Decision::SddText),
        Workflow::W4 => matches!(
            d,
            Decision::SddMultimodal | Decision::GeminiDirectMultimodal | Decision::TurnNetOnnx
        ),
        Workflow::W5Hybrid => matches!(
            d,
            Decision::GeminiDirectText
                | Decision::GeminiDirectMultimodal
                | Decision::SddText
                | Decision::SddMultimodal
                | Decision::LocalEotOnnx
        ),
    }
}

/// W5 composition resolved from CLI flags before any model loads.
pub struct HybridPlan {
    pub text: HybridText,
    /// Local EOT text experts in member order, used when `text` is `LocalEot`.
    pub bundles: Vec<PathBuf>,
    pub weights: [f64; 3],
    pub combiner: Option<CombinerConfig>,
}

impl HybridPlan {
    pub fn from_args(models: &ModelArgs) -> Result<Self> {
        let weights = models.ensemble_weights.map_or([1.; 3], |w| w.0);
        let combiner = match &models.combiner_config {
            Some(path) => {
                anyhow::ensure!(
                    weights.iter().all(|w| *w == 0. || *w == 1.),
                    "--combiner-config owns member weights, so --ensemble-weights may only enable (1) or disable (0) experts"
                );
                Some(
                    CombinerConfig::load(path)
                        .with_context(|| format!("loading combiner {}", path.display()))?,
                )
            }
            None => None,
        };
        Ok(Self {
            text: models.hybrid_text(),
            bundles: models.eot_bundle.clone(),
            weights,
            combiner,
        })
    }
}

/// A W5 expert that runs beside the optional cloud decider.
enum LocalExpert<'a> {
    Bundle(&'a Path),
    Model(Decision),
}

impl LocalExpert<'_> {
    /// Several bundles are told apart by directory name. A lone one keeps the plain label.
    fn name(&self, bundles: usize) -> String {
        match self {
            Self::Bundle(dir) if bundles > 1 => {
                let base = dir.file_name().unwrap_or(dir.as_os_str());
                format!(
                    "{}:{}",
                    label(Decision::LocalEotOnnx),
                    base.to_string_lossy()
                )
            }
            Self::Bundle(_) => label(Decision::LocalEotOnnx),
            Self::Model(d) => label(*d),
        }
    }
}

/// Build W5. Zero-weight experts are filtered before construction, so they never
/// load, require configuration, or contribute evidence or an audio veto. Local EOT
/// bundles are separate text members sharing the text weight equally.
pub fn hybrid(
    stt: SttPort,
    model: impl Fn(Decision) -> Result<Model>,
    eot: impl Fn(&Path) -> Result<Model>,
    selected: Decision,
    plan: &HybridPlan,
    trace: Arc<dyn turn_ports::TraceSink>,
    recorder: Option<&Arc<MemberRecorder>>,
) -> Result<(String, Strategy)> {
    let [w_text, w_audio, w_cloud] = plan.weights;
    let text = plan.text.decision();
    anyhow::ensure!(
        !(selected == text && w_text > 0. && w_cloud > 0.),
        "{} is already the W5 text expert. Use --ensemble-weights w,w,0 for a local-only hybrid or --hybrid-text livekit",
        label(selected)
    );
    // Members are ordered text, audio, cloud.
    let mut locals = Vec::new();
    if w_text > 0. {
        match plan.text {
            HybridText::LocalEot => {
                let count = u32::try_from(plan.bundles.len()).context("too many EOT bundles")?;
                if count == 0 {
                    return Err(missing_bundle());
                }
                let share = w_text / f64::from(count);
                locals.extend(
                    plan.bundles
                        .iter()
                        .map(|dir| (LocalExpert::Bundle(dir), share)),
                );
            }
            HybridText::Livekit => locals.push((LocalExpert::Model(text), w_text)),
        }
    }
    if w_audio > 0. {
        locals.push((LocalExpert::Model(Decision::SmartTurn), w_audio));
    }
    let names: Vec<_> = locals
        .iter()
        .map(|(expert, _)| expert.name(plan.bundles.len()))
        .chain((w_cloud > 0.).then(|| label(selected)))
        .collect();
    anyhow::ensure!(!names.is_empty(), "every W5 expert has zero weight");
    if let Some(config) = &plan.combiner {
        anyhow::ensure!(
            config.member_weights.len() == names.len(),
            "--combiner-config has {} member weights but W5 has {} active experts ({})",
            config.member_weights.len(),
            names.len(),
            names.join(", ")
        );
    }
    // Remote deciders validate (e.g. thinking level) before local models load.
    let cloud = (w_cloud > 0.).then(|| model(selected)).transpose()?;
    let mut members = Vec::with_capacity(names.len());
    for (expert, weight) in locals {
        let built = match expert {
            LocalExpert::Bundle(dir) => eot(dir)?,
            LocalExpert::Model(d) => model(d)?,
        };
        members.push((built, weight));
    }
    members.extend(cloud.map(|m| (m, w_cloud)));
    if let Some(recorder) = recorder {
        members = members
            .into_iter()
            .enumerate()
            .map(|(index, (m, w))| (recorder.wrap(index, m), w))
            .collect();
    }
    let decision: Model = match &plan.combiner {
        Some(config) => Arc::new(MetaCombinerDecisionAdapter::new(
            members.into_iter().map(|(m, _)| m).collect(),
            config.clone(),
        )?),
        None => Arc::new(
            EnsembleDecisionAdapter::new(members, 1.0, trace)?.with_audio_ignore_veto(0.60)?,
        ),
    };
    let name = match plan.combiner {
        Some(_) => format!("meta-combiner({})", names.join("+")),
        None => names.join("+"),
    };
    Ok((
        name,
        Arc::new(HybridWorkflow {
            inner: workflow(stt, decision),
        }),
    ))
}

/// Policy selected by --policy or a validated --policy-config file.
#[derive(Clone)]
pub enum PolicySpec {
    Fixed,
    Hazard(HazardLadderPolicy),
    Cost(ExpectedCostPolicy),
}

impl PolicySpec {
    pub fn preset(policy: Policy) -> Self {
        match policy {
            Policy::Fixed => Self::Fixed,
            Policy::Hazard => Self::Hazard(HazardLadderPolicy::default()),
            Policy::Cost => Self::Cost(ExpectedCostPolicy::default()),
        }
    }
    /// Load a hazard ladder (has `respond_thresholds`) or expected-cost (has `cost`)
    /// policy, rejecting unknown keys and invalid ladders before any model loads.
    pub fn load(path: &Path) -> Result<Self> {
        let context = || format!("reading policy config {}", path.display());
        let value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).with_context(context)?)
                .with_context(context)?;
        let object = value
            .as_object()
            .with_context(|| format!("{} must be a JSON object", path.display()))?;
        let (spec, canonical) = match (
            object.contains_key("respond_thresholds"),
            object.contains_key("cost"),
        ) {
            (true, false) => {
                let p: HazardLadderPolicy =
                    serde_json::from_value(value.clone()).with_context(context)?;
                p.validate()
                    .with_context(|| format!("invalid hazard policy {}", path.display()))?;
                let canonical = serde_json::to_value(&p)?;
                (Self::Hazard(p), canonical)
            }
            (false, true) => {
                let p: ExpectedCostPolicy =
                    serde_json::from_value(value.clone()).with_context(context)?;
                p.validate()
                    .with_context(|| format!("invalid expected-cost policy {}", path.display()))?;
                let canonical = serde_json::to_value(&p)?;
                (Self::Cost(p), canonical)
            }
            _ => anyhow::bail!(
                "{} must contain respond_thresholds (hazard ladder) or cost (expected cost), not both",
                path.display()
            ),
        };
        let known = canonical
            .as_object()
            .context("policy serializes as an object")?;
        if let Some(unknown) = object.keys().find(|k| !known.contains_key(*k)) {
            anyhow::bail!("unknown policy field {unknown:?} in {}", path.display());
        }
        Ok(spec)
    }
    pub fn label(&self) -> String {
        label(match self {
            Self::Fixed => Policy::Fixed,
            Self::Hazard(_) => Policy::Hazard,
            Self::Cost(_) => Policy::Cost,
        })
    }
    pub fn build(&self) -> Box<dyn TurnPolicy> {
        match self {
            Self::Fixed => Box::new(FixedSilencePolicy {
                commit_silence_ms: SILENCE_MS,
            }),
            Self::Hazard(p) => Box::new(p.clone()),
            Self::Cost(p) => Box::new(p.clone()),
        }
    }
}

pub fn dual(
    stt: SttPort,
    model: impl Fn(Decision) -> Result<Model>,
    trace: Arc<dyn turn_ports::TraceSink>,
) -> Result<Strategy> {
    let ensemble = EnsembleDecisionAdapter::new(
        vec![
            (model(Decision::SddAudio)?, 1.0),
            (model(Decision::SddText)?, 1.0),
        ],
        1.0,
        trace,
    )?
    .with_audio_ignore_veto(0.60)?;
    let dual: Strategy = Arc::new(MultimodalFusionWorkflow::Dual { stt, ensemble });
    Ok(dual)
}

pub fn vad(kind: Vad) -> Result<Box<dyn turn_ports::VadPort>> {
    vad_with_models_dir(kind, None)
}

pub fn vad_with_models_dir(
    kind: Vad,
    models_dir: Option<&Path>,
) -> Result<Box<dyn turn_ports::VadPort>> {
    Ok(vad_factory(kind, models_dir)?())
}

pub type VadFactory = Arc<dyn Fn() -> Box<dyn turn_ports::VadPort> + Send + Sync>;
pub fn vad_factory(kind: Vad, models_dir: Option<&Path>) -> Result<VadFactory> {
    Ok(match kind {
        Vad::Energy => Arc::new(|| Box::new(EnergyVad::default())),
        Vad::Silero => {
            let model_path = match models_dir {
                Some(dir) => crate::presets::resolve_silero_vad(
                    dir,
                    crate::presets::silero_vad_env_override(),
                )?,
                None => path("SILERO_VAD_MODEL_PATH")?,
            };
            let model = SileroOnnxVad::new(model_path)?;
            Arc::new(move || Box::new(model.fresh()))
        }
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_bundle_flag_beats_the_environment() {
        let dir = tempfile::tempdir().unwrap();
        let bundle = dir.path().join("bundle");
        let plain = dir.path().join("plain");
        for d in [&bundle, &plain] {
            std::fs::create_dir(d).unwrap();
        }
        std::fs::write(bundle.join("audio_manifest.json"), "{}").unwrap();
        let onnx = bundle.join("model.onnx");
        std::fs::write(&onnx, "").unwrap();
        let flag = Path::new("flag");
        for env in [None, Some(&bundle), Some(&plain), Some(&onnx)] {
            assert_eq!(
                audio_model(Some(flag), env.cloned()),
                Some(AudioModel::Bundle(flag.into()))
            );
        }
        assert_eq!(audio_model(None, None), None);
        assert_eq!(
            audio_model(None, Some(bundle.clone())),
            Some(AudioModel::Bundle(bundle))
        );
        // Files and directories without a manifest keep the Smart Turn loader.
        for path in [onnx, plain, dir.path().join("missing")] {
            assert_eq!(
                audio_model(None, Some(path.clone())),
                Some(AudioModel::SmartTurn(path))
            );
        }
    }

    #[test]
    fn stt_model_overrides_backend_defaults() {
        const TURBO: &str = "mlx-community/whisper-large-v3-turbo";
        for (kind, model, expected) in [
            (Stt::WarmMlx, None, TURBO),
            (Stt::MlxWhisper, None, TURBO),
            (Stt::WarmMlx, Some("org/m"), "org/m"),
            (Stt::MlxWhisper, Some("org/m"), "org/m"),
            (Stt::WhisperCli, Some("ggml.bin"), "ggml.bin"),
        ] {
            for language in [None, Some("de")] {
                let spec = SttSpec {
                    kind,
                    model: model.map(String::from),
                    language: language.map(String::from),
                };
                assert_eq!(stt(spec, None).unwrap().model_id(), expected);
            }
        }
    }

    #[test]
    fn single_model_needs_exactly_one_bundle() {
        let dirs = ["x/a", "x/b"].map(PathBuf::from);
        assert_eq!(single_bundle(&dirs[..1]).unwrap(), Path::new("x/a"));
        let none = single_bundle(&[]).unwrap_err().to_string();
        assert!(
            none.contains("--eot-bundle") && none.contains(&branding::key("EOT_BUNDLE_DIR")),
            "{none}"
        );
        let many = single_bundle(&dirs).unwrap_err().to_string();
        assert!(
            many.contains("exactly one --eot-bundle but got 2"),
            "{many}"
        );
    }

    #[test]
    fn expert_names_add_the_bundle_only_when_ambiguous() {
        let name = |dir: &str, count| LocalExpert::Bundle(Path::new(dir)).name(count);
        assert_eq!(name("x/a", 1), "local-eot-onnx");
        assert_eq!(name("x/a/", 2), "local-eot-onnx:a");
        assert_eq!(name("..", 2), "local-eot-onnx:..");
        assert_eq!(
            LocalExpert::Model(Decision::SmartTurn).name(2),
            "smart-turn"
        );
    }

    #[test]
    fn cascade_mode_selects_strategy() {
        let tier: Model = Arc::new(FixedSilenceDecision::new(SILENCE_MS));
        for (mode, id) in [
            (CascadeMode::WaitOnly, "W3-wait-only"),
            (CascadeMode::Any, "W3"),
        ] {
            let strategy = cascade(mode, tier.clone(), tier.clone(), Arc::new(FakeStt));
            assert_eq!(strategy.workflow_id(), id);
        }
    }
}
