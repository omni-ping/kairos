use crate::branding::*;
use clap::{
    Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum,
    builder::NonEmptyStringValueParser, parser::ValueSource,
};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name=APP_NAME, about=APP_TAGLINE, version)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

const PRESET_CONFLICT_ARGS: &[(&str, &str)] = &[
    ("workflow", "--workflow"),
    ("decision", "--decision"),
    ("policy", "--policy"),
    ("policy_config", "--policy-config"),
    ("combiner_config", "--combiner-config"),
    ("ensemble_weights", "--ensemble-weights"),
    ("hybrid_text", "--hybrid-text"),
    ("eot_bundle", "--eot-bundle"),
    ("audio_bundle", "--audio-bundle"),
    ("turnnet_bundle", "--turnnet-bundle"),
    ("calibration", "--calibration"),
];

impl Cli {
    fn build_command() -> clap::Command {
        let eot_env = key("EOT_BUNDLE_DIR");
        let models_env = key("MODELS_DIR");
        let append_env = |arg: clap::Arg, env_var: &str| -> clap::Arg {
            let base = arg.get_help().map(|h| h.to_string()).unwrap_or_default();
            let help = if base.is_empty() {
                format!("[env: {env_var}]")
            } else {
                format!("{base} [env: {env_var}]")
            };
            arg.help(help)
        };
        let live_help = |sub: clap::Command| {
            sub.mut_arg("models_dir", |a| append_env(a, &models_env))
                .mut_arg("eot_bundle", |a| append_env(a, &eot_env))
        };
        Self::command()
            .mut_subcommand("listen", live_help)
            .mut_subcommand("serve", live_help)
            .mut_subcommand("eval", |sub| {
                sub.mut_arg("eot_bundle", |a| append_env(a, &eot_env))
            })
    }

    pub fn parse_args() -> Self {
        let mut cmd = Self::build_command();
        let matches = cmd.get_matches_mut();
        let mut cli = Self::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
        if let Err(e) = cli.record_arg_sources(&matches, &mut cmd) {
            e.exit();
        }
        cli
    }

    #[cfg(test)]
    pub fn try_parse_from_args<I, T>(itr: I) -> Result<Self, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<std::ffi::OsString> + Clone,
    {
        let mut cmd = Self::build_command();
        let matches = cmd.try_get_matches_from_mut(itr)?;
        let mut cli = Self::from_arg_matches(&matches)?;
        cli.record_arg_sources(&matches, &mut cmd)?;
        Ok(cli)
    }

    fn record_arg_sources(
        &mut self,
        matches: &clap::ArgMatches,
        cmd: &mut clap::Command,
    ) -> Result<(), clap::Error> {
        let env_path = |name: &str| {
            std::env::var_os(key(name))
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        };
        let eot_env_path = |cmd: &mut clap::Command| -> Result<Option<PathBuf>, clap::Error> {
            let var = key("EOT_BUNDLE_DIR");
            match std::env::var_os(&var) {
                None => Ok(None),
                Some(v) if v.is_empty() => Err(cmd.error(
                    clap::error::ErrorKind::InvalidValue,
                    format!("a value is required for {var} but none was supplied"),
                )),
                Some(v) => Ok(Some(PathBuf::from(v))),
            }
        };
        match (&mut self.command, matches.subcommand()) {
            (Command::Listen(Listen { live: listen, .. }), Some(("listen", sub)))
            | (Command::Serve(Serve { live: listen, .. }), Some(("serve", sub))) => {
                listen.explicit_preset_conflicts = PRESET_CONFLICT_ARGS
                    .iter()
                    .filter_map(|&(id, flag)| {
                        (sub.value_source(id) == Some(ValueSource::CommandLine)).then_some(flag)
                    })
                    .collect();
                listen.explicit_models_dir =
                    sub.value_source("models_dir") == Some(ValueSource::CommandLine);
                if listen.models_dir.is_none() {
                    listen.models_dir = env_path("MODELS_DIR");
                }
                if matches!(matches.subcommand_name(), Some("serve"))
                    && listen.preset.is_none()
                    && listen.decision.is_none()
                {
                    if listen.models.turnnet_bundle.is_some() {
                        listen.decision = Some(Decision::TurnNetOnnx);
                    } else if listen.explicit_preset_conflicts.is_empty() {
                        listen.preset = Some(ListenPreset::Assistant);
                    }
                }
                if listen.preset.is_none()
                    && sub.value_source("eot_bundle") != Some(ValueSource::CommandLine)
                    && let Some(dir) = eot_env_path(cmd)?
                {
                    listen.models.eot_bundle.push(dir);
                }
            }
            (Command::Eval(eval), Some(("eval", sub))) => {
                if sub.value_source("eot_bundle") != Some(ValueSource::CommandLine)
                    && let Some(dir) = eot_env_path(cmd)?
                {
                    eval.models.eot_bundle.push(dir);
                }
            }
            _ => {}
        }
        Ok(())
    }
}

#[derive(Subcommand)]
pub enum Command {
    /// Listen to a microphone or replay a WAV until EOF or Ctrl-C.
    Listen(Listen),
    /// Serve live voice sessions over WebSocket (defaults to the assistant preset).
    Serve(Serve),
    /// Fetch and mix real audio fixtures.
    #[command(subcommand)]
    Fixtures(Fixtures),
    /// Replay audio and compare workflows.
    Eval(Eval),
    /// Fit per-model temperatures from an evaluation report.
    Calibrate {
        report: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Review checkpoints or sweep recorded probabilities offline.
    Inspect {
        report: PathBuf,
        #[arg(long)]
        only_failures: bool,
        #[arg(long)]
        category: Option<String>,
        #[arg(long)]
        sweep_pareto: bool,
    },
    /// Compare a candidate eval report against a baseline on their common cases.
    Compare {
        /// Report JSON holding exactly one evaluated cell.
        baseline: PathBuf,
        /// Report JSON holding exactly one evaluated cell.
        candidate: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Check executables and model paths.
    Doctor,
    /// Check a local EOT or audio bundle against a golden Python parity fixture.
    VerifyBundle {
        #[arg(long, value_name = "dir")]
        bundle: PathBuf,
        #[arg(long, value_name = "path")]
        parity_fixture: PathBuf,
    },
}

#[derive(Subcommand)]
pub enum Fixtures {
    Fetch {
        #[arg(long, default_value = "./fixtures/real")]
        out: PathBuf,
        #[arg(
            long,
            value_delimiter = ',',
            default_value = "livekit,smartturn,disfluency,esc50"
        )]
        sources: Vec<Source>,
        #[arg(long, default_value_t = 8)]
        limit_per_source: usize,
    },
    Mix {
        #[arg(long = "in")]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, required_unless_present = "recipe", conflicts_with = "recipe")]
        preset: Option<Preset>,
        #[arg(long)]
        recipe: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ListenPreset {
    Phone,
    Assistant,
    Glasses,
}

impl ListenPreset {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Phone => "phone",
            Self::Assistant => "assistant",
            Self::Glasses => "glasses",
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Preset {
    Standard,
    Extended,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum PromptVersion {
    V1,
    V2,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Source {
    Livekit,
    Smartturn,
    Disfluency,
    Esc50,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ReplayMode {
    /// Deliver every result at its virtual deadline (leaderboard-compatible).
    Instant,
    /// Delay each result by the latency its primary predictions recorded.
    RecordedLatency,
    /// Delay each result by --replay-latency-ms.
    FixedLatency,
}
#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
pub enum Stt {
    WhisperCli,
    MlxWhisper,
    WarmMlx,
    Fake,
}
#[derive(Clone, Copy, ValueEnum)]
pub enum Vad {
    Energy,
    Silero,
}
#[derive(Clone, Copy, ValueEnum, PartialEq)]
pub enum Workflow {
    W0,
    W1,
    W2,
    W3,
    W4,
    /// Fuse SDD audio and text decisions as one ensemble.
    W4Dual,
    /// Fuse a local text EOT model, SmartTurn and a Gemini or SDD decision.
    W5Hybrid,
    Shadow,
}
#[derive(Clone, Copy, ValueEnum, PartialEq, Debug)]
pub enum Decision {
    Fixed,
    SddText,
    SddAudio,
    SddMultimodal,
    SmartTurn,
    LivekitOnnx,
    /// Local manifest-driven EOT bundle (--eot-bundle).
    LocalEotOnnx,
    /// Unified local multimodal TurnNet bundle (--turnnet-bundle).
    TurnNetOnnx,
    GeminiDirectText,
    GeminiDirectAudio,
    GeminiDirectMultimodal,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum ThinkingLevel {
    None,
    Minimal,
    Low,
    Medium,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum CascadeTier1 {
    SmartTurn,
    Livekit,
    LocalEot,
}

impl CascadeTier1 {
    pub fn decision(self) -> Decision {
        match self {
            Self::SmartTurn => Decision::SmartTurn,
            Self::Livekit => Decision::LivekitOnnx,
            Self::LocalEot => Decision::LocalEotOnnx,
        }
    }
}

/// Text expert in the W5 hybrid ensemble.
#[derive(Clone, Copy, ValueEnum, PartialEq, Debug)]
pub enum HybridText {
    LocalEot,
    Livekit,
}

impl HybridText {
    pub fn decision(self) -> Decision {
        match self {
            Self::LocalEot => Decision::LocalEotOnnx,
            Self::Livekit => Decision::LivekitOnnx,
        }
    }
}

/// W5 member weights in text, audio, cloud order. Zero disables an expert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnsembleWeights(pub [f64; 3]);

fn ensemble_weights(s: &str) -> Result<EnsembleWeights, String> {
    let values = s
        .split(',')
        .map(|v| v.trim().parse::<f64>().map_err(|e| format!("{v:?}: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    let weights: [f64; 3] = values
        .try_into()
        .map_err(|_| "expected three weights: w_text,w_audio,w_cloud".to_owned())?;
    if weights.iter().any(|w| !w.is_finite() || *w < 0.) {
        return Err("weights must be finite and nonnegative".into());
    }
    if weights.iter().all(|w| *w == 0.) {
        return Err("at least one weight must be positive".into());
    }
    Ok(EnsembleWeights(weights))
}

#[derive(Clone, Args)]
pub struct ModelArgs {
    #[arg(long, default_value = "gemini-2.5-flash", value_name = "id")]
    pub gemini_model: String,
    /// Direct Gemini defaults to none for 2.5, minimal for 3.5 and low otherwise.
    #[arg(long)]
    pub thinking_level: Option<ThinkingLevel>,
    #[arg(long, default_value = "smart-turn")]
    pub cascade_tier1: CascadeTier1,
    /// Local EOT bundle directory containing eot_manifest.json. Repeat to give W5
    /// several text experts sharing w_text equally. Flags replace the environment.
    #[arg(
        long,
        value_name = "dir",
        action = clap::ArgAction::Append
    )]
    pub eot_bundle: Vec<PathBuf>,
    /// Local audio bundle directory containing audio_manifest.json, used wherever
    /// smart-turn runs. Overrides the Smart Turn model path variable, which may also
    /// name such a directory.
    #[arg(long, value_name = "dir")]
    pub audio_bundle: Option<PathBuf>,
    /// Unified local multimodal TurnNet bundle directory containing turnnet_manifest.json.
    #[arg(long, value_name = "dir")]
    pub turnnet_bundle: Option<PathBuf>,
    /// W5 text expert. Defaults to local-eot with an EOT bundle, otherwise livekit.
    #[arg(long)]
    pub hybrid_text: Option<HybridText>,
    /// W5 weights as w_text,w_audio,w_cloud. Zero-weight experts are never loaded.
    #[arg(long, value_parser = ensemble_weights, value_name = "w_text,w_audio,w_cloud")]
    pub ensemble_weights: Option<EnsembleWeights>,
    /// Fuse W5 members with a MetaCombiner JSON config instead of pooling.
    /// Needs one member weight per active expert: each EOT bundle, audio, cloud.
    #[arg(long, value_name = "path")]
    pub combiner_config: Option<PathBuf>,
}

impl ModelArgs {
    pub fn hybrid_text(&self) -> HybridText {
        self.hybrid_text.unwrap_or(if self.eot_bundle.is_empty() {
            HybridText::Livekit
        } else {
            HybridText::LocalEot
        })
    }
    /// Hybrid-only flags the user set explicitly.
    pub fn hybrid_flags(&self) -> Vec<&'static str> {
        [
            (self.hybrid_text.is_some(), "--hybrid-text"),
            (self.ensemble_weights.is_some(), "--ensemble-weights"),
            (self.combiner_config.is_some(), "--combiner-config"),
        ]
        .into_iter()
        .filter_map(|(set, flag)| set.then_some(flag))
        .collect()
    }
}
#[derive(Clone, Copy, ValueEnum, PartialEq)]
pub enum Policy {
    Fixed,
    Hazard,
    Cost,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum CascadeMode {
    WaitOnly,
    Any,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum QuestionMode {
    Single,
    MultiBool,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Transport {
    Cli,
    Bridge,
}

#[derive(Args)]
pub struct Serve {
    #[arg(long, default_value = "127.0.0.1:8192")]
    pub listen: std::net::SocketAddr,
    /// Permit binding to non-loopback addresses.
    #[arg(long)]
    pub allow_lan: bool,
    /// Default silent preparation time (adaptive presets choose their own window).
    #[arg(long, default_value_t = 300)]
    pub prepare_window_ms: u64,
    #[command(flatten)]
    pub live: Live,
}

#[derive(Args)]
pub struct Listen {
    #[command(flatten)]
    pub live: Live,
    /// Exact microphone input name (system default if omitted).
    #[arg(long, conflicts_with = "from_wav")]
    pub device: Option<String>,
    /// Use a 16 kHz mono PCM16 WAV instead of a microphone.
    #[arg(long)]
    pub from_wav: Option<PathBuf>,
    /// Pace WAV playback at capture speed.
    #[arg(long, requires = "from_wav")]
    pub realtime: bool,
    /// Save audio.wav and case.json in a unique session subdirectory.
    #[arg(long)]
    pub record_dir: Option<PathBuf>,
    /// Stream newline-delimited JSON to stdout instead of the terminal HUD.
    #[arg(long)]
    pub json_events: bool,
    /// Ring the terminal bell when a turn commits. Silent with --json-events.
    #[arg(long)]
    pub beep: bool,
}

impl std::ops::Deref for Listen {
    type Target = Live;
    fn deref(&self) -> &Live {
        &self.live
    }
}

#[derive(Args)]
pub struct Live {
    /// Launch a calibrated local 3-way stack (phone, assistant, or glasses).
    #[arg(long)]
    pub preset: Option<ListenPreset>,
    /// Root directory containing local model bundles and silero_vad.onnx (applies to --preset only).
    #[arg(long, value_name = "dir")]
    pub models_dir: Option<PathBuf>,
    /// Start transcription as soon as speech stops for workflows that use evaluation STT.
    #[arg(long)]
    pub eager_stt: bool,
    /// Choose w0, w1, w2, w3, w4, w4-dual or w5-hybrid.
    #[arg(long, default_value="w4", value_parser=listen_workflow)]
    pub workflow: Workflow,
    #[arg(long, default_value = "warm-mlx")]
    pub stt: Stt,
    /// Whisper model: a Hugging Face repository or directory for warm-mlx and mlx-whisper,
    /// or a GGML file for whisper-cli, where it overrides the environment. With --preset,
    /// warm-mlx defaults to a small English model.
    #[arg(long, value_name = "model", value_parser = NonEmptyStringValueParser::new())]
    pub stt_model: Option<String>,
    /// Language code for every transcription. Defaults to en with --preset, and is
    /// otherwise detected. With --preset and warm-mlx, any other language also needs a
    /// multilingual --stt-model.
    #[arg(long, value_name = "lang", value_parser = NonEmptyStringValueParser::new())]
    pub stt_language: Option<String>,
    #[arg(long, default_value = "silero")]
    pub vad: Vad,
    /// Select a compatible model. W4-dual always combines SDD audio and text.
    #[arg(long)]
    pub decision: Option<Decision>,
    /// W0 requires fixed silence. Inference workflows use cost or hazard.
    #[arg(
        long,
        default_value = "cost",
        default_value_if("workflow", "w0", "fixed")
    )]
    pub policy: Policy,
    /// Validated ExpectedCostPolicy or HazardLadderPolicy JSON.
    #[arg(long, value_name = "path", conflicts_with = "policy")]
    pub policy_config: Option<PathBuf>,
    #[arg(long, default_value = "v2")]
    pub prompt_version: PromptVersion,
    #[command(flatten)]
    pub models: ModelArgs,
    #[arg(long, default_value = "single")]
    pub question_mode: QuestionMode,
    #[arg(long, default_value_t = 5000)]
    pub audio_tail_ms: u64,
    #[arg(long, default_value = "bridge")]
    pub sdd_transport: Transport,
    #[arg(long)]
    pub calibration: Option<PathBuf>,
    /// Default Whisper prompt for every transcription (e.g., to preserve hesitation fillers like "Um, uh...").
    #[arg(long, value_name = "text")]
    pub whisper_prompt: Option<String>,
    /// Conflicting flags passed explicitly on the command line (excludes defaults and env vars).
    #[arg(skip)]
    pub explicit_preset_conflicts: Vec<&'static str>,
    /// Whether --models-dir was passed explicitly on the command line (excludes env vars).
    #[arg(skip)]
    pub explicit_models_dir: bool,
}

impl Live {
    pub fn validate_preset_conflicts(&self) -> anyhow::Result<()> {
        let Some(preset) = self.preset else {
            anyhow::ensure!(!self.explicit_models_dir, "--models-dir requires --preset");
            return Ok(());
        };
        let mut conflicts = self.explicit_preset_conflicts.clone();
        for (present, flag) in [
            (self.decision.is_some(), "--decision"),
            (self.policy_config.is_some(), "--policy-config"),
            (self.models.combiner_config.is_some(), "--combiner-config"),
            (self.models.ensemble_weights.is_some(), "--ensemble-weights"),
            (self.models.hybrid_text.is_some(), "--hybrid-text"),
            (self.models.audio_bundle.is_some(), "--audio-bundle"),
            (self.models.turnnet_bundle.is_some(), "--turnnet-bundle"),
            (self.calibration.is_some(), "--calibration"),
        ] {
            if present && !conflicts.contains(&flag) {
                conflicts.push(flag);
            }
        }
        anyhow::ensure!(
            conflicts.is_empty(),
            "--preset {} cannot be combined with explicit {}",
            preset.as_str(),
            conflicts.join(", ")
        );
        Ok(())
    }
}

fn listen_workflow(s: &str) -> Result<Workflow, String> {
    match Workflow::from_str(s, false) {
        Ok(w) if w != Workflow::Shadow => Ok(w),
        _ => Err("expected w0, w1, w2, w3, w4, w4-dual or w5-hybrid".into()),
    }
}

#[derive(Args)]
pub struct Eval {
    /// Start transcription as soon as speech stops for workflows that use evaluation STT.
    #[arg(long)]
    pub eager_stt: bool,
    #[arg(long,required=true,num_args=1..,value_delimiter=',')]
    pub fixtures: Vec<PathBuf>,
    #[arg(long, value_delimiter = ',', default_value = "w0,w1")]
    pub workflows: Vec<Workflow>,
    #[arg(long, default_value = "whisper-cli")]
    pub stt: Stt,
    /// Whisper model: a Hugging Face repository or directory for warm-mlx and mlx-whisper,
    /// or a GGML file for whisper-cli, where it overrides the environment.
    #[arg(long, value_name = "model", value_parser = NonEmptyStringValueParser::new())]
    pub stt_model: Option<String>,
    /// Language code for every transcription, such as en. Detected if omitted.
    #[arg(long, value_name = "lang", value_parser = NonEmptyStringValueParser::new())]
    pub stt_language: Option<String>,
    #[arg(long,env=key("CACHE_DIR"))]
    pub cache_dir: Option<PathBuf>,
    #[arg(long, default_value = "energy")]
    pub vad: Vad,
    /// Repeat for comparisons. Shadow uses the first decision as primary.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "fixed",
        default_value_if("workflows", "w5-hybrid", "gemini-direct-multimodal")
    )]
    pub decision: Vec<Decision>,
    /// W0 always uses fixed silence. Inference workflows default to hazard.
    #[arg(long)]
    pub policy: Option<Policy>,
    /// Validated ExpectedCostPolicy or HazardLadderPolicy JSON for inference workflows.
    #[arg(long, value_name = "path", conflicts_with = "policy")]
    pub policy_config: Option<PathBuf>,
    /// Which confident W3 tier-one actions may skip tier two.
    #[arg(long, default_value = "wait-only")]
    pub cascade_mode: CascadeMode,
    #[command(flatten)]
    pub models: ModelArgs,
    #[arg(long, default_value = "single")]
    pub question_mode: QuestionMode,
    /// SDD single-choice prompt.
    #[arg(long, default_value = "v1")]
    pub prompt_version: PromptVersion,
    /// JSON profile or map keyed by model_id@version:modality or model_id.
    #[arg(long)]
    pub calibration: Option<PathBuf>,
    /// Maximum audio duration sent to SDD or Gemini per request.
    #[arg(long, default_value_t = 5000)]
    pub audio_tail_ms: u64,
    #[arg(long, default_value = "cli")]
    pub sdd_transport: Transport,
    /// Estimate SDD costs locally, simulating WAIT at each SDD call.
    #[arg(long)]
    pub dry_run: bool,
    #[arg(long)]
    pub out: Option<PathBuf>,
    #[arg(long)]
    pub json: bool,
    /// Stream every pipeline-replayed decision checkpoint to a JSONL file.
    #[arg(long, value_name = "path")]
    pub dump_checkpoints: Option<PathBuf>,
    /// How inference results reach the turn policy during replay.
    #[arg(long, default_value = "instant")]
    pub replay_mode: ReplayMode,
    /// Result delivery delay; requires --replay-mode fixed-latency.
    #[arg(
        long,
        value_name = "ms",
        required_if_eq("replay_mode", "fixed-latency")
    )]
    pub replay_latency_ms: Option<u64>,
    /// Revocable prepare window before each commit becomes audible; 0 disables it.
    #[arg(long, value_name = "ms", default_value_t = 0)]
    pub prepare_window_ms: u64,
    /// Default Whisper prompt for every transcription that does not set one.
    #[arg(long, value_name = "text")]
    pub whisper_prompt: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn listen_options() {
        let parse = |s: &str| {
            Cli::try_parse_from([APP_NAME, "listen"].into_iter().chain(s.split_whitespace()))
        };
        let Command::Listen(a) = parse("").unwrap().command else {
            unreachable!()
        };
        assert!(!a.eager_stt && !a.beep);
        assert_eq!(
            (a.stt_model.as_deref(), a.stt_language.as_deref()),
            (None, None)
        );
        assert!(matches!(a.workflow, Workflow::W4));
        assert!(matches!(a.stt, Stt::WarmMlx));
        assert!(matches!(a.vad, Vad::Silero));
        assert!(matches!(a.policy, Policy::Cost));
        assert!(matches!(a.prompt_version, PromptVersion::V2));
        assert!(matches!(a.sdd_transport, Transport::Bridge));
        assert_eq!(a.audio_tail_ms, 5000);
        let Command::Listen(a) = parse("--eager-stt --from-wav a.wav --realtime --workflow w4-dual --stt mlx-whisper --vad energy --policy hazard --prompt-version v1 --question-mode multi-bool --audio-tail-ms 250 --sdd-transport cli --calibration c.json --record-dir out --json-events").unwrap().command else { unreachable!() };
        assert!(a.eager_stt);
        assert!(a.realtime && a.json_events);
        assert!(matches!(a.workflow, Workflow::W4Dual));
        assert_eq!(a.audio_tail_ms, 250);
        assert!(matches!(a.question_mode, QuestionMode::MultiBool));
        parse("--device BuiltIn --workflow w2 --decision smart-turn").unwrap();
        for invalid in [
            "--workflow shadow",
            "--realtime",
            "--device mic --from-wav a.wav",
            "--policy unknown",
            "--stt-model",
            "--stt-model=",
            "--stt-language=",
        ] {
            assert!(parse(invalid).is_err());
        }
    }

    #[test]
    fn eval_options() {
        let parse = |flags: &str| {
            let cli = Cli::try_parse_from(
                [APP_NAME, "eval", "--fixtures", "a"]
                    .into_iter()
                    .chain(flags.split_whitespace()),
            )
            .unwrap();
            let Command::Eval(args) = cli.command else {
                unreachable!()
            };
            args
        };
        let defaults = parse("");
        assert_eq!(defaults.models.gemini_model, "gemini-2.5-flash");
        assert!(defaults.models.thinking_level.is_none());
        assert!(defaults.models.audio_bundle.is_none());
        assert_eq!(
            parse("--audio-bundle a").models.audio_bundle,
            Some(PathBuf::from("a"))
        );
        assert!(matches!(
            defaults.models.cascade_tier1,
            CascadeTier1::SmartTurn
        ));
        let hybrid = parse(
            "--workflows w5-hybrid --gemini-model gemini-3.5-flash --thinking-level medium --cascade-tier1 livekit",
        );
        assert!(matches!(hybrid.workflows.as_slice(), [Workflow::W5Hybrid]));
        assert_eq!(hybrid.models.gemini_model, "gemini-3.5-flash");
        assert!(matches!(
            hybrid.models.thinking_level,
            Some(ThinkingLevel::Medium)
        ));
        assert!(matches!(hybrid.models.cascade_tier1, CascadeTier1::Livekit));
        let all = parse(
            "--decision livekit-onnx,gemini-direct-text,gemini-direct-audio,gemini-direct-multimodal",
        );
        assert!(matches!(
            all.decision.as_slice(),
            [
                Decision::LivekitOnnx,
                Decision::GeminiDirectText,
                Decision::GeminiDirectAudio,
                Decision::GeminiDirectMultimodal
            ]
        ));
        assert!(matches!(defaults.prompt_version, PromptVersion::V1));
        assert!(defaults.calibration.is_none());
        let opts = parse("--prompt-version v2 --stt warm-mlx --calibration c.json");
        assert!(matches!(opts.prompt_version, PromptVersion::V2));
        assert!(matches!(opts.stt, Stt::WarmMlx));
        assert_eq!(opts.calibration, Some(PathBuf::from("c.json")));
        assert!(matches!(defaults.cascade_mode, CascadeMode::WaitOnly));
        assert!(matches!(defaults.question_mode, QuestionMode::Single));
        assert_eq!(defaults.audio_tail_ms, 5000);
        assert!(matches!(defaults.sdd_transport, Transport::Cli));

        let custom = parse(
            "--workflows w4-dual --cascade-mode any --question-mode multi-bool --audio-tail-ms 123 --sdd-transport bridge",
        );
        assert!(matches!(custom.workflows.as_slice(), [Workflow::W4Dual]));
        assert!(matches!(custom.cascade_mode, CascadeMode::Any));
        assert!(matches!(custom.question_mode, QuestionMode::MultiBool));
        assert_eq!(custom.audio_tail_ms, 123);
        assert!(matches!(custom.sdd_transport, Transport::Bridge));

        assert_eq!(defaults.replay_mode, ReplayMode::Instant);
        assert_eq!(
            (defaults.replay_latency_ms, defaults.prepare_window_ms),
            (None, 0)
        );
        assert!(defaults.whisper_prompt.is_none());
        assert_eq!((defaults.stt_model, defaults.stt_language), (None, None));
        let stt = parse("--stt warm-mlx --stt-model org/model --stt-language de");
        assert_eq!(stt.stt_model.as_deref(), Some("org/model"));
        assert_eq!(stt.stt_language.as_deref(), Some("de"));
        let replay = parse(
            "--replay-mode fixed-latency --replay-latency-ms 250 --prepare-window-ms 300 --whisper-prompt hotel",
        );
        assert_eq!(replay.replay_mode, ReplayMode::FixedLatency);
        assert_eq!(
            (replay.replay_latency_ms, replay.prepare_window_ms),
            (Some(250), 300)
        );
        assert_eq!(replay.whisper_prompt.as_deref(), Some("hotel"));
        assert_eq!(
            parse("--replay-mode recorded-latency").replay_mode,
            ReplayMode::RecordedLatency
        );
    }

    #[test]
    fn parse_commands() {
        assert_eq!(Cli::command().get_name(), APP_NAME);
        let parse =
            |s: &str| Cli::try_parse_from(std::iter::once(APP_NAME).chain(s.split_whitespace()));
        for s in [
            "fixtures fetch --sources smartturn,esc50 --limit-per-source 1",
            "fixtures mix --in a --out b --preset standard",
            "fixtures mix --in a --out b --preset extended",
            "calibrate r.json --out c.json",
            "eval --fixtures a --prompt-version v1",
            "fixtures mix --in a --out b --recipe mix.json",
            "eval --fixtures a b --fixtures c --workflows w1,shadow --decision fixed --decision sdd-text --dry-run",
            "inspect r.json --only-failures --category x --sweep-pareto",
            "doctor",
            "verify-bundle --bundle b --parity-fixture p.json",
            "eval --fixtures a --workflows w3 --cascade-tier1 local-eot --decision sdd-multimodal",
            "eval --fixtures a --workflows w1 --decision local-eot-onnx --eot-bundle b",
            "eval --fixtures a --workflows w5-hybrid --eot-bundle b --eot-bundle c",
            "listen --workflow w5-hybrid --eot-bundle b --eot-bundle c",
            "listen --workflow w2 --decision smart-turn --audio-bundle a",
            "eval --fixtures a --policy-config p.json --dump-checkpoints c.jsonl",
            "eval --fixtures a --replay-mode recorded-latency --prepare-window-ms 300",
            "compare a.json b.json",
            "compare a.json b.json --json",
            "listen --workflow w5-hybrid --hybrid-text local-eot --ensemble-weights 1,0,1 --combiner-config c.json --policy-config p.json",
        ] {
            parse(s).unwrap();
        }
        for s in [
            "fixtures mix --in a --out b",
            "fixtures mix --in a --out b --preset standard --recipe x",
            "eval --fixtures a --vad unknown",
            "eval --fixtures a --prompt-version v3",
            "fixtures mix --in a --out b --preset unknown",
            "calibrate r.json",
            "eval --fixtures a --cascade-mode never",
            "eval --fixtures a --thinking-level high",
            "eval --fixtures a --cascade-tier1 fixed",
            "eval --fixtures a --question-mode multiple",
            "eval --fixtures a --audio-tail-ms -1",
            "eval --fixtures a --sdd-transport http",
            "verify-bundle --bundle b",
            "verify-bundle --parity-fixture p.json",
            "eval --fixtures a --policy cost --policy-config p.json",
            "listen --policy hazard --policy-config p.json",
            "eval --fixtures a --hybrid-text smart-turn",
            "eval --fixtures a --eot-bundle",
            "eval --fixtures a --eot-bundle b c",
            "listen --eot-bundle b c",
            "eval --fixtures a --audio-bundle",
            "eval --fixtures a --audio-bundle b --audio-bundle c",
            "eval --fixtures a --ensemble-weights 1,1",
            "eval --fixtures a --ensemble-weights 1,1,1,1",
            "eval --fixtures a --ensemble-weights 1,-1,1",
            "eval --fixtures a --ensemble-weights 0,0,0",
            "eval --fixtures a --ensemble-weights 1,nan,1",
            "eval --fixtures a --ensemble-weights 1,x,1",
            "eval --fixtures a --replay-mode fixed-latency",
            "eval --fixtures a --replay-mode slow",
            "eval --fixtures a --prepare-window-ms -5",
            "compare a.json",
        ] {
            assert!(parse(s).is_err());
        }
    }

    #[test]
    fn hybrid_text_follows_bundle_and_weights_parse() {
        let parse = |flags: &str| {
            let cli = Cli::try_parse_from(
                [
                    APP_NAME,
                    "eval",
                    "--fixtures",
                    "a",
                    "--workflows",
                    "w5-hybrid",
                ]
                .into_iter()
                .chain(flags.split_whitespace()),
            )
            .unwrap();
            let Command::Eval(args) = cli.command else {
                unreachable!()
            };
            args
        };
        // Environment-driven defaults are covered by the integration tests.
        if std::env::var_os(key("EOT_BUNDLE_DIR")).is_none() {
            let legacy = parse("");
            assert_eq!(legacy.models.hybrid_text(), HybridText::Livekit);
            assert!(legacy.models.hybrid_flags().is_empty());
        }
        let local = parse("--eot-bundle b");
        assert_eq!(local.models.hybrid_text(), HybridText::LocalEot);
        assert!(local.models.hybrid_flags().is_empty());
        assert_eq!(local.models.eot_bundle, [PathBuf::from("b")]);
        let many = parse("--eot-bundle b --eot-bundle a,c --eot-bundle b");
        // Order is kept, and commas stay part of the path.
        assert_eq!(many.models.eot_bundle, ["b", "a,c", "b"].map(PathBuf::from));
        assert_eq!(many.models.hybrid_text(), HybridText::LocalEot);
        let forced = parse("--eot-bundle b --hybrid-text livekit --ensemble-weights 0.5,0,2");
        assert_eq!(forced.models.hybrid_text(), HybridText::Livekit);
        assert_eq!(
            forced.models.ensemble_weights,
            Some(EnsembleWeights([0.5, 0., 2.]))
        );
        assert_eq!(
            forced.models.hybrid_flags(),
            ["--hybrid-text", "--ensemble-weights"]
        );
        assert_eq!(HybridText::LocalEot.decision(), Decision::LocalEotOnnx);
        assert_eq!(CascadeTier1::LocalEot.decision(), Decision::LocalEotOnnx);
    }

    #[test]
    fn listen_preset_parsing_and_conflict_detection() {
        let parse = |s: &str| {
            let cli = Cli::try_parse_from_args(
                [APP_NAME, "listen"].into_iter().chain(s.split_whitespace()),
            )
            .unwrap();
            let Command::Listen(args) = cli.command else {
                unreachable!()
            };
            args
        };

        for (flag, expected) in [
            ("phone", ListenPreset::Phone),
            ("assistant", ListenPreset::Assistant),
            ("glasses", ListenPreset::Glasses),
        ] {
            let a = parse(&format!("--preset {flag}"));
            assert_eq!(a.preset, Some(expected));
            assert!(a.validate_preset_conflicts().is_ok());
            assert!(matches!(a.stt, Stt::WarmMlx));
            assert!(matches!(a.vad, Vad::Silero));
        }

        // Composable flags are accepted cleanly with --preset.
        let composed = parse(
            "--preset assistant --models-dir /tmp/models --from-wav a.wav --realtime --stt fake --vad energy --eager-stt --record-dir out --json-events",
        );
        assert_eq!(composed.preset, Some(ListenPreset::Assistant));
        assert_eq!(composed.models_dir, Some(PathBuf::from("/tmp/models")));
        assert!(composed.realtime && composed.eager_stt && composed.json_events);
        assert!(composed.validate_preset_conflicts().is_ok());

        let with_device = parse("--preset glasses --device BuiltIn");
        assert_eq!(with_device.device.as_deref(), Some("BuiltIn"));
        assert!(with_device.validate_preset_conflicts().is_ok());

        let stt = parse("--preset phone --stt-model org/model --stt-language de --beep");
        assert_eq!(stt.stt_model.as_deref(), Some("org/model"));
        assert_eq!(stt.stt_language.as_deref(), Some("de"));
        assert!(stt.beep);
        assert!(stt.validate_preset_conflicts().is_ok());

        // Explicit --models-dir without --preset is rejected.
        let models_without_preset = parse("--models-dir /tmp/models");
        assert!(models_without_preset.explicit_models_dir);
        let err = models_without_preset
            .validate_preset_conflicts()
            .unwrap_err()
            .to_string();
        assert!(err.contains("--models-dir requires --preset"), "{err}");

        // Explicit empty --eot-bundle "" is still rejected by clap.
        assert!(Cli::try_parse_from_args([APP_NAME, "listen", "--eot-bundle", ""]).is_err());

        // Every explicit conflicting flag must be rejected, including values matching defaults.
        for (extra, expected_flag) in [
            ("--workflow w4", "--workflow"),
            ("--workflow w5-hybrid", "--workflow"),
            ("--decision local-eot-onnx", "--decision"),
            ("--policy cost", "--policy"),
            ("--policy hazard", "--policy"),
            ("--policy-config p.json", "--policy-config"),
            ("--combiner-config c.json", "--combiner-config"),
            ("--ensemble-weights 1,1,0", "--ensemble-weights"),
            ("--hybrid-text local-eot", "--hybrid-text"),
            ("--eot-bundle b", "--eot-bundle"),
            ("--audio-bundle a", "--audio-bundle"),
            ("--calibration cal.json", "--calibration"),
        ] {
            let a = parse(&format!("--preset phone {extra}"));
            let err = a.validate_preset_conflicts().unwrap_err().to_string();
            assert!(
                err.contains("--preset phone") && err.contains(expected_flag),
                "{extra}: {err}"
            );
        }
    }
}
