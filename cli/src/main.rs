#![forbid(unsafe_code)]
mod args;
mod branding;
mod calibration;
mod eval;
mod listen;
mod output;
mod pipeline;
mod presets;
mod serve;
mod verify;

use anyhow::{Context, Result};
use args::{Cli, Command, Fixtures, Preset, Source};
use std::{fs, path::PathBuf};
use turn_adapters::SddDecisionAdapter;
use turn_eval::{
    Fixture,
    fetcher::{self, Pack},
    mixer,
};
use turn_ports::EvidenceRequirement;

fn sdd(mode: EvidenceRequirement) -> SddDecisionAdapter {
    let mut adapter = SddDecisionAdapter::new(mode);
    if let Some(root) = std::env::var_os(branding::key("SDD_ROOT")) {
        adapter.sdd_root = root.into();
    }
    adapter
}

fn model(name: &str) -> Option<PathBuf> {
    std::env::var_os(branding::key(name))
        .or_else(|| std::env::var_os(name))
        .map(PathBuf::from)
}

fn doctor() {
    let status =
        |name: &str, ready: bool| println!("{name}: {}", if ready { "ready" } else { "missing" });
    for bin in ["ffmpeg", "whisper-cli", "mlx_whisper", "bun"] {
        status(bin, which::which(bin).is_ok());
    }
    let root = sdd(EvidenceRequirement::TextOnly).sdd_root;
    status(
        &format!("SDD root {}", root.display()),
        root.join("src/cli/decide.ts").is_file(),
    );
    for key in [
        "WHISPER_MODEL_PATH",
        "SILERO_VAD_MODEL_PATH",
        "LIVEKIT_MODEL_PATH",
        "LIVEKIT_TOKENIZER_PATH",
    ] {
        status(&branding::key(key), model(key).is_some_and(|p| p.is_file()));
    }
    let audio_key = branding::key("SMART_TURN_MODEL_PATH");
    match model("SMART_TURN_MODEL_PATH") {
        Some(dir) if turn_adapters::AudioManifest::is_bundle(&dir) => {
            match turn_adapters::AudioManifest::load(&dir)
                .and_then(|m| m.verify_model(&dir).map(|()| m))
            {
                Ok(m) => println!(
                    "{audio_key}: ready ({}@{}, {}, threshold {})",
                    m.model_id, m.model_version, m.license, m.threshold
                ),
                Err(e) => println!("{audio_key}: invalid ({}: {e})", dir.display()),
            }
        }
        path => status(&audio_key, path.is_some_and(|p| p.is_file())),
    }
    let bundle_key = branding::key("EOT_BUNDLE_DIR");
    match std::env::var_os(&bundle_key).map(PathBuf::from) {
        None => status(&bundle_key, false),
        Some(dir) => match turn_adapters::EotManifest::load(&dir)
            .and_then(|m| m.verify_model(&dir).map(|()| m))
        {
            Ok(m) => println!(
                "{bundle_key}: ready ({}@{}, {}, threshold {})",
                m.model_id, m.model_version, m.license, m.threshold
            ),
            Err(e) => println!("{bundle_key}: invalid ({}: {e})", dir.display()),
        },
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .init();
    match Cli::parse_args().command {
        Command::Listen(args) => tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(listen::run(args))?,
        Command::Serve(args) => tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?
            .block_on(serve::run(args))?,
        Command::Doctor => doctor(),
        Command::Compare {
            baseline,
            candidate,
            json,
        } => output::compare(&baseline, &candidate, json)?,
        Command::Fixtures(Fixtures::Fetch {
            out,
            sources,
            limit_per_source,
        }) => {
            let client = reqwest::blocking::Client::builder().build()?;
            for source in sources {
                let pack = match source {
                    Source::Livekit => Pack::LiveKit,
                    Source::Smartturn => Pack::SmartTurn,
                    Source::Disfluency => Pack::Disfluency,
                    Source::Esc50 => Pack::Esc50,
                };
                let clips = fetcher::fetch(&client, &out, pack, limit_per_source)
                    .with_context(|| format!("fetching {pack:?}"))?;
                println!("{pack:?}: {} fixtures", clips.len());
            }
        }
        Command::Fixtures(Fixtures::Mix {
            input,
            out,
            recipe,
            preset,
        }) => {
            let clips = Fixture::discover(&input)?;
            let recipes = match recipe {
                Some(path) => vec![serde_json::from_slice(&fs::read(path)?)?],
                None => match preset.context("missing mix preset")? {
                    Preset::Standard => mixer::standard(&clips)?,
                    Preset::Extended => mixer::extended(&clips)?,
                },
            };
            for recipe in &recipes {
                mixer::mix(&out, &clips, recipe)?;
            }
            println!("Mixed {} fixtures", recipes.len());
        }
        Command::Eval(args) => tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(eval::run(args))?,
        Command::Calibrate { report, out } => calibration::fit(&report, &out)?,
        Command::VerifyBundle {
            bundle,
            parity_fixture,
        } => tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(verify::run(&bundle, &parity_fixture))?,
        Command::Inspect {
            report,
            only_failures,
            category,
            sweep_pareto,
        } => {
            output::inspect(
                serde_json::from_slice(&fs::read(report)?)?,
                only_failures,
                category,
                sweep_pareto,
            )?;
        }
    }
    Ok(())
}
