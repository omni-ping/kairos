//! Minimal composition root for offline, fixed-silence comparisons.
use std::{path::PathBuf, sync::Arc};
use turn_eval::{
    Fixture,
    runner::{Matrix, Pipeline, run, write_report},
};

#[tokio::main(flavor = "current_thread")]
async fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let fixtures = args
        .next()
        .ok_or_else(|| anyhow::anyhow!("supply fixture directory"))?;
    let out = args
        .next()
        .ok_or_else(|| anyhow::anyhow!("supply report directory"))?;
    let matrix: Matrix = toml::from_str(
        r#"
        workflows = ["w0-fixed-silence"]
        models = ["fixed"]
        policies = ["300", "700"]
    "#,
    )?;
    let clips = Fixture::discover(&fixtures)?;
    let reports = run(&matrix, &clips, |cell| {
        Ok(Pipeline {
            workflow: Arc::new(turn_runtime::FixedSilenceWorkflow { stt: None }),
            shadows: vec![],
            policy: Box::new(turn_domain::FixedSilencePolicy {
                commit_silence_ms: cell.policy.parse()?,
            }),
            vad: Box::new(turn_adapters::EnergyVad::default()),
        })
    })
    .await?;
    print!("{}", write_report(&out, &reports)?);
    Ok(())
}
