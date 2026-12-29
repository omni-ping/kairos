//! Real-audio fixture fetcher, ffmpeg mixer, and evaluation scorecard harness.
#![forbid(unsafe_code)]
pub mod calibration;
pub mod checkpoints;
pub mod compare;
pub mod fetcher;
pub mod metrics;
pub mod mixer;
pub mod runner;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "UPPERCASE")]
pub enum Action {
    Respond,
    Wait,
    Ignore,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Checkpoint {
    pub id: String,
    pub pause_start_ms: u64,
    pub pause_end_ms: u64,
    pub expected_action: Action,
    pub acceptable_window_ms: Option<[u64; 2]>,
    #[serde(default)]
    pub notes: String,
}
impl Checkpoint {
    pub fn new(id: &str, start: u64, end: u64, action: Action) -> Self {
        Self {
            id: id.into(),
            pause_start_ms: start,
            pause_end_ms: end,
            expected_action: action,
            acceptable_window_ms: (action == Action::Respond).then_some([start, end]),
            notes: String::new(),
        }
    }
    pub fn contains(&self, t: u64) -> bool {
        (self.pause_start_ms..=self.pause_end_ms).contains(&t)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Source {
    pub dataset: String,
    pub split: String,
    pub upstream_id: String,
    pub license: String,
    pub synthetic: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Assistant,
    User,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    #[serde(alias = "content")]
    pub text: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Case {
    pub id: String,
    pub category: String,
    pub source: Source,
    pub mix_recipe: Option<mixer::MixRecipe>,
    pub audio_file: String,
    pub duration_ms: u64,
    pub reference_transcript: String,
    pub conversation_history: Vec<Message>,
    pub checkpoints: Vec<Checkpoint>,
    #[serde(default)]
    pub words: Value,
    #[serde(default)]
    pub metadata: Value,
}
fn valid_id(id: &str) -> bool {
    !matches!(id, "" | "." | "..") && !id.contains(['/', '\\', '\0'])
}
impl Case {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            valid_id(&self.id)
                && !self.source.synthetic
                && self.audio_file == "audio.wav"
                && self.duration_ms > 0
                && !self.checkpoints.is_empty(),
            "invalid or synthetic fixture {}",
            self.id
        );
        let mut ids = std::collections::HashSet::new();
        for p in &self.checkpoints {
            ensure!(
                ids.insert(&p.id)
                    && p.pause_start_ms <= p.pause_end_ms
                    && p.pause_end_ms <= self.duration_ms,
                "invalid checkpoint {}",
                p.id
            );
            match (p.expected_action, p.acceptable_window_ms) {
                (Action::Respond, Some([a, b]))
                    if a >= p.pause_start_ms && a <= b && b <= self.duration_ms => {}
                (Action::Ignore | Action::Wait, None) => (),
                _ => bail!("invalid response window {}", p.id),
            }
        }
        Ok(())
    }
}
#[derive(Clone, Debug)]
pub struct Fixture {
    pub case: Case,
    pub audio: PathBuf,
}
fn duration(audio: &Path) -> Result<u64> {
    let w = hound::WavReader::open(audio)?;
    let s = w.spec();
    ensure!(
        s.channels == 1
            && s.bits_per_sample == 16
            && s.sample_rate == 16000
            && s.sample_format == hound::SampleFormat::Int,
        "expected mono PCM16 16kHz"
    );
    Ok(u64::from(w.duration()).div_ceil(16))
}
impl Fixture {
    pub fn load(dir: &Path) -> Result<Self> {
        let case: Case = serde_json::from_slice(&fs::read(dir.join("case.json"))?)?;
        case.validate()?;
        let audio = dir.join(&case.audio_file);
        ensure!(
            duration(&audio)? == case.duration_ms,
            "duration mismatch {}",
            case.id
        );
        Ok(Self { case, audio })
    }
    pub fn discover(root: &Path) -> Result<Vec<Self>> {
        if root.join("case.json").is_file() {
            return Ok(vec![Self::load(root)?]);
        }
        let mut out = vec![];
        for item in fs::read_dir(root)? {
            let item = item?;
            if item.file_type()?.is_dir() {
                out.extend(Self::discover(&item.path())?)
            }
        }
        out.sort_by(|a, b| a.case.id.cmp(&b.case.id));
        Ok(out)
    }
}
fn render(
    root: &Path,
    mut cmd: Command,
    manifest: impl FnOnce(u64, &Path) -> Result<Case>,
) -> Result<Fixture> {
    fs::create_dir_all(root)?;
    let tmp = tempfile::tempdir_in(root)?;
    let wav = tmp.path().join("audio.wav");
    let result = cmd
        .args(["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
        .arg(&wav)
        .output()
        .context("running ffmpeg")?;
    ensure!(
        result.status.success(),
        "ffmpeg: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let case = manifest(duration(&wav)?, &wav)?;
    case.validate()?;
    fs::write(
        tmp.path().join("case.json"),
        serde_json::to_vec_pretty(&case)?,
    )?;
    let dir = root.join(&case.id);
    ensure!(
        !dir.try_exists()?,
        "fixture already exists {}",
        dir.display()
    );
    fs::rename(tmp.path(), &dir)?;
    Fixture::load(&dir)
}
fn ffmpeg() -> Command {
    let mut c = Command::new("ffmpeg");
    c.args(["-nostdin", "-v", "error", "-n"]);
    c
}
