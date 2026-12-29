//! Rust-side golden parity gate for exported EOT and audio bundles.
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, de::DeserializeOwned};
use std::{
    fs,
    io::{self, Read},
    path::{Component, Path, PathBuf},
};
use turn_adapters::{
    AudioManifest, LocalOnnxAudioDecision, LocalOnnxEotDecision, LocalOnnxTurnNetDecision,
    OpenError, TurnNetManifest, open_contained, open_regular, read_wav_pcm16_tail_from_reader,
};
use turn_domain::{ConversationRole, ConversationTurn, TurnActionDistribution};
use turn_eval::{Message, Role};

/// Spec 07 operating tolerances, used when an entry omits its own.
const MAX_LOGIT_DELTA: f64 = 0.15;
const MAX_PROB_DELTA: f64 = 0.02;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParityEntry {
    #[serde(default)]
    pub history: Vec<Message>,
    pub text: String,
    pub expected_token_ids: Vec<i64>,
    pub expected_attention_mask: Vec<i64>,
    /// Post-rescale probability, so 0.5 is the manifest threshold.
    pub expected_respond_prob: f64,
    pub expected_wait_prob: Option<f64>,
    pub expected_ignore_prob: Option<f64>,
    #[serde(default = "logit_default")]
    pub max_logit_delta: f64,
    #[serde(default = "prob_default")]
    pub max_prob_delta: f64,
}
fn logit_default() -> f64 {
    MAX_LOGIT_DELTA
}
fn prob_default() -> f64 {
    MAX_PROB_DELTA
}

/// Parity fixtures hold tens of small entries, so a larger file is a mistake.
const MAX_FIXTURE_BYTES: u64 = 16 * 1024 * 1024;
/// How far the three class probabilities of an audio entry may sum from 1.
const MAX_PROB_SUM_ERROR: f64 = 1e-6;

/// One golden audio checkpoint. Every field is required, so an exporter always states
/// the tolerances it was validated at.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioParityEntry {
    /// 16 kHz mono PCM16 WAV, relative to the fixture directory or else the bundle.
    pub audio_file: PathBuf,
    /// Sum over all 80 x 800 log-mel features.
    pub expected_feature_sum: f64,
    pub expected_respond_prob: f64,
    pub expected_wait_prob: f64,
    pub expected_ignore_prob: f64,
    pub max_feature_sum_delta: f64,
    pub max_logit_delta: f64,
    pub max_prob_delta: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurnNetParityEntry {
    pub audio_file: PathBuf,
    pub prompt: String,
    pub expected_z_ign: f64,
    pub expected_z_eot: f64,
    pub expected_respond_prob: f64,
    pub expected_wait_prob: f64,
    pub expected_ignore_prob: f64,
    pub max_logit_delta: f64,
    pub max_prob_delta: f64,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ParityFixture<T> {
    Wrapped { entries: Vec<T> },
    Bare(Vec<T>),
}

/// Read a regular file of at most `MAX_FIXTURE_BYTES` through a single open.
fn read_fixture(path: &Path) -> Result<Vec<u8>> {
    let file = match open_regular(path) {
        Ok(file) => file,
        Err(OpenError::Io(e)) => return Err(e.into()),
        Err(OpenError::NotRegular | OpenError::Escapes) => bail!("not a regular file"),
    };
    let len = file.metadata()?.len();
    read_capped(file, len)
}
/// Read at most `MAX_FIXTURE_BYTES`. `len` is the expected size, which the reader may
/// exceed because a file can grow after its size is checked.
fn read_capped(reader: impl Read, len: u64) -> Result<Vec<u8>> {
    let check = |len: u64| {
        ensure!(
            len <= MAX_FIXTURE_BYTES,
            "exceeds {MAX_FIXTURE_BYTES} bytes"
        );
        Ok(())
    };
    check(len)?;
    let mut data = Vec::new();
    let read = reader.take(MAX_FIXTURE_BYTES + 1).read_to_end(&mut data)?;
    check(u64::try_from(read)?)?;
    Ok(data)
}

fn entries<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    let data =
        read_fixture(path).with_context(|| format!("reading parity fixture {}", path.display()))?;
    let entries = match serde_json::from_slice(&data)
        .with_context(|| format!("parsing parity fixture {}", path.display()))?
    {
        ParityFixture::Wrapped { entries } | ParityFixture::Bare(entries) => entries,
    };
    ensure!(
        !entries.is_empty(),
        "parity fixture {} has no entries",
        path.display()
    );
    Ok(entries)
}

fn validate(i: usize, probabilities: [Option<f64>; 3], tolerances: &[f64]) -> Result<()> {
    for (class, expected) in ["respond", "wait", "ignore"].iter().zip(probabilities) {
        ensure!(
            expected.is_none_or(|p| (0.0..=1.).contains(&p)),
            "entry {i}: expected_{class}_prob must be in [0, 1]"
        );
    }
    ensure!(
        tolerances.iter().all(|t| t.is_finite() && *t >= 0.),
        "entry {i}: tolerances must be finite and nonnegative"
    );
    Ok(())
}

pub fn load(path: &Path) -> Result<Vec<ParityEntry>> {
    let entries: Vec<ParityEntry> = entries(path)?;
    for (i, e) in entries.iter().enumerate() {
        validate(
            i,
            [
                Some(e.expected_respond_prob),
                e.expected_wait_prob,
                e.expected_ignore_prob,
            ],
            &[e.max_logit_delta, e.max_prob_delta],
        )?;
    }
    Ok(entries)
}

pub fn load_audio(path: &Path) -> Result<Vec<AudioParityEntry>> {
    let entries: Vec<AudioParityEntry> = entries(path)?;
    for (i, e) in entries.iter().enumerate() {
        validate(
            i,
            [
                e.expected_respond_prob,
                e.expected_wait_prob,
                e.expected_ignore_prob,
            ]
            .map(Some),
            &[e.max_feature_sum_delta, e.max_logit_delta, e.max_prob_delta],
        )?;
        let sum = e.expected_respond_prob + e.expected_wait_prob + e.expected_ignore_prob;
        ensure!(
            (sum - 1.).abs() <= MAX_PROB_SUM_ERROR,
            "entry {i}: expected probabilities sum to {sum}, not 1"
        );
        ensure!(
            !e.audio_file.as_os_str().is_empty()
                && e.audio_file
                    .components()
                    .all(|c| matches!(c, Component::Normal(_) | Component::CurDir)),
            "entry {i}: audio_file must be a relative path without traversal"
        );
    }
    Ok(entries)
}

fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1. - 1e-12);
    (p / (1. - p)).ln()
}

/// Everything that went wrong with one entry. Empty means it passed.
pub fn check(
    entry: &ParityEntry,
    ids: &[i64],
    mask: &[i64],
    distribution: TurnActionDistribution,
) -> (Vec<String>, f64, f64) {
    let mut problems = Vec::new();
    if ids != entry.expected_token_ids {
        problems.push(format!(
            "token ids {ids:?} != expected {:?}",
            entry.expected_token_ids
        ));
    }
    if mask != entry.expected_attention_mask {
        problems.push(format!(
            "attention mask {mask:?} != expected {:?}",
            entry.expected_attention_mask
        ));
    }
    let (drift, dl, dp) = compare(
        distribution,
        [
            Some(entry.expected_respond_prob),
            entry.expected_wait_prob,
            entry.expected_ignore_prob,
        ],
        entry.max_logit_delta,
        entry.max_prob_delta,
    );
    problems.extend(drift);
    (problems, dl, dp)
}

/// Probability drift per class and decision flips, with the respond deltas.
fn compare(
    actual: TurnActionDistribution,
    expected: [Option<f64>; 3],
    max_logit_delta: f64,
    max_prob_delta: f64,
) -> (Vec<String>, f64, f64) {
    let mut problems = Vec::new();
    let mut deltas = [(0., 0.); 3];
    let classes = [
        ("respond", actual.respond),
        ("wait", actual.wait),
        ("ignore", actual.ignore),
    ];
    for (((class, actual), expected), delta) in classes.into_iter().zip(expected).zip(&mut deltas) {
        let Some(expected) = expected else { continue };
        let dp = (actual - expected).abs();
        let dl = (logit(actual) - logit(expected)).abs();
        if dl.is_nan() || dl > max_logit_delta {
            problems.push(format!(
                "{class} |Δlogit| {dl:.6} exceeds {max_logit_delta}"
            ));
        }
        if dp.is_nan() || dp > max_prob_delta {
            problems.push(format!("{class} |Δp| {dp:.6} exceeds {max_prob_delta}"));
        }
        *delta = (dl, dp);
    }
    if let Some(expected) = expected[0]
        && (actual.respond >= 0.5) != (expected >= 0.5)
    {
        problems.push(format!(
            "decision flip at the manifest threshold: p {:.6} vs expected {expected:.6}",
            actual.respond
        ));
    }
    (problems, deltas[0].0, deltas[0].1)
}

/// Everything that went wrong with one audio entry. Empty means it passed.
pub fn check_audio(
    entry: &AudioParityEntry,
    feature_sum: f64,
    distribution: TurnActionDistribution,
) -> (Vec<String>, f64, f64) {
    let (mut problems, dl, dp) = compare(
        distribution,
        [
            entry.expected_respond_prob,
            entry.expected_wait_prob,
            entry.expected_ignore_prob,
        ]
        .map(Some),
        entry.max_logit_delta,
        entry.max_prob_delta,
    );
    let ds = (feature_sum - entry.expected_feature_sum).abs();
    if ds.is_nan() || ds > entry.max_feature_sum_delta {
        problems.push(format!(
            "feature sum {feature_sum:.6} vs expected {:.6}: |Δsum| {ds:.6} exceeds {}",
            entry.expected_feature_sum, entry.max_feature_sum_delta
        ));
    }
    (problems, dl, dp)
}

fn history(messages: &[Message]) -> Vec<ConversationTurn> {
    messages
        .iter()
        .map(|m| ConversationTurn {
            role: match m.role {
                Role::Assistant => ConversationRole::Assistant,
                Role::User => ConversationRole::User,
            },
            text: m.text.clone(),
            stream_ms: 0,
            was_truncated: false,
        })
        .collect()
}

/// Print one entry's verdict and return whether it failed.
fn report(i: usize, p: f64, expected: f64, (problems, dl, dp): (Vec<String>, f64, f64)) -> bool {
    let status = if problems.is_empty() { "ok" } else { "FAIL" };
    println!("{status} entry {i}: p {p:.6} expected {expected:.6} |Δlogit| {dl:.6} |Δp| {dp:.6}");
    for problem in &problems {
        println!("  {problem}");
    }
    !problems.is_empty()
}

fn summarize(failed: usize, total: usize) -> Result<()> {
    println!("{}/{total} parity entries passed", total - failed);
    ensure!(failed == 0, "{failed} of {total} parity entries failed");
    Ok(())
}

/// Verify a TurnNet, audio, or EOT bundle depending on which manifest `bundle` contains.
pub async fn run(bundle: &Path, fixture: &Path) -> Result<()> {
    if TurnNetManifest::is_bundle(bundle) {
        run_turnnet(bundle, fixture).await
    } else if AudioManifest::is_bundle(bundle) {
        run_audio(bundle, fixture).await
    } else {
        run_eot(bundle, fixture).await
    }
}

fn load_turnnet(path: &Path) -> Result<Vec<TurnNetParityEntry>> {
    let entries: Vec<TurnNetParityEntry> = entries(path)?;
    for (i, e) in entries.iter().enumerate() {
        validate(
            i,
            [
                e.expected_respond_prob,
                e.expected_wait_prob,
                e.expected_ignore_prob,
            ]
            .map(Some),
            &[e.max_logit_delta, e.max_prob_delta],
        )?;
        let sum = e.expected_respond_prob + e.expected_wait_prob + e.expected_ignore_prob;
        ensure!(
            (sum - 1.).abs() <= MAX_PROB_SUM_ERROR,
            "entry {i}: expected probabilities sum to {sum}, not 1"
        );
        ensure!(
            !e.audio_file.as_os_str().is_empty()
                && e.audio_file
                    .components()
                    .all(|c| matches!(c, Component::Normal(_) | Component::CurDir)),
            "entry {i}: audio_file must be a relative path without traversal"
        );
    }
    Ok(entries)
}

async fn run_turnnet(bundle: &Path, fixture: &Path) -> Result<()> {
    let entries = load_turnnet(fixture)?;
    let model = LocalOnnxTurnNetDecision::from_bundle(bundle)
        .with_context(|| format!("loading TurnNet bundle {}", bundle.display()))?;
    let m = model.manifest();
    println!(
        "turnnet bundle {}@{} temperature {} eot_bias {:+.4} strip_trailing_punct {}",
        m.model_id, m.model_version, m.temperature, m.eot_bias, m.strip_trailing_punct
    );
    let window = u32::try_from(LocalOnnxTurnNetDecision::WINDOW_SAMPLES)?;
    let mut failed = 0;
    for (i, entry) in entries.iter().enumerate() {
        let (file, path) =
            open_audio(bundle, fixture, &entry.audio_file).with_context(|| format!("entry {i}"))?;
        let pcm = read_wav_pcm16_tail_from_reader(io::BufReader::new(file), window)
            .with_context(|| format!("entry {i}: reading {}", path.display()))?;
        ensure!(!pcm.is_empty(), "entry {i}: {} is empty", path.display());
        let (z_ign, z_eot, distribution) = model.infer_for_parity(pcm, entry.prompt.clone()).await?;
        let (mut problems, dl, dp) = compare(
            distribution,
            [
                entry.expected_respond_prob,
                entry.expected_wait_prob,
                entry.expected_ignore_prob,
            ]
            .map(Some),
            entry.max_logit_delta,
            entry.max_prob_delta,
        );
        let dz_ign = (z_ign - entry.expected_z_ign).abs();
        let dz_eot = (z_eot - entry.expected_z_eot).abs();
        if dz_ign > entry.max_logit_delta {
            problems.push(format!(
                "raw z_ign {z_ign:.4} vs expected {:.4} (|Δ|={dz_ign:.4})",
                entry.expected_z_ign
            ));
        }
        if dz_eot > entry.max_logit_delta {
            problems.push(format!(
                "raw z_eot {z_eot:.4} vs expected {:.4} (|Δ|={dz_eot:.4})",
                entry.expected_z_eot
            ));
        }
        failed += usize::from(report(
            i,
            distribution.respond,
            entry.expected_respond_prob,
            (problems, dl, dp),
        ));
    }
    summarize(failed, entries.len())
}

/// Open entry audio, a regular file inside the fixture directory or the bundle. The
/// fixture directory wins, so a fixture always finds the audio shipped beside it. Only a
/// file that does not exist falls through to the bundle. The checks apply to the open
/// file, so the returned path is only for messages.
fn open_audio(bundle: &Path, fixture: &Path, file: &Path) -> Result<(fs::File, PathBuf)> {
    let beside = match fixture.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let canonical = |path: &Path| {
        path.canonicalize()
            .with_context(|| format!("resolving {}", path.display()))
    };
    let roots = [canonical(beside)?, canonical(bundle)?];
    for root in &roots {
        let path = root.join(file);
        match fs::symlink_metadata(&path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            found => found.with_context(|| format!("looking up {}", path.display()))?,
        };
        return match open_contained(&path, &roots) {
            Ok(opened) => Ok(opened),
            Err(OpenError::Escapes) => bail!(
                "{} escapes the fixture directory and the bundle",
                path.display()
            ),
            Err(OpenError::NotRegular) => bail!("{} is not a regular file", path.display()),
            Err(OpenError::Io(e)) => Err(e).with_context(|| format!("opening {}", path.display())),
        };
    }
    bail!(
        "{} is in neither the fixture directory nor the bundle",
        file.display()
    )
}

async fn run_audio(bundle: &Path, fixture: &Path) -> Result<()> {
    let entries = load_audio(fixture)?;
    let model = LocalOnnxAudioDecision::from_bundle(bundle)
        .with_context(|| format!("loading audio bundle {}", bundle.display()))?;
    let m = model.manifest();
    println!(
        "audio bundle {}@{} threshold {} temperature {}",
        m.model_id, m.model_version, m.threshold, m.temperature
    );
    let window = u32::try_from(LocalOnnxAudioDecision::WINDOW_SAMPLES)?;
    let mut failed = 0;
    for (i, entry) in entries.iter().enumerate() {
        let (file, path) =
            open_audio(bundle, fixture, &entry.audio_file).with_context(|| format!("entry {i}"))?;
        let pcm = read_wav_pcm16_tail_from_reader(io::BufReader::new(file), window)
            .with_context(|| format!("entry {i}: reading {}", path.display()))?;
        ensure!(!pcm.is_empty(), "entry {i}: {} is empty", path.display());
        let (feature_sum, distribution) = model.infer_for_parity(pcm).await?;
        failed += usize::from(report(
            i,
            distribution.respond,
            entry.expected_respond_prob,
            check_audio(entry, feature_sum, distribution),
        ));
    }
    summarize(failed, entries.len())
}

async fn run_eot(bundle: &Path, fixture: &Path) -> Result<()> {
    let entries = load(fixture)?;
    let model = LocalOnnxEotDecision::new(bundle)
        .with_context(|| format!("loading EOT bundle {}", bundle.display()))?;
    let m = model.manifest();
    println!(
        "bundle {}@{} threshold {} temperature {}",
        m.model_id, m.model_version, m.threshold, m.temperature
    );
    let mut failed = 0;
    for (i, entry) in entries.iter().enumerate() {
        let turns = history(&entry.history);
        let (ids, mask) = model.tokenize_for_parity(&turns, &entry.text)?;
        let distribution = model.distribution_for_parity(&turns, &entry.text).await?;
        failed += usize::from(report(
            i,
            distribution.respond,
            entry.expected_respond_prob,
            check(entry, &ids, &mask, distribution),
        ));
    }
    summarize(failed, entries.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(p: f64) -> ParityEntry {
        serde_json::from_value(serde_json::json!({
            "text": "speech",
            "expected_token_ids": [2, 3],
            "expected_attention_mask": [1, 1],
            "expected_respond_prob": p,
        }))
        .unwrap()
    }

    fn binary(p: f64) -> TurnActionDistribution {
        TurnActionDistribution::new(p, 1. - p, 0.).unwrap()
    }

    #[test]
    fn tolerances_and_flips() {
        let e = entry(0.8);
        assert_eq!((e.max_logit_delta, e.max_prob_delta), (0.15, 0.02));
        assert!(check(&e, &[2, 3], &[1, 1], binary(0.8)).0.is_empty());
        assert!(check(&e, &[2, 3], &[1, 1], binary(0.81)).0.is_empty());
        let (p, ..) = check(&e, &[2, 4], &[1, 0], binary(0.8));
        assert_eq!(p.len(), 2, "{p:?}");
        let (p, ..) = check(&e, &[2, 3], &[1, 1], binary(0.7));
        assert!(p.iter().any(|s| s.contains("Δp")) && p.iter().any(|s| s.contains("Δlogit")));
        // A tiny probability move across 0.5 is a flip even inside both tolerances.
        let mut near = entry(0.501);
        near.max_logit_delta = 1.;
        near.max_prob_delta = 1.;
        let (p, ..) = check(&near, &[2, 3], &[1, 1], binary(0.499));
        assert_eq!(p.len(), 1);
        assert!(p[0].contains("flip"));
        // Saturated probabilities stay finite.
        assert!(check(&entry(1.), &[2, 3], &[1, 1], binary(0.)).0.len() >= 3);
    }

    fn audio_entry() -> serde_json::Value {
        serde_json::json!({
            "audio_file": "clips/a.wav",
            "expected_feature_sum": -96000.0,
            "expected_respond_prob": 0.6,
            "expected_wait_prob": 0.3,
            "expected_ignore_prob": 0.1,
            "max_feature_sum_delta": 1.0,
            "max_logit_delta": 0.15,
            "max_prob_delta": 0.02,
        })
    }

    #[test]
    fn audio_parity_checks_features_and_every_class() {
        let entry: AudioParityEntry = serde_json::from_value(audio_entry()).unwrap();
        let d = |r, w, i| TurnActionDistribution::new(r, w, i).unwrap();
        let problems = |sum, dist| check_audio(&entry, sum, dist).0;
        assert!(problems(-96000.5, d(0.6, 0.3, 0.1)).is_empty());
        for sum in [-96001.5, -95998.5, f64::NAN] {
            let p = problems(sum, d(0.6, 0.3, 0.1));
            assert!(p.len() == 1 && p[0].contains("feature sum"), "{p:?}");
        }
        // Respond holds while wait and ignore trade mass.
        let p = problems(-96000., d(0.6, 0.2, 0.2));
        assert!(p.iter().any(|s| s.starts_with("wait")), "{p:?}");
        assert!(p.iter().any(|s| s.starts_with("ignore")), "{p:?}");
        assert!(!p.iter().any(|s| s.starts_with("respond")), "{p:?}");
        let p = problems(-96000., d(0.4, 0.5, 0.1));
        assert!(p.iter().any(|s| s.contains("flip")), "{p:?}");
    }

    #[test]
    fn audio_fixture_validation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("p.json");
        let accepts = |v: serde_json::Value| {
            std::fs::write(&path, v.to_string()).unwrap();
            load_audio(&path).is_ok()
        };
        let good = audio_entry();
        assert!(accepts(serde_json::json!([good])));
        assert!(accepts(serde_json::json!({"entries": [good]})));
        assert!(!accepts(serde_json::json!([])));
        for (key, val) in [
            ("text", serde_json::json!("speech")),
            ("audio_file", serde_json::json!("")),
            ("audio_file", serde_json::json!("/tmp/a.wav")),
            ("audio_file", serde_json::json!("../a.wav")),
            ("expected_respond_prob", serde_json::json!(1.1)),
            ("expected_wait_prob", serde_json::json!(-0.1)),
            ("expected_ignore_prob", serde_json::json!(2)),
            ("max_feature_sum_delta", serde_json::json!(-1)),
            ("max_logit_delta", serde_json::json!(-1)),
            ("max_prob_delta", serde_json::json!(-1)),
        ] {
            let mut bad = good.clone();
            bad[key] = val;
            assert!(!accepts(serde_json::json!([bad])), "{key}");
        }
        for key in good.as_object().unwrap().keys() {
            let mut bad = good.clone();
            bad.as_object_mut().unwrap().remove(key);
            assert!(!accepts(serde_json::json!([bad])), "missing {key}");
        }
    }

    #[test]
    fn audio_probabilities_must_sum_to_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("p.json");
        let load = |[respond, wait, ignore]: [f64; 3]| {
            let mut e = audio_entry();
            e["expected_respond_prob"] = respond.into();
            e["expected_wait_prob"] = wait.into();
            e["expected_ignore_prob"] = ignore.into();
            fs::write(&path, serde_json::json!([e]).to_string()).unwrap();
            load_audio(&path)
        };
        for good in [[1., 0., 0.], [0.6, 0.3, 0.1 + 9e-7], [0.6, 0.3, 0.1 - 9e-7]] {
            load(good).unwrap();
        }
        for bad in [
            [0., 0., 0.],
            [1., 1., 1.],
            [0.6, 0.3, 0.2],
            [0.6, 0.3, 0.1 + 2e-6],
            [0.6, 0.3, 0.1 - 2e-6],
        ] {
            let error = load(bad).unwrap_err().to_string();
            assert!(
                error.contains("entry 0") && error.contains("sum to"),
                "{error}"
            );
        }
    }

    #[test]
    fn fixtures_are_bounded_regular_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("p.json");
        let both = |path: &Path| [load(path).map(drop), load_audio(path).map(drop)];
        let rejected = |path: &Path, why: &str| {
            for result in both(path) {
                let error = format!("{:#}", result.unwrap_err());
                assert!(
                    error.contains("reading parity fixture") && error.contains(why),
                    "{error}"
                );
            }
        };
        // Valid JSON padded to the cap loads, and one more byte is too many.
        let limit = usize::try_from(MAX_FIXTURE_BYTES).unwrap();
        let mut data = serde_json::json!([audio_entry()]).to_string().into_bytes();
        data.resize(limit, b' ');
        fs::write(&path, &data).unwrap();
        assert_eq!(load_audio(&path).unwrap().len(), 1);
        data.push(b' ');
        fs::write(&path, &data).unwrap();
        rejected(&path, "exceeds 16777216 bytes");
        rejected(dir.path(), "not a regular file");
        #[cfg(unix)]
        {
            let fifo = dir.path().join("fifo");
            let made = std::process::Command::new("mkfifo").arg(&fifo).status();
            assert!(made.unwrap().success());
            // A blocking open would wait for a writer forever, so it runs on its own thread.
            let (send, receive) = std::sync::mpsc::channel();
            std::thread::spawn(move || send.send(load_audio(&fifo).map(drop)));
            let result = receive.recv_timeout(std::time::Duration::from_secs(10));
            let error = format!("{:#}", result.unwrap().unwrap_err());
            assert!(error.contains("not a regular file"), "{error}");
            // The caller chooses the fixture, so a link to one may lead anywhere.
            let (link, elsewhere) = (dir.path().join("link"), tempfile::tempdir().unwrap());
            let target = elsewhere.path().join("p.json");
            fs::write(&target, serde_json::json!([audio_entry()]).to_string()).unwrap();
            std::os::unix::fs::symlink(&target, &link).unwrap();
            assert_eq!(load_audio(&link).unwrap().len(), 1);
        }
    }

    #[test]
    fn growing_fixtures_stop_at_the_cap() {
        /// Yields `left` bytes and counts what is read.
        struct Growing {
            left: u64,
            read: u64,
        }
        impl Read for Growing {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let n = io::repeat(b' ').take(self.left).read(buf)?;
                let read = u64::try_from(n).map_err(io::Error::other)?;
                self.left -= read;
                self.read += read;
                Ok(n)
            }
        }
        // Read a file that reported `len` bytes but yields `left`.
        let read = |len, left| {
            let mut reader = Growing { left, read: 0 };
            let result = read_capped(&mut reader, len);
            (
                result.map(|data| data.len()).map_err(|e| e.to_string()),
                reader.read,
            )
        };
        let limit = MAX_FIXTURE_BYTES;
        let too_large = Err("exceeds 16777216 bytes".to_owned());
        assert_eq!(read(4, limit), (Ok(usize::try_from(limit).unwrap()), limit));
        assert_eq!(read(4, limit + 1), (too_large.clone(), limit + 1));
        // Reading stops one byte past the cap however much the file grows.
        assert_eq!(read(4, u64::MAX), (too_large.clone(), limit + 1));
        // A file already known to be too large is not read at all.
        assert_eq!(read(limit + 1, u64::MAX), (too_large, 0));
    }

    #[test]
    fn audio_files_resolve_beside_the_fixture_then_in_the_bundle() {
        let dir = tempfile::tempdir().unwrap();
        let bundle = dir.path().join("bundle");
        let other = dir.path().join("other");
        for d in [&bundle, &other] {
            fs::create_dir(d).unwrap();
        }
        let fixture = other.join("p.json");
        let file = Path::new("a.wav");
        let find = || open_audio(&bundle, &fixture, file).map(|(_, path)| path);
        assert!(find().is_err());
        fs::write(bundle.join(file), "").unwrap();
        let real = |dir: &Path| dir.canonicalize().unwrap().join(file);
        assert_eq!(find().unwrap(), real(&bundle));
        // Only a missing file falls through, so other lookup problems surface.
        fs::create_dir(other.join(file)).unwrap();
        let error = find().unwrap_err().to_string();
        assert!(error.contains("not a regular file"), "{error}");
        fs::remove_dir(other.join(file)).unwrap();
        fs::write(other.join("clips"), "").unwrap();
        let error = open_audio(&bundle, &fixture, Path::new("clips/a.wav")).unwrap_err();
        assert!(error.to_string().contains("looking up"), "{error}");
        fs::write(other.join(file), "").unwrap();
        assert_eq!(find().unwrap(), real(&other));
    }

    #[cfg(unix)]
    #[test]
    fn audio_symlinks_stay_inside_the_permitted_roots() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let [bundle, other, outside] =
            ["bundle", "other", "outside"].map(|name| dir.path().join(name));
        for d in [&bundle, &other, &outside] {
            fs::create_dir(d).unwrap();
        }
        let fixture = other.join("p.json");
        let open = |file: &str| open_audio(&bundle, &fixture, Path::new(file));
        let find = |file: &str| open(file).map(|(_, path)| path);
        fs::write(outside.join("a.wav"), "").unwrap();
        fs::write(bundle.join("b.wav"), "").unwrap();
        for root in [&other, &bundle] {
            symlink(outside.join("a.wav"), root.join("a.wav")).unwrap();
            symlink(&outside, root.join("dir")).unwrap();
            for file in ["a.wav", "dir/a.wav"] {
                let error = find(file).unwrap_err().to_string();
                assert!(error.contains("escapes"), "{error}");
            }
            fs::remove_file(root.join("a.wav")).unwrap();
            fs::remove_file(root.join("dir")).unwrap();
        }
        // An escape beside the fixture is an error even when the bundle has the file.
        symlink(outside.join("a.wav"), other.join("b.wav")).unwrap();
        assert!(find("b.wav").is_err());
        fs::remove_file(other.join("b.wav")).unwrap();
        // So is a dangling link, while a link from one root to the other is allowed.
        symlink(outside.join("gone"), other.join("b.wav")).unwrap();
        assert!(find("b.wav").is_err());
        fs::remove_file(other.join("b.wav")).unwrap();
        symlink(bundle.join("b.wav"), other.join("b.wav")).unwrap();
        assert_eq!(
            find("b.wav").unwrap(),
            bundle.canonicalize().unwrap().join("b.wav")
        );
        // Audio comes from the checked file even when its path is swapped before the read.
        let wav = |path: &Path, samples: &[i16]| {
            let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
            let len = u32::try_from(data.len()).unwrap();
            let header = [&b"RIFF"[..], &(36 + len).to_le_bytes(), b"WAVEfmt "].concat();
            let format = b"\x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data";
            fs::write(
                path,
                [&header[..], format, &len.to_le_bytes(), &data].concat(),
            )
            .unwrap();
        };
        wav(&bundle.join("b.wav"), &[1, 2, 3]);
        wav(&outside.join("a.wav"), &[7, 8, 9]);
        let (file, path) = open("b.wav").unwrap();
        fs::remove_file(&path).unwrap();
        symlink(outside.join("a.wav"), &path).unwrap();
        let pcm = read_wav_pcm16_tail_from_reader(io::BufReader::new(file), 2).unwrap();
        assert_eq!(pcm, [2, 3]);
        assert!(find("b.wav").unwrap_err().to_string().contains("escapes"));
    }

    #[test]
    fn fixture_formats_and_validation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("p.json");
        let one = r#"{"text":"a","expected_token_ids":[1],"expected_attention_mask":[1],"expected_respond_prob":0.2,"max_logit_delta":0.1,"max_prob_delta":0.01,"history":[{"role":"assistant","text":"hi"}]}"#;
        for (body, ok) in [
            (format!("[{one}]"), true),
            (format!(r#"{{"entries":[{one}]}}"#), true),
            ("[]".into(), false),
            (
                format!(r#"[{{"expected_wait_prob":1.1,{}]"#, &one[1..]),
                false,
            ),
            (
                format!(r#"[{{"expected_ignore_prob":-0.1,{}]"#, &one[1..]),
                false,
            ),
            (one.replace("0.2", "1.2"), false),
            (format!("[{}]", one.replace("0.01", "-1")), false),
            (
                format!("[{}]", one.replace("\"text\":\"a\"", "\"txt\":\"a\"")),
                false,
            ),
        ] {
            std::fs::write(&path, &body).unwrap();
            assert_eq!(load(&path).is_ok(), ok, "{body}");
        }
    }
}
