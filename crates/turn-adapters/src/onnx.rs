mod audio;
mod bundle;
pub use audio::{AudioManifest, LocalOnnxAudioDecision, PreflightedAudioBundle};
mod eot;
mod turnnet;
/// Bundles that own their calibration reject a second profile at evaluation time.
pub(crate) fn bundle_calibrated(question_version: &str) -> bool {
    matches!(
        question_version,
        eot::CALIBRATED | audio::CALIBRATED | turnnet::CALIBRATED
    )
}
pub use eot::{EotManifest, LocalOnnxEotDecision, PreflightedEotBundle};
pub use turnnet::{LocalOnnxTurnNetDecision, PreflightedTurnNetBundle, TurnNetManifest};
mod livekit;
mod scan;
pub use livekit::LiveKitOnnxDecision;

use super::*;
use ort::{
    session::{Session, builder::SessionBuilder},
    value::Tensor,
};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Instant,
};

fn session(path: &Path) -> Result<Session, PortError> {
    if !path.is_file() {
        return Err(PortError::InvalidInput(format!(
            "missing ONNX model {}",
            path.display()
        )));
    }
    session_builder()?.commit_from_file(path).map_err(backend)
}
// Official release archives unpack as onnxruntime-<platform>-<arch>-<version>.
// Leave ambiguous installations to the user or the platform loader.
fn local_runtime(opt: &Path, library: &str) -> Option<PathBuf> {
    let mut candidates = std::fs::read_dir(opt)
        .ok()?
        .flatten()
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with("onnxruntime-")
        })
        .map(|entry| entry.path().join("lib").join(library))
        .filter(|path| path.is_file());
    let first = candidates.next()?;
    candidates.next().is_none().then_some(first)
}

fn runtime_library() -> PathBuf {
    if let Some(path) = std::env::var_os("ORT_DYLIB_PATH") {
        return path.into();
    }
    let library = format!(
        "{}onnxruntime{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    ["/opt/homebrew/lib", "/usr/local/lib", "/usr/lib"]
        .into_iter()
        .map(|dir| Path::new(dir).join(&library))
        .find(|path| path.is_file())
        .or_else(|| local_runtime(&std::env::home_dir()?.join(".local/opt"), &library))
        .unwrap_or_else(|| library.into())
}

#[test]
fn local_runtime_requires_one_installed_archive() {
    let opt = tempfile::tempdir().unwrap();
    let find = || local_runtime(opt.path(), "runtime");
    let install = |name: &str| {
        let dir = opt.path().join(name).join("lib");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("runtime");
        std::fs::write(&path, []).unwrap();
        path
    };
    install("unrelated");
    assert_eq!(find(), None);
    let library = install("onnxruntime-osx-arm64-1.32.0");
    assert_eq!(find(), Some(library));
    install("onnxruntime-osx-arm64-1.31.0");
    assert_eq!(find(), None);
}

fn session_builder() -> Result<SessionBuilder, PortError> {
    ort::init_from(runtime_library()).map_err(backend)?.commit();
    let threads = std::env::var("KAIROS_ORT_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(2);
    Session::builder()
        .map_err(backend)?
        .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
        .map_err(backend)?
        .with_intra_threads(threads)
        .map_err(backend)
}
fn probability(values: &[f32]) -> Result<f32, PortError> {
    match values {
        [p] if (0.0..=1.0).contains(p) => Ok(*p),
        _ => Err(backend("expected one ONNX probability")),
    }
}

#[derive(Default)]
struct Windows {
    next: Option<(StreamId, StreamEpoch, SampleIndex)>,
    pending: Vec<i16>,
}
impl Windows {
    fn push(&mut self, f: &AudioFrame) -> Result<Vec<(AudioSpan, Vec<i16>)>, PortError> {
        if let Some((id, epoch, next)) = &self.next
            && (*id != f.stream_id || *epoch != f.epoch || *next != f.start)
        {
            return Err(PortError::InvalidInput(
                "reset VAD after discontinuity".into(),
            ));
        }
        let mut start = f.start.0 - u64::try_from(self.pending.len()).map_err(backend)?;
        let end = f
            .start
            .0
            .checked_add(u64::try_from(f.samples.len()).map_err(backend)?)
            .ok_or_else(|| PortError::InvalidInput("sample index overflow".into()))?;
        self.next = Some((f.stream_id.clone(), f.epoch, SampleIndex(end)));
        self.pending.extend_from_slice(&f.samples);
        let mut out = Vec::new();
        let (chunks, rest) = self.pending.as_chunks::<512>();
        for chunk in chunks {
            let span = AudioSpan::new(
                f.stream_id.clone(),
                f.epoch,
                SampleIndex(start),
                SampleIndex(start + 512),
            )
            .map_err(backend)?;
            out.push((span, chunk.to_vec()));
            start += 512;
        }
        self.pending = rest.to_vec();
        Ok(out)
    }
}

pub struct SileroOnnxVad {
    model: Arc<Mutex<Session>>,
    windows: Windows,
    state: Vec<f32>,
    context: [f32; 64],
}
impl SileroOnnxVad {
    pub fn from_env() -> Result<Self, PortError> {
        Self::new(
            std::env::var_os("SILERO_VAD_MODEL_PATH")
                .ok_or_else(|| PortError::InvalidInput("set SILERO_VAD_MODEL_PATH".into()))?,
        )
    }
    pub fn new(path: impl AsRef<Path>) -> Result<Self, PortError> {
        Ok(Self {
            model: Arc::new(Mutex::new(session(path.as_ref())?)),
            windows: Windows::default(),
            state: vec![0.; 256],
            context: [0.; 64],
        })
    }
    /// Share the inference engine while isolating recurrent and framing state.
    pub fn fresh(&self) -> Self {
        Self {
            model: self.model.clone(),
            windows: Windows::default(),
            state: vec![0.; 256],
            context: [0.; 64],
        }
    }
    fn infer(&mut self, samples: &[i16]) -> Result<f32, PortError> {
        let mut audio = self.context.to_vec();
        audio.extend(samples.iter().map(|&x| f32::from(x) / 32768.));
        let mut context = [0.; 64];
        context.copy_from_slice(&audio[512..]);
        let input = Tensor::from_array(([1, 576], audio)).map_err(backend)?;
        let state = Tensor::from_array(([2, 1, 128], self.state.clone())).map_err(backend)?;
        let sr = Tensor::from_array((Vec::<i64>::new(), vec![16000i64])).map_err(backend)?;
        let mut model = self
            .model
            .lock()
            .map_err(|_| backend("Silero lock poisoned"))?;
        let outputs = model
            .run(ort::inputs!["input"=>input,"state"=>state,"sr"=>sr])
            .map_err(backend)?;
        let p = probability(
            outputs
                .get("output")
                .ok_or_else(|| backend("missing output"))?
                .try_extract_tensor::<f32>()
                .map_err(backend)?
                .1,
        )?;
        let (_, next) = outputs
            .get("stateN")
            .ok_or_else(|| backend("missing stateN"))?
            .try_extract_tensor::<f32>()
            .map_err(backend)?;
        if next.len() != 256 {
            return Err(backend("invalid recurrent state"));
        }
        self.state.copy_from_slice(next);
        self.context = context;
        Ok(p)
    }
}
impl VadPort for SileroOnnxVad {
    fn model_id(&self) -> &str {
        "silero-v5"
    }
    fn reset(&mut self) {
        self.windows = Windows::default();
        self.state.fill(0.);
        self.context.fill(0.)
    }
    fn observe(&mut self, f: &AudioFrame) -> Result<Vec<VadObservation>, PortError> {
        let windows = self.windows.push(f)?;
        let mut out = Vec::new();
        for (span, samples) in windows {
            let speech_prob = match self.infer(&samples) {
                Ok(p) => p,
                Err(e) => {
                    self.reset();
                    return Err(e);
                }
            };
            out.push(VadObservation {
                span,
                speech_prob,
                rms_dbfs: crate::audio::rms(&samples),
            })
        }
        Ok(out)
    }
}

pub struct SmartTurnOnnxDecision {
    model: Arc<Mutex<Session>>,
    spec: DecisionModelSpec,
}
impl SmartTurnOnnxDecision {
    pub fn new(path: impl AsRef<Path>) -> Result<Self, PortError> {
        Ok(Self {
            model: Arc::new(Mutex::new(session(path.as_ref())?)),
            spec: DecisionModelSpec {
                model_id: "smart-turn".into(),
                model_version: "v3.2-cpu".into(),
                question_version: "binary-complete-incomplete-ignore-unmodeled".into(),
                required_evidence: EvidenceRequirement::AudioOnly,
                supported_schemas: vec![DecisionSchema::TurnAction],
            },
        })
    }
}
#[async_trait]
impl TurnDecisionPort for SmartTurnOnnxDecision {
    fn models_ignore(&self) -> bool {
        false
    }
    fn spec(&self) -> &DecisionModelSpec {
        &self.spec
    }
    async fn evaluate(
        &self,
        i: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> Result<PredictionRecord, PortError> {
        check(cancel)?;
        if i.schema != DecisionSchema::TurnAction {
            return Err(PortError::InvalidInput("expected turn action".into()));
        }
        let start = Instant::now();
        let pcm = decision::tail(i, store, 8000)?;
        let model = self.model.clone();
        let token = cancel.clone();
        let p = tokio::task::spawn_blocking(move || {
            let input = Tensor::from_array(([1, 80, 800], log_mel(&pcm))).map_err(backend)?;
            let mut model = model.lock().map_err(backend)?;
            check(&token)?;
            let outputs = model
                .run(ort::inputs!["input_features"=>input])
                .map_err(backend)?;
            if outputs.len() != 1 {
                return Err(backend("expected one completion tensor"));
            }
            let p = f64::from(probability(
                outputs[0].try_extract_tensor::<f32>().map_err(backend)?.1,
            )?);
            Ok(p)
        })
        .await
        .map_err(backend)??;
        check(cancel)?;
        let dist = TurnActionDistribution::new(p, 1. - p, 0.).map_err(backend)?;
        Ok(decision::prediction(
            &self.spec,
            i,
            DecisionDistribution::TurnAction(dist),
            u64::try_from(start.elapsed().as_millis()).map_err(backend)?,
        ))
    }
}
mod features;
use features::log_mel;
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn features() {
        let silence = log_mel(&[]);
        assert_eq!(silence.len(), 80 * 800);
        assert!(silence.iter().all(|v| (*v + 1.5).abs() < 1e-5));
        let tone = log_mel(&[0, 12000, 0, -12000].repeat(4000));
        assert!(tone.iter().all(|x| x.is_finite()));
        assert!(
            tone.as_chunks::<800>()
                .0
                .iter()
                .any(|bin| bin[750] > 1. && bin[0] < 0.)
        );
    }
}

#[test]
fn windows_follow_stream_coordinates() {
    let mut w = Windows::default();
    let mut f = AudioFrame {
        start: SampleIndex(100),
        stream_id: StreamId("s".into()),
        epoch: StreamEpoch(1),
        captured_wall_ms: None,
        samples: vec![1; 320],
    };
    assert!(w.push(&f).unwrap().is_empty());
    assert!(w.push(&f).is_err());
    f.start = SampleIndex(420);
    f.samples = vec![2; 720];
    let chunks = w.push(&f).unwrap();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].0.start(), SampleIndex(100));
    assert_eq!(&chunks[0].1[319..321], &[1, 2]);
    assert_eq!(chunks[1].0.end(), SampleIndex(1124));
    assert_eq!(w.pending.len(), 16);
}

fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut space = false;
    for ch in text.to_lowercase().chars() {
        let ch = match ch {
            '\u{2018}' | '\u{2019}' => '\'',
            '\u{2013}' | '\u{2014}' => '-',
            _ => ch,
        };
        if ch.is_whitespace() {
            space = !out.is_empty();
        } else if ch == '\'' || ch == '-' || ch.is_alphanumeric() {
            if space {
                out.push(' ');
                space = false;
            }
            out.push(ch);
        }
    }
    out
}

fn extract_probability(shape: &[i64], values: &[f32], end: usize) -> Result<f64, PortError> {
    causal_probability(shape, values, end, None, 1.)
}
fn causal_probability(
    shape: &[i64],
    values: &[f32],
    end: usize,
    active: Option<usize>,
    temperature: f64,
) -> Result<f64, PortError> {
    if matches!(shape, [] | [1] | [1, 1]) {
        if temperature != 1. {
            return Err(backend("temperature on scalar probability"));
        }
        return Ok(f64::from(probability(values)?));
    }
    let &[1, steps, width] = shape else {
        return Err(backend(format!(
            "expected [1] probability or [1, tokens, vocabulary] logits, got {shape:?}"
        )));
    };
    let width = usize::try_from(width).map_err(backend)?;
    if width <= end
        || steps <= 0
        || usize::try_from(steps).map_err(backend)?.checked_mul(width) != Some(values.len())
    {
        return Err(backend("invalid causal logits or end token"));
    }
    let mut rows = values.chunks_exact(width);
    let step = active.unwrap_or(rows.len());
    let row = rows
        .nth(
            step.checked_sub(1)
                .ok_or_else(|| backend("empty sequence"))?,
        )
        .ok_or_else(|| backend("missing causal step"))?;
    softmax(row, end, temperature)
}
fn softmax(row: &[f32], end: usize, temperature: f64) -> Result<f64, PortError> {
    if end >= row.len() || row.iter().any(|v| !v.is_finite()) {
        return Err(backend("invalid logits"));
    }

    let max = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let exp = |v: f32| ((f64::from(v) - max) / temperature).exp();
    let sum = row.iter().copied().map(exp).sum::<f64>();
    if !sum.is_finite() {
        return Err(backend("non-finite causal logits"));
    }
    Ok(exp(row[end]) / sum)
}

// Divide posterior odds by the threshold odds without dividing by 1-p.
fn rescale(p: f64, threshold: f64) -> f64 {
    let yes = p * (1. - threshold);
    yes / (yes + (1. - p) * threshold)
}
