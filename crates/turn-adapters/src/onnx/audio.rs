//! Manifest-driven local audio bundles over the Whisper features Smart Turn uses.
//! Every output format carries raw logits: `sigmoid_1` is one respond logit, not a
//! probability. Binary formats rescale by the threshold after calibration.
use super::{
    bundle::{self, checked_lock, invalid},
    *,
};
use serde::Deserialize;

pub(super) const CALIBRATED: &str = "local-audio-v1-bundle-calibrated";
const MANIFEST: &str = "audio_manifest.json";
const INPUT: &str = "input_features";
const WINDOW_MS: u64 = 8000;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
enum Format {
    /// Independent ignore and respond-given-active logits.
    #[serde(rename = "factored_2")]
    Factored2,
    /// Softmax respond and wait logits.
    #[serde(rename = "logits_2")]
    Logits2,
    /// A single respond logit.
    #[serde(rename = "sigmoid_1")]
    Sigmoid1,
}
fn one() -> f64 {
    1.
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioManifest {
    manifest_version: u32,
    pub model_id: String,
    pub model_version: String,
    pub license: String,
    onnx_file: String,
    onnx_sha256: Option<String>,
    pub models_ignore: bool,
    format: Format,
    respond_index: usize,
    wait_index: Option<usize>,
    ignore_index: Option<usize>,
    pub temperature: f64,
    /// Added to the respond log-odds after temperature scaling, in every format.
    #[serde(default)]
    pub eot_bias: f64,
    #[serde(default = "one")]
    pub ignore_temperature: f64,
    #[serde(default)]
    pub ignore_bias: f64,
    #[serde(default)]
    pub ignore_prior_shift: f64,
    pub threshold: f64,
    sample_rate_hz: u32,
    window_ms: u64,
}
impl AudioManifest {
    /// Whether `root` is an audio bundle directory.
    pub fn is_bundle(root: impl AsRef<Path>) -> bool {
        root.as_ref().join(MANIFEST).is_file()
    }
    pub fn load(root: impl AsRef<Path>) -> Result<Self, PortError> {
        let root = root.as_ref().canonicalize().map_err(backend)?;
        let data = bundle::read(&root, MANIFEST, bundle::MAX_MANIFEST_BYTES)?;
        let m: Self = serde_json::from_slice(&data).map_err(backend)?;
        m.validate()?;
        Ok(m)
    }
    /// Run every check that precedes session creation: the ONNX file under `root` must
    /// be contained, within the size cap, well-formed, and match any declared checksum,
    /// which also rules out external weights.
    pub fn verify_model(&self, root: impl AsRef<Path>) -> Result<(), PortError> {
        let root = root.as_ref().canonicalize().map_err(backend)?;
        self.verified_model(&root).map(drop)
    }
    fn verified_model(&self, root: &Path) -> Result<bundle::VerifiedModel, PortError> {
        bundle::VerifiedModel::read(root, &self.onnx_file, self.onnx_sha256.as_deref())
    }
    pub fn validate(&self) -> Result<(), PortError> {
        if self.manifest_version != 1
            || [&self.model_id, &self.model_version, &self.license]
                .iter()
                .any(|s| s.trim().is_empty())
        {
            return Err(invalid(
                "expected v1 audio manifest with model identity and license",
            ));
        }
        bundle::check_relative(&self.onnx_file)?;
        bundle::check_sha256(self.onnx_sha256.as_deref())?;
        let heads = (self.respond_index, self.wait_index, self.ignore_index);
        let valid = match self.format {
            Format::Factored2 => matches!(heads, (0, None, Some(1)) | (1, None, Some(0))),
            Format::Logits2 => matches!(heads, (0, Some(1), None) | (1, Some(0), None)),
            Format::Sigmoid1 => matches!(heads, (0, None, None)),
        };
        if !valid || self.models_ignore != self.ignore_index.is_some() {
            return Err(invalid("inconsistent audio indices or ignore capability"));
        }
        if [self.temperature, self.ignore_temperature]
            .iter()
            .any(|t| !t.is_finite() || *t <= 0.)
            || [self.eot_bias, self.ignore_bias, self.ignore_prior_shift]
                .iter()
                .any(|v| !v.is_finite())
        {
            return Err(invalid("invalid audio calibration"));
        }
        // Reject rather than drop calibration for a head this model does not have.
        if !self.models_ignore
            && (self.ignore_temperature != 1.
                || self.ignore_bias != 0.
                || self.ignore_prior_shift != 0.)
        {
            return Err(invalid("ignore calibration requires an ignore head"));
        }
        if !(self.threshold > 0. && self.threshold < 1.) {
            return Err(invalid("invalid audio threshold"));
        }
        if self.models_ignore && self.threshold != 0.5 {
            return Err(invalid("threshold rescaling requires binary output"));
        }
        if self.sample_rate_hz != CANONICAL_SAMPLE_RATE_HZ || self.window_ms != WINDOW_MS {
            return Err(invalid("expected 16000 Hz audio and an 8000 ms window"));
        }
        Ok(())
    }
    /// Every calibration field that differs from its identity value.
    pub fn calibration(&self) -> Vec<(&'static str, f64)> {
        [
            ("temperature", self.temperature, 1.),
            ("eot_bias", self.eot_bias, 0.),
            ("ignore_temperature", self.ignore_temperature, 1.),
            ("ignore_bias", self.ignore_bias, 0.),
            ("ignore_prior_shift", self.ignore_prior_shift, 0.),
            ("threshold", self.threshold, 0.5),
        ]
        .into_iter()
        .filter(|(_, value, identity)| value != identity)
        .map(|(name, value, _)| (name, value))
        .collect()
    }
    /// A bundle with any non-identity calibration owns it, so no profile may stack on top.
    pub fn calibrated(&self) -> bool {
        !self.calibration().is_empty()
    }
    fn distribution(
        &self,
        shape: &[i64],
        values: &[f32],
    ) -> Result<TurnActionDistribution, PortError> {
        let respond = |z: f64| z / self.temperature + self.eot_bias;
        let logit = match (self.format, shape, values) {
            _ if values.iter().any(|v| !v.is_finite()) => {
                return Err(backend("non-finite audio logits"));
            }
            (Format::Factored2, [1, 2], [_, _]) => {
                let ig = self
                    .ignore_index
                    .ok_or_else(|| invalid("missing ignore index"))?;
                return bundle::factored(
                    f64::from(values[ig]) / self.ignore_temperature
                        + self.ignore_bias
                        + self.ignore_prior_shift,
                    respond(f64::from(values[self.respond_index])),
                );
            }
            // Two-way softmax equals a sigmoid of the logit margin.
            (Format::Logits2, [1, 2], [_, _]) => {
                let w = self
                    .wait_index
                    .ok_or_else(|| invalid("missing wait index"))?;
                respond(f64::from(values[self.respond_index]) - f64::from(values[w]))
            }
            (Format::Sigmoid1, [1] | [1, 1], [z]) => respond(f64::from(*z)),
            _ => {
                return Err(backend(format!(
                    "unexpected {:?} audio output {shape:?}",
                    self.format
                )));
            }
        };
        let p = rescale(bundle::sigmoid(logit), self.threshold);
        TurnActionDistribution::new(p, 1. - p, 0.).map_err(backend)
    }
}

/// An audio bundle whose canonical root and manifest have been preflighted once.
/// Loading consumes this bound pair without re-reading `audio_manifest.json` or
/// re-canonicalizing the caller's path.
#[derive(Clone, Debug)]
pub struct PreflightedAudioBundle {
    root: std::path::PathBuf,
    manifest: AudioManifest,
}

impl PreflightedAudioBundle {
    /// Canonicalize `dir` once, read and validate `audio_manifest.json` via the bounded
    /// contained loader (1 MiB cap, `O_NONBLOCK | O_NOFOLLOW`), and verify its
    /// referenced ONNX file exists as a contained regular file under the canonical root
    /// without reading model weights.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, PortError> {
        let root = dir.as_ref().canonicalize().map_err(backend)?;
        let manifest_path = root.join(MANIFEST);
        let data =
            bundle::read(&root, MANIFEST, bundle::MAX_MANIFEST_BYTES).map_err(|e| match e {
                PortError::InvalidInput(msg) => PortError::InvalidInput(format!(
                    "invalid audio manifest {}: {msg}",
                    manifest_path.display()
                )),
                other => backend(format!(
                    "failed to read audio manifest {}: {other}",
                    manifest_path.display()
                )),
            })?;
        let manifest: AudioManifest = serde_json::from_slice(&data).map_err(|e| {
            backend(format!(
                "invalid audio manifest {}: {e}",
                manifest_path.display()
            ))
        })?;
        manifest.validate().map_err(|e| match e {
            PortError::InvalidInput(msg) => PortError::InvalidInput(format!(
                "invalid audio manifest {}: {msg}",
                manifest_path.display()
            )),
            other => backend(format!(
                "invalid audio manifest {}: {other}",
                manifest_path.display()
            )),
        })?;
        bundle::open(&root, &manifest.onnx_file).map_err(|e| {
            invalid(&format!(
                "missing or invalid audio ONNX file {}: {e}",
                root.join(&manifest.onnx_file).display()
            ))
        })?;
        Ok(Self { root, manifest })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Load the ONNX model strictly from the canonical root captured during `open`,
    /// using the already-validated manifest without reopening it.
    pub fn load(self) -> Result<LocalOnnxAudioDecision, PortError> {
        LocalOnnxAudioDecision::load_canonical(&self.root, self.manifest)
    }
}

#[derive(Clone)]
pub struct LocalOnnxAudioDecision {
    spec: DecisionModelSpec,
    manifest: Arc<AudioManifest>,
    model: Arc<Mutex<Session>>,
    output: String,
}
impl LocalOnnxAudioDecision {
    /// 16 kHz samples in the 8000 ms window. Earlier audio never reaches the model.
    pub const WINDOW_SAMPLES: usize = 128_000;
    pub fn from_bundle(root: impl AsRef<Path>) -> Result<Self, PortError> {
        let root = root.as_ref().canonicalize().map_err(backend)?;
        let m = AudioManifest::load(&root)?;
        Self::load_canonical(&root, m)
    }
    fn load_canonical(root: &Path, m: AudioManifest) -> Result<Self, PortError> {
        let model = m.verified_model(root)?.session()?;
        let mut found = false;
        for input in model.inputs() {
            match input.name() {
                INPUT => found = true,
                _ if matches!(input.dtype(), ort::value::ValueType::Optional(_)) => {}
                name => return Err(backend(format!("unexpected required input {name}"))),
            }
        }
        if !found {
            return Err(invalid("missing input_features"));
        }
        let output = match model.outputs() {
            [only] => only.name().to_owned(),
            many if many.iter().any(|o| o.name() == "logits") => "logits".to_owned(),
            _ => return Err(invalid("ambiguous ONNX outputs")),
        };
        let spec = DecisionModelSpec {
            model_id: m.model_id.clone(),
            model_version: m.model_version.clone(),
            question_version: if m.calibrated() {
                CALIBRATED
            } else {
                "local-audio-v1"
            }
            .into(),
            required_evidence: EvidenceRequirement::AudioOnly,
            supported_schemas: vec![DecisionSchema::TurnAction],
        };
        Ok(Self {
            spec,
            manifest: Arc::new(m),
            model: Arc::new(Mutex::new(model)),
            output,
        })
    }
    pub fn manifest(&self) -> &AudioManifest {
        &self.manifest
    }
    /// Sum of the log-mel features and the distribution `evaluate` reports for the same
    /// 16 kHz PCM. Audio beyond the trailing window is ignored and shorter audio is
    /// left-padded with silence.
    pub async fn infer_for_parity(
        &self,
        pcm: Vec<i16>,
    ) -> Result<(f64, TurnActionDistribution), PortError> {
        self.infer(pcm, CancellationToken::new()).await
    }
    async fn infer(
        &self,
        pcm: Vec<i16>,
        cancel: CancellationToken,
    ) -> Result<(f64, TurnActionDistribution), PortError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || {
            check(&cancel)?;
            let features = log_mel(&pcm);
            let sum = features.iter().copied().map(f64::from).sum();
            let input = Tensor::from_array(([1, 80, 800], features)).map_err(backend)?;
            let mut model = checked_lock(&cancel, || this.model.lock().map_err(backend))?;
            let outputs = model.run(ort::inputs![INPUT => input]).map_err(backend)?;
            let (shape, values) = outputs
                .get(&this.output)
                .ok_or_else(|| backend("missing audio output"))?
                .try_extract_tensor::<f32>()
                .map_err(backend)?;
            Ok((sum, this.manifest.distribution(shape, values)?))
        })
        .await
        .map_err(backend)?
    }
}
#[async_trait]
impl TurnDecisionPort for LocalOnnxAudioDecision {
    fn models_ignore(&self) -> bool {
        self.manifest.models_ignore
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
        validate_evidence(self.spec(), &i.evidence)?;
        if i.schema != DecisionSchema::TurnAction {
            return Err(invalid("expected turn action"));
        }
        let start = Instant::now();
        let pcm = decision::tail(i, store, WINDOW_MS)?;
        let (_, d) = self.infer(pcm, cancel.clone()).await?;
        check(cancel)?;
        Ok(decision::prediction(
            self.spec(),
            i,
            DecisionDistribution::TurnAction(d),
            u64::try_from(start.elapsed().as_millis()).map_err(backend)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::fs;

    fn fixture(format: &str) -> Value {
        let mut v = json!({
            "manifest_version": 1,
            "model_id": "kairos-audio",
            "model_version": "1",
            "license": "BSD-2-Clause",
            "onnx_file": "onnx/model.onnx",
            "models_ignore": false,
            "format": format,
            "respond_index": 0,
            "temperature": 1.0,
            "threshold": 0.5,
            "sample_rate_hz": 16000,
            "window_ms": 8000
        });
        match format {
            "factored_2" => {
                v["models_ignore"] = json!(true);
                v["respond_index"] = json!(1);
                v["ignore_index"] = json!(0);
            }
            "logits_2" => {
                v["respond_index"] = json!(1);
                v["wait_index"] = json!(0);
            }
            _ => {}
        }
        v
    }
    fn manifest(v: Value) -> AudioManifest {
        let m: AudioManifest = serde_json::from_value(v).unwrap();
        m.validate().unwrap();
        m
    }
    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }

    #[test]
    fn defaults_and_required_fields() {
        for format in ["factored_2", "logits_2", "sigmoid_1"] {
            let m = manifest(fixture(format));
            assert_eq!(
                (
                    m.eot_bias,
                    m.ignore_temperature,
                    m.ignore_bias,
                    m.ignore_prior_shift
                ),
                (0., 1., 0., 0.)
            );
            assert!(m.onnx_sha256.is_none() && !m.calibrated());
            assert_eq!(m.models_ignore, format == "factored_2");
        }
        let optional = ["ignore_index", "wait_index"];
        let full = fixture("factored_2");
        for key in full.as_object().unwrap().keys() {
            let mut v = full.clone();
            v.as_object_mut().unwrap().remove(key);
            assert_eq!(
                serde_json::from_value::<AudioManifest>(v).is_ok(),
                optional.contains(&key.as_str()),
                "{key}"
            );
        }
        for (key, val) in [
            ("tokenizer_file", json!("t")),
            ("format", json!("logits_3")),
        ] {
            let mut v = full.clone();
            v[key] = val;
            assert!(serde_json::from_value::<AudioManifest>(v).is_err(), "{key}");
        }
    }

    #[test]
    fn invalid_manifests() {
        let all = ["factored_2", "logits_2", "sigmoid_1"];
        for (formats, key, val) in [
            (&all[..], "manifest_version", json!(2)),
            (&all, "model_id", json!(" ")),
            (&all, "model_version", json!("")),
            (&all, "license", json!("")),
            (&all, "onnx_file", json!("a/../model.onnx")),
            (&all, "onnx_file", json!("/tmp/model.onnx")),
            (&all, "onnx_sha256", json!("abcd")),
            (&all, "respond_index", json!(2)),
            (&all, "temperature", json!(0)),
            (&all, "temperature", json!(-1)),
            (&all, "ignore_temperature", json!(0)),
            (&all, "threshold", json!(0)),
            (&all, "threshold", json!(1)),
            (&all, "sample_rate_hz", json!(8000)),
            (&all, "window_ms", json!(5000)),
            // Factored heads: distinct in-range ignore index, no wait index, fixed threshold.
            (&all[..1], "models_ignore", json!(false)),
            (&all[..1], "wait_index", json!(0)),
            (&all[..1], "ignore_index", json!(null)),
            (&all[..1], "ignore_index", json!(1)),
            (&all[..1], "ignore_index", json!(2)),
            (&all[..1], "threshold", json!(0.6)),
            // Binary heads cannot model or calibrate ignore.
            (&all[1..], "models_ignore", json!(true)),
            (&all[1..], "ignore_index", json!(0)),
            (&all[1..], "ignore_temperature", json!(2)),
            (&all[1..], "ignore_bias", json!(1)),
            (&all[1..], "ignore_prior_shift", json!(1)),
            (&all[1..2], "wait_index", json!(null)),
            (&all[1..2], "wait_index", json!(1)),
            (&all[2..], "wait_index", json!(0)),
            (&all[2..], "wait_index", json!(1)),
            (&all[2..], "respond_index", json!(1)),
        ] {
            for format in formats {
                let mut v = fixture(format);
                v[key] = val.clone();
                let m: AudioManifest = serde_json::from_value(v).unwrap();
                assert!(m.validate().is_err(), "{format} {key} {val}");
            }
        }
        for v in [f64::NAN, f64::INFINITY] {
            for set in [
                |m: &mut AudioManifest, v| m.temperature = v,
                |m: &mut AudioManifest, v| m.eot_bias = v,
                |m: &mut AudioManifest, v| m.ignore_temperature = v,
                |m: &mut AudioManifest, v| m.ignore_bias = v,
                |m: &mut AudioManifest, v| m.ignore_prior_shift = v,
                |m: &mut AudioManifest, v| m.threshold = v,
            ] {
                let mut m = manifest(fixture("factored_2"));
                set(&mut m, v);
                assert!(m.validate().is_err());
            }
        }
    }

    #[test]
    fn every_calibration_field_marks_the_bundle() {
        for (key, val) in [
            ("temperature", 2.),
            ("eot_bias", 1.),
            ("ignore_temperature", 2.),
            ("ignore_bias", 1.),
            ("ignore_prior_shift", 1.),
        ] {
            let mut v = fixture("factored_2");
            v[key] = json!(val);
            let m = manifest(v);
            assert!(m.calibrated(), "{key}");
            assert_eq!(m.calibration(), [(key, val)]);
        }
        let mut v = fixture("sigmoid_1");
        v["threshold"] = json!(0.6);
        assert!(manifest(v).calibrated());
        assert!(bundle_calibrated(CALIBRATED) && !bundle_calibrated("local-audio-v1"));
    }

    #[test]
    fn factored_heads_match_the_eot_math() {
        let mut v = fixture("factored_2");
        for (key, val) in [
            ("temperature", 4.),
            ("eot_bias", -1.),
            ("ignore_temperature", 2.),
            ("ignore_bias", -2.),
            ("ignore_prior_shift", 1.),
        ] {
            v[key] = json!(val);
        }
        let d = manifest(v.clone())
            .distribution(&[1, 2], &[2., 8.])
            .unwrap();
        // Ignore logit 2/2 - 2 + 1 = 0 and respond logit 8/4 - 1 = 1.
        let respond = 1. / (1. + (-1f64).exp());
        close(d.ignore, 0.5);
        close(d.respond, 0.5 * respond);
        close(d.wait, 0.5 * (1. - respond));
        // Swapped heads read the swapped outputs.
        v["respond_index"] = json!(0);
        v["ignore_index"] = json!(1);
        assert_eq!(manifest(v).distribution(&[1, 2], &[8., 2.]).unwrap(), d);
    }

    #[test]
    fn logits_2_is_a_calibrated_softmax() {
        let mut v = fixture("logits_2");
        v["temperature"] = json!(2.);
        let d = manifest(v.clone())
            .distribution(&[1, 2], &[100., 102.])
            .unwrap();
        close(d.respond, softmax(&[100., 102.], 1, 2.).unwrap());
        close(d.respond + d.wait, 1.);
        assert_eq!(d.ignore, 0.);
        v["eot_bias"] = json!(-1.);
        let d = manifest(v).distribution(&[1, 2], &[100., 102.]).unwrap();
        close(d.respond, 0.5);
        let mut v = fixture("logits_2");
        v["respond_index"] = json!(0);
        v["wait_index"] = json!(1);
        let d = manifest(v).distribution(&[1, 2], &[0., 3f32.ln()]).unwrap();
        assert!((d.respond - 0.25).abs() < 1e-7);
    }

    #[test]
    fn sigmoid_1_is_a_calibrated_logit() {
        let mut v = fixture("sigmoid_1");
        for shape in [&[1][..], &[1, 1]] {
            let d = manifest(v.clone()).distribution(shape, &[0.]).unwrap();
            assert_eq!((d.respond, d.wait, d.ignore), (0.5, 0.5, 0.));
        }
        v["temperature"] = json!(2.);
        v["eot_bias"] = json!(-1.);
        let d = manifest(v.clone()).distribution(&[1, 1], &[4.]).unwrap();
        let p = 1. / (1. + (-1f64).exp());
        close(d.respond, p);
        // The manifest threshold maps to 0.5.
        v["threshold"] = json!(p);
        let d = manifest(v).distribution(&[1, 1], &[4.]).unwrap();
        close(d.respond, 0.5);
    }

    #[test]
    fn unexpected_outputs_fail_and_extremes_saturate() {
        for (format, good) in [
            ("factored_2", &[1, 2][..]),
            ("logits_2", &[1, 2]),
            ("sigmoid_1", &[1, 1]),
        ] {
            let m = manifest(fixture(format));
            let n = usize::try_from(good[1]).unwrap();
            for z in [f32::MAX, f32::MIN] {
                m.distribution(good, &vec![z; n]).unwrap();
            }
            for z in [f32::NAN, f32::INFINITY] {
                assert!(m.distribution(good, &vec![z; n]).is_err());
            }
            assert!(m.distribution(good, &[]).is_err());
            assert!(m.distribution(&[1, 3], &[0.; 3]).is_err());
            assert!(m.distribution(&[2, 1], &[0.; 2]).is_err());
        }
    }

    #[test]
    fn bundle_files_are_checked_before_session_creation() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!AudioManifest::is_bundle(dir.path()));
        assert!(AudioManifest::load(dir.path()).is_err());
        let mut v = fixture("factored_2");
        v["onnx_file"] = json!("model.onnx");
        v["onnx_sha256"] = json!("0".repeat(64));
        fs::write(dir.path().join(MANIFEST), v.to_string()).unwrap();
        assert!(AudioManifest::is_bundle(dir.path()));
        assert!(LocalOnnxAudioDecision::from_bundle(dir.path()).is_err());
        fs::write(dir.path().join("model.onnx"), b"bad model").unwrap();
        assert!(matches!(
            LocalOnnxAudioDecision::from_bundle(dir.path()),
            Err(PortError::InvalidInput(s)) if s.contains("SHA-256 mismatch")
        ));
        let m = AudioManifest::load(dir.path()).unwrap();
        assert!(m.verify_model(dir.path()).is_err());
        bundle::write_oversized_model(&dir.path().join("model.onnx"));
        let loaded = LocalOnnxAudioDecision::from_bundle(dir.path()).map(drop);
        for result in [loaded, m.verify_model(dir.path())] {
            assert!(matches!(
                result,
                Err(PortError::InvalidInput(s)) if s.contains("exceeds 2147483648 bytes")
            ));
        }
    }

    #[test]
    fn manifests_are_regular_capped_files_inside_the_bundle() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("bundle");
        fs::create_dir(&root).unwrap();
        let path = root.join(MANIFEST);
        let error = || match AudioManifest::load(&root) {
            Err(PortError::InvalidInput(s)) => s,
            other => panic!("expected invalid input, got {other:?}"),
        };
        // Whitespace padding keeps the JSON valid, so only the cap can reject it.
        let cap = usize::try_from(bundle::MAX_MANIFEST_BYTES).unwrap();
        let mut body = fixture("factored_2").to_string();
        body.push_str(&" ".repeat(cap - body.len()));
        fs::write(&path, &body).unwrap();
        AudioManifest::load(&root).unwrap();
        body.push(' ');
        fs::write(&path, &body).unwrap();
        assert!(error().contains("exceeds 1048576 bytes"));

        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();
        assert!(error().contains("invalid bundle file"));
        fs::remove_dir(&path).unwrap();
        #[cfg(unix)]
        {
            let outside = dir.path().join("outside.json");
            fs::write(&outside, fixture("factored_2").to_string()).unwrap();
            std::os::unix::fs::symlink(&outside, &path).unwrap();
            assert!(error().contains("symlink escape"));
            fs::remove_file(&path).unwrap();
        }

        // Malformed JSON and invalid manifest errors in PreflightedAudioBundle::open
        // include the manifest path.
        fs::write(&path, b"{not valid json").unwrap();
        let err = PreflightedAudioBundle::open(&root).unwrap_err().to_string();
        assert!(err.contains(MANIFEST), "{err}");

        let mut bad = fixture("factored_2");
        bad["manifest_version"] = json!(99);
        fs::write(&path, bad.to_string()).unwrap();
        let err = PreflightedAudioBundle::open(&root).unwrap_err().to_string();
        assert!(err.contains(MANIFEST), "{err}");
    }

    #[test]
    fn preflighted_bundle_pins_canonical_root_and_does_not_reread_manifest() {
        use sha2::{Digest, Sha256};

        let dir = tempfile::tempdir().unwrap();
        let bundle_a = dir.path().join("bundle-a");
        let bundle_b = dir.path().join("bundle-b");
        fs::create_dir_all(bundle_a.join("onnx")).unwrap();
        fs::create_dir_all(bundle_b.join("onnx")).unwrap();

        // Give bundle A a checksum matching B's model bytes (not A's), so reading A
        // fails with SHA-256 mismatch while reading B would pass SHA-256 and fail with
        // malformed ONNX.
        let model_a = b"audio-model-from-bundle-a";
        let model_b = b"audio-model-from-bundle-b";
        let sha_b = format!("{:x}", Sha256::digest(model_b));

        let mut data = fixture("factored_2");
        data["onnx_sha256"] = json!(sha_b);
        let manifest_a = bundle_a.join(MANIFEST);
        fs::write(&manifest_a, data.to_string()).unwrap();
        fs::write(bundle_a.join("onnx/model.onnx"), model_a).unwrap();

        fs::write(bundle_b.join(MANIFEST), data.to_string()).unwrap();
        fs::write(bundle_b.join("onnx/model.onnx"), model_b).unwrap();

        let preflighted = PreflightedAudioBundle::open(&bundle_a).unwrap();
        assert_eq!(preflighted.root(), bundle_a.canonicalize().unwrap());

        // Corrupting the manifest on disk does not affect load().
        fs::write(&manifest_a, b"{corrupt").unwrap();
        assert!(matches!(
            preflighted.clone().load(),
            Err(PortError::InvalidInput(s)) if s.contains("SHA-256 mismatch")
        ));

        #[cfg(unix)]
        {
            use std::{process::Command, sync::mpsc, thread, time::Duration};
            // Retargeting a bundle-directory symlink between open(&link) and load()
            // still reads the model from A (not B) and never reopens the manifest.
            fs::write(&manifest_a, data.to_string()).unwrap();
            let link = dir.path().join("active-audio-bundle");
            std::os::unix::fs::symlink(&bundle_a, &link).unwrap();
            let pinned = PreflightedAudioBundle::open(&link).unwrap();
            assert_eq!(pinned.root(), bundle_a.canonicalize().unwrap());

            fs::remove_file(&link).unwrap();
            std::os::unix::fs::symlink(&bundle_b, &link).unwrap();
            fs::remove_file(&manifest_a).unwrap();
            assert!(matches!(
                pinned.clone().load(),
                Err(PortError::InvalidInput(s)) if s.contains("SHA-256 mismatch")
            ));

            // Replacing the manifest with a symlink escape does not affect load().
            let outside = dir.path().join("outside.json");
            fs::write(&outside, b"{corrupt").unwrap();
            std::os::unix::fs::symlink(&outside, &manifest_a).unwrap();
            assert!(matches!(
                pinned.clone().load(),
                Err(PortError::InvalidInput(s)) if s.contains("SHA-256 mismatch")
            ));

            // Replacing the manifest with a FIFO does not block or affect load().
            fs::remove_file(&manifest_a).unwrap();
            assert!(
                Command::new("mkfifo")
                    .arg(&manifest_a)
                    .status()
                    .unwrap()
                    .success()
            );
            let (tx, rx) = mpsc::channel();
            thread::spawn(move || {
                tx.send(pinned.load().map(drop)).unwrap();
            });
            let result = rx
                .recv_timeout(Duration::from_secs(10))
                .expect("load() must not read or block on FIFO manifest");
            assert!(matches!(
                result,
                Err(PortError::InvalidInput(s)) if s.contains("SHA-256 mismatch")
            ));
            fs::remove_file(&manifest_a).unwrap();
        }
    }
}
