//! Calibration order is logits / temperature, softmax, then threshold odds rescale.
//! Pre-normalized heads skip the first two steps. A nonidentity bundle owns calibration.
use super::{
    bundle::{self, checked_lock, invalid},
    *,
};
use serde::Deserialize;
use std::fs;
use tokenizers::Tokenizer;
pub(crate) const CALIBRATED: &str = "local-eot-v1-bundle-calibrated";

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
enum Format {
    #[serde(rename = "probabilities_2")]
    Probabilities2,
    #[serde(rename = "logits_2")]
    Logits2,
    #[serde(rename = "logits_3")]
    Logits3,
    #[serde(rename = "probabilities_3")]
    Probabilities3,
    #[serde(rename = "factored_2")]
    Factored2,
    #[serde(rename = "scalar_prob")]
    ScalarProb,
    #[serde(rename = "causal_eou_token")]
    CausalEouToken,
}
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Prompt {
    PlainText,
    TurnsenseUser,
    #[serde(alias = "livekit_chat")]
    LivekitIm,
    QwenChat,
}
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Normalization {
    None,
    LowercaseStripPunct,
}
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Side {
    Left,
    Right,
}
fn one() -> f64 {
    1.
}
fn half() -> f64 {
    0.5
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EotManifest {
    manifest_version: u32,
    pub model_id: String,
    pub model_version: String,
    pub license: String,
    onnx_file: String,
    onnx_sha256: Option<String>,
    tokenizer_file: String,
    models_ignore: bool,
    format: Format,
    respond_index: usize,
    pub wait_index: Option<usize>,
    #[serde(default)]
    pub ignore_index: Option<usize>,
    #[serde(default = "one")]
    pub ignore_temperature: f64,
    #[serde(default)]
    pub eot_bias: f64,
    #[serde(default)]
    pub ignore_bias: f64,
    #[serde(default)]
    pub ignore_prior_shift: f64,
    eou_token: Option<String>,
    prompt_template: Prompt,
    normalize_text: Normalization,
    add_special_tokens: bool,
    truncation_side: Side,
    max_history_turns: usize,
    max_tokens: usize,
    pad_to_max_length: bool,
    pad_token_id: Option<u32>,
    #[serde(default = "one")]
    pub temperature: f64,
    #[serde(default = "half")]
    pub threshold: f64,
}

impl EotManifest {
    pub fn load(root: impl AsRef<Path>) -> Result<Self, PortError> {
        let m: Self = serde_json::from_slice(
            &fs::read(root.as_ref().join("eot_manifest.json")).map_err(backend)?,
        )
        .map_err(backend)?;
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
        if !matches!(self.manifest_version, 1 | 2)
            || [&self.model_id, &self.model_version, &self.license]
                .iter()
                .any(|s| s.trim().is_empty())
        {
            return Err(invalid(
                "expected v1 or v2 EOT manifest with model identity and license",
            ));
        }
        for file in [&self.onnx_file, &self.tokenizer_file] {
            bundle::check_relative(file)?;
        }
        bundle::check_sha256(self.onnx_sha256.as_deref())?;
        let heads = (self.respond_index, self.wait_index, self.ignore_index);
        let valid = match self.format {
            Format::Logits3 | Format::Probabilities3 => {
                matches!(heads,(r,Some(w),Some(i)) if r<3 && w<3 && i<3 && r!=w && r!=i && w!=i)
            }
            Format::Factored2 => matches!(heads, (0, None, Some(1)) | (1, None, Some(0))),
            _ => matches!(heads, (0, Some(1), None) | (1, Some(0), None)),
        };
        if !valid || self.models_ignore != self.ignore_index.is_some() {
            return Err(invalid("inconsistent EOT indices or ignore capability"));
        }
        if self.models_ignore && self.threshold != 0.5 {
            return Err(invalid("threshold rescaling requires binary output"));
        }
        if !self.ignore_temperature.is_finite()
            || self.ignore_temperature <= 0.
            || [self.ignore_bias, self.eot_bias, self.ignore_prior_shift]
                .iter()
                .any(|v| !v.is_finite())
        {
            return Err(invalid("invalid factored calibration"));
        }
        if self.format == Format::CausalEouToken
            && self.eou_token.as_ref().is_none_or(|s| s.is_empty())
        {
            return Err(invalid("missing eou_token"));
        }
        if self.max_tokens == 0 || self.pad_to_max_length && self.pad_token_id.is_none() {
            return Err(invalid(
                "expected positive max_tokens and explicit padding ID when padding",
            ));
        }
        if !(self.temperature.is_finite()
            && self.temperature > 0.
            && self.threshold > 0.
            && self.threshold < 1.)
        {
            return Err(invalid("invalid temperature or threshold"));
        }
        if matches!(
            self.format,
            Format::Probabilities2 | Format::Probabilities3 | Format::ScalarProb
        ) && self.temperature != 1.
        {
            return Err(invalid("cannot temperature-scale probabilities"));
        }
        Ok(())
    }
    fn preferred_output(&self) -> &'static str {
        match self.format {
            Format::Probabilities2 | Format::Probabilities3 | Format::ScalarProb => "probabilities",
            _ => "logits",
        }
    }
    fn calibrated(&self) -> bool {
        self.temperature != 1.
            || self.threshold != 0.5
            || self.ignore_temperature != 1.
            || self.eot_bias != 0.
            || self.ignore_bias != 0.
            || self.ignore_prior_shift != 0.
    }
    fn prompt(&self, history: &[ConversationTurn], text: &str) -> String {
        let norm: fn(&str) -> String = match self.normalize_text {
            Normalization::None => str::to_owned,
            Normalization::LowercaseStripPunct => normalize,
        };
        match self.prompt_template {
            Prompt::PlainText => {
                let t = norm(text);
                if self.models_ignore && t.is_empty() {
                    " ".into()
                } else {
                    t
                }
            }
            Prompt::TurnsenseUser => format!("<|user|> {}", norm(text)),
            p => livekit::chat_prompt(
                history,
                text,
                self.max_history_turns,
                norm,
                matches!(p, Prompt::QwenChat),
            ),
        }
    }
    fn encode(
        &self,
        tok: &Tokenizer,
        history: &[ConversationTurn],
        text: &str,
    ) -> Result<(Vec<i64>, Vec<i64>), PortError> {
        let enc = tok
            .encode(self.prompt(history, text), self.add_special_tokens)
            .map_err(backend)?;
        let all = enc.get_ids();
        if all.is_empty() && !self.models_ignore {
            return Err(invalid("empty token sequence"));
        }
        let n = all.len().min(self.max_tokens);
        let start = match self.truncation_side {
            Side::Left => all.len() - n,
            Side::Right => 0,
        };
        let mut ids: Vec<_> = all[start..start + n]
            .iter()
            .copied()
            .map(i64::from)
            .collect();
        let mut mask = vec![1; n];
        if ids.is_empty() && !self.pad_to_max_length {
            ids.push(i64::from(self.pad_token_id.unwrap_or_default()));
            mask.push(0);
        }
        if self.pad_to_max_length {
            ids.try_reserve(self.max_tokens - n).map_err(backend)?;
            mask.try_reserve(self.max_tokens - n).map_err(backend)?;
            ids.resize(
                self.max_tokens,
                i64::from(self.pad_token_id.ok_or_else(|| invalid("missing pad ID"))?),
            );
            mask.resize(self.max_tokens, 0);
        }
        Ok((ids, mask))
    }
    fn distribution(
        &self,
        shape: &[i64],
        values: &[f32],
        end: Option<usize>,
        active: usize,
    ) -> Result<TurnActionDistribution, PortError> {
        let Some(ig) = self.ignore_index else {
            let p = self.score(shape, values, end, active)?;
            return TurnActionDistribution::new(p, 1. - p, 0.).map_err(backend);
        };
        let r = self.respond_index;
        let new = |p, w, i| TurnActionDistribution::new(p, w, i).map_err(backend);
        match self.format {
            Format::Factored2
                if shape == [1, 2] && values.len() == 2 && values.iter().all(|x| x.is_finite()) =>
            {
                bundle::factored(
                    f64::from(values[ig]) / self.ignore_temperature
                        + self.ignore_bias
                        + self.ignore_prior_shift,
                    f64::from(values[r]) / self.temperature + self.eot_bias,
                )
            }
            Format::Logits3 | Format::Probabilities3 if shape == [1, 3] && values.len() == 3 => {
                let w = self
                    .wait_index
                    .ok_or_else(|| invalid("missing wait index"))?;
                if self.format == Format::Logits3 {
                    let p = |idx| softmax(values, idx, self.temperature);
                    return new(p(r)?, p(w)?, p(ig)?);
                }
                let sum = values.iter().copied().map(f64::from).sum::<f64>();
                if values.iter().any(|x| !(0.0..=1.).contains(x)) || (sum - 1.).abs() > 1e-3 {
                    return Err(backend("invalid three-class probabilities"));
                }
                let p = |idx: usize| f64::from(values[idx]) / sum;
                new(p(r), p(w), p(ig))
            }
            _ => Err(backend("invalid ignore-model output shape or values")),
        }
    }
    fn score(
        &self,
        shape: &[i64],
        values: &[f32],
        end: Option<usize>,
        active: usize,
    ) -> Result<f64, PortError> {
        match self.format {
            Format::ScalarProb if matches!(shape, [1] | [1, 1]) => {
                probability(values).map(f64::from)
            }
            Format::CausalEouToken => causal_probability(
                shape,
                values,
                end.ok_or_else(|| invalid("missing end token"))?,
                Some(active),
                self.temperature,
            ),
            Format::Logits2 if shape == [1, 2] && values.len() == 2 => {
                softmax(values, self.respond_index, self.temperature)
            }
            Format::Probabilities2 if shape == [1, 2] && values.len() == 2 => {
                let p = f64::from(values[self.respond_index]);
                let w = f64::from(
                    values[self
                        .wait_index
                        .ok_or_else(|| invalid("missing wait index"))?],
                );
                let sum = p + w;
                if !(0.0..=1.).contains(&p) || !(0.0..=1.).contains(&w) || (sum - 1.).abs() > 1e-3 {
                    return Err(backend(format!("invalid binary probabilities: {values:?}")));
                }
                Ok(p / sum)
            }
            _ => Err(backend(format!(
                "unexpected {:?} output {shape:?}",
                self.format
            ))),
        }
    }
}

/// An EOT bundle whose canonical root and manifest have been preflighted once.
/// Loading consumes this bound pair without re-reading `eot_manifest.json` or
/// re-canonicalizing the caller's path.
#[derive(Clone, Debug)]
pub struct PreflightedEotBundle {
    root: std::path::PathBuf,
    manifest: EotManifest,
}

impl PreflightedEotBundle {
    /// Canonicalize `dir` once, read and validate `eot_manifest.json` via the bounded
    /// contained loader (1 MiB cap, `O_NONBLOCK | O_NOFOLLOW`), and verify its
    /// referenced ONNX and tokenizer files exist as contained regular files under the
    /// canonical root without reading model weights.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, PortError> {
        let root = dir.as_ref().canonicalize().map_err(backend)?;
        let manifest_path = root.join("eot_manifest.json");
        let data =
            bundle::read(&root, "eot_manifest.json", bundle::MAX_MANIFEST_BYTES).map_err(|e| {
                match e {
                    PortError::InvalidInput(msg) => PortError::InvalidInput(format!(
                        "invalid EOT manifest {}: {msg}",
                        manifest_path.display()
                    )),
                    other => backend(format!(
                        "failed to read EOT manifest {}: {other}",
                        manifest_path.display()
                    )),
                }
            })?;
        let manifest: EotManifest = serde_json::from_slice(&data).map_err(|e| {
            backend(format!(
                "invalid EOT manifest {}: {e}",
                manifest_path.display()
            ))
        })?;
        manifest.validate().map_err(|e| match e {
            PortError::InvalidInput(msg) => PortError::InvalidInput(format!(
                "invalid EOT manifest {}: {msg}",
                manifest_path.display()
            )),
            other => backend(format!(
                "invalid EOT manifest {}: {other}",
                manifest_path.display()
            )),
        })?;
        bundle::open(&root, &manifest.onnx_file).map_err(|e| {
            invalid(&format!(
                "missing or invalid EOT ONNX file {}: {e}",
                root.join(&manifest.onnx_file).display()
            ))
        })?;
        bundle::open(&root, &manifest.tokenizer_file).map_err(|e| {
            invalid(&format!(
                "missing or invalid EOT tokenizer file {}: {e}",
                root.join(&manifest.tokenizer_file).display()
            ))
        })?;
        Ok(Self { root, manifest })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Load the ONNX model and tokenizer strictly from the canonical root captured
    /// during `open`, using the already-validated manifest without reopening it.
    pub fn load(self) -> Result<LocalOnnxEotDecision, PortError> {
        LocalOnnxEotDecision::load_canonical(&self.root, self.manifest)
    }
}

#[derive(Clone)]
pub struct LocalOnnxEotDecision {
    spec: DecisionModelSpec,
    manifest: Arc<EotManifest>,
    tokenizer: Arc<Tokenizer>,
    model: Arc<Mutex<Session>>,
    end: Option<usize>,
    inputs: Vec<String>,
    output: String,
}
impl LocalOnnxEotDecision {
    pub fn new(root: impl AsRef<Path>) -> Result<Self, PortError> {
        let root = root.as_ref().canonicalize().map_err(backend)?;
        let m = EotManifest::load(&root)?;
        Self::load_canonical(&root, m)
    }
    fn load_canonical(root: &Path, m: EotManifest) -> Result<Self, PortError> {
        let resolve = |name: &str| bundle::resolve(root, name);
        let model = m.verified_model(root)?;
        let mut tok = Tokenizer::from_file(resolve(&m.tokenizer_file)?).map_err(backend)?;
        tok.with_truncation(None)
            .map_err(backend)?
            .with_padding(None);
        let end = if m.format == Format::CausalEouToken {
            let id = m
                .eou_token
                .as_ref()
                .and_then(|t| tok.token_to_id(t))
                .ok_or_else(|| invalid("unknown EOU token"))?;
            Some(usize::try_from(id).map_err(backend)?)
        } else {
            None
        };
        let model = model.session()?;
        let mut inputs = Vec::new();
        for input in model.inputs() {
            match input.name() {
                "input_ids" | "attention_mask" | "token_type_ids" | "position_ids" => {
                    inputs.push(input.name().to_owned())
                }
                _ if matches!(input.dtype(), ort::value::ValueType::Optional(_)) => continue,
                name => return Err(backend(format!("unexpected required input {name}"))),
            }
        }
        if !inputs.iter().any(|s| s == "input_ids") {
            return Err(invalid("missing input_ids"));
        }
        let preferred = m.preferred_output();
        let output = match model.outputs() {
            [only] => only.name().to_owned(),
            many if many.iter().any(|o| o.name() == preferred) => preferred.to_owned(),
            _ => return Err(invalid("ambiguous ONNX outputs")),
        };
        let spec = DecisionModelSpec {
            model_id: m.model_id.clone(),
            model_version: m.model_version.clone(),
            question_version: if m.calibrated() {
                CALIBRATED
            } else {
                "local-eot-v1"
            }
            .into(),
            required_evidence: EvidenceRequirement::TextOnly,
            supported_schemas: vec![DecisionSchema::TurnAction],
        };
        Ok(Self {
            spec,
            manifest: Arc::new(m),
            tokenizer: Arc::new(tok),
            model: Arc::new(Mutex::new(model)),
            inputs,
            output,
            end,
        })
    }
    pub fn manifest(&self) -> &EotManifest {
        &self.manifest
    }
    /// Returns the exact input IDs and attention mask, including padding.
    pub fn tokenize_for_parity(
        &self,
        history: &[ConversationTurn],
        text: &str,
    ) -> Result<(Vec<i64>, Vec<i64>), PortError> {
        self.manifest.encode(&self.tokenizer, history, text)
    }
    /// Respond probability after temperature and softmax, before threshold rescaling.
    pub async fn infer_raw_for_parity(
        &self,
        history: &[ConversationTurn],
        text: &str,
    ) -> Result<f64, PortError> {
        Ok(self
            .infer(history, text, CancellationToken::new())
            .await?
            .respond)
    }
    async fn infer(
        &self,
        history: &[ConversationTurn],
        text: &str,
        cancel: CancellationToken,
    ) -> Result<TurnActionDistribution, PortError> {
        let this = self.clone();
        let history = history.to_vec();
        let text = text.to_owned();
        tokio::task::spawn_blocking(move || {
            check(&cancel)?;
            let (ids, mask) = this.tokenize_for_parity(&history, &text)?;
            let n = ids.len();
            let active = mask.iter().take_while(|&&v| v == 1).count();
            let mut bindings = Vec::new();
            for name in &this.inputs {
                let data = match name.as_str() {
                    "input_ids" => ids.clone(),
                    "attention_mask" => mask.clone(),
                    "token_type_ids" => vec![0; n],
                    "position_ids" => (0..i64::try_from(n).map_err(backend)?).collect(),
                    _ => return Err(invalid("unknown input")),
                };
                let tensor = Tensor::from_array(([1, n], data)).map_err(backend)?;
                bindings.push((name.as_str(), ort::session::SessionInputValue::from(tensor)));
            }
            let mut model = checked_lock(&cancel, || this.model.lock().map_err(backend))?;
            let outputs = model.run(bindings).map_err(backend)?;
            let (shape, values) = outputs
                .get(&this.output)
                .ok_or_else(|| backend("missing EOT output"))?
                .try_extract_tensor::<f32>()
                .map_err(backend)?;
            this.manifest.distribution(shape, values, this.end, active)
        })
        .await
        .map_err(backend)?
    }
    /// Respond probability exactly as `evaluate` reports it, after threshold rescaling,
    /// so the manifest threshold maps to 0.5.
    pub async fn respond_prob_for_parity(
        &self,
        history: &[ConversationTurn],
        text: &str,
    ) -> Result<f64, PortError> {
        Ok(self.distribution_for_parity(history, text).await?.respond)
    }
    pub async fn distribution_for_parity(
        &self,
        history: &[ConversationTurn],
        text: &str,
    ) -> Result<TurnActionDistribution, PortError> {
        self.predict(history, text, CancellationToken::new()).await
    }
    async fn predict(
        &self,
        history: &[ConversationTurn],
        text: &str,
        cancel: CancellationToken,
    ) -> Result<TurnActionDistribution, PortError> {
        let raw = self.infer(history, text, cancel).await?;
        if self.manifest.models_ignore {
            return Ok(raw);
        }
        let p = rescale(raw.respond, self.manifest.threshold);
        TurnActionDistribution::new(p, 1. - p, 0.).map_err(backend)
    }
}
#[async_trait]
impl TurnDecisionPort for LocalOnnxEotDecision {
    fn models_ignore(&self) -> bool {
        self.manifest.models_ignore
    }
    fn spec(&self) -> &DecisionModelSpec {
        &self.spec
    }
    async fn evaluate(
        &self,
        i: &DecisionInput,
        _: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> Result<PredictionRecord, PortError> {
        check(cancel)?;
        validate_evidence(self.spec(), &i.evidence)?;
        if i.schema != DecisionSchema::TurnAction {
            return Err(invalid("expected turn action"));
        }
        let start = Instant::now();
        let t = i
            .evidence
            .transcript
            .as_ref()
            .ok_or_else(|| invalid("missing transcript"))?;
        let d = self.predict(&i.history, &t.text, cancel.clone()).await?;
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
    use serde_json::json;
    fn fixture() -> serde_json::Value {
        json!({
            "manifest_version": 1,
            "model_id": "turnsense",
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
            "truncation_side": "right",
            "max_history_turns": 0,
            "max_tokens": 256,
            "pad_to_max_length": true,
            "pad_token_id": 0
        })
    }
    fn manifest() -> EotManifest {
        serde_json::from_value(fixture()).unwrap()
    }
    #[test]
    fn invalid_bundles() {
        for (key, val) in [
            ("manifest_version", json!(3)),
            ("onnx_file", json!("a/../model.onnx")),
            ("tokenizer_file", json!("/tmp/t")),
            ("onnx_file", json!("C:\\a")),
            ("onnx_sha256", json!("abcd")),
            ("models_ignore", json!(true)),
            ("respond_index", json!(0)),
            ("temperature", json!(2)),
            ("threshold", json!(1)),
            ("max_tokens", json!(0)),
            ("pad_token_id", json!(null)),
            ("format", json!("causal_eou_token")),
        ] {
            let mut v = fixture();
            v[key] = val;
            assert!(
                serde_json::from_value::<EotManifest>(v)
                    .unwrap()
                    .validate()
                    .is_err(),
                "{key}"
            );
        }
    }
    #[test]
    fn turnsense() {
        let m = manifest();
        m.validate().unwrap();
        assert_eq!(m.prompt(&[], "Hi!"), "<|user|> Hi!");
        let mut tok = Tokenizer::new(
            tokenizers::models::wordlevel::WordLevel::builder()
                .vocab(
                    [("<|user|>".to_owned(), 5), ("Hi!".to_owned(), 6)]
                        .into_iter()
                        .collect(),
                )
                .build()
                .unwrap(),
        );
        tok.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::whitespace::WhitespaceSplit,
        ));
        let (ids, mask) = m.encode(&tok, &[], "Hi!").unwrap();
        assert_eq!(ids.len(), 256);
        assert_eq!(&ids[..2], &[5, 6]);
        assert_eq!(&mask[..2], &[1, 1]);
        assert!(ids[2..].iter().chain(&mask[2..]).all(|x| *x == 0));
        assert_eq!(m.score(&[1, 2], &[0.25, 0.75], None, 2).unwrap(), 0.75);
        assert!(m.score(&[1, 2], &[0.5, 0.8], None, 2).is_err());
        let mut m = m;
        m.max_tokens = 1;
        assert_eq!(m.encode(&tok, &[], "Hi!").unwrap().0, [5]);
        m.truncation_side = Side::Left;
        assert_eq!(m.encode(&tok, &[], "Hi!").unwrap().0, [6]);
    }
    #[test]
    fn formats() {
        let mut m = manifest();
        m.format = Format::Logits2;
        m.temperature = 2.;
        let p = m.score(&[1, 2], &[100., 102.], None, 2).unwrap();
        assert!((p - 0.73105858).abs() < 1e-7);
        m.format = Format::CausalEouToken;
        assert_eq!(
            m.score(&[1, 3, 2], &[0., 0., 100., 102., 0., 0.], Some(1), 2)
                .unwrap(),
            p
        );
        m.format = Format::ScalarProb;
        assert!(m.validate().is_err());
        m.temperature = 1.;
        assert_eq!(m.score(&[1, 1], &[0.25], None, 1).unwrap(), 0.25);
        assert!(m.score(&[1], &[-1.], None, 1).is_err());
    }

    #[test]
    fn checksum_before_session_creation() {
        let dir = tempfile::tempdir().unwrap();
        let mut data = fixture();
        data["onnx_file"] = json!("model.onnx");
        data["onnx_sha256"] = json!("0".repeat(64));
        fs::write(dir.path().join("eot_manifest.json"), data.to_string()).unwrap();
        fs::write(dir.path().join("model.onnx"), b"bad model").unwrap();
        assert!(
            matches!(LocalOnnxEotDecision::new(dir.path()),Err(PortError::InvalidInput(s)) if s.contains("SHA-256 mismatch"))
        );
        bundle::write_oversized_model(&dir.path().join("model.onnx"));
        let m = EotManifest::load(dir.path()).unwrap();
        let loaded = LocalOnnxEotDecision::new(dir.path()).map(drop);
        for result in [loaded, m.verify_model(dir.path())] {
            assert!(matches!(
                result,
                Err(PortError::InvalidInput(s)) if s.contains("exceeds 2147483648 bytes")
            ));
        }
    }

    #[test]
    fn preflight_bundle_enforces_contained_regular_capped_manifests_while_load_allows_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("bundle");
        fs::create_dir(&root).unwrap();
        let path = root.join("eot_manifest.json");
        let error = || match PreflightedEotBundle::open(&root) {
            Err(PortError::InvalidInput(s)) => s,
            other => panic!("expected invalid input, got {other:?}"),
        };
        // Whitespace padding keeps the JSON valid, so only the cap can reject it.
        let cap = usize::try_from(bundle::MAX_MANIFEST_BYTES).unwrap();
        let mut body = fixture().to_string();
        body.push_str(&" ".repeat(cap - body.len()));
        fs::write(&path, &body).unwrap();
        // Preflight rejects missing referenced files without reading weights.
        assert!(error().contains("onnx/model.onnx"));
        fs::create_dir_all(root.join("onnx")).unwrap();
        fs::write(root.join("onnx/model.onnx"), b"stub").unwrap();
        assert!(error().contains("tokenizer.json"));
        fs::write(root.join("tokenizer.json"), b"{}").unwrap();
        PreflightedEotBundle::open(&root).unwrap();

        // Exceeding the 1 MiB cap is rejected.
        body.push(' ');
        fs::write(&path, &body).unwrap();
        assert!(error().contains("exceeds 1048576 bytes"));

        // A directory in place of the manifest is rejected.
        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();
        assert!(error().contains("invalid bundle file"));
        fs::remove_dir(&path).unwrap();

        #[cfg(unix)]
        {
            use std::{process::Command, sync::mpsc, thread, time::Duration};
            // A non-preset EOT bundle with a symlinked external manifest still loads,
            // while preset preflight strictly rejects symlink escapes.
            let outside = dir.path().join("outside.json");
            fs::write(&outside, fixture().to_string()).unwrap();
            std::os::unix::fs::symlink(&outside, &path).unwrap();
            EotManifest::load(&root).unwrap();
            assert!(error().contains("symlink escape"));
            fs::remove_file(&path).unwrap();

            // A FIFO in place of the manifest is rejected without blocking.
            assert!(
                Command::new("mkfifo")
                    .arg(&path)
                    .status()
                    .unwrap()
                    .success()
            );
            let root_clone = root.clone();
            let (tx, rx) = mpsc::channel();
            thread::spawn(move || {
                tx.send(PreflightedEotBundle::open(&root_clone)).unwrap();
            });
            let err = match rx
                .recv_timeout(Duration::from_secs(10))
                .expect("FIFO preflight must not block")
            {
                Err(PortError::InvalidInput(s)) => s,
                other => panic!("expected invalid input, got {other:?}"),
            };
            assert!(err.contains("invalid bundle file"), "{err}");
            fs::remove_file(&path).unwrap();
        }

        // Malformed JSON and invalid manifest errors include the manifest path.
        fs::write(&path, b"{not valid json").unwrap();
        let err = PreflightedEotBundle::open(&root).unwrap_err().to_string();
        assert!(err.contains("eot_manifest.json"), "{err}");

        let mut bad = fixture();
        bad["manifest_version"] = json!(99);
        fs::write(&path, bad.to_string()).unwrap();
        let err = PreflightedEotBundle::open(&root).unwrap_err().to_string();
        assert!(err.contains("eot_manifest.json"), "{err}");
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
        let model_a = b"model-from-bundle-a";
        let model_b = b"model-from-bundle-b";
        let sha_b = format!("{:x}", Sha256::digest(model_b));

        let mut data = fixture();
        data["onnx_sha256"] = json!(sha_b);
        let manifest_a = bundle_a.join("eot_manifest.json");
        fs::write(&manifest_a, data.to_string()).unwrap();
        fs::write(bundle_a.join("onnx/model.onnx"), model_a).unwrap();
        fs::write(bundle_a.join("tokenizer.json"), b"{}").unwrap();

        fs::write(bundle_b.join("eot_manifest.json"), data.to_string()).unwrap();
        fs::write(bundle_b.join("onnx/model.onnx"), model_b).unwrap();
        fs::write(bundle_b.join("tokenizer.json"), b"{}").unwrap();

        let preflighted = PreflightedEotBundle::open(&bundle_a).unwrap();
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
            // still reads model/tokenizer from A (not B) and never reopens the manifest.
            fs::write(&manifest_a, data.to_string()).unwrap();
            let link = dir.path().join("active-bundle");
            std::os::unix::fs::symlink(&bundle_a, &link).unwrap();
            let pinned = PreflightedEotBundle::open(&link).unwrap();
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
    #[test]
    fn chat_templates_and_polarity() {
        let mut m = manifest();
        m.respond_index = 0;
        m.wait_index = Some(1);
        assert_eq!(m.score(&[1, 2], &[0.25, 0.75], None, 2).unwrap(), 0.25);
        m.normalize_text = Normalization::LowercaseStripPunct;
        m.prompt_template = Prompt::PlainText;
        assert_eq!(m.prompt(&[], "Hello, THERE!"), "hello there");
        m.prompt_template = Prompt::LivekitIm;
        assert_eq!(m.prompt(&[], "Hello!"), "<|im_start|><|user|>hello");
        m.prompt_template = Prompt::QwenChat;
        m.max_history_turns = 1;
        let history = [ConversationTurn {
            role: ConversationRole::Assistant,
            text: "Hi!".into(),
            stream_ms: 0,
            was_truncated: false,
        }];
        assert_eq!(
            m.prompt(&history, "Hello!"),
            "<|im_start|>assistant\nhi<|im_end|>\n<|im_start|>user\nhello"
        );
    }
    fn three(format: &str) -> EotManifest {
        let mut v = fixture();
        v["manifest_version"] = json!(2);
        v["format"] = json!(format);
        v["models_ignore"] = json!(true);
        if format == "factored_2" {
            v.as_object_mut().unwrap().remove("wait_index");
            v["ignore_index"] = json!(0);
        } else {
            v["ignore_index"] = json!(2);
        }
        serde_json::from_value(v).unwrap()
    }
    #[test]
    fn new_heads_validate_indices_and_preserve_posteriors() {
        for name in ["logits_3", "probabilities_3", "factored_2"] {
            let mut m = three(name);
            m.validate().unwrap();
            assert!(!m.calibrated());
            m.threshold = 0.51;
            assert!(m.validate().is_err());
            m.threshold = 0.5;
            m.models_ignore = false;
            assert!(m.validate().is_err());
            m.models_ignore = true;
            m.wait_index = if m.wait_index.is_some() {
                None
            } else {
                Some(0)
            };
            assert!(m.validate().is_err());
            for ig in [None, Some(1), Some(3)] {
                let mut m = three(name);
                m.ignore_index = ig;
                assert!(m.validate().is_err());
            }
            let m = three(name);
            assert!(
                m.distribution(&[1, 3], &[0., f32::NAN, 1.], None, 1)
                    .is_err()
            );
            assert!(m.distribution(&[3], &[0., 0., 1.], None, 1).is_err());
        }
        let mut m = three("probabilities_3");
        assert_eq!(m.preferred_output(), "probabilities");
        let d = m
            .distribution(&[1, 3], &[0.2, 0.3, 0.5008], None, 1)
            .unwrap();
        assert!((d.respond - 0.3 / 1.0008).abs() < 1e-7);
        assert!((d.respond + d.wait + d.ignore - 1.).abs() < 1e-12);
        for bad in [[0.2, 0.3, 0.502], [-0.1, 0.6, 0.5]] {
            assert!(m.distribution(&[1, 3], &bad, None, 1).is_err());
        }
        m.temperature = 2.;
        assert!(m.validate().is_err());
        let mut m = three("logits_3");
        m.temperature = 2.;
        let d = m
            .distribution(&[1, 3], &[1000., 1002., 1000.], None, 1)
            .unwrap();
        assert!((d.respond / d.wait - 1f64.exp()).abs() < 1e-10);
        assert_eq!(d.wait, d.ignore);
    }
    #[test]
    fn independent_platt_heads() {
        for field in [
            "ignore_temperature",
            "ignore_bias",
            "eot_bias",
            "ignore_prior_shift",
        ] {
            let mut m = three("factored_2");
            let set = |m: &mut EotManifest, v| match field {
                "ignore_temperature" => m.ignore_temperature = v,
                "ignore_bias" => m.ignore_bias = v,
                "eot_bias" => m.eot_bias = v,
                _ => m.ignore_prior_shift = v,
            };
            set(&mut m, 2.);
            assert!(m.calibrated());
            set(&mut m, f64::NAN);
            assert!(m.validate().is_err());
        }
        let mut m = three("factored_2");
        m.ignore_temperature = 0.;
        assert!(m.validate().is_err());
        m.ignore_temperature = 2.;
        m.temperature = 4.;
        m.eot_bias = -1.;
        m.ignore_bias = -2.;
        m.ignore_prior_shift = 1.;
        let d = m.distribution(&[1, 2], &[2., 8.], None, 1).unwrap();
        assert_eq!(d.ignore, 0.5);
        assert!((d.respond / d.wait - 1f64.exp()).abs() < 1e-10);
        assert!(
            m.distribution(&[1, 2], &[f32::INFINITY, 0.], None, 1)
                .is_err()
        );
    }
    #[test]
    fn empty_text_is_encodable_for_ignore() {
        let mut tok = Tokenizer::new(
            tokenizers::models::wordlevel::WordLevel::builder()
                .unk_token("[UNK]".to_owned())
                .vocab([("[UNK]".to_owned(), 1)].into_iter().collect())
                .build()
                .unwrap(),
        );
        tok.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::whitespace::WhitespaceSplit,
        ));
        let mut m = three("factored_2");
        for p in [Prompt::QwenChat, Prompt::LivekitIm, Prompt::PlainText] {
            m.prompt_template = p;
            let (ids, mask) = m.encode(&tok, &[], "").unwrap();
            assert_eq!(ids.len(), 256);
            assert_eq!(mask.len(), 256);
        }
        m.models_ignore = false;
        assert!(m.encode(&tok, &[], "").is_err());
    }
}
