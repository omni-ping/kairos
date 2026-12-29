//! Unified local multimodal TurnNet ONNX bundle (`turnnet_manifest.json`).
//!
//! Combines `audio_encoder_q8.onnx`, `text_encoder_q8.onnx`, and `fusion_head.onnx` into one
//! `TurnDecisionPort` (`EvidenceRequirement::Multimodal`, `models_ignore() = true`) with:
//! - SHA-256 verification of all three ONNX models via [`bundle::VerifiedModel`].
//! - Parallel audio prefetching via [`TurnDecisionPort::prefetch_audio`] alongside STT.
//! - Per-pause caching of both audio and text encoder outputs, re-scoring `live_audio_span`
//!   only when trailing silence grows by at least 250 ms while reusing cached text features.
//! - Exact causal transcript normalization (`strip_trailing_punct`) matching training & parity.
use super::{
    bundle::{self, checked_lock, invalid},
    *,
};
use serde::Deserialize;
use tokenizers::Tokenizer;

pub(super) const CALIBRATED: &str = "local-turnnet-v1-bundle-calibrated";
const MANIFEST: &str = "turnnet_manifest.json";
const WINDOW_MS: u64 = 8000;
/// Minimum additional live silence samples (250 ms at 16 kHz) before re-encoding audio.
const LIVE_RESCORE_STEP_SAMPLES: u64 = 4000;
const MAX_HISTORY_TURNS: usize = 2;

fn one() -> f64 {
    1.
}
fn default_true() -> bool {
    true
}
fn default_rms_center() -> f64 {
    -25.0
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurnNetManifest {
    manifest_version: u32,
    pub model_id: String,
    pub model_version: String,
    pub license: String,
    #[serde(default = "default_true")]
    pub strip_trailing_punct: bool,
    #[serde(default)]
    pub fusion_mode: Option<String>,
    audio_onnx_file: String,
    audio_onnx_sha256: Option<String>,
    text_onnx_file: String,
    text_onnx_sha256: Option<String>,
    fusion_onnx_file: String,
    fusion_onnx_sha256: Option<String>,
    tokenizer_file: String,
    embedding_dim: usize,
    max_text_tokens: usize,
    sample_rate_hz: u32,
    window_ms: u64,
    #[serde(default = "one")]
    pub temperature: f64,
    #[serde(default)]
    pub eot_bias: f64,
    #[serde(default = "one")]
    pub ignore_temperature: f64,
    #[serde(default)]
    pub ignore_bias: f64,
    #[serde(default)]
    pub ignore_prior_shift: f64,
    /// Optional monotone silence-duration log-odds slope (`w_log_silence_ms * ln(1 + silence_ms)`).
    #[serde(default)]
    pub w_log_silence_ms: f64,
    /// Optional upper bound on `silence_ms` passed into `w_log_silence_ms * ln(1 + min(silence_ms, cap))`.
    /// Prevents unbounded silence ramps from overriding strong HOLD predictions during long pauses.
    #[serde(default)]
    pub silence_ms_cap: Option<u64>,
    /// Optional acoustic loudness slope for IGNORE (`w_ignore_rms_dbfs * (rms_dbfs - rms_dbfs_center)`).
    /// Negative values increase IGNORE probability for quieter far-field side-talk.
    #[serde(default)]
    pub w_ignore_rms_dbfs: f64,
    #[serde(default = "default_rms_center")]
    pub rms_dbfs_center: f64,
}

impl TurnNetManifest {
    /// Whether `root` is a TurnNet bundle directory.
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

    pub fn validate(&self) -> Result<(), PortError> {
        if self.manifest_version != 1
            || [&self.model_id, &self.model_version, &self.license]
                .iter()
                .any(|s| s.trim().is_empty())
        {
            return Err(invalid(
                "expected v1 TurnNet manifest with model identity and license",
            ));
        }
        for file in [
            &self.audio_onnx_file,
            &self.text_onnx_file,
            &self.fusion_onnx_file,
            &self.tokenizer_file,
        ] {
            bundle::check_relative(file)?;
        }
        for sha in [
            self.audio_onnx_sha256.as_deref(),
            self.text_onnx_sha256.as_deref(),
            self.fusion_onnx_sha256.as_deref(),
        ] {
            bundle::check_sha256(sha)?;
        }
        if self.embedding_dim == 0 || self.max_text_tokens == 0 {
            return Err(invalid(
                "expected positive embedding_dim and max_text_tokens",
            ));
        }
        if self.sample_rate_hz != CANONICAL_SAMPLE_RATE_HZ || self.window_ms != WINDOW_MS {
            return Err(invalid("expected 16000 Hz audio and an 8000 ms window"));
        }
        if [self.temperature, self.ignore_temperature]
            .iter()
            .any(|t| !t.is_finite() || *t <= 0.)
            || [
                self.eot_bias,
                self.ignore_bias,
                self.ignore_prior_shift,
                self.w_log_silence_ms,
                self.w_ignore_rms_dbfs,
                self.rms_dbfs_center,
            ]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(invalid("invalid TurnNet calibration"));
        }
        if self.silence_ms_cap == Some(0) {
            return Err(invalid("expected positive silence_ms_cap"));
        }
        Ok(())
    }

    /// Every calibration field that differs from its identity value.
    pub fn calibration(&self) -> Vec<(&'static str, f64)> {
        let mut fields: Vec<(&'static str, f64)> = [
            ("temperature", self.temperature, 1.),
            ("eot_bias", self.eot_bias, 0.),
            ("ignore_temperature", self.ignore_temperature, 1.),
            ("ignore_bias", self.ignore_bias, 0.),
            ("ignore_prior_shift", self.ignore_prior_shift, 0.),
            ("w_log_silence_ms", self.w_log_silence_ms, 0.),
            ("w_ignore_rms_dbfs", self.w_ignore_rms_dbfs, 0.),
        ]
        .into_iter()
        .filter(|(_, value, identity)| value != identity)
        .map(|(name, value, _)| (name, value))
        .collect();
        if let Some(cap) = self.silence_ms_cap {
            fields.push(("silence_ms_cap", cap as f64));
        }
        if self.w_ignore_rms_dbfs != 0. {
            fields.push(("rms_dbfs_center", self.rms_dbfs_center));
        }
        fields
    }

    pub fn calibrated(&self) -> bool {
        !self.calibration().is_empty()
    }

    pub fn distribution(&self, z_ign: f64, z_eot: f64) -> Result<TurnActionDistribution, PortError> {
        self.distribution_with_context(z_ign, z_eot, 0.0, 0.0)
    }

    pub fn silence_term(&self, silence_ms: u64) -> f64 {
        if self.w_log_silence_ms != 0.0 {
            let eff_silence_ms = self
                .silence_ms_cap
                .map_or(silence_ms, |cap| silence_ms.min(cap));
            self.w_log_silence_ms * (eff_silence_ms as f64).ln_1p()
        } else {
            0.0
        }
    }

    pub fn distribution_with_context(
        &self,
        z_ign: f64,
        z_eot: f64,
        silence_term: f64,
        rms_term: f64,
    ) -> Result<TurnActionDistribution, PortError> {
        if !z_ign.is_finite() || !z_eot.is_finite() || !silence_term.is_finite() || !rms_term.is_finite() {
            return Err(backend("non-finite TurnNet logits"));
        }
        bundle::factored(
            z_ign / self.ignore_temperature
                + self.ignore_bias
                + self.ignore_prior_shift
                + rms_term,
            z_eot / self.temperature + self.eot_bias + silence_term,
        )
    }
}

/// Strip trailing ASR punctuation and whitespace identically to `build_turnnet_v1.py`.
pub fn strip_trailing_punct(text: &str) -> String {
    let trimmed = text.trim();
    trimmed
        .trim_end_matches(|c: char| {
            c.is_whitespace() || matches!(c, '.' | ',' | '?' | '!' | ';' | ':' | '-' | '\u{2026}')
        })
        .to_owned()
}

/// Keep the trailing `max_tokens` tokens so long conversation history or long
/// utterances never truncate the end of the user's current turn.
pub fn truncate_keep_tail(raw_ids: &[u32], max_tokens: usize, eos_token_id: i64) -> Vec<i64> {
    if raw_ids.is_empty() || max_tokens == 0 {
        return vec![eos_token_id];
    }
    let start = raw_ids.len().saturating_sub(max_tokens);
    raw_ids[start..].iter().copied().map(i64::from).collect()
}

/// Format open Qwen chat prompt identically to `build_turnnet_v1.py::format_qwen_chat_open`.
pub fn format_prompt(
    history: &[ConversationTurn],
    current_text: &str,
    drop_trail_punct: bool,
) -> String {
    let mut out = String::new();
    let start = history.len().saturating_sub(MAX_HISTORY_TURNS);
    for turn in &history[start..] {
        let txt = turn.text.trim();
        if txt.is_empty() {
            continue;
        }
        let role = match turn.role {
            ConversationRole::User => "user",
            ConversationRole::Assistant => "assistant",
        };
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(txt);
        out.push_str("<|im_end|>\n");
    }
    let cur = if drop_trail_punct {
        strip_trailing_punct(current_text)
    } else {
        current_text.trim().to_owned()
    };
    out.push_str("<|im_start|>user\n");
    out.push_str(&cur);
    out
}

#[derive(Clone, Debug)]
pub struct PreflightedTurnNetBundle {
    root: std::path::PathBuf,
    manifest: TurnNetManifest,
}

impl PreflightedTurnNetBundle {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, PortError> {
        let root = dir.as_ref().canonicalize().map_err(backend)?;
        let manifest_path = root.join(MANIFEST);
        let data =
            bundle::read(&root, MANIFEST, bundle::MAX_MANIFEST_BYTES).map_err(|e| match e {
                PortError::InvalidInput(msg) => PortError::InvalidInput(format!(
                    "invalid TurnNet manifest {}: {msg}",
                    manifest_path.display()
                )),
                other => backend(format!(
                    "failed to read TurnNet manifest {}: {other}",
                    manifest_path.display()
                )),
            })?;
        let manifest: TurnNetManifest = serde_json::from_slice(&data).map_err(|e| {
            backend(format!(
                "invalid TurnNet manifest {}: {e}",
                manifest_path.display()
            ))
        })?;
        manifest.validate()?;
        for file in [
            &manifest.audio_onnx_file,
            &manifest.text_onnx_file,
            &manifest.fusion_onnx_file,
            &manifest.tokenizer_file,
        ] {
            bundle::open(&root, file).map_err(|e| {
                invalid(&format!(
                    "missing or invalid TurnNet bundle file {}: {e}",
                    root.join(file).display()
                ))
            })?;
        }
        Ok(Self { root, manifest })
    }

    pub fn load(self) -> Result<LocalOnnxTurnNetDecision, PortError> {
        LocalOnnxTurnNetDecision::load_canonical(&self.root, self.manifest)
    }
}

#[derive(Clone)]
struct CachedAudio {
    stream_id: StreamId,
    epoch: StreamEpoch,
    start: SampleIndex,
    end: SampleIndex,
    logits: [f32; 2],
    emb: Vec<f32>,
}

#[derive(Clone)]
struct CachedText {
    prompt: String,
    logits: [f32; 2],
    emb: Vec<f32>,
}

#[derive(Clone)]
pub struct LocalOnnxTurnNetDecision {
    spec: DecisionModelSpec,
    manifest: Arc<TurnNetManifest>,
    audio_model: Arc<Mutex<Session>>,
    text_model: Arc<Mutex<Session>>,
    fusion_model: Arc<Mutex<Session>>,
    tokenizer: Arc<Tokenizer>,
    eos_token_id: i64,
    audio_cache: Arc<Mutex<Option<CachedAudio>>>,
    text_cache: Arc<Mutex<Option<CachedText>>>,
}

impl LocalOnnxTurnNetDecision {
    /// 16 kHz samples in the 8000 ms window.
    pub const WINDOW_SAMPLES: usize = 128_000;

    pub fn from_bundle(root: impl AsRef<Path>) -> Result<Self, PortError> {
        let root = root.as_ref().canonicalize().map_err(backend)?;
        let m = TurnNetManifest::load(&root)?;
        Self::load_canonical(&root, m)
    }

    fn load_canonical(root: &Path, m: TurnNetManifest) -> Result<Self, PortError> {
        let audio_model = bundle::VerifiedModel::read(
            root,
            &m.audio_onnx_file,
            m.audio_onnx_sha256.as_deref(),
        )?
        .session()?;
        let text_model = bundle::VerifiedModel::read(
            root,
            &m.text_onnx_file,
            m.text_onnx_sha256.as_deref(),
        )?
        .session()?;
        let fusion_model = bundle::VerifiedModel::read(
            root,
            &m.fusion_onnx_file,
            m.fusion_onnx_sha256.as_deref(),
        )?
        .session()?;

        let tok_path = bundle::resolve(root, &m.tokenizer_file)?;
        let mut tokenizer = Tokenizer::from_file(&tok_path).map_err(backend)?;
        tokenizer
            .with_truncation(None)
            .map_err(backend)?
            .with_padding(None);
        let eos_token_id = tokenizer
            .token_to_id("<|im_end|>")
            .map(i64::from)
            .unwrap_or(151_645);

        let spec = DecisionModelSpec {
            model_id: m.model_id.clone(),
            model_version: m.model_version.clone(),
            question_version: if m.calibrated() {
                CALIBRATED
            } else {
                "local-turnnet-v1"
            }
            .into(),
            required_evidence: EvidenceRequirement::Multimodal,
            supported_schemas: vec![DecisionSchema::TurnAction],
        };

        Ok(Self {
            spec,
            manifest: Arc::new(m),
            audio_model: Arc::new(Mutex::new(audio_model)),
            text_model: Arc::new(Mutex::new(text_model)),
            fusion_model: Arc::new(Mutex::new(fusion_model)),
            tokenizer: Arc::new(tokenizer),
            eos_token_id,
            audio_cache: Arc::new(Mutex::new(None)),
            text_cache: Arc::new(Mutex::new(None)),
        })
    }

    pub fn manifest(&self) -> &TurnNetManifest {
        &self.manifest
    }

    fn run_audio_sync(
        &self,
        pcm: &[i16],
        cancel: &CancellationToken,
    ) -> Result<([f32; 2], Vec<f32>), PortError> {
        check(cancel)?;
        let features = log_mel(pcm);
        let input = Tensor::from_array(([1, 80, 800], features)).map_err(backend)?;
        let mut model = checked_lock(cancel, || self.audio_model.lock().map_err(backend))?;
        let outputs = model
            .run(ort::inputs!["input_features" => input])
            .map_err(backend)?;
        let (_, logits) = outputs
            .get("audio_logits")
            .ok_or_else(|| backend("missing audio_logits output"))?
            .try_extract_tensor::<f32>()
            .map_err(backend)?;
        let (_, emb) = outputs
            .get("audio_emb")
            .ok_or_else(|| backend("missing audio_emb output"))?
            .try_extract_tensor::<f32>()
            .map_err(backend)?;
        if logits.len() != 2 || emb.len() != self.manifest.embedding_dim {
            return Err(backend("unexpected TurnNet audio encoder output shapes"));
        }
        Ok(([logits[0], logits[1]], emb.to_vec()))
    }

    fn run_text_sync(
        &self,
        prompt: &str,
        cancel: &CancellationToken,
    ) -> Result<([f32; 2], Vec<f32>), PortError> {
        check(cancel)?;
        let encoding = self.tokenizer.encode(prompt, false).map_err(backend)?;
        let ids = truncate_keep_tail(
            encoding.get_ids(),
            self.manifest.max_text_tokens,
            self.eos_token_id,
        );
        let seq = ids.len();
        let input_ids = Tensor::from_array(([1, seq], ids)).map_err(backend)?;
        let attention_mask =
            Tensor::from_array(([1, seq], vec![1i64; seq])).map_err(backend)?;
        let mut model = checked_lock(cancel, || self.text_model.lock().map_err(backend))?;
        let outputs = model
            .run(ort::inputs![
                "input_ids" => input_ids,
                "attention_mask" => attention_mask
            ])
            .map_err(backend)?;
        let (_, logits) = outputs
            .get("text_logits")
            .ok_or_else(|| backend("missing text_logits output"))?
            .try_extract_tensor::<f32>()
            .map_err(backend)?;
        let (_, emb) = outputs
            .get("text_emb")
            .ok_or_else(|| backend("missing text_emb output"))?
            .try_extract_tensor::<f32>()
            .map_err(backend)?;
        if logits.len() != 2 || emb.len() != self.manifest.embedding_dim {
            return Err(backend("unexpected TurnNet text encoder output shapes"));
        }
        Ok(([logits[0], logits[1]], emb.to_vec()))
    }

    fn run_fusion_sync(
        &self,
        audio_logits: [f32; 2],
        audio_emb: Vec<f32>,
        text_logits: [f32; 2],
        text_emb: Vec<f32>,
        modality_mask: [f32; 2],
        cancel: &CancellationToken,
    ) -> Result<(f64, f64), PortError> {
        check(cancel)?;
        let d = self.manifest.embedding_dim;
        let ae = Tensor::from_array(([1, d], audio_emb)).map_err(backend)?;
        let al = Tensor::from_array(([1, 2], audio_logits.to_vec())).map_err(backend)?;
        let te = Tensor::from_array(([1, d], text_emb)).map_err(backend)?;
        let tl = Tensor::from_array(([1, 2], text_logits.to_vec())).map_err(backend)?;
        let mm = Tensor::from_array(([1, 2], modality_mask.to_vec())).map_err(backend)?;
        let mut model = checked_lock(cancel, || self.fusion_model.lock().map_err(backend))?;
        let outputs = model
            .run(ort::inputs![
                "audio_emb" => ae,
                "audio_logits" => al,
                "text_emb" => te,
                "text_logits" => tl,
                "modality_mask" => mm
            ])
            .map_err(backend)?;
        let (_, values) = outputs
            .get("logits")
            .ok_or_else(|| backend("missing fusion logits output"))?
            .try_extract_tensor::<f32>()
            .map_err(backend)?;
        if values.len() != 2 {
            return Err(backend("unexpected TurnNet fusion logits shape"));
        }
        Ok((f64::from(values[0]), f64::from(values[1])))
    }

    /// Run full multimodal inference on raw 16 kHz PCM + preformatted prompt for parity verification.
    pub async fn infer_for_parity(
        &self,
        pcm: Vec<i16>,
        prompt: String,
    ) -> Result<(f64, f64, TurnActionDistribution), PortError> {
        let this = self.clone();
        tokio::task::spawn_blocking(move || {
            let cancel = CancellationToken::new();
            let (al, ae) = this.run_audio_sync(&pcm, &cancel)?;
            let (tl, te) = this.run_text_sync(&prompt, &cancel)?;
            let (z_ign, z_eot) =
                this.run_fusion_sync(al, ae, tl, te, [1.0, 1.0], &cancel)?;
            let dist = this.manifest.distribution(z_ign, z_eot)?;
            Ok((z_ign, z_eot, dist))
        })
        .await
        .map_err(backend)?
    }

    fn select_audio_span<'a>(&self, i: &'a DecisionInput) -> Result<&'a AudioSpan, PortError> {
        i.evidence
            .live_audio_span
            .as_ref()
            .or(i.evidence.audio_span.as_ref())
            .ok_or_else(|| invalid("missing audio span"))
    }

    fn read_span_tail(
        span: &AudioSpan,
        max_tail_ms: Option<u64>,
        store: &dyn AudioStore,
    ) -> Result<Vec<i16>, PortError> {
        let ms = max_tail_ms.unwrap_or(WINDOW_MS).min(WINDOW_MS);
        let start = SampleIndex(
            span.end()
                .0
                .saturating_sub(ms.saturating_mul(16))
                .max(span.start().0),
        );
        if start == span.end() {
            return Err(invalid("empty audio"));
        }
        store.read_pcm_i16(
            &AudioSpan::new(span.stream_id.clone(), span.epoch, start, span.end())
                .map_err(backend)?,
        )
    }

    fn cached_audio_hit(&self, span: &AudioSpan) -> Option<([f32; 2], Vec<f32>)> {
        let guard = self.audio_cache.lock().ok()?;
        let cached = guard.as_ref()?;
        if cached.stream_id == span.stream_id
            && cached.epoch == span.epoch
            && cached.start == span.start()
            && span.end().0 >= cached.end.0
            && span.end().0 - cached.end.0 < LIVE_RESCORE_STEP_SAMPLES
        {
            Some((cached.logits, cached.emb.clone()))
        } else {
            None
        }
    }

    fn cached_text_hit(&self, prompt: &str) -> Option<([f32; 2], Vec<f32>)> {
        let guard = self.text_cache.lock().ok()?;
        let cached = guard.as_ref()?;
        if cached.prompt == prompt {
            Some((cached.logits, cached.emb.clone()))
        } else {
            None
        }
    }
}

#[async_trait]
impl TurnDecisionPort for LocalOnnxTurnNetDecision {
    fn models_ignore(&self) -> bool {
        true
    }

    fn spec(&self) -> &DecisionModelSpec {
        &self.spec
    }

    async fn prefetch_audio(
        &self,
        input: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> Result<(), PortError> {
        check(cancel)?;
        let span = self.select_audio_span(input)?.clone();
        if self.cached_audio_hit(&span).is_some() {
            return Ok(());
        }
        let pcm = Self::read_span_tail(&span, input.evidence.max_audio_tail_ms, store)?;
        let this = self.clone();
        let token = cancel.clone();
        tokio::task::spawn_blocking(move || {
            let (logits, emb) = this.run_audio_sync(&pcm, &token)?;
            let (start, end) = (span.start(), span.end());
            if let Ok(mut guard) = this.audio_cache.lock() {
                *guard = Some(CachedAudio {
                    stream_id: span.stream_id,
                    epoch: span.epoch,
                    start,
                    end,
                    logits,
                    emb,
                });
            }
            Ok(())
        })
        .await
        .map_err(backend)?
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
        let span = self.select_audio_span(i)?.clone();
        let cached_audio = self.cached_audio_hit(&span);
        let pcm = if cached_audio.is_none() {
            Some(Self::read_span_tail(
                &span,
                i.evidence.max_audio_tail_ms,
                store,
            )?)
        } else {
            None
        };
        let transcript = i
            .evidence
            .transcript
            .as_ref()
            .ok_or_else(|| invalid("missing transcript"))?;
        let prompt = format_prompt(
            &i.history,
            &transcript.text,
            self.manifest.strip_trailing_punct,
        );
        let cached_text = self.cached_text_hit(&prompt);

        let silence_term = self.manifest.silence_term(i.timing.silence_ms);
        let rms_term = match i.evidence.audio_levels {
            Some(lvl) if self.manifest.w_ignore_rms_dbfs != 0.0 => {
                self.manifest.w_ignore_rms_dbfs
                    * (f64::from(lvl.rms_dbfs) - self.manifest.rms_dbfs_center)
            }
            _ => 0.0,
        };

        let this = self.clone();
        let token = cancel.clone();
        let dist = tokio::task::spawn_blocking(move || {
            let (al, ae) = match cached_audio {
                Some(hit) => hit,
                None => {
                    let pcm = pcm.as_deref().ok_or_else(|| backend("missing PCM"))?;
                    let (logits, emb) = this.run_audio_sync(pcm, &token)?;
                    let (start, end) = (span.start(), span.end());
                    if let Ok(mut guard) = this.audio_cache.lock() {
                        *guard = Some(CachedAudio {
                            stream_id: span.stream_id,
                            epoch: span.epoch,
                            start,
                            end,
                            logits,
                            emb: emb.clone(),
                        });
                    }
                    (logits, emb)
                }
            };
            let (tl, te) = match cached_text {
                Some(hit) => hit,
                None => {
                    let (logits, emb) = this.run_text_sync(&prompt, &token)?;
                    if let Ok(mut guard) = this.text_cache.lock() {
                        *guard = Some(CachedText {
                            prompt,
                            logits,
                            emb: emb.clone(),
                        });
                    }
                    (logits, emb)
                }
            };
            let (z_ign, z_eot) = this.run_fusion_sync(al, ae, tl, te, [1.0, 1.0], &token)?;
            this.manifest
                .distribution_with_context(z_ign, z_eot, silence_term, rms_term)
        })
        .await
        .map_err(backend)??;

        check(cancel)?;
        Ok(decision::prediction(
            self.spec(),
            i,
            DecisionDistribution::TurnAction(dist),
            u64::try_from(start.elapsed().as_millis()).map_err(backend)?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn strip_trailing_punct_matches_python() {
        assert_eq!(
            strip_trailing_punct("I'm worried that it might..."),
            "I'm worried that it might"
        );
        assert_eq!(strip_trailing_punct("Hello? "), "Hello");
        assert_eq!(strip_trailing_punct("wait\u{2026}"), "wait");
        assert_eq!(strip_trailing_punct("  ...  "), "");
    }

    #[test]
    fn format_prompt_matches_python_qwen_chat_open() {
        let hist = vec![
            ConversationTurn {
                role: ConversationRole::Assistant,
                text: "How can I help?".into(),
                stream_ms: 0,
                was_truncated: false,
            },
            ConversationTurn {
                role: ConversationRole::User,
                text: "  ".into(),
                stream_ms: 0,
                was_truncated: false,
            },
        ];
        assert_eq!(
            format_prompt(&hist, "Well, I think.", true),
            "<|im_start|>assistant\nHow can I help?<|im_end|>\n<|im_start|>user\nWell, I think"
        );
        assert_eq!(
            format_prompt(&[], "Easy to use.", true),
            "<|im_start|>user\nEasy to use"
        );
    }

    #[test]
    fn truncate_keep_tail_preserves_current_utterance() {
        let raw: Vec<u32> = (0..250).collect();
        let kept = truncate_keep_tail(&raw, 192, 151643);
        assert_eq!(kept.len(), 192);
        assert_eq!(kept[0], 58);
        assert_eq!(kept[191], 249);
        assert_eq!(truncate_keep_tail(&[10, 20], 192, 151643), vec![10, 20]);
        assert_eq!(truncate_keep_tail(&[], 192, 151643), vec![151643]);
    }

    #[test]
    fn manifest_validation_and_distribution() {
        let v = json!({
            "manifest_version": 1,
            "model_id": "kairos-turnnet-v1",
            "model_version": "v1-multimodal-q8",
            "license": "apache-2.0",
            "strip_trailing_punct": true,
            "fusion_mode": "linear",
            "audio_onnx_file": "audio_encoder_q8.onnx",
            "text_onnx_file": "text_encoder_q8.onnx",
            "fusion_onnx_file": "fusion_head.onnx",
            "tokenizer_file": "tokenizer.json",
            "embedding_dim": 512,
            "max_text_tokens": 192,
            "sample_rate_hz": 16000,
            "window_ms": 8000,
            "temperature": 1.0,
            "eot_bias": 0.0,
            "ignore_temperature": 1.0,
            "ignore_bias": 0.0,
            "ignore_prior_shift": 0.0
        });
        let m: TurnNetManifest = serde_json::from_value(v).unwrap();
        m.validate().unwrap();
        assert!(!m.calibrated());
        let d = m.distribution(-10.0, 0.0).unwrap();
        assert!((d.respond - 0.5).abs() < 1e-4);
        assert!(d.ignore < 1e-4);
    }

    #[test]
    fn silence_ms_cap_clamps_hazard_and_validates() {
        let mut m: TurnNetManifest = serde_json::from_value(json!({
            "manifest_version": 1,
            "model_id": "kairos-turnnet-v21",
            "model_version": "v2",
            "license": "apache-2.0",
            "audio_onnx_file": "audio_encoder_q8.onnx",
            "text_onnx_file": "text_encoder_w4.onnx",
            "fusion_onnx_file": "fusion_head.onnx",
            "tokenizer_file": "tokenizer.json",
            "embedding_dim": 512,
            "max_text_tokens": 192,
            "sample_rate_hz": 16000,
            "window_ms": 8000,
            "w_log_silence_ms": 3.2,
            "silence_ms_cap": 1200
        }))
        .unwrap();
        m.validate().unwrap();
        assert!((m.silence_term(900) - 3.2 * 900.0_f64.ln_1p()).abs() < 1e-9);
        assert!((m.silence_term(1200) - 3.2 * 1200.0_f64.ln_1p()).abs() < 1e-9);
        assert!((m.silence_term(3000) - m.silence_term(1200)).abs() < 1e-9);
        m.silence_ms_cap = Some(0);
        assert!(m.validate().is_err());
    }
}
