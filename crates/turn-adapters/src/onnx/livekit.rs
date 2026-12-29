use super::*;
use tokenizers::Tokenizer;

const END: &str = "<|im_end|>";
// English operating point and context limits from LiveKit v1.2.2 turn-detector.
const DEFAULT_THRESHOLD: f64 = 0.0289;
const MAX_HISTORY_TURNS: usize = 6;
const MAX_HISTORY_TOKENS: usize = 128;

fn prompt(history: &[ConversationTurn], text: &str) -> String {
    chat_prompt(history, text, MAX_HISTORY_TURNS, normalize, false)
}
pub(super) fn chat_prompt(
    history: &[ConversationTurn],
    text: &str,
    limit: usize,
    normalize: fn(&str) -> String,
    qwen: bool,
) -> String {
    let mut turns: Vec<(ConversationRole, String)> = Vec::new();
    for turn in &history[history.len().saturating_sub(limit)..] {
        let content = normalize(&turn.text);
        if content.is_empty() {
            continue;
        }
        if let Some((role, prev)) = turns.last_mut()
            && *role == turn.role
        {
            prev.push(' ');
            prev.push_str(&content);
        } else {
            turns.push((turn.role, content));
        }
    }
    let current = normalize(text);
    if !current.is_empty() {
        if let Some((role, prev)) = turns.last_mut()
            && *role == ConversationRole::User
        {
            prev.push(' ');
            prev.push_str(&current);
        } else {
            turns.push((ConversationRole::User, current));
        }
    } else if !matches!(turns.last(), Some((ConversationRole::User, _))) {
        turns.push((ConversationRole::User, String::new()));
    }
    let mut result = String::new();
    for (idx, (role, content)) in turns.iter().enumerate() {
        let role = match role {
            ConversationRole::User => "user",
            ConversationRole::Assistant => "assistant",
        };
        if qwen {
            result.push_str(&format!("<|im_start|>{role}\n{content}"));
            if idx + 1 < turns.len() {
                result.push_str("<|im_end|>\n");
            }
            continue;
        }
        result.push_str(&format!("<|im_start|><|{role}|>{content}"));
        if idx + 1 < turns.len() {
            result.push_str(END);
        }
    }
    result
}

#[derive(Clone)]
pub struct LiveKitOnnxDecision {
    spec: DecisionModelSpec,
    tokenizer: Arc<Tokenizer>,
    end: usize,
    model: Arc<Mutex<Session>>,
    threshold: f64,
}

impl LiveKitOnnxDecision {
    /// Load a local LiveKit English model directory.
    pub fn new(root: impl AsRef<Path>) -> Result<Self, PortError> {
        let root = root.as_ref();
        let mut tokenizer = Tokenizer::from_file(root.join("tokenizer.json")).map_err(backend)?;
        tokenizer
            .with_truncation(None)
            .map_err(backend)?
            .with_padding(None);
        let end = tokenizer
            .token_to_id(END)
            .ok_or_else(|| PortError::InvalidInput("missing <|im_end|> token".into()))?;
        Ok(Self {
            spec: DecisionModelSpec {
                model_id: "livekit-turn-detector".into(),
                model_version: "v1.2.2-en".into(),
                question_version: "v1-binary-ignore-unmodeled".into(),
                required_evidence: EvidenceRequirement::TextOnly,
                supported_schemas: vec![DecisionSchema::TurnAction],
            },
            tokenizer: Arc::new(tokenizer),
            end: usize::try_from(end).map_err(backend)?,
            model: Arc::new(Mutex::new(session(&root.join("onnx/model_q8.onnx"))?)),
            threshold: DEFAULT_THRESHOLD,
        })
    }
    pub fn with_threshold(mut self, threshold: f64) -> Result<Self, PortError> {
        if !(threshold > 0. && threshold < 1.) {
            return Err(PortError::InvalidInput(
                "threshold must lie strictly between zero and one".into(),
            ));
        }
        self.threshold = threshold;
        Ok(self)
    }
    fn infer(&self, text: String) -> Result<f64, PortError> {
        let encoding = self.tokenizer.encode(text, false).map_err(backend)?;
        let ids = encoding.get_ids();
        let ids = &ids[ids.len().saturating_sub(MAX_HISTORY_TOKENS)..];
        if ids.is_empty() {
            return Err(backend("empty LiveKit encoding"));
        }
        let shape = [1, ids.len()];
        let input = Tensor::from_array((
            shape,
            ids.iter().copied().map(i64::from).collect::<Vec<_>>(),
        ))
        .map_err(backend)?;
        let mut inputs = ort::inputs!["input_ids"=>input];
        let mut model = self.model.lock().map_err(backend)?;
        if model.inputs().iter().any(|x| x.name() == "attention_mask") {
            let mask = Tensor::from_array((shape, vec![1i64; ids.len()])).map_err(backend)?;
            inputs.push(("attention_mask".into(), mask.into()));
        }
        let outputs = model.run(inputs).map_err(backend)?;
        let (shape, values) = outputs[0].try_extract_tensor::<f32>().map_err(backend)?;
        extract_probability(shape, values, self.end)
    }
}
#[async_trait]
impl TurnDecisionPort for LiveKitOnnxDecision {
    fn models_ignore(&self) -> bool {
        false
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
        let start = Instant::now();
        check(cancel)?;
        validate_evidence(self.spec(), &i.evidence)?;
        if i.schema != DecisionSchema::TurnAction {
            return Err(PortError::InvalidInput("expected turn action".into()));
        }
        let transcript = i
            .evidence
            .transcript
            .as_ref()
            .ok_or_else(|| PortError::InvalidInput("missing transcript".into()))?;
        let this = self.clone();
        let text = prompt(&i.history, &transcript.text);
        let p = rescale(
            tokio::task::spawn_blocking(move || this.infer(text))
                .await
                .map_err(backend)??,
            self.threshold,
        );
        check(cancel)?;
        Ok(decision::prediction(
            self.spec(),
            i,
            DecisionDistribution::TurnAction(
                TurnActionDistribution::new(p, 1. - p, 0.).map_err(backend)?,
            ),
            u64::try_from(start.elapsed().as_millis()).map_err(backend)?,
        ))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn history_normalization_and_open_user() {
        let history: Vec<_> = (0..7)
            .map(|n| ConversationTurn {
                role: if n % 2 == 0 {
                    ConversationRole::Assistant
                } else {
                    ConversationRole::User
                },
                text: n.to_string(),
                stream_ms: 0,
                was_truncated: false,
            })
            .collect();
        assert_eq!(
            prompt(&history, "Wait, don't go — yet!"),
            "<|im_start|><|user|>1<|im_end|><|im_start|><|assistant|>2<|im_end|><|im_start|><|user|>3<|im_end|><|im_start|><|assistant|>4<|im_end|><|im_start|><|user|>5<|im_end|><|im_start|><|assistant|>6<|im_end|><|im_start|><|user|>wait don't go - yet"
        );
        let merged = vec![ConversationTurn {
            role: ConversationRole::User,
            text: "Hello,".into(),
            stream_ms: 0,
            was_truncated: false,
        }];
        assert_eq!(prompt(&merged, "World!"), "<|im_start|><|user|>hello world");
    }
    #[test]
    fn calibrated_odds() {
        assert_eq!(rescale(0.0289, DEFAULT_THRESHOLD), 0.5);
        assert_eq!(rescale(0., 0.2), 0.);
        assert_eq!(rescale(1., 0.2), 1.);
        assert_eq!(rescale(0.5, 0.2), 0.8);
    }
    #[test]
    fn scalar_prob_and_final_softmax() {
        assert!((extract_probability(&[1], &[0.42], 2).unwrap() - 0.42).abs() < 1e-6);
        assert!((extract_probability(&[1, 1], &[0.0289], 2).unwrap() - 0.0289).abs() < 1e-6);
        assert!(extract_probability(&[1], &[1.5], 2).is_err());
        assert_eq!(
            extract_probability(&[1, 2, 2], &[5., -5., 1000., 1000.], 1).unwrap(),
            0.5
        );
        assert!(extract_probability(&[1, 1, 2], &[0., 1.], 2).is_err());
        assert!(extract_probability(&[1, 1, 2], &[0., f32::NAN], 0).is_err());
    }
}
