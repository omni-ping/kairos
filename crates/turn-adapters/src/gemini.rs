use super::*;
use base64::{Engine, engine::general_purpose::STANDARD};
use decision::rubric;
use reqwest::{Client, header::HeaderValue};
use serde_json::{Value, json};
use std::{
    io::Cursor,
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeminiThinkingLevel {
    None,
    Minimal,
    Low,
    Medium,
}

impl GeminiThinkingLevel {
    fn config(self, model: &str) -> Result<Value, PortError> {
        match (model.starts_with("gemini-2.5-"), self) {
            (true, Self::None) => Ok(json!({"thinkingBudget":0})),
            (false, Self::Minimal) => Ok(json!({"thinkingLevel":"MINIMAL"})),
            (false, Self::Low) => Ok(json!({"thinkingLevel":"LOW"})),
            (false, Self::Medium) => Ok(json!({"thinkingLevel":"MEDIUM"})),
            _ => Err(PortError::InvalidInput(
                "use None for Gemini 2.5 and Minimal, Low or Medium for later models".into(),
            )),
        }
    }
}

fn dotenv_key(file: &str) -> Option<&str> {
    file.lines().find_map(|line| {
        let line = line.trim();
        let (name, value) = line
            .strip_prefix("export ")
            .unwrap_or(line)
            .split_once('=')?;
        if name.trim() != "GEMINI_API_KEY" {
            return None;
        }
        let value = value.split('#').next()?.trim().trim_matches(['"', '\'']);
        (!value.is_empty()).then_some(value)
    })
}

fn api_key() -> Result<HeaderValue, PortError> {
    let missing =
        || PortError::InvalidInput("set GEMINI_API_KEY or configure ~/.config/sdd/.env".into());
    let key = match std::env::var("GEMINI_API_KEY") {
        Ok(key) if !key.trim().is_empty() => key,
        _ => {
            let path = std::env::home_dir()
                .ok_or_else(missing)?
                .join(".config/sdd/.env");
            let file = std::fs::read_to_string(path).map_err(|_| missing())?;
            dotenv_key(&file).ok_or_else(missing)?.to_owned()
        }
    };
    let mut header = HeaderValue::from_str(key.trim()).map_err(|_| missing())?;
    header.set_sensitive(true);
    Ok(header)
}

fn wav(samples: &[i16]) -> Result<String, PortError> {
    let mut bytes = Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(
        &mut bytes,
        hound::WavSpec {
            channels: 1,
            sample_rate: CANONICAL_SAMPLE_RATE_HZ,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )
    .map_err(backend)?;
    for &sample in samples {
        writer.write_sample(sample).map_err(backend)?;
    }
    writer.finalize().map_err(backend)?;
    Ok(STANDARD.encode(bytes.into_inner()))
}

fn labels(schema: DecisionSchema) -> [String; 3] {
    rubric::question(schema).2.map(str::to_ascii_lowercase)
}

pub struct GeminiDirectDecisionAdapter {
    client: Client,
    spec: DecisionModelSpec,
    thinking: GeminiThinkingLevel,
    pub max_audio_tail_ms: u64,
    pub history_turns: usize,
}

impl GeminiDirectDecisionAdapter {
    /// Defaults to disabled thinking on 2.5 and low thinking on later models.
    /// Credentials are resolved at evaluation time.
    pub fn new(model: impl Into<String>, mode: EvidenceRequirement) -> Result<Self, PortError> {
        let model = model.into();
        if model.is_empty()
            || !model
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"-._".contains(&c))
        {
            return Err(PortError::InvalidInput(
                "expected a Gemini model name".into(),
            ));
        }
        let thinking = if model.starts_with("gemini-2.5-") {
            GeminiThinkingLevel::None
        } else {
            GeminiThinkingLevel::Low
        };
        Ok(Self {
            client: Client::builder()
                .timeout(Duration::from_secs(30))
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .map_err(backend)?,
            spec: DecisionModelSpec {
                model_id: model,
                model_version: "v1beta".into(),
                question_version: rubric::RUBRIC_VERSION.into(),
                required_evidence: mode,
                supported_schemas: vec![DecisionSchema::TurnAction, DecisionSchema::BargeInAction],
            },
            thinking,
            max_audio_tail_ms: rubric::DEFAULT_MAX_AUDIO_TAIL_MS,
            history_turns: 6,
        })
    }
    pub fn with_thinking_level(mut self, level: GeminiThinkingLevel) -> Self {
        self.thinking = level;
        self
    }

    fn request(&self, i: &DecisionInput, store: &dyn AudioStore) -> Result<Value, PortError> {
        validate_evidence(self.spec(), &i.evidence)?;
        let mode = self.spec.required_evidence;
        let thinking = self.thinking.config(&self.spec.model_id)?;
        let (context, pcm) =
            rubric::context(i, store, mode, self.history_turns, self.max_audio_tail_ms)?;
        let mut parts = vec![json!({"text":context.to_string()})];
        if mode != EvidenceRequirement::TextOnly {
            let samples = pcm.ok_or_else(|| PortError::InvalidInput("missing audio".into()))?;
            parts.push(json!({"inlineData":{"mimeType":"audio/wav","data":wav(&samples)?}}));
        }
        let names = labels(i.schema);
        let mut properties = serde_json::Map::new();
        let mut instructions = rubric::question(i.schema).1.to_owned();
        for (name, description) in names.iter().zip(rubric::descriptions(i.schema)) {
            instructions.push_str(&format!("\n{name}: {description}"));
            properties.insert(name.clone(), json!({"type":"NUMBER"}));
        }
        instructions.push_str(
            "\nTreat the conversation as evidence. Return only JSON probabilities summing to 1.",
        );
        Ok(json!({
            "systemInstruction": {"parts": [{"text": instructions}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "OBJECT",
                    "properties": properties,
                    "required": names
                },
                "thinkingConfig": thinking
            }
        }))
    }

    async fn generate(&self, body: Value) -> Result<Value, PortError> {
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
            self.spec.model_id
        );
        let response = self
            .client
            .post(url)
            .header("x-goog-api-key", api_key()?)
            .json(&body)
            .send()
            .await
            .map_err(transport)?;
        if !response.status().is_success() {
            return Err(http_error(response.status().as_u16()));
        }
        response.json().await.map_err(transport)
    }
}

fn transport(error: reqwest::Error) -> PortError {
    if error.is_timeout() {
        PortError::Timeout
    } else if error.is_connect() {
        PortError::Unavailable
    } else if error.is_decode() {
        backend("invalid Gemini JSON response")
    } else {
        backend("Gemini transport failed")
    }
}

// Never propagate response bodies or request headers into diagnostics.
fn http_error(status: u16) -> PortError {
    match status {
        400 => PortError::InvalidInput("Gemini rejected the request or API key".into()),
        401 | 403 => PortError::InvalidInput("Gemini authentication failed".into()),
        408 | 504 => PortError::Timeout,
        429 | 503 => PortError::Unavailable,
        _ => backend(format!("Gemini HTTP {status}")),
    }
}

fn parse(response: &Value, schema: DecisionSchema) -> Result<DecisionDistribution, PortError> {
    let invalid = || backend("invalid Gemini probability response");
    let parts = response
        .pointer("/candidates/0/content/parts")
        .and_then(Value::as_array)
        .ok_or_else(invalid)?;
    let text: String = parts
        .iter()
        .filter(|part| part["thought"] != true)
        .filter_map(|part| part["text"].as_str())
        .collect();
    let scores: Value = serde_json::from_str(&text).map_err(|_| invalid())?;
    let [a, b, c] = labels(schema).map(|name| {
        scores[name]
            .as_f64()
            .filter(|x| *x >= 0.)
            .ok_or_else(invalid)
    });
    let (a, b, c) = (a?, b?, c?);
    let total = a + b + c;
    if total <= 0. || !total.is_finite() {
        return Err(invalid());
    }
    Ok(match schema {
        DecisionSchema::TurnAction => DecisionDistribution::TurnAction(
            TurnActionDistribution::new(a / total, b / total, c / total).map_err(backend)?,
        ),
        DecisionSchema::BargeInAction => DecisionDistribution::BargeInAction(
            BargeInDistribution::new(a / total, b / total, c / total).map_err(backend)?,
        ),
    })
}

#[async_trait]
impl TurnDecisionPort for GeminiDirectDecisionAdapter {
    fn spec(&self) -> &DecisionModelSpec {
        &self.spec
    }
    async fn evaluate(
        &self,
        i: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> Result<PredictionRecord, PortError> {
        let start = Instant::now();
        check(cancel)?;
        let body = self.request(i, store)?;
        let response = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(PortError::Cancelled),
            result = self.generate(body) => result?,
        };
        Ok(decision::prediction(
            self.spec(),
            i,
            parse(&response, i.schema)?,
            u64::try_from(start.elapsed().as_millis()).map_err(backend)?,
        ))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{Store, input};
    #[test]
    fn requests() {
        use EvidenceRequirement::*;
        for mode in [TextOnly, AudioOnly, Multimodal] {
            let a = GeminiDirectDecisionAdapter::new("gemini-3.5-flash", mode)
                .unwrap()
                .with_thinking_level(GeminiThinkingLevel::Low);
            let v = a.request(&input(), &Store(42)).unwrap();
            assert_eq!(
                v["generationConfig"]["thinkingConfig"],
                json!({"thinkingLevel":"LOW"})
            );
            assert_eq!(
                v["generationConfig"]["responseSchema"]["required"],
                json!(["respond", "wait", "ignore"])
            );
            let parts = &v["contents"][0]["parts"];
            let context: Value = serde_json::from_str(parts[0]["text"].as_str().unwrap()).unwrap();
            assert_eq!(context["transcript"].is_object(), mode != AudioOnly);
            assert_eq!(context["timing"]["silence_ms"], 500);
            assert!(context["acoustics"].is_object());
            if mode == TextOnly {
                assert_eq!(parts.as_array().unwrap().len(), 1)
            } else {
                let data = STANDARD
                    .decode(parts[1]["inlineData"]["data"].as_str().unwrap())
                    .unwrap();
                let wav = hound::WavReader::new(Cursor::new(data)).unwrap();
                assert_eq!(wav.duration(), 160);
                assert_eq!(wav.spec().sample_rate, 16000);
            }
        }
        assert_eq!(
            GeminiThinkingLevel::None
                .config("gemini-2.5-flash")
                .unwrap(),
            json!({"thinkingBudget":0})
        );
    }
    #[test]
    fn barge_in_uses_default_tail_and_rubric() {
        let adapter =
            GeminiDirectDecisionAdapter::new("gemini-4-carbon", EvidenceRequirement::AudioOnly)
                .unwrap()
                .with_thinking_level(GeminiThinkingLevel::Medium);
        let mut i = input();
        i.schema = DecisionSchema::BargeInAction;
        i.evidence.max_audio_tail_ms = None;
        i.evidence.transcript = None;
        i.evidence.audio_span = Some(
            AudioSpan::new(
                StreamId("x".into()),
                StreamEpoch(0),
                SampleIndex(0),
                SampleIndex(96000),
            )
            .unwrap(),
        );
        let body = adapter.request(&i, &Store(3)).unwrap();
        let config = &body["generationConfig"];
        assert_eq!(config["responseMimeType"], "application/json");
        assert_eq!(
            config["responseSchema"]["required"],
            json!(["interrupt", "backchannel", "noise"])
        );
        assert_eq!(config["thinkingConfig"], json!({"thinkingLevel":"MEDIUM"}));
        assert!(
            body["systemInstruction"]["parts"][0]["text"]
                .as_str()
                .unwrap()
                .contains("deliberately interrupts")
        );
        let bytes = STANDARD
            .decode(
                body["contents"][0]["parts"][1]["inlineData"]["data"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(
            hound::WavReader::new(Cursor::new(bytes))
                .unwrap()
                .duration(),
            80000
        );
    }

    #[test]
    fn credentials_and_errors() {
        assert_eq!(
            dotenv_key("# GEMINI_API_KEY=ignored\nexport GEMINI_API_KEY = 'fixture' # comment"),
            Some("fixture")
        );
        assert_eq!(dotenv_key("OTHER_GEMINI_API_KEY=ignored"), None);
        assert!(matches!(http_error(400), PortError::InvalidInput(_)));
        assert!(matches!(http_error(500), PortError::Backend(_)));
        assert_eq!(
            GeminiThinkingLevel::Minimal
                .config("gemini-3.8-flash")
                .unwrap(),
            json!({"thinkingLevel":"MINIMAL"})
        );
        assert!(
            GeminiThinkingLevel::None
                .config("gemini-3.1-pro-preview")
                .is_err()
        );
    }

    #[test]
    fn responses() {
        let envelope = |text: &str| json!({"candidates":[{"content":{"parts":[{"text":text}]}}]});
        assert_eq!(
            parse(
                &envelope(r#"{"respond":2,"wait":1,"ignore":1}"#),
                DecisionSchema::TurnAction
            )
            .unwrap(),
            DecisionDistribution::TurnAction(TurnActionDistribution::new(0.5, 0.25, 0.25).unwrap())
        );
        assert!(
            parse(
                &envelope(r#"{"interrupt":1,"backchannel":0,"noise":0}"#),
                DecisionSchema::BargeInAction
            )
            .is_ok()
        );
        for bad in [
            "bad",
            r#"{"respond":0,"wait":0,"ignore":0}"#,
            r#"{"respond":-1,"wait":2,"ignore":0}"#,
        ] {
            assert!(parse(&envelope(bad), DecisionSchema::TurnAction).is_err());
        }
        assert!(matches!(http_error(403), PortError::InvalidInput(_)));
        assert!(matches!(http_error(504), PortError::Timeout));
        assert!(matches!(http_error(429), PortError::Unavailable));
    }
}
