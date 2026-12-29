use super::rubric::*;
use super::*;
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Stdio,
    time::Instant,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::Mutex,
};

pub type SddModality = EvidenceRequirement;

const MULTI_BOOL_QUESTION_VERSION: &str = "v2-multi-bool";
const MULTI_BOOL_IDS: [&str; 4] = [
    "is_addressed",
    "thought_complete",
    "likely_to_continue",
    "is_backchannel",
];

const WARM_BRIDGE_SCRIPT: &str = r#"
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";

const indexPath = process.argv[1];
if (!indexPath) {
  process.stderr.write("warm bridge: missing decisions index path\n");
  process.exit(2);
}

const { parseDecisionRequest, runDecisionBatch } = await import(pathToFileURL(indexPath).href);
const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });

for await (const line of rl) {
  if (!line.trim()) continue;
  let msg;
  try {
    msg = JSON.parse(line);
  } catch (err) {
    process.stdout.write(`${JSON.stringify({ id: null, error: `invalid json: ${err instanceof Error ? err.message : String(err)}` })}\n`);
    continue;
  }
  const id = msg.id ?? null;
  try {
    const parsed = parseDecisionRequest(msg.request, { cwd: msg.cwd, baseDir: msg.cwd });
    const req = { ...parsed, dryRun: parsed.dryRun || Boolean(msg.dryRun) };
    const outcome = await runDecisionBatch(req, { cwd: msg.cwd, provider: msg.provider });
    process.stdout.write(`${JSON.stringify({ id, outcome })}\n`);
  } catch (err) {
    process.stdout.write(`${JSON.stringify({ id, error: err instanceof Error ? err.message : String(err) })}\n`);
  }
}
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SddPromptVersion {
    #[default]
    V1Bare,
    V2Rubric,
}

impl SddPromptVersion {
    fn options(self, schema: DecisionSchema, labels: [&str; 3]) -> Value {
        if self == Self::V1Bare {
            return json!(labels);
        }
        Value::Array(
            labels
                .into_iter()
                .zip(descriptions(schema))
                .map(|(label, description)| json!({ "label": label, "description": description }))
                .collect(),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SddQuestionMode {
    #[default]
    SingleChoice,
    MultiBoolean,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SddTransport {
    #[default]
    Cli,
    WarmBridge,
}

struct WarmBridgeProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl WarmBridgeProcess {
    fn spawn(sdd_root: &Path) -> Result<Self, PortError> {
        let index_path =
            std::path::absolute(sdd_root.join("src/decisions/index.ts")).map_err(backend)?;
        let mut cmd = Command::new("bun");
        cmd.arg("-e").arg(WARM_BRIDGE_SCRIPT).arg(index_path);
        Self::spawn_command(&mut cmd)
    }

    fn spawn_command(cmd: &mut Command) -> Result<Self, PortError> {
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| backend(format!("warm bridge spawn failed: {e}")))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| backend("warm bridge missing stdin pipe"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| backend("warm bridge missing stdout pipe"))?;
        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: 1,
        })
    }

    async fn call(
        &mut self,
        cwd: &Path,
        provider: &str,
        dry_run: bool,
        request: &Value,
        cancel: &CancellationToken,
    ) -> Result<Value, PortError> {
        if let Some(status) = self
            .child
            .try_wait()
            .map_err(|e| backend(format!("warm bridge status check failed: {e}")))?
        {
            return Err(backend(format!(
                "warm bridge exited unexpectedly: {status}"
            )));
        }

        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| backend("warm bridge request id overflow"))?;

        let line = encode_ndjson_request(id, cwd, provider, dry_run, request)?;
        tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(PortError::Cancelled),
            res = async {
                self.stdin.write_all(line.as_bytes()).await?;
                self.stdin.flush().await
            } => {
                res.map_err(|e| backend(format!("warm bridge write failed: {e}")))?;
            }
        }

        let mut response_line = String::new();
        let bytes_read = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(PortError::Cancelled),
            res = self.stdout.read_line(&mut response_line) => {
                res.map_err(|e| backend(format!("warm bridge read failed: {e}")))?
            }
        };
        if bytes_read == 0 {
            return Err(backend("warm bridge closed stdout unexpectedly (EOF)"));
        }

        decode_ndjson_response(&response_line, id)
    }
}

pub struct SddDecisionAdapter {
    bare_spec: DecisionModelSpec,
    rubric_spec: DecisionModelSpec,
    boolean_spec: DecisionModelSpec,
    pub sdd_root: PathBuf,
    pub provider: String,
    pub dry_run: bool,
    pub history_turns: usize,
    pub max_audio_tail_ms: u64,
    pub prompt_version: SddPromptVersion,
    pub question_mode: SddQuestionMode,
    pub transport: SddTransport,
    bridge: Mutex<Option<WarmBridgeProcess>>,
}

fn encode_ndjson_request(
    id: u64,
    cwd: &Path,
    provider: &str,
    dry_run: bool,
    request: &Value,
) -> Result<String, PortError> {
    let mut line = serde_json::to_string(&json!({
        "id": id,
        "cwd": cwd,
        "provider": provider,
        "dryRun": dry_run,
        "request": request,
    }))
    .map_err(|e| backend(format!("warm bridge encode failed: {e}")))?;
    line.push('\n');
    Ok(line)
}

fn decode_ndjson_response(line: &str, expected_id: u64) -> Result<Value, PortError> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Err(backend("warm bridge returned empty response line"));
    }
    let envelope: Value = serde_json::from_str(trimmed)
        .map_err(|e| backend(format!("warm bridge invalid json response: {e}")))?;
    if envelope["id"].as_u64() != Some(expected_id) {
        return Err(backend(format!(
            "warm bridge response id mismatch: expected {expected_id}, got {}",
            envelope["id"]
        )));
    }
    if let Some(err) = envelope["error"].as_str() {
        return Err(failure(err));
    }
    let outcome = envelope
        .get("outcome")
        .filter(|v| v.is_object())
        .ok_or_else(|| backend("warm bridge missing outcome object"))?;
    validate(outcome)?;
    Ok(outcome.clone())
}

fn multi_boolean_questions() -> Value {
    json!([
        {
            "id": "is_addressed",
            "type": "boolean",
            "instructions": "Is the speaker addressing the assistant rather than another person, themselves, or background noise?",
            "trueDescription": "The utterance is directed at the assistant.",
            "falseDescription": "Side talk, bystander speech, self-talk, or non-speech noise not directed at the assistant."
        },
        {
            "id": "thought_complete",
            "type": "boolean",
            "instructions": "Has the speaker finished a complete thought or request that is ready for a response?",
            "trueDescription": "The speaker completed their turn or question.",
            "falseDescription": "The utterance is syntactically, semantically, or prosodically incomplete."
        },
        {
            "id": "likely_to_continue",
            "type": "boolean",
            "instructions": "Is the speaker likely to continue speaking after a brief pause?",
            "trueDescription": "The speaker is pausing mid-thought and will likely keep talking.",
            "falseDescription": "The speaker is yielding the floor and does not intend to continue."
        },
        {
            "id": "is_backchannel",
            "type": "boolean",
            "instructions": "Is the utterance merely a brief backchannel acknowledgement (e.g. 'uh-huh', 'yeah', 'okay') not expecting a substantive reply?",
            "trueDescription": "A brief acknowledgement or filler that does not require the assistant to take the floor.",
            "falseDescription": "A substantive utterance, question, or command rather than a mere backchannel."
        }
    ])
}

fn map_multi_boolean(
    p_addr: f64,
    p_comp: f64,
    p_cont: f64,
    p_back: f64,
) -> Result<TurnActionDistribution, PortError> {
    let actionable = p_addr * (1.0 - p_back);
    let ready = p_comp * (1.0 - p_cont);
    let respond = actionable * ready;
    let wait = actionable * (1.0 - ready);
    let ignore = 1.0 - actionable;
    TurnActionDistribution::new(respond, wait, ignore).map_err(backend)
}

fn extract_boolean_prob(answers: &Value, qid: &str) -> Result<f64, PortError> {
    let answer = if let Some(arr) = answers.as_array() {
        arr.iter()
            .find(|entry| entry["id"].as_str() == Some(qid))
            .ok_or_else(|| backend(format!("missing {qid} answer")))?
    } else {
        answers
            .get(qid)
            .ok_or_else(|| backend(format!("missing {qid} answer")))?
    };
    answer["probability"]
        .as_f64()
        .or_else(|| answer["noul"].as_f64())
        .filter(|x| x.is_finite() && (0.0..=1.0).contains(x))
        .ok_or_else(|| backend(format!("invalid {qid} probability")))
}

fn failure(message: &str) -> PortError {
    let m = message.to_ascii_lowercase();
    if m.contains("budget") {
        backend(format!("budget refusal: {message}"))
    } else if m.contains("timed out") || m.contains("timeout") || m.contains("deadline") {
        PortError::Timeout
    } else if m.contains("cancelled") {
        PortError::Cancelled
    } else if [
        "not_configured",
        "auth",
        "missing_key",
        "api key",
        "api_key",
    ]
    .iter()
    .any(|s| m.contains(s))
    {
        PortError::Unavailable
    } else {
        backend(message)
    }
}

fn validate(v: &Value) -> Result<(), PortError> {
    let result = &v["response"]["results"][0];
    for part in [v, result] {
        if part["ok"] == false || part.get("error").is_some_and(|e| !e.is_null()) {
            return Err(failure(&format!(
                "{} {} {}",
                part["code"], part["errorCode"], part["error"]
            )));
        }
    }
    if let Some(reason) = v["response"]["summary"]["stopped"].as_str() {
        return Err(failure(reason));
    }
    if let Some(err) = v["outputError"].as_str() {
        return Err(backend(err));
    }
    Ok(())
}

impl SddDecisionAdapter {
    pub fn new(mode: SddModality) -> Self {
        let spec = |version: &str| DecisionModelSpec {
            model_id: "gemini-decision-2".into(),
            model_version: "gemini-decision-2".into(),
            question_version: version.into(),
            required_evidence: mode,
            supported_schemas: vec![DecisionSchema::TurnAction, DecisionSchema::BargeInAction],
        };
        Self {
            bare_spec: spec("v1"),
            rubric_spec: spec(RUBRIC_VERSION),
            boolean_spec: spec(MULTI_BOOL_QUESTION_VERSION),
            sdd_root: std::env::var_os("SDD_ROOT")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    std::env::var_os("HOME")
                        .map(|h| PathBuf::from(h).join(".gemini/config/plugins/sdd"))
                        .unwrap_or_else(|| PathBuf::from("sdd"))
                }),
            provider: "gemini".into(),
            dry_run: false,
            history_turns: 6,
            max_audio_tail_ms: DEFAULT_MAX_AUDIO_TAIL_MS,
            prompt_version: SddPromptVersion::default(),
            question_mode: SddQuestionMode::SingleChoice,
            transport: SddTransport::Cli,
            bridge: Mutex::new(None),
        }
    }

    pub fn with_question_mode(mut self, mode: SddQuestionMode) -> Self {
        self.question_mode = mode;
        self
    }

    pub fn with_prompt_version(mut self, version: SddPromptVersion) -> Self {
        self.prompt_version = version;
        self
    }

    pub fn with_transport(mut self, transport: SddTransport) -> Self {
        self.transport = transport;
        self
    }

    fn request(
        &self,
        i: &DecisionInput,
        store: &dyn AudioStore,
        dir: &TempDir,
    ) -> Result<Value, PortError> {
        validate_evidence(self.spec(), &i.evidence)?;
        let (context, pcm) = context(
            i,
            store,
            self.spec().required_evidence,
            self.history_turns,
            self.max_audio_tail_ms,
        )?;
        let mut parts = vec![json!({"type":"text","text":context.to_string()})];
        if self.spec().required_evidence != SddModality::TextOnly {
            let samples = pcm
                .as_deref()
                .ok_or_else(|| PortError::InvalidInput("missing audio".into()))?;
            write_audio(dir, samples)?;
            parts.push(json!({"type":"audio","path":"audio.wav","mimeType":"audio/wav"}))
        }
        let questions = if self.question_mode == SddQuestionMode::MultiBoolean
            && i.schema == DecisionSchema::TurnAction
        {
            multi_boolean_questions()
        } else {
            let (id, instructions, labels) = question(i.schema);
            let options = self.prompt_version.options(i.schema, labels);
            json!([{"id": id, "type": "choice", "instructions": instructions, "options": options}])
        };
        Ok(json!({
            "model": self.spec().model_id,
            "questions": questions,
            "items": [{"id": "turn", "parts": parts}]
        }))
    }

    async fn invoke_cli(
        &self,
        dir: &TempDir,
        req: &Value,
        cancel: &CancellationToken,
        dry: bool,
    ) -> Result<Value, PortError> {
        std::fs::write(dir.0.join("req.json"), req.to_string()).map_err(backend)?;
        let mut cmd = Command::new("bun");
        cmd.current_dir(&dir.0)
            .arg("run")
            .arg(std::path::absolute(self.sdd_root.join("src/cli/decide.ts")).map_err(backend)?)
            .args(["--provider", &self.provider, "--json"]);
        if dry {
            cmd.arg("--dry-run");
        }
        let out = run(cmd.args(["req.json", "res.json"]), cancel).await?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        let v: Value = serde_json::from_slice(&out.stdout)
            .map_err(|e| failure(&format!("decide {}: {stderr} ({e})", out.status)))?;
        validate(&v)?;
        if !out.status.success() {
            return Err(failure(&format!("decide {}: {stderr}", out.status)));
        }
        Ok(v)
    }

    async fn invoke_warm_bridge(
        &self,
        dir: &TempDir,
        req: &Value,
        cancel: &CancellationToken,
        dry: bool,
    ) -> Result<Value, PortError> {
        let mut guard = self.bridge.lock().await;
        check(cancel)?;
        if guard.is_none() {
            *guard = Some(WarmBridgeProcess::spawn(&self.sdd_root)?);
        }
        let result = match guard.as_mut() {
            Some(proc) => proc.call(&dir.0, &self.provider, dry, req, cancel).await,
            None => Err(backend("warm bridge not initialized")),
        };
        if result.is_err() {
            // Drop dead or desynchronized child process; never silently fall back to CLI.
            *guard = None;
        }
        result
    }

    async fn invoke(
        &self,
        i: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
        dry: bool,
    ) -> Result<Value, PortError> {
        check(cancel)?;
        let dir = TempDir::new()?;
        let req = self.request(i, store, &dir)?;
        match self.transport {
            SddTransport::Cli => self.invoke_cli(&dir, &req, cancel, dry).await,
            SddTransport::WarmBridge => self.invoke_warm_bridge(&dir, &req, cancel, dry).await,
        }
    }

    /// Run validation and estimation without requesting a prediction.
    pub async fn estimate(
        &self,
        i: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> Result<Value, PortError> {
        let v = self.invoke(i, store, cancel, true).await?;
        if v["dryRun"] != true || !v["estimate"].is_object() {
            return Err(backend("invalid dry-run estimate"));
        }
        Ok(v["estimate"].clone())
    }

    fn parse(
        &self,
        i: &DecisionInput,
        v: &Value,
        elapsed: u64,
    ) -> Result<PredictionRecord, PortError> {
        validate(v)?;
        if v["dryRun"] == true {
            return Err(backend("dry run produced no prediction; use estimate()"));
        }
        let response = &v["response"];
        let answers = &response["results"][0]["answers"];
        let is_multi_bool = self.question_mode == SddQuestionMode::MultiBoolean
            && i.schema == DecisionSchema::TurnAction;

        let distribution = if is_multi_bool {
            let p_addr = extract_boolean_prob(answers, MULTI_BOOL_IDS[0])?;
            let p_comp = extract_boolean_prob(answers, MULTI_BOOL_IDS[1])?;
            let p_cont = extract_boolean_prob(answers, MULTI_BOOL_IDS[2])?;
            let p_back = extract_boolean_prob(answers, MULTI_BOOL_IDS[3])?;
            DecisionDistribution::TurnAction(map_multi_boolean(p_addr, p_comp, p_cont, p_back)?)
        } else {
            let (id, _, labels) = question(i.schema);
            let answer = if answers.is_array() {
                &answers[0]
            } else {
                &answers[id]
            };
            let probs = &answer["probabilities"];
            if probs.as_object().map(|m| m.len()) != Some(3) {
                return Err(backend("expected three action probabilities"));
            }
            let [a, b, c] = labels.map(|label| {
                probs[label]
                    .as_f64()
                    .filter(|x| (0.0..=1.0).contains(x))
                    .ok_or_else(|| backend(format!("invalid {label} probability")))
            });
            match i.schema {
                DecisionSchema::TurnAction => DecisionDistribution::TurnAction(
                    TurnActionDistribution::new(a?, b?, c?).map_err(backend)?,
                ),
                DecisionSchema::BargeInAction => DecisionDistribution::BargeInAction(
                    BargeInDistribution::new(a?, b?, c?).map_err(backend)?,
                ),
            }
        };

        let field = |name: &str| response.get(name).or_else(|| v.get(name));
        let mut p = prediction(
            self.spec(),
            i,
            distribution,
            field("latency_ms")
                .and_then(Value::as_u64)
                .unwrap_or(elapsed),
        );
        if is_multi_bool {
            p.question_version = MULTI_BOOL_QUESTION_VERSION.into();
        }
        if let Some(model) = field("model_id")
            .or_else(|| field("model"))
            .and_then(Value::as_str)
        {
            p.model_id = model.into()
        }
        if let Some(version) = field("model_version").and_then(Value::as_str) {
            p.model_version = version.into()
        }
        if let Some(version) = field("question_version").and_then(Value::as_str) {
            p.question_version = version.into()
        }
        if !is_multi_bool && self.prompt_version == SddPromptVersion::V2Rubric {
            p.question_version = RUBRIC_VERSION.into();
        }
        Ok(p)
    }
}
#[async_trait]
impl TurnDecisionPort for SddDecisionAdapter {
    fn spec(&self) -> &DecisionModelSpec {
        match (self.question_mode, self.prompt_version) {
            (SddQuestionMode::MultiBoolean, _) => &self.boolean_spec,
            (_, SddPromptVersion::V2Rubric) => &self.rubric_spec,
            (_, SddPromptVersion::V1Bare) => &self.bare_spec,
        }
    }
    async fn evaluate(
        &self,
        i: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> Result<PredictionRecord, PortError> {
        let start = Instant::now();
        let v = self.invoke(i, store, cancel, self.dry_run).await?;
        self.parse(
            i,
            &v,
            u64::try_from(start.elapsed().as_millis()).map_err(backend)?,
        )
    }
}
/// Estimate requests against the local SDD CLI. Simulate WAIT so later
/// deadlines also contribute to the budget. Never score this as inference.
pub struct SddEstimator {
    pub adapter: SddDecisionAdapter,
    pub totals: std::sync::Arc<std::sync::Mutex<Estimate>>,
}

#[derive(Default)]
pub struct Estimate {
    pub calls: u64,
    pub cost_usd: f64,
}

#[async_trait]
impl TurnDecisionPort for SddEstimator {
    fn spec(&self) -> &DecisionModelSpec {
        self.adapter.spec()
    }
    async fn evaluate(
        &self,
        i: &DecisionInput,
        store: &dyn AudioStore,
        cancel: &CancellationToken,
    ) -> Result<PredictionRecord, PortError> {
        if i.schema != DecisionSchema::TurnAction {
            return Err(PortError::InvalidInput(
                "estimation requires turn action".into(),
            ));
        }
        let estimate = self.adapter.estimate(i, store, cancel).await?;
        let calls = estimate["calls"]
            .as_u64()
            .ok_or_else(|| backend("missing SDD calls"))?;
        let cost = estimate["costUsd"]
            .as_f64()
            .ok_or_else(|| backend("missing SDD costUsd"))?;
        let mut totals = self.totals.lock().map_err(backend)?;
        totals.calls = totals
            .calls
            .checked_add(calls)
            .ok_or_else(|| backend("SDD call count overflow"))?;
        totals.cost_usd += cost;
        let mut spec = self.spec().clone();
        spec.model_id = "dry-run-wait".into();
        Ok(prediction(
            &spec,
            i,
            DecisionDistribution::TurnAction(
                TurnActionDistribution::new(0., 1., 0.).map_err(backend)?,
            ),
            0,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{Store, input};

    struct VecStore(Vec<i16>);
    impl AudioStore for VecStore {
        fn append(&self, _: &AudioFrame) -> Result<AudioSpan, PortError> {
            unreachable!()
        }
        fn retain(&self, _: &AudioSpan) -> Result<AudioLease, PortError> {
            unreachable!()
        }
        fn read_pcm_i16(&self, s: &AudioSpan) -> Result<Vec<i16>, PortError> {
            let start = usize::try_from(s.start().0).unwrap();
            let end = usize::try_from(s.end().0).unwrap();
            Ok(self.0[start..end].to_vec())
        }
    }

    #[test]
    fn rubric_choice_and_version() {
        let a = SddDecisionAdapter::new(SddModality::TextOnly)
            .with_prompt_version(crate::SddPromptVersion::V2Rubric);
        assert_eq!(a.spec().question_version, "v2-rubric");
        let mut direct = SddDecisionAdapter::new(SddModality::TextOnly);
        direct.prompt_version = SddPromptVersion::V2Rubric;
        assert_eq!(direct.spec().question_version, "v2-rubric");
        let dir = TempDir::new().unwrap();
        let mut i = input();
        let req = a.request(&i, &Store(0), &dir).unwrap();
        let opts = &req["questions"][0]["options"];
        for (n, label) in ["RESPOND", "WAIT", "IGNORE"].iter().enumerate() {
            assert_eq!(opts[n]["label"], *label);
            assert!(opts[n]["description"].as_str().unwrap().len() > 60);
        }
        assert!(
            opts[1]["description"]
                .as_str()
                .unwrap()
                .contains("intonation")
        );
        assert!(opts[2]["description"].as_str().unwrap().contains("Whisper"));
        let response = json!({"response":{"results":[{"answers":[{"probabilities":
            {"RESPOND":1,"WAIT":0,"IGNORE":0}}]}]}});
        assert_eq!(
            a.parse(&i, &response, 0).unwrap().question_version,
            "v2-rubric"
        );
        i.schema = DecisionSchema::BargeInAction;
        let req = a.request(&i, &Store(0), &dir).unwrap();
        assert_eq!(req["questions"][0]["options"][0]["label"], "INTERRUPT");
    }

    #[test]
    fn defaults_and_reexports() {
        let a = SddDecisionAdapter::new(SddModality::Multimodal);
        assert_eq!(a.max_audio_tail_ms, 5000);
        assert_eq!(a.question_mode, crate::SddQuestionMode::SingleChoice);
        assert_eq!(a.transport, crate::SddTransport::Cli);
        assert_eq!(a.spec().question_version, "v1");

        // Verify 5000ms default tail caps audio at 80_000 samples (5000 * 16).
        let long_pcm = vec![100i16; 160_000]; // 10 seconds at 16 kHz
        let mut i = input();
        i.evidence.max_audio_tail_ms = None;
        i.evidence.audio_span = Some(
            AudioSpan::new(
                StreamId("x".into()),
                StreamEpoch(0),
                SampleIndex(0),
                SampleIndex(160_000),
            )
            .unwrap(),
        );
        let dir = TempDir::new().unwrap();
        let req = a.request(&i, &VecStore(long_pcm), &dir).unwrap();
        let wav_path = dir
            .0
            .join(req["items"][0]["parts"][1]["path"].as_str().unwrap());
        assert_eq!(hound::WavReader::open(wav_path).unwrap().duration(), 80_000);
    }

    #[test]
    fn requests() {
        for mode in [
            SddModality::AudioOnly,
            SddModality::TextOnly,
            SddModality::Multimodal,
        ] {
            let a = SddDecisionAdapter::new(mode);
            let mut i = input();
            let dir = TempDir::new().unwrap();
            for schema in [DecisionSchema::TurnAction, DecisionSchema::BargeInAction] {
                i.schema = schema;
                let r = a.request(&i, &Store(5), &dir).unwrap();
                assert_eq!(r["model"], "gemini-decision-2");
                assert_eq!(
                    r["questions"][0]["options"][0],
                    if schema == DecisionSchema::TurnAction {
                        "RESPOND"
                    } else {
                        "INTERRUPT"
                    }
                );
                let parts = &r["items"][0]["parts"];
                let t = parts[0]["text"].as_str().unwrap();
                assert_eq!(t.contains("hello"), mode != SddModality::AudioOnly);
                assert_eq!(t.contains("no_speech_prob"), mode != SddModality::AudioOnly);
                assert!(t.contains("silence_ms"));
                assert!(t.contains("acoustics"));
                if mode != SddModality::TextOnly {
                    assert_eq!(parts[1]["mimeType"], "audio/wav");
                    assert_eq!(
                        hound::WavReader::open(dir.0.join(parts[1]["path"].as_str().unwrap()))
                            .unwrap()
                            .duration(),
                        160
                    )
                } else {
                    assert_eq!(parts.as_array().unwrap().len(), 1)
                }
            }
        }
    }

    #[test]
    fn acoustic_telemetry_computed_and_omitted_without_span() {
        // 10 frames quiet (amplitude 100) + 10 frames active (amplitude 10000) => ~40 dB SNR.
        let mut pcm = Vec::with_capacity(ACOUSTIC_FRAME_SAMPLES * 20);
        pcm.extend(std::iter::repeat_n(100i16, ACOUSTIC_FRAME_SAMPLES * 10));
        pcm.extend(std::iter::repeat_n(10_000i16, ACOUSTIC_FRAME_SAMPLES * 10));
        let stats = compute_acoustics(&pcm);
        assert!(
            (stats.peak_dbfs - (-10.31)).abs() < 0.05,
            "peak={}",
            stats.peak_dbfs
        );
        assert!(
            (stats.rms_dbfs - (-13.32)).abs() < 0.05,
            "rms={}",
            stats.rms_dbfs
        );
        assert!((stats.snr_db - 40.0).abs() < 0.05, "snr={}", stats.snr_db);

        // Digital silence produces finite dBFS floor and 0 dB SNR.
        let silence = compute_acoustics(&vec![0i16; ACOUSTIC_FRAME_SAMPLES * 4]);
        assert_eq!(silence.rms_dbfs, DBFS_FLOOR);
        assert_eq!(silence.peak_dbfs, DBFS_FLOOR);
        assert_eq!(silence.snr_db, 0.0);

        // Included in request JSON context when audio_span is present.
        let a = SddDecisionAdapter::new(SddModality::TextOnly);
        let mut i = input();
        i.evidence.max_audio_tail_ms = None;
        i.evidence.audio_span = Some(
            AudioSpan::new(
                StreamId("x".into()),
                StreamEpoch(0),
                SampleIndex(0),
                SampleIndex(u64::try_from(pcm.len()).unwrap()),
            )
            .unwrap(),
        );
        let dir = TempDir::new().unwrap();
        let req = a.request(&i, &VecStore(pcm), &dir).unwrap();
        let ctx: Value =
            serde_json::from_str(req["items"][0]["parts"][0]["text"].as_str().unwrap()).unwrap();
        let ac = &ctx["acoustics"];
        assert!((ac["snr_db"].as_f64().unwrap() - 40.0).abs() < 0.05);
        assert!((ac["peak_dbfs"].as_f64().unwrap() - (-10.31)).abs() < 0.05);
        assert!((ac["rms_dbfs"].as_f64().unwrap() - (-13.32)).abs() < 0.05);

        // Omitted when audio_span is None in TextOnly mode.
        i.evidence.audio_span = None;
        let req_no_audio = a.request(&i, &Store(0), &dir).unwrap();
        let ctx_no_audio: Value = serde_json::from_str(
            req_no_audio["items"][0]["parts"][0]["text"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert!(ctx_no_audio.get("acoustics").is_none());
    }

    #[test]
    fn multi_boolean_request_and_response_parsing() {
        let a = SddDecisionAdapter::new(SddModality::TextOnly)
            .with_question_mode(SddQuestionMode::MultiBoolean);
        assert_eq!(a.spec().question_version, "v2-multi-bool");

        let i = input();
        let dir = TempDir::new().unwrap();
        let req = a.request(&i, &Store(5), &dir).unwrap();
        assert_eq!(req["model"], "gemini-decision-2");
        let qs = req["questions"].as_array().unwrap();
        assert_eq!(qs.len(), 4);
        let ids: Vec<&str> = qs.iter().map(|q| q["id"].as_str().unwrap()).collect();
        assert_eq!(ids, MULTI_BOOL_IDS);
        assert!(qs.iter().all(|q| q["type"] == "boolean"));

        // Canonical SDD boolean response (`probability` field) -> clear RESPOND.
        let respond_resp = json!({
            "ok": true,
            "dryRun": false,
            "response": {
                "model": "gemini-decision-2",
                "results": [{
                    "id": "turn",
                    "ok": true,
                    "answers": {
                        "is_addressed": { "type": "boolean", "probability": 0.95, "answer": true },
                        "thought_complete": { "type": "boolean", "probability": 0.90, "answer": true },
                        "likely_to_continue": { "type": "boolean", "probability": 0.10, "answer": false },
                        "is_backchannel": { "type": "boolean", "probability": 0.05, "answer": false }
                    }
                }]
            }
        });
        let p = a.parse(&i, &respond_resp, 15).unwrap();
        assert_eq!(p.question_version, "v2-multi-bool");
        let DecisionDistribution::TurnAction(d) = p.distribution else {
            panic!("expected TurnAction distribution");
        };
        assert_eq!(d.argmax(), TurnAction::Respond);
        assert!((d.respond + d.wait + d.ignore - 1.0).abs() < 1e-9);
        assert!((d.respond - (0.95 * 0.95 * 0.90 * 0.90)).abs() < 1e-9);

        // Raw `noul` field -> WAIT when speaker is likely to continue mid-thought.
        let wait_resp = json!({
            "ok": true,
            "dryRun": false,
            "response": {
                "results": [{
                    "id": "turn",
                    "ok": true,
                    "answers": {
                        "is_addressed": { "noul": 0.95 },
                        "thought_complete": { "noul": 0.15 },
                        "likely_to_continue": { "noul": 0.90 },
                        "is_backchannel": { "noul": 0.02 }
                    }
                }]
            }
        });
        let p_wait = a.parse(&i, &wait_resp, 10).unwrap();
        let DecisionDistribution::TurnAction(d_wait) = p_wait.distribution else {
            panic!("expected TurnAction distribution");
        };
        assert_eq!(d_wait.argmax(), TurnAction::Wait);

        // Backchannel -> IGNORE even when addressed.
        let back_resp = json!({
            "ok": true,
            "dryRun": false,
            "response": {
                "results": [{
                    "id": "turn",
                    "ok": true,
                    "answers": {
                        "is_addressed": { "probability": 0.90 },
                        "thought_complete": { "probability": 0.90 },
                        "likely_to_continue": { "probability": 0.10 },
                        "is_backchannel": { "probability": 0.95 }
                    }
                }]
            }
        });
        let p_back = a.parse(&i, &back_resp, 10).unwrap();
        let DecisionDistribution::TurnAction(d_back) = p_back.distribution else {
            panic!("expected TurnAction distribution");
        };
        assert_eq!(d_back.argmax(), TurnAction::Ignore);

        // Missing or out-of-range probability returns PortError::Backend.
        let missing_resp = json!({
            "ok": true,
            "dryRun": false,
            "response": {
                "results": [{
                    "id": "turn",
                    "ok": true,
                    "answers": {
                        "is_addressed": { "probability": 0.90 }
                    }
                }]
            }
        });
        assert!(matches!(
            a.parse(&i, &missing_resp, 0),
            Err(PortError::Backend(_))
        ));

        // Direct field mutation (without builder) still stamps v2-multi-bool.
        let mut direct = SddDecisionAdapter::new(SddModality::TextOnly);
        direct.question_mode = SddQuestionMode::MultiBoolean;
        assert_eq!(
            direct.parse(&i, &respond_resp, 5).unwrap().question_version,
            "v2-multi-bool"
        );
    }

    #[test]
    fn ndjson_framing_encode_and_decode() {
        let dir = TempDir::new().unwrap();
        let req = json!({"model": "gemini-decision-2", "questions": [], "items": []});
        let encoded = encode_ndjson_request(7, &dir.0, "gemini", false, &req).unwrap();
        assert!(encoded.ends_with('\n'));
        assert_eq!(encoded.matches('\n').count(), 1);
        let parsed: Value = serde_json::from_str(encoded.trim()).unwrap();
        assert_eq!(parsed["id"], 7);
        assert_eq!(parsed["provider"], "gemini");
        assert_eq!(parsed["dryRun"], false);
        assert_eq!(parsed["request"], req);

        let turn_outcome: Value =
            serde_json::from_str(include_str!("../../fixtures/turn.json")).unwrap();
        let ok_line = format!("{}\n", json!({"id": 7, "outcome": turn_outcome}));
        let decoded = decode_ndjson_response(&ok_line, 7).unwrap();
        assert_eq!(decoded, turn_outcome);

        // Mismatched id fails explicitly.
        assert!(matches!(
            decode_ndjson_response(&ok_line, 8),
            Err(PortError::Backend(_))
        ));

        // Bridge error maps via failure() classifier.
        let err_line = format!("{}\n", json!({"id": 7, "error": "request timed out"}));
        assert_eq!(
            decode_ndjson_response(&err_line, 7),
            Err(PortError::Timeout)
        );

        // Malformed JSON or empty line fails explicitly.
        assert!(matches!(
            decode_ndjson_response("not-json\n", 7),
            Err(PortError::Backend(_))
        ));
        assert!(matches!(
            decode_ndjson_response("   \n", 7),
            Err(PortError::Backend(_))
        ));
    }

    #[tokio::test]
    async fn warm_bridge_reuses_process_and_errors_on_broken_pipe() {
        let dir = TempDir::new().unwrap();
        let cancel = CancellationToken::new();
        let req = json!({"model": "gemini-decision-2"});

        // Persistent mock NDJSON worker: responds to two calls with its PID, then exits.
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(
            r#"
            for n in 1 2; do
              IFS= read -r line || exit 0
              printf '{"id":%d,"outcome":{"ok":true,"dryRun":false,"response":{"pid":%d,"results":[{"ok":true}]}}}\n' "$n" "$$"
            done
            "#,
        );
        let mut proc = WarmBridgeProcess::spawn_command(&mut cmd).unwrap();
        let r1 = proc
            .call(&dir.0, "gemini", false, &req, &cancel)
            .await
            .unwrap();
        let r2 = proc
            .call(&dir.0, "gemini", false, &req, &cancel)
            .await
            .unwrap();
        assert_eq!(r1["response"]["pid"], r2["response"]["pid"]);

        // Third call hits EOF / broken pipe -> explicit PortError (never silent fallback).
        let r3 = proc.call(&dir.0, "gemini", false, &req, &cancel).await;
        assert!(matches!(r3, Err(PortError::Backend(_))));

        // Adapter with WarmBridge pointing at a missing sdd_root fails explicitly.
        let mut bad =
            SddDecisionAdapter::new(SddModality::TextOnly).with_transport(SddTransport::WarmBridge);
        bad.sdd_root = dir.0.join("nonexistent-sdd-root");
        let err = bad.evaluate(&input(), &Store(5), &cancel).await;
        assert!(matches!(err, Err(PortError::Backend(_))));
    }

    #[test]
    fn missing_evidence_and_metadata() {
        let mut i = input();
        let dir = TempDir::new().unwrap();
        let a = SddDecisionAdapter::new(SddModality::Multimodal);
        i.evidence.transcript = None;
        assert!(matches!(
            a.request(&i, &Store(0), &dir),
            Err(PortError::InvalidInput(_))
        ));
        let mut v: Value = serde_json::from_str(include_str!("../../fixtures/turn.json")).unwrap();
        v["response"]["model_version"] = json!("v2");
        v["response"]["question_version"] = json!("v3");
        v["response"]["latency_ms"] = json!(123);
        let p = a.parse(&input(), &v, 8).unwrap();
        assert_eq!(p.model_version, "v2");
        assert_eq!(p.question_version, "v3");
        assert_eq!(p.latency_ms, 123);
        assert_eq!(p.snapshot_id, SnapshotId(4));
    }

    // Captured from decide --json in an isolated home, with a local
    // deterministic fetch implementation and no provider calls.
    #[test]
    fn outcomes() {
        let a = SddDecisionAdapter::new(SddModality::TextOnly);
        let mut i = input();
        let turn: Value = serde_json::from_str(include_str!("../../fixtures/turn.json")).unwrap();
        let p = a.parse(&i, &turn, 24).unwrap();
        assert_eq!(p.latency_ms, 24);
        assert_eq!(
            p.distribution,
            DecisionDistribution::TurnAction(TurnActionDistribution::new(0.8, 0.15, 0.05).unwrap())
        );
        i.schema = DecisionSchema::BargeInAction;
        assert!(a.parse(&i, &turn, 0).is_err());
        let mut barge = json!({"response":{"results":[{"answers":[{"probabilities":{"INTERRUPT":0.2,"BACKCHANNEL":0.3,"NOISE":0.5}}]}]}});
        assert_eq!(
            a.parse(&i, &barge, 0).unwrap().distribution,
            DecisionDistribution::BargeInAction(BargeInDistribution::new(0.2, 0.3, 0.5).unwrap())
        );
        barge["response"]["results"][0]["answers"][0]["probabilities"]["NOISE"] = json!(-1);
        assert!(a.parse(&i, &barge, 0).is_err());
        for fixture in [
            include_str!("../../fixtures/budget.json"),
            include_str!("../../fixtures/dry.json"),
        ] {
            assert!(matches!(
                a.parse(&i, &serde_json::from_str(fixture).unwrap(), 0),
                Err(PortError::Backend(_))
            ))
        }
        assert_eq!(
            a.parse(&i, &json!({"ok":false,"code":"not_configured"}), 0),
            Err(PortError::Unavailable)
        );
        assert_eq!(
            a.parse(
                &i,
                &json!({"response":{"results":[{"ok":false,"errorCode":"timeout"}]}}),
                0
            ),
            Err(PortError::Timeout)
        );
    }
}
