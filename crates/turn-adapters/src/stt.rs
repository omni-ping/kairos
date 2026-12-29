use super::*;
use serde_json::Value;
use tokio::process::Command;

pub(crate) fn parse(data: &Value, span: &AudioSpan) -> Result<TranscriptRevision, PortError> {
    let segments = data
        .get("transcription")
        .or_else(|| data.get("segments"))
        .map(|v| v.as_array().ok_or_else(|| backend("invalid segments")))
        .transpose()?;
    let text = if let Some(t) = data["text"].as_str() {
        t.to_owned()
    } else {
        segments
            .ok_or_else(|| backend("missing transcription"))?
            .iter()
            .map(|s| {
                s["text"]
                    .as_str()
                    .ok_or_else(|| backend("missing segment text"))
            })
            .collect::<Result<String, _>>()?
    }
    .trim()
    .to_owned();
    // Prefer utterance diagnostics, then the latest segment reporting the field.
    let metric = |name: &str| -> Result<Option<f32>, PortError> {
        std::iter::once(data)
            .chain(segments.into_iter().flatten().rev())
            .find_map(|v| v.get(name).filter(|m| !m.is_null()))
            .map(|v| {
                let value: f32 = serde_json::from_value(v.clone()).map_err(backend)?;
                if value.is_finite() {
                    Ok(value)
                } else {
                    Err(backend("non-finite diagnostic"))
                }
            })
            .transpose()
    };
    let diagnostics = SttDiagnostics {
        no_speech_prob: metric("no_speech_prob")?,
        avg_logprob: metric("avg_logprob")?,
        compression_ratio: metric("compression_ratio")?,
        language: data["language"]
            .as_str()
            .or_else(|| data["result"]["language"].as_str())
            .map(String::from),
    };
    Ok(TranscriptRevision {
        revision: 1,
        covered_audio: span.clone(),
        stable_prefix_len: text.len(),
        text,
        is_final: true,
        diagnostics,
    })
}

// Some CLI versions print argument errors and still exit successfully.
fn read_output(dir: &TempDir, stderr: &[u8], stdout: &[u8]) -> Result<Vec<u8>, PortError> {
    std::fs::read(dir.0.join("audio.json")).map_err(|e| {
        let details = if stderr.is_empty() { stdout } else { stderr };
        backend(format!(
            "cannot read audio.json: {e}: {}",
            String::from_utf8_lossy(details)
        ))
    })
}

async fn transcribe(
    mut cmd: Command,
    span: &AudioSpan,
    store: &dyn AudioStore,
    cancel: &CancellationToken,
    mlx: bool,
) -> Result<TranscriptRevision, PortError> {
    check(cancel)?;
    let dir = TempDir::new()?;
    write_audio(&dir, &store.read_pcm_i16(span)?)?;
    if mlx {
        cmd.arg("--output-dir").arg(&dir.0);
    } else {
        cmd.arg("--output-file")
            .arg(dir.0.join("audio"))
            .arg("--file");
    }
    let output = run(cmd.arg(dir.0.join("audio.wav")), cancel).await?;
    if !output.status.success() {
        return Err(backend(format!(
            "{}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    let data = read_output(&dir, &output.stderr, &output.stdout)?;
    parse(&serde_json::from_slice(&data).map_err(backend)?, span)
}

#[cfg(feature = "whisper-cli")]
pub struct WhisperCliAdapter {
    pub model: String,
}
#[cfg(feature = "whisper-cli")]
#[async_trait]
impl BatchSttPort for WhisperCliAdapter {
    fn model_id(&self) -> &str {
        &self.model
    }
    async fn transcribe(
        &self,
        span: &AudioSpan,
        store: &dyn AudioStore,
        opts: &SttOptions,
        cancel: &CancellationToken,
    ) -> Result<TranscriptRevision, PortError> {
        let mut cmd = Command::new("whisper-cli");
        cmd.args([
            "--model",
            &self.model,
            "--output-json",
            "--output-json-full",
            "--no-context",
        ]);
        if let Some(p) = &opts.prompt_hint {
            cmd.args(["--prompt", p]);
        }
        cmd.args([
            "--language",
            opts.language_hint.as_deref().unwrap_or("auto"),
        ]);
        transcribe(cmd, span, store, cancel, false).await
    }
}
#[cfg(feature = "mlx-whisper")]
pub struct MlxWhisperAdapter {
    pub model: String,
}
#[cfg(feature = "mlx-whisper")]
impl Default for MlxWhisperAdapter {
    fn default() -> Self {
        Self {
            model: "mlx-community/whisper-large-v3-turbo".into(),
        }
    }
}
#[cfg(feature = "mlx-whisper")]
#[async_trait]
impl BatchSttPort for MlxWhisperAdapter {
    fn model_id(&self) -> &str {
        &self.model
    }
    async fn transcribe(
        &self,
        span: &AudioSpan,
        store: &dyn AudioStore,
        opts: &SttOptions,
        cancel: &CancellationToken,
    ) -> Result<TranscriptRevision, PortError> {
        let mut cmd = Command::new("mlx_whisper");
        cmd.args([
            "--model",
            &self.model,
            "--output-format",
            "json",
            "--condition-on-previous-text",
            "False",
        ]);
        if let Some(p) = &opts.prompt_hint {
            cmd.args(["--initial-prompt", p]);
        }
        if let Some(l) = &opts.language_hint {
            cmd.args(["--language", l]);
        }
        transcribe(cmd, span, store, cancel, true).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_error_with_success_status_is_reported() {
        let dir = TempDir::new().unwrap();
        let err = read_output(&dir, b"error: unknown argument: --no-context", b"").unwrap_err();
        assert!(err.to_string().contains("--no-context"));
    }

    #[tokio::test]
    async fn cancelled_before_launch() {
        let cancel = CancellationToken::new();
        cancel.cancel();
        assert_eq!(
            run(&mut Command::new("must-never-launch"), &cancel)
                .await
                .unwrap_err(),
            PortError::Cancelled
        );
    }
}
