use super::*;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};
pub struct CachedSttAdapter<T> {
    inner: T,
    dir: PathBuf,
}
impl<T: BatchSttPort> CachedSttAdapter<T> {
    pub fn new(inner: T, dir: impl Into<PathBuf>) -> Self {
        Self {
            inner,
            dir: dir.into(),
        }
    }
}
#[async_trait]
impl<T: BatchSttPort> BatchSttPort for CachedSttAdapter<T> {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }
    async fn warmup(&self, cancel: &CancellationToken) -> Result<(), PortError> {
        self.inner.warmup(cancel).await
    }
    async fn transcribe(
        &self,
        span: &AudioSpan,
        store: &dyn AudioStore,
        opts: &SttOptions,
        cancel: &CancellationToken,
    ) -> Result<TranscriptRevision, PortError> {
        check(cancel)?;
        let mut hash = Sha256::new();
        // A JSON array delimits its fields, tells an unset hint from an empty one, and
        // marks where the audio starts. Change the version whenever the layout changes.
        let fields = (
            "stt-cache-v2",
            self.model_id(),
            &opts.language_hint,
            &opts.prompt_hint,
        );
        hash.update(serde_json::to_vec(&fields).map_err(backend)?);
        for s in store.read_pcm_i16(span)? {
            hash.update(s.to_le_bytes())
        }
        let path = self.dir.join(format!("{:x}.json", hash.finalize()));
        match fs::read(&path) {
            Ok(bytes) => {
                let mut revision: TranscriptRevision =
                    serde_json::from_slice(&bytes).map_err(backend)?;
                revision.covered_audio = span.clone();
                return Ok(revision);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(backend(e)),
        }
        let revision = self.inner.transcribe(span, store, opts, cancel).await?;
        check(cancel)?;
        fs::create_dir_all(&self.dir).map_err(backend)?;
        let dir = TempDir::under(&self.dir)?;
        let tmp = dir.0.join("revision");
        fs::write(&tmp, serde_json::to_vec(&revision).map_err(backend)?).map_err(backend)?;
        fs::rename(tmp, path).map_err(backend)?;
        Ok(revision)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Transcribes every request as its own model and hints.
    struct Echo<'a>(&'a str, &'a AtomicUsize);
    #[async_trait]
    impl BatchSttPort for Echo<'_> {
        fn model_id(&self) -> &str {
            self.0
        }
        async fn transcribe(
            &self,
            span: &AudioSpan,
            _: &dyn AudioStore,
            opts: &SttOptions,
            _: &CancellationToken,
        ) -> Result<TranscriptRevision, PortError> {
            self.1.fetch_add(1, Ordering::Relaxed);
            Ok(TranscriptRevision {
                revision: 1,
                covered_audio: span.clone(),
                text: format!("{} {opts:?}", self.0),
                stable_prefix_len: 0,
                is_final: true,
                diagnostics: SttDiagnostics::default(),
            })
        }
    }

    #[tokio::test]
    async fn settings_with_equal_concatenations_have_distinct_entries() {
        let dir = tempfile::tempdir().unwrap();
        let calls = AtomicUsize::new(0);
        let span = crate::tests::input().evidence.audio_span.unwrap();
        let settings = [
            ("m", Some("en"), None),
            ("m", None, Some("en")),
            ("m", Some("e"), Some("n")),
            ("men", None, None),
            ("men", Some(""), None),
            ("men", None, Some("")),
        ];
        // The second pass must hit the entries the first one wrote.
        for _ in 0..2 {
            for (model, language, prompt) in settings {
                let opts = SttOptions {
                    language_hint: language.map(String::from),
                    prompt_hint: prompt.map(String::from),
                };
                let transcript = CachedSttAdapter::new(Echo(model, &calls), dir.path())
                    .transcribe(
                        &span,
                        &crate::tests::Store(0),
                        &opts,
                        &CancellationToken::new(),
                    )
                    .await
                    .unwrap();
                assert_eq!(transcript.text, format!("{model} {opts:?}"));
            }
        }
        assert_eq!(calls.load(Ordering::Relaxed), settings.len());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), settings.len());
    }
}
