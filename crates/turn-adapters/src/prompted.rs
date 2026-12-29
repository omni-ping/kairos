use super::*;
use std::sync::Arc;

/// Supplies a default `SttOptions::prompt_hint` when the caller leaves it unset.
///
/// Wrap any caching STT adapter (`PromptedSttAdapter` outermost) so the cache key
/// includes the injected prompt.
pub struct PromptedSttAdapter {
    inner: Arc<dyn BatchSttPort>,
    prompt_hint: String,
}
impl PromptedSttAdapter {
    pub fn new(inner: Arc<dyn BatchSttPort>, prompt_hint: impl Into<String>) -> Self {
        Self {
            inner,
            prompt_hint: prompt_hint.into(),
        }
    }
}
#[async_trait]
impl BatchSttPort for PromptedSttAdapter {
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
        if opts.prompt_hint.is_some() {
            return self.inner.transcribe(span, store, opts, cancel).await;
        }
        let opts = SttOptions {
            prompt_hint: Some(self.prompt_hint.clone()),
            ..opts.clone()
        };
        self.inner.transcribe(span, store, &opts, cancel).await
    }
}

/// Supplies a default `SttOptions::language_hint` when the caller leaves it unset.
///
/// Works with any backend. Like [`PromptedSttAdapter`], wrap it around a cache.
pub struct DefaultLanguageSttAdapter {
    inner: Arc<dyn BatchSttPort>,
    language_hint: String,
}
impl DefaultLanguageSttAdapter {
    pub fn new(inner: Arc<dyn BatchSttPort>, language_hint: impl Into<String>) -> Self {
        Self {
            inner,
            language_hint: language_hint.into(),
        }
    }
}
#[async_trait]
impl BatchSttPort for DefaultLanguageSttAdapter {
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
        if opts.language_hint.is_some() {
            return self.inner.transcribe(span, store, opts, cancel).await;
        }
        let opts = SttOptions {
            language_hint: Some(self.language_hint.clone()),
            ..opts.clone()
        };
        self.inner.transcribe(span, store, &opts, cancel).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    #[derive(Default)]
    struct Recorder(Mutex<Vec<SttOptions>>, AtomicUsize);
    #[async_trait]
    impl BatchSttPort for Recorder {
        fn model_id(&self) -> &str {
            "recorder"
        }
        async fn warmup(&self, _: &CancellationToken) -> Result<(), PortError> {
            self.1.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        async fn transcribe(
            &self,
            span: &AudioSpan,
            _: &dyn AudioStore,
            opts: &SttOptions,
            _: &CancellationToken,
        ) -> Result<TranscriptRevision, PortError> {
            self.0.lock().unwrap().push(opts.clone());
            Ok(TranscriptRevision {
                revision: 1,
                covered_audio: span.clone(),
                text: "ok".into(),
                stable_prefix_len: 0,
                is_final: true,
                diagnostics: SttDiagnostics::default(),
            })
        }
    }

    #[tokio::test]
    async fn forwards_default_prompt_hint_and_keeps_caller_hints() {
        let inner = Arc::new(Recorder::default());
        let adapter = PromptedSttAdapter::new(inner.clone(), "hotel booking");
        assert_eq!(adapter.model_id(), "recorder");
        let span = crate::tests::input().evidence.audio_span.unwrap();
        let store = crate::tests::Store(0);
        let cancel = CancellationToken::new();
        let unset = SttOptions {
            language_hint: Some("en".into()),
            prompt_hint: None,
        };
        let caller = SttOptions {
            language_hint: None,
            prompt_hint: Some("caller".into()),
        };
        let t = adapter
            .transcribe(&span, &store, &unset, &cancel)
            .await
            .unwrap();
        assert_eq!(t.covered_audio, span);
        adapter
            .transcribe(&span, &store, &caller, &cancel)
            .await
            .unwrap();
        let seen = inner.0.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].prompt_hint.as_deref(), Some("hotel booking"));
        assert_eq!(seen[0].language_hint.as_deref(), Some("en"));
        assert_eq!(seen[1].prompt_hint.as_deref(), Some("caller"));
        assert_eq!(seen[1].language_hint, None);
    }

    #[tokio::test]
    async fn default_language_fills_only_unset_hints() {
        let inner = Arc::new(Recorder::default());
        let adapter = DefaultLanguageSttAdapter::new(inner.clone(), "en");
        let span = crate::tests::input().evidence.audio_span.unwrap();
        let cancel = CancellationToken::new();
        for language in [None, Some("de")] {
            let opts = SttOptions {
                language_hint: language.map(String::from),
                prompt_hint: Some("caller".into()),
            };
            adapter
                .transcribe(&span, &crate::tests::Store(0), &opts, &cancel)
                .await
                .unwrap();
        }
        let seen = inner.0.lock().unwrap();
        assert_eq!(seen[0].language_hint.as_deref(), Some("en"));
        assert_eq!(seen[1].language_hint.as_deref(), Some("de"));
        assert!(
            seen.iter()
                .all(|o| o.prompt_hint.as_deref() == Some("caller"))
        );
    }

    #[cfg(feature = "cache")]
    #[tokio::test]
    async fn wrappers_forward_warmup_and_key_the_cache_by_language() {
        let dir = tempfile::tempdir().unwrap();
        let recorder = Arc::new(Recorder::default());
        // An innermost wrapper with no effect lets the test keep a handle on the recorder.
        let backend = || PromptedSttAdapter::new(recorder.clone(), "hint");
        let span = crate::tests::input().evidence.audio_span.unwrap();
        let cancel = CancellationToken::new();
        for language in ["en", "en", "de"] {
            let cached = Arc::new(CachedSttAdapter::new(backend(), dir.path()));
            let adapter = DefaultLanguageSttAdapter::new(cached, language);
            adapter.warmup(&cancel).await.unwrap();
            adapter
                .transcribe(
                    &span,
                    &crate::tests::Store(0),
                    &SttOptions::default(),
                    &cancel,
                )
                .await
                .unwrap();
        }
        assert_eq!(recorder.1.load(Ordering::Relaxed), 3);
        let languages: Vec<_> = recorder
            .0
            .lock()
            .unwrap()
            .iter()
            .map(|o| o.language_hint.clone().unwrap())
            .collect();
        assert_eq!(languages, ["en", "de"]);
    }
}
