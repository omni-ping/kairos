use super::*;
use serde_json::{Value, json};
use std::{
    env,
    ffi::OsStr,
    fs::File,
    io::{BufRead, Cursor},
    path::PathBuf,
    process::Stdio,
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::Mutex,
    time::{Instant, timeout_at},
};

/// Longest reply line accepted, newline included. Transcripts are far smaller.
const MAX_REPLY_BYTES: usize = 4 << 20;

fn from_path(path: &OsStr) -> Result<PathBuf, PortError> {
    let launcher = env::split_paths(path)
        .map(|p| p.join("mlx_whisper"))
        .find(|p| p.is_file())
        .ok_or_else(|| backend("mlx_whisper missing from PATH; set MLX_WHISPER_PYTHON"))?;
    let mut line = String::new();
    std::io::BufReader::new(File::open(&launcher).map_err(backend)?)
        .read_line(&mut line)
        .map_err(backend)?;
    let fields = line
        .strip_prefix("#!")
        .unwrap_or_default()
        .split_whitespace()
        .collect::<Vec<_>>();
    let interpreter = match fields.as_slice() {
        [bin] | ["/usr/bin/env", bin] => *bin,
        _ => {
            return Err(backend(format!(
                "unsupported mlx_whisper shebang in {}; set MLX_WHISPER_PYTHON",
                launcher.display()
            )));
        }
    };
    Ok(interpreter.into())
}

/// The request the worker has yet to answer. It owns the audio the worker may still
/// open, so the file outlives a caller that gave up.
struct InFlight {
    id: u64,
    _audio: Option<TempDir>,
    /// Set when a later caller first waits for this abandoned request.
    drain_by: Option<Instant>,
}

/// A Python process answering one request at a time.
///
/// All progress lives here rather than in a future, so a caller may be cancelled or
/// dropped at any await and the next one resumes from the same byte.
struct Worker {
    // Declared first, so dropping a worker kills the process before its audio goes.
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    last_id: u64,
    unsent: Cursor<Vec<u8>>,
    received: Vec<u8>,
    in_flight: Option<InFlight>,
}

impl Worker {
    fn spawn(python: PathBuf, model: &str) -> Result<Self, PortError> {
        let mut child = Command::new(&python)
            .args(["-u", "-c", include_str!("warm_mlx.py"), model])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| backend(format!("cannot start {}: {e}", python.display())))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| backend("missing worker stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| backend("missing worker stdout"))?;
        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            last_id: 0,
            unsent: Cursor::default(),
            received: Vec::new(),
            in_flight: None,
        })
    }

    /// Queue `request` for an idle worker. [`Self::reply`] sends it.
    fn submit(&mut self, mut request: Value, audio: Option<TempDir>) -> Result<(), PortError> {
        let id = self.last_id + 1;
        request["id"] = id.into();
        let mut line = serde_json::to_vec(&request).map_err(backend)?;
        line.push(b'\n');
        self.last_id = id;
        self.unsent = Cursor::new(line);
        self.in_flight = Some(InFlight {
            id,
            _audio: audio,
            drain_by: None,
        });
        Ok(())
    }

    /// Finish the request in flight. An error leaves the process unusable.
    async fn reply(&mut self) -> Result<Value, PortError> {
        // Both calls keep partial progress in their buffers if dropped.
        self.stdin
            .write_all_buf(&mut self.unsent)
            .await
            .map_err(|e| backend(format!("mlx_whisper write failed: {e}")))?;
        // The allowance counts bytes kept from earlier, dropped reads of the same line.
        let room = MAX_REPLY_BYTES.saturating_sub(self.received.len());
        (&mut self.stdout)
            .take(u64::try_from(room).map_err(backend)?)
            .read_until(b'\n', &mut self.received)
            .await
            .map_err(backend)?;
        if !self.received.ends_with(b"\n") {
            if self.received.len() >= MAX_REPLY_BYTES {
                return Err(backend(format!(
                    "mlx_whisper worker sent a reply over {MAX_REPLY_BYTES} bytes"
                )));
            }
            let status = self.child.try_wait().map_err(backend)?;
            return Err(backend(format!(
                "mlx_whisper worker closed stdout unexpectedly (EOF{})",
                status.map_or_else(String::new, |s| format!(", {s}"))
            )));
        }
        let reply: Value = serde_json::from_slice(&std::mem::take(&mut self.received))
            .map_err(|e| backend(format!("mlx_whisper worker sent malformed JSON: {e}")))?;
        let expected = self
            .in_flight
            .take()
            .ok_or_else(|| backend("mlx_whisper worker replied without a request"))?
            .id;
        // Without the exact ID, nothing ties this reply to the audio in flight.
        let id = &reply["id"];
        if id.as_u64() != Some(expected) {
            let body: String = reply.to_string().chars().take(200).collect();
            return Err(backend(format!(
                "mlx_whisper worker answered request {id} instead of {expected}: {body}"
            )));
        }
        Ok(reply)
    }

    /// Discard the reply to a request whose caller gave up, if there is one.
    async fn drain(&mut self, timeout: Duration) -> Result<(), PortError> {
        let Some(stale) = &mut self.in_flight else {
            return Ok(());
        };
        // Fixed once, so callers that are themselves cancelled cannot extend it forever.
        let drain_by = *stale
            .drain_by
            .get_or_insert_with(|| Instant::now() + timeout);
        timeout_at(drain_by, self.reply())
            .await
            .map_err(|_| PortError::Timeout)?
            .map(drop)
    }
}

/// One lazily started Python process per adapter. Requests are serialized.
///
/// Cancelling a request, or dropping its future, abandons the reply but keeps the
/// process and its loaded model. The next request waits for that reply first.
pub struct WarmMlxWhisperAdapter {
    model: String,
    python_bin: Option<PathBuf>,
    default_language: Option<String>,
    /// How long a request waits for abandoned work before replacing the process.
    pub(crate) drain_timeout: Duration,
    worker: Mutex<Option<Worker>>,
}

impl Default for WarmMlxWhisperAdapter {
    fn default() -> Self {
        Self::new(MlxWhisperAdapter::default().model)
    }
}

impl WarmMlxWhisperAdapter {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            python_bin: None,
            default_language: None,
            drain_timeout: Duration::from_secs(15),
            worker: Mutex::new(None),
        }
    }

    pub fn with_python_bin(mut self, bin: impl Into<PathBuf>) -> Self {
        self.python_bin = Some(bin.into());
        self.worker = Mutex::new(None);
        self
    }

    /// Language for requests that leave `SttOptions::language_hint` unset.
    ///
    /// Also the language of [`BatchSttPort::warmup`]. `CachedSttAdapter` cannot see this
    /// default in its key, so around a cache add a `DefaultLanguageSttAdapter` too.
    pub fn with_default_language(mut self, lang: Option<String>) -> Self {
        self.default_language = lang;
        self
    }

    fn python(&self) -> Result<PathBuf, PortError> {
        if let Some(bin) = self
            .python_bin
            .clone()
            .or_else(|| env::var_os("MLX_WHISPER_PYTHON").map(PathBuf::from))
        {
            return Ok(bin);
        }
        from_path(&env::var_os("PATH").ok_or_else(|| backend("PATH is unset"))?)
    }

    async fn exchange(
        &self,
        slot: &mut Option<Worker>,
        request: Value,
        audio: Option<TempDir>,
    ) -> Result<Value, PortError> {
        if let Some(worker) = slot
            && let Err(e) = worker.drain(self.drain_timeout).await
        {
            // Only abandoned work was lost, so this request starts afresh.
            eprintln!("restarting mlx_whisper worker after an abandoned request: {e}");
            *slot = None;
        }
        let worker = match slot.take() {
            Some(worker) => worker,
            None => Worker::spawn(self.python()?, &self.model)?,
        };
        // Back in the slot before the next await, where this future may be dropped.
        let worker = slot.insert(worker);
        worker.submit(request, audio)?;
        let reply = worker.reply().await;
        if reply.is_err() {
            *slot = None;
        }
        let reply = reply?;
        match reply.get("error") {
            Some(error) => Err(backend(format!("mlx_whisper: {error}"))),
            None => Ok(reply),
        }
    }

    /// Send the request built by `prepare` once earlier callers are done.
    async fn call(
        &self,
        prepare: impl FnOnce() -> Result<(Value, Option<TempDir>), PortError>,
        cancel: &CancellationToken,
    ) -> Result<Value, PortError> {
        let mut slot = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(PortError::Cancelled),
            guard = self.worker.lock() => guard,
        };
        let (request, audio) = prepare()?;
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Err(PortError::Cancelled),
            reply = self.exchange(&mut slot, request, audio) => reply,
        }
    }
}

#[async_trait]
impl BatchSttPort for WarmMlxWhisperAdapter {
    fn model_id(&self) -> &str {
        &self.model
    }

    /// Start the process, load the model and compile it on a moment of silence.
    async fn warmup(&self, cancel: &CancellationToken) -> Result<(), PortError> {
        let request = json!({
            "op": "warmup",
            "prompt": null,
            "language": self.default_language,
        });
        let reply = self.call(|| Ok((request, None)), cancel).await?;
        if reply["ok"] != true {
            return Err(backend(format!("unexpected warmup reply: {reply}")));
        }
        Ok(())
    }

    async fn transcribe(
        &self,
        span: &AudioSpan,
        store: &dyn AudioStore,
        opts: &SttOptions,
        cancel: &CancellationToken,
    ) -> Result<TranscriptRevision, PortError> {
        let prepare = || {
            let dir = TempDir::new()?;
            write_audio(&dir, &store.read_pcm_i16(span)?)?;
            let path = dir.0.join("audio.wav");
            let request = json!({
                "op": "transcribe",
                "path": path.to_str().ok_or_else(|| backend("non-UTF8 audio path"))?,
                "prompt": opts.prompt_hint,
                "language": opts.language_hint.as_ref().or(self.default_language.as_ref()),
            });
            Ok((request, Some(dir)))
        };
        stt::parse(&self.call(prepare, cancel).await?, span)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resolve_launcher_shebang() {
        let dir = TempDir::new().unwrap();
        let file = dir.0.join("mlx_whisper");
        for (line, expected) in [
            ("#!/venv/bin/python3", "/venv/bin/python3"),
            ("#!/usr/bin/env python3", "python3"),
        ] {
            std::fs::write(&file, format!("{line}\nimport mlx_whisper")).unwrap();
            assert_eq!(
                from_path(dir.0.as_os_str()).unwrap(),
                PathBuf::from(expected)
            );
        }
        std::fs::write(file, "no interpreter").unwrap();
        assert!(from_path(dir.0.as_os_str()).is_err());
    }

    /// A real `warm_mlx.py` process whose `mlx_whisper` (and optionally `numpy`) is a stub.
    #[cfg(unix)]
    struct Stub {
        dir: TempDir,
        span: AudioSpan,
    }
    #[cfg(unix)]
    impl Stub {
        fn new(numpy: bool) -> Self {
            let dir = TempDir::new().unwrap();
            let write = |name: &str, text: &str| std::fs::write(dir.0.join(name), text).unwrap();
            crate::tests::stub_python(&dir.0);
            write(
                "mlx_whisper.py",
                r#"
import json, os, time
def transcribe(audio, path_or_hf_repo, **options):
    prompt = options["initial_prompt"]
    if prompt == "hold":
        open("started", "w").close()
        while not os.path.exists("release"): time.sleep(0.005)
    if prompt == "exit": os._exit(3)
    if os.path.exists("raw"):
        # Once only, precede the genuine reply on the protocol stream.
        with open("raw", "rb") as raw: data = raw.read()
        os.remove("raw")
        os.write(1, data)
    if isinstance(audio, str):
        audio = open(audio, "rb").read(4).decode()
    with open("log", "a") as log:
        log.write(json.dumps(dict(options, audio=audio, model=path_or_hf_repo)) + "\n")
    return dict(text=str(os.getpid()), language=options["language"])
"#,
            );
            if numpy {
                write(
                    "numpy.py",
                    r#"
import struct
float32 = "float32"
class Array(list):
    def astype(self, dtype): return Array(float(x) for x in self)
    def __truediv__(self, n): return Array(x / n for x in self)
def frombuffer(data, dtype):
    assert dtype == "<i2"
    return Array(x for x, in struct.iter_unpack("<h", data))
def zeros(n, dtype): return Array([0.0] * n)
"#,
                );
            }
            Self {
                dir,
                span: crate::tests::input().evidence.audio_span.unwrap(),
            }
        }
        fn adapter(&self) -> WarmMlxWhisperAdapter {
            WarmMlxWhisperAdapter::new("fixture").with_python_bin(self.dir.0.join("python"))
        }
        async fn say(
            &self,
            adapter: &WarmMlxWhisperAdapter,
            prompt: &str,
            language: Option<&str>,
            cancel: &CancellationToken,
        ) -> Result<String, PortError> {
            let opts = SttOptions {
                language_hint: language.map(String::from),
                prompt_hint: Some(prompt.into()),
            };
            adapter
                .transcribe(&self.span, &crate::tests::Store(16384), &opts, cancel)
                .await
                .map(|t| t.text)
        }
        /// Make the worker write `bytes` just before its next reply.
        fn inject(&self, bytes: &[u8]) {
            std::fs::write(self.dir.0.join("raw"), bytes).unwrap();
        }
        /// Resolves once the worker is inside a "hold" request.
        async fn held(&self) {
            while !self.dir.0.join("started").exists() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
        fn log(&self) -> Vec<Value> {
            std::fs::read_to_string(self.dir.0.join("log"))
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        }
    }

    #[cfg(unix)]
    async fn pid(adapter: &WarmMlxWhisperAdapter) -> String {
        let slot = adapter.worker.lock().await;
        let id = slot.as_ref().expect("live worker").child.id();
        id.expect("unreaped worker").to_string()
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn abandoned_requests_keep_the_worker_and_their_audio() {
        // The session runtime usually drops the future, so its token is never observed.
        for drop_future in [false, true] {
            let stub = Stub::new(false);
            let adapter = stub.adapter();
            let live = CancellationToken::new();
            let original = stub.say(&adapter, "first", None, &live).await.unwrap();

            let cancel = CancellationToken::new();
            let mut held = Box::pin(stub.say(&adapter, "hold", None, &cancel));
            tokio::select! {
                result = &mut held => panic!("unexpected result: {result:?}"),
                _ = stub.held() => (),
            }
            if drop_future {
                drop(held);
            } else {
                cancel.cancel();
                assert_eq!(held.await, Err(PortError::Cancelled));
            }
            assert_eq!(pid(&adapter).await, original);
            let audio = {
                let slot = adapter.worker.lock().await;
                let stale = slot.as_ref().unwrap().in_flight.as_ref().unwrap();
                stale._audio.as_ref().unwrap().0.join("audio.wav")
            };
            assert!(audio.is_file());

            // A caller cancelled while draining changes nothing either.
            let draining = stub.say(&adapter, "impatient", None, &live);
            let impatient = tokio::time::timeout(Duration::from_millis(30), draining).await;
            assert!(impatient.is_err());
            assert!(audio.is_file());

            std::fs::write(stub.dir.0.join("release"), "").unwrap();
            for prompt in ["next", "last"] {
                let text = stub.say(&adapter, prompt, None, &live).await.unwrap();
                assert_eq!(text, original);
                assert!(!audio.exists());
            }
            let log = stub.log();
            let prompts: Vec<_> = log.iter().map(|r| &r["initial_prompt"]).collect();
            assert_eq!(prompts, ["first", "hold", "next", "last"]);
            // The held request opened its WAV only after its caller had gone.
            assert!(log.iter().all(|r| r["audio"] == "RIFF"), "{log:?}");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn warmup_starts_the_worker_that_transcribes() {
        let stub = Stub::new(true);
        let adapter = stub.adapter().with_default_language(Some("en".into()));
        let cancel = CancellationToken::new();
        adapter.warmup(&cancel).await.unwrap();
        let warm = pid(&adapter).await;
        assert_eq!(stub.say(&adapter, "a", None, &cancel).await.unwrap(), warm);
        let log = stub.log();
        assert_eq!(log[0]["audio"], json!(vec![0.; 1600]));
        assert_eq!(log[0]["language"], "en");
        // Decoded in process and scaled to [-1, 1), so ffmpeg never runs.
        assert_eq!(log[1]["audio"], json!(vec![0.5; 640]));
        for request in &log {
            assert_eq!(request["model"], "fixture");
            assert_eq!(request["temperature"], 0.);
            assert_eq!(request["condition_on_previous_text"], false);
            assert_eq!(request["verbose"], Value::Null);
        }

        cancel.cancel();
        assert_eq!(adapter.warmup(&cancel).await, Err(PortError::Cancelled));
        assert_eq!(pid(&adapter).await, warm);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn broken_worker_is_replaced_on_the_next_call() {
        let stub = Stub::new(true);
        let adapter = stub.adapter();
        let cancel = CancellationToken::new();
        let before = stub.say(&adapter, "a", None, &cancel).await.unwrap();
        let error = stub.say(&adapter, "exit", None, &cancel).await;
        let error = error.unwrap_err().to_string();
        assert!(error.contains("EOF"), "{error}");
        let after = stub.say(&adapter, "a", None, &cancel).await.unwrap();
        assert_ne!(after, before);
    }

    /// Output that does not answer request 2, with the error it causes.
    #[cfg(unix)]
    fn bad_replies() -> Vec<(Vec<u8>, String)> {
        let mut bad = vec![
            (b"not json\n".to_vec(), "malformed JSON".into()),
            (
                vec![b' '; MAX_REPLY_BYTES + 1],
                format!("over {MAX_REPLY_BYTES} bytes"),
            ),
            (
                b"{\"ok\":true,\"text\":\"wrong\"}\n".to_vec(),
                "request null".into(),
            ),
        ];
        // Each would be a valid transcript and warmup reply but for its ID.
        for id in ["null", "\"2\"", "2.0", "1", "999"] {
            let line = format!("{{\"id\":{id},\"ok\":true,\"text\":\"wrong\"}}\n");
            bad.push((line.into_bytes(), format!("answered request {id} instead")));
        }
        bad
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bad_replies_replace_the_worker() {
        let cancel = CancellationToken::new();
        for (line, expected) in bad_replies() {
            for warmup in [false, true] {
                let stub = Stub::new(true);
                let adapter = stub.adapter();
                let before = stub.say(&adapter, "a", None, &cancel).await.unwrap();
                stub.inject(&line);
                let result = if warmup {
                    adapter.warmup(&cancel).await
                } else {
                    stub.say(&adapter, "b", None, &cancel).await.map(drop)
                };
                let error = result.unwrap_err().to_string();
                assert!(error.contains(&expected), "{error}");
                let after = stub.say(&adapter, "c", None, &cancel).await.unwrap();
                assert_ne!(after, before, "{expected}");
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bad_stale_replies_replace_the_worker() {
        let live = CancellationToken::new();
        for (line, expected) in bad_replies() {
            let stub = Stub::new(true);
            let adapter = stub.adapter();
            let before = stub.say(&adapter, "a", None, &live).await.unwrap();
            stub.inject(&line);
            tokio::select! {
                result = stub.say(&adapter, "hold", None, &live) => panic!("{result:?}"),
                _ = stub.held() => (),
            }
            std::fs::write(stub.dir.0.join("release"), "").unwrap();
            // Only the abandoned request is lost. This one runs on a new worker.
            let after = stub.say(&adapter, "b", None, &live).await.unwrap();
            assert_ne!(after, before, "{expected}");
            assert_eq!(after, pid(&adapter).await);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dropped_reads_keep_their_bytes_and_share_one_limit() {
        use futures::FutureExt;
        // JSON allows leading spaces, so the genuine reply completes the padded line.
        for (padding, fits) in [(MAX_REPLY_BYTES / 2, true), (MAX_REPLY_BYTES, false)] {
            let stub = Stub::new(true);
            stub.inject(&vec![b' '; padding]);
            let mut worker = Worker::spawn(stub.dir.0.join("python"), "fixture").unwrap();
            worker.submit(json!({"op": "warmup"}), None).unwrap();
            let mut partial_reads = 0;
            let reply = loop {
                // Polled once, then dropped.
                if let Some(reply) = worker.reply().now_or_never() {
                    break reply;
                }
                partial_reads += usize::from(!worker.received.is_empty());
                tokio::time::sleep(Duration::from_millis(1)).await;
            };
            assert!(partial_reads > 0);
            assert_eq!(reply.is_ok(), fits, "{reply:?}");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn import_failures_are_reported() {
        let stub = Stub::new(true);
        std::fs::write(
            stub.dir.0.join("mlx_whisper.py"),
            "raise ImportError('no mlx')",
        )
        .unwrap();
        let error = stub.adapter().warmup(&CancellationToken::new()).await;
        assert!(error.unwrap_err().to_string().contains("no mlx"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn default_language_defers_to_the_caller() {
        let stub = Stub::new(true);
        let cancel = CancellationToken::new();
        let adapter = stub.adapter();
        stub.say(&adapter, "a", None, &cancel).await.unwrap();
        let adapter = stub.adapter().with_default_language(Some("en".into()));
        stub.say(&adapter, "b", None, &cancel).await.unwrap();
        stub.say(&adapter, "c", Some("de"), &cancel).await.unwrap();
        let log = stub.log();
        let languages: Vec<_> = log.iter().map(|r| &r["language"]).collect();
        assert_eq!(languages, [&Value::Null, &json!("en"), &json!("de")]);
    }
}
