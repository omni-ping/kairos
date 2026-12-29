use super::*;
use std::sync::Mutex;
#[derive(Clone, Debug, PartialEq)]
pub enum ResponderCall {
    Commit(TurnId, Option<String>, AudioSpan),
    Duck(u64),
    Unduck(u64),
    Stop(u64),
}
#[derive(Default)]
pub struct RecordingStubResponder {
    calls: Mutex<Vec<ResponderCall>>,
    pub spoken_text: String,
}
impl RecordingStubResponder {
    pub fn calls(&self) -> Result<Vec<ResponderCall>, PortError> {
        Ok(self.calls.lock().map_err(backend)?.clone())
    }
    fn record(&self, call: ResponderCall) -> Result<(), PortError> {
        self.calls.lock().map_err(backend)?.push(call);
        Ok(())
    }
}
#[async_trait]
impl ResponderPort for RecordingStubResponder {
    async fn commit_turn(
        &self,
        id: TurnId,
        text: Option<&str>,
        span: &AudioSpan,
    ) -> Result<(), PortError> {
        self.record(ResponderCall::Commit(
            id,
            text.map(String::from),
            span.clone(),
        ))
    }
    async fn duck(&self, e: u64) -> Result<(), PortError> {
        self.record(ResponderCall::Duck(e))
    }
    async fn unduck(&self, e: u64) -> Result<(), PortError> {
        self.record(ResponderCall::Unduck(e))
    }
    async fn stop(&self, e: u64) -> Result<String, PortError> {
        self.record(ResponderCall::Stop(e))?;
        Ok(self.spoken_text.clone())
    }
}

#[cfg(feature = "jsonl-trace")]
mod trace {
    use super::*;
    use serde_json::json;
    use std::{fs::File, io::Write, time::SystemTime};
    pub struct JsonlTraceSink(Mutex<(File, Option<String>)>);
    impl JsonlTraceSink {
        pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self, PortError> {
            Ok(Self(Mutex::new((
                File::options()
                    .append(true)
                    .create(true)
                    .open(path)
                    .map_err(backend)?,
                None,
            ))))
        }
        fn write(&self, row: serde_json::Value) {
            let mut writer = self.0.lock().expect("trace writer poisoned");
            if let Err(e) = writer.0.write_all(format!("{row}\n").as_bytes()) {
                eprintln!("trace write failed: {e}");
                writer.1 = Some(e.to_string());
            }
        }
        /// Also reports prior write failures because TraceSink has infallible methods.
        pub fn flush(&self) -> Result<(), PortError> {
            let mut w = self.0.lock().map_err(backend)?;
            w.0.flush().map_err(backend)?;
            match &w.1 {
                Some(e) => Err(backend(e)),
                None => Ok(()),
            }
        }
    }
    impl TraceSink for JsonlTraceSink {
        fn record_event(&self, s: u64, w: u64, e: &DomainEvent) {
            self.write(json!({"stream_ms":s,"wall_ms":w,"event":e}))
        }
        fn record_effect(&self, s: u64, w: u64, e: &Effect) {
            self.write(json!({"stream_ms":s,"wall_ms":w,"effect":e}))
        }
        fn record_prediction(&self, s: u64, p: &PredictionRecord) {
            let w = SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .expect("clock before epoch")
                .as_millis();
            self.write(json!({"stream_ms":s,"wall_ms":w,"prediction":p}))
        }
    }
}
#[cfg(feature = "jsonl-trace")]
pub use trace::*;

/// Deterministic offline STT for smoke runs. Never reads fixture labels.
pub struct FakeStt;
#[async_trait]
impl BatchSttPort for FakeStt {
    fn model_id(&self) -> &str {
        "fake-v1"
    }
    async fn transcribe(
        &self,
        span: &AudioSpan,
        _: &dyn AudioStore,
        _: &SttOptions,
        cancel: &CancellationToken,
    ) -> Result<TranscriptRevision, PortError> {
        check(cancel)?;
        Ok(TranscriptRevision {
            revision: 1,
            covered_audio: span.clone(),
            text: "speech".into(),
            stable_prefix_len: 0,
            is_final: true,
            diagnostics: SttDiagnostics::default(),
        })
    }
}
