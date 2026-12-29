use super::*;
use serde_json::{Value, json};
use std::{
    fs,
    io::BufWriter,
    path::{Path, PathBuf},
};
use tokio::time::{Duration, Instant};

pub struct RealtimeWavSource {
    source: WavFileSource,
    realtime: bool,
    deadline: Option<Instant>,
}
impl RealtimeWavSource {
    /// Play just the file, without the evaluation source's trailing silence.
    pub fn open(path: impl AsRef<Path>, realtime: bool) -> Result<Self, PortError> {
        Ok(Self {
            source: WavFileSource::with_options(path, 20, 0)?,
            realtime,
            deadline: None,
        })
    }
}
#[async_trait]
impl AudioSource for RealtimeWavSource {
    async fn next_frame(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<Option<AudioFrame>, PortError> {
        check(cancel)?;
        if self.realtime && self.source.remaining > 0 {
            let period = Duration::from_millis(20);
            let deadline = *self.deadline.get_or_insert_with(|| Instant::now() + period);
            tokio::select! {
                _=cancel.cancelled()=>return Err(PortError::Cancelled),
                _=tokio::time::sleep_until(deadline)=>{}
            }
            self.deadline = Some(deadline + period);
        }
        self.source.next_frame(cancel).await
    }
}

/// Streams PCM to disk. Call finish to finalize the WAV and publish case.json.
pub struct SessionRecorder {
    dir: PathBuf,
    id: String,
    audio: hound::WavWriter<BufWriter<fs::File>>,
    commits: Vec<Commit>,
    events: Vec<Value>,
}
#[derive(serde::Serialize)]
struct Commit {
    stream_ms: u64,
    turn_id: TurnId,
    transcript: Option<String>,
}
impl SessionRecorder {
    pub fn create(root: impl AsRef<Path>, id: &str) -> Result<Self, PortError> {
        if matches!(id, "" | "." | "..") || id.contains(['/', '\\', '\0']) {
            return Err(PortError::InvalidInput("invalid session id".into()));
        }
        let dir = root.as_ref().join(id);
        fs::create_dir_all(root).map_err(backend)?;
        fs::create_dir(&dir).map_err(backend)?;
        let audio = hound::WavWriter::create(
            dir.join("audio.wav"),
            hound::WavSpec {
                channels: 1,
                sample_rate: CANONICAL_SAMPLE_RATE_HZ,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            },
        )
        .map_err(backend)?;
        Ok(Self {
            dir,
            id: id.into(),
            audio,
            commits: vec![],
            events: vec![],
        })
    }
    pub fn record_frame(&mut self, frame: &AudioFrame) -> Result<(), PortError> {
        if frame.start.0 != u64::from(self.audio.duration()) {
            return Err(PortError::InvalidInput("non-contiguous recording".into()));
        }
        for &sample in &frame.samples {
            self.audio.write_sample(sample).map_err(backend)?;
        }
        Ok(())
    }
    pub fn record_event(&mut self, stream_ms: u64, event: &DomainEvent) -> Result<(), PortError> {
        let event = serde_json::to_value(event).map_err(backend)?;
        self.events
            .push(json!({"stream_ms":stream_ms,"event":event}));
        Ok(())
    }
    pub fn record_commit(&mut self, stream_ms: u64, turn_id: TurnId, transcript: Option<&str>) {
        self.commits.push(Commit {
            stream_ms,
            turn_id,
            transcript: transcript.map(String::from),
        });
    }
    pub fn finish(self) -> Result<PathBuf, PortError> {
        let duration = u64::from(self.audio.duration()).div_ceil(16);
        self.audio.finalize().map_err(backend)?;
        if duration == 0 {
            return Err(PortError::InvalidInput("empty session".into()));
        }
        // Replay labels describe observed behavior, not human annotations.
        // A decision during the runtime's EOF drain belongs at the audio end.
        let mut checkpoints = Vec::new();
        for (i, c) in self.commits.iter().enumerate() {
            let t = c.stream_ms.min(duration);
            checkpoints.push(json!({"id":format!("commit-{i}"),"pause_start_ms":t,"pause_end_ms":t,
                "expected_action":"RESPOND","acceptable_window_ms":[t,t],"notes":"Observed commit"}));
        }
        if checkpoints.is_empty() {
            checkpoints.push(
                json!({"id":"no-commit","pause_start_ms":0,"pause_end_ms":duration,
                "expected_action":"WAIT","notes":"No commit observed"}),
            );
        }
        let case = json!({
            "id":self.id,"category":"live","audio_file":"audio.wav","duration_ms":duration,
            "source":{"dataset":"local","split":"live","upstream_id":self.id,"license":"unspecified","synthetic":false},
            "reference_transcript":"","conversation_history":[],"checkpoints":checkpoints,
            "metadata":{"commits":self.commits,"events":self.events}
        });
        fs::write(
            self.dir.join("case.json"),
            serde_json::to_vec_pretty(&case).map_err(backend)?,
        )
        .map_err(backend)?;
        Ok(self.dir)
    }
}
