use super::*;
use async_trait::async_trait;
use futures_util::{SinkExt, StreamExt, stream::SplitStream};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{rc::Rc, sync::Mutex};
use tokio::{
    net::TcpStream,
    sync::mpsc,
    time::{Duration, timeout},
};
use tokio_tungstenite::{
    WebSocketStream, accept_async_with_config,
    tungstenite::{Error as WsError, Message, protocol::WebSocketConfig},
};
use turn_runtime::{RunMode, SessionRunner};

type Socket = WebSocketStream<TcpStream>;
const MAX_BYTES: usize = 256 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(10);

async fn write_bounded(write: impl Future<Output = Result<(), WsError>>) -> Result<(), WsError> {
    timeout(IO_TIMEOUT, write)
        .await
        .map_err(|_| WsError::Io(std::io::ErrorKind::TimedOut.into()))?
}

fn read_error(error: WsError) -> PortError {
    match error {
        WsError::ConnectionClosed
        | WsError::AlreadyClosed
        | WsError::Protocol(
            tokio_tungstenite::tungstenite::error::ProtocolError::ResetWithoutClosingHandshake,
        ) => PortError::Cancelled,
        WsError::Io(e) => PortError::Backend(e.to_string()),
        other => invalid(other),
    }
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Control {
    SessionStart { room_id: String, sample_rate: u32 },
    PlaybackStarted { epoch: u64 },
    PlaybackSpoken { epoch: u64, text: String },
    PlaybackEnded { epoch: u64 },
    SessionEnd,
}

#[derive(Default)]
struct Playback {
    latest: Option<u64>,
    active: Option<(u64, String)>,
}
impl Playback {
    fn finish(&mut self, epoch: u64) -> Option<String> {
        self.active
            .take_if(|(id, _)| *id == epoch)
            .map(|(_, text)| text)
    }
}

struct WsAudioSource {
    reader: SplitStream<Socket>,
    playback: Arc<Mutex<Playback>>,
    stream_id: StreamId,
    next: SampleIndex,
    pending: std::collections::VecDeque<i16>,
}

fn invalid(e: impl std::fmt::Display) -> PortError {
    PortError::InvalidInput(e.to_string())
}

impl WsAudioSource {
    async fn read(&mut self) -> Result<SessionInput, PortError> {
        loop {
            if !self.pending.is_empty() {
                let n = self.pending.len().min(320);
                let start = self.next;
                self.next = SampleIndex(
                    start
                        .0
                        .checked_add(u64::try_from(n).map_err(invalid)?)
                        .ok_or_else(|| invalid("stream too long"))?,
                );
                return Ok(SessionInput::Audio(AudioFrame {
                    start,
                    stream_id: self.stream_id.clone(),
                    epoch: StreamEpoch(0),
                    captured_wall_ms: None,
                    samples: self.pending.drain(..n).collect(),
                }));
            }
            match self.reader.next().await.transpose().map_err(read_error)? {
                None | Some(Message::Close(_)) => return Err(PortError::Cancelled),
                Some(Message::Binary(data)) => {
                    let (pairs, tail) = data.as_chunks::<2>();
                    if pairs.is_empty() || !tail.is_empty() {
                        return Err(invalid("expected nonempty i16le PCM"));
                    }
                    self.pending
                        .extend(pairs.iter().copied().map(i16::from_le_bytes));
                }
                Some(Message::Text(data)) => {
                    let mut playback = self.playback.lock().map_err(|_| PortError::Unavailable)?;
                    match serde_json::from_str(&data).map_err(invalid)? {
                        Control::SessionEnd => return Err(PortError::Cancelled),
                        Control::SessionStart { .. } => {
                            return Err(invalid("session already started"));
                        }
                        Control::PlaybackStarted { epoch } => {
                            if playback.latest.is_none_or(|id| epoch > id) {
                                playback.latest = Some(epoch);
                                playback.active = Some((epoch, String::new()));
                                return Ok(SessionInput::PlaybackStarted { epoch });
                            }
                        }
                        Control::PlaybackSpoken { epoch, text } => {
                            if let Some((id, spoken)) = &mut playback.active
                                && *id == epoch
                            {
                                if text.len() > MAX_BYTES - spoken.len() {
                                    return Err(invalid("playback text too long"));
                                }
                                spoken.push_str(&text);
                            }
                        }
                        Control::PlaybackEnded { epoch } => {
                            if let Some(spoken_text) = playback.finish(epoch) {
                                return Ok(SessionInput::PlaybackFinished { epoch, spoken_text });
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}
#[async_trait]
impl AudioSource for WsAudioSource {
    async fn next_input(
        &mut self,
        c: &CancellationToken,
    ) -> Result<Option<SessionInput>, PortError> {
        tokio::select! {
            _ = c.cancelled() => Err(PortError::Cancelled),
            input = self.read() => input.map(Some),
        }
    }
    async fn next_frame(&mut self, c: &CancellationToken) -> Result<Option<AudioFrame>, PortError> {
        match self.next_input(c).await? {
            Some(SessionInput::Audio(f)) => Ok(Some(f)),
            None => Ok(None),
            _ => Err(invalid("playback requires duplex input")),
        }
    }
}

struct WsResponder {
    tx: mpsc::Sender<Value>,
    active: Mutex<Option<OperationToken>>,
    diagnostics: Mutex<Option<(TurnId, SttDiagnostics)>>,
    playback: Arc<Mutex<Playback>>,
    cancel: CancellationToken,
}
impl WsResponder {
    fn emit(&self, event: Value) -> Result<(), PortError> {
        self.tx.try_send(event).map_err(|_| PortError::Unavailable)
    }
    fn diagnostics_for(&self, id: TurnId, consume: bool) -> Option<SttDiagnostics> {
        let mut guard = self.diagnostics.lock().ok()?;
        if guard.as_ref().is_some_and(|(turn_id, _)| *turn_id == id) {
            if consume {
                guard.take().map(|(_, d)| d)
            } else {
                guard.as_ref().map(|(_, d)| d.clone())
            }
        } else {
            None
        }
    }
}

fn attach_diagnostics(mut event: Value, diagnostics: Option<&SttDiagnostics>) -> Value {
    if let (Some(map), Some(diagnostics)) = (event.as_object_mut(), diagnostics) {
        if let Some(v) = diagnostics.avg_logprob.filter(|v| v.is_finite()) {
            map.insert("avg_logprob".into(), json!(v));
        }
        if let Some(v) = diagnostics.no_speech_prob.filter(|v| v.is_finite()) {
            map.insert("no_speech_prob".into(), json!(v));
        }
    }
    event
}
#[async_trait]
impl ResponderPort for WsResponder {
    async fn prepare_turn(
        &self,
        id: TurnId,
        text: Option<&str>,
        _: &AudioSpan,
    ) -> Result<(), PortError> {
        let diagnostics = self.diagnostics_for(id, false).filter(|_| text.is_some());
        self.emit(attach_diagnostics(
            json!({"type":"prepare_turn","turn_id":id,"transcript":text}),
            diagnostics.as_ref(),
        ))
    }
    async fn cancel_prepared(&self, id: TurnId) -> Result<(), PortError> {
        self.emit(json!({"type":"cancel_prepared","turn_id":id}))
    }
    async fn commit_turn(
        &self,
        id: TurnId,
        text: Option<&str>,
        _: &AudioSpan,
    ) -> Result<(), PortError> {
        let diagnostics = self.diagnostics_for(id, true).filter(|_| text.is_some());
        self.emit(attach_diagnostics(
            json!({"type":"commit_turn","turn_id":id,"transcript":text}),
            diagnostics.as_ref(),
        ))
    }
    async fn duck(&self, epoch: u64) -> Result<(), PortError> {
        self.emit(json!({"type":"duck","epoch":epoch}))
    }
    async fn unduck(&self, epoch: u64) -> Result<(), PortError> {
        self.emit(json!({"type":"unduck","epoch":epoch}))
    }
    async fn stop(&self, epoch: u64) -> Result<String, PortError> {
        let text = self
            .playback
            .lock()
            .map_err(|_| PortError::Unavailable)?
            .finish(epoch)
            .ok_or_else(|| invalid("inactive playback"))?;
        self.emit(json!({"type":"stop","epoch":epoch,"spoken_text_so_far":text}))?;
        self.emit(
            json!({"type":"barge_in","action":"interrupt","epoch":epoch,"spoken_text_so_far":text}),
        )?;
        Ok(text)
    }
}
impl TraceSink for WsResponder {
    fn record_event(&self, _: u64, _: u64, e: &DomainEvent) {
        // Tracing includes late completions even after the reducer fences a generation.
        if let DomainEvent::TranscriptRevised { token, .. }
        | DomainEvent::InferenceFailed { token, .. } = e
            && !self
                .active
                .lock()
                .is_ok_and(|active| active.as_ref() == Some(token))
        {
            return;
        }
        let value = match e {
            DomainEvent::SpeechStarted { at, .. } => {
                if let Ok(mut diagnostics) = self.diagnostics.lock() {
                    *diagnostics = None;
                }
                json!({"type":"vad","speech":true,"stream_ms":at.to_stream_ms()})
            }
            DomainEvent::SpeechStopped { at, .. } => {
                json!({"type":"vad","speech":false,"stream_ms":at.to_stream_ms()})
            }
            DomainEvent::TranscriptRevised {
                token, transcript, ..
            } => {
                if let Ok(mut diagnostics) = self.diagnostics.lock() {
                    *diagnostics = Some((token.turn_id, transcript.diagnostics.clone()));
                }
                attach_diagnostics(
                    json!({"type":"transcript","turn_id":token.turn_id,"text":transcript.text,"revision":transcript.revision}),
                    Some(&transcript.diagnostics),
                )
            }
            DomainEvent::InferenceFailed { reason, .. } => json!({"type":"error","message":reason}),
            _ => return,
        };
        if self.emit(value).is_err() {
            self.cancel.cancel()
        }
    }
    fn record_effect(&self, _: u64, _: u64, e: &Effect) {
        match e {
            Effect::EvaluateEvidence { token, .. } => {
                *self.active.lock().expect("active operation") = Some(token.clone())
            }
            Effect::CancelOperations { .. }
            | Effect::PrepareTurn { .. }
            | Effect::CommitTurn { .. }
            | Effect::DiscardTurn { .. }
            | Effect::ScheduleSilenceDeadline { .. } => {
                *self.active.lock().expect("active operation") = None
            }
            _ => {}
        }
        if let Effect::DiscardTurn {
            turn_id, reason, ..
        } = e
        {
            if let Ok(mut diagnostics) = self.diagnostics.lock() {
                *diagnostics = None;
            }
            let action = match reason {
                DiscardReason::Backchannel => Some("backchannel"),
                DiscardReason::Noise => Some("noise"),
                _ => None,
            };
            if let Some(action) = action
                && let Ok(p) = self.playback.lock()
                && let Some((epoch, _)) = &p.active
                && self
                    .emit(json!({"type":"barge_in","epoch":epoch,"action":action}))
                    .is_err()
            {
                self.cancel.cancel()
            }
            if self
                .emit(json!({"type":"ignored","turn_id":turn_id,"reason":reason}))
                .is_err()
            {
                self.cancel.cancel()
            }
        }
    }
    fn record_prediction(&self, _: u64, _: &PredictionRecord) {}
}

fn message(value: Value) -> Message {
    Message::text(value.to_string())
}

async fn start(socket: &mut Socket) -> Result<String> {
    while let Some(frame) = socket.next().await {
        match frame? {
            Message::Ping(_) | Message::Pong(_) => continue,
            Message::Text(data) => {
                if let Control::SessionStart {
                    room_id,
                    sample_rate,
                } = serde_json::from_str(&data)?
                {
                    ensure!(!room_id.trim().is_empty(), "empty room_id");
                    ensure!(sample_rate == 16000, "expected sample_rate 16000");
                    return Ok(room_id);
                }
            }
            _ => {}
        }
        break;
    }
    anyhow::bail!("expected session_start")
}

pub(super) async fn connection(stream: TcpStream, engine: Rc<Engine>, serial: u64) -> Result<()> {
    stream.set_nodelay(true)?;
    let config = WebSocketConfig::default()
        .max_message_size(Some(MAX_BYTES))
        .max_frame_size(Some(MAX_BYTES));
    let socket = timeout(IO_TIMEOUT, accept_async_with_config(stream, Some(config))).await??;
    // A peer may disappear during any write, including a queued event or
    // the close handshake. Dropping the session also cancels its model jobs.
    match conversation(socket, engine, serial).await {
        Ok(()) | Err(WsError::AlreadyClosed | WsError::ConnectionClosed) => Ok(()),
        Err(WsError::Io(e))
            if matches!(
                e.kind(),
                std::io::ErrorKind::BrokenPipe
                    | std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::ConnectionAborted
                    | std::io::ErrorKind::NotConnected
            ) =>
        {
            Ok(())
        }
        Err(e) => Err(e.into()),
    }
}

async fn conversation(mut socket: Socket, engine: Rc<Engine>, serial: u64) -> Result<(), WsError> {
    let room = match timeout(IO_TIMEOUT, start(&mut socket))
        .await
        .map_err(|_| anyhow::anyhow!("session_start timed out"))
        .and_then(|room| room)
    {
        Ok(room) => room,
        Err(e) => {
            write_bounded(socket.send(message(json!({"type":"error","message":e.to_string()}))))
                .await?;
            return write_bounded(socket.close(None)).await;
        }
    };
    let id = format!("ws-{serial}");
    let stream_id = StreamId(id.clone());
    let state = SessionState::new(SessionId(id.clone()), stream_id.clone(), StreamEpoch(0))
        .with_prepare_window_ms(engine.window);
    let mut vad = (engine.vad)();
    let playback = Arc::new(Mutex::new(Playback::default()));
    let cancel = CancellationToken::new();
    let _guard = cancel.clone().drop_guard();
    let (tx, mut rx) = mpsc::channel(128);
    let responder = Arc::new(WsResponder {
        tx,
        active: Mutex::default(),
        diagnostics: Mutex::default(),
        playback: playback.clone(),
        cancel: cancel.clone(),
    });
    let mut runner = SessionRunner::new(
        state,
        engine.policy.as_ref(),
        engine.workflow.clone(),
        responder.clone(),
        RunMode::Realtime,
    );
    runner.eager_stt_on_speech_stop = engine.eager;
    runner.responder = Some(responder);
    write_bounded(socket.send(message(
        json!({"type":"ready","sample_rate":16000,"room_id":room,"session_id":id}),
    )))
    .await?;
    let (mut writer, reader) = socket.split();
    let mut source = WsAudioSource {
        reader,
        stream_id,
        playback,
        next: SampleIndex(0),
        pending: Default::default(),
    };
    let session = runner.run(&mut source, vad.as_mut(), &cancel);
    tokio::pin!(session);
    loop {
        tokio::select! {
            result = &mut session => {
                if let Err(e) = result && !matches!(e, PortError::Cancelled) {
                    write_bounded(writer.send(message(json!({"type":"error","message":e.to_string()})))).await?;
                }
                break
            }
            Some(event) = rx.recv() => write_bounded(writer.send(message(event))).await?,
        }
    }
    write_bounded(writer.close()).await
}
