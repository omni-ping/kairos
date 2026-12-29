use super::*;
use crate::framer::FRAME;
use cpal::{
    SampleFormat,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use std::{sync::mpsc as sync, time::SystemTime};
use tokio::sync::mpsc;

type Packet = (u64, [i16; FRAME]);

/// CPAL's stream is thread-affine. Dropping the source disconnects the
/// shutdown channel so the owning thread destroys the stream there.
pub struct CpalMicSource {
    _shutdown: sync::Sender<()>,
    packets: mpsc::Receiver<Packet>,
    errors: mpsc::Receiver<cpal::StreamError>,
    expected: u64,
    delivered: u64,
    origin_ms: u64,
}

impl CpalMicSource {
    /// Use the system default input or an exact device name.
    pub fn open(device_name: Option<&str>) -> Result<Self, PortError> {
        let name = device_name.map(String::from);
        let (tx, packets) = mpsc::channel(16);
        let (err, errors) = mpsc::channel(1);
        let (shutdown, stop) = sync::channel();
        let (ready, start) = sync::channel();
        std::thread::Builder::new()
            .name("mic-input".into())
            .spawn(move || match start_capture(name, tx, err) {
                Ok((_stream, origin)) => {
                    if ready.send(Ok(origin)).is_ok() {
                        let _ = stop.recv();
                    }
                }
                Err(e) => {
                    let _ = ready.send(Err(e));
                }
            })
            .map_err(backend)?;
        Ok(Self {
            _shutdown: shutdown,
            packets,
            errors,
            expected: 0,
            delivered: 0,
            origin_ms: start.recv().map_err(backend)??,
        })
    }
}

fn start_capture(
    name: Option<String>,
    tx: mpsc::Sender<Packet>,
    errors: mpsc::Sender<cpal::StreamError>,
) -> Result<(cpal::Stream, u64), PortError> {
    let host = cpal::default_host();
    let device = if let Some(name) = name {
        let mut selected = None;
        for device in host.input_devices().map_err(backend)? {
            if device.name().map_err(backend)? == name {
                selected = Some(device);
                break;
            }
        }
        selected.ok_or_else(|| PortError::InvalidInput(format!("no input device named {name}")))?
    } else {
        host.default_input_device().ok_or(PortError::Unavailable)?
    };
    let config = device.default_input_config().map_err(backend)?;
    let build_config = config.config();
    let stream = match config.sample_format() {
        SampleFormat::F32 => build::<f32>(&device, &build_config, tx, errors),
        SampleFormat::I16 => build::<i16>(&device, &build_config, tx, errors),
        SampleFormat::U16 => build::<u16>(&device, &build_config, tx, errors),
        other => return Err(backend(format!("unsupported input format {other}"))),
    }?;
    let origin = u64::try_from(
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_err(backend)?
            .as_millis(),
    )
    .map_err(backend)?;
    stream.play().map_err(backend)?;
    Ok((stream, origin))
}

fn build<T: cpal::SizedSample>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    tx: mpsc::Sender<Packet>,
    errors: mpsc::Sender<cpal::StreamError>,
) -> Result<cpal::Stream, PortError>
where
    i16: cpal::FromSample<T>,
{
    let mut f = ResamplingFramer::new(
        config.sample_rate.0,
        config.channels,
        StreamId("mic".into()),
        0,
    )?;
    device
        .build_input_stream(
            config,
            move |data: &[T], _| capture(data, &mut f, &tx),
            move |error| {
                let _ = errors.try_send(error);
            },
            None,
        )
        .map_err(backend)
}

fn capture<T: cpal::Sample>(data: &[T], f: &mut ResamplingFramer, tx: &mpsc::Sender<Packet>)
where
    i16: cpal::FromSample<T>,
{
    for &sample in data {
        f.sample(sample.to_sample::<i16>(), |seq, pcm| {
            // Sequence advances even when full. Report gaps off the audio thread.
            let _ = tx.try_send((seq, pcm));
        });
    }
}

#[async_trait]
impl AudioSource for CpalMicSource {
    async fn next_frame(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<Option<AudioFrame>, PortError> {
        let (seq, pcm) = tokio::select! {
            biased;
            _=cancel.cancelled()=>return Err(PortError::Cancelled),
            error=self.errors.recv()=>return Err(error.map(backend).unwrap_or(PortError::Unavailable)),
            packet=self.packets.recv()=>packet.ok_or(PortError::Unavailable)?,
        };
        if seq > self.expected {
            eprintln!(
                "microphone gap: dropped {} frames ({} ms) on queue overflow",
                seq - self.expected,
                (seq - self.expected) * 20
            );
        }
        self.expected = seq + 1;
        // The audio store requires contiguous PCM. Wall time retains gaps.
        let start = SampleIndex(self.delivered * 320);
        self.delivered += 1;
        Ok(Some(AudioFrame {
            start,
            epoch: StreamEpoch(0),
            stream_id: StreamId("mic".into()),
            samples: pcm.to_vec(),
            captured_wall_ms: Some(self.origin_ms + seq * 20),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn overflow_preserves_wall_gap_and_contiguous_pcm() {
        let (tx, packets) = mpsc::channel(1);
        let (_err, errors) = mpsc::channel(1);
        let mut source = CpalMicSource {
            _shutdown: sync::channel().0,
            packets,
            errors,
            expected: 0,
            delivered: 0,
            origin_ms: 100,
        };
        let cancel = CancellationToken::new();
        let mut f = ResamplingFramer::new(16000, 1, StreamId("mic".into()), 100).unwrap();
        capture(&[0f32; FRAME * 2], &mut f, &tx);
        let first = source.next_frame(&cancel).await.unwrap().unwrap();
        assert_eq!(first.captured_wall_ms, Some(100));
        capture(&[0.5f32; FRAME], &mut f, &tx);
        let frame = source.next_frame(&cancel).await.unwrap().unwrap();
        assert_eq!(frame.start, SampleIndex(320));
        assert_eq!(frame.samples, vec![16384; FRAME]);
        assert_eq!(frame.captured_wall_ms, Some(140));
        cancel.cancel();
        assert_eq!(source.next_frame(&cancel).await, Err(PortError::Cancelled));
    }
}
