#[cfg(any(feature = "wav", feature = "energy-vad"))]
use super::*;
#[cfg(feature = "wav")]
pub struct WavFileSource {
    reader: WavReader,
    stream_id: StreamId,
    frame: usize,
    next: u64,
    pub(super) remaining: u64,
}
#[cfg(feature = "wav")]
type WavReader = hound::WavReader<std::io::BufReader<std::fs::File>>;
#[cfg(feature = "wav")]
fn canonical<R: std::io::Read>(reader: R) -> Result<hound::WavReader<R>, PortError> {
    let reader =
        hound::WavReader::new(reader).map_err(|e| PortError::InvalidInput(format!("WAV: {e}")))?;
    let s = reader.spec();
    if s.channels != 1
        || s.sample_rate != CANONICAL_SAMPLE_RATE_HZ
        || s.bits_per_sample != 16
        || s.sample_format != hound::SampleFormat::Int
    {
        return Err(PortError::InvalidInput("normalize to mono PCM16 with ffmpeg -i input.wav -ac 1 -ar 16000 -c:a pcm_s16le output.wav".into()));
    }
    Ok(reader)
}
#[cfg(feature = "wav")]
fn open(path: &std::path::Path) -> Result<std::io::BufReader<std::fs::File>, PortError> {
    std::fs::File::open(path)
        .map(std::io::BufReader::new)
        .map_err(|e| PortError::InvalidInput(format!("WAV: {e}")))
}
/// [`read_wav_pcm16_tail_from_reader`] for the file at `path`.
#[cfg(feature = "wav")]
pub fn read_wav_pcm16_tail(
    path: impl AsRef<std::path::Path>,
    max_samples: u32,
) -> Result<Vec<i16>, PortError> {
    read_wav_pcm16_tail_from_reader(open(path.as_ref())?, max_samples)
}
/// The last `max_samples` of a 16 kHz mono PCM16 WAV, or all of a shorter one, without
/// the frame padding or trailing silence that [`WavFileSource`] adds. Earlier audio is
/// skipped by seeking, so memory is bounded by `max_samples`. Samples are read one at a
/// time, so buffer a file.
#[cfg(feature = "wav")]
pub fn read_wav_pcm16_tail_from_reader(
    reader: impl std::io::Read + std::io::Seek,
    max_samples: u32,
) -> Result<Vec<i16>, PortError> {
    let mut reader = canonical(reader)?;
    let skip = reader.duration().saturating_sub(max_samples);
    reader.seek(skip).map_err(backend)?;
    reader
        .into_samples::<i16>()
        .collect::<Result<_, _>>()
        .map_err(backend)
}
#[cfg(feature = "wav")]
impl WavFileSource {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self, PortError> {
        Self::with_options(path, 20, 2000)
    }
    pub fn with_options(
        path: impl AsRef<std::path::Path>,
        frame_ms: u32,
        trailing_silence_ms: u64,
    ) -> Result<Self, PortError> {
        let path = path.as_ref();
        let reader = canonical(open(path)?)?;
        let frame = frame_ms
            .checked_mul(16)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| *n > 0)
            .ok_or_else(|| PortError::InvalidInput("invalid frame_ms".into()))?;
        let remaining = trailing_silence_ms
            .checked_mul(16)
            .and_then(|n| n.checked_add(reader.duration().into()))
            .ok_or_else(|| PortError::InvalidInput("duration overflow".into()))?;
        Ok(Self {
            reader,
            stream_id: StreamId(path.to_string_lossy().into_owned()),
            frame,
            next: 0,
            remaining,
        })
    }
}
#[cfg(feature = "wav")]
#[async_trait]
impl AudioSource for WavFileSource {
    async fn next_frame(
        &mut self,
        cancel: &CancellationToken,
    ) -> Result<Option<AudioFrame>, PortError> {
        check(cancel)?;
        if self.remaining == 0 {
            return Ok(None);
        }
        let mut samples = self
            .reader
            .samples::<i16>()
            .take(self.frame)
            .collect::<Result<Vec<_>, _>>()
            .map_err(backend)?;
        samples.resize(self.frame, 0);
        let start = SampleIndex(self.next);
        let len = u64::try_from(self.frame).map_err(backend)?;
        self.next = self
            .next
            .checked_add(len)
            .ok_or_else(|| PortError::InvalidInput("sample index overflow".into()))?;
        self.remaining = self.remaining.saturating_sub(len);
        Ok(Some(AudioFrame {
            start,
            samples,
            stream_id: self.stream_id.clone(),
            epoch: StreamEpoch(0),
            captured_wall_ms: None,
        }))
    }
}

#[cfg(any(feature = "energy-vad", feature = "onnx"))]
pub(crate) fn rms(samples: &[i16]) -> f32 {
    let (power, count) = samples.iter().fold((0.0f32, 0.0f32), |(power, n), &s| {
        (power + (f32::from(s) / 32768.).powi(2), n + 1.)
    });
    10. * (power / count).max(1e-12).log10()
}
#[cfg(feature = "energy-vad")]
pub struct EnergyVad {
    floor: f32,
}
#[cfg(feature = "energy-vad")]
impl Default for EnergyVad {
    fn default() -> Self {
        Self { floor: -60. }
    }
}
#[cfg(feature = "energy-vad")]
impl VadPort for EnergyVad {
    fn model_id(&self) -> &str {
        "energy"
    }
    fn reset(&mut self) {
        *self = Self::default()
    }
    fn observe(&mut self, f: &AudioFrame) -> Result<Vec<VadObservation>, PortError> {
        if f.samples.is_empty() {
            return Err(PortError::InvalidInput("empty frame".into()));
        }
        let end = f
            .start
            .0
            .checked_add(u64::try_from(f.samples.len()).map_err(backend)?)
            .ok_or_else(|| PortError::InvalidInput("sample index overflow".into()))?;
        let span = AudioSpan::new(f.stream_id.clone(), f.epoch, f.start, SampleIndex(end))
            .map_err(backend)?;
        let rms_dbfs = rms(&f.samples);
        let snr = rms_dbfs - self.floor;
        let speech_prob = 1. / (1. + ((10. - snr) / 3.).exp());
        // Reduce the contribution of likely speech to the noise estimate.
        self.floor += 0.05 * (1. - speech_prob) * (rms_dbfs.max(-75.) - self.floor);
        Ok(vec![VadObservation {
            span,
            speech_prob,
            rms_dbfs,
        }])
    }
}
