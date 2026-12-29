use super::*;

pub(super) const FRAME: usize = 320;

/// Streaming box filter. Each input instant covers 16000 ticks and each
/// output instant covers input_hz ticks. Carry overlap across chunk boundaries
/// so fractional ratios (e.g. 441/160) never drift.
pub struct ResamplingFramer {
    rate: u32,
    channels: u16,
    channel: u16,
    sum: i64,
    ticks: u32,
    area: i64,
    pcm: [i16; FRAME],
    filled: usize,
    sequence: u64,
    stream: StreamId,
    origin_ms: u64,
}

impl ResamplingFramer {
    /// origin_ms is the wall timestamp of the first input sample.
    pub fn new(
        rate: u32,
        channels: u16,
        stream: StreamId,
        origin_ms: u64,
    ) -> Result<Self, PortError> {
        if rate == 0 || channels == 0 {
            return Err(PortError::InvalidInput(
                "zero sample rate or channel count".into(),
            ));
        }
        Ok(Self {
            rate,
            channels,
            channel: 0,
            sum: 0,
            ticks: 0,
            area: 0,
            pcm: [0; FRAME],
            filled: 0,
            sequence: 0,
            stream,
            origin_ms,
        })
    }

    /// Accept interleaved PCM16, retaining incomplete channel groups and frames.
    pub fn push(&mut self, input: &[i16]) -> Vec<AudioFrame> {
        let origin = self.origin_ms;
        let stream = self.stream.clone();
        let mut frames = Vec::new();
        for &sample in input {
            self.sample(sample, |seq, pcm| {
                frames.push(AudioFrame {
                    start: SampleIndex(seq * 320),
                    stream_id: stream.clone(),
                    epoch: StreamEpoch(0),
                    captured_wall_ms: Some(origin.saturating_add(seq * 20)),
                    samples: pcm.to_vec(),
                });
            });
        }
        frames
    }

    pub(super) fn sample(&mut self, sample: i16, mut emit: impl FnMut(u64, [i16; FRAME])) {
        self.sum += i64::from(sample);
        self.channel += 1;
        if self.channel != self.channels {
            return;
        }
        self.channel = 0;
        let mut remaining = CANONICAL_SAMPLE_RATE_HZ;

        while remaining > 0 {
            let take = remaining.min(self.rate - self.ticks);
            remaining -= take;
            self.area += self.sum * i64::from(take);
            self.ticks += take;
            if self.ticks == self.rate {
                let divisor = i64::from(self.rate) * i64::from(self.channels);
                self.pcm[self.filled] =
                    i16::try_from(self.area / divisor).expect("weighted mean of PCM16");
                self.area = 0;
                self.ticks = 0;
                self.filled += 1;
                if self.filled == FRAME {
                    emit(self.sequence, self.pcm);
                    self.sequence += 1;
                    self.filled = 0;
                }
            }
        }
        self.sum = 0;
    }
}
