use super::invalid;
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};
use turn_domain::*;
use turn_ports::*;

#[derive(Default)]
struct Ring {
    pcm: VecDeque<i16>,
    range: Option<AudioSpan>,
    pins: BTreeMap<SampleIndex, usize>,
}
impl Ring {
    fn indices(&self, s: &AudioSpan) -> Result<std::ops::Range<usize>, PortError> {
        let r = self.range.as_ref().ok_or(PortError::Unavailable)?;
        if r.stream_id != s.stream_id
            || r.epoch != s.epoch
            || s.start() < r.start()
            || s.end() > r.end()
        {
            return Err(invalid("span outside retained stream"));
        }
        let offset = |x: SampleIndex| usize::try_from(x.0 - r.start().0).expect("within deque");
        Ok(offset(s.start())..offset(s.end()))
    }
}
#[derive(Clone)]
pub struct RingBufferAudioStore {
    capacity: usize,
    inner: Arc<Mutex<Ring>>,
}
impl Default for RingBufferAudioStore {
    fn default() -> Self {
        Self::new(960000)
    }
}
impl RingBufferAudioStore {
    pub(crate) fn retained_span(&self) -> Result<AudioSpan, PortError> {
        self.inner
            .lock()
            .unwrap()
            .range
            .clone()
            .ok_or(PortError::Unavailable)
    }
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            inner: Default::default(),
        }
    }
}
impl AudioStore for RingBufferAudioStore {
    fn append(&self, f: &AudioFrame) -> Result<AudioSpan, PortError> {
        let n = f.samples.len();
        if n > self.capacity {
            return Err(PortError::Unavailable);
        }
        let end = SampleIndex(
            f.start
                .0
                .checked_add(u64::try_from(n).map_err(|_| invalid("frame length"))?)
                .ok_or_else(|| invalid("sample overflow"))?,
        );
        let span = |start| {
            AudioSpan::new(f.stream_id.clone(), f.epoch, start, end)
                .map_err(|_| invalid("invalid frame"))
        };
        let mut r = self.inner.lock().unwrap();
        if let Some(old) = &r.range
            && (old.stream_id != f.stream_id || old.epoch != f.epoch || old.end() != f.start)
        {
            return Err(invalid("non-contiguous frame"));
        }
        let remove = r.pcm.len().saturating_sub(self.capacity - n);
        let base =
            SampleIndex(f.start.0 - u64::try_from(r.pcm.len() - remove).expect("retained length"));
        if r.pins.keys().next().is_some_and(|p| *p < base) {
            return Err(PortError::Unavailable);
        }
        r.range = Some(span(base)?);
        r.pcm.drain(..remove);
        r.pcm.extend(&f.samples);
        span(f.start)
    }
    fn read_pcm_i16(&self, s: &AudioSpan) -> Result<Vec<i16>, PortError> {
        let r = self.inner.lock().unwrap();
        Ok(r.pcm.range(r.indices(s)?).copied().collect())
    }
    fn retain(&self, s: &AudioSpan) -> Result<AudioLease, PortError> {
        let inner = self.inner.clone();
        let key = s.start();
        {
            let mut r = inner.lock().unwrap();
            r.indices(s)?;
            *r.pins.entry(key).or_default() += 1;
        }
        Ok(AudioLease::new(s.clone(), move || {
            let mut r = inner.lock().unwrap();
            let count = r.pins.get_mut(&key).expect("live lease");
            *count -= 1;
            if *count == 0 {
                r.pins.remove(&key);
            }
        }))
    }
}
#[derive(Clone, Debug)]
pub struct VadSegmenterConfig {
    pub speech_start_threshold: f32,
    pub speech_end_threshold: f32,
    pub min_speech_ms: u64,
    pub min_silence_ms: u64,
    pub pre_roll_ms: u64,
    pub post_roll_ms: u64,
}
impl Default for VadSegmenterConfig {
    fn default() -> Self {
        Self {
            speech_start_threshold: 0.5,
            speech_end_threshold: 0.35,
            min_speech_ms: 80,
            min_silence_ms: 150,
            pre_roll_ms: 300,
            post_roll_ms: 150,
        }
    }
}
#[derive(Default)]
pub struct VadSegmenter {
    config: VadSegmenterConfig,
    first: Option<SampleIndex>,
    last: Option<AudioSpan>,
    speaking: bool,
    candidate: Option<SampleIndex>,
}
impl VadSegmenter {
    pub fn new(config: VadSegmenterConfig) -> Self {
        Self {
            config,
            ..Default::default()
        }
    }
    // A confirmed onset is backdated to its first qualifying observation.
    pub(crate) fn pending_onset(&self) -> Option<SampleIndex> {
        if self.speaking { None } else { self.candidate }
    }

    pub fn observe(&mut self, o: &VadObservation) -> Result<Option<DomainEvent>, PortError> {
        let s = &o.span;
        let c = &self.config;
        if !(0.0..=1.).contains(&c.speech_start_threshold)
            || !(0.0..=c.speech_start_threshold).contains(&c.speech_end_threshold)
            || !(0.0..=1.).contains(&o.speech_prob)
            || s.start() == s.end()
            || self.last.as_ref().is_some_and(|p| {
                p.end() != s.start() || p.stream_id != s.stream_id || p.epoch != s.epoch
            })
        {
            return Err(invalid("invalid or discontinuous VAD observation"));
        }
        self.last = Some(s.clone());
        let first = *self.first.get_or_insert(s.start());
        let (crossed, ms) = if self.speaking {
            (o.speech_prob < c.speech_end_threshold, c.min_silence_ms)
        } else {
            (o.speech_prob >= c.speech_start_threshold, c.min_speech_ms)
        };
        if !crossed {
            self.candidate = None;
            return Ok(None);
        }
        let at = *self.candidate.get_or_insert(s.start());
        if SampleIndex(s.end().0 - at.0).to_stream_ms() < ms {
            return Ok(None);
        }
        let event = if self.speaking {
            let post_roll_end = SampleIndex(
                c.post_roll_ms
                    .checked_mul(16)
                    .and_then(|n| at.0.checked_add(n))
                    .ok_or_else(|| invalid("post-roll overflow"))?,
            );
            DomainEvent::SpeechStopped { at, post_roll_end }
        } else {
            let pre_roll_start = first.max(SampleIndex(
                at.0.saturating_sub(c.pre_roll_ms.saturating_mul(16)),
            ));
            DomainEvent::SpeechStarted { at, pre_roll_start }
        };
        self.candidate = None;
        self.speaking = !self.speaking;
        Ok(Some(event))
    }
}
