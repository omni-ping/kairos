use async_trait::async_trait;
use std::time::{Duration, Instant};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use turn_domain::SampleIndex;
use turn_ports::{ClockPort, PortError};

#[derive(Clone)]
pub struct VirtualSampleClock(watch::Sender<SampleIndex>);
impl Default for VirtualSampleClock {
    fn default() -> Self {
        Self(watch::channel(SampleIndex(0)).0)
    }
}
impl VirtualSampleClock {
    pub fn now(&self) -> SampleIndex {
        *self.0.borrow()
    }
    pub fn advance_to(&self, at: SampleIndex) -> Result<(), PortError> {
        if self.0.send_if_modified(|t| {
            if at >= *t {
                *t = at;
                true
            } else {
                false
            }
        }) {
            Ok(())
        } else {
            Err(crate::invalid("clock cannot rewind"))
        }
    }
}
#[async_trait]
impl ClockPort for VirtualSampleClock {
    fn now_wall_ms(&self) -> u64 {
        self.now().to_stream_ms()
    }
    async fn sleep_ms(&self, ms: u64, c: &CancellationToken) {
        let mut rx = self.0.subscribe();
        let target = self.now().0.saturating_add(ms.saturating_mul(16));
        tokio::select! {_=c.cancelled()=>{},_=rx.wait_for(|t|t.0>=target)=>{}}
    }
}
pub struct RealtimeClock(Instant);
impl Default for RealtimeClock {
    fn default() -> Self {
        Self(Instant::now())
    }
}
#[async_trait]
impl ClockPort for RealtimeClock {
    fn now_wall_ms(&self) -> u64 {
        u64::try_from(self.0.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
    async fn sleep_ms(&self, ms: u64, c: &CancellationToken) {
        tokio::select! {_=c.cancelled()=>{},_=tokio::time::sleep(Duration::from_millis(ms))=>{}}
    }
}
