use super::*;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
pub(crate) struct TempDir(pub PathBuf);
impl TempDir {
    #[cfg(any(
        test,
        feature = "whisper-cli",
        feature = "mlx-whisper",
        feature = "sdd"
    ))]
    pub fn new() -> Result<Self, PortError> {
        Self::under(&std::env::temp_dir())
    }
    pub fn under(parent: &Path) -> Result<Self, PortError> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        loop {
            let p = parent.join(format!(
                ".turn-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match builder.create(&p) {
                Ok(()) => return Ok(Self(p)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(backend(e)),
            }
        }
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(e) = fs::remove_dir_all(&self.0) {
            eprintln!("temporary directory cleanup failed: {e}")
        }
    }
}

#[cfg(any(feature = "whisper-cli", feature = "mlx-whisper", feature = "sdd"))]
pub(crate) fn write_audio(dir: &TempDir, pcm: &[i16]) -> Result<(), PortError> {
    let mut w = hound::WavWriter::create(
        dir.0.join("audio.wav"),
        hound::WavSpec {
            channels: 1,
            sample_rate: CANONICAL_SAMPLE_RATE_HZ,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )
    .map_err(backend)?;
    for &s in pcm {
        w.write_sample(s).map_err(backend)?
    }
    w.finalize().map_err(backend)
}
#[cfg(any(feature = "whisper-cli", feature = "mlx-whisper", feature = "sdd"))]
pub(crate) async fn run(
    cmd: &mut tokio::process::Command,
    cancel: &CancellationToken,
) -> Result<std::process::Output, PortError> {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(PortError::Cancelled),
        output = cmd.kill_on_drop(true).output() => output.map_err(backend),
    }
}
