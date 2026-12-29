use super::*;
use serde_json::{Value, json};
pub const DEFAULT_MAX_AUDIO_TAIL_MS: u64 = 5000;
pub(crate) const RUBRIC_VERSION: &str = "v2-rubric";
pub(super) const DBFS_FLOOR: f64 = -120.0;
pub(super) const ACOUSTIC_FRAME_SAMPLES: usize = 320; // 20 ms at 16 kHz

pub(crate) fn question(schema: DecisionSchema) -> (&'static str, &'static str, [&'static str; 3]) {
    match schema {
        DecisionSchema::TurnAction => (
            "turn_action",
            "Should the assistant respond now, wait for the user to finish, or ignore non-directed speech or noise?",
            ["RESPOND", "WAIT", "IGNORE"],
        ),
        DecisionSchema::BargeInAction => (
            "barge_in_action",
            "Classify the sound during playback as an intentional interruption, a backchannel acknowledgement, or noise.",
            ["INTERRUPT", "BACKCHANNEL", "NOISE"],
        ),
    }
}

pub(crate) fn descriptions(schema: DecisionSchema) -> [&'static str; 3] {
    match schema {
        DecisionSchema::TurnAction => [
            "A complete request or answer directed at the assistant, with resolved syntax and prosody.",
            "An incomplete clause, a trailing conjunction or preposition (and, but, so, to), mid-list speech, digits or code readout in progress, hesitation filler (um, uh), or rising or holding intonation.",
            "Background noise, coughs or laughter, distant low-SNR bystander speech, unaddressed side-conversation, or a Whisper hallucination.",
        ],
        DecisionSchema::BargeInAction => [
            "The user deliberately interrupts playback to stop, correct, or redirect the assistant.",
            "A brief acknowledgment such as yes or uh-huh that lets the assistant continue speaking.",
            "Background noise, incidental sounds, or speech unrelated to the assistant's playback.",
        ],
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct AcousticTelemetry {
    pub(super) rms_dbfs: f64,
    pub(super) peak_dbfs: f64,
    pub(super) snr_db: f64,
}

fn to_dbfs(linear: f64) -> f64 {
    if !linear.is_finite() || linear <= 1e-6 {
        DBFS_FLOOR
    } else {
        (20.0 * linear.log10()).max(DBFS_FLOOR)
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn rms_linear(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mean_sq = samples
        .iter()
        .map(|&s| {
            let x = f64::from(s) / 32768.0;
            x * x
        })
        .sum::<f64>()
        / (samples.len() as f64);
    mean_sq.sqrt()
}

pub(super) fn compute_acoustics(pcm: &[i16]) -> AcousticTelemetry {
    let peak = pcm
        .iter()
        .map(|&s| (f64::from(s) / 32768.0).abs())
        .fold(0.0_f64, f64::max);
    let rms = rms_linear(pcm);

    let mut frame_db: Vec<f64> = pcm
        .as_chunks::<ACOUSTIC_FRAME_SAMPLES>()
        .0
        .iter()
        .map(|frame| to_dbfs(rms_linear(frame)))
        .collect();
    let snr_db = if frame_db.len() >= 2 {
        frame_db.sort_by(f64::total_cmp);
        let n = frame_db.len();
        let floor_idx = ((n - 1) as f64 * 0.10).floor() as usize;
        let active_idx = (((n - 1) as f64 * 0.90).ceil() as usize).min(n - 1);
        (frame_db[active_idx] - frame_db[floor_idx]).max(0.0)
    } else {
        0.0
    };

    AcousticTelemetry {
        rms_dbfs: round2(to_dbfs(rms)),
        peak_dbfs: round2(to_dbfs(peak)),
        snr_db: round2(snr_db),
    }
}

pub(crate) fn context(
    i: &DecisionInput,
    store: &dyn AudioStore,
    mode: EvidenceRequirement,
    history_turns: usize,
    max_audio_tail_ms: u64,
) -> Result<(Value, Option<Vec<i16>>), PortError> {
    let mut context = json!({
        "history": &i.history[i.history.len().saturating_sub(history_turns)..],
        "assistant_state": i.assistant_state,
        "timing": i.timing
    });
    if mode != EvidenceRequirement::AudioOnly {
        let t = i
            .evidence
            .transcript
            .as_ref()
            .ok_or_else(|| PortError::InvalidInput("missing transcript".into()))?;
        context["transcript"] = json!({"text":t.text,"diagnostics":t.diagnostics});
    }
    let pcm = if mode != EvidenceRequirement::TextOnly || i.evidence.audio_span.is_some() {
        Some(tail(i, store, max_audio_tail_ms)?)
    } else {
        None
    };
    if let Some(samples) = pcm.as_deref() {
        let acoustics = compute_acoustics(samples);
        context["acoustics"] = json!({
            "rms_dbfs": acoustics.rms_dbfs,
            "peak_dbfs": acoustics.peak_dbfs,
            "snr_db": acoustics.snr_db,
        });
    }
    Ok((context, pcm))
}
