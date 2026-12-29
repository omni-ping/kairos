use super::*;
use OverlayRole::*;
use std::collections::BTreeMap;
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum OverlayRole {
    BackgroundNoise,
    CompetingChat,
    MidPauseDistractor,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OverlayTrack {
    pub source_case_id: String,
    pub role: OverlayRole,
    pub snr_db: f32,
    pub start_offset_ms: u64,
    pub loop_to_primary: bool,
    pub bandpass_hz: Option<(u32, u32)>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StitchedSegment {
    pub source_case_id: String,
    pub gap_after_ms: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MixRecipe {
    pub output_id: String,
    pub category: String,
    pub primary_case_id: Option<String>,
    #[serde(default)]
    pub overlays: Vec<OverlayTrack>,
    pub stitched_sequence: Option<Vec<StitchedSegment>>,
    pub target_lufs: Option<f32>,
    /// Explicit length for an ambient-only bus.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambient_duration_ms: Option<u64>,
    /// Activate the final assistant history entry at the last segment boundary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow_up_ms: Option<u64>,
}
pub struct Plan {
    pub graph: String,
    inputs: Vec<PathBuf>,
    case: Case,
}
fn lookup<'a>(clips: &'a [Fixture], id: &str) -> Result<&'a Fixture> {
    let mut matches = clips.iter().filter(|f| f.case.id == id);
    let f = matches.next().with_context(|| format!("missing {id}"))?;
    ensure!(matches.next().is_none(), "ambiguous {id}");
    f.case.validate()?;
    Ok(f)
}
// Measure after filtering and trimming, before delay. Use floating-point PCM to
// avoid quantizing quiet tracks during gain estimation.
fn levels(path: &Path, filter: &str) -> Result<(f64, f64)> {
    let raw = ffmpeg()
        .arg("-i")
        .arg(path)
        .args(["-af", filter, "-f", "f32le", "pipe:1"])
        .output()?;
    ensure!(
        raw.status.success(),
        "level analysis: {}",
        String::from_utf8_lossy(&raw.stderr)
    );
    let mut sum = 0.;
    let mut peak = 0f64;
    for &b in raw.stdout.as_chunks::<4>().0 {
        let v = f64::from(f32::from_le_bytes(b));
        sum += v * v;
        peak = peak.max(v.abs());
    }
    ensure!(sum > 0., "silent mix ingredient {}", path.display());
    Ok((
        (sum / f64::from(u32::try_from(raw.stdout.len() / 4)?)).sqrt(),
        peak,
    ))
}
fn length_filter(ms: u64) -> String {
    format!("apad=whole_len={},atrim=end_sample={}", ms * 16, ms * 16)
}
pub fn plan(clips: &[Fixture], r: &MixRecipe) -> Result<Plan> {
    ensure!(
        valid_id(&r.output_id) && !clips.iter().any(|f| f.case.id == r.output_id),
        "invalid or reused output id"
    );
    ensure!(
        r.ambient_duration_ms.is_none()
            || (r.primary_case_id.is_none() && r.stitched_sequence.is_none()),
        "duration requires ambient mix"
    );
    ensure!(
        r.follow_up_ms.is_none() || r.stitched_sequence.is_some(),
        "follow-up requires stitch"
    );
    let mut inputs = vec![];
    let mut filters = vec![];
    let mut layers = vec![];
    let mut reference = None;
    let mut peak_sum = 0.;
    let mut c = Case {
        id: r.output_id.clone(),
        category: r.category.clone(),
        source: Source {
            dataset: "mix".into(),
            split: "derived".into(),
            upstream_id: r.output_id.clone(),
            license: "see ingredients".into(),
            synthetic: false,
        },
        mix_recipe: Some(r.clone()),
        audio_file: "audio.wav".into(),
        duration_ms: 0,
        reference_transcript: String::new(),
        conversation_history: vec![],
        checkpoints: vec![],
        words: serde_json::json!([]),
        metadata: Value::Null,
    };
    let mut sources = BTreeMap::new();
    if let Some(seq) = &r.stitched_sequence {
        ensure!(
            !seq.is_empty() && r.primary_case_id.is_none() && r.overlays.is_empty(),
            "stitch expects only segments"
        );
        for (i, seg) in seq.iter().enumerate() {
            let f = lookup(clips, &seg.source_case_id)?;
            let base = c.duration_ms;
            let len = f
                .case
                .duration_ms
                .checked_add(seg.gap_after_ms)
                .context("gap overflow")?;
            c.duration_ms = base
                .checked_add(len)
                .filter(|v| *v <= u64::from(u32::MAX) / 16)
                .context("stream too long")?;
            for mut p in f.case.checkpoints.clone() {
                p.id = format!("{i}_{}", p.id);
                p.pause_start_ms += base;
                p.pause_end_ms += base;
                if let Some(w) = &mut p.acceptable_window_ms {
                    for t in w {
                        *t += base
                    }
                }
                c.checkpoints.push(p)
            }
            if i == 0 {
                c.conversation_history = f.case.conversation_history.clone()
            }
            if let Some(t) = r.follow_up_ms
                && i + 1 == seq.len()
            {
                ensure!(i > 0 && t == base, "invalid follow-up boundary");
                let question = f
                    .case
                    .conversation_history
                    .last()
                    .filter(|m| {
                        matches!(m.role, Role::Assistant) && m.text.trim_end().ends_with('?')
                    })
                    .cloned()
                    .unwrap_or_else(|| Message {
                        role: Role::Assistant,
                        text: "Would you like me to proceed?".into(),
                    });
                c.conversation_history.push(question);
            }
            if !c.reference_transcript.is_empty() {
                c.reference_transcript.push(' ')
            }
            c.reference_transcript
                .push_str(&f.case.reference_transcript);
            inputs.push(f.audio.clone());
            sources.insert(&f.case.id, &f.case.source);
            filters.push(format!("[{i}:a]{}[s{i}]", length_filter(len)));
            layers.push(format!("[s{i}]"));
        }
        filters.push(format!(
            "{}concat=n={}:v=0:a=1[bus]",
            layers.join(""),
            seq.len()
        ));
    } else {
        ensure!(!r.overlays.is_empty(), "empty mix");
        if let Some(id) = &r.primary_case_id {
            let f = lookup(clips, id)?;
            c.duration_ms = f.case.duration_ms;
            c.checkpoints = f.case.checkpoints.clone();
            c.reference_transcript = f.case.reference_transcript.clone();
            c.conversation_history = f.case.conversation_history.clone();
            c.words = f.case.words.clone();
            inputs.push(f.audio.clone());
            sources.insert(id, &f.case.source);
            let (rms, peak) = levels(&f.audio, "anull")?;
            reference = Some(rms);
            peak_sum = peak;
            filters.push(format!("[0:a]{}[primary]", length_filter(c.duration_ms)));
            layers.push("[primary]".into());
        } else {
            for o in &r.overlays {
                let len = lookup(clips, &o.source_case_id)?.case.duration_ms;
                c.duration_ms = c.duration_ms.max(
                    o.start_offset_ms
                        .checked_add(len)
                        .context("offset overflow")?,
                );
            }
            if let Some(ms) = r.ambient_duration_ms {
                c.duration_ms = ms;
            }
            c.checkpoints
                .push(Checkpoint::new("ambient", 0, c.duration_ms, Action::Ignore));
        }
        ensure!(c.duration_ms <= u64::from(u32::MAX) / 16, "mix too long");
        for o in &r.overlays {
            let f = lookup(clips, &o.source_case_id)?;
            let i = inputs.len();
            inputs.push(f.audio.clone());
            sources.insert(&f.case.id, &f.case.source);
            let start = o.start_offset_ms;
            let end = if o.role == MidPauseDistractor {
                c.checkpoints
                    .iter()
                    .find(|p| p.expected_action == Action::Wait && p.contains(start))
                    .context("burst outside hold")?
                    .pause_end_ms
            } else {
                c.duration_ms
            };
            ensure!(start < end && o.snr_db.is_finite(), "invalid overlay");
            let mut chain = String::from("aformat=sample_fmts=fltp");
            if o.loop_to_primary {
                chain.push_str(&format!(
                    ",aloop=loop=-1:size={}",
                    hound::WavReader::open(&f.audio)?.duration()
                ))
            }
            chain.push_str(&format!(",atrim=end_sample={}", (end - start) * 16));
            if let Some((low, high)) = o.bandpass_hz {
                ensure!(low > 0 && low < high && high < 8000, "invalid bandpass");
                chain.push_str(&format!(",highpass=f={low},lowpass=f={high}"));
            }
            let (rms, peak) = levels(&f.audio, &chain)?;
            // Negative chat presets specify relative attenuation. Positive SNR
            // specifies the primary-to-background ratio.
            let db = if o.role == CompetingChat {
                -o.snr_db.abs()
            } else {
                -o.snr_db
            };
            let gain = *reference.get_or_insert(rms) / rms * 10f64.powf(f64::from(db) / 20.);
            ensure!(gain.is_finite() && gain > 0., "invalid gain");
            peak_sum += peak * gain;
            filters.push(format!(
                "[{i}:a]{chain},volume={gain},adelay={start}:all=1[o{i}]"
            ));
            layers.push(format!("[o{i}]"));
        }
        let scale = (0.98 / peak_sum).min(1.);
        filters.push(format!(
            "{}amix=inputs={}:normalize=0:duration=longest,volume={scale},{}[bus]",
            layers.join(""),
            layers.len(),
            length_filter(c.duration_ms)
        ));
    }
    if let Some(lufs) = r.target_lufs {
        ensure!((-70. ..=-5.).contains(&lufs), "invalid target LUFS");
        filters.push(format!(
            "[bus]loudnorm=I={lufs},aresample=16000,{}[out]",
            length_filter(c.duration_ms)
        ))
    } else {
        filters.push("[bus]anull[out]".into())
    }
    c.metadata = serde_json::json!({"sources":sources});
    c.validate()?;
    Ok(Plan {
        graph: filters.join(";"),
        inputs,
        case: c,
    })
}
pub fn mix(root: &Path, clips: &[Fixture], recipe: &MixRecipe) -> Result<Fixture> {
    let p = plan(clips, recipe)?;
    let mut cmd = ffmpeg();
    for file in p.inputs {
        cmd.arg("-i").arg(file);
    }
    cmd.arg("-filter_complex")
        .arg(p.graph)
        .args(["-map", "[out]"]);
    render(root, cmd, |ms, _| {
        ensure!(ms == p.case.duration_ms, "rendered duration mismatch");
        Ok(p.case)
    })
}
pub fn standard(clips: &[Fixture]) -> Result<Vec<MixRecipe>> {
    recipes(clips, false)
}

pub fn extended(clips: &[Fixture]) -> Result<Vec<MixRecipe>> {
    recipes(clips, true)
}

fn recipes(clips: &[Fixture], include_stress: bool) -> Result<Vec<MixRecipe>> {
    let find = |categories: &[&str]| {
        clips
            .iter()
            .find(|f| categories.contains(&f.case.category.as_str()))
            .map(|f| f.case.id.clone())
            .with_context(|| format!("missing {categories:?}"))
    };
    let p = clips
        .iter()
        .find(|f| {
            f.case.source.dataset == "livekit/eot-bench-data"
                && f.case
                    .checkpoints
                    .iter()
                    .filter(|p| p.expected_action == Action::Wait)
                    .count()
                    >= 2
        })
        .context("missing multi-hold LiveKit")?;
    let hold = p
        .case
        .checkpoints
        .iter()
        .filter(|p| p.expected_action == Action::Wait)
        .max_by_key(|p| p.pause_end_ms - p.pause_start_ms)
        .context("missing hold")?;
    let chat = find(&["disfluency"])?;
    let cough = find(&["coughing", "door_wood_knock"])?;
    let keys = find(&["keyboard_typing"])?;
    let track = |id: &str, role, snr_db| OverlayTrack {
        source_case_id: id.into(),
        role,
        snr_db,
        start_offset_ms: if role == MidPauseDistractor {
            hold.pause_start_ms + (hold.pause_end_ms - hold.pause_start_ms) / 4
        } else {
            0
        },
        loop_to_primary: role == BackgroundNoise,
        bandpass_hz: (role == CompetingChat).then_some((300, 3400)),
    };
    let recipe = |cat: &str, suffix: &str, overlays| MixRecipe {
        output_id: format!("{cat}{suffix}"),
        category: cat.into(),
        primary_case_id: Some(p.case.id.clone()),
        overlays,
        stitched_sequence: None,
        target_lufs: None,
        ambient_duration_ms: None,
        follow_up_ms: None,
    };
    let mut recipes = vec![
        recipe(
            "noise_during_hold",
            "_10",
            vec![track(&keys, BackgroundNoise, 10.)],
        ),
        recipe(
            "noise_during_hold",
            "_5",
            vec![track(&find(&["clapping"])?, BackgroundNoise, 5.)],
        ),
        recipe(
            "mid_pause_cough",
            "",
            vec![track(&cough, MidPauseDistractor, 5.)],
        ),
        recipe(
            "competing_chat_overlay",
            "_12",
            vec![track(&chat, CompetingChat, -12.)],
        ),
        recipe(
            "competing_chat_overlay",
            "_6",
            vec![track(&chat, CompetingChat, -6.)],
        ),
    ];
    recipes.push(MixRecipe {
        primary_case_id: None,
        ..recipe(
            "bystander_chat_only",
            "",
            vec![
                track(&keys, BackgroundNoise, 0.),
                track(&chat, CompetingChat, -12.),
            ],
        )
    });
    recipes.push(MixRecipe {
        primary_case_id: None,
        stitched_sequence: Some(
            [p.case.id.clone(), cough, find(&["short_answer"])?]
                .into_iter()
                .map(|source_case_id| StitchedSegment {
                    source_case_id,
                    gap_after_ms: 500,
                })
                .collect(),
        ),
        ..recipe("stitched_multi_turn", "", vec![])
    });
    if include_stress {
        let ambient = |category: &str| -> Result<&str> {
            let f = clips
                .iter()
                .find(|f| {
                    f.case.source.dataset == "karolpiczak/ESC-50"
                        && f.case.category == category
                        && !f.case.source.synthetic
                })
                .with_context(|| format!("missing ESC-50 {category}"))?;
            Ok(&f.case.id)
        };
        let complete = clips
            .iter()
            .filter(|f| {
                !f.case.source.synthetic
                    && !matches!(f.case.category.as_str(), "short_answer" | "disfluency")
                    && f.case
                        .checkpoints
                        .last()
                        .is_some_and(|p| p.expected_action == Action::Respond)
            })
            .min_by_key(|f| f.case.category != "endpoint")
            .context("missing complete request")?;
        let answer = find(&["short_answer"])?;
        ensure!(
            lookup(clips, &answer)?
                .case
                .checkpoints
                .last()
                .is_some_and(|p| p.expected_action == Action::Respond),
            "short answer must be complete"
        );
        let room = ambient("keyboard_typing")?;
        recipes.push(recipe(
            "bystander_interrupt_during_hold",
            "",
            vec![track(&chat, MidPauseDistractor, 6.)],
        ));
        recipes.push(MixRecipe {
            primary_case_id: Some(complete.case.id.clone()),
            ..recipe(
                "low_snr_noisy_complete",
                "",
                vec![track(room, BackgroundNoise, 2.)],
            )
        });
        recipes.push(MixRecipe {
            primary_case_id: None,
            stitched_sequence: Some(
                [complete.case.id.clone(), answer]
                    .into_iter()
                    .map(|source_case_id| StitchedSegment {
                        source_case_id,
                        gap_after_ms: 500,
                    })
                    .collect(),
            ),
            follow_up_ms: Some(
                complete
                    .case
                    .duration_ms
                    .checked_add(500)
                    .context("gap overflow")?,
            ),
            ..recipe("multi_turn_with_context", "", vec![])
        });
        recipes.push(MixRecipe {
            primary_case_id: None,
            ambient_duration_ms: Some(6000),
            ..recipe(
                "whisper_hallucination_silence",
                "",
                vec![
                    track(ambient("breathing")?, BackgroundNoise, 0.),
                    OverlayTrack {
                        start_offset_ms: 1000,
                        loop_to_primary: false,
                        ..track(ambient("coughing")?, BackgroundNoise, 3.)
                    },
                    track(room, BackgroundNoise, 12.),
                ],
            )
        });
        for f in [p, lookup(clips, &chat)?, complete] {
            f.case.validate()?;
        }
    }
    Ok(recipes)
}
