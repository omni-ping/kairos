use super::*;
use Action::*;
use serde_json::json;
use std::collections::{BTreeMap, VecDeque};

const ESC: &str = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pack {
    LiveKit,
    SmartTurn,
    Disfluency,
    Esc50,
}
impl Pack {
    fn info(
        self,
    ) -> (
        &'static str,
        &'static str,
        &'static str,
        &'static str,
        &'static str,
    ) {
        match self {
            Self::LiveKit => (
                "lk",
                "livekit/eot-bench-data",
                "en",
                "validation",
                "cc-by-4.0",
            ),
            Self::SmartTurn => (
                "st",
                "pipecat-ai/smart-turn-data-v3.2-test",
                "default",
                "train",
                "cc-by-4.0",
            ),
            Self::Disfluency => (
                "ds",
                "amaai-lab/DisfluencySpeech",
                "default",
                "test",
                "apache-2.0",
            ),
            Self::Esc50 => (
                "esc",
                "karolpiczak/ESC-50",
                "master",
                "audio",
                "cc-by-nc-3.0",
            ),
        }
    }
}
pub struct Candidate {
    pub url: String,
    case: Case,
    trailing: Option<Action>,
}
impl Candidate {
    fn new(pack: Pack, id: &str, url: &str) -> Self {
        let (prefix, dataset, config, split, license) = pack.info();
        Self {
            url: url.into(),
            trailing: None,
            case: Case {
                id: format!("{prefix}_{id}"),
                category: String::new(),
                source: Source {
                    dataset: dataset.into(),
                    split: format!("{config}/{split}"),
                    upstream_id: id.into(),
                    license: license.into(),
                    synthetic: false,
                },
                mix_recipe: None,
                audio_file: "audio.wav".into(),
                duration_ms: 0,
                reference_transcript: String::new(),
                conversation_history: vec![],
                checkpoints: vec![],
                words: json!([]),
                metadata: json!({}),
            },
        }
    }
    /// Duration-only preview for rows without rendered audio.
    pub fn manifest(self, ms: u64) -> Result<Case> {
        self.build_manifest(ms, Ok)
    }

    fn build_manifest(
        mut self,
        ms: u64,
        speech_end: impl FnOnce(u64) -> Result<u64>,
    ) -> Result<Case> {
        let c = &mut self.case;
        c.duration_ms = ms;
        if let Some(a) = self.trailing {
            let start = if a == Ignore {
                0
            } else {
                speech_end(ms.checked_sub(1500).context("missing trailing pad")?)?
            };
            if a != Ignore {
                c.metadata["trailing_pad_ms"] = json!(1500);
            }
            c.checkpoints.push(Checkpoint::new("tail", start, ms, a));
        }
        c.validate()?;
        Ok(self.case)
    }
}
/// Scan the normalized mono PCM16 file backwards, excluding ffmpeg's 1500 ms pad.
fn last_active_speech_ms(wav: &Path, pre_pad_ms: u64) -> Result<u64> {
    const SAMPLES_PER_MS: u32 = 16;
    const FRAME: u32 = 20 * SAMPLES_PER_MS;
    // -40 dBFS is 1% of full scale. Compare mean square to avoid a square root.
    const THRESHOLD_SQUARED: f64 = 327.68 * 327.68;

    let mut reader = hound::WavReader::open(wav)?;
    let mut end = reader
        .duration()
        .checked_sub(1500 * SAMPLES_PER_MS)
        .context("missing trailing pad")?;
    while end > 0 {
        let start = end.saturating_sub(FRAME);
        reader.seek(start)?;
        let mut energy = 0.0;
        for sample in reader.samples::<i16>().take(usize::try_from(end - start)?) {
            let value = f64::from(sample?);
            energy += value * value;
        }
        if energy > THRESHOLD_SQUARED * f64::from(end - start) {
            return Ok(u64::from(end.div_ceil(SAMPLES_PER_MS)));
        }
        end = start;
    }
    Ok(pre_pad_ms)
}

fn string<'a>(row: &'a Value, key: &str) -> Result<&'a str> {
    row[key].as_str().with_context(|| format!("missing {key}"))
}
fn millis(v: &Value) -> Result<u64> {
    let t = std::time::Duration::try_from_secs_f64(v.as_f64().context("missing span time")?)?;
    Ok(u64::try_from((t.as_nanos() + 500000) / 1000000)?)
}
pub fn parse_row(pack: Pack, index: u64, r: &Value) -> Result<Option<Candidate>> {
    if pack == Pack::SmartTurn && (r["synthetic"] != false || r["language"] != "eng") {
        return Ok(None);
    }
    if r.get("synthetic").is_some_and(|v| v != false) {
        return Ok(None);
    }
    let id = if pack == Pack::Disfluency {
        index.to_string()
    } else {
        string(r, "id")?.into()
    };
    let mut item = Candidate::new(pack, &id, string(&r["audio"][0], "src")?);
    let c = &mut item.case;
    match pack {
        Pack::LiveKit => {
            c.words = r["words"].clone();
            c.conversation_history = serde_json::from_value(r["messages"].clone())?;
            c.metadata = json!({"messages":r["messages"],"silence_spans":r["silence_spans"],"cohort":r["cohort"]});
            let words = c
                .words
                .as_array()
                .context("words")?
                .iter()
                .map(|w| string(w, "word"))
                .collect::<Result<Vec<_>>>()?;
            c.reference_transcript = words.join(" ");
            let mut holds = 0;
            for (i, s) in r["silence_spans"]
                .as_array()
                .context("silence_spans")?
                .iter()
                .enumerate()
            {
                let label = string(s, "label")?;
                let action = match label {
                    "hold" => {
                        holds += 1;
                        Wait
                    }
                    "eot" => Respond,
                    _ => bail!("unknown label {label}"),
                };
                c.checkpoints.push(Checkpoint::new(
                    &format!("{label}_{i}"),
                    millis(&s["start"])?,
                    millis(&s["end"])?,
                    action,
                ));
            }
            let tokens = words
                .iter()
                .map(|s| {
                    s.trim_matches(|ch: char| !ch.is_alphanumeric())
                        .to_lowercase()
                })
                .collect::<Vec<_>>();
            c.category = if words.len() == 1 {
                "short_answer"
            } else if tokens
                .iter()
                .filter(|s| {
                    (s.len() == 1 && !matches!(s.as_str(), "i" | "a"))
                        || s.chars().any(|c| c.is_ascii_digit())
                        || matches!(
                            s.as_str(),
                            "zero"
                                | "one"
                                | "two"
                                | "three"
                                | "four"
                                | "five"
                                | "six"
                                | "seven"
                                | "eight"
                                | "nine"
                        )
                })
                .count()
                >= 2
            {
                "digits_spelling"
            } else if holds >= 2 {
                "multi_hold"
            } else if holds > 0 {
                "false_completion"
            } else {
                "general"
            }
            .into();
        }
        Pack::SmartTurn => {
            let end = r["endpoint_bool"].as_bool().context("endpoint_bool")?;
            item.trailing = Some(if end { Respond } else { Wait });
            c.category = if end { "endpoint" } else { "incomplete" }.into();
            c.metadata = json!({"midfiller":r["midfiller"],"endfiller":r["endfiller"],"dataset":r["dataset"]});
            if let Some(t) = r["spoken_text"].as_str() {
                c.reference_transcript = t.into()
            }
        }
        Pack::Disfluency => {
            c.reference_transcript = string(r, "transcript_annotated")?.into();
            c.metadata = json!({"transcript_c":string(r,"transcript_c")?,"transcript_annotated":c.reference_transcript});
            c.category = "disfluency".into();
            item.trailing = Some(Respond)
        }
        Pack::Esc50 => bail!("use parse_esc"),
    }
    Ok(Some(item))
}
pub fn parse_esc(csv: &str) -> Result<Vec<Candidate>> {
    let mut rows = csv.lines();
    ensure!(
        rows.next()
            .is_some_and(|s| s.starts_with("filename,fold,target,category,")),
        "invalid ESC header"
    );
    let mut items = vec![];
    for line in rows {
        let mut fields = line.split(',');
        let file = fields.next().context("filename")?;
        let cat = fields.nth(2).context("category")?;
        if !matches!(
            cat,
            "coughing"
                | "breathing"
                | "sneezing"
                | "laughing"
                | "keyboard_typing"
                | "clapping"
                | "door_wood_knock"
        ) {
            continue;
        }
        ensure!(valid_id(file), "invalid filename");
        let mut x = Candidate::new(Pack::Esc50, file, &format!("{ESC}/audio/{file}"));
        x.case.category = cat.into();
        x.trailing = Some(Ignore);
        items.push(x);
    }
    Ok(items)
}
pub trait Download {
    fn get(&self, url: &str) -> Result<Vec<u8>>;
}
impl Download for reqwest::blocking::Client {
    fn get(&self, url: &str) -> Result<Vec<u8>> {
        Ok(self.get(url).send()?.error_for_status()?.bytes()?.to_vec())
    }
}
fn candidates(
    client: &dyn Download,
    pack: Pack,
    limit: usize,
) -> Result<BTreeMap<String, VecDeque<Candidate>>> {
    const PAGE_SIZE: u64 = 100;
    ensure!(limit > 0, "positive limit required");
    let (_, dataset, config, split, _) = pack.info();
    let mut groups = BTreeMap::<String, VecDeque<Candidate>>::new();
    let mut offset = 0u64;
    loop {
        let (batch, done) = if pack == Pack::Esc50 {
            (
                parse_esc(std::str::from_utf8(
                    &client.get(&format!("{ESC}/meta/esc50.csv"))?,
                )?)?,
                true,
            )
        } else {
            let url = format!(
                "https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length={PAGE_SIZE}"
            );
            let page: Value = serde_json::from_slice(&client.get(&url)?)?;
            let rows = page["rows"].as_array().context("rows")?;
            let mut items = vec![];
            for (index, row) in (offset..).zip(rows) {
                if let Some(x) = parse_row(pack, index, &row["row"])? {
                    items.push(x)
                }
            }
            offset += u64::try_from(rows.len())?;
            (
                items,
                rows.is_empty()
                    || offset >= page["num_rows_total"].as_u64().context("num_rows_total")?,
            )
        };
        for x in batch {
            groups
                .entry(x.case.category.clone())
                .or_default()
                .push_back(x)
        }
        if done || groups.values().map(VecDeque::len).sum::<usize>() >= limit {
            break;
        }
    }
    Ok(groups)
}
pub fn fetch(client: &dyn Download, root: &Path, pack: Pack, limit: usize) -> Result<Vec<Fixture>> {
    let (prefix, dataset, ..) = pack.info();
    let mut groups = candidates(client, pack, limit)?;
    let mut out = vec![];
    while out.len() < limit {
        let before = out.len();
        for group in groups.values_mut() {
            let Some(x) = group.pop_front() else { continue };
            let input = tempfile::NamedTempFile::new()?;
            fs::write(input.path(), client.get(&x.url)?)?;
            let mut cmd = ffmpeg();
            cmd.arg("-i").arg(input.path());
            if matches!(x.trailing, Some(Respond | Wait)) {
                cmd.args(["-af", "aresample=16000,apad=pad_len=24000"]);
            }
            out.push(render(&root.join(prefix), cmd, |ms, wav| {
                x.build_manifest(ms, |pre_pad_ms| last_active_speech_ms(wav, pre_pad_ms))
            })?);
            if out.len() == limit {
                break;
            }
        }
        if before == out.len() {
            break;
        }
    }
    ensure!(!out.is_empty(), "no eligible rows for {dataset}");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct OfflineClip {
        endpoint: bool,
        samples: Vec<i16>,
    }

    impl Download for OfflineClip {
        fn get(&self, url: &str) -> Result<Vec<u8>> {
            if url != "clip.wav" {
                let row = json!({
                    "audio": [{"src":"clip.wav"}], "id":"clip", "language":"eng",
                    "synthetic":false, "endpoint_bool":self.endpoint,
                    "transcript_annotated":"um yes", "transcript_c":"yes"
                });
                return Ok(serde_json::to_vec(
                    &json!({"num_rows_total":1,"rows":[{"row":row}]}),
                )?);
            }
            let mut wav = std::io::Cursor::new(Vec::new());
            let mut writer = hound::WavWriter::new(
                &mut wav,
                hound::WavSpec {
                    channels: 1,
                    sample_rate: 16000,
                    bits_per_sample: 16,
                    sample_format: hound::SampleFormat::Int,
                },
            )?;
            for &sample in &self.samples {
                writer.write_sample(sample)?;
            }
            writer.finalize()?;
            Ok(wav.into_inner())
        }
    }

    #[test]
    fn speech_tails_skip_builtin_silence() -> Result<()> {
        for (pack, endpoint, action) in [
            (Pack::SmartTurn, true, Respond),
            (Pack::SmartTurn, false, Wait),
            (Pack::Disfluency, true, Respond),
        ] {
            let mut samples = vec![0; 16000];
            samples[..320].fill(1000);
            samples[1280..1600].fill(-328);
            samples[1600..1920].fill(327);
            samples[2000] = 1000; // A single peak below the frame RMS threshold.
            let root = tempfile::tempdir()?;
            let clips = fetch(&OfflineClip { endpoint, samples }, root.path(), pack, 1)?;
            let tail = &clips[0].case.checkpoints[0];
            assert_eq!(tail.expected_action, action);
            assert_eq!(tail.pause_start_ms, 100, "{pack:?} {action:?}");
            assert_eq!(tail.pause_end_ms, 2500);
            assert_eq!(
                tail.acceptable_window_ms,
                (action == Respond).then_some([100, 2500])
            );
        }
        Ok(())
    }

    #[test]
    fn silent_tail_uses_pre_pad_duration() -> Result<()> {
        let root = tempfile::tempdir()?;
        let clip = OfflineClip {
            endpoint: true,
            samples: vec![0; 1601],
        };
        let clips = fetch(&clip, root.path(), Pack::SmartTurn, 1)?;
        assert_eq!(
            clips[0].case.checkpoints[0].acceptable_window_ms,
            Some([101, 1601])
        );
        Ok(())
    }
}

#[cfg(test)]
mod pagination {
    use super::*;
    use std::cell::RefCell;

    #[test]
    fn livekit_pages_use_raw_offsets() {
        #[derive(Default)]
        struct Pages(RefCell<Vec<u64>>);
        impl Download for Pages {
            fn get(&self, url: &str) -> Result<Vec<u8>> {
                let offset = url
                    .split_once("&offset=")
                    .unwrap()
                    .1
                    .strip_suffix("&length=100")
                    .unwrap()
                    .parse::<u64>()?;
                self.0.borrow_mut().push(offset);
                assert!(offset <= 200);
                let rows = (offset..(offset+100).min(203)).map(|i|json!({"row":{
                    "id":i.to_string(),"audio":[{"src":"clip.wav"}],"messages":[],"words":[{"word":"yes"}],
                    "synthetic":i==0,"silence_spans":[{"label":"eot","start":0.1,"end":0.5}]
                }})).collect::<Vec<_>>();
                Ok(serde_json::to_vec(
                    &json!({"rows":rows,"num_rows_total":203}),
                )?)
            }
        }
        for (limit, offsets, count) in [(101, vec![0, 100], 199), (205, vec![0, 100, 200], 202)] {
            let pages = Pages::default();
            let groups = candidates(&pages, Pack::LiveKit, limit).unwrap();
            assert_eq!(*pages.0.borrow(), offsets);
            assert_eq!(groups["short_answer"].len(), count);
            assert_eq!(
                groups["short_answer"]
                    .back()
                    .unwrap()
                    .case
                    .source
                    .upstream_id,
                count.to_string()
            );
        }
    }
}
