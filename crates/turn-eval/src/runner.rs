use super::*;
use crate::{
    calibration::*,
    checkpoints::{self, CheckpointExport, MemberRecorder, Pending},
    metrics::*,
};
use async_trait::async_trait;
use std::{
    collections::{BTreeMap, HashSet},
    fmt::Write,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
use tokio_util::sync::CancellationToken;
use turn_domain::*;
use turn_ports::*;
use turn_runtime::{RunMode, SessionRunner};

#[derive(Deserialize, Debug)]
pub struct Matrix {
    pub workflows: Vec<String>,
    pub models: Vec<String>,
    pub policies: Vec<String>,
    #[serde(default)]
    pub thresholds: Vec<f64>,
}
#[derive(Serialize, Deserialize, Debug)]
pub struct Cell {
    pub workflow: String,
    pub model: String,
    pub policy: String,
}
pub struct Pipeline {
    /// Evaluated at the same virtual deadline, never submitted to the reducer.
    pub shadows: Vec<Arc<dyn WorkflowStrategy>>,
    pub workflow: Arc<dyn WorkflowStrategy>,
    pub policy: Box<dyn TurnPolicy>,
    pub vad: Box<dyn VadPort>,
}
/// How evaluation results reach the reducer during replay.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalRunMode {
    /// Zero-latency delivery: the leaderboard-compatible default.
    #[default]
    Instant,
    /// Deliver each result after the largest latency its primary predictions recorded.
    RecordedLatency,
    /// Deliver each result after a fixed number of milliseconds.
    FixedLatency(u64),
}
impl EvalRunMode {
    pub fn run_mode(self) -> RunMode {
        match self {
            Self::Instant => RunMode::Replay,
            Self::RecordedLatency => RunMode::ReplayWithRecordedLatency,
            Self::FixedLatency(latency_ms) => RunMode::ReplayWithLatency { latency_ms },
        }
    }
    /// Whether simulated inference latency is already part of stream time.
    pub fn delays_results(self) -> bool {
        self != Self::Instant
    }
}
/// Replay options. The default (instant delivery, no prepare window) reproduces
/// [`replay`] and every existing `eot_bench` metric exactly.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayConfig {
    pub run_mode: EvalRunMode,
    pub prepare_window_ms: u64,
    #[serde(default)]
    pub eager_stt_on_speech_stop: bool,
}
impl ReplayConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Log {
    pub commits: Vec<u64>,
    pub discards: Vec<u64>,
    pub transcripts: Vec<(u64, String, Option<f32>)>,
    pub predictions: Vec<(u64, TurnId, PredictionRecord)>,
    pub failures: Vec<(u64, String)>,
    /// Stream times of revocable `PrepareTurn` effects.
    #[serde(default)]
    pub prepared: Vec<u64>,
    /// Stream times of `CancelPreparedTurn` effects.
    #[serde(default)]
    pub cancelled_prepares: Vec<u64>,
}
#[derive(Default)]
struct Trace {
    log: Mutex<Log>,
    stream_ms: AtomicU64,
}
impl TraceSink for Trace {
    fn record_event(&self, t: u64, _: u64, e: &DomainEvent) {
        self.stream_ms.store(t, Ordering::Relaxed);
        let mut log = self.log.lock().expect("trace poisoned");
        match e {
            DomainEvent::TranscriptRevised { transcript: x, .. } => {
                log.transcripts
                    .push((t, x.text.clone(), x.diagnostics.no_speech_prob))
            }
            DomainEvent::DecisionEvaluated {
                token, prediction, ..
            } => log.predictions.push((t, token.turn_id, prediction.clone())),
            DomainEvent::InferenceFailed { stage, reason, .. } => {
                log.failures.push((t, format!("{stage:?}: {reason}")))
            }
            _ => (),
        }
    }
    fn record_effect(&self, t: u64, _: u64, e: &Effect) {
        let mut log = self.log.lock().expect("trace poisoned");
        match e {
            Effect::CommitTurn { transcript, .. } => {
                log.commits.push(t);
                if let Some(x) = transcript
                    && !log.transcripts.last().is_some_and(|(_, s, _)| s == x)
                {
                    log.transcripts.push((t, x.clone(), None))
                }
            }
            Effect::DiscardTurn { .. } => log.discards.push(t),
            Effect::PrepareTurn { .. } => log.prepared.push(t),
            Effect::CancelPreparedTurn { .. } => log.cancelled_prepares.push(t),
            _ => (),
        }
    }
    fn record_prediction(&self, _: u64, _: &PredictionRecord) {} // DecisionEvaluated carries the turn id.
}

struct Prefix<'a>(&'a dyn AudioStore, SampleIndex);
impl Prefix<'_> {
    fn check(&self, s: &AudioSpan) -> Result<(), PortError> {
        if s.end() > self.1 {
            return Err(PortError::InvalidInput("future audio".into()));
        }
        Ok(())
    }
}
impl AudioStore for Prefix<'_> {
    fn append(&self, _: &AudioFrame) -> Result<AudioSpan, PortError> {
        Err(PortError::InvalidInput("read only".into()))
    }
    fn read_pcm_i16(&self, s: &AudioSpan) -> Result<Vec<i16>, PortError> {
        self.check(s)?;
        self.0.read_pcm_i16(s)
    }
    fn retain(&self, s: &AudioSpan) -> Result<AudioLease, PortError> {
        self.check(s)?;
        self.0.retain(s)
    }
}
/// Checkpoint evidence collected beside the scored log.
#[derive(Default)]
struct Capture {
    members: Option<Arc<MemberRecorder>>,
    rows: Mutex<Vec<Pending>>,
}
struct Guard {
    follow_up: Option<ConversationTurn>,
    primary: Arc<dyn WorkflowStrategy>,
    shadows: Vec<Arc<dyn WorkflowStrategy>>,
    trace: Arc<Trace>,
    capture: Option<Arc<Capture>>,
}
#[async_trait]
impl WorkflowStrategy for Guard {
    fn evaluation_stt(&self) -> Option<Arc<dyn BatchSttPort>> {
        self.primary.evaluation_stt()
    }
    fn workflow_id(&self) -> &str {
        self.primary.workflow_id()
    }
    fn commit_stt(&self) -> Option<&dyn BatchSttPort> {
        self.primary.commit_stt().map(|_| self as &dyn BatchSttPort)
    }
    async fn execute_evaluation(
        &self,
        input: &DecisionInput,
        store: &dyn AudioStore,
        c: &CancellationToken,
    ) -> EvaluationOutput {
        let prefix = Prefix(store, SampleIndex::from_stream_ms(input.stream_ms));
        if input
            .evidence
            .audio_span
            .as_ref()
            .is_some_and(|s| prefix.check(s).is_err())
        {
            return EvaluationOutput {
                transcript: None,
                predictions: vec![],
                failures: vec![(InferenceStage::Decision, "future evidence".into())],
            };
        }
        let mut contextual;
        let input = if let Some(question) = &self.follow_up
            && input.stream_ms >= question.stream_ms
        {
            contextual = input.clone();
            contextual.history.push(question.clone());
            &contextual
        } else {
            input
        };
        let output = self.primary.execute_evaluation(input, &prefix, c).await;
        if let Some(capture) = &self.capture {
            let member_predictions = match &capture.members {
                Some(recorder) => recorder.drain(),
                None => output.predictions.clone(),
            };
            capture
                .rows
                .lock()
                .expect("capture poisoned")
                .push(Pending {
                    stream_ms: input.stream_ms,
                    history: input.history.clone(),
                    transcript: input
                        .evidence
                        .transcript
                        .clone()
                        .or_else(|| output.transcript.clone()),
                    audio_levels: input.evidence.audio_levels,
                    timing: input.timing.clone(),
                    member_predictions,
                });
        }
        // Wait for shadow telemetry before advancing the virtual clock. Neither
        // its transcript nor an inference failure may alter the primary policy.
        for shadow in &self.shadows {
            let result = shadow
                .execute_evaluation(input, &prefix, &c.child_token())
                .await;
            let mut log = self.trace.log.lock().expect("trace poisoned");
            for mut p in result.predictions {
                p.is_shadow = true;
                log.predictions
                    .push((input.stream_ms, input.token.turn_id, p));
            }
            for (stage, msg) in result.failures {
                log.failures.push((
                    input.stream_ms,
                    format!("shadow {} {stage:?}: {msg}", shadow.workflow_id()),
                ));
            }
        }
        output
    }
}
#[async_trait]
impl BatchSttPort for Guard {
    fn model_id(&self) -> &str {
        self.primary.commit_stt().expect("commit STT").model_id()
    }
    async fn transcribe(
        &self,
        s: &AudioSpan,
        store: &dyn AudioStore,
        o: &SttOptions,
        c: &CancellationToken,
    ) -> Result<TranscriptRevision, PortError> {
        // Commit-time STT bypasses TranscriptRevised in SessionRunner.
        let t = self.trace.stream_ms.load(Ordering::Relaxed);
        let prefix = Prefix(store, SampleIndex::from_stream_ms(t));
        prefix.check(s)?;
        let x = self
            .primary
            .commit_stt()
            .ok_or(PortError::Unavailable)?
            .transcribe(s, &prefix, o, c)
            .await?;
        self.trace
            .log
            .lock()
            .expect("trace poisoned")
            .transcripts
            .push((t, x.text.clone(), x.diagnostics.no_speech_prob));
        Ok(x)
    }
}
pub async fn replay(f: &Fixture, pipeline: Pipeline) -> Result<Log> {
    replay_with_config(f, pipeline, ReplayConfig::default()).await
}
/// Like [`replay`], with latency-aware delivery and an optional revocable prepare window.
pub async fn replay_with_config(
    f: &Fixture,
    pipeline: Pipeline,
    config: ReplayConfig,
) -> Result<Log> {
    Ok(replay_with(f, pipeline, None, config).await?.0)
}
async fn replay_with(
    f: &Fixture,
    mut pipeline: Pipeline,
    capture: Option<Arc<Capture>>,
    config: ReplayConfig,
) -> Result<(Log, Vec<Pending>)> {
    f.case.validate()?;
    let mut source = turn_adapters::WavFileSource::with_options(&f.audio, 20, 0)?;
    let mut state = SessionState::new(
        SessionId(f.case.id.clone()),
        StreamId(f.audio.to_string_lossy().into_owned()),
        StreamEpoch(0),
    )
    .with_prepare_window_ms(config.prepare_window_ms);
    state.history = f
        .case
        .conversation_history
        .iter()
        .map(|m| ConversationTurn {
            role: match m.role {
                Role::Assistant => ConversationRole::Assistant,
                Role::User => ConversationRole::User,
            },
            text: m.text.clone(),
            stream_ms: 0,
            was_truncated: false,
        })
        .collect();
    let follow_up = if let Some(t) = f.case.mix_recipe.as_ref().and_then(|r| r.follow_up_ms) {
        let mut question = state.history.pop().context("missing follow-up")?;
        ensure!(
            question.role == ConversationRole::Assistant && t < f.case.duration_ms,
            "invalid follow-up"
        );
        question.stream_ms = t;
        Some(question)
    } else {
        None
    };
    let trace = Arc::new(Trace::default());
    let mut runner = SessionRunner::new(
        state,
        pipeline.policy.as_ref(),
        Arc::new(Guard {
            follow_up,
            primary: pipeline.workflow,
            shadows: pipeline.shadows,
            trace: trace.clone(),
            capture: capture.clone(),
        }),
        trace.clone(),
        config.run_mode.run_mode(),
    );
    runner.eager_stt_on_speech_stop = config.eager_stt_on_speech_stop;
    runner
        .run(
            &mut source,
            pipeline.vad.as_mut(),
            &CancellationToken::new(),
        )
        .await?;
    let rows = match capture {
        Some(c) => std::mem::take(&mut *c.rows.lock().expect("capture poisoned")),
        None => vec![],
    };
    Ok((
        std::mem::take(&mut *trace.log.lock().expect("trace poisoned")),
        rows,
    ))
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CaseReport {
    pub passed: bool,
    pub case: Case,
    pub log: Log,
    pub outcomes: Vec<Outcome>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Report {
    pub cell: Cell,
    pub cases: Vec<CaseReport>,
    pub metrics: Scorecard,
    pub calibration: BTreeMap<String, Calibration>,
    pub sweep: Vec<Point>,
    /// Omitted for the default instant replay so existing reports are unchanged.
    #[serde(default, skip_serializing_if = "ReplayConfig::is_default")]
    pub replay: ReplayConfig,
    #[serde(default)]
    pub by_source: BTreeMap<String, SliceMetrics>,
    #[serde(default)]
    pub by_category: BTreeMap<String, SliceMetrics>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SliceMetrics {
    pub passed: usize,
    pub total: usize,
    pub pir: f64,
    pub ftr: f64,
    pub mir: f64,
}

fn slices(cases: &[CaseReport], key: fn(&Case) -> &str) -> BTreeMap<String, SliceMetrics> {
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for row in cases {
        groups.entry(key(&row.case)).or_default().push(row);
    }
    groups
        .into_iter()
        .map(|(name, rows)| {
            let metrics = score(
                &rows
                    .iter()
                    .map(|r| (&r.case, r.log.commits.as_slice()))
                    .collect::<Vec<_>>(),
            );
            (
                name.to_owned(),
                SliceMetrics {
                    passed: rows.iter().filter(|r| r.passed).count(),
                    total: rows.len(),
                    pir: metrics.premature_interruption_rate,
                    ftr: metrics.false_trigger_rate,
                    mir: metrics.missed_turn_rate,
                },
            )
        })
        .collect()
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Point {
    pub threshold: f64,
    pub metrics: Scorecard,
    pub frontier: bool,
}
fn dominates(a: &Scorecard, b: &Scorecard) -> bool {
    let latency = |m: &Scorecard| m.dead_air_latency_ms.map_or(u64::MAX, |x| x.p90);
    a.premature_interruption_rate <= b.premature_interruption_rate
        && latency(a) <= latency(b)
        && (a.premature_interruption_rate < b.premature_interruption_rate
            || latency(a) < latency(b))
}
/// First qualifying primary prediction per turn. Shadow predictions never vote.
/// This is a sweep over observed evidence, with no extrapolation after a commit.
fn threshold_commits(log: &Log, threshold: f64) -> Vec<u64> {
    let mut seen = HashSet::new();
    log.predictions
        .iter()
        .filter_map(|(t, id, p)| match &p.distribution {
            DecisionDistribution::TurnAction(d)
                if !p.is_shadow && d.respond >= threshold && seen.insert(*id) =>
            {
                Some(*t)
            }
            _ => None,
        })
        .collect()
}

/// Score the recorded policy and independently replay primary predictions at each percent.
pub fn score_reports(rows: &[CaseReport]) -> Metrics {
    score_reports_with_mode(rows, EvalRunMode::Instant)
}
/// Like [`score_reports`] for reports replayed under `mode`.
pub fn score_reports_with_mode(rows: &[CaseReport], mode: EvalRunMode) -> Metrics {
    score_rows(&rows.iter().collect::<Vec<_>>(), mode)
}
/// The decision time behind a commit: the prepare it finalized, or the commit itself.
fn trigger_time(log: &Log, commit: u64) -> u64 {
    prepare_fates(&log.prepared, &log.cancelled_prepares, &log.commits)
        .into_iter()
        .find(|(_, fate)| *fate == PrepareFate::Committed { at: commit })
        .map_or(commit, |(prepared, _)| prepared)
}
pub(crate) fn score_rows(rows: &[&CaseReport], mode: EvalRunMode) -> Metrics {
    let samples = rows
        .iter()
        .map(|r| (&r.case, r.log.commits.as_slice()))
        .collect::<Vec<_>>();
    let mut metrics = score_with_latency(&samples, |index, t| {
        let log = &rows[index].log;
        let trigger = trigger_time(log, t);
        log.predictions
            .iter()
            .rev()
            .find(|(time, _, p)| *time == trigger && !p.is_shadow)
            // Delayed delivery already placed inference latency on the stream clock.
            .map(|(_, _, p)| {
                if mode.delays_results() {
                    0
                } else {
                    p.latency_ms
                }
            })
    });
    metrics.revocable = revocable(
        &rows
            .iter()
            .map(|r| Lifecycle {
                case: &r.case,
                commits: &r.log.commits,
                prepared: &r.log.prepared,
                cancelled: &r.log.cancelled_prepares,
            })
            .collect::<Vec<_>>(),
    );
    if rows.iter().all(|row| row.log.predictions.is_empty()) {
        return metrics;
    }
    let mut best = [None, None];
    for percent in 5..=99 {
        let threshold = f64::from(percent) / 100.;
        let mut bench = Bench::default();
        for row in rows.iter() {
            let commits = threshold_commits(&row.log, threshold);
            bench.observe(&row.case, &commits, |_| None);
        }
        let point = bench.metrics();
        let candidate = (point.missed_turns, point.turn_false_cutoff_rate);
        for (slot, budget) in best.iter_mut().zip([300, 500]) {
            if bench.meets_budget(budget) && slot.is_none_or(|old| candidate < old) {
                *slot = Some(candidate);
            }
        }
    }
    [
        metrics.eot_bench.fcr_at_300ms_stream,
        metrics.eot_bench.fcr_at_500ms_stream,
    ] = best.map(|x| x.map(|(_, rate)| rate));
    metrics
}

pub fn sweep(rows: &[CaseReport], thresholds: &[f64]) -> Result<Vec<Point>> {
    let mut points = vec![];
    for &threshold in thresholds {
        ensure!((0. ..=1.).contains(&threshold), "threshold out of range");
        let commits = rows
            .iter()
            .map(|r| threshold_commits(&r.log, threshold))
            .collect::<Vec<_>>();
        let samples = rows
            .iter()
            .zip(&commits)
            .map(|(r, t)| (&r.case, t.as_slice()))
            .collect::<Vec<_>>();
        points.push(Point {
            threshold,
            metrics: score(&samples),
            frontier: false,
        })
    }
    for i in 0..points.len() {
        points[i].frontier = !points
            .iter()
            .any(|other| dominates(&other.metrics, &points[i].metrics))
    }
    Ok(points)
}
pub async fn run(
    m: &Matrix,
    fixtures: &[Fixture],
    build: impl FnMut(&Cell) -> Result<Pipeline>,
) -> Result<Vec<Report>> {
    run_with_checkpoints(m, fixtures, build, None).await
}
/// Like [`run`], also streaming every primary decision checkpoint to `export`.
/// Captured rows never enter the reports, so metrics are identical with or without it.
pub async fn run_with_checkpoints(
    m: &Matrix,
    fixtures: &[Fixture],
    build: impl FnMut(&Cell) -> Result<Pipeline>,
    export: Option<CheckpointExport<'_>>,
) -> Result<Vec<Report>> {
    run_matrix_with_config(m, fixtures, build, export, ReplayConfig::default()).await
}
/// Like [`run_with_checkpoints`], replaying every cell under `config`.
pub async fn run_matrix_with_config(
    m: &Matrix,
    fixtures: &[Fixture],
    mut build: impl FnMut(&Cell) -> Result<Pipeline>,
    mut export: Option<CheckpointExport<'_>>,
    config: ReplayConfig,
) -> Result<Vec<Report>> {
    ensure!(
        !fixtures.is_empty()
            && !m.models.is_empty()
            && !m.workflows.is_empty()
            && !m.policies.is_empty(),
        "empty matrix"
    );
    ensure!(
        m.thresholds.iter().all(|x| (0. ..=1.).contains(x)),
        "threshold out of range"
    );
    let mut reports = vec![];
    for workflow in &m.workflows {
        for model in &m.models {
            for policy in &m.policies {
                let cell = Cell {
                    workflow: workflow.clone(),
                    model: model.clone(),
                    policy: policy.clone(),
                };
                let mut cases = vec![];
                for f in fixtures {
                    let capture = export.as_ref().map(|e| {
                        Arc::new(Capture {
                            members: e.members.clone(),
                            ..Capture::default()
                        })
                    });
                    let (log, rows) = replay_with(f, build(&cell)?, capture, config).await?;
                    if let Some(export) = export.as_mut() {
                        for row in rows {
                            export
                                .sink
                                .write(&checkpoints::label(&cell, &f.case, &log, row))?;
                        }
                        export.sink.flush()?;
                    }
                    let mut outcomes = outcomes(&f.case, &log.commits);
                    for (o, p) in outcomes.iter_mut().zip(&f.case.checkpoints) {
                        if o.actual != Action::Respond
                            && log.discards.iter().any(|t| p.contains(*t))
                        {
                            o.actual = Action::Ignore
                        }
                    }
                    cases.push(CaseReport {
                        passed: outcomes.iter().all(|o| o.passed),
                        case: f.case.clone(),
                        log,
                        outcomes,
                    });
                }
                let metrics = score_reports_with_mode(&cases, config.run_mode);
                let calibration = labeled_rows(&cases)
                    .into_iter()
                    .map(|(key, v)| Ok((key, calibrate(&v)?)))
                    .collect::<Result<_>>()?;
                let sweep = if cases
                    .iter()
                    .any(|r| r.log.predictions.iter().any(|(_, _, p)| !p.is_shadow))
                {
                    sweep(&cases, &m.thresholds)?
                } else {
                    vec![]
                };
                reports.push(Report {
                    cell,
                    by_source: slices(&cases, |c| &c.source.dataset),
                    by_category: slices(&cases, |c| &c.category),
                    cases,
                    metrics,
                    calibration,
                    sweep,
                    replay: config,
                });
            }
        }
    }
    Ok(reports)
}
pub fn write_report(dir: &Path, reports: &[Report]) -> Result<String> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join("report.json"), serde_json::to_vec_pretty(reports)?)?;
    let mut table = String::new();
    for r in reports {
        writeln!(
            table,
            "{} / {} / {}   PIR   FTR   FTR/h   MIR   p50/p90/p99 ms",
            r.cell.workflow, r.cell.model, r.cell.policy
        )?;
        let mut line = |name: String, m: &Scorecard| {
            writeln!(
                table,
                "{name:16} {:.3} {:.3} {:.2} {:.3} {}",
                m.premature_interruption_rate,
                m.false_trigger_rate,
                m.false_triggers_per_hour,
                m.missed_turn_rate,
                m.dead_air_latency_ms
                    .map_or_else(|| "-".into(), |x| format!("{}/{}/{}", x.p50, x.p90, x.p99))
            )
        };
        line("overall".into(), &r.metrics)?;
        for p in &r.sweep {
            line(
                format!(
                    "{} {:.3}",
                    if p.frontier { "pareto" } else { "threshold" },
                    p.threshold
                ),
                &p.metrics,
            )?
        }
        for (k, c) in &r.calibration {
            writeln!(
                table,
                "{k} ECE {:.4} Brier {:.4} Log-loss {:.4}",
                c.ece, c.brier, c.log_loss
            )?
        }
        writeln!(
            table,
            "case_id | category | checkpoint | expected / actual | mix_recipe | transcript + no_speech_prob | deciders (R,W,I)"
        )?;
        for x in &r.cases {
            for (t, e) in &x.log.failures {
                writeln!(table, "{} {t}ms {e}", x.case.id)?
            }
            for o in x.outcomes.iter().filter(|o| !o.passed) {
                write!(
                    table,
                    "{} | {} | {} | {} / {} {:?} early {:?} | {} | {:?} |",
                    x.case.id,
                    x.case.category,
                    o.checkpoint,
                    serde_json::to_string(&o.expected)?,
                    serde_json::to_string(&o.actual)?,
                    o.commits,
                    o.early,
                    serde_json::to_string(&x.case.mix_recipe)?,
                    x.log.transcripts
                )?;
                for (t, _, p) in &x.log.predictions {
                    if let DecisionDistribution::TurnAction(d) = &p.distribution {
                        write!(
                            table,
                            " {t}ms {} {:?} ({:.3},{:.3},{:.3})",
                            p.model_id, p.modality, d.respond, d.wait, d.ignore
                        )?
                    }
                }
                writeln!(table)?;
            }
        }
    }
    Ok(table)
}
impl Matrix {
    pub fn load(path: &Path) -> Result<Self> {
        Ok(toml::from_str(&fs::read_to_string(path)?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eot_stream_metrics_and_budget_frontier() {
        let mut case: Case =
            serde_json::from_str(include_str!("../tests/data/yes/case.json")).unwrap();
        case.duration_ms = 1500;
        case.checkpoints = vec![
            Checkpoint::new("hold", 100, 200, Action::Wait),
            Checkpoint::new("end", 1000, 1500, Action::Respond),
        ];
        let prediction = |t, id, prob, latency_ms, is_shadow| {
            (
                t,
                TurnId(id),
                PredictionRecord {
                    model_id: "test".into(),
                    model_version: "1".into(),
                    question_version: "1".into(),
                    modality: EvidenceModality::AudioOnly,
                    schema: DecisionSchema::TurnAction,
                    distribution: DecisionDistribution::TurnAction(
                        TurnActionDistribution::new(prob, 1. - prob, 0.).unwrap(),
                    ),
                    latency_ms,
                    is_shadow,
                    snapshot_id: SnapshotId(id),
                },
            )
        };
        let log = Log {
            commits: vec![110, 150, 1300],
            predictions: vec![
                prediction(110, 1, 0.5, 10, false),
                prediction(1300, 2, 0.4, 42, false),
                prediction(1300, 2, 1., 999, true),
                prediction(1500, 2, 0.9, 70, false),
            ],
            ..Log::default()
        };
        let row = CaseReport {
            passed: false,
            outcomes: outcomes(&case, &log.commits),
            case,
            log,
        };
        let metrics: Metrics = score_reports(std::slice::from_ref(&row));
        let e = &metrics.eot_bench;
        assert_eq!((e.eligible_turns, e.missed_turns), (1, 0));
        assert_eq!(
            (e.turn_false_cutoff_rate, e.hold_false_cutoff_rate),
            (1., 1.)
        );
        assert_eq!(
            (e.mean_dead_air_ms, e.mean_end_to_end_ms),
            (Some(300), Some(342))
        );
        assert_eq!(e.fcr_at_300ms_stream, Some(1.));
        assert_eq!(e.fcr_at_500ms_stream, Some(0.));
        // Above 0.5 the first turn avoids interruption, but the second is lost.
        let second = CaseReport {
            passed: true,
            case: row.case.clone(),
            outcomes: outcomes(&row.case, &[1100]),
            log: Log {
                commits: vec![1100],
                predictions: vec![prediction(1100, 1, 0.4, 18, false)],
                ..Log::default()
            },
        };
        let both = score_reports(&[row, second]).eot_bench;
        assert_eq!(both.fcr_at_500ms_stream, Some(0.5));
        assert_eq!(both.mean_dead_air_ms, Some(200));
        assert_eq!(both.mean_end_to_end_ms, Some(230));

        let mut old = serde_json::to_value(metrics).unwrap();
        old.as_object_mut().unwrap().remove("eot_bench");
        assert_eq!(
            serde_json::from_value::<Metrics>(old)
                .unwrap()
                .eot_bench
                .eligible_turns,
            0
        );
    }

    #[test]
    fn only_final_response_counts_and_holds_are_independent() {
        let mut case: Case =
            serde_json::from_str(include_str!("../tests/data/yes/case.json")).unwrap();
        case.checkpoints
            .insert(0, Checkpoint::new("first", 100, 150, Action::Respond));
        let mut hold = case.clone();
        hold.checkpoints = vec![Checkpoint::new("hold", 100, 150, Action::Wait)];
        let e = score(&[
            (&case, &[100]),
            (&case, &[300]),
            (&hold, &[110, 120]),
            (&hold, &[]),
        ])
        .eot_bench;
        assert_eq!((e.eligible_turns, e.missed_turns), (2, 1));
        assert_eq!(
            (e.turn_false_cutoff_rate, e.hold_false_cutoff_rate),
            (0.5, 0.5)
        );
        assert_eq!(e.mean_dead_air_ms, Some(0));
        assert_eq!(e.fcr_at_500ms_stream, None);
    }
}
