use super::*;
use Action::*;
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Latency {
    pub p50: u64,
    pub p90: u64,
    pub p99: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Metrics {
    #[serde(default)]
    pub eot_bench: EotBenchMetrics,
    pub premature_interruption_rate: f64,
    pub false_trigger_rate: f64,
    pub false_triggers_per_hour: f64,
    pub missed_turn_rate: f64,
    pub dead_air_latency_ms: Option<Latency>,
    pub holds: u64,
    pub turns: u64,
    pub ignore_clips: u64,
    pub premature_turn_commits: u64,
    pub false_commits: u64,
    /// Present only when a revocable prepare window started at least one prepare.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revocable: Option<RevocableMetrics>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Outcome {
    pub checkpoint: String,
    pub expected: Action,
    pub actual: Action,
    pub passed: bool,
    pub dead_air_ms: Option<u64>,
    pub commits: Vec<u64>,
    pub early: Vec<u64>,
}
pub fn outcomes(c: &Case, commits: &[u64]) -> Vec<Outcome> {
    let mut previous = None;
    c.checkpoints
        .iter()
        .map(|p| {
            let [a, b] = p
                .acceptable_window_ms
                .unwrap_or([p.pause_start_ms, p.pause_end_ms]);
            let mut hits = vec![];
            let mut early = vec![];
            for &t in commits {
                // A standalone ambient clip owns even post-EOF commits emitted
                // while the runtime drains its outstanding deadlines.
                if (a..=b).contains(&t) || (p.expected_action == Ignore && c.checkpoints.len() == 1)
                {
                    hits.push(t)
                } else if p.expected_action == Respond
                    && t < a
                    && previous.is_none_or(|end| t > end)
                    && !c
                        .checkpoints
                        .iter()
                        .any(|other| other.expected_action != Respond && other.contains(t))
                {
                    early.push(t)
                }
            }
            if p.expected_action == Respond {
                previous = Some(b)
            }
            let expected = p.expected_action;
            let actual = if !hits.is_empty() || !early.is_empty() {
                Respond
            } else if expected == Ignore {
                Ignore
            } else {
                Wait
            };
            let dead_air_ms = if expected == Respond {
                hits.iter().min().map(|t| t - p.pause_start_ms)
            } else {
                None
            };
            Outcome {
                checkpoint: p.id.clone(),
                expected,
                actual,
                passed: expected == actual && early.is_empty(),
                dead_air_ms,
                commits: hits,
                early,
            }
        })
        .collect()
}
pub type Scorecard = Metrics;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EotBenchMetrics {
    pub eligible_turns: usize,
    pub turn_false_cutoff_rate: f64,
    pub hold_false_cutoff_rate: f64,
    pub missed_turns: usize,
    pub mean_dead_air_ms: Option<u64>,
    pub mean_end_to_end_ms: Option<u64>,
    pub fcr_at_300ms_stream: Option<f64>,
    pub fcr_at_500ms_stream: Option<f64>,
}

#[derive(Default)]
pub(crate) struct Bench {
    eligible: usize,
    cut: usize,
    holds: usize,
    interrupted: usize,
    hits: usize,
    air: u128,
    latency: Option<u128>,
}

impl Bench {
    pub fn observe(
        &mut self,
        case: &Case,
        commits: &[u64],
        latency: impl FnOnce(u64) -> Option<u64>,
    ) {
        for hold in case
            .checkpoints
            .iter()
            .filter(|p| p.expected_action == Wait)
        {
            self.holds += 1;
            self.interrupted += usize::from(commits.iter().any(|&t| hold.contains(t)));
        }
        let Some(end) = case
            .checkpoints
            .iter()
            .filter(|p| p.expected_action == Respond)
            .max_by_key(|p| p.pause_start_ms)
        else {
            return;
        };
        self.eligible += 1;
        self.cut += usize::from(commits.iter().any(|&t| t < end.pause_start_ms));
        let [a, b] = end
            .acceptable_window_ms
            .unwrap_or([end.pause_start_ms, end.pause_end_ms]);
        if let Some(&t) = commits.iter().filter(|t| (a..=b).contains(t)).min() {
            self.air += u128::from(t - end.pause_start_ms);
            // A commit without a recorded trigger has unknown inference time.
            let prior = if self.hits == 0 {
                Some(0)
            } else {
                self.latency
            };
            self.latency = prior.zip(latency(t)).map(|(sum, ms)| sum + u128::from(ms));
            self.hits += 1;
        }
    }

    pub fn meets_budget(&self, ms: u64) -> bool {
        self.hits > 0 && self.air <= u128::from(ms) * self.hits as u128
    }

    pub fn metrics(&self) -> EotBenchMetrics {
        let mean = |total: u128| {
            total
                .checked_div(self.hits as u128)
                .and_then(|v| u64::try_from(v).ok())
        };
        EotBenchMetrics {
            eligible_turns: self.eligible,
            missed_turns: self.eligible - self.hits,
            turn_false_cutoff_rate: self.cut as f64 / self.eligible.max(1) as f64,
            hold_false_cutoff_rate: self.interrupted as f64 / self.holds.max(1) as f64,
            mean_dead_air_ms: mean(self.air),
            mean_end_to_end_ms: self.latency.and_then(|ms| mean(self.air + ms)),
            ..Default::default()
        }
    }
}

pub fn score(rows: &[(&Case, &[u64])]) -> Scorecard {
    score_with_latency(rows, |_, _| None)
}

pub(crate) fn score_with_latency(
    rows: &[(&Case, &[u64])],
    trigger: impl Fn(usize, u64) -> Option<u64>,
) -> Metrics {
    let (
        mut holds,
        mut interrupted,
        mut turns,
        mut misses,
        mut ambient,
        mut clips,
        mut false_commits,
        mut early,
    ) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut bench = Bench::default();
    let mut latency = vec![];
    for (index, &(c, commits)) in rows.iter().enumerate() {
        bench.observe(c, commits, |t| trigger(index, t));
        for (p, o) in c.checkpoints.iter().zip(outcomes(c, commits)) {
            match o.expected {
                Wait => {
                    holds += 1;
                    interrupted += u64::from(!o.passed)
                }
                Respond => {
                    turns += 1;
                    early += u64::try_from(o.early.len()).expect("commit count fits u64");
                    if let Some(ms) = o.dead_air_ms {
                        latency.push(ms)
                    } else {
                        misses += 1
                    }
                }
                Ignore => {
                    clips += 1;
                    ambient += p.pause_end_ms - p.pause_start_ms;
                    false_commits += u64::try_from(o.commits.len()).expect("commit count fits u64")
                }
            }
        }
    }
    latency.sort_unstable();
    let q = |n: usize| latency[(n * latency.len()).div_ceil(100) - 1];
    let ratio = |a: u64, b: u64| if b == 0 { 0. } else { a as f64 / b as f64 };
    Scorecard {
        eot_bench: bench.metrics(),
        holds,
        turns,
        ignore_clips: clips,
        false_commits,
        premature_turn_commits: early,
        premature_interruption_rate: ratio(interrupted + early, holds + early),
        false_trigger_rate: ratio(false_commits, clips),
        false_triggers_per_hour: ratio(false_commits, ambient) * 3600000.,
        missed_turn_rate: ratio(misses, turns),
        dead_air_latency_ms: (!latency.is_empty()).then(|| Latency {
            p50: q(50),
            p90: q(90),
            p99: q(99),
        }),
        revocable: None,
    }
}

/// Revocable `Prepare` → `Commit` / `Cancel` telemetry, reported beside `eot_bench`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RevocableMetrics {
    pub prepares_started: u64,
    pub prepares_cancelled: u64,
    pub prepares_committed: u64,
    pub cancel_rate: f64,
    /// Mean time from the EOT `pause_start_ms` to the earliest in-window `PrepareTurn`.
    pub mean_prepare_dead_air_ms: Option<u64>,
    /// Mean time from the EOT `pause_start_ms` to the earliest in-window `CommitTurn`.
    pub mean_audible_dead_air_ms: Option<u64>,
}

/// How one `PrepareTurn` resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrepareFate {
    Committed {
        at: u64,
    },
    Cancelled {
        at: u64,
    },
    /// Neither a commit nor a cancellation followed before the next prepare or EOF.
    Unresolved,
}

/// Pair each prepare with the first commit or cancellation at or after it and before
/// the next prepare. The reducer resolves a prepared turn exactly once, so the first
/// such event is its fate. On an exact tie the commit wins.
pub fn prepare_fates(
    prepared: &[u64],
    cancelled: &[u64],
    commits: &[u64],
) -> Vec<(u64, PrepareFate)> {
    let mut starts = prepared.to_vec();
    starts.sort_unstable();
    let first = |events: &[u64], from: u64, until: Option<u64>| {
        events
            .iter()
            .copied()
            .filter(|&t| t >= from && until.is_none_or(|end| t < end))
            .min()
    };
    starts
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let next = starts.get(i + 1).copied();
            let fate = match (first(commits, p, next), first(cancelled, p, next)) {
                (Some(c), Some(x)) if x < c => PrepareFate::Cancelled { at: x },
                (Some(c), _) => PrepareFate::Committed { at: c },
                (None, Some(x)) => PrepareFate::Cancelled { at: x },
                (None, None) => PrepareFate::Unresolved,
            };
            (p, fate)
        })
        .collect()
}

/// One replayed case as seen by revocable accounting.
pub struct Lifecycle<'a> {
    pub case: &'a Case,
    pub commits: &'a [u64],
    pub prepared: &'a [u64],
    pub cancelled: &'a [u64],
}

/// Only reported when at least one prepare started, so default reports are unchanged.
pub fn revocable(rows: &[Lifecycle<'_>]) -> Option<RevocableMetrics> {
    let (mut started, mut cancelled, mut committed) = (0u64, 0u64, 0u64);
    let (mut prepare_air, mut prepare_hits) = (0u128, 0u128);
    let (mut audible_air, mut audible_hits) = (0u128, 0u128);
    for row in rows {
        for (_, fate) in prepare_fates(row.prepared, row.cancelled, row.commits) {
            started += 1;
            match fate {
                PrepareFate::Committed { .. } => committed += 1,
                PrepareFate::Cancelled { .. } => cancelled += 1,
                PrepareFate::Unresolved => (),
            }
        }
        let Some(end) = row
            .case
            .checkpoints
            .iter()
            .filter(|p| p.expected_action == Respond)
            .max_by_key(|p| p.pause_start_ms)
        else {
            continue;
        };
        let [a, b] = end
            .acceptable_window_ms
            .unwrap_or([end.pause_start_ms, end.pause_end_ms]);
        let earliest =
            |events: &[u64]| events.iter().copied().filter(|t| (a..=b).contains(t)).min();
        if let Some(t) = earliest(row.prepared) {
            prepare_air += u128::from(t - end.pause_start_ms);
            prepare_hits += 1;
        }
        if let Some(t) = earliest(row.commits) {
            audible_air += u128::from(t - end.pause_start_ms);
            audible_hits += 1;
        }
    }
    if started == 0 {
        return None;
    }
    let mean = |total: u128, n: u128| total.checked_div(n).and_then(|v| u64::try_from(v).ok());
    Some(RevocableMetrics {
        prepares_started: started,
        prepares_cancelled: cancelled,
        prepares_committed: committed,
        cancel_rate: cancelled as f64 / started as f64,
        mean_prepare_dead_air_ms: mean(prepare_air, prepare_hits),
        mean_audible_dead_air_ms: mean(audible_air, audible_hits),
    })
}

/// Per-case numerators and denominators shared by the headline scorecard and
/// paired resampling in [`crate::compare`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CaseTally {
    /// The case has a final `Respond` checkpoint (eot-bench eligible).
    pub eligible: bool,
    /// A commit landed before the final `Respond` pause started.
    pub cut: bool,
    /// `Respond` checkpoints.
    pub turns: u64,
    /// `Respond` checkpoints without an in-window commit.
    pub misses: u64,
}

/// Count `case` exactly as [`score`] does for Turn FCR and MIR.
pub fn case_tally(case: &Case, commits: &[u64]) -> CaseTally {
    let end = case
        .checkpoints
        .iter()
        .filter(|p| p.expected_action == Respond)
        .max_by_key(|p| p.pause_start_ms);
    let mut tally = CaseTally {
        eligible: end.is_some(),
        cut: end.is_some_and(|end| commits.iter().any(|&t| t < end.pause_start_ms)),
        ..CaseTally::default()
    };
    for o in outcomes(case, commits) {
        if o.expected == Respond {
            tally.turns += 1;
            tally.misses += u64::from(o.dead_air_ms.is_none());
        }
    }
    tally
}
