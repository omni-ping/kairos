//! Paired statistical comparison of two evaluation reports on their common cases.
use crate::{
    metrics::{CaseTally, case_tally},
    runner::{CaseReport, Report, score_rows},
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Paired bootstrap settings. The default (seed 42, 10,000 resamples) is the reporting standard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bootstrap {
    pub seed: u64,
    pub resamples: usize,
}
impl Default for Bootstrap {
    fn default() -> Self {
        Self {
            seed: 42,
            resamples: 10_000,
        }
    }
}

/// Headline metrics of one run, re-scored on the common cases only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSummary {
    /// `workflow / model / policy`.
    pub cell: String,
    pub cases: usize,
    pub passed: usize,
    pub pass_rate: f64,
    pub turn_fcr: f64,
    pub hold_fcr: f64,
    pub mir: f64,
    pub mean_stream_ms: Option<u64>,
    pub mean_e2e_ms: Option<u64>,
    pub fcr_at_300ms: Option<f64>,
}

/// Paired outcome counts: `a` is the baseline, `b` the candidate.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Contingency {
    pub both_pass: usize,
    pub a_only: usize,
    pub b_only: usize,
    pub both_fail: usize,
}

/// Point estimate of `B - A` with a paired percentile bootstrap 95% interval.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Diff {
    pub estimate: f64,
    pub ci95: [f64; 2],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    pub common_cases: usize,
    /// Case IDs present in only one report; excluded from every statistic.
    pub baseline_only: Vec<String>,
    pub candidate_only: Vec<String>,
    pub baseline: RunSummary,
    pub candidate: RunSummary,
    pub contingency: Contingency,
    /// Exact two-sided McNemar test on the discordant pairs.
    pub mcnemar_p: f64,
    pub bootstrap: Bootstrap,
    pub pass_diff: Diff,
    pub turn_fcr_diff: Diff,
    pub mir_diff: Diff,
}

/// Compare `candidate` against `baseline` with the default bootstrap.
pub fn compare(baseline: &Report, candidate: &Report) -> Result<Comparison> {
    compare_with(baseline, candidate, Bootstrap::default())
}

fn by_id(report: &Report) -> Result<BTreeMap<&str, &CaseReport>> {
    let mut cases = BTreeMap::new();
    for row in &report.cases {
        ensure!(
            cases.insert(row.case.id.as_str(), row).is_none(),
            "duplicate case id {} in {}",
            row.case.id,
            cell(report)
        );
    }
    Ok(cases)
}

fn cell(report: &Report) -> String {
    let c = &report.cell;
    format!("{} / {} / {}", c.workflow, c.model, c.policy)
}

fn summary(report: &Report, rows: &[&CaseReport]) -> RunSummary {
    let m = score_rows(rows, report.replay.run_mode);
    let passed = rows.iter().filter(|r| r.passed).count();
    RunSummary {
        cell: cell(report),
        cases: rows.len(),
        passed,
        pass_rate: ratio(passed as u64, rows.len() as u64),
        turn_fcr: m.eot_bench.turn_false_cutoff_rate,
        hold_fcr: m.eot_bench.hold_false_cutoff_rate,
        mir: m.missed_turn_rate,
        mean_stream_ms: m.eot_bench.mean_dead_air_ms,
        mean_e2e_ms: m.eot_bench.mean_end_to_end_ms,
        fcr_at_300ms: m.eot_bench.fcr_at_300ms_stream,
    }
}

fn ratio(a: u64, b: u64) -> f64 {
    if b == 0 { 0. } else { a as f64 / b as f64 }
}

/// One common case: pass flags and tallies for the baseline and the candidate.
#[derive(Clone, Copy)]
struct Pair {
    pass: [bool; 2],
    tally: [CaseTally; 2],
}

/// `[pass rate, Turn FCR, MIR]` for each side over the selected pairs.
fn rates<'a>(pairs: impl Iterator<Item = &'a Pair>) -> [[f64; 3]; 2] {
    let mut sums = [[0u64; 5]; 2];
    let mut n = 0u64;
    for pair in pairs {
        n += 1;
        for side in 0..2 {
            let t = pair.tally[side];
            let s = &mut sums[side];
            s[0] += u64::from(pair.pass[side]);
            s[1] += u64::from(t.cut);
            s[2] += u64::from(t.eligible);
            s[3] += t.misses;
            s[4] += t.turns;
        }
    }
    sums.map(|s| [ratio(s[0], n), ratio(s[1], s[2]), ratio(s[3], s[4])])
}

pub fn compare_with(
    baseline: &Report,
    candidate: &Report,
    bootstrap: Bootstrap,
) -> Result<Comparison> {
    ensure!(
        bootstrap.resamples > 0,
        "bootstrap needs at least one resample"
    );
    let a = by_id(baseline)?;
    let b = by_id(candidate)?;
    let only = |x: &BTreeMap<&str, &CaseReport>, y: &BTreeMap<&str, &CaseReport>| {
        x.keys()
            .filter(|id| !y.contains_key(*id))
            .map(|id| (*id).to_owned())
            .collect::<Vec<_>>()
    };
    // BTreeMap order makes the pairing, and so the bootstrap, independent of file order.
    let common: Vec<(&CaseReport, &CaseReport)> = a
        .iter()
        .filter_map(|(id, ra)| b.get(id).map(|rb| (*ra, *rb)))
        .collect();
    ensure!(!common.is_empty(), "reports share no case ids");
    let pairs: Vec<Pair> = common
        .iter()
        .map(|(ra, rb)| Pair {
            pass: [ra.passed, rb.passed],
            tally: [
                case_tally(&ra.case, &ra.log.commits),
                case_tally(&rb.case, &rb.log.commits),
            ],
        })
        .collect();
    let mut contingency = Contingency::default();
    for p in &pairs {
        match p.pass {
            [true, true] => contingency.both_pass += 1,
            [true, false] => contingency.a_only += 1,
            [false, true] => contingency.b_only += 1,
            [false, false] => contingency.both_fail += 1,
        }
    }
    let diff = |r: [[f64; 3]; 2]| [0, 1, 2].map(|k| r[1][k] - r[0][k]);
    let point = diff(rates(pairs.iter()));
    let mut rng = SplitMix64(bootstrap.seed);
    let mut samples: [Vec<f64>; 3] = Default::default();
    let mut picked = Vec::with_capacity(pairs.len());
    for _ in 0..bootstrap.resamples {
        picked.clear();
        picked.extend((0..pairs.len()).map(|_| &pairs[rng.below(pairs.len())]));
        for (k, d) in diff(rates(picked.iter().copied())).into_iter().enumerate() {
            samples[k].push(d);
        }
    }
    let [pass_diff, turn_fcr_diff, mir_diff] = [0, 1, 2].map(|k| Diff {
        estimate: point[k],
        ci95: percentile_ci95(&mut samples[k]),
    });
    Ok(Comparison {
        common_cases: pairs.len(),
        baseline_only: only(&a, &b),
        candidate_only: only(&b, &a),
        baseline: summary(baseline, &common.iter().map(|p| p.0).collect::<Vec<_>>()),
        candidate: summary(candidate, &common.iter().map(|p| p.1).collect::<Vec<_>>()),
        mcnemar_p: mcnemar_exact(contingency.a_only, contingency.b_only),
        contingency,
        bootstrap,
        pass_diff,
        turn_fcr_diff,
        mir_diff,
    })
}

/// Percentile interval: the `⌊0.025·B⌋`-th and `(⌈0.975·B⌉ − 1)`-th order statistics.
fn percentile_ci95(samples: &mut [f64]) -> [f64; 2] {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    [
        samples[n * 25 / 1000],
        samples[(n * 975).div_ceil(1000) - 1],
    ]
}

/// Exact two-sided McNemar p-value: `min(1, 2·Σ_{i≤min(b,c)} C(n,i)/2ⁿ)` with `n = b + c`.
pub fn mcnemar_exact(b: usize, c: usize) -> f64 {
    let n = b + c;
    if n == 0 {
        return 1.;
    }
    let k = b.min(c);
    // Sum binomial probabilities in log space so large n cannot underflow 2⁻ⁿ.
    let mut log_pmf = -(n as f64) * std::f64::consts::LN_2;
    let mut terms = Vec::with_capacity(k + 1);
    for i in 0..=k {
        terms.push(log_pmf);
        log_pmf += ((n - i) as f64).ln() - ((i + 1) as f64).ln();
    }
    let max = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let tail = max.exp() * terms.iter().map(|t| (t - max).exp()).sum::<f64>();
    (2. * tail).min(1.)
}

/// SplitMix64: a tiny, fixed generator so bootstrap output never changes with a dependency.
struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `0..n` by multiply-shift.
    fn below(&mut self, n: usize) -> usize {
        let n = u64::try_from(n).expect("case count fits u64");
        usize::try_from((u128::from(self.next()) * u128::from(n)) >> 64).expect("index below n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcnemar_exact_matches_binomial_tails() {
        assert_eq!(mcnemar_exact(0, 0), 1.);
        assert_eq!(mcnemar_exact(1, 1), 1.);
        assert!((mcnemar_exact(0, 5) - 0.0625).abs() < 1e-12);
        assert!((mcnemar_exact(5, 0) - 0.0625).abs() < 1e-12);
        assert!((mcnemar_exact(1, 9) - 22. / 1024.).abs() < 1e-12);
        assert!((mcnemar_exact(9, 1) - 22. / 1024.).abs() < 1e-12);
        // (3, 7): 2·(1+10+45+120)/1024.
        assert!((mcnemar_exact(3, 7) - 352. / 1024.).abs() < 1e-12);
        // Large n stays finite and tiny instead of underflowing to NaN.
        let p = mcnemar_exact(0, 2000);
        assert!(p > 0. && p < 1e-300 || p == 0., "{p}");
        assert!(mcnemar_exact(1000, 1000) <= 1.);
        assert!(mcnemar_exact(1000, 1000) > 0.9);
    }

    #[test]
    fn splitmix_is_pinned_and_unbiased_in_range() {
        // Reference SplitMix64 outputs for seed 0.
        let mut rng = SplitMix64(0);
        assert_eq!(rng.next(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(rng.next(), 0x6E78_9E6A_A1B9_65F4);
        let mut rng = SplitMix64(42);
        let mut counts = [0usize; 4];
        for _ in 0..4000 {
            counts[rng.below(4)] += 1;
        }
        assert!(
            counts.iter().all(|&c| (900..1100).contains(&c)),
            "{counts:?}"
        );
    }

    #[test]
    fn percentile_convention_is_pinned() {
        let mut values: Vec<f64> = (0..10_000).rev().map(f64::from).collect();
        assert_eq!(percentile_ci95(&mut values), [250., 9749.]);
        let mut one = vec![0.5];
        assert_eq!(percentile_ci95(&mut one), [0.5, 0.5]);
    }
}
