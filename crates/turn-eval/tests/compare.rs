//! Paired comparison: exact McNemar, deterministic paired bootstrap, common-case scoring.
use std::path::Path;
use turn_eval::{Action::*, compare::*, metrics::outcomes, runner::*, *};

fn case(id: &str) -> Case {
    let mut c = Fixture::load(Path::new("tests/data/yes")).unwrap().case;
    c.id = id.into();
    c.duration_ms = 3000;
    c.checkpoints = vec![
        Checkpoint::new("hold", 200, 400, Wait),
        Checkpoint::new("eot", 600, 3000, Respond),
    ];
    c
}

/// `pass` commits in the EOT window; failures alternate a hold cut-off and a miss.
fn row(id: &str, pass: bool, index: usize) -> CaseReport {
    let case = case(id);
    let commits = match (pass, index % 2) {
        (true, _) => vec![800],
        (false, 0) => vec![300, 800],
        (false, _) => vec![],
    };
    let outcomes = outcomes(&case, &commits);
    CaseReport {
        passed: outcomes.iter().all(|o| o.passed),
        case,
        log: Log {
            commits,
            ..Log::default()
        },
        outcomes,
    }
}

fn report(model: &str, rows: Vec<CaseReport>) -> Report {
    Report {
        cell: Cell {
            workflow: "w".into(),
            model: model.into(),
            policy: "p".into(),
        },
        metrics: score_reports(&rows),
        cases: rows,
        calibration: Default::default(),
        sweep: vec![],
        replay: ReplayConfig::default(),
        by_source: Default::default(),
        by_category: Default::default(),
    }
}

/// 20 paired cases: 6 both pass, 1 baseline-only, 9 candidate-only, 4 both fail.
fn pair() -> (Report, Report) {
    let plan: Vec<(bool, bool)> = [(true, true); 6]
        .into_iter()
        .chain([(true, false)])
        .chain([(false, true); 9])
        .chain([(false, false); 4])
        .collect();
    let rows = |side: usize| {
        plan.iter()
            .enumerate()
            .map(|(i, &(a, b))| row(&format!("c{i:02}"), if side == 0 { a } else { b }, i))
            .collect::<Vec<_>>()
    };
    (report("a", rows(0)), report("b", rows(1)))
}

#[test]
fn contingency_mcnemar_and_point_estimates() {
    let (a, b) = pair();
    let c = compare(&a, &b).unwrap();
    assert_eq!(c.common_cases, 20);
    assert_eq!(
        c.contingency,
        Contingency {
            both_pass: 6,
            a_only: 1,
            b_only: 9,
            both_fail: 4
        }
    );
    assert!((c.mcnemar_p - 22. / 1024.).abs() < 1e-12, "{}", c.mcnemar_p);
    assert_eq!(
        c.bootstrap,
        Bootstrap {
            seed: 42,
            resamples: 10_000
        }
    );
    assert_eq!((c.baseline.passed, c.candidate.passed), (7, 15));
    assert!((c.pass_diff.estimate - 0.4).abs() < 1e-12);
    // Headlines match the full scorecards when every case is common.
    for (summary, report) in [(&c.baseline, &a), (&c.candidate, &b)] {
        let m = &report.metrics;
        assert_eq!(summary.turn_fcr, m.eot_bench.turn_false_cutoff_rate);
        assert_eq!(summary.hold_fcr, m.eot_bench.hold_false_cutoff_rate);
        assert_eq!(summary.mir, m.missed_turn_rate);
        assert_eq!(summary.mean_stream_ms, m.eot_bench.mean_dead_air_ms);
        assert_eq!(summary.cell, format!("w / {} / p", report.cell.model));
    }
    // Per-case tallies reproduce the headline differences exactly.
    assert_eq!(
        c.turn_fcr_diff.estimate,
        c.candidate.turn_fcr - c.baseline.turn_fcr
    );
    assert_eq!(c.mir_diff.estimate, c.candidate.mir - c.baseline.mir);
    for d in [c.pass_diff, c.turn_fcr_diff, c.mir_diff] {
        assert!(d.ci95[0] <= d.estimate && d.estimate <= d.ci95[1], "{d:?}");
        assert!(d.ci95[0] >= -1. && d.ci95[1] <= 1.);
    }
    assert!(c.pass_diff.ci95[0] > 0., "{:?}", c.pass_diff);
}

#[test]
fn bootstrap_is_deterministic_and_order_independent() {
    let (a, b) = pair();
    let first = compare(&a, &b).unwrap();
    assert_eq!(first, compare(&a, &b).unwrap());
    let (a2, mut b2) = pair();
    b2.cases.reverse();
    assert_eq!(first, compare(&a2, &b2).unwrap());
    let small = |seed| {
        compare_with(
            &a,
            &b,
            Bootstrap {
                seed,
                resamples: 40,
            },
        )
        .unwrap()
    };
    assert_ne!(small(42).pass_diff.ci95, small(7).pass_diff.ci95);
    assert_eq!(small(42), small(42));
    // Pinned seed-42 output: any change to the RNG or percentile rule shows up here.
    let close = |x: [f64; 2], y: [f64; 2]| (x[0] - y[0]).abs() < 1e-9 && (x[1] - y[1]).abs() < 1e-9;
    assert!(
        close(first.pass_diff.ci95, [0.15, 0.65]),
        "{:?}",
        first.pass_diff
    );
    assert!(
        close(first.turn_fcr_diff.ci95, [-0.35, 0.05]),
        "{:?}",
        first.turn_fcr_diff
    );
    assert!(
        close(first.mir_diff.ci95, [-0.45, -0.1]),
        "{:?}",
        first.mir_diff
    );
    assert!((first.turn_fcr_diff.estimate + 0.15).abs() < 1e-9);
    assert!((first.mir_diff.estimate + 0.25).abs() < 1e-9);
    assert!(
        compare_with(
            &a,
            &b,
            Bootstrap {
                seed: 42,
                resamples: 0
            }
        )
        .is_err()
    );
}

#[test]
fn identical_runs_have_zero_width_intervals() {
    let (a, _) = pair();
    let c = compare(&a, &a).unwrap();
    assert_eq!(c.mcnemar_p, 1.);
    assert_eq!((c.contingency.a_only, c.contingency.b_only), (0, 0));
    for d in [c.pass_diff, c.turn_fcr_diff, c.mir_diff] {
        assert_eq!((d.estimate, d.ci95), (0., [0., 0.]));
    }
}

#[test]
fn only_common_cases_are_compared() {
    let (mut a, mut b) = pair();
    a.cases.push(row("only-a", false, 0));
    b.cases.insert(0, row("only-b", true, 0));
    let c = compare(&a, &b).unwrap();
    assert_eq!(c.common_cases, 20);
    assert_eq!(
        (c.baseline_only.clone(), c.candidate_only.clone()),
        (vec!["only-a".to_owned()], vec!["only-b".to_owned()])
    );
    assert_eq!((c.baseline.cases, c.baseline.passed), (20, 7));
    assert_eq!(c, {
        let (a, b) = pair();
        let mut expected = compare(&a, &b).unwrap();
        expected.baseline_only = vec!["only-a".into()];
        expected.candidate_only = vec!["only-b".into()];
        expected
    });

    let (a, mut b) = pair();
    for row in &mut b.cases {
        row.case.id.push('x');
    }
    assert!(
        compare(&a, &b)
            .unwrap_err()
            .to_string()
            .contains("no case ids")
    );
    let (mut a, b) = pair();
    a.cases.push(row("c00", true, 0));
    assert!(
        compare(&a, &b)
            .unwrap_err()
            .to_string()
            .contains("duplicate case id c00")
    );
}
