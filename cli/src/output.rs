use crate::args::Eval;
use anyhow::{Context, Result, bail, ensure};
use std::{
    fs,
    path::Path,
    sync::{Arc, Mutex},
};
use turn_adapters::Estimate;
use turn_eval::{
    compare::{Comparison, Diff},
    runner::{EvalRunMode, Report, sweep},
};

pub fn results(
    args: &Eval,
    reports: &[Report],
    totals: Option<Arc<Mutex<Estimate>>>,
) -> Result<()> {
    let failures: Vec<_> = reports
        .iter()
        .flat_map(|r| &r.cases)
        .flat_map(|c| &c.log.failures)
        .collect();
    let json = if let Some(totals) = totals {
        ensure!(failures.is_empty(), "incomplete estimate: {failures:?}");
        let est = totals
            .lock()
            .map_err(|_| anyhow::anyhow!("estimate lock poisoned"))?;
        if !args.json {
            println!(
                "SDD dry run (simulated WAIT): {} calls, USD {:.8}",
                est.calls, est.cost_usd
            );
        }
        serde_json::json!({"dry_run":true,"calls":est.calls,"costUsd":est.cost_usd}).to_string()
    } else {
        if !args.json {
            for r in reports {
                heading(r);
                let m = &r.metrics;
                println!(
                    "PIR {:.3} FTR {:.3} MIR {:.3} dead-air p50/p90 ms {}",
                    m.premature_interruption_rate,
                    m.false_trigger_rate,
                    m.missed_turn_rate,
                    m.dead_air_latency_ms
                        .map_or_else(|| "-".to_string(), |l| format!("{}/{}", l.p50, l.p90))
                );
                let bench = &m.eot_bench;
                let ms = |v: Option<u64>| v.map_or_else(|| "-".into(), |n| n.to_string());
                let rate = |v: Option<f64>| v.map_or_else(|| "-".into(), |n| format!("{n:.3}"));
                println!(
                    "eot-bench turn FCR {:.3} hold FCR {:.3} mean stream ms {} mean e2e ms {} FCR@300ms {} FCR@500ms {}",
                    bench.turn_false_cutoff_rate,
                    bench.hold_false_cutoff_rate,
                    ms(bench.mean_dead_air_ms),
                    ms(bench.mean_end_to_end_ms),
                    rate(bench.fcr_at_300ms_stream),
                    rate(bench.fcr_at_500ms_stream),
                );
                if !r.replay.is_default() {
                    let mode = match r.replay.run_mode {
                        EvalRunMode::Instant => "instant".to_string(),
                        EvalRunMode::RecordedLatency => "recorded-latency".into(),
                        EvalRunMode::FixedLatency(ms) => format!("fixed-latency {ms}ms"),
                    };
                    println!(
                        "replay {mode} prepare window {}ms",
                        r.replay.prepare_window_ms
                    );
                }
                if let Some(v) = &m.revocable {
                    println!(
                        "revocable prepares {} cancelled {} committed {} cancel rate {:.3} prepare dead-air ms {} audible dead-air ms {}",
                        v.prepares_started,
                        v.prepares_cancelled,
                        v.prepares_committed,
                        v.cancel_rate,
                        ms(v.mean_prepare_dead_air_ms),
                        ms(v.mean_audible_dead_air_ms),
                    );
                }
                for (source, slice) in &r.by_source {
                    println!("Source {source}: {}/{} passed", slice.passed, slice.total);
                }
                for (k, c) in &r.calibration {
                    println!("{k} ECE {:.4} Brier {:.4}", c.ece, c.brier);
                }
                println!(
                    "Failed cases: {}/{}",
                    r.cases.iter().filter(|c| !c.passed).count(),
                    r.cases.len()
                );
                for c in &r.cases {
                    for o in c.outcomes.iter().filter(|o| !o.passed) {
                        println!(
                            "{} {} expected {:?}, got {:?}, early {:?}, case commits (ms) {:?}",
                            c.case.id, o.checkpoint, o.expected, o.actual, o.early, c.log.commits
                        );
                    }
                }
            }
        }
        serde_json::to_string_pretty(reports)?
    };
    if let Some(path) = &args.out {
        fs::write(path, &json)?;
    }
    if args.json {
        println!("{json}");
    }
    ensure!(failures.is_empty(), "inference failures: {failures:?}");
    Ok(())
}

fn heading(r: &Report) {
    println!("{} / {} / {}", r.cell.workflow, r.cell.model, r.cell.policy);
}

pub fn inspect(
    reports: Vec<Report>,
    only_failures: bool,
    category: Option<String>,
    pareto: bool,
) -> Result<()> {
    for mut r in reports {
        r.cases.retain(|c| {
            category.as_ref().is_none_or(|k| k == &c.case.category)
                && (!only_failures || !c.passed || !c.log.failures.is_empty())
        });
        if r.cases.is_empty() {
            continue;
        }
        heading(&r);
        for c in &r.cases {
            println!(
                "{} {} commits (ms) {:?} transcript (ms, text, no_speech_prob): {:?}",
                c.case.id, c.case.category, c.log.commits, c.log.transcripts
            );
            for (t, msg) in &c.log.failures {
                println!("{t}ms {msg}");
            }
            for o in c.outcomes.iter().filter(|o| !only_failures || !o.passed) {
                let cp = c
                    .case
                    .checkpoints
                    .iter()
                    .find(|p| p.id == o.checkpoint)
                    .ok_or_else(|| anyhow::anyhow!("unknown checkpoint {}", o.checkpoint))?;
                println!(
                    "{} {:?} / {:?} pause {}..{}ms window {:?} commits {:?} early {:?} dead-air {:?}",
                    cp.id,
                    o.expected,
                    o.actual,
                    cp.pause_start_ms,
                    cp.pause_end_ms,
                    cp.acceptable_window_ms,
                    o.commits,
                    o.early,
                    o.dead_air_ms
                );
            }
            for (t, _, p) in &c.log.predictions {
                println!(
                    "{t}ms {} {:?} shadow={} {}",
                    p.model_id,
                    p.modality,
                    p.is_shadow,
                    serde_json::to_string(&p.distribution)?
                );
            }
        }
        if pareto
            && r.cases
                .iter()
                .any(|c| c.log.predictions.iter().any(|(_, _, p)| !p.is_shadow))
        {
            let thresholds: Vec<_> = (0..=100).map(|n| f64::from(n) / 100.).collect();
            for p in sweep(&r.cases, &thresholds)?.iter().filter(|p| p.frontier) {
                println!(
                    "pareto {:.2} PIR {:.3} p90 ms {:?}",
                    p.threshold,
                    p.metrics.premature_interruption_rate,
                    p.metrics.dead_air_latency_ms.map(|l| l.p90)
                );
            }
        }
    }
    Ok(())
}

/// Load a report file that holds exactly one evaluated cell, as an array or an object.
fn single_report(path: &Path) -> Result<Report> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let value: serde_json::Value =
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?;
    let mut reports: Vec<Report> = if value.is_array() {
        serde_json::from_value(value)
    } else {
        serde_json::from_value(value).map(|r| vec![r])
    }
    .with_context(|| format!("{} is not an eval report", path.display()))?;
    if reports.len() != 1 {
        let cells: Vec<_> = reports
            .iter()
            .map(|r| format!("{} / {} / {}", r.cell.workflow, r.cell.model, r.cell.policy))
            .collect();
        bail!(
            "{} holds {} cells, expected exactly one: {cells:?}",
            path.display(),
            reports.len()
        );
    }
    Ok(reports.remove(0))
}

pub fn compare(baseline: &Path, candidate: &Path, json: bool) -> Result<()> {
    let c = turn_eval::compare::compare(&single_report(baseline)?, &single_report(candidate)?)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&c)?);
    } else {
        print!("{}", render_comparison(&c));
    }
    Ok(())
}

pub fn render_comparison(c: &Comparison) -> String {
    use std::fmt::Write;
    let (a, b) = (&c.baseline, &c.candidate);
    let mut out = String::new();
    let ms = |v: Option<u64>| v.map_or_else(|| "-".into(), |n| n.to_string());
    let rate = |v: Option<f64>| v.map_or_else(|| "-".into(), |n| format!("{n:.3}"));
    let diff = |d: &Diff| format!("{:+.3}  [{:+.3}, {:+.3}]", d.estimate, d.ci95[0], d.ci95[1]);
    let mut line = |s: String| writeln!(out, "{s}").expect("writing to a String");
    line(format!("baseline  {}", a.cell));
    line(format!("candidate {}", b.cell));
    line(format!(
        "common cases {} (baseline-only {}, candidate-only {})",
        c.common_cases,
        c.baseline_only.len(),
        c.candidate_only.len()
    ));
    line(format!(
        "{:16} {:>9} {:>9}  B-A     95% CI",
        "metric", "baseline", "candidate"
    ));
    line(format!(
        "{:16} {:>9.3} {:>9.3}  {}",
        "pass rate",
        a.pass_rate,
        b.pass_rate,
        diff(&c.pass_diff)
    ));
    line(format!(
        "{:16} {:>9.3} {:>9.3}  {}",
        "turn FCR",
        a.turn_fcr,
        b.turn_fcr,
        diff(&c.turn_fcr_diff)
    ));
    line(format!(
        "{:16} {:>9.3} {:>9.3}  {}",
        "MIR",
        a.mir,
        b.mir,
        diff(&c.mir_diff)
    ));
    line(format!(
        "{:16} {:>9.3} {:>9.3}",
        "hold FCR", a.hold_fcr, b.hold_fcr
    ));
    line(format!(
        "{:16} {:>9} {:>9}",
        "mean stream ms",
        ms(a.mean_stream_ms),
        ms(b.mean_stream_ms)
    ));
    line(format!(
        "{:16} {:>9} {:>9}",
        "mean e2e ms",
        ms(a.mean_e2e_ms),
        ms(b.mean_e2e_ms)
    ));
    line(format!(
        "{:16} {:>9} {:>9}",
        "FCR@300ms",
        rate(a.fcr_at_300ms),
        rate(b.fcr_at_300ms)
    ));
    let t = &c.contingency;
    line(format!(
        "contingency both_pass {} a_only {} b_only {} both_fail {}",
        t.both_pass, t.a_only, t.b_only, t.both_fail
    ));
    line(format!("McNemar exact p {:.4}", c.mcnemar_p));
    line(format!(
        "paired bootstrap seed {} resamples {}",
        c.bootstrap.seed, c.bootstrap.resamples
    ));
    out
}
