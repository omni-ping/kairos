//! Offline `eval` replay flags and the `compare` subcommand.
include!("../src/branding.rs");
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    process::{Command, Output},
};
use turn_eval::{
    compare::Comparison,
    runner::{EvalRunMode, Report},
};

fn cli() -> Command {
    Command::new(env!(concat!("CARGO_BIN_EXE_", binary_name!())))
}

fn ok(output: Output) -> String {
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

/// Run a fixed-decision W1 eval on the smoke fixture and save its JSON report.
fn eval(dir: &Path, name: &str, workflows: &str, flags: &[&str]) -> PathBuf {
    let path = dir.join(name);
    ok(cli()
        .args(["eval", "--fixtures", "fixtures/tiny-smoke", "--stt", "fake"])
        .args([
            "--decision",
            "fixed",
            "--workflows",
            workflows,
            "--cache-dir",
        ])
        .arg(dir.join("cache"))
        .arg("--out")
        .arg(&path)
        .args(flags)
        .output()
        .unwrap());
    path
}

fn reports(path: &Path) -> Vec<Report> {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

#[test]
fn eval_replay_flags_are_recorded_and_default_reports_are_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let base = eval(dir.path(), "base.json", "w1", &[]);
    let raw: Vec<Value> = serde_json::from_slice(&std::fs::read(&base).unwrap()).unwrap();
    assert!(raw[0].get("replay").is_none());
    assert!(raw[0]["metrics"].get("revocable").is_none());
    let base = &reports(&base)[0];
    assert_eq!(base.cases[0].log.commits, [670]);

    let eager = eval(dir.path(), "eager.json", "w1", &["--eager-stt"]);
    let eager = &reports(&eager)[0];
    assert!(eager.replay.eager_stt_on_speech_stop);
    assert_eq!(eager.cases[0].log.commits, base.cases[0].log.commits);

    let prepared = eval(
        dir.path(),
        "prepared.json",
        "w1",
        &[
            "--replay-mode",
            "recorded-latency",
            "--prepare-window-ms",
            "100",
        ],
    );
    let prepared = &reports(&prepared)[0];
    assert_eq!(prepared.replay.run_mode, EvalRunMode::RecordedLatency);
    assert_eq!(prepared.replay.prepare_window_ms, 100);
    assert_eq!(prepared.cases[0].log.prepared, [670]);
    assert_eq!(prepared.cases[0].log.commits, [770]);
    let r = prepared.metrics.revocable.as_ref().unwrap();
    assert_eq!(
        (
            r.prepares_started,
            r.prepares_cancelled,
            r.prepares_committed
        ),
        (1, 0, 1)
    );

    let fixed = eval(
        dir.path(),
        "fixed.json",
        "w1",
        &[
            "--replay-mode",
            "fixed-latency",
            "--replay-latency-ms",
            "50",
        ],
    );
    let fixed = &reports(&fixed)[0];
    assert_eq!(fixed.replay.run_mode, EvalRunMode::FixedLatency(50));
    assert_eq!(fixed.cases[0].log.commits, [720]);
    assert!(fixed.metrics.revocable.is_none());

    let text = ok(cli()
        .args(["eval", "--fixtures", "fixtures/tiny-smoke", "--stt", "fake"])
        .args(["--decision", "fixed", "--workflows", "w1", "--cache-dir"])
        .arg(dir.path().join("cache"))
        .args([
            "--prepare-window-ms",
            "100",
            "--whisper-prompt",
            "hotel booking",
        ])
        .output()
        .unwrap());
    assert!(
        text.contains("replay instant prepare window 100ms"),
        "{text}"
    );
    assert!(
        text.contains("revocable prepares 1 cancelled 0 committed 1"),
        "{text}"
    );

    for flags in [
        &["--replay-mode", "fixed-latency"][..],
        &["--replay-latency-ms", "50"],
        &[
            "--replay-mode",
            "recorded-latency",
            "--replay-latency-ms",
            "50",
        ],
        &["--whisper-prompt", " "],
    ] {
        let output = cli()
            .args(["eval", "--fixtures", "fixtures/tiny-smoke", "--stt", "fake"])
            .args(["--workflows", "w1", "--cache-dir"])
            .arg(dir.path().join("cache"))
            .args(flags)
            .output()
            .unwrap();
        assert!(!output.status.success(), "{flags:?} {output:?}");
    }
}

#[test]
fn compare_reports_paired_statistics() {
    let dir = tempfile::tempdir().unwrap();
    let base = eval(dir.path(), "base.json", "w1", &[]);
    let candidate = eval(
        dir.path(),
        "cand.json",
        "w1",
        &["--prepare-window-ms", "100"],
    );

    let json = ok(cli()
        .arg("compare")
        .arg(&base)
        .arg(&candidate)
        .arg("--json")
        .output()
        .unwrap());
    let c: Comparison = serde_json::from_str(&json).unwrap();
    assert_eq!(c.common_cases, 1);
    assert_eq!(c.contingency.both_fail, 1);
    assert_eq!(c.mcnemar_p, 1.);
    assert_eq!((c.bootstrap.seed, c.bootstrap.resamples), (42, 10_000));
    assert_eq!(c.pass_diff.ci95, [0., 0.]);
    assert_eq!(c.baseline.cell, "w1 / fixed / hazard");
    // Identical inputs give byte-identical output.
    let again = ok(cli()
        .arg("compare")
        .arg(&base)
        .arg(&candidate)
        .arg("--json")
        .output()
        .unwrap());
    assert_eq!(json, again);

    let text = ok(cli()
        .arg("compare")
        .arg(&base)
        .arg(&candidate)
        .output()
        .unwrap());
    for needle in [
        "baseline  w1 / fixed / hazard",
        "common cases 1 (baseline-only 0, candidate-only 0)",
        "pass rate",
        "turn FCR",
        "MIR",
        "hold FCR",
        "mean stream ms",
        "mean e2e ms",
        "FCR@300ms",
        "contingency both_pass 0 a_only 0 b_only 0 both_fail 1",
        "McNemar exact p 1.0000",
        "paired bootstrap seed 42 resamples 10000",
    ] {
        assert!(text.contains(needle), "{needle}\n{text}");
    }

    // A legacy single-object report without revocable fields still loads.
    let mut legacy: Vec<Value> =
        serde_json::from_slice(&std::fs::read(&candidate).unwrap()).unwrap();
    let mut report = legacy.remove(0);
    report.as_object_mut().unwrap().remove("replay");
    report["metrics"]
        .as_object_mut()
        .unwrap()
        .remove("revocable");
    for case in report["cases"].as_array_mut().unwrap() {
        let log = case["log"].as_object_mut().unwrap();
        log.remove("prepared");
        log.remove("cancelled_prepares");
    }
    let legacy_path = dir.path().join("legacy.json");
    std::fs::write(&legacy_path, serde_json::to_vec(&report).unwrap()).unwrap();
    let c: Comparison = serde_json::from_str(&ok(cli()
        .arg("compare")
        .arg(&base)
        .arg(&legacy_path)
        .arg("--json")
        .output()
        .unwrap()))
    .unwrap();
    assert_eq!(c.common_cases, 1);

    // Multi-cell reports are rejected rather than silently picking one cell.
    let matrix = eval(dir.path(), "matrix.json", "w0,w1", &[]);
    let output = cli()
        .arg("compare")
        .arg(&matrix)
        .arg(&base)
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("holds 2 cells, expected exactly one"),
        "{stderr}"
    );
}
