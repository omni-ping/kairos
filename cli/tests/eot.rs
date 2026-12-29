//! Offline local-EOT CLI tests: hermetic ONNX bundles, a fake SDD, and no LiveKit or SmartTurn.
include!("../src/branding.rs");
mod support;

use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};
use turn_domain::DecisionDistribution;
use turn_eval::{checkpoints::CheckpointRow, runner::Report};

const MODEL_VARS: [&str; 4] = [
    "LIVEKIT_MODEL_PATH",
    "LIVEKIT_TOKENIZER_PATH",
    "SMART_TURN_MODEL_PATH",
    "EOT_BUNDLE_DIR",
];

struct Env {
    dir: tempfile::TempDir,
}

impl Env {
    fn new() -> Self {
        let env = Self {
            dir: tempfile::tempdir().unwrap(),
        };
        fs::create_dir_all(env.bin()).unwrap();
        env
    }
    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }
    fn bin(&self) -> PathBuf {
        self.path("bin")
    }
    fn bundle(&self, name: &str, respond: f32, threshold: f64) -> PathBuf {
        let dir = self.path(name);
        support::write_bundle(&dir, respond, threshold);
        dir
    }
    /// Install a fake `bun` that answers every SDD request with fixed probabilities.
    #[cfg(unix)]
    fn fake_sdd(&self) {
        use std::os::unix::fs::PermissionsExt;
        let bun = self.bin().join("bun");
        fs::write(
            &bun,
            r#"#!/bin/sh
echo '{"ok":true,"response":{"results":[{"answers":[{"probabilities":{"RESPOND":0.6,"WAIT":0.3,"IGNORE":0.1}}]}]}}'
"#,
        )
        .unwrap();
        fs::set_permissions(&bun, fs::Permissions::from_mode(0o755)).unwrap();
    }
    /// No LiveKit, SmartTurn, Gemini or bundle configuration leaks in from the caller.
    fn cli(&self) -> Command {
        let mut c = Command::new(env!(concat!("CARGO_BIN_EXE_", binary_name!())));
        for var in MODEL_VARS {
            c.env_remove(key(var)).env_remove(var);
        }
        c.env_remove("GEMINI_API_KEY")
            .env_remove("GOOGLE_API_KEY")
            .env("PATH", self.bin())
            .env(key("SDD_ROOT"), self.dir.path())
            .env(key("CACHE_DIR"), self.path("cache"));
        c
    }
    fn eval(&self, flags: &str) -> Command {
        let mut c = self.cli();
        c.args(["eval", "--fixtures", "fixtures/tiny-smoke", "--stt", "fake"])
            .args(flags.split_whitespace());
        c
    }
}

fn ok(mut command: Command) -> String {
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}
fn fails(mut command: Command) -> String {
    let output: Output = command.output().unwrap();
    assert!(
        !output.status.success(),
        "unexpected success: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8(output.stderr).unwrap()
}
fn reports(mut command: Command) -> Vec<Report> {
    command.arg("--json");
    let reports: Vec<Report> = serde_json::from_str(&ok(command)).unwrap();
    for r in &reports {
        for case in &r.cases {
            assert!(case.log.failures.is_empty(), "{:?}", case.log.failures);
        }
    }
    reports
}
fn respond(p: &turn_domain::PredictionRecord) -> f64 {
    let DecisionDistribution::TurnAction(d) = &p.distribution else {
        panic!("expected a turn distribution")
    };
    d.respond
}
fn rows(path: &Path) -> Vec<CheckpointRow> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[cfg(unix)]
#[test]
fn w5_hybrid_runs_with_zero_livekit_and_dumps_member_checkpoints() {
    let env = Env::new();
    env.fake_sdd();
    let bundle = env.bundle("bundle", 0.8, 0.5);
    let dump = env.path("checkpoints.jsonl");
    let mut with_dump =
        env.eval("--workflows w5-hybrid --decision sdd-text --ensemble-weights 1,0,1");
    with_dump.arg("--eot-bundle").arg(&bundle);
    with_dump.arg("--dump-checkpoints").arg(&dump);
    let dumped = reports(with_dump);
    assert_eq!(dumped.len(), 1);
    let r = &dumped[0];
    assert_eq!(
        (r.cell.workflow.as_str(), r.cell.model.as_str()),
        ("w5-hybrid", "local-eot-onnx+sdd-text")
    );
    let predictions = &r.cases[0].log.predictions;
    assert!(!predictions.is_empty());
    assert!(predictions.iter().all(|(_, _, p)| p.model_id == "ensemble"));

    let rows = rows(&dump);
    assert_eq!(rows.len(), predictions.len());
    for (row, (t, _, _)) in rows.iter().zip(predictions) {
        assert!(row.audio_levels.is_some());
        assert_eq!(row.stream_ms, *t);
        assert_eq!(
            (row.case_id.as_str(), row.category.as_str()),
            ("yes", "short_answer")
        );
        assert_eq!(row.source, "livekit/eot-bench-data");
        assert_eq!(row.transcript_text.as_deref(), Some("speech"));
        let ids: Vec<_> = row
            .member_predictions
            .iter()
            .map(|p| p.model_id.as_str())
            .collect();
        // Disabled SmartTurn is absent, and members keep text, audio, cloud order.
        assert_eq!(ids, ["test-eot", "gemini-decision-2"]);
        assert!((respond(&row.member_predictions[0]) - 0.8).abs() < 1e-6);
        assert!((respond(&row.member_predictions[1]) - 0.6).abs() < 1e-6);
        assert_eq!(
            row.actual_action == turn_eval::Action::Respond,
            r.cases[0].log.commits.contains(&row.stream_ms)
        );
    }
    assert!(rows.iter().any(|r| r.expected_action.is_some()));
    assert!(
        rows.iter()
            .any(|r| r.actual_action == turn_eval::Action::Respond)
    );

    // The bundle env var alone selects the local text expert, and the dump changes nothing.
    let mut plain = env.eval("--workflows w5-hybrid --decision sdd-text --ensemble-weights 1,0,1");
    plain.env(key("EOT_BUNDLE_DIR"), &bundle);
    let plain = reports(plain);
    assert_eq!(plain[0].cell.model, r.cell.model);
    let (a, b) = (&plain[0].cases[0], &r.cases[0]);
    assert_eq!(a.log.commits, b.log.commits);
    assert_eq!(a.log.discards, b.log.discards);
    assert_eq!(
        serde_json::to_value(&a.outcomes).unwrap(),
        serde_json::to_value(&b.outcomes).unwrap()
    );
    let probs = |r: &turn_eval::runner::CaseReport| {
        r.log
            .predictions
            .iter()
            .map(|(t, _, p)| (*t, p.distribution))
            .collect::<Vec<_>>()
    };
    assert_eq!(probs(a), probs(b));
    assert_eq!(
        plain[0].metrics.premature_interruption_rate,
        r.metrics.premature_interruption_rate
    );
}

#[cfg(unix)]
#[test]
fn zero_weight_experts_never_load() {
    let env = Env::new();
    let bundle = env.bundle("bundle", 0.8, 0.5);
    // Local-only: no SDD on PATH, no Gemini key, no SmartTurn, no LiveKit.
    let mut local = env.eval("--workflows w5-hybrid --ensemble-weights 1,0,0");
    local.arg("--eot-bundle").arg(&bundle);
    let r = reports(local);
    assert_eq!(r[0].cell.model, "local-eot-onnx");
    assert!(!r[0].cases[0].log.predictions.is_empty());

    // Cloud-only: no bundle and no LiveKit is fine when the text expert is disabled.
    env.fake_sdd();
    let r = reports(env.eval("--workflows w5-hybrid --decision sdd-text --ensemble-weights 0,0,1"));
    assert_eq!(r[0].cell.model, "sdd-text");

    // Enabling SmartTurn loads it, proving the weights select what loads.
    let mut audio = env.eval("--workflows w5-hybrid --ensemble-weights 1,1,0");
    audio.arg("--eot-bundle").arg(&bundle);
    let error = fails(audio);
    assert!(error.contains(&key("SMART_TURN_MODEL_PATH")), "{error}");

    // Without a bundle the legacy LiveKit text expert is still required.
    let error = fails(env.eval("--workflows w5-hybrid --decision sdd-text"));
    assert!(error.contains(&key("LIVEKIT_MODEL_PATH")), "{error}");

    for (flags, needle) in [
        (
            "--workflows w1 --ensemble-weights 1,0,1",
            "--ensemble-weights requires",
        ),
        (
            "--workflows w1 --hybrid-text livekit",
            "--hybrid-text requires",
        ),
        (
            "--workflows w5-hybrid --ensemble-weights 0,0,0",
            "at least one weight",
        ),
        (
            "--workflows w5-hybrid --ensemble-weights 1,-1,1",
            "nonnegative",
        ),
    ] {
        let error = fails(env.eval(flags));
        assert!(error.contains(needle), "{flags}: {error}");
    }
}

#[cfg(unix)]
#[test]
fn local_eot_unlocks_w1_w3_and_combiner() {
    let env = Env::new();
    env.fake_sdd();
    let bundle = env.bundle("bundle", 0.8, 0.5);
    let mut w1 = env.eval("--workflows w1 --decision local-eot-onnx");
    w1.env(key("EOT_BUNDLE_DIR"), &bundle);
    let r = reports(w1);
    let p = &r[0].cases[0].log.predictions;
    assert!(!p.is_empty() && p.iter().all(|(_, _, p)| p.model_id == "test-eot"));
    assert!((respond(&p[0].2) - 0.8).abs() < 1e-6);

    let mut w3 = env.eval("--workflows w3 --cascade-tier1 local-eot --decision sdd-text");
    w3.arg("--eot-bundle").arg(&bundle);
    let r = reports(w3);
    assert_eq!(r[0].cell.workflow, "w3");
    assert!(!r[0].cases[0].log.predictions.is_empty());

    let combiner = env.path("combiner.json");
    fs::write(
        &combiner,
        r#"{"member_weights":[1,1],"bias":0,"w_log_silence_ms":0,"w_log_speech_ms":0,"w_pause_count":0,"w_no_speech_prob":0,"w_avg_logprob":0,"audio_ignore_veto":null}"#,
    )
    .unwrap();
    let mut meta = env.eval("--workflows w5-hybrid --decision sdd-text --ensemble-weights 1,0,1");
    meta.arg("--eot-bundle")
        .arg(&bundle)
        .arg("--combiner-config")
        .arg(&combiner);
    let r = reports(meta);
    assert_eq!(r[0].cell.model, "meta-combiner(local-eot-onnx+sdd-text)");
    let p = &r[0].cases[0].log.predictions[0].2;
    assert_eq!(p.model_id, "meta-combiner");
    // Log-odds sum of 0.8/0.2 and 0.6/0.3 (Ignore-capable SDD keeps its 0.1 Ignore mass).
    let DecisionDistribution::TurnAction(d) = &p.distribution else {
        panic!()
    };
    assert!(((d.respond / d.wait).ln() - (4f64.ln() + 2f64.ln())).abs() < 1e-6);

    let mut mismatch = env.eval("--workflows w5-hybrid --decision sdd-text");
    mismatch
        .arg("--eot-bundle")
        .arg(&bundle)
        .arg("--combiner-config")
        .arg(&combiner);
    let error = fails(mismatch);
    assert!(error.contains("2 member weights but W5 has 3"), "{error}");

    let error = fails(env.eval("--workflows w1 --decision local-eot-onnx"));
    assert!(
        error.contains("--eot-bundle") && error.contains(&key("EOT_BUNDLE_DIR")),
        "{error}"
    );
    let mut tier2 = env.eval("--workflows w3 --decision local-eot-onnx");
    tier2.arg("--eot-bundle").arg(&bundle);
    assert!(fails(tier2).contains("no compatible"));
}

#[cfg(unix)]
#[test]
fn w5_hybrid_fuses_several_local_bundles() {
    let env = Env::new();
    env.fake_sdd();
    let a = env.bundle("eot-a", 0.8, 0.5);
    let b = env.bundle("eot-b", 0.4, 0.5);
    let ignored = env.path("not-a-bundle");
    // Explicit flags replace the environment fallback.
    let w5 = |flags: &str| {
        let mut c = env.eval("--workflows w5-hybrid --decision sdd-text");
        c.args(flags.split_whitespace())
            .env(key("EOT_BUNDLE_DIR"), &ignored);
        for dir in [&b, &a] {
            c.arg("--eot-bundle").arg(dir);
        }
        c
    };
    let turn = |p: &turn_domain::PredictionRecord| {
        let DecisionDistribution::TurnAction(d) = p.distribution else {
            panic!("expected a turn distribution")
        };
        d
    };
    let dump = env.path("checkpoints.jsonl");
    let mut pooled = w5("--ensemble-weights 3,0,1");
    pooled.arg("--dump-checkpoints").arg(&dump);
    let r = reports(pooled);
    assert_eq!(
        r[0].cell.model,
        "local-eot-onnx:eot-b+local-eot-onnx:eot-a+sdd-text"
    );
    let rows = rows(&dump);
    assert!(!rows.is_empty());
    for row in &rows {
        let p: Vec<_> = row.member_predictions.iter().map(respond).collect();
        assert_eq!(p.len(), 3);
        for (actual, expected) in p.iter().zip([0.4, 0.8, 0.6]) {
            assert!((actual - expected).abs() < 1e-6, "{p:?}");
        }
    }
    // w_text = 3 splits into 1.5 per bundle beside a cloud weight of 1.
    let d = turn(&r[0].cases[0].log.predictions[0].2);
    let expected = (1.5 * (0.4f64 / 0.6).ln() + 1.5 * 4f64.ln() + 2f64.ln()) / 4.;
    assert!(((d.respond / d.wait).ln() - expected).abs() < 1e-6);

    let combiner = env.path("combiner.json");
    let config = |weights: &str| {
        fs::write(
            &combiner,
            format!(r#"{{"member_weights":{weights},"bias":0,"w_log_silence_ms":0,"w_log_speech_ms":0,"w_pause_count":0,"w_no_speech_prob":0,"w_avg_logprob":0,"audio_ignore_veto":null}}"#),
        )
        .unwrap();
        let mut c = w5("--ensemble-weights 1,0,1");
        c.arg("--combiner-config").arg(&combiner);
        c
    };
    let r = reports(config("[2,1,0.5]"));
    assert_eq!(
        r[0].cell.model,
        "meta-combiner(local-eot-onnx:eot-b+local-eot-onnx:eot-a+sdd-text)"
    );
    let d = turn(&r[0].cases[0].log.predictions[0].2);
    let expected = 2. * (0.4f64 / 0.6).ln() + 4f64.ln() + 0.5 * 2f64.ln();
    assert!(((d.respond / d.wait).ln() - expected).abs() < 1e-6);
    let error = fails(config("[1,1]"));
    assert!(error.contains("2 member weights but W5 has 3"), "{error}");

    // Every bundle is checked against the calibration profile, not just the first.
    let calibrated = env.bundle("calibrated", 0.8, 0.85);
    let profile = env.path("profile.json");
    fs::write(&profile, r#"{"temperature":2,"class_bias":[0,0,0]}"#).unwrap();
    let mut double = w5("--ensemble-weights 1,0,0");
    double.arg("--calibration").arg(&profile);
    let r = reports(double);
    // Temperature 2 halves the pooled log-odds of both bundles.
    let d = turn(&r[0].cases[0].log.predictions[0].2);
    let expected = ((0.4f64 / 0.6).ln() + 4f64.ln()) / 4.;
    assert!(((d.respond / d.wait).ln() - expected).abs() < 1e-6);
    let mut double = w5("--ensemble-weights 1,0,0");
    double.arg("--eot-bundle").arg(&calibrated);
    double.arg("--calibration").arg(&profile);
    assert!(fails(double).contains("already calibrated"));
}

#[cfg(unix)]
#[test]
fn listen_runs_several_local_bundles() {
    let env = Env::new();
    let a = env.bundle("eot-a", 0.8, 0.5);
    let b = env.bundle("eot-b", 0.4, 0.5);
    let listen = |workflow: &str| {
        let mut c = env.cli();
        c.args("listen --from-wav fixtures/tiny-smoke/audio.wav --stt fake --vad energy --decision local-eot-onnx --json-events".split_whitespace())
            .args(workflow.split_whitespace());
        for dir in [&a, &b] {
            c.arg("--eot-bundle").arg(dir);
        }
        c
    };
    let out = ok(listen("--workflow w5-hybrid --ensemble-weights 1,0,0"));
    let members = out
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .filter(|row| row["prediction"]["model_id"] == "test-eot")
        .count();
    assert!(members >= 2 && members % 2 == 0, "{members}");
    let error = fails(listen("--workflow w1"));
    assert!(
        error.contains("exactly one --eot-bundle but got 2"),
        "{error}"
    );
}

#[test]
fn single_model_slots_reject_several_bundles() {
    let env = Env::new();
    let a = env.bundle("eot-a", 0.8, 0.5);
    let b = env.bundle("eot-b", 0.4, 0.5);
    for flags in [
        "--workflows w1 --decision local-eot-onnx",
        "--workflows w3 --cascade-tier1 local-eot --decision sdd-text",
        "--workflows w5-hybrid --hybrid-text livekit --decision local-eot-onnx",
    ] {
        let mut c = env.eval(flags);
        c.arg("--eot-bundle").arg(&a).arg("--eot-bundle").arg(&b);
        let error = fails(c);
        assert!(
            error.contains("exactly one --eot-bundle but got 2"),
            "{flags}: {error}"
        );
    }
    // Forcing the local text expert without any bundle names both ways to set one.
    let error =
        fails(env.eval("--workflows w5-hybrid --hybrid-text local-eot --decision sdd-text"));
    assert!(
        error.contains("--eot-bundle") && error.contains(&key("EOT_BUNDLE_DIR")),
        "{error}"
    );
}

#[cfg(unix)]
#[test]
fn calibrated_bundles_reject_a_second_calibration() {
    let env = Env::new();
    let bundle = env.bundle("calibrated", 0.8, 0.85);
    let profile = env.path("profile.json");
    fs::write(&profile, r#"{"temperature":2,"class_bias":[0,0,0]}"#).unwrap();
    let mut double = env.eval("--workflows w1 --decision local-eot-onnx");
    double
        .arg("--eot-bundle")
        .arg(&bundle)
        .arg("--calibration")
        .arg(&profile);
    let error = fails(double);
    assert!(
        error.contains("already calibrated") && error.contains("threshold 0.85"),
        "{error}"
    );
    // A keyed map without the bundle leaves its own calibration in charge.
    fs::write(
        &profile,
        r#"{"other":{"temperature":2,"class_bias":[0,0,0]}}"#,
    )
    .unwrap();
    let mut keyed = env.eval("--workflows w1 --decision local-eot-onnx");
    keyed
        .arg("--eot-bundle")
        .arg(&bundle)
        .arg("--calibration")
        .arg(&profile);
    let r = reports(keyed);
    let p = &r[0].cases[0].log.predictions[0].2;
    // 0.8 rescaled so that the 0.85 operating point maps to 0.5.
    let expected = 0.8 * 0.15 / (0.8 * 0.15 + 0.2 * 0.85);
    assert!((respond(p) - expected).abs() < 1e-6);
    assert_eq!(p.question_version, "local-eot-v1-bundle-calibrated");
}

#[test]
fn policy_config_is_validated_and_applied() {
    let env = Env::new();
    let write = |name: &str, body: &str| {
        let path = env.path(name);
        fs::write(&path, body).unwrap();
        path
    };
    let first = |r: &[Report]| r[0].cases[0].log.predictions[0].0;
    let default = reports(env.eval("--workflows w1 --decision fixed --policy hazard"));
    let hazard = write(
        "hazard.json",
        r#"{"rungs_ms":[150,2000],"respond_thresholds":[0.9],"ignore_threshold":0.8,"max_silence_ms":2500,"ceiling_behavior":"Commit"}"#,
    );
    let mut run = env.eval("--workflows w0,w1 --decision fixed");
    run.arg("--policy-config").arg(&hazard);
    let configured = reports(run);
    assert_eq!(configured[0].cell.policy, "fixed");
    assert_eq!(configured[1].cell.policy, "hazard");
    assert_eq!(first(&configured[1..]), first(&default) - 50);

    let cost = write(
        "cost.json",
        r#"{"cost":[[0,0,8],[12,0,8],[12,0,0]],"base_wait":1.6,"slope":3.5,"max_silence_ms":3000,"rungs_ms":[150,450]}"#,
    );
    let mut run = env.eval("--workflows w1 --decision fixed");
    run.arg("--policy-config").arg(&cost);
    let r = reports(run);
    assert_eq!(r[0].cell.policy, "cost");
    assert_eq!(first(&r), first(&default) - 50);

    for (name, body, needle) in [
        (
            "both.json",
            r#"{"cost":[[0,0,0],[0,0,0],[0,0,0]],"respond_thresholds":[0.5]}"#,
            "not both",
        ),
        (
            "neither.json",
            r#"{"rungs_ms":[200]}"#,
            "respond_thresholds",
        ),
        (
            "typo.json",
            &std::fs::read_to_string(&hazard)
                .unwrap()
                .replace("}", r#","respond_threshold":[0.1]}"#),
            "unknown policy field \"respond_threshold\"",
        ),
        (
            "ladder.json",
            r#"{"rungs_ms":[450,200],"respond_thresholds":[0.9],"ignore_threshold":0.8,"max_silence_ms":2500,"ceiling_behavior":"Commit"}"#,
            "invalid hazard policy",
        ),
        (
            "range.json",
            r#"{"rungs_ms":[200],"respond_thresholds":[1.5],"ignore_threshold":0.8,"max_silence_ms":2500,"ceiling_behavior":"Commit"}"#,
            "invalid hazard policy",
        ),
        (
            "negative.json",
            r#"{"cost":[[0,0,8],[12,0,8],[12,0,-1]],"base_wait":1.6,"slope":3.5,"max_silence_ms":3000,"rungs_ms":[200]}"#,
            "invalid expected-cost policy",
        ),
        ("array.json", "[]", "JSON object"),
        ("broken.json", "{", "reading policy config"),
    ] {
        let path = write(name, body);
        let mut run = env.eval("--workflows w1 --decision fixed");
        run.arg("--policy-config").arg(&path);
        let error = fails(run);
        assert!(error.contains(needle), "{name}: {error}");
    }
    let mut w0 = env.eval("--workflows w0");
    w0.arg("--policy-config").arg(&hazard);
    assert!(fails(w0).contains("requires an inference workflow"));
    let mut both = env.eval("--workflows w1 --decision fixed --policy cost");
    both.arg("--policy-config").arg(&hazard);
    assert!(fails(both).contains("cannot be used with"));

    let mut listen = env.cli();
    listen
        .args([
            "listen",
            "--from-wav",
            "fixtures/tiny-smoke/audio.wav",
            "--workflow",
            "w1",
            "--decision",
            "fixed",
            "--vad",
            "energy",
            "--stt",
            "fake",
            "--eager-stt",
            "--policy-config",
        ])
        .arg(&hazard);
    let hud = ok(listen);
    assert!(hud.contains("COMMIT"), "{hud}");
}

#[test]
fn verify_bundle_gates_tokens_drift_and_flips() {
    let env = Env::new();
    let bundle = env.bundle("bundle", 0.8, 0.5);
    let fixture = env.path("parity.json");
    let verify = |bundle: &Path, entries: serde_json::Value| {
        fs::write(&fixture, entries.to_string()).unwrap();
        let mut c = env.cli();
        c.args(["verify-bundle", "--bundle"])
            .arg(bundle)
            .arg("--parity-fixture")
            .arg(&fixture);
        c
    };
    let entry = |text: &str, ids: [i64; 4], mask: [i64; 4], p: f64| {
        serde_json::json!({
            "history": [{"role": "assistant", "text": "hello"}],
            "text": text,
            "expected_token_ids": ids,
            "expected_attention_mask": mask,
            "expected_respond_prob": p,
            "max_logit_delta": 0.15,
            "max_prob_delta": 0.02,
        })
    };
    let good = entry("speech", [2, 3, 0, 0], [1, 1, 0, 0], 0.8);
    let unknown = entry("speech hello zebra", [2, 3, 4, 1], [1, 1, 1, 1], 0.81);
    let out = ok(verify(
        &bundle,
        serde_json::json!({"entries": [good, unknown]}),
    ));
    assert!(out.contains("2/2 parity entries passed"), "{out}");
    assert!(out.contains("bundle test-eot@1 threshold 0.5"), "{out}");

    let tokens = entry("hello", [2, 3, 0, 0], [1, 1, 0, 0], 0.8);
    let mask = entry("speech", [2, 3, 0, 0], [1, 1, 1, 1], 0.8);
    let drift = entry("speech", [2, 3, 0, 0], [1, 1, 0, 0], 0.75);
    let cmd = verify(&bundle, serde_json::json!([good, tokens, mask, drift]));
    let output = { cmd }.output().unwrap();
    assert!(!output.status.success());
    let out = String::from_utf8(output.stdout).unwrap();
    assert!(out.contains("1/4 parity entries passed"), "{out}");
    assert!(out.contains("token ids [2, 4, 0, 0]"), "{out}");
    assert!(out.contains("attention mask [1, 1, 0, 0]"), "{out}");
    assert!(
        out.contains("|Δp| 0.05") && out.contains("|Δlogit| 0.28"),
        "{out}"
    );
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("3 of 4 parity entries failed")
    );

    // Threshold 0.85 rescales 0.8 to about 0.414: a flip against an expected 0.52.
    let strict = env.bundle("strict", 0.8, 0.85);
    let mut flip = entry("speech", [2, 3, 0, 0], [1, 1, 0, 0], 0.52);
    flip["max_logit_delta"] = 1.0.into();
    flip["max_prob_delta"] = 1.0.into();
    let output = verify(&strict, serde_json::json!([flip])).output().unwrap();
    assert!(!output.status.success());
    let out = String::from_utf8(output.stdout).unwrap();
    assert!(
        out.contains("decision flip at the manifest threshold"),
        "{out}"
    );

    assert!(fails(verify(&bundle, serde_json::json!([]))).contains("no entries"));
    assert!(
        fails(verify(&env.path("missing"), serde_json::json!([good])))
            .contains("loading EOT bundle")
    );
}

#[test]
fn doctor_reports_the_eot_bundle() {
    let env = Env::new();
    let bundle_key = key("EOT_BUNDLE_DIR");
    let doctor = |dir: Option<&Path>| {
        let mut c = env.cli();
        c.arg("doctor");
        if let Some(dir) = dir {
            c.env(&bundle_key, dir);
        }
        ok(c)
    };
    assert!(doctor(None).contains(&format!("{bundle_key}: missing")));
    let bundle = env.bundle("bundle", 0.8, 0.85);
    let out = doctor(Some(&bundle));
    assert!(
        out.contains(&format!(
            "{bundle_key}: ready (test-eot@1, Apache-2.0, threshold 0.85)"
        )),
        "{out}"
    );
    let out = doctor(Some(&env.path("nowhere")));
    assert!(out.contains(&format!("{bundle_key}: invalid")), "{out}");
}

#[test]
fn verify_bundle_runs_v2_heads_on_empty_text() {
    let env = Env::new();
    for (format, model, expected, wait, ignore) in [
        (
            "factored_2",
            support::constant_model([0., 0.]),
            0.25,
            0.25,
            0.5,
        ),
        (
            "logits_3",
            support::constant_model([0., 0., 0.]),
            1. / 3.,
            1. / 3.,
            1. / 3.,
        ),
        (
            "probabilities_3",
            support::constant_model([0.1, 0.6, 0.3008]),
            0.6 / 1.0008,
            0.1 / 1.0008,
            0.3008 / 1.0008,
        ),
    ] {
        let bundle = env.bundle(format, 0.5, 0.5);
        fs::write(bundle.join("onnx/model.onnx"), model).unwrap();
        let file = bundle.join("eot_manifest.json");
        let mut m: serde_json::Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
        m["manifest_version"] = 2.into();
        m["format"] = format.into();
        m["models_ignore"] = true.into();
        m["prompt_template"] = "plain_text".into();
        if format == "factored_2" {
            m.as_object_mut().unwrap().remove("wait_index");
            m["ignore_index"] = 0.into();
        } else {
            m["ignore_index"] = 2.into();
        }
        fs::write(file, m.to_string()).unwrap();
        let fixture = bundle.join("parity_fixture.json");
        let entries = serde_json::json!([{
            "expected_wait_prob":wait,"expected_ignore_prob":ignore,
            "history":[],"text":"","expected_token_ids":[0,0,0,0],"expected_attention_mask":[0,0,0,0],
            "expected_respond_prob":expected,"max_prob_delta":1e-6,"max_logit_delta":1e-5
        }]);
        let verify = |entries: &serde_json::Value| {
            fs::write(&fixture, entries.to_string()).unwrap();
            let mut cmd = env.cli();
            cmd.args(["verify-bundle", "--bundle"])
                .arg(&bundle)
                .arg("--parity-fixture")
                .arg(&fixture);
            cmd
        };
        assert!(ok(verify(&entries)).contains("1/1 parity entries passed"));
        for class in ["wait", "ignore"] {
            let field = format!("expected_{class}_prob");
            let mut wrong = entries.clone();
            wrong[0][&field] = 0.9.into();
            let output = verify(&wrong).output().unwrap();
            assert!(!output.status.success());
            assert!(String::from_utf8_lossy(&output.stdout).contains(class));
            let mut partial = entries.clone();
            partial[0].as_object_mut().unwrap().remove(&field);
            assert!(ok(verify(&partial)).contains("1/1 parity entries passed"));
        }
    }
}

#[test]
fn audio_bundle_flag_beats_env_and_env_directory_auto_loads() {
    let env = Env::new();
    let smart_turn = key("SMART_TURN_MODEL_PATH");
    let flagged = env.path("flagged");
    let ambient = env.path("ambient");
    // Ignore logit 0 and respond logit ln 3 give 0.375 / 0.125 / 0.5.
    support::write_audio_bundle(&flagged, "flag-audio", [0., 3f32.ln()]);
    support::write_audio_bundle(&ambient, "env-audio", [0., 0.]);
    let w2 = || env.eval("--workflows w2 --decision smart-turn");
    let first = |c: Command| {
        let r = reports(c);
        assert_eq!(r[0].cell.model, "smart-turn");
        r[0].cases[0].log.predictions[0].2.clone()
    };
    let mut both = w2();
    both.env(&smart_turn, &ambient)
        .arg("--audio-bundle")
        .arg(&flagged);
    let p = first(both);
    assert_eq!(p.model_id, "flag-audio");
    let DecisionDistribution::TurnAction(d) = p.distribution else {
        panic!("expected a turn distribution")
    };
    for (actual, expected) in [(d.respond, 0.375), (d.wait, 0.125), (d.ignore, 0.5)] {
        assert!((actual - expected).abs() < 1e-6, "{d:?}");
    }
    let mut auto = w2();
    auto.env(&smart_turn, &ambient);
    assert_eq!(first(auto).model_id, "env-audio");

    // A bad flag never falls back to a working environment bundle.
    let mut bad = w2();
    bad.env(&smart_turn, &ambient)
        .arg("--audio-bundle")
        .arg(env.path("missing"));
    let error = fails(bad);
    assert!(error.contains("loading audio bundle"), "{error}");
    // A directory without a manifest keeps the Smart Turn loader's error.
    let mut plain = w2();
    plain.env(&smart_turn, env.bin());
    let error = fails(plain);
    assert!(error.contains("missing ONNX model"), "{error}");
    let error = fails(w2());
    assert!(
        error.contains(&smart_turn) && error.contains("--audio-bundle"),
        "{error}"
    );

    // The W5 audio slot uses the bundle too.
    let mut w5 = env.eval("--workflows w5-hybrid --ensemble-weights 0,1,0 --audio-bundle");
    w5.arg(&flagged);
    assert_eq!(reports(w5)[0].cell.model, "smart-turn");
}

#[test]
fn environment_onnx_file_still_runs_smart_turn() {
    let env = Env::new();
    // A manifest beside the model must not change what a file path selects.
    let dir = env.path("audio");
    support::write_audio_bundle(&dir, "unused", [0., 0.]);
    let model = dir.join("smart-turn.onnx");
    fs::write(&model, support::constant_audio_model([0.75])).unwrap();
    let mut c = env.eval("--workflows w2 --decision smart-turn");
    c.env(key("SMART_TURN_MODEL_PATH"), &model);
    let r = reports(c);
    let p = &r[0].cases[0].log.predictions[0].2;
    assert_eq!(p.model_id, "smart-turn");
    assert_eq!(respond(p), 0.75);
}

#[test]
fn calibrated_audio_bundles_reject_a_second_profile() {
    let env = Env::new();
    let dir = env.path("audio");
    support::write_audio_bundle(&dir, "audio", [0., 0.]);
    let profile = env.path("profile.json");
    fs::write(&profile, r#"{"temperature":2.0,"class_bias":[0,0,0]}"#).unwrap();
    let eval = || {
        let mut c = env.eval("--workflows w2 --decision smart-turn");
        c.arg("--audio-bundle").arg(&dir);
        c.arg("--calibration").arg(&profile);
        c
    };
    reports(eval());
    let file = dir.join("audio_manifest.json");
    let mut m: serde_json::Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    m["ignore_bias"] = 0.5.into();
    fs::write(&file, m.to_string()).unwrap();
    let error = fails(eval());
    // Only the fields that make the bundle calibrated are named.
    assert!(
        error.contains("already calibrated (ignore_bias 0.5)"),
        "{error}"
    );
    m["eot_bias"] = (-0.25).into();
    fs::write(&file, m.to_string()).unwrap();
    let error = fails(eval());
    assert!(
        error.contains("already calibrated (eot_bias -0.25, ignore_bias 0.5)"),
        "{error}"
    );
}

/// Set manifest fields in place.
fn patch(file: &Path, fields: serde_json::Value) {
    let mut m: serde_json::Value = serde_json::from_slice(&fs::read(file).unwrap()).unwrap();
    for (key, value) in fields.as_object().unwrap() {
        m[key] = value.clone();
    }
    fs::write(file, m.to_string()).unwrap();
}
fn sha256(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
fn verify_command(env: &Env, bundle: &Path, entry: &serde_json::Value) -> Command {
    let fixture = env.path("parity.json");
    fs::write(&fixture, serde_json::json!([entry]).to_string()).unwrap();
    let mut c = env.cli();
    c.args(["verify-bundle", "--bundle"])
        .arg(bundle)
        .arg("--parity-fixture")
        .arg(&fixture);
    c
}

#[test]
fn declared_checksums_bind_the_loaded_model() {
    let env = Env::new();
    let audio = env.path("audio");
    support::write_audio_bundle(&audio, "audio", [0., 3f32.ln()]);
    let eot = env.bundle("eot", 0.8, 0.5);
    let w2_audio = || {
        let mut c = env.eval("--workflows w2 --decision smart-turn");
        c.arg("--audio-bundle").arg(&audio);
        c
    };
    let w1_eot = || {
        let mut c = env.eval("--workflows w1 --decision local-eot-onnx");
        c.arg("--eot-bundle").arg(&eot);
        c
    };
    let doctor = || {
        let mut c = env.cli();
        c.arg("doctor")
            .env(key("SMART_TURN_MODEL_PATH"), &audio)
            .env(key("EOT_BUNDLE_DIR"), &eot);
        ok(c)
    };
    let models = [
        (audio.join("model.onnx"), audio.join("audio_manifest.json")),
        (eot.join("onnx/model.onnx"), eot.join("eot_manifest.json")),
    ];
    for (model, manifest) in &models {
        let sha = sha256(&fs::read(model).unwrap());
        patch(manifest, serde_json::json!({ "onnx_sha256": sha }));
    }
    let p = |c| respond(&reports(c)[0].cases[0].log.predictions[0].2);
    assert!((p(w2_audio()) - 0.375).abs() < 1e-6);
    assert!((p(w1_eot()) - 0.8).abs() < 1e-6);
    assert_eq!(doctor().matches(": ready (").count(), 2);

    // Swap in valid models that do not match the declared checksums.
    fs::write(&models[0].0, support::constant_audio_model([0., 0.])).unwrap();
    fs::write(&models[1].0, support::constant_model([0.5, 0.5])).unwrap();
    for c in [w2_audio(), w1_eot()] {
        let error = fails(c);
        assert!(error.contains("SHA-256 mismatch"), "{error}");
    }
    let out = doctor();
    assert_eq!(out.matches("ONNX SHA-256 mismatch").count(), 2, "{out}");
    assert!(!out.contains(": ready ("), "{out}");

    // Matching checksums do not excuse models that cannot be loaded or fully verified.
    let external = support::external_audio_model("weights.bin");
    fs::write(audio.join("weights.bin"), [0; 640]).unwrap();
    fs::write(eot.join("onnx/weights.bin"), [0; 640]).unwrap();
    for (data, reason) in [
        (&external[..external.len() - 1], "malformed ONNX model"),
        (&external, "external weights"),
    ] {
        for (model, manifest) in &models {
            fs::write(model, data).unwrap();
            patch(manifest, serde_json::json!({ "onnx_sha256": sha256(data) }));
        }
        let out = doctor();
        assert_eq!(out.matches(reason).count(), 2, "{out}");
        assert!(!out.contains(": ready ("), "{out}");
        for c in [w2_audio(), w1_eot()] {
            let error = fails(c);
            assert!(error.contains(reason), "{error}");
        }
    }
    // The files are sparse, so they take no disk space.
    for (model, _) in &models {
        let file = fs::File::create(model).unwrap();
        file.set_len(2 * 1024 * 1024 * 1024 + 1).unwrap();
    }
    let out = doctor();
    assert_eq!(out.matches("exceeds 2147483648 bytes").count(), 2, "{out}");
    assert!(!out.contains(": ready ("), "{out}");
    for (model, _) in &models {
        fs::remove_file(model).unwrap();
    }
    let out = doctor();
    assert_eq!(out.matches(": invalid (").count(), 2, "{out}");
}

#[test]
fn doctor_requires_external_weights_to_exist() {
    let env = Env::new();
    let audio = env.path("audio");
    support::write_audio_bundle(&audio, "audio", [0., 0.]);
    let eot = env.bundle("eot", 0.8, 0.5);
    let dirs = [audio.clone(), eot.join("onnx")];
    for dir in &dirs {
        let model = support::external_audio_model("weights.bin");
        fs::write(dir.join("model.onnx"), model).unwrap();
    }
    let doctor = || {
        let mut c = env.cli();
        c.arg("doctor")
            .env(key("SMART_TURN_MODEL_PATH"), &audio)
            .env(key("EOT_BUNDLE_DIR"), &eot);
        ok(c)
    };
    let invalid = || {
        let out = doctor();
        let reason = "external weights \"weights.bin\"";
        assert_eq!(out.matches(reason).count(), 2, "{out}");
        assert!(!out.contains(": ready ("), "{out}");
    };
    invalid();
    for dir in &dirs {
        fs::write(dir.join("weights.bin"), [0; 640]).unwrap();
    }
    assert_eq!(doctor().matches(": ready (").count(), 2);
    #[cfg(unix)]
    {
        fs::write(env.path("outside.bin"), [0; 640]).unwrap();
        for dir in &dirs {
            fs::remove_file(dir.join("weights.bin")).unwrap();
            std::os::unix::fs::symlink(env.path("outside.bin"), dir.join("weights.bin")).unwrap();
        }
        invalid();
    }
}

#[test]
fn external_weights_cannot_bypass_a_checksum() {
    let env = Env::new();
    let bundle = env.path("audio");
    support::write_audio_bundle(&bundle, "audio", [0., 0.]);
    let manifest = bundle.join("audio_manifest.json");
    support::write_wav(&env.path("a.wav"), 16000, &[0; 1600]);
    let work = env.path("work");
    fs::create_dir(&work).unwrap();
    let entry = serde_json::json!({
        "audio_file": "a.wav",
        "expected_feature_sum": -96000.0,
        "expected_respond_prob": 0.25,
        "expected_wait_prob": 0.25,
        "expected_ignore_prob": 0.5,
        "max_feature_sum_delta": 0.01,
        "max_logit_delta": 1e-5,
        "max_prob_delta": 1e-6,
    });
    // Zero weights produce zero logits from any input.
    let verify = |location: &str, checksum: bool| {
        let model = support::external_audio_model(location);
        let sha = checksum.then(|| sha256(&model));
        patch(&manifest, serde_json::json!({ "onnx_sha256": sha }));
        fs::write(bundle.join("model.onnx"), model).unwrap();
        let mut c = verify_command(&env, &bundle, &entry);
        c.current_dir(&work);
        c
    };
    let weights = |dir: &Path| dir.join("weights.bin");
    let rejected = |location: &str, checksum| {
        let error = fails(verify(location, checksum));
        assert!(
            error.contains("loading audio bundle") && error.contains("weights"),
            "{error}"
        );
    };
    // Weights in the working directory are never used.
    fs::write(weights(&work), [0; 640]).unwrap();
    for checksum in [true, false] {
        rejected("weights.bin", checksum);
    }
    // Weights beside the model load only when no checksum claims to cover the model.
    fs::write(weights(&bundle), [0; 640]).unwrap();
    ok(verify("weights.bin", false));
    let absolute = weights(&bundle.canonicalize().unwrap());
    for location in ["weights.bin", "../weights.bin", absolute.to_str().unwrap()] {
        rejected(location, true);
    }
}

#[test]
fn only_the_trailing_window_of_a_long_recording_reaches_the_model() {
    let env = Env::new();
    let bundle = env.path("audio");
    support::write_audio_bundle(&bundle, "mean", [0., 0.]);
    fs::write(bundle.join("model.onnx"), support::mean_audio_model()).unwrap();
    patch(
        &bundle.join("audio_manifest.json"),
        serde_json::json!({
            "models_ignore": false,
            "format": "sigmoid_1",
            "respond_index": 0,
            "ignore_index": null
        }),
    );
    // Distinct square waves: a loud 2 kHz head, then a tail that is half quiet 500 Hz.
    let square = |half: usize, amp: i16, n: usize| {
        (0..n).map(move |i| if i / half % 2 == 0 { amp } else { -amp })
    };
    let head: Vec<i16> = square(4, 20000, 40_000).collect();
    let tail: Vec<i16> = square(16, 900, 64_000)
        .chain(square(40, 6000, 64_000))
        .collect();
    let long = [head, tail.clone()].concat();
    support::write_wav(&env.path("tail.wav"), 16000, &tail);
    support::write_wav(&env.path("long.wav"), 16000, &long);
    support::write_wav(&env.path("head.wav"), 16000, &long[..128_000]);

    let entry = |file: &str, sum: f64, p: f64| {
        serde_json::json!({
            "audio_file": file,
            "expected_feature_sum": sum,
            "expected_respond_prob": p,
            "expected_wait_prob": 1. - p,
            "expected_ignore_prob": 0.0,
            "max_feature_sum_delta": 1e-3,
            "max_logit_delta": 1e-4,
            "max_prob_delta": 1e-5,
        })
    };
    let run = |e: serde_json::Value| {
        let output = verify_command(&env, &bundle, &e).output().unwrap();
        let out = String::from_utf8(output.stdout).unwrap();
        (output.status.success(), out)
    };
    // Read the exact window's values from a deliberately failing entry.
    let measure = |file: &str| {
        let (passed, out) = run(entry(file, 1e9, 0.5));
        assert!(!passed, "{out}");
        let number = |label: &str| -> f64 {
            let rest = &out[out.find(label).unwrap() + label.len()..];
            rest.split_whitespace().next().unwrap().parse().unwrap()
        };
        (number("feature sum "), number(": p "))
    };
    let (sum, p) = measure("tail.wav");
    // The model sees the features: its logit is their mean.
    assert!((p - 1. / (1. + (-sum / 64_000.).exp())).abs() < 1e-5);
    let (passed, out) = run(entry("long.wav", sum, p));
    assert!(passed, "{out}");
    let (passed, out) = run(entry("head.wav", sum, p));
    assert!(!passed, "{out}");
    assert!(
        out.contains("feature sum") && out.contains("respond |Δp|"),
        "{out}"
    );
}

#[cfg(unix)]
#[test]
fn verify_bundle_rejects_audio_symlink_escapes() {
    let env = Env::new();
    let bundle = env.path("audio");
    support::write_audio_bundle(&bundle, "audio", [0., 0.]);
    let outside = tempfile::tempdir().unwrap();
    support::write_wav(&outside.path().join("a.wav"), 16000, &[0; 1600]);
    std::os::unix::fs::symlink(outside.path().join("a.wav"), bundle.join("a.wav")).unwrap();
    let entry = serde_json::json!({
        "audio_file": "a.wav",
        "expected_feature_sum": -96000.0,
        "expected_respond_prob": 0.25,
        "expected_wait_prob": 0.25,
        "expected_ignore_prob": 0.5,
        "max_feature_sum_delta": 0.01,
        "max_logit_delta": 1e-5,
        "max_prob_delta": 1e-6,
    });
    let error = fails(verify_command(&env, &bundle, &entry));
    assert!(error.contains("escapes the fixture directory"), "{error}");
}

#[test]
fn verify_bundle_detects_audio_bundles() {
    let env = Env::new();
    let bundle = env.path("audio");
    support::write_audio_bundle(&bundle, "test-audio", [0., 3f32.ln()]);
    support::write_wav(&bundle.join("silence.wav"), 16000, &[0; 1601]);
    support::write_wav(&bundle.join("slow.wav"), 8000, &[0; 1600]);
    support::write_wav(&bundle.join("empty.wav"), 16000, &[]);
    // The fixture lives outside the bundle, so audio is found through the bundle directory.
    let fixture = env.path("audio-parity.json");
    let entry = serde_json::json!({
        "audio_file": "silence.wav",
        // Silence makes all 80 x 800 features -1.5.
        "expected_feature_sum": -96000.0,
        "expected_respond_prob": 0.375,
        "expected_wait_prob": 0.125,
        "expected_ignore_prob": 0.5,
        "max_feature_sum_delta": 0.01,
        "max_logit_delta": 1e-5,
        "max_prob_delta": 1e-6,
    });
    let verify = |fields: &[(&str, serde_json::Value)]| {
        let mut e = entry.clone();
        for (key, value) in fields {
            e[*key] = value.clone();
        }
        fs::write(&fixture, serde_json::json!([e]).to_string()).unwrap();
        let mut c = env.cli();
        c.args(["verify-bundle", "--bundle"])
            .arg(&bundle)
            .arg("--parity-fixture")
            .arg(&fixture);
        c.output().unwrap()
    };
    let output = verify(&[]);
    let out = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(
        output.status.success(),
        "{out}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(out.contains("audio bundle test-audio@1"), "{out}");
    assert!(out.contains("1/1 parity entries passed"), "{out}");
    let output = verify(&[("expected_feature_sum", (-95999.0).into())]);
    let out = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(!output.status.success());
    assert!(
        out.contains("feature sum") && out.contains("0/1 parity"),
        "{out}"
    );
    // Probabilities sum to 1, so drift moves mass between two classes and spares the third.
    let classes = [("respond", 0.375), ("wait", 0.125), ("ignore", 0.5)];
    for (from, to) in [(0, 1), (1, 2), (2, 0)] {
        let keys = classes.map(|(class, _)| format!("expected_{class}_prob"));
        let output = verify(&[
            (&keys[from], (classes[from].1 - 0.025).into()),
            (&keys[to], (classes[to].1 + 0.025).into()),
        ]);
        let out = String::from_utf8_lossy(&output.stdout).into_owned();
        assert!(!output.status.success(), "{out}");
        assert!(out.contains("0/1 parity"), "{out}");
        for (i, (class, _)) in classes.iter().enumerate() {
            let drifted = out.contains(&format!("{class} |Δp|"));
            assert_eq!(drifted, i == from || i == to, "{class}: {out}");
        }
    }
    let output = verify(&[("expected_respond_prob", 0.4.into())]);
    let error = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        !output.status.success() && error.contains("probabilities sum to"),
        "{error}"
    );
    for (file, needle) in [
        ("slow.wav", "normalize to mono PCM16"),
        ("empty.wav", "is empty"),
        (
            "missing.wav",
            "neither the fixture directory nor the bundle",
        ),
    ] {
        let output = verify(&[("audio_file", file.into())]);
        let error = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(
            !output.status.success() && error.contains(needle),
            "{error}"
        );
    }
}

#[test]
fn doctor_reports_audio_bundles_and_model_files() {
    let env = Env::new();
    let smart_turn = key("SMART_TURN_MODEL_PATH");
    let doctor = |path: Option<&Path>| {
        let mut c = env.cli();
        c.arg("doctor");
        if let Some(path) = path {
            c.env(&smart_turn, path);
        }
        ok(c)
    };
    assert!(doctor(None).contains(&format!("{smart_turn}: missing")));
    let dir = env.path("audio");
    support::write_audio_bundle(&dir, "test-audio", [0., 0.]);
    assert!(doctor(Some(&dir)).contains(&format!("{smart_turn}: ready (test-audio@1")));
    let file = doctor(Some(&dir.join("model.onnx")));
    assert!(file.contains(&format!("{smart_turn}: ready\n")), "{file}");
    fs::write(dir.join("audio_manifest.json"), "{}").unwrap();
    assert!(doctor(Some(&dir)).contains(&format!("{smart_turn}: invalid")));
}

#[tokio::test]
async fn serve_accepts_successive_sessions_with_a_local_bundle() {
    use futures_util::{SinkExt, StreamExt};
    use std::{process::Stdio, time::Duration};
    use tokio::io::{AsyncBufReadExt, BufReader};
    use tokio_tungstenite::{connect_async, tungstenite::Message};

    let env = Env::new();
    let mut command = env.cli();
    command
        .args("serve --listen 127.0.0.1:0 --workflow w1 --policy hazard --stt fake --vad energy --decision local-eot-onnx --eot-bundle".split_whitespace())
        .arg(env.bundle("local", 0.99, 0.5))
        .stderr(Stdio::piped());
    let mut daemon = tokio::process::Command::from(command)
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(daemon.stderr.take().unwrap()).lines();
    tokio::time::timeout(Duration::from_secs(10), async {
        let url = loop {
            let line = lines
                .next_line()
                .await
                .unwrap()
                .expect("daemon exited during warmup");
            if let Some(url) = line.strip_prefix("Serving voice sessions on ") {
                break url.to_owned();
            }
            eprintln!("{line}");
        };
        // Neither client should need to reopen the model after startup.
        fs::rename(env.path("local"), env.path("offline")).unwrap();
        let mut ids = std::collections::HashSet::new();
        for _ in 0..2 {
            let (mut ws, _) = connect_async(&url).await.unwrap();
            ws.send(Message::text(
                r#"{"type":"session_start","room_id":"desk","sample_rate":16000}"#,
            ))
            .await
            .unwrap();
            let ready = ws.next().await.unwrap().unwrap();
            let event: serde_json::Value = serde_json::from_str(ready.to_text().unwrap()).unwrap();
            assert_eq!(event["type"], "ready");
            assert!(ids.insert(event["session_id"].as_str().unwrap().to_owned()));
            ws.send(Message::binary(12345i16.to_le_bytes().repeat(3200)))
                .await
                .unwrap();
            ws.send(Message::binary(vec![0; 460 * 32])).await.unwrap();
            for kind in ["vad", "vad", "transcript", "prepare_turn", "commit_turn"] {
                let frame = ws.next().await.unwrap().unwrap();
                let event: serde_json::Value =
                    serde_json::from_str(frame.to_text().unwrap()).unwrap();
                assert_eq!(event["type"], kind, "{event}");
                if kind == "prepare_turn" {
                    ws.send(Message::binary(vec![0; 500 * 32])).await.unwrap();
                }
            }
            ws.send(Message::text(r#"{"type":"session_end"}"#))
                .await
                .unwrap();
            assert!(ws.next().await.unwrap().unwrap().is_close());
        }
    })
    .await
    .unwrap();
    daemon.kill().await.unwrap();
}
