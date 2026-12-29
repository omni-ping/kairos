include!("../src/branding.rs");
use std::process::Command;
use turn_eval::runner::Report;

fn cli() -> Command {
    Command::new(env!(concat!("CARGO_BIN_EXE_", binary_name!())))
}

#[test]
fn offline_matrix_and_inspection() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("matrix.json");
    let output = cli()
        .args([
            "eval",
            "--fixtures",
            "fixtures/tiny-smoke",
            "--workflows",
            "w0,w1",
            "--stt",
            "fake",
            "--vad",
            "energy",
            "--decision",
            "fixed",
            "--json",
            "--cache-dir",
        ])
        .arg(dir.path())
        .arg("--out")
        .arg(&path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output);
    let reports: Vec<Report> = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(reports.len(), 2);
    assert_eq!(reports[0].cell.workflow, "w0");
    assert_eq!(reports[1].cell.workflow, "w1");
    for r in &reports {
        assert_eq!(r.cases.len(), 1);
        assert_eq!(r.metrics.turns, 1);
        assert!(r.cases[0].log.failures.is_empty());
    }
    assert!(!reports[1].cases[0].log.predictions.is_empty());
    let inspect = cli()
        .arg("inspect")
        .arg(path)
        .args([
            "--only-failures",
            "--category",
            "short_answer",
            "--sweep-pareto",
        ])
        .output()
        .unwrap();
    assert!(inspect.status.success(), "{inspect:?}");
    let text = String::from_utf8(inspect.stdout).unwrap();
    assert!(
        text.contains("eot")
            && text.contains("pareto")
            && text.contains("no_speech_prob")
            && text.contains("[300, 500]"),
        "{text}"
    );
}

#[test]
fn commands_parse_and_branding_matches() {
    assert_eq!(APP_NAME.to_uppercase(), ENV_PREFIX);
    assert_eq!(CONFIG_DIR_NAME, APP_NAME);
    for args in [
        "listen",
        "fixtures fetch",
        "fixtures mix",
        "eval",
        "inspect",
        "calibrate",
        "doctor",
        "verify-bundle",
    ] {
        let output = cli()
            .args(args.split_whitespace())
            .arg("--help")
            .output()
            .unwrap();
        assert!(output.status.success());
        let help = String::from_utf8(output.stdout).unwrap();
        assert!(help.contains(&format!("Usage: {APP_NAME} {args}")));
        if args == "listen" {
            assert!(
                help.contains(&key("MODELS_DIR")) && help.contains(&key("EOT_BUNDLE_DIR")),
                "{help}"
            );
        } else if args == "eval" {
            assert!(help.contains(&key("EOT_BUNDLE_DIR")), "{help}");
        }
    }
}

#[test]
fn shadow_records_secondary_predictions_without_changing_primary() {
    let dir = tempfile::tempdir().unwrap();
    let output = cli()
        .env(key("CACHE_DIR"), dir.path())
        .args([
            "eval",
            "--fixtures",
            "fixtures/tiny-smoke",
            "--workflows",
            "w1,shadow",
            "--stt",
            "fake",
            "--decision",
            "fixed",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let reports: Vec<Report> = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(reports.len(), 2);
    let baseline = &reports[0].cases[0].log;
    let shadow = &reports[1].cases[0].log;
    assert_eq!(baseline.commits, shadow.commits);
    assert!(shadow.predictions.iter().any(|(_, _, p)| p.is_shadow));
    assert!(shadow.predictions.iter().any(|(_, _, p)| !p.is_shadow));
    assert!(dir.path().read_dir().unwrap().next().is_some());
}

#[cfg(unix)]
#[test]
fn dry_run_only_invokes_local_estimator() {
    use std::{fs, os::unix::fs::PermissionsExt};
    let dir = tempfile::tempdir().unwrap();
    let bun = dir.path().join("bun");
    fs::write(
        &bun,
        r#"#!/bin/sh
[ "$2" = "$TEST_ROOT/src/cli/decide.ts" ] && [ "$6" = "--dry-run" ] || exit 1
echo '{"ok":true,"dryRun":true,"estimate":{"calls":1,"costUsd":0.001}}'
"#,
    )
    .unwrap();
    fs::set_permissions(&bun, fs::Permissions::from_mode(0o755)).unwrap();
    let output = cli()
        .env("PATH", dir.path())
        .env("TEST_ROOT", dir.path())
        .env(key("SDD_ROOT"), dir.path())
        .env(key("CACHE_DIR"), dir.path())
        .args([
            "eval",
            "--fixtures",
            "fixtures/tiny-smoke",
            "--workflows",
            "w1,w2,w4",
            "--stt",
            "fake",
            "--decision",
            "sdd-text",
            "--decision",
            "sdd-audio",
            "--decision",
            "sdd-multimodal",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let estimate: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(estimate["dry_run"], true);
    let calls = estimate["calls"].as_f64().unwrap();
    assert!(calls >= 3.);
    assert!((estimate["costUsd"].as_f64().unwrap() - calls * 0.001).abs() < 1e-10);
}

/// The shell line a stand-in script runs to log the request in `$line`. Each process
/// logs to its own file: `sh` writes a line longer than 1,024 bytes in more than one
/// write call, so processes that share a file cut and mix each other's lines.
#[cfg(unix)]
const LOG_REQUEST: &str = r#"printf '%s\n' "$line" >> "$TEST_ROOT/requests.$$""#;

/// Every request the stand-in scripts logged under `root` with [`LOG_REQUEST`], in
/// order within one process and in no set order between processes.
#[cfg(unix)]
fn logged_requests(root: &std::path::Path) -> Vec<String> {
    let mut lines = Vec::new();
    for entry in root.read_dir().unwrap() {
        let entry = entry.unwrap();
        if entry.file_name().to_string_lossy().starts_with("requests.") {
            let text = std::fs::read_to_string(entry.path()).unwrap();
            lines.extend(text.lines().map(str::to_owned));
        }
    }
    lines
}

/// Several stand-in processes log long requests at the same time, as the two bridges of
/// `dual_bridge_estimates_both_modalities` do, and every line must come back whole.
#[cfg(unix)]
#[test]
fn concurrent_stand_ins_log_whole_requests() {
    use std::{collections::BTreeMap, fs, process::Stdio};
    const WRITERS: u8 = 8;
    const LINES: usize = 200;
    // Longer than the 1,024 bytes `sh` puts in one write call.
    const LINE_LEN: usize = 3000;
    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("stand-in");
    fs::write(
        &script,
        format!("while IFS= read -r line; do\n    {LOG_REQUEST}\ndone\n"),
    )
    .unwrap();
    let children: Vec<_> = (0..WRITERS)
        .map(|n| {
            let tag = char::from(b'a' + n).to_string();
            let input = dir.path().join(format!("input-{tag}"));
            fs::write(&input, format!("{}\n", tag.repeat(LINE_LEN)).repeat(LINES)).unwrap();
            Command::new("/bin/sh")
                .arg(&script)
                .env("TEST_ROOT", dir.path())
                .stdin(Stdio::from(fs::File::open(input).unwrap()))
                .spawn()
                .unwrap()
        })
        .collect();
    for mut child in children {
        assert!(child.wait().unwrap().success());
    }
    let mut whole = BTreeMap::new();
    let mut broken = 0;
    for line in logged_requests(dir.path()) {
        let tag = line.chars().next().unwrap_or(' ');
        if line.len() == LINE_LEN && line.chars().all(|c| c == tag) {
            *whole.entry(tag).or_insert(0) += 1;
        } else {
            broken += 1;
        }
    }
    assert_eq!(broken, 0, "lines were cut or mixed");
    let expected: BTreeMap<char, usize> = (0..WRITERS)
        .map(|n| (char::from(b'a' + n), LINES))
        .collect();
    assert_eq!(whole, expected);
}

#[cfg(unix)]
#[test]
fn dual_bridge_estimates_both_modalities() {
    use std::{fs, os::unix::fs::PermissionsExt};
    let dir = tempfile::tempdir().unwrap();
    let bun = dir.path().join("bun");
    fs::write(&bun, r#"#!/bin/sh
[ "$1" = "-e" ] || exit 1
while IFS= read -r line; do
    id=$(printf '%s' "$line" | /usr/bin/sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
    cwd=$(printf '%s' "$line" | /usr/bin/sed -n 's/.*"cwd":"\([^"]*\)".*/\1/p')
    # 100 ms of mono 16 kHz PCM16 plus the 44-byte WAV header.
    if [ -f "$cwd/audio.wav" ]; then
        [ "$(/usr/bin/wc -c < "$cwd/audio.wav")" -eq 3244 ] || exit 2
    else
        case "$line" in *audio.wav*) exit 3 ;; esac
    fi
    LOG_REQUEST
    printf '{"id":%s,"outcome":{"ok":true,"dryRun":true,"estimate":{"calls":1,"costUsd":0.001}}}\n' "$id"
done
"#.replace("LOG_REQUEST", LOG_REQUEST)).unwrap();
    fs::set_permissions(&bun, fs::Permissions::from_mode(0o755)).unwrap();
    let output = cli()
        .env("PATH", dir.path())
        .env("TEST_ROOT", dir.path())
        .env(key("SDD_ROOT"), dir.path())
        .env(key("CACHE_DIR"), dir.path())
        .args([
            "eval",
            "--fixtures",
            "fixtures/tiny-smoke",
            "--stt",
            "fake",
            "--workflows",
            "w4-dual",
            "--cascade-mode",
            "any",
            "--question-mode",
            "multi-bool",
            "--audio-tail-ms",
            "100",
            "--sdd-transport",
            "bridge",
            "--dry-run",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let estimate: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let mut audio = 0;
    let mut text = 0;
    for line in logged_requests(dir.path()) {
        let msg: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(msg["dryRun"], true);
        let request = &msg["request"];
        assert_eq!(request["questions"].as_array().unwrap().len(), 4);
        let parts = &request["items"][0]["parts"];
        if parts[1]["type"] == "audio" {
            audio += 1;
        } else {
            assert!(parts[0]["text"].as_str().unwrap().contains("transcript"));
            text += 1;
        }
    }
    assert!(audio > 0);
    assert_eq!(audio, text);
    assert_eq!(estimate["calls"], audio + text);
}

fn success(command: &mut Command) -> String {
    let output = command.output().unwrap();
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

/// A `warm-mlx` worker that logs its requests and says yes to each. The ID is cut out
/// with shell builtins, because some tests leave no tools on PATH.
#[cfg(unix)]
const WARM_MLX_STUB: &str = r#"#!/bin/sh
while IFS= read -r line; do
    printf '%s\n' "$line" >> "$TEST_ROOT/calls"
    id=${line#*'"id":'}
    id=${id%%[!0-9]*}
    echo "{\"id\":$id,\"ok\":true,\"text\":\"yes\"}"
done
"#;

#[cfg(unix)]
#[test]
fn listen_warms_up_in_the_configured_language() {
    use std::{fs, os::unix::fs::PermissionsExt};
    let tmp = tempfile::tempdir().unwrap();
    let worker = tmp.path().join("python");
    let calls = tmp.path().join("calls");
    fs::write(&worker, WARM_MLX_STUB).unwrap();
    fs::set_permissions(&worker, fs::Permissions::from_mode(0o755)).unwrap();
    for (flags, language) in [
        (&["--stt-language", "de"][..], serde_json::json!("de")),
        (&[], serde_json::Value::Null),
    ] {
        success(
            cli()
                .env("TEST_ROOT", tmp.path())
                .env("MLX_WHISPER_PYTHON", &worker)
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
                    "warm-mlx",
                ])
                .args(flags),
        );
        let requests: Vec<serde_json::Value> = fs::read_to_string(&calls)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(requests[0]["op"], "warmup");
        assert!(requests[1..].iter().any(|r| r["op"] == "transcribe"));
        assert!(requests.iter().all(|r| r["language"] == language));
        fs::remove_file(&calls).unwrap();
    }
}

#[cfg(unix)]
#[test]
fn calibrate_and_replay_warm_mlx() {
    use std::{fs, os::unix::fs::PermissionsExt};
    use turn_domain::DecisionDistribution;
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let report = root.join("report.json");
    let profiles = root.join("profiles.json");
    let worker = root.join("python");
    let bun = root.join("bun");
    fs::write(&worker, WARM_MLX_STUB).unwrap();
    fs::write(&bun, r#"#!/bin/sh
/usr/bin/grep -q '"description"' req.json || exit 1
echo '{"ok":true,"response":{"results":[{"answers":[{"probabilities":{"RESPOND":0.6,"WAIT":0.3,"IGNORE":0.1}}]}]}}'
"#).unwrap();
    for bin in [&worker, &bun] {
        fs::set_permissions(bin, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let mut eval = cli();
    eval.env("PATH", root)
        .env("TEST_ROOT", root)
        .env("MLX_WHISPER_PYTHON", &worker)
        .env(key("CACHE_DIR"), root)
        .env(key("SDD_ROOT"), root)
        .args([
            "eval",
            "--fixtures",
            "fixtures/tiny-smoke",
            "--workflows",
            "w1",
            "--decision",
            "sdd-text",
            "--stt",
            "warm-mlx",
            "--prompt-version",
            "v2",
            "--out",
        ])
        .arg(&report);
    let replay = |cmd: &mut Command| {
        let summary = success(cmd);
        let reports: Vec<Report> = serde_json::from_slice(&fs::read(&report).unwrap()).unwrap();
        let r = &reports[0];
        let slice = &r.by_source["livekit/eot-bench-data"];
        assert!(summary.contains(&format!(
            "livekit/eot-bench-data: {}/{} passed",
            slice.passed, slice.total
        )));
        let pred = &r.cases[0].log.predictions[0].2;
        assert_eq!(pred.question_version, "v2-rubric");
        let DecisionDistribution::TurnAction(p) = &pred.distribution else {
            panic!()
        };
        p.respond
    };
    let baseline = replay(&mut eval);
    assert!((baseline - 0.6).abs() < 1e-8);
    assert!(root.join("calls").exists());
    fs::remove_file(worker).unwrap(); // Replay must use the transcript cache.
    let metrics = success(
        cli()
            .arg("calibrate")
            .arg(&report)
            .arg("--out")
            .arg(&profiles),
    );
    let key = "gemini-decision-2@gemini-decision-2:TextOnly";
    assert!(
        metrics.contains(key)
            && metrics.contains("ECE")
            && metrics.contains("log-loss")
            && metrics.contains("before")
            && metrics.contains("after")
    );
    let map: serde_json::Value = serde_json::from_slice(&fs::read(&profiles).unwrap()).unwrap();
    assert!(map[key]["temperature"].as_f64().unwrap() < 1.);
    assert!(replay(eval.arg("--calibration").arg(&profiles)) > baseline);
    fs::write(&profiles, r#"{"temperature":2,"class_bias":[0,0,0]}"#).unwrap();
    assert!(replay(&mut eval) < baseline);
    fs::write(&profiles, "{}").unwrap();
    assert!(!eval.output().unwrap().status.success());
}

#[test]
fn mix_presets_render_real_audio() {
    use std::{fs, path::Path};
    use turn_eval::{Action, Checkpoint, Fixture};
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input");
    for category in [
        "multi_hold",
        "short_answer",
        "disfluency",
        "keyboard_typing",
        "clapping",
        "coughing",
        "breathing",
    ] {
        let mut clip = Fixture::load(Path::new("fixtures/tiny-smoke")).unwrap();
        clip.case.id = category.into();
        clip.case.category = category.into();
        if category == "multi_hold" {
            clip.case
                .checkpoints
                .insert(0, Checkpoint::new("h1", 10, 40, Action::Wait));
            clip.case
                .checkpoints
                .insert(1, Checkpoint::new("h2", 50, 190, Action::Wait));
        } else if !matches!(category, "short_answer" | "disfluency") {
            clip.case.source.dataset = "karolpiczak/ESC-50".into();
            clip.case.checkpoints = vec![Checkpoint::new("ambient", 0, 500, Action::Ignore)];
        }
        let dir = input.join(category);
        fs::create_dir_all(&dir).unwrap();
        fs::copy(clip.audio, dir.join("audio.wav")).unwrap();
        fs::write(
            dir.join("case.json"),
            serde_json::to_vec(&clip.case).unwrap(),
        )
        .unwrap();
    }
    let mix = |preset: &str| {
        let out = tmp.path().join(preset);
        success(
            cli()
                .args(["fixtures", "mix", "--in"])
                .arg(&input)
                .arg("--out")
                .arg(&out)
                .args(["--preset", preset]),
        );
        Fixture::discover(&out).unwrap()
    };
    let base = mix("standard");
    let extended = mix("extended");
    assert_eq!(extended.len(), base.len() + 4);
    assert!(
        extended
            .iter()
            .any(|f| f.case.id == "multi_turn_with_context")
    );
}

#[test]
fn listen_records_offline_events() {
    let dir = tempfile::tempdir().unwrap();
    let output = cli()
        .current_dir(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap(),
        )
        .args([
            "listen",
            "--from-wav",
            "cli/fixtures/tiny-smoke/audio.wav",
            "--workflow",
            "w0",
            "--stt",
            "fake",
            "--vad",
            "energy",
            "--decision",
            "fixed",
            "--record-dir",
        ])
        .arg(dir.path())
        .arg("--json-events")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let rows: Vec<serde_json::Value> = std::str::from_utf8(&output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(rows.iter().all(|r| r["stream_ms"].is_u64()));
    assert!(rows.iter().any(|r| r["event"]["SpeechStarted"].is_object()));
    assert!(rows.iter().any(|r| r["effect"]["CommitTurn"].is_object()));
    let cases = turn_eval::Fixture::discover(dir.path()).unwrap();
    assert_eq!(cases.len(), 1);
    let session = std::fs::read_dir(dir.path())
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    assert!(session.join("audio.wav").metadata().unwrap().len() > 44);
    let case: serde_json::Value =
        serde_json::from_slice(&std::fs::read(session.join("case.json")).unwrap()).unwrap();
    assert_eq!(case["metadata"]["commits"].as_array().unwrap().len(), 1);
    assert_eq!(case["duration_ms"], 500);
}

#[test]
fn listen_hud_reports_policy_outcomes() {
    let hud = success(cli().args([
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
    ]));
    assert!(hud.contains("SPEECH") && hud.contains("PAUSED"));
    assert!(hud.lines().any(|line| line.contains("WAIT")
        && line.contains("200 ms")
        && line.contains("0.00/1.00/0.00")));
    assert!(hud.lines().any(|line| line.contains("COMMIT")
        && line.contains("450 ms")
        && line.contains("P(R/W/I)")
        && line.contains("speech")));
    assert!(!hud.contains('\x1b'));
}

#[test]
fn bench_summary_and_livekit_diagnostics() {
    let dir = tempfile::tempdir().unwrap();
    let output = cli()
        .args([
            "eval",
            "--fixtures",
            "fixtures/tiny-smoke",
            "--workflows",
            "w0",
            "--stt",
            "fake",
            "--cache-dir",
        ])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let line = stdout
        .lines()
        .find(|l| l.contains("eot-bench"))
        .expect("missing benchmark");
    for label in [
        "turn FCR",
        "hold FCR",
        "mean stream ms",
        "mean e2e ms",
        "FCR@300ms",
        "FCR@500ms",
    ] {
        assert!(line.contains(label), "{line}");
    }
    let model = key("LIVEKIT_MODEL_PATH");
    let tokenizer = key("LIVEKIT_TOKENIZER_PATH");
    let output = cli()
        .arg("doctor")
        .env(&model, "fixtures/tiny-smoke/audio.wav")
        .env(&tokenizer, dir.path().join("missing"))
        .output()
        .unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains(&format!("{model}: ready")), "{text}");
    assert!(text.contains(&format!("{tokenizer}: missing")), "{text}");
}

#[test]
fn local_workflows_require_livekit_before_inference() {
    for flags in [
        "--workflows w1 --decision livekit-onnx",
        "--workflows w3 --cascade-tier1 livekit",
        "--workflows w5-hybrid",
        "--workflows w5-hybrid --decision gemini-direct-text",
        "--workflows w5-hybrid --decision sdd-text",
        "--workflows w5-hybrid --decision sdd-multimodal",
    ] {
        let output = cli()
            .args(["eval", "--fixtures", "fixtures/tiny-smoke", "--stt", "fake"])
            .args(flags.split_whitespace())
            .env_remove(key("LIVEKIT_MODEL_PATH"))
            .env_remove("LIVEKIT_MODEL_PATH")
            .env_remove(key("EOT_BUNDLE_DIR"))
            .output()
            .unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains(&key("LIVEKIT_MODEL_PATH")),
            "{flags}: {stderr}"
        );
    }
}

#[test]
fn direct_gemini_routes_without_sending_requests() {
    for (workflow, mode) in [("w1", "text"), ("w2", "audio"), ("w4", "multimodal")] {
        let mut command = cli();
        command.args([
            "eval",
            "--fixtures",
            "fixtures/tiny-smoke",
            "--stt",
            "fake",
            "--workflows",
            workflow,
            "--decision",
            &format!("gemini-direct-{mode}"),
            "--gemini-model",
            "invalid/id",
            "--thinking-level",
            "low",
        ]);
        let invalid = command.output().unwrap();
        assert!(!invalid.status.success());
        let message = String::from_utf8(invalid.stderr).unwrap();
        assert!(
            message.contains("expected a Gemini model name"),
            "{message}"
        );
        let dry = command.arg("--dry-run").output().unwrap();
        assert!(!dry.status.success());
        let message = String::from_utf8(dry.stderr).unwrap();
        assert!(
            message.contains("--dry-run estimates SDD only"),
            "{message}"
        );
    }
}

#[test]
fn hybrid_resolves_thinking_before_loading_local_models() {
    let run = |model: &str, flags: &str| {
        let output = cli()
            .args([
                "eval",
                "--fixtures",
                "fixtures/tiny-smoke",
                "--stt",
                "fake",
                "--workflows",
                "w5-hybrid",
                "--gemini-model",
                model,
            ])
            .args(flags.split_whitespace())
            .env_remove(key("LIVEKIT_MODEL_PATH"))
            .env_remove("LIVEKIT_MODEL_PATH")
            .env_remove(key("EOT_BUNDLE_DIR"))
            .output()
            .unwrap();
        assert!(!output.status.success());
        String::from_utf8(output.stderr).unwrap()
    };
    for (model, default) in [
        ("gemini-2.5-flash", "none"),
        ("gemini-3.5-flash", "minimal"),
        ("gemini-3.8-flash", "low"),
        ("gemini-4-carbon", "low"),
    ] {
        let log = run(model, "");
        assert!(log.contains(&format!("thinking-level={default}")), "{log}");
        assert!(log.contains(&key("LIVEKIT_MODEL_PATH")), "{log}");
        let invalid = if default == "none" { "minimal" } else { "none" };
        let error = run(model, &format!("--thinking-level {invalid}"));
        assert!(
            error.contains("--thinking-level") && error.contains(model),
            "{error}"
        );
        assert!(!error.contains(&key("LIVEKIT_MODEL_PATH")), "{error}");
    }
    let log = run("gemini-3.5-flash", "--thinking-level medium");
    assert!(log.contains("thinking-level=medium"), "{log}");
}

#[test]
fn listen_preset_rejects_explicit_conflicts_but_ignores_ambient_eot_env() {
    let dir = tempfile::tempdir().unwrap();
    for (extra, expected_flag) in [
        ("--workflow w4", "--workflow"),
        ("--decision local-eot-onnx", "--decision"),
        ("--policy cost", "--policy"),
        ("--policy-config p.json", "--policy-config"),
        ("--combiner-config c.json", "--combiner-config"),
        ("--ensemble-weights 1,1,0", "--ensemble-weights"),
        ("--hybrid-text local-eot", "--hybrid-text"),
        ("--eot-bundle b", "--eot-bundle"),
        ("--audio-bundle a", "--audio-bundle"),
        ("--calibration cal.json", "--calibration"),
    ] {
        let output = cli()
            .args(["listen", "--preset", "phone", "--models-dir"])
            .arg(dir.path())
            .args(extra.split_whitespace())
            .output()
            .unwrap();
        assert!(!output.status.success(), "{extra} should fail");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.contains("--preset phone") && stderr.contains(expected_flag),
            "{extra}: {stderr}"
        );
    }

    // Explicit --models-dir without --preset is rejected, while ambient KAIROS_MODELS_DIR is allowed.
    let explicit_models_dir = cli()
        .args(["listen", "--models-dir"])
        .arg(dir.path())
        .args([
            "--from-wav",
            "fixtures/tiny-smoke/audio.wav",
            "--workflow",
            "w0",
            "--stt",
            "fake",
            "--vad",
            "energy",
            "--decision",
            "fixed",
        ])
        .output()
        .unwrap();
    assert!(!explicit_models_dir.status.success());
    let stderr = String::from_utf8(explicit_models_dir.stderr).unwrap();
    assert!(
        stderr.contains("--models-dir requires --preset"),
        "{stderr}"
    );

    let ambient_models_dir = cli()
        .env(key("MODELS_DIR"), dir.path())
        .args([
            "listen",
            "--from-wav",
            "fixtures/tiny-smoke/audio.wav",
            "--workflow",
            "w0",
            "--stt",
            "fake",
            "--vad",
            "energy",
            "--decision",
            "fixed",
        ])
        .output()
        .unwrap();
    assert!(
        ambient_models_dir.status.success(),
        "{}",
        String::from_utf8_lossy(&ambient_models_dir.stderr)
    );

    let eot1 = bundle_dir("eot-qwen25-0.5b-v5_3-3class");
    let eot2 = bundle_dir("eot-modernbert-large-v6-3class");
    let audio = bundle_dir("audio-small-v3");

    // Empty ambient KAIROS_EOT_BUNDLE_DIR="" must still be rejected for non-preset listen and eval.
    let empty_env_listen = cli()
        .env(key("EOT_BUNDLE_DIR"), "")
        .args([
            "listen",
            "--from-wav",
            "fixtures/tiny-smoke/audio.wav",
            "--workflow",
            "w0",
            "--stt",
            "fake",
            "--vad",
            "energy",
            "--decision",
            "fixed",
        ])
        .output()
        .unwrap();
    assert!(!empty_env_listen.status.success());
    let stderr = String::from_utf8(empty_env_listen.stderr).unwrap();
    assert!(stderr.contains(&key("EOT_BUNDLE_DIR")), "{stderr}");

    let empty_env_eval = cli()
        .env(key("EOT_BUNDLE_DIR"), "")
        .args([
            "eval",
            "--fixtures",
            "fixtures/tiny-smoke",
            "--workflows",
            "w0",
            "--stt",
            "fake",
            "--vad",
            "energy",
            "--decision",
            "fixed",
        ])
        .output()
        .unwrap();
    assert!(!empty_env_eval.status.success());
    let stderr = String::from_utf8(empty_env_eval.stderr).unwrap();
    assert!(stderr.contains(&key("EOT_BUNDLE_DIR")), "{stderr}");

    // Empty ambient KAIROS_EOT_BUNDLE_DIR="" must NOT break CLI parsing or conflict validation.
    let empty_env = cli()
        .env(key("EOT_BUNDLE_DIR"), "")
        .args(["listen", "--preset", "phone", "--models-dir"])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(!empty_env.status.success());
    let stderr = String::from_utf8(empty_env.stderr).unwrap();
    let expected_eot1 = dir.path().join(&eot1).display().to_string();
    assert!(
        stderr.contains(&expected_eot1)
            && !stderr.contains("cannot be combined")
            && !stderr.contains("a value is required"),
        "{stderr}"
    );

    // Ambient KAIROS_EOT_BUNDLE_DIR must NOT trigger conflict validation, and KAIROS_MODELS_DIR
    // resolves the preset's own bundle directory under the configured temp dir.
    let output = cli()
        .env(key("EOT_BUNDLE_DIR"), "/ambient/should/be/ignored")
        .env(key("MODELS_DIR"), dir.path())
        .args([
            "listen", "--preset", "phone", "--vad", "energy", "--stt", "fake",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        !stderr.contains("cannot be combined")
            && !stderr.contains("/ambient/should/be/ignored")
            && stderr.contains(&expected_eot1)
            && stderr.contains("--models-dir")
            && stderr.contains(&key("MODELS_DIR")),
        "{stderr}"
    );

    // Explicit --models-dir overrides KAIROS_MODELS_DIR.
    let env_dir = tempfile::tempdir().unwrap();
    let override_out = cli()
        .env(key("MODELS_DIR"), env_dir.path())
        .args(["listen", "--preset", "phone", "--models-dir"])
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(!override_out.status.success());
    let stderr = String::from_utf8(override_out.stderr).unwrap();
    assert!(
        stderr.contains(&expected_eot1) && !stderr.contains(&env_dir.path().display().to_string()),
        "{stderr}"
    );

    // Populate structurally valid bundle manifests + stub files so preflight passes and
    // Silero VAD preflight / ONNX loading runs next.
    let write_stub_eot = |bundle: &std::path::Path| {
        std::fs::create_dir_all(bundle.join("onnx")).unwrap();
        std::fs::write(bundle.join("onnx/model.onnx"), b"not-valid-onnx").unwrap();
        std::fs::write(bundle.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(
            bundle.join("eot_manifest.json"),
            serde_json::json!({
                "manifest_version": 1,
                "model_id": "test-eot",
                "model_version": "1",
                "license": "Apache-2.0",
                "onnx_file": "onnx/model.onnx",
                "tokenizer_file": "tokenizer.json",
                "models_ignore": false,
                "format": "probabilities_2",
                "respond_index": 1,
                "wait_index": 0,
                "prompt_template": "turnsense_user",
                "normalize_text": "none",
                "add_special_tokens": false,
                "truncation_side": "left",
                "max_history_turns": 0,
                "max_tokens": 4,
                "pad_to_max_length": true,
                "pad_token_id": 0,
                "threshold": 0.5
            })
            .to_string(),
        )
        .unwrap();
    };
    write_stub_eot(&dir.path().join(&eot1));
    write_stub_eot(&dir.path().join(&eot2));
    let audio_dir = dir.path().join(&audio);
    std::fs::create_dir_all(&audio_dir).unwrap();
    std::fs::write(audio_dir.join("model.onnx"), b"not-valid-onnx").unwrap();
    std::fs::write(
        audio_dir.join("audio_manifest.json"),
        serde_json::json!({
            "manifest_version": 1,
            "model_id": "test-audio",
            "model_version": "1",
            "license": "Apache-2.0",
            "onnx_file": "model.onnx",
            "models_ignore": true,
            "format": "factored_2",
            "respond_index": 1,
            "ignore_index": 0,
            "temperature": 1.0,
            "threshold": 0.5,
            "sample_rate_hz": 16000,
            "window_ms": 8000
        })
        .to_string(),
    )
    .unwrap();

    // When preset bundles pass preflight, missing silero_vad.onnx fails fast with a clear message.
    let silero_err = cli()
        .env(key("EOT_BUNDLE_DIR"), "/ambient/should/be/ignored")
        .env_remove(key("SILERO_VAD_MODEL_PATH"))
        .env_remove("SILERO_VAD_MODEL_PATH")
        .args(["listen", "--preset", "phone", "--models-dir"])
        .arg(dir.path())
        .args([
            "--from-wav",
            "fixtures/tiny-smoke/audio.wav",
            "--stt",
            "fake",
        ])
        .output()
        .unwrap();
    assert!(!silero_err.status.success());
    let stderr = String::from_utf8(silero_err.stderr).unwrap();
    assert!(
        stderr.contains("silero_vad.onnx")
            && stderr.contains("--models-dir")
            && stderr.contains(&key("MODELS_DIR")),
        "{stderr}"
    );

    // With --vad energy, loading proceeds to the preset's own EOT bundle (ignoring ambient env).
    let bundle_load_err = cli()
        .env(key("EOT_BUNDLE_DIR"), "/ambient/should/be/ignored")
        .args(["listen", "--preset", "phone", "--models-dir"])
        .arg(dir.path())
        .args([
            "--from-wav",
            "fixtures/tiny-smoke/audio.wav",
            "--vad",
            "energy",
            "--stt",
            "fake",
        ])
        .output()
        .unwrap();
    assert!(!bundle_load_err.status.success());
    let stderr = String::from_utf8(bundle_load_err.stderr).unwrap();
    assert!(
        stderr.contains(&expected_eot1) && !stderr.contains("/ambient/should/be/ignored"),
        "{stderr}"
    );
}
