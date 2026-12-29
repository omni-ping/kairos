# Kairos

**100% local, `$0`-cloud multimodal voice turn-taking (`RESPOND / WAIT / IGNORE`) in Rust + ONNX for Apple Silicon.**

Kairos decides when a speaker is finished, pausing mid-thought, or talking to someone else in the room. It fuses a `Whisper-medium` INT8 audio encoder (`324 MB`), a `Qwen2.5-1.5B` 4-bit text encoder (`1.30 GB`, ARM64 NEON `MatMulNBits accuracy_level=4`), and a `6.9 KB` fusion head inside a Ports & Adapters Rust runtime with revocable prepare windows and a late hold gate.

## Benchmark results

All Kairos latencies use **`--replay-mode recorded-latency`** on an Apple M2 Pro CPU (`6` ORT threads), which counts real Silero VAD + warm MLX Whisper STT + ONNX inference time in dead air. Grok and OpenAI were streamed in real time over their live WebSocket APIs with identical checkpoint grading and zero transport errors.

### Pre-registered one-shot blind showdown (`eot1058-blind-final`, `n = 1,058`)

Locked with SHA-256 checksums before execution in [`docs/PRE_REGISTRATION.md`](docs/PRE_REGISTRATION.md) (`d57aedc`). Strictly conversation-disjoint untouched clips (`1,056` conversations: `393` accented English, `665` short English; `0` remaining `lk_en` long-form clips). Full paired statistics live in [`BLIND_SHOWDOWN_RESULTS.md`](docs/benchmarks/turnnet-v21-r8-phone/BLIND_SHOWDOWN_RESULTS.md).

| System | Runtime & API Cost | Pass Rate (`n = 1,058`) | `clean_eot` (`697`) | `single_hold` (`349`) | `multi_hold` (`12`) | Missed Turns (`774`) | Mean / p50 / p90 Dead Air |
|---|---|---:|---:|---:|---:|---:|---:|
| **Kairos TurnNet v2.1 `r8`** | Local M2 Pro CPU (`$0`) | **1,032 / 1,058 (97.54%)** | **697 (100.0%)** | 325 (93.1%) | **10 (83.3%)** | **0 (0.00%)** | **845 / 778 / 1,327 ms** |
| **xAI Grok Voice Realtime** | Cloud WebSocket (`server_vad`) | 1,031 / 1,058 (97.45%) | 691 (99.1%) | **331 (94.8%)** | 9 (75.0%) | 6 (0.78%) | 999 / 883 / 1,364 ms |
| **OpenAI `gpt-realtime-2.1`** | Cloud WebSocket (`semantic_vad:auto`) | 952 / 1,058 (89.98%) | 654 (93.8%) | 295 (84.5%) | 3 (25.0%) | 48 (6.20%) | 874 / **763** / **1,147 ms** |

- **Kairos vs. Grok (blind):** `+0.09 pp` (`95%` cluster-bootstrap CI `[-0.85, +1.04] pp`, McNemar `p = 1.0`, non-inferiority PASS), **`−157.8 ms` faster joint mean dead air** and **`−106.0 ms` faster joint median dead air** (`n = 767`, paired Wilcoxon `p = 1.35e-28`).
- **Kairos vs. OpenAI (blind):** **`+7.56 pp`** (`95%` CI `[+5.94, +9.27] pp`, `84` Kairos-only vs `4` OpenAI-only, exact McNemar `p = 1.58e-20`) and **`−36.3 ms` faster joint mean dead air** (`n = 710`).

### Out-of-distribution external blind test (`Full-Duplex-Bench` `pause_handling`, `n = 137`, MIT)

Zero-shot test of the exact frozen bundle on `zhaochenyang20/full-duplex-bench` (`v1.0/synthetic_pause_handling`, never seen in training; every clip has a mid-turn pause, `p50 = 1,420 ms`, `p90 = 2,260 ms`):

| System | Pass Rate (`n = 137`) | Hold FCR | Turn FCR | Missed Turns | Joint Mean / p50 Dead Air |
|---|---:|---:|---:|---:|---:|
| **Kairos TurnNet v2.1 `r8` (Local CPU)** | **132 / 137 (96.35%)** | **1.46%** | **3.65%** | **0** | `1,496 / 1,256 ms` |
| **xAI Grok Voice Realtime** | 125 / 137 (91.24%) | 3.65% | 8.76% | **0** | **`1,133 / 1,137 ms`** |

- **Kairos vs. Grok (OOD):** **`+5.11 pp`** (`95%` CI `[+1.46, +9.49] pp`, **`8` Kairos-only vs `1` Grok-only**, **exact McNemar `p = 0.0391`**), trading `+119 ms` joint median dead air on synthetic TTS prosody for `2.4×` fewer mid-turn interruptions.

### Multi-hold & long-form validation (`eot500-val`, `n = 500`)

Includes `150` multi-hold turns and `69` long-form `lk_en` turns (`1,500 ms` EOT windows). Reclassified from sealed to validation because its failure audit informed the `r8` late hold gate.

| System | Pass Rate (`n = 500`) | `lk_accented` (`214`) | `lk_short` (`217`) | `lk_en` (`69`) | `multi_hold` (`150`) | Missed Turns (`372`) |
|---|---:|---:|---:|---:|---:|---:|
| **Kairos TurnNet v2.1 `r8`** | **454 / 500 (90.80%)** | **189 (88.3%)** | **204 (94.0%)** | **61 (88.4%)** | **120 (80.0%)** | **1 (0.27%)** |
| **xAI Grok Voice Realtime** | 449 / 500 (89.80%) | 188 (87.9%) | **204 (94.0%)** | 57 (82.6%) | 117 (78.0%) | 3 (0.81%) |
| **OpenAI `gpt-realtime-2.1`** | 366 / 500 (73.20%) | 142 (66.4%) | 183 (84.3%) | 41 (59.4%) | 67 (44.7%) | 33 (8.87%) |

See [`docs/BRAG_DOC.md`](docs/BRAG_DOC.md) for the engineering breakdown (W4 block-32 quantization, `MatMulNBits accuracy_level=4` 3.14x CPU speedup, left-truncation fix, WearVox side-talk shortcut fix, and late hold-gate math).

---

## Architecture

Workspace crates use domain-neutral names (`turn-domain`, `turn-ports`, `turn-runtime`, `turn-adapters`, `turn-eval`); the binary name lives only in `cli/Cargo.toml` and `cli/src/branding.rs`.

- **Audio encoder:** `Whisper-medium-v4` INT8 ONNX (`324 MB`, 8 s trailing audio window, prefetched in parallel with STT).
- **Text encoder:** `Qwen2.5-1.5B-Instruct` W4 block-32 `accuracy_level=4` + FP16 embeddings (`1.30 GB`, tail-preserving `192`-token window, `2`-turn history).
- **Fusion head:** Linear EOT + Noisy-OR Ignore (`6.9 KB`), outputting calibrated `(P(respond), P(wait), P(ignore))`.
- **Policy:** `ExpectedCostPolicy` with revocable prepare window (`80-300 ms`), capped silence hazard (`silence_ms_cap`), and late hold gate (`hold_gate_from_ms`, `hold_max_silence_ms`).

---

## Offline smoke run

From the workspace root:

```sh
cargo run -p turn-cli -- doctor
cargo run -p turn-cli -- eval --fixtures cli/fixtures/tiny-smoke --workflows w0,w1 --stt fake --vad energy --decision fixed --out report.json --json
cargo run -p turn-cli -- inspect report.json --only-failures --sweep-pareto
```

Run a TurnNet evaluation with honest compute-inclusive timing:

```sh
ORT_DYLIB_PATH=/path/to/libonnxruntime.dylib \
KAIROS_SILERO_VAD_MODEL_PATH=/path/to/silero_vad.onnx \
KAIROS_ORT_THREADS=6 \
cargo run --release -p turn-cli -- eval \
  --fixtures /path/to/fixtures \
  --workflows w4 \
  --decision turn-net-onnx \
  --turnnet-bundle /path/to/kairos-turnnet-v21-ep10-w4acc4 \
  --policy-config docs/benchmarks/turnnet-v21-r8-phone/pol_phone_r8_gate.json \
  --vad silero --stt warm-mlx --stt-model mlx-community/whisper-small.en-mlx \
  --stt-language en --eager-stt \
  --replay-mode recorded-latency --prepare-window-ms 300 \
  --out report.json
```

## Live WebSocket serving

`serve` exposes a revocable turn-taking daemon over `ws://127.0.0.1:8192/` (up to 32 concurrent sessions):

```sh
cargo run --release -p turn-cli -- serve --turnnet-bundle /path/to/kairos-turnnet-v21-ep10-w4acc4
# Protocol smoke test without downloading models:
cargo run -p turn-cli -- serve --workflow w0 --vad energy --stt fake
```

Protocol summary:
1. Send `{"type":"session_start","room_id":"desk","sample_rate":16000}` and wait for `ready`.
2. Stream binary 16 kHz mono signed 16-bit LE PCM (`640` bytes = `20 ms`). Keep sending silence between utterances so the sample clock advances.
3. On `prepare_turn`, start generating a reply silently from `transcript`. Discard it on `cancel_prepared`. Play audio only on `commit_turn`.
4. Report playback with `playback_started`, `playback_spoken`, and `playback_ended` to enable barge-in (`backchannel`, `noise`, `interrupt`).
5. Send `{"type":"session_end"}` or disconnect to clean up.

## Verification & comparison tools

- `verify-bundle --bundle <dir> --parity-fixture <json>` verifies exact token IDs, masks, logit drift, and decision parity between PyTorch/Python and Rust ONNX Runtime.
- `compare <baseline.json> <candidate.json> [--json]` pairs two reports on common case IDs and outputs exact McNemar p-values and seeded paired-bootstrap 95% intervals.
- `doctor` validates model file sizes, SHA-256 checksums, external weights, and runtime libraries.

## Reproducing cloud baselines

Both real-time WebSocket comparison harnesses are included under [`scripts/`](scripts/):
- [`scripts/bench_grok_realtime.py`](scripts/bench_grok_realtime.py) — streams 16 kHz PCM16 to `wss://api.x.ai/v1/realtime` (`server_vad`) with identical checkpoint grading.
- [`scripts/bench_openai_realtime.py`](scripts/bench_openai_realtime.py) — polyphase-resamples 16 kHz -> 24 kHz PCM16 and streams to `wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1` (`semantic_vad:auto`, `create_response=false`).

See [`docs/PRE_REGISTRATION.md`](docs/PRE_REGISTRATION.md) for the locked blind protocol, [`docs/benchmarks/turnnet-v21-r8-phone/BLIND_SHOWDOWN_RESULTS.md`](docs/benchmarks/turnnet-v21-r8-phone/BLIND_SHOWDOWN_RESULTS.md) for the full 3-way statistical tables, and [`docs/BRAG_DOC.md`](docs/BRAG_DOC.md) for the engineering deep dive.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
