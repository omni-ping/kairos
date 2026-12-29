# Kairos

Local multimodal voice turn-taking (`RESPOND`, `WAIT`, `IGNORE`) in Rust and ONNX.

Kairos listens to a live audio stream and decides whether the speaker finished their turn, paused mid-thought, or isn't talking to the assistant at all. It pairs a `Whisper-medium` INT8 audio encoder (`324 MB`) with a `Qwen2.5-1.5B` 4-bit text encoder (`1.30 GB`, ARM64 NEON `MatMulNBits accuracy_level=4`) and a `6.9 KB` fusion head inside a Rust runtime that supports revocable prepare windows and a late hold gate, running locally on CPU with no cloud inference calls.

## Benchmark results

Every Kairos latency number below uses `--replay-mode recorded-latency` on an M2 Pro CPU (`6` ORT threads), which counts real Silero VAD, warm MLX Whisper STT, and ONNX inference time inside dead air. Grok and OpenAI were streamed in real time over their live WebSocket APIs with identical checkpoint grading and zero transport errors.

### Pre-registered blind evaluation (`eot1058-blind-final`, `n = 1,058`)

Locked with SHA-256 checksums before execution in [`docs/PRE_REGISTRATION.md`](docs/PRE_REGISTRATION.md) (`d57aedc`). All `1,058` clips (`1,056` unique conversations: `393` accented English, `665` short English) are conversation-disjoint from every development and validation split. Full paired statistics live in [`EVALUATION_RESULTS.md`](docs/benchmarks/turnnet-v21-r8-phone/EVALUATION_RESULTS.md).

| System | Runtime | Pass Rate (`n = 1,058`) | `clean_eot` (`697`) | `single_hold` (`349`) | `multi_hold` (`12`) | Missed Turns (`774`) | Mean / p50 / p90 Dead Air |
|---|---|---:|---:|---:|---:|---:|---:|
| **Kairos TurnNet v2.1 `r8`** | Local CPU (Rust + ONNX) | **1,032 / 1,058 (97.54%)** | **697 (100.0%)** | 325 (93.1%) | **10 (83.3%)** | **0 (0.00%)** | **845 / 778 / 1,327 ms** |
| **xAI Grok Voice Realtime** | Cloud WebSocket (`server_vad`) | 1,031 / 1,058 (97.45%) | 691 (99.1%) | **331 (94.8%)** | 9 (75.0%) | 6 (0.78%) | 999 / 883 / 1,364 ms |
| **OpenAI `gpt-realtime-2.1`** | Cloud WebSocket (`semantic_vad:auto`) | 952 / 1,058 (89.98%) | 654 (93.8%) | 295 (84.5%) | 3 (25.0%) | 48 (6.20%) | 874 / **763** / **1,147 ms** |

Against Grok, Kairos finished `+0.09 pp` ahead (`95%` cluster-bootstrap CI `[-0.85, +1.04] pp`, McNemar `p = 1.0`, passing `-3.0 pp` non-inferiority) while cutting joint mean dead air by `157.8 ms` and joint median dead air by `106.0 ms` (`n = 767`, paired Wilcoxon `p = 1.35e-28`). Against OpenAI, Kairos led by `+7.56 pp` (`95%` CI `[+5.94, +9.27] pp`, `84` Kairos-only wins vs `4` OpenAI-only, McNemar `p = 1.58e-20`) and ran `36.3 ms` faster on joint mean dead air (`n = 710`).

### Out-of-distribution external evaluation (`Full-Duplex-Bench` `pause_handling`, `n = 137`, MIT)

Zero-shot test of the same frozen bundle on `zhaochenyang20/full-duplex-bench` (`v1.0/synthetic_pause_handling`), never seen during training. Every clip contains a mid-turn pause (`p50 = 1,420 ms`, `p90 = 2,260 ms`, `max = 3,680 ms`).

| System | Pass Rate (`n = 137`) | Hold FCR | Turn FCR | Missed Turns | Joint Mean / p50 Dead Air |
|---|---:|---:|---:|---:|---:|
| **Kairos TurnNet v2.1 `r8`** | **132 / 137 (96.35%)** | **1.46%** | **3.65%** | **0** | `1,496 / 1,256 ms` |
| **xAI Grok Voice Realtime** | 125 / 137 (91.24%) | 3.65% | 8.76% | **0** | **`1,133 / 1,137 ms`** |

Kairos beat Grok by `+5.11 pp` (`95%` CI `[+1.46, +9.49] pp`, `8` Kairos-only vs `1` Grok-only, exact McNemar `p = 0.0391`). On these synthetic TTS voices, Grok committed faster (`119 ms` lower joint median), while Kairos cut mid-turn interruptions by `2.4x`.

### Multi-hold and long-form validation (`eot500-val`, `n = 500`)

Covers `150` multi-hold turns and `69` long-form `lk_en` turns (`1,500 ms` EOT windows). Reclassified from sealed to validation because its failure traces informed the `r8` late hold gate.

| System | Pass Rate (`n = 500`) | `lk_accented` (`214`) | `lk_short` (`217`) | `lk_en` (`69`) | `multi_hold` (`150`) | Missed Turns (`372`) |
|---|---:|---:|---:|---:|---:|---:|
| **Kairos TurnNet v2.1 `r8`** | **454 / 500 (90.80%)** | **189 (88.3%)** | **204 (94.0%)** | **61 (88.4%)** | **120 (80.0%)** | **1 (0.27%)** |
| **xAI Grok Voice Realtime** | 449 / 500 (89.80%) | 188 (87.9%) | **204 (94.0%)** | 57 (82.6%) | 117 (78.0%) | 3 (0.81%) |
| **OpenAI `gpt-realtime-2.1`** | 366 / 500 (73.20%) | 142 (66.4%) | 183 (84.3%) | 41 (59.4%) | 67 (44.7%) | 33 (8.87%) |

See [`docs/BRAG_DOC.md`](docs/BRAG_DOC.md) for the engineering notes behind these numbers.

## How it works

The Rust workspace splits cleanly into `turn-domain` (state machine and policy), `turn-ports`, `turn-runtime`, `turn-adapters` (ONNX, VAD, STT), `turn-eval`, and `turn-cli`.

- **Audio encoder:** `Whisper-medium-v4` INT8 ONNX (`324 MB`), reading the trailing 8 s window and prefetching in parallel with STT.
- **Text encoder:** `Qwen2.5-1.5B-Instruct` W4 block-32 `accuracy_level=4` with FP16 embeddings (`1.30 GB`), keeping the trailing `192` tokens across the last `2` turns.
- **Fusion head:** Linear EOT and Noisy-OR Ignore (`6.9 KB`), outputting calibrated `(P(respond), P(wait), P(ignore))`.
- **Policy:** `ExpectedCostPolicy` with a revocable prepare window (`80-300 ms`), capped silence hazard (`silence_ms_cap`), and a late hold gate (`hold_gate_from_ms`, `hold_max_silence_ms`).

## Offline smoke run

Quick local sanity check from the workspace root:

```sh
cargo run -p turn-cli -- doctor
cargo run -p turn-cli -- eval --fixtures cli/fixtures/tiny-smoke --workflows w0,w1 --stt fake --vad energy --decision fixed --out report.json --json
cargo run -p turn-cli -- inspect report.json --only-failures --sweep-pareto
```

Run a TurnNet evaluation with recorded compute latency:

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

`serve` runs a revocable turn-taking server on `ws://127.0.0.1:8192/` (up to 32 concurrent sessions):

```sh
cargo run --release -p turn-cli -- serve --turnnet-bundle /path/to/kairos-turnnet-v21-ep10-w4acc4
# Protocol smoke test without downloading models:
cargo run -p turn-cli -- serve --workflow w0 --vad energy --stt fake
```

1. Send `{"type":"session_start","room_id":"desk","sample_rate":16000}` and wait for `ready`.
2. Stream binary 16 kHz mono signed 16-bit LE PCM (`640` bytes = `20 ms`). Keep sending silence between utterances so the sample clock advances.
3. On `prepare_turn`, start generating a reply silently from `transcript`. Drop it on `cancel_prepared`. Play audio only on `commit_turn`.
4. Send `playback_started`, `playback_spoken`, and `playback_ended` during assistant playback to enable barge-in (`backchannel`, `noise`, `interrupt`).
5. Send `{"type":"session_end"}` or close the socket when done.

## Verification tools

- `verify-bundle --bundle <dir> --parity-fixture <json>` checks token IDs, attention masks, logit drift, and decision parity between PyTorch and Rust ONNX Runtime.
- `compare <baseline.json> <candidate.json> [--json]` pairs two reports on common case IDs with exact McNemar p-values and seeded paired-bootstrap 95% intervals.
- `doctor` validates model sizes, SHA-256 checksums, external weights, and runtime libraries.

## Reproducing cloud baselines

Both WebSocket evaluation scripts live under [`scripts/`](scripts/):

- [`scripts/bench_grok_realtime.py`](scripts/bench_grok_realtime.py): streams 16 kHz PCM16 to `wss://api.x.ai/v1/realtime` (`server_vad`) with identical checkpoint grading.
- [`scripts/bench_openai_realtime.py`](scripts/bench_openai_realtime.py): resamples 16 kHz to 24 kHz PCM16 and streams to `wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1` (`semantic_vad:auto`, `create_response=false`).

See [`docs/PRE_REGISTRATION.md`](docs/PRE_REGISTRATION.md) for the locked blind protocol, [`docs/benchmarks/turnnet-v21-r8-phone/EVALUATION_RESULTS.md`](docs/benchmarks/turnnet-v21-r8-phone/EVALUATION_RESULTS.md) for the paired statistics, and [`docs/BRAG_DOC.md`](docs/BRAG_DOC.md) for the engineering notes.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
