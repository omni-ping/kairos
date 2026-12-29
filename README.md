# Kairos

Local end-of-turn detection and voice turn-taking (`RESPOND`, `WAIT`, `IGNORE`) in Rust and ONNX.

Voice turn-taking is tricky. Cut in early and you talk over someone mid-thought, wait too long and every reply drags through dead air. Kairos listens locally to a 16 kHz audio stream on CPU and decides in real time whether the speaker actually finished their turn, paused to think, or isn't addressing the assistant at all.

## Quickstart

### 1. Download the ONNX model bundle

The frozen Apache-2.0 TurnNet v2.1 weights (`1.5 GB`, plus 20 parity clips and MIT-licensed Silero VAD) live in the [`v0.1.0` release](https://github.com/omni-ping/kairos/releases/tag/v0.1.0). Fetch and SHA-256 verify them in one step:

```sh
./scripts/download-model.sh
```

You also need ONNX Runtime installed locally (`brew install onnxruntime` on macOS, or `pip install onnxruntime` and point `ORT_DYLIB_PATH` at `libonnxruntime.dylib` / `libonnxruntime.so`).

### 2. Verify the bundle against golden Python outputs

```sh
ORT_DYLIB_PATH=/path/to/libonnxruntime.dylib \
cargo run --release -p turn-cli -- verify-bundle \
  --bundle .cache/models/kairos-turnnet-v21-ep10-w4acc4 \
  --parity-fixture .cache/models/kairos-turnnet-v21-ep10-w4acc4/parity_fixture.json
```

### 3. Try it on a sample clip or your microphone

Run real-time playback on one of the bundled WAV clips (uses `--stt warm-mlx` on macOS, or pass `--stt whisper-cli --stt-model /path/to/ggml-small.en.bin` on CPU/Linux):

```sh
ORT_DYLIB_PATH=/path/to/libonnxruntime.dylib \
KAIROS_SILERO_VAD_MODEL_PATH=.cache/models/silero_vad.onnx \
KAIROS_ORT_THREADS=6 \
cargo run --release -p turn-cli -- listen \
  --decision turn-net-onnx \
  --turnnet-bundle .cache/models/kairos-turnnet-v21-ep10-w4acc4 \
  --policy-config configs/phone.json \
  --stt warm-mlx --stt-model mlx-community/whisper-small.en-mlx \
  --stt-language en --eager-stt \
  --from-wav .cache/models/kairos-turnnet-v21-ep10-w4acc4/parity_01.wav \
  --realtime
```

Drop `--from-wav` and `--realtime` to run live off your microphone (add `--beep` to hear commits). Swap `configs/phone.json` for `configs/ambient.json` if you want stronger `IGNORE` filtering around background speech and room side-talk.

Just want a sanity check first? Run the zero-download smoke suite:

```sh
cargo run -p turn-cli -- doctor
cargo run -p turn-cli -- eval --fixtures cli/fixtures/tiny-smoke --workflows w0,w1 --stt fake --vad energy --decision fixed --out report.json --json
```

## Live WebSocket server

`kairos serve` runs a local revocable turn-taking server on `ws://127.0.0.1:8192/` so any voice pipeline can stream PCM and receive turn events:

```sh
ORT_DYLIB_PATH=/path/to/libonnxruntime.dylib \
KAIROS_SILERO_VAD_MODEL_PATH=.cache/models/silero_vad.onnx \
KAIROS_ORT_THREADS=6 \
cargo run --release -p turn-cli -- serve \
  --turnnet-bundle .cache/models/kairos-turnnet-v21-ep10-w4acc4 \
  --policy-config configs/phone.json \
  --stt warm-mlx --stt-model mlx-community/whisper-small.en-mlx \
  --stt-language en --eager-stt
```

Protocol smoke test without downloading models:

```sh
cargo run -p turn-cli -- serve --workflow w0 --vad energy --stt fake
```

Wire flow:

1. Send `{"type":"session_start","room_id":"desk","sample_rate":16000}` and wait for `ready`.
2. Stream binary 16 kHz mono signed 16-bit LE PCM (`640` bytes = `20 ms`). Keep sending silence between utterances so the sample clock advances.
3. On `prepare_turn`, start generating a reply silently from `transcript`. Drop it on `cancel_prepared`. Play audio only on `commit_turn`.
4. Send `playback_started`, `playback_spoken`, and `playback_ended` during assistant playback to handle barge-in (`backchannel`, `noise`, `interrupt`).
5. Send `{"type":"session_end"}` or close the socket when done.

## How it works

TurnNet v2.1 combines acoustic prosody, transcript text, and a revocable decision policy inside a Rust runtime:

- **Audio encoder (`309 MB`):** `Whisper-medium-v4` INT8 ONNX reading the trailing 8 s window and prefetching in parallel with STT.
- **Text encoder (`1.2 GB`):** `Qwen2.5-1.5B-Instruct` 4-bit block-32 (`accuracy_level=4`) with FP16 embeddings, reading the trailing `192` tokens across the last `2` turns.
- **Fusion head (`6.7 KB`):** Linear EOT and Noisy-OR Ignore head outputting calibrated `(P(respond), P(wait), P(ignore))`.
- **Decision policy (`configs/phone.json`, `configs/ambient.json`):** Expected-cost policy with a `80-300 ms` revocable prepare window (cancels cleanly if the speaker resumes), a capped silence hazard (`silence_ms_cap`), and a late hold gate (`hold_gate_from_ms`, `hold_max_silence_ms`) so strong mid-turn pauses don't get cut off at the silence cap.

For the bugs we ran into and why the policy works this way, read [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md).

## Benchmarks

We evaluated the frozen `v0.1.0` bundle under `--replay-mode recorded-latency` on an M2 Pro CPU (`6` ORT threads), counting real Silero VAD, warm MLX Whisper STT, and ONNX inference time inside dead air. Cloud baselines ran over their live WebSocket APIs with identical checkpoint grading and zero transport errors.

| Evaluation Set | Kairos TurnNet v2.1 (Local CPU) | xAI Grok Voice Realtime | OpenAI `gpt-realtime-2.1` (`semantic_vad`) |
|---|---|---|---|
| **Blind (`eot1058`, `n = 1,058`)** | **97.54%** (`0` misses, `845 ms` mean / `778 ms` p50) | 97.45% (`6` misses, `999 ms` / `883 ms`) | 89.98% (`48` misses, `874 ms` / `763 ms`) |
| **OOD (`Full-Duplex-Bench`, `n = 137`)** | **96.35%** (`1.46%` hold FCR, `1,256 ms` p50) | 91.24% (`3.65%` hold FCR, `1,137 ms` p50) | - |
| **Multi-hold val (`eot500-val`, `n = 500`)** | **90.80%** (`1` miss, `80.0%` multi-hold) | 89.80% (`3` misses, `78.0%` multi-hold) | 73.20% (`33` misses, `44.7%` multi-hold) |

Every number, paired test, SHA-256 lock, and caveat (including where Grok commits faster on synthetic TTS voices) lives in the benchmark docs:

- [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md): failure-mode traces, quantization pitfalls, and policy design notes.
- [`docs/benchmarks/turnnet-v21-r8-phone/EVALUATION_RESULTS.md`](docs/benchmarks/turnnet-v21-r8-phone/EVALUATION_RESULTS.md): full paired statistics, split breakdowns, and checksums.
- [`docs/PRE_REGISTRATION.md`](docs/PRE_REGISTRATION.md): blind evaluation protocol locked before execution (`d57aedc`).
- [`scripts/bench_grok_realtime.py`](scripts/bench_grok_realtime.py) and [`scripts/bench_openai_realtime.py`](scripts/bench_openai_realtime.py): cloud WebSocket evaluation scripts.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
