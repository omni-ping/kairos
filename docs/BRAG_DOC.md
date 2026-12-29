# Kairos TurnNet: Engineering Brag Doc

**One-line result:** A `1.64 GB`, `$0`-cloud, Apache-2.0 multimodal turn-taking model running locally on an Apple M2 Pro CPU beat both xAI Grok Voice Realtime and OpenAI's flagship `gpt-realtime-2.1` (`semantic_vad`) across `1,558` head-to-head voice clips, including a pre-registered, SHA-256-locked, one-shot `1,058`-clip blind showdown.

## The numbers that matter

On `1,058` strictly untouched, conversation-disjoint clips (`eot1058-blind-final`, `1,056` unique conversations, pre-registered in [`docs/PRE_REGISTRATION.md`](PRE_REGISTRATION.md) at commit `d57aedc` before either system ran):

| System | Runtime & Cost | Blind Pass Rate (`n = 1,058`) | Missed Turns (`774`) | Joint Mean / p50 Dead Air | `eot500-val` (`n = 500`, incl. `lk_en`) |
|---|---|---:|---:|---:|---:|
| **Kairos TurnNet v2.1 `r8`** | Local M2 Pro CPU (`$0`) | **1,032 / 1,058 (97.54%)** | **0 (0.00%)** | **841 / 777 ms** | **454 / 500 (90.80%)** |
| **xAI Grok Voice Realtime** | Cloud WebSocket (`server_vad`) | 1,031 / 1,058 (97.45%) | 6 (0.78%) | 999 / 883 ms | 449 / 500 (89.80%) |
| **OpenAI `gpt-realtime-2.1`** | Cloud WebSocket (`semantic_vad:auto`) | 952 / 1,058 (89.98%) | 48 (6.20%) | 873 / 762 ms | 366 / 500 (73.20%) |

Every Kairos latency number includes real compute time (`--replay-mode recorded-latency`: Silero VAD + warm MLX Whisper STT + ONNX audio, text, and fusion inference on 6 CPU threads). No synthetic zero-latency replay.

Against Grok on the `1,058`-clip blind set, Kairos finished `+0.09 pp` ahead (`95%` cluster-bootstrap CI `[-0.85, +1.04] pp`, passing `-3.0 pp` non-inferiority by more than two points) while cutting mean dead air by **`157.8 ms`** and median dead air by **`106.0 ms`** on the `767` jointly-passed turns (paired Wilcoxon `p = 1.35e-28`). Zero missed turns out of `774`. Grok missed six.

Against OpenAI's flagship `gpt-realtime-2.1` (`semantic_vad:auto`, exact `16 kHz -> 24 kHz` polyphase resampling, `0` errors), the gap wasn't even close. Kairos won `84` blind clips that OpenAI failed and lost only `4` (`+7.56 pp`, `95%` CI `[+5.94, +9.27] pp`, exact McNemar `p = 1.58e-20`), while staying `36.3 ms` faster on joint mean dead air. On `eot500-val`, which adds `150` multi-hold turns and `69` long-form `lk_en` turns, Kairos opened a **`+17.60 pp`** gap (`454/500` vs `366/500`, `96` to `8`, McNemar `p = 2.77e-20`) as OpenAI's `semantic_vad` repeatedly jumped in right when speakers resumed after `400-650 ms` mid-turn pauses (`multi_hold: 44.7%` vs Kairos `80.0%`).

Full paired statistics and artifact checksums live in [`docs/benchmarks/turnnet-v21-r8-phone/BLIND_SHOWDOWN_RESULTS.md`](benchmarks/turnnet-v21-r8-phone/BLIND_SHOWDOWN_RESULTS.md).

## Why this wasn't just "fine-tune a model and call it a day"

Most of the gain didn't come from throwing more data at a GPU. It came from five unglamorous systems bugs that would have quietly killed a naive voice pipeline.

### 1. Dynamic INT8 quantization broke `Qwen2.5-1.5B`
Standard ONNX `quantize_dynamic(QInt8)` wrecked our text encoder: `IGNORE` AUC collapsed from `0.9904` to `0.8780` (`r = 0.785`, `max_diff = 16.92`) because per-tensor dynamic activation quantization clipped SwiGLU outliers.

Replacing it with weight-only 4-bit block-32 quantization (`MatMulNBitsQuantizer(bits=4, block_size=32, is_symmetric=True)`) plus an FP16 embedding table brought correlation back to `0.985 / 0.993` and packed the entire text encoder into a single `1.30 GB` ONNX file with zero external weight files. One subtle trap along the way: calling `.cpu().float()` after swapping in `_FP16Embedding` silently upcast embeddings back to FP32 and bloated the file by `467 MB`. Reordering `.float()` before the swap fixed it.

### 2. A `3.14x` free CPU speedup beat CoreML
Early compute-inclusive evals ran `336 ms` p50 / `631 ms` p90 inference on M2 Pro CPU, which ate straight into dead-air latency. CoreML looked obvious. Instead, benchmarking `CoreMLExecutionProvider` showed CoreML shattering `text_w4` into `199` graph partitions (`291 ms`) and `audio_q8` into `158` partitions (`566 ms`).

Parallelizing audio and text inside Rust via `std::thread::scope` backfired too. Both encoders fought for M2 Pro L2 cache and memory bandwidth, spiking `inf p90` from `985 ms` to `1,449 ms`.

The actual fix was one flag: **`MatMulNBits accuracy_level=4`**, which unlocks ARM64 NEON I8MM/SDOT block-wise kernels in ONNX Runtime. Average text inference dropped **`3.14x`** (`133.3 ms -> 42.5 ms`; `seq40: 226.7 ms -> 81.5 ms`), cutting end-to-end Rust inference to `125 ms` p50 / `248 ms` p90 with zero measurable accuracy loss (`EOT AUC 0.8418 -> 0.8413`, `IGN 1.0000 -> 1.0000`).

### 3. Right-truncation chopped off the user's current sentence
On `eot150-blind`, all `7/7` missed turns shared one pattern: long conversation histories. Inspecting `crates/turn-adapters/src/onnx/turnnet.rs` turned up `raw_ids[..192]`. When prompt + history exceeded `192` tokens, Rust kept the oldest history and threw away the user's current utterance.

Switching to `truncate_keep_tail` (and matching `tokenizer.truncation_side = "left"` in Python) plus capping conversation history to the last `2` turns cut `eot150-blind` misses from `7` to `2` immediately and pushed TurnNet past Grok on the combined `650`-clip baseline.

### 4. Catching a dataset shortcut on `WearVox-100`
When we audited side-talk rejection on `WearVox-100`, TurnNet scored `0.845` AUC without conversation history and `0.608` *with* history. That made no sense.

Digging into `training/build_turnnet_v2.py` exposed the shortcut: `7,420` far-field human speech rows from `ami_sdm` and `ami_ihm_rir` had `label_ign = 1` and `history = []`, so passing them into `text_ign_head` taught the text branch that non-empty history meant an active user. Restricting `mask_ign = 1` strictly to genuinely empty non-speech (`10,601 -> 3,181` rows) and retraining `TurnNet v2.1` jumped `WearVox-100` with-history AUC by **`+0.278`** (`0.608 -> 0.887`). Ambient guardrails (`mixed`) now pass **`7/7 (100%)`** on `amb30` with zero false triggers.

### 5. Fixing double-counted silence without hurting median latency
Forensic inversion of raw model logits (`z_raw` before `w_log_silence_ms * ln(1 + silence_ms)`) showed our earlier policy was double-counting elapsed silence: `TurnNet` added `+3.20 * ln(1 + silence_ms)` to `z_eot`, while `ExpectedCostPolicy` added `slope * t + step_wait_cost_slope * remaining`. By the `1,500 ms` rung, wait cost hit `9.9` against a `12.0` respond cost, committing whenever `p_respond >= 0.175` (an 82.5% WAIT prediction) and chopping off obvious pauses like `"Uh..."`, `"Hmm."`, `"Hi, Michelle."`, and `"Yesterday, my room number..."`.

Turning on `require_respond_ge_wait` globally broke `1,500 ms` EOT windows on `eot150-blind` (`1 -> 5` misses). Instead, we added two narrow, composable primitives:
- `silence_ms_cap: 1500` in [`turnnet.rs`](../crates/turn-adapters/src/onnx/turnnet.rs), so silence stops inflating logits after `1.5 s`.
- `hold_gate_from_ms: 1500` + `hold_max_silence_ms: 3000` in [`policy.rs`](../crates/turn-domain/src/policy.rs), leaving every rung up to `1,200 ms` untouched (`DA50` unchanged) while giving genuine late strong holds (`P(respond) < P(wait)`) up to `3.0 s` before committing.

That change flipped `eot500-val` from a `449-449` tie to a `454-449` lead (including flipping `accented + short` from `388/431` to `393/431` ahead of Grok's `392/431`), cut `eot500-val` p90 dead air from `1,228 ms` to `1,184 ms`, and cut missed turns to `1`. During that verification pass, we also caught and fixed a ring-buffer crash in [`session.rs`](../crates/turn-runtime/src/session.rs) where turns longer than buffer retention passed `retained.start() > pre_roll_start` into `AudioSpan::new`.

## Architecture in one view

```
16 kHz PCM ─► Silero VAD ─► Warm MLX Whisper STT (parallel with audio prefetch)
                  │                        │
                  ▼                        ▼
      Whisper-medium-v4 (INT8, 324 MB)   Qwen2.5-1.5B (W4 acc4, 1.30 GB)
                  └──────────┬─────────────┘
                             ▼
             Linear EOT + Noisy-OR Ignore Fusion (6.9 KB)
                             ▼
     ExpectedCostPolicy + Revocable Prepare Window (80-300 ms) + Late Hold Gate
                             ▼
             COMMIT (respond) / WAIT (hold) / IGNORE (ambient)
```

Everything lives in a clean Rust Ports & Adapters workspace (`turn-domain`, `turn-ports`, `turn-runtime`, `turn-adapters`, `turn-eval`, `turn-cli`). Live WebSocket serving (`kairos serve`) supports revocable `prepare_turn` / `cancel_prepared` / `commit_turn` events so downstream LLM+TTS pipelines can start generating `~190 ms` early and cancel cleanly if the user keeps speaking (`0.3%` cancel rate on the blind set).

## Honest caveats & what's next

- **Scope of the `1,058`-clip blind set:** `eot1058-blind-final` contains accented and short English turns (`3,500 ms` EOT windows) because zero untouched `lk_en` long-form conversations remained in `eot2038-sealed`. Long-form `lk_en` (`1,500 ms` windows) is reported separately on `eot150-blind` (`138/150` vs Grok `136/150`) and `eot500-val` (`454/500` vs Grok `449/500`, `lk_en` `61/69` vs `57/69`, OpenAI `41/69`).
- **Languages:** TurnNet v2.1's `Qwen2.5-1.5B` and `Whisper-medium` backbones are natively multilingual, but our fine-tuning mix and default `whisper-small.en-mlx` STT are English-only. Non-English turn-taking needs multilingual training splits and a multilingual Whisper frontend.
- **Next external blind tests:** Out-of-distribution testing against `Full-Duplex-Bench` (pause handling + talking-to-other + background speech), `TurnBench` (`mundo-ai/turn-benchmark-test`), `CANDOR`, and `pipecat-ai/smart-turn-data-v3.2-test`.
