# Kairos TurnNet: Engineering Notes

A `1.64 GB` local multimodal turn-taking model running on CPU in Rust and ONNX outperformed both xAI Grok Voice Realtime and OpenAI's `gpt-realtime-2.1` (`semantic_vad`) across `1,695` head-to-head voice clips. That includes a pre-registered, SHA-256-locked `1,058`-clip blind evaluation and a `137`-clip out-of-distribution test on `Full-Duplex-Bench`.

I didn't expect local CPU inference to beat cloud voice stacks on latency as well as accuracy. It did, once we stopped getting in our own way.

## The numbers

On `1,058` untouched, conversation-disjoint clips (`eot1058-blind-final`, `1,056` unique conversations, locked in [`docs/PRE_REGISTRATION.md`](PRE_REGISTRATION.md) at commit `d57aedc` before either system ran):

| System | Runtime | Blind Pass Rate (`n = 1,058`) | Missed Turns (`774`) | Joint Mean / p50 Dead Air | `fdb-pause-137` OOD (`n = 137`) | `eot500-val` (`n = 500`) |
|---|---|---:|---:|---:|---:|---:|
| **Kairos TurnNet v2.1 `r8`** | Local CPU (Rust + ONNX) | **1,032 / 1,058 (97.54%)** | **0 (0.00%)** | **841 / 777 ms** | **132 / 137 (96.35%)** | **454 / 500 (90.80%)** |
| **xAI Grok Voice Realtime** | Cloud WebSocket (`server_vad`) | 1,031 / 1,058 (97.45%) | 6 (0.78%) | 999 / 883 ms | 125 / 137 (91.24%) | 449 / 500 (89.80%) |
| **OpenAI `gpt-realtime-2.1`** | Cloud WebSocket (`semantic_vad:auto`) | 952 / 1,058 (89.98%) | 48 (6.20%) | 873 / 762 ms | - | 366 / 500 (73.20%) |

Every Kairos latency figure includes real compute time (`--replay-mode recorded-latency` on an M2 Pro CPU with 6 ORT threads: Silero VAD, warm MLX Whisper STT, and ONNX audio, text, and fusion inference). No zero-latency replay tricks.

Against Grok on the `1,058`-clip blind set, Kairos finished `+0.09 pp` ahead (`95%` cluster-bootstrap CI `[-0.85, +1.04] pp`, passing `-3.0 pp` non-inferiority comfortably) and cut mean dead air by `157.8 ms` and median dead air by `106.0 ms` on the `767` jointly-passed turns (paired Wilcoxon `p = 1.35e-28`). Zero missed turns out of `774`. Grok missed six.

Against OpenAI's `gpt-realtime-2.1` (`semantic_vad:auto`, exact `16 kHz -> 24 kHz` polyphase resampling, `0` errors), the gap was much wider. Kairos won `84` blind clips OpenAI failed and lost only `4` (`+7.56 pp`, `95%` CI `[+5.94, +9.27] pp`, exact McNemar `p = 1.58e-20`), while staying `36.3 ms` faster on joint mean dead air. On `eot500-val`, which adds `150` multi-hold turns and `69` long-form `lk_en` turns, Kairos finished `+17.60 pp` ahead (`454/500` vs `366/500`, `96` to `8`, McNemar `p = 2.77e-20`) because `semantic_vad:auto` kept firing right as speakers resumed after `400-650 ms` pauses (`multi_hold: 44.7%` vs Kairos `80.0%`).

We also tested the frozen bundle zero-shot on `Full-Duplex-Bench` `pause_handling` (`137` MIT-licensed clips never seen in training, median mid-turn pause `1,420 ms`). Kairos beat Grok `132/137 (96.35%)` to `125/137 (91.24%)`, winning `8` paired clips to Grok's `1` (exact McNemar `p = 0.0391`). Fair caveat there: on those synthetic TTS voices, Grok had lower dead air (`1,137 ms` vs `1,256 ms` joint median), while Kairos cut mid-turn interruptions by `2.4x`.

Full paired stats and SHA-256 checksums live in [`docs/benchmarks/turnnet-v21-r8-phone/EVALUATION_RESULTS.md`](benchmarks/turnnet-v21-r8-phone/EVALUATION_RESULTS.md).

## Five bugs that actually moved the needle

Most of the win didn't come from throwing more data at training. It came from five real engineering bugs we caught by reading failure traces instead of guessing.

### Dynamic INT8 quantization broke `Qwen2.5-1.5B`

Standard ONNX `quantize_dynamic(QInt8)` tore up our text encoder: `IGNORE` AUC dropped from `0.9904` to `0.8780` (`r = 0.785`, `max_diff = 16.92`) because per-tensor dynamic activation quantization clipped SwiGLU outliers.

Switching to weight-only 4-bit block-32 quantization (`MatMulNBitsQuantizer(bits=4, block_size=32, is_symmetric=True)`) with FP16 embeddings restored correlation to `0.985 / 0.993` and fit the text encoder into one `1.30 GB` ONNX file with no external weights. One sneaky trap we hit along the way: calling `.cpu().float()` after swapping in `_FP16Embedding` silently upcast embeddings back to FP32 and added `467 MB`. Moving `.float()` before the swap fixed it.

### One quantization flag beat CoreML by 3.14x

Early recorded-latency runs sat at `336 ms` p50 and `631 ms` p90 inference on CPU, eating straight into dead air. CoreML seemed like the obvious escape hatch. It wasn't. Benchmarking `CoreMLExecutionProvider` showed CoreML splitting `text_w4` into `199` graph partitions (`291 ms`) and `audio_q8` into `158` partitions (`566 ms`).

Running audio and text in parallel inside Rust via `std::thread::scope` didn't help either, because both encoders fought over L2 cache and memory bandwidth and pushed `inf p90` from `985 ms` to `1,449 ms`.

What actually worked was setting **`MatMulNBits accuracy_level=4`**, which hits ARM64 NEON I8MM/SDOT block-wise kernels in ONNX Runtime. Average text inference fell `3.14x` (`133.3 ms -> 42.5 ms`; `seq40: 226.7 ms -> 81.5 ms`), dropping end-to-end Rust inference to `125 ms` p50 and `248 ms` p90 with basically zero accuracy drift (`EOT AUC 0.8418 -> 0.8413`, `IGN 1.0000 -> 1.0000`).

### Right-truncation was chopping off the current sentence

Every single missed turn on `eot150-blind` (`7/7`) happened on long conversation histories. Looking at `crates/turn-adapters/src/onnx/turnnet.rs` turned up `raw_ids[..192]`, which meant Rust kept the oldest history and threw away what the user just said whenever prompt plus history crossed `192` tokens.

Switching to `truncate_keep_tail` (matching `tokenizer.truncation_side = "left"` in Python) and capping history to `2` turns dropped misses from `7` to `2` immediately.

### A dataset shortcut broke side-talk rejection on `WearVox-100`

During an ambient audit on `WearVox-100`, TurnNet scored `0.845` AUC with no history and `0.608` *with* history. Clearly broken.

Tracing `training/build_turnnet_v2.py` showed why: `7,420` far-field human speech rows from `ami_sdm` and `ami_ihm_rir` carried `label_ign = 1` with `history = []`, so passing them into `text_ign_head` taught the text branch a dumb shortcut ("non-empty history means active user"). Restricting `mask_ign = 1` strictly to truly empty non-speech (`10,601 -> 3,181` rows) and retraining `TurnNet v2.1` bumped `WearVox-100` with-history AUC by `+0.278` (`0.608 -> 0.887`). Ambient guardrails (`mixed`) now pass `7/7` on `amb30` with zero false triggers.

### Double-counted silence was cutting off obvious pauses

Inverting raw model logits (`z_raw` before the silence ramp) showed we were pricing elapsed silence twice: `TurnNet` added `+3.20 * ln(1 + silence_ms)` to `z_eot`, and `ExpectedCostPolicy` added `slope * t + step_wait_cost_slope * remaining`. By the `1,500 ms` rung, wait cost reached `9.9` against a `12.0` respond cost, so the policy committed whenever `p_respond >= 0.175` (an `82.5%` WAIT prediction) and cut off obvious holds like `"Uh..."`, `"Hmm."`, `"Hi, Michelle."`, and `"Yesterday, my room number..."`.

Turning on `require_respond_ge_wait` globally wasn't the answer because it broke `1,500 ms` EOT windows on `eot150-blind` (`1 -> 5` misses). So we added two narrow controls instead:
- `silence_ms_cap: 1500` in [`turnnet.rs`](../crates/turn-adapters/src/onnx/turnnet.rs), stopping the silence ramp from overwhelming strong holds after `1.5 s`.
- `hold_gate_from_ms: 1500` and `hold_max_silence_ms: 3000` in [`policy.rs`](../crates/turn-domain/src/policy.rs), leaving every rung up to `1,200 ms` alone (`DA50` unchanged) while giving late strong holds (`P(respond) < P(wait)`) up to `3.0 s`.

That flipped `eot500-val` from a `449-449` tie to `454-449`, lowered `eot500-val` p90 dead air from `1,228 ms` to `1,184 ms`, and dropped missed turns to `1`. While running that pass, we also caught and fixed a ring-buffer crash in [`session.rs`](../crates/turn-runtime/src/session.rs) where turns longer than buffer retention passed `retained.start() > pre_roll_start` into `AudioSpan::new`.

## How the Rust pipeline fits together

```
16 kHz PCM -> Silero VAD -> Warm MLX Whisper STT (parallel with audio prefetch)
                  |                        |
                  v                        v
      Whisper-medium-v4 (INT8, 324 MB)   Qwen2.5-1.5B (W4 acc4, 1.30 GB)
                  +------------+-----------+
                               v
             Linear EOT + Noisy-OR Ignore Fusion (6.9 KB)
                               v
     ExpectedCostPolicy + Revocable Prepare Window (80-300 ms) + Late Hold Gate
                               v
             COMMIT (respond) / WAIT (hold) / IGNORE (ambient)
```

The Rust server (`kairos serve`) emits revocable `prepare_turn`, `cancel_prepared`, and `commit_turn` events over WebSocket so downstream LLM and TTS workers can start `~190 ms` early and drop the draft if the speaker keeps going (`0.3%` cancel rate on `eot1058-blind-final`, `5.5%` on `fdb-pause-137`).

## Honest caveats and what's next

- **Blind set scope:** `eot1058-blind-final` covers accented and short English turns (`3,500 ms` EOT windows) because zero untouched `lk_en` long-form conversations remained in `eot2038-sealed`. Long-form `lk_en` (`1,500 ms` windows) is reported separately from `eot150-blind` (`138/150` vs Grok `136/150`) and `eot500-val` (`454/500` vs Grok `449/500`, `lk_en` `61/69` vs `57/69`, OpenAI `41/69`).
- **Languages:** Both backbones (`Qwen2.5-1.5B` and `Whisper-medium`) are multilingual, but our fine-tuning data and default `whisper-small.en-mlx` frontend are English-only. Non-English turn-taking will need multilingual training splits and a multilingual Whisper frontend.
- **Next external benchmarks:** `Full-Duplex-Bench v1.5` ambient subsets (`talking_to_other`, `background_speech`), `TurnBench` (`mundo-ai/turn-benchmark-test`), `CANDOR`, and `pipecat-ai/smart-turn-data-v3.2-test`.
