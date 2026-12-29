# Pre-Registration: Kairos TurnNet v2.1 vs. xAI Grok Voice Realtime (`eot1058-blind-final`)

**Status:** Frozen prior to unsealing or running either system on `eot1058-blind-final`.  
**Frozen Timestamp (UTC):** 2026-12-29T02:52:00Z  
**One-Shot Rule:** Neither system's predictions, transcripts, audio waveforms, nor per-clip outcomes on `eot1058-blind-final` have been inspected. Both systems will be executed **once** under the exact locked configurations below after this document is committed and pushed to `origin/main`. No post-hoc tuning, re-runs, or clip exclusions (other than documented transport failures) are permitted.

---

## 1. Frozen Artifacts & SHA-256 Checksums

| Artifact | Path / Identifier | SHA-256 |
|---|---|---|
| Kairos repository commit | `390154f93e8377de138c899d5fa6aeb2a62f9aea` | — |
| Kairos release binary (macOS arm64, M2 Pro) | `~/kairos-src/target/release/kairos` | `15df48332245d259993c31159bdda78150d21cd0cf792d7fdc02c76fb0c8f279` |
| Audio encoder ONNX (`Whisper-medium-v4` INT8) | `audio_encoder_q8.onnx` | `c9309d4b7ad271f565c7755d3911d8ae389ea8085f55e2a3bbdfa749ad7fe61a` |
| Text encoder ONNX (`Qwen2.5-1.5B` W4 `acc_level=4`) | `text_encoder_w4.onnx` | `f971910e18b0a4596218b08b2fa9ff44c049d7225bf02865e3a274eff7315449` |
| Multimodal fusion head ONNX | `fusion_head.onnx` | `7c1c2dd8ec9ddbbfb512a65568b086a6b608fb0109e389125d8626674e008f04` |
| Tokenizer | `tokenizer.json` | `3fd169731d2cbde95e10bf356d66d5997fd885dd8dbb6fb4684da3f23b2585d8` |
| Frozen TurnNet manifest (Phone preset `r8`) | `docs/benchmarks/turnnet-v21-r8-phone/turnnet_manifest.json` | `83cb52c2e8c8bfef8f722221e6148c6e8ecbf2fc8591f1b6c4d0c82053d20d1d` |
| Frozen ExpectedCost policy (`pol_phone_r8_gate.json`) | `docs/benchmarks/turnnet-v21-r8-phone/pol_phone_r8_gate.json` | `86577d18f2784634deb237e2deb20a235005c781f5c931c70239f721fe76462b` |
| Frozen blind clip ID list (1,058 clips) | `docs/benchmarks/turnnet-v21-r8-phone/eot1058_blind_final_ids.txt` | `a069b34880bfca3bee74088e7b8a15cd4464e66e82763d261aa6e2c10a9749ff` |
| Grok Voice Realtime harness script | `~/kairos-eval/bench_grok_eot500.py` | `350a0d95990965e9079ea9ca1f60380e6d0718777effc709ba76d0ea7f0c4372` |

---

## 2. Blind Evaluation Set & Scope Honesty

- **Dataset:** `eot1058-blind-final`, derived exclusively by ID filtering from `livekit/eot-bench-data` (`en/validation`, CC-BY-4.0, `eot2038-sealed` pool).
- **Strict conversation disjointness:** Every clip in `eot1058-blind-final` was verified by directory/conversation ID only to have zero clip-ID and zero conversation-ID overlap with `eot100`, `eot400-dev-real`, `eot150-blind`, and `eot500-sealed-real`.
- **Composition:**
  - **Total clips:** `1,058` across `1,056` unique conversations (`5,629.1s` / `93.8 min` total audio).
  - **By source stratum:** `lk_accented: 393`, `lk_short: 665`.
  - **By checkpoint category:** `clean_eot: 697`, `single_hold: 349`, `multi_hold: 12`.
- **Explicit scope limitation:** Zero untouched `lk_en` long-form conversations remain in `eot2038-sealed`. Consequently, this blind showdown strictly evaluates **accented and short English turn-taking** (where EOT windows are 3,500 ms). Long-form `lk_en` performance (1,500 ms EOT windows) is reported separately from prior historical splits (`eot400-dev-real`, `eot150-blind`, and `eot500-val`).
- **Historical split classification:** Because failure traces from `eot500-sealed-real` informed the `r8` late hold-gate design (`hold_gate_from_ms: 1500, hold_max_silence_ms: 3000, silence_ms_cap: 1500`), `eot500-sealed-real` is explicitly reclassified as **dev/validation** (`eot500-val`) and is not treated as a blind result.

---

## 3. Runtime & Measurement Protocol

### Kairos TurnNet v2.1 (`100% local, $0 cloud, Apple Silicon CPU`)
- **Hardware:** Remote Mac mini M2 Pro (12 CPU cores, 16-core GPU, 32 GB RAM).
- **Command:**
  - `--workflows w4 --decision turn-net-onnx --turnnet-bundle <frozen r8 bundle> --policy-config pol_phone_r8_gate.json`
  - `--vad silero --stt warm-mlx --stt-model mlx-community/whisper-small.en-mlx --stt-language en --eager-stt`
  - `--replay-mode recorded-latency --prepare-window-ms 300`
  - `KAIROS_ORT_THREADS=6`, ONNX Runtime 1.32.0 CPUExecutionProvider (`MatMulNBits accuracy_level=4`).
- **Honest latency accounting:** `--replay-mode recorded-latency` advances stream time by measured wall-clock inference latency (STT + Silero VAD + TurnNet audio/text/fusion) before evaluating policy commits and prepare windows. Every reported dead-air latency includes real compute time.

### xAI Grok Voice Realtime (`cloud WebSocket API`)
- **Endpoint:** `wss://api.x.ai/v1/realtime` (`turn_detection: {"type": "server_vad"}`, `voice: "Eve"`, `instructions: "Be silent."`, 16 kHz PCM16 streamed in real time via `bench_grok_eot500.py`, `--concurrency 6`).
- **Grading:** Identical Kairos checkpoint grading (`grade_case` in `bench_grok_eot500.py`), measuring dead-air latency from `pause_start_ms` to received server commit timestamp (includes server VAD + network round-trip, matching real production voice-agent latency).
- **Retry & Error Policy:** WebSocket disconnects/timeouts (`error != null`) may be retried up to 3 times via the script's built-in JSONL resume; valid completed clips are never re-run. Any remaining transport errors are reported transparently and evaluated both on the full 1,058 set (treating unresolved errors as failures) and on the jointly-completed subset.

---

## 4. Pre-Registered Endpoints & Statistical Tests

1. **Primary Endpoint A — Pass Rate (Paired Clip Accuracy):**
   - Report overall pass rate (`Kairos` vs `Grok`), exact 2×2 paired contingency table (`both_pass`, `kairos_only`, `grok_only`, `both_fail`), and pass-rate difference `Δ = p_Kairos - p_Grok`.
   - **Superiority test:** Two-sided exact **McNemar test** (`α = 0.05`) plus **95% cluster-bootstrap CI** (10,000 resamples over the `1,056` unique conversations).
   - **Non-inferiority check:** Margin `−3.0 pp` (satisfied if the lower bound of the 95% paired cluster-bootstrap CI exceeds `−3.0 pp`).
2. **Primary Endpoint B — Compute-Inclusive Dead-Air Latency:**
   - Evaluated strictly on **jointly-passed EOT turns** (eliminating survivorship/selection bias from mismatched passes/misses).
   - Report **mean**, **p50 (DA50)**, and **p90** dead-air latency for both systems, paired differences (`Kairos - Grok`), two-sided **paired Wilcoxon signed-rank test**, and 95% cluster-bootstrap CIs.
   - Also report full-set dead-air metrics alongside missed-turn counts.
3. **Secondary Guardrails & Stratum Breakdown:**
   - Missed Turn Rate (target `<= 1.5%` on Kairos).
   - Hold False Cutoff Rate (`HFCR`) and Turn False Cutoff Rate (`TFCR`).
   - Exact per-stratum tables for `lk_accented` (`n = 393`), `lk_short` (`n = 665`), `clean_eot` (`n = 697`), `single_hold` (`n = 349`), and `multi_hold` (`n = 12`).

---

## 5. Historical Validation Baseline (Pre-Showdown Reference Only)

Recorded under identical uncontended `--replay-mode recorded-latency` prior to unsealing `eot1058-blind-final`:

| Split | Kairos `r8` Pass | Kairos DA50 / Mean / p90 | Kairos Miss | Grok Pass | Grok DA50 / Mean / p90 |
|---|---:|---:|---:|---:|---:|
| `eot400-dev-real` (dev) | `368/400 (92.0%)` | `844 / 920 / 1248 ms` | `4` | — | — |
| `eot100` (dev) | `92/100 (92.0%)` | `750 / 767 / 1072 ms` | `3` | — | — |
| `eot150-blind` (prior blind) | `138/150 (92.0%)` | `848 / 876 / 1224 ms` | `1` | `136/150 (90.7%)` | — |
| `eot500-val` (former sealed; now val) | `454/500 (90.8%)` | `822 / 877 / 1184 ms` | `1` | `449/500 (89.8%)` | `820 / 934 / 1288 ms` |
| `mixed` (Ambient preset `amb30`) | `7/7 (100.0%)` | `848 / 824 / 1072 ms` | `0` | — | — |
