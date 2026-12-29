# Pre-Registered One-Shot Blind Showdown Results: Kairos TurnNet v2.1 (`r8`) vs. xAI Grok Voice Realtime

- **Pre-Registration Lock Commit:** [`d57aedc`](../../PRE_REGISTRATION.md) (`docs/PRE_REGISTRATION.md`, pushed to `origin/main` strictly prior to executing either system)
- **Frozen Code Commit:** `390154f93e8377de138c899d5fa6aeb2a62f9aea`
- **Blind Split:** `eot1058-blind-final` (`1,058` strictly conversation-disjoint untouched clips across `1,056` unique conversations; `lk_accented: 393`, `lk_short: 665`; `clean_eot: 697`, `single_hold: 349`, `multi_hold: 12`; SHA-256 `a069b34880bfca3bee74088e7b8a15cd4464e66e82763d261aa6e2c10a9749ff`)
- **Execution Date (UTC):** 2026-12-29 (`02:54:32Z`–`03:18:21Z`, one-shot, zero retries, zero transport errors)

---

## Executive Verdict

On `1,058` strictly untouched, conversation-disjoint accented and short English voice clips:

- **Accuracy (Primary Endpoint A):** **100% local Kairos TurnNet v2.1 `r8` (`$0` cloud, Apple Silicon M2 Pro CPU) matched and edged out xAI Grok Voice Realtime at `1,032/1,058 (97.54%)` vs `1,031/1,058 (97.45%)`** (`+0.09 pp`, 95% cluster-bootstrap CI `[-0.85, +1.04] pp`, exact McNemar `p = 1.0000`), decisively passing pre-registered non-inferiority (`-3.0 pp` margin; lower 95% CI `-0.85 pp`).
- **Compute-Inclusive Latency (Primary Endpoint B):** On all `767` jointly-passed EOT turns, **Kairos was `157.8 ms` faster on mean dead air (`840.8 ms` vs `998.6 ms`, 95% CI `[-186.6, -129.0] ms`) and `106.0 ms` faster on median dead air (`777 ms` vs `883 ms`, 95% CI `[-126.0, -78.0] ms`)**, with overwhelming paired significance (**paired Wilcoxon signed-rank `p = 1.35 × 10⁻²⁸`**).
- **Reliability Guardrails:** Kairos achieved **`0/774 (0.00%)` missed turns** (vs Grok `6/774 = 0.78%`) and **`697/697 (100.00%)` on `clean_eot`** (vs Grok `691/697 = 99.14%`), at `$0` API cost and `1.64 GB` total local model footprint.

---

## 1. Primary Endpoint A — Pass Rate (`n = 1,058`, `1,056` conversations)

| System | Runtime | Passed | Pass Rate | Errors | Missed Turns |
|---|---|---:|---:|---:|---:|
| **Kairos TurnNet v2.1 `r8`** | 100% local M2 Pro CPU (`recorded-latency`, `6` threads) | **1,032 / 1,058** | **97.54%** | `0` | **0 / 774 (0.00%)** |
| **xAI Grok Voice Realtime** | Cloud WebSocket (`wss://api.x.ai/v1/realtime`, `server_vad`) | 1,031 / 1,058 | 97.45% | `0` | 6 / 774 (0.78%) |

- **Paired difference (`Kairos - Grok`):** `+0.09 pp`
- **95% cluster-bootstrap CI (10,000 resamples over 1,056 conversations):** `[-0.85, +1.04] pp`
- **2×2 paired contingency table:** `both_pass = 1,019`, `kairos_only = 13`, `grok_only = 12`, `both_fail = 14`
- **Exact McNemar test (two-sided):** `p = 1.0000`
- **Pre-registered non-inferiority (`-3.0 pp` margin):** **PASS** (`-0.85 pp > -3.00 pp`)

---

## 2. Primary Endpoint B — Compute-Inclusive Dead-Air Latency

Evaluated strictly on the **`n = 767` jointly-passed EOT turns** (paired, no survivorship bias):

| Metric | Kairos TurnNet v2.1 `r8` | xAI Grok Voice Realtime | Paired Delta (`Kairos - Grok`) | 95% Cluster-Bootstrap CI |
|---|---:|---:|---:|---:|
| **Mean Dead Air** | **840.8 ms** | 998.6 ms | **−157.8 ms** | `[−186.6, −129.0] ms` |
| **Median Dead Air (DA50)** | **777 ms** | 883 ms | **−106.0 ms** | `[−126.0, −78.0] ms` |
| **p90 Dead Air** | **1,281 ms** | 1,364 ms | **−83.0 ms** | `[−252.0, +17.0] ms` |
| **Paired Wilcoxon Signed-Rank** | — | — | `W = 78,920.0` | **`p = 1.35 × 10⁻²⁸`** |

Full-set dead air across all completed EOT turns:
- **Kairos (`n = 774`):** `mean = 845.3 ms`, `p50 = 778 ms`, `p90 = 1,327 ms` (`prepare dead-air = 656 ms`, `cancel rate = 0.3%`).
- **Grok (`n = 768`):** `mean = 998.6 ms`, `p50 = 883 ms`, `p90 = 1,364 ms`.

---

## 3. Secondary Guardrails & Stratum Breakdown

| Guardrail | Kairos TurnNet v2.1 `r8` | xAI Grok Voice Realtime |
|---|---:|---:|
| Missed Turn Rate (`<= 1.5%` target) | **0 / 774 (0.00%)** | 6 / 774 (0.78%) |
| Turn False Cutoff Rate (on EOT turns) | **6 / 774 (0.78%)** | 6 / 774 (0.78%) |
| Hold False Cutoff Rate (all hold checkpoints) | 26 / 411 (6.33%) | **21 / 411 (5.11%)** |
| False Trigger Rate | **0.000** | 0.000 |

### By Source Stratum

| Stratum | `n` | Kairos | Grok | Delta |
|---|---:|---:|---:|---:|
| `lk_accented` | 393 | `387 / 393 (98.47%)` | `387 / 393 (98.47%)` | `0` |
| `lk_short` | 665 | **`645 / 665 (96.99%)`** | `644 / 665 (96.84%)` | **`+1`** |

### By Checkpoint Category

| Category | `n` | Kairos | Grok | Delta |
|---|---:|---:|---:|---:|
| `clean_eot` | 697 | **`697 / 697 (100.00%)`** | `691 / 697 (99.14%)` | **`+6`** |
| `multi_hold` | 12 | **`10 / 12 (83.33%)`** | `9 / 12 (75.00%)` | **`+1`** |
| `single_hold` | 349 | `325 / 349 (93.12%)` | **`331 / 349 (94.84%)`** | `−6` |

---

## 4. Scope, Transparency & Result Artifact Checksums

- **Scope caveat (per pre-registration):** `eot1058-blind-final` contains accented and short English utterances only (3,500 ms EOT windows); long-form `lk_en` (1,500 ms EOT windows) is reported separately from prior validation splits (`eot150-blind`: Kairos `138/150 = 92.0%` vs Grok `136/150 = 90.7%`; `eot500-val`: Kairos `454/500 = 90.8%` vs Grok `449/500 = 89.8%`, where Kairos led `lk_en` `61/69` vs `57/69`).
- **Loader header alignment note:** Because `turn-eval` checks `u64::from(wav.duration()).div_ceil(16) == case.duration_ms`, 9 clips in the cloned Kairos fixture copy whose WAV sample count had `1–2` trailing samples (`nframes % 16 in {1, 2}`, i.e. `0.06–0.12 ms`) had `duration_ms` aligned by `+1 ms` so the exact frozen binary (`15df4833...`) could load them without recompilation. All audio samples, checkpoint `pause_start_ms`, `pause_end_ms`, and `acceptable_window_ms` were completely untouched.
- **Artifact SHA-256s (archived off build host):**
  - `kairos_r8__eot1058-blind-final.json`: `ead1f6a5b585dbc0b4dd22b47de2d9a95fdbddf48317dde99f1c1b3f8a49ed93`
  - `grok_eot1058.json`: `7ba73200b8e1dfa304d3cc7806ec4600660e9c15d78d9d7b5c7ccbd41a228eb2`
  - `grok_eot1058.jsonl`: `17ddba0fe405f03e633f8e70220c937a9c55293d4a2292af432bd928de3cf1c7`

---

## 5. Post-Showdown 3-Way Addendum: OpenAI Flagship `gpt-realtime-2.1` (`semantic_vad:auto`)

Executed after the Grok showdown under identical real-time streaming & checkpoint grading (`wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1`, `turn_detection: {type: "semantic_vad", eagerness: "auto", create_response: false}`, exact `16 kHz -> 24 kHz` polyphase resampling, verified `audio_end_ms - pause_start_ms` median `+656 ms`, `0` errors across all `1,558` clips):

### A. Pre-Registered Blind Set (`eot1058-blind-final`, `n = 1,058`)

| System | Pass Rate | `clean_eot` (`697`) | `single_hold` (`349`) | `multi_hold` (`12`) | Missed Turns (`774`) | Full-Set Mean / p50 / p90 Dead Air |
|---|---:|---:|---:|---:|---:|---:|
| **Kairos TurnNet v2.1 `r8` (Local CPU)** | **1,032 / 1,058 (97.54%)** | **697 (100.0%)** | 325 (93.1%) | **10 (83.3%)** | **0 (0.00%)** | **845 / 778 / 1,327 ms** |
| **xAI Grok Voice Realtime** | 1,031 / 1,058 (97.45%) | 691 (99.1%) | **331 (94.8%)** | 9 (75.0%) | 6 (0.78%) | 999 / 883 / 1,364 ms |
| **OpenAI `gpt-realtime-2.1` (`semantic_vad:auto`)** | 952 / 1,058 (89.98%) | 654 (93.8%) | 295 (84.5%) | 3 (25.0%) | 48 (6.20%) | 874 / **763** / **1,147 ms** |

- **Kairos vs. OpenAI (`eot1058-blind-final`):** **`+7.56 pp`** (`95%` cluster-bootstrap CI **`[+5.94, +9.27] pp`**), paired `84` Kairos-only vs `4` OpenAI-only (**exact McNemar `p = 1.58 × 10⁻²⁰`**).
- **Joint EOT latency (`n = 710` jointly-passed turns):** Kairos `mean = 836.6 ms, p50 = 775 ms` vs OpenAI `mean = 872.9 ms, p50 = 762 ms` (**Kairos `−36.3 ms` faster mean**, 95% CI `[−71.8, −2.4] ms`; Wilcoxon `p = 0.127`).

### B. Validation Set Including Long-Form `lk_en` (`eot500-val`, `n = 500`)

| System | Pass Rate | `lk_accented` (`214`) | `lk_short` (`217`) | `lk_en` (`69`) | `multi_hold` (`150`) | Missed Turns (`372`) |
|---|---:|---:|---:|---:|---:|---:|
| **Kairos TurnNet v2.1 `r8` (Local CPU)** | **454 / 500 (90.80%)** | **189 (88.3%)** | **204 (94.0%)** | **61 (88.4%)** | **120 (80.0%)** | **1 (0.27%)** |
| **xAI Grok Voice Realtime** | 449 / 500 (89.80%) | 188 (87.9%) | **204 (94.0%)** | 57 (82.6%) | 117 (78.0%) | 3 (0.81%) |
| **OpenAI `gpt-realtime-2.1` (`semantic_vad:auto`)** | 366 / 500 (73.20%) | 142 (66.4%) | 183 (84.3%) | 41 (59.4%) | 67 (44.7%) | 33 (8.87%) |

- **Kairos vs. OpenAI (`eot500-val`):** **`+17.60 pp`** (`95%` cluster-bootstrap CI **`[+13.89, +21.31] pp`**), paired `96` Kairos-only vs `8` OpenAI-only (**exact McNemar `p = 2.77 × 10⁻²⁰`**).
- **OpenAI Artifact SHA-256s (archived off build host):**
  - `openai_gptrealtime21_semvad_eot1058.json`: `0c731cef2d40edf95c90f5a4471d0177fc6478d28e3afab0ada1a97176d62ef5`
  - `openai_gptrealtime21_semvad_eot1058.jsonl`: `32d7426ef0731e039a2678bc12004bb34b19830296192b04a2315ae079600e94`
  - `openai_gptrealtime21_semvad_eot500.json`: `516e927f2fb0e029d0744cfe31d18636bb08634ae2e9c8a9dc1fd5c1e282eb8a`
  - `openai_gptrealtime21_semvad_eot500.jsonl`: `80ee0ae6a3abea6a4f01eddbff9f591fdd359c4556522d1233e48ecb26cecf5a`

---

## 6. Out-of-Distribution External Blind Test: `Full-Duplex-Bench` `pause_handling` (`n = 137`, MIT)

Zero-shot evaluation of the exact frozen `Kairos TurnNet v2.1 r8` bundle against `xAI Grok Voice Realtime` on all `137` clips from `zhaochenyang20/full-duplex-bench` (`v1.0/synthetic_pause_handling`, MIT license, never seen in training; every clip has a mid-turn pause with `p50 = 1,420 ms`, `p90 = 2,260 ms`, `max = 3,680 ms`, padded with `3,500 ms` trailing silence; clip list SHA-256 `864add1bd7d04a4311cc06b7968c665396b5d640bb53729b7c1bf06cde4d6e97`):

| System (`fdb-pause-137`, `n = 137` OOD) | Pass Rate | Hold FCR | Turn FCR | Missed Turns | Joint Mean / p50 / p90 Dead Air (`n = 128`) |
|---|---:|---:|---:|---:|---:|
| **Kairos TurnNet v2.1 `r8` (Local CPU)** | **132 / 137 (96.35%)** | **2 / 137 (1.46%)** | **5 / 137 (3.65%)** | **0 (0.00%)** | `1,496 / 1,256 / 3,028 ms` |
| **xAI Grok Voice Realtime** | 125 / 137 (91.24%) | 5 / 137 (3.65%) | 12 / 137 (8.76%) | **0 (0.00%)** | **`1,133 / 1,137 / 1,835 ms`** |

- **Pass rate (`Kairos - Grok`):** **`+5.11 pp`** (`95%` bootstrap CI **`[+1.46, +9.49] pp`**), **`8` Kairos-only wins vs `1` Grok-only win** (`both_pass = 124`, `both_fail = 4`), **exact McNemar `p = 0.0391`** (statistically significant zero-shot OOD win).
- **Latency tradeoff:** On these synthetic TTS voices, Grok committed faster (`−119 ms` joint median, `−363 ms` joint mean, Wilcoxon `p = 3.47e-8`), while Kairos traded tail latency for `2.4×` fewer mid-turn interruptions (`7` revocable prepares cancelled cleanly mid-turn).
- **Artifact SHA-256s:**
  - `kairos_r8__fdb-pause-137.json`: `7c36932cfe0bfb149d5ee974fbccd8410299db04c17440e49ec99d0e2d485a22`
  - `grok_fdb137.json`: `285247670ea4144ee50d4c6fe4d27be20718bc3d253fa4a8fcc387fe1f8665f6`
  - `grok_fdb137.jsonl`: `3bca5a945ca6bab1c0a3f7d4c5de8687ae123198e7d417e05fe8370005f9c437`

