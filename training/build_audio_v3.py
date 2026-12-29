#!/usr/bin/env python3
"""
Kairos Audio v1 — Commercial-Clean 3-Class (RESPOND / WAIT / IGNORE) Local Audio Judge
Training, Personalization & Q8 ONNX Export Pipeline (Apple M2 Pro MPS)

Our own Kairos replacement for Pipecat's SmartTurn v3.2, outputting Spec-09 `Factored2`
logits `[z_ign, z_eot]` (`ignore_index: 0, respond_index: 1`) for `LocalOnnxAudioDecision`.

Design invariants:
1. Bit-for-Bit Rust-Parity `log_mel_rust_exact(pcm_i16)` (`[80, 800]` float32):
   - Mirrors `crates/turn-adapters/src/onnx/features.rs::log_mel()` identically:
     tail 128000 samples (8.0 s @ 16 kHz), left zero-pad, `s / 32768.0`, z-norm with exact
     `-60 dBFS` silence guard (`std = 1e-3 if var + mean^2 < 1e-6 else sqrt(var + 1e-7)`),
     centered STFT (`n_fft=400, hop=160, 800 frames`, reflection pad `(160*t+k).abs_diff(200)`
     clamped by `2*N-2-idx`, periodic Hann `0.5 - 0.5*cos(2*pi*k/400)`), Slaney 80-bin mel
     filterbank (`201` FFT bins @ 40 Hz, area norm `2/(e[2]-e[0])`), `log10(max(p, 1e-10))`,
     dynamic-range floor `max - 8.0`, and `(v + 4.0) / 4.0`.
2. 100% Commercial-Clean Real Audio Corpus (Apache-2.0 / MIT / BSD / CC-BY-4.0 ONLY):
   - ZERO TTS (`synthetic == False` strictly enforced), ZERO NC data, ZERO eval holdouts
     (never touches WearVox, Krisp, TurnBench, CANDOR, eot100, eot150-blind, or
     `pipecat-ai/smart-turn-data-v3.2-test`).
   - Active Speech (`label_ign=0, mask_eot=1`):
     * `pipecat-ai/smart-turn-data-v3.2-train` real human clips (`synthetic == False`:
       `liva_1`, `midcentury_1`, `human_5`, `human_convcollector_1`, `mundo_1`).
     * `amaai-lab/DisfluencySpeech` (CC-BY-4.0) complete utterances + mid-turn silence cuts.
     * Symmetric light background noise augmentation (35% of active train clips mixed with
       `RIRS_NOISES` room/point-source noise at SNR 10-25 dB + light gain jitter) so the
       model NEVER shortcuts "any background noise == IGNORE".
   - Acoustic IGNORE (`label_ign=1, label_eot=0, mask_eot=0`, ~25% of Stage-2 batches):
     * ~45% Real Far-Field Room-Mic Speech: `edinburghcstr/ami` `sdm/train-*.parquet`
       (CC-BY-4.0, strictly meeting-disjoint across train/dev_model/dev_calib).
     * ~25% Real RIR-Convolved Far-Field Bystander Speech: `edinburghcstr/ami` `ihm`
       (meeting-disjoint with SDM) convolved with `RIRS_NOISES` medium/large/real RIRs.
     * ~30% Real Non-Speech / Ambient / Noise / Silence: `RIRS_NOISES/pointsource_noises`
       (file-disjoint across splits) + pure / low-hiss silence (`-90` to `-62 dBFS`).
3. First-Class Pluggable External / User Dataset Support (`--extra-dataset`) & Personalization
   (`--fine-tune-from`):
   - Standard JSONL manifest schema (one JSON object per line):
     ```json
     {"audio_path": "clips/user_01.wav", "label_eot": 1, "label_ign": 0, "mask_eot": 1, "group": "speaker_ryan", "speaker_id": "ryan", "split": "train", "weight": 2.0}
     ```
     * Relative `audio_path` resolves against the JSONL file's parent directory.
     * Any sample rate / channel count is automatically downmixed to mono & resampled to
       16 kHz via `scipy.signal.resample_poly`.
     * `split` defaults to deterministic `assign_split(group)` (84/8/8); `mask_eot` defaults
       to `1 - label_ign`; `weight` defaults to `1.0`.
   - `--fine-tune-from <stage2_ckpt.pt>` runs fast low-LR KL-anchored personalization on
     `--extra-dataset` + base replay buffer and re-exports calibrated Q8 ONNX.
4. Two-Stage `Factored2` Whisper Models (`openai/whisper-tiny`, `whisper-base` & `whisper-small`, MIT):
   - Whisper encoder (`conv1 -> GELU -> conv2 -> GELU + embed_positions[:400] -> layers -> LN`)
     -> `[mean_pool, attn_pool, last_1s_pool]` (`3*d`) -> `LayerNorm(3*d)`
     -> `eot_head: Linear(3*d, 1)` & `ign_head: Linear(3*d, d//2) -> GELU -> Linear(d//2, 1)`
     -> `"logits"` `[B, 2] = [z_ign, z_eot]`.
   - Stage 1 (binary EOT) -> Stage 2A (frozen-encoder `ign_head` warmup, 0.0000 drift)
     -> Stage 2B (joint low-LR + Bernoulli KL anchor `kl_weight=1.0`, strict `<= 0.015` EOT
     drift gate with automatic Stage 2A fallback) -> FP32 ONNX (opset 17) -> QInt8 ONNX
     -> direct Q8 independent Platt calibration -> `audio_manifest.json` + 20-WAV `parity_fixture.json`.

Example commands:
  # Offline self-test (log_mel parity, manifest/parity schemas, --extra-dataset loader, Platt math)
  python3 training/build_audio_v1.py --self-test

  # Fast Whisper-tiny ONNX + Q8 export smoke test (~10s)
  python3 training/build_audio_v1.py --smoke-test --models tiny

  # Full training + Q8 ONNX export (tiny & base) on Apple Silicon
  python3 training/build_audio_v1.py --models tiny base

  # Larger Whisper-small backbone (opt-in; not in the default --models set)
  python3 training/build_audio_v1.py --models small

  # Full training with an extra external/user dataset
  python3 training/build_audio_v1.py --models tiny --extra-dataset /path/to/my_clips/manifest.jsonl

  # Fast speaker/room personalization from a trained Stage-2 checkpoint
  python3 training/build_audio_v1.py --fine-tune-from ~/kairos-train/checkpoints_audio_v3/kairos-audio-tiny-v3_stage2.pt \
      --extra-dataset /path/to/ryan_clips/manifest.jsonl --output-name kairos-audio-tiny-v3-ryan
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import io
import json
import math
import os
import random
import tempfile
import time
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfiltfilt

try:
    import soundfile as sf
except ImportError:  # Allow offline --self-test without soundfile using stdlib wave
    sf = None


# ---------------------------------------------------------------------------
# Constants, Paths & Safety Guards
# ---------------------------------------------------------------------------

ROOT = Path(os.path.expanduser("~/kairos-train"))
AUDIO_DATA_DIR = ROOT / "data" / "audio"
RIRS_DIR = AUDIO_DATA_DIR / "RIRS_NOISES"
CACHE_DIR = AUDIO_DATA_DIR / "cache_v1"
BUNDLE_DIR = ROOT / "bundles"
CKPT_DIR = ROOT / "checkpoints_audio_v3"

SAMPLE_RATE = 16000
WINDOW_MS = 8000
WINDOW_SAMPLES = 128000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80
N_FRAMES = 800
LAST_1S_ENC_FRAMES = 50  # 400 encoder frames cover 8.0s => 50 frames = 1.0s

FORBIDDEN_HOLDOUT_TOKENS = (
    "wearvox",
    "krisp",
    "turnbench",
    "candor",
    "eot100",
    "eot150",
    "smart-turn-data-v3.2-test",
)

TTS_DATASET_PREFIXES = (
    "chirp3",
    "rime",
    "orpheus",
    "kokoro",
    "cartesia",
    "eleven",
    "openai",
    "tts",
)


def assert_not_holdout(identifier: str) -> None:
    low = identifier.lower()
    for tok in FORBIDDEN_HOLDOUT_TOKENS:
        if tok in low:
            raise ValueError(f"Refusing to load eval-only holdout dataset/path: {identifier!r} (matched {tok!r})")


def assign_split(group_key: str) -> str:
    """Deterministic group-disjoint 84 / 8 / 8 split matching v5."""
    b = int(hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if b < 84:
        return "train"
    if b < 92:
        return "dev_model"
    return "dev_calib"


def stable_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


# ---------------------------------------------------------------------------
# Exact Rust-Parity log_mel_rust_exact()
# Mirrors crates/turn-adapters/src/onnx/features.rs line-by-line
# ---------------------------------------------------------------------------

def _build_rust_periodic_hann() -> np.ndarray:
    """Exact mirror of `0.5 - 0.5 * (-TAU * k / 400.0).cos()` in features.rs."""
    k = np.arange(N_FFT, dtype=np.float32)
    angles = np.float32(-2.0 * math.pi) * k / np.float32(N_FFT)
    return (np.float32(0.5) - np.float32(0.5) * np.cos(angles)).astype(np.float32)


def _build_rust_slaney_filterbank() -> np.ndarray:
    """Exact mirror of `features.rs::filters()` (80 Slaney mel bins x 201 FFT bins @ 40 Hz)."""
    step = np.float32(math.log(6.4) / 27.0)
    max_mel = np.float32(15.0 + math.log(8.0) / float(step))
    edges = np.empty(N_MELS + 2, dtype=np.float32)
    for i in range(N_MELS + 2):
        mel = np.float32(i) * max_mel / np.float32(N_MELS + 1)
        if float(mel) < 15.0:
            edges[i] = mel * np.float32(1000.0) / np.float32(15.0)
        else:
            edges[i] = np.float32(1000.0) * np.exp((mel - np.float32(15.0)) * step)

    freqs = np.float32(40.0) * np.arange(N_FFT // 2 + 1, dtype=np.float32)  # [201]
    fb = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
    for m in range(N_MELS):
        e0, e1, e2 = edges[m], edges[m + 1], edges[m + 2]
        left = (freqs - e0) / (e1 - e0)
        right = (e2 - freqs) / (e2 - e1)
        w = np.minimum(left, right)
        norm = np.float32(2.0) / (e2 - e0)
        fb[m] = np.where(w > np.float32(0.0), w * norm, np.float32(0.0)).astype(np.float32)
    return fb


_HANN_WIN = _build_rust_periodic_hann()          # [400] float32
_SLANEY_MEL_FB = _build_rust_slaney_filterbank() # [80, 201] float32


def log_mel_rust_exact(pcm_i16: np.ndarray) -> np.ndarray:
    """
    Bit-for-bit Rust-parity Whisper log-mel spectrogram matching
    `crates/turn-adapters/src/onnx/features.rs::log_mel()`.

    Args:
        pcm_i16: 1-D int16 PCM array at 16 kHz.
    Returns:
        Contiguous float32 ndarray of shape `(80, 800)`.
    """
    pcm = np.asarray(pcm_i16, dtype=np.int16).reshape(-1)
    n = WINDOW_SAMPLES
    tail = pcm[-n:] if pcm.shape[0] > n else pcm

    x = np.zeros(n, dtype=np.float32)
    if tail.shape[0] > 0:
        x[n - tail.shape[0] :] = tail.astype(np.float32) / np.float32(32768.0)

    # Exact z-norm with -60 dBFS silence guard (RMS^2 = variance + mean^2 < 1e-6)
    mean = np.float32(np.sum(x, dtype=np.float64) / float(n))
    diff = x - mean
    variance = np.float32(np.sum(diff.astype(np.float64) ** 2, dtype=np.float64) / float(n))
    rms2 = float(variance) + float(mean) * float(mean)
    if rms2 < 1e-6:
        std = np.float32(1e-3)
    else:
        std = np.float32(math.sqrt(float(variance) + 1e-7))
    x = ((x - mean) / std).astype(np.float32)

    # Centered STFT reflection padding matching:
    #   index = (160*t + k).abs_diff(200);
    #   index = if index >= N { 2*N - 2 - index } else { index };
    half = N_FFT // 2  # 200
    x_pad = np.empty(n + N_FFT, dtype=np.float32)
    x_pad[:half] = x[half:0:-1]
    x_pad[half : half + n] = x
    x_pad[half + n :] = x[n - 2 : n - 2 - half : -1]

    # Zero-copy strided frame view: [800, 400] at hop 160
    s0 = x_pad.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(N_FRAMES, N_FFT),
        strides=(HOP_LENGTH * s0, s0),
    )
    windowed = frames * _HANN_WIN[None, :]  # [800, 400] float32

    # Unnormalized forward DFT matching Rust mixed-radix FFT
    spec = np.fft.rfft(windowed, n=N_FFT, axis=1)  # [800, 201] complex128
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)  # [800, 201]

    mel_power = _SLANEY_MEL_FB @ power.T  # [80, 800] float32
    log_spec = np.log10(np.maximum(mel_power, np.float32(1e-10))).astype(np.float32)
    floor = np.float32(float(np.max(log_spec)) - 8.0)
    features = (np.maximum(log_spec, floor) + np.float32(4.0)) / np.float32(4.0)
    return np.ascontiguousarray(features, dtype=np.float32)


# ---------------------------------------------------------------------------
# Audio Decoding, Resampling, WAV I/O & Acoustic Augmentations
# ---------------------------------------------------------------------------

def _resample_f32_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    if sr != SAMPLE_RATE and audio.size > 0:
        g = math.gcd(SAMPLE_RATE, int(sr))
        up = SAMPLE_RATE // g
        down = int(sr) // g
        audio = resample_poly(audio, up, down).astype(np.float32)
    return audio


def f32_to_i16(audio: np.ndarray) -> np.ndarray:
    clipped = np.clip(audio, -1.0, 1.0)
    return np.clip(np.round(clipped * 32767.0), -32768, 32767).astype(np.int16)


def decode_audio_to_i16_16k(source: bytes | str | Path) -> np.ndarray:
    """
    Decode WAV/FLAC/OGG/etc. from bytes or file path into 16 kHz mono int16 PCM.
    Preserves exact int16 samples when input is already 16 kHz mono PCM_16.
    """
    if sf is not None:
        bio = io.BytesIO(source) if isinstance(source, (bytes, bytearray, memoryview)) else source
        info = sf.info(bio)
        if isinstance(source, (bytes, bytearray, memoryview)):
            bio.seek(0)
        if info.samplerate == SAMPLE_RATE and info.channels == 1 and info.subtype == "PCM_16":
            data, _ = sf.read(bio, dtype="int16", always_2d=False)
            return np.ascontiguousarray(data, dtype=np.int16).reshape(-1)
        data, sr = sf.read(bio, dtype="float32", always_2d=False)
        return f32_to_i16(_resample_f32_to_16k(data, int(sr)))

    # Fallback using stdlib wave (supports uncompressed PCM WAV for offline --self-test)
    wf_src = io.BytesIO(source) if isinstance(source, (bytes, bytearray, memoryview)) else str(source)
    with wave.open(wf_src, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"wave fallback only supports 16-bit PCM WAV (got sampwidth={sw}); install soundfile.")
    arr = np.frombuffer(raw, dtype=np.int16)
    if sr == SAMPLE_RATE and ch == 1:
        return np.ascontiguousarray(arr, dtype=np.int16)
    if ch > 1:
        arr = arr.reshape(-1, ch)
    f32 = arr.astype(np.float32) / 32768.0
    return f32_to_i16(_resample_f32_to_16k(f32, sr))


def decode_audio_to_f32_16k(source: bytes | str | Path) -> np.ndarray:
    return decode_audio_to_i16_16k(source).astype(np.float32) / np.float32(32768.0)


def write_wav_i16_16k(path: Path, pcm_i16: np.ndarray) -> None:
    """Write standard 16 kHz mono 16-bit PCM WAV file."""
    pcm = np.ascontiguousarray(np.asarray(pcm_i16, dtype=np.int16).reshape(-1))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def _active_speech_rms(audio_f32: np.ndarray) -> float:
    if audio_f32.size == 0:
        return 0.0
    frame = 320  # 20 ms
    n_f = audio_f32.size // frame
    if n_f == 0:
        return float(np.sqrt(np.mean(audio_f32 * audio_f32) + 1e-12))
    trimmed = audio_f32[: n_f * frame].reshape(n_f, frame)
    rms_f = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    thresh = max(float(np.max(rms_f)) * 0.15, 0.0056)  # ~ -45 dBFS
    active = rms_f[rms_f >= thresh]
    if active.size == 0:
        return float(np.sqrt(np.mean(audio_f32 * audio_f32) + 1e-12))
    return float(np.sqrt(np.mean(active * active)))


def crop_or_loop(audio: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    if audio.size == 0:
        return np.zeros(length, dtype=audio.dtype)
    if audio.size >= length:
        start = int(rng.integers(0, audio.size - length + 1))
        return audio[start : start + length]
    reps = (length + audio.size - 1) // audio.size
    tiled = np.tile(audio, reps)
    start = int(rng.integers(0, tiled.size - length + 1))
    return tiled[start : start + length]


def mix_at_snr(
    speech_i16: np.ndarray,
    noise_i16: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mix background noise into speech at exact SNR (dB) measured over active speech RMS."""
    if speech_i16.size == 0 or noise_i16.size == 0:
        return speech_i16
    s = speech_i16.astype(np.float32) / 32768.0
    n_seg = crop_or_loop(noise_i16, s.size, rng).astype(np.float32) / 32768.0
    s_rms = _active_speech_rms(s)
    n_rms = float(np.sqrt(np.mean(n_seg * n_seg) + 1e-12))
    if s_rms < 1e-4 or n_rms < 1e-6:
        return speech_i16
    target_n_rms = s_rms / (10.0 ** (snr_db / 20.0))
    mixed = s + n_seg * (target_n_rms / n_rms)
    return f32_to_i16(mixed)


_AMI_V7_DIR = ROOT / "data" / "ami_holds_v7"
if (_AMI_V7_DIR / "audio_manifest_v7.jsonl").exists() and (_AMI_V7_DIR / "audio_pcm16.bin").exists():
    AMI_HOLDS_DIR = _AMI_V7_DIR
    AMI_HOLDS_PCM = AMI_HOLDS_DIR / "audio_pcm16.bin"
    AMI_HOLDS_MANIFEST = AMI_HOLDS_DIR / "audio_manifest_v7.jsonl"
else:
    AMI_HOLDS_DIR = ROOT / "data" / "ami_holds_v6"
    AMI_HOLDS_PCM = AMI_HOLDS_DIR / "audio_pcm16.bin"
    AMI_HOLDS_MANIFEST = AMI_HOLDS_DIR / "audio_manifest_v6.jsonl"


def append_symmetric_trailing_silence(
    pcm_i16: np.ndarray,
    rng: np.random.Generator,
    target_ms: int | None = None,
    min_ms: int = 150,
    max_ms: int = 1800,
) -> np.ndarray:
    """Append symmetric low-level room-tone silence [min_ms..max_ms] to BOTH holds and turns
    so the audio encoder cannot shortcut on fixed 450ms synthetic silence."""
    s = pcm_i16.astype(np.float32) / 32768.0
    if target_ms is not None:
        lo = max(min_ms, target_ms - 200)
        hi = min(max_ms, target_ms + 200)
        pad_ms = int(rng.integers(lo, max(lo + 1, hi + 1)))
    else:
        pad_ms = int(rng.integers(min_ms, max_ms + 1))
    pad_len = int(round(pad_ms * SAMPLE_RATE / 1000.0))
    if pad_len > 0:
        hiss_amp = 10.0 ** (float(rng.uniform(-76.0, -56.0)) / 20.0)
        pad = rng.normal(0.0, hiss_amp, size=pad_len).astype(np.float32)
        s = np.concatenate([s, pad])
    return f32_to_i16(s[-WINDOW_SAMPLES:])


def load_ami_real_holds(
    manifest_path: Path = AMI_HOLDS_MANIFEST,
    pcm_path: Path = AMI_HOLDS_PCM,
) -> tuple[np.memmap | None, dict[str, list[dict[str, Any]]]]:
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev_model": [], "dev_calib": []}
    if not manifest_path.exists() or not pcm_path.exists():
        return None, splits
    mm = np.memmap(pcm_path, dtype="<i2", mode="r")
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sp = r["split"]
            if sp in splits:
                r["use_ami_holds_mmap"] = True
                r.setdefault("source", r["kind"])
                splits[sp].append(r)
    tr_n, dm_n, dc_n = len(splits["train"]), len(splits["dev_model"]), len(splits["dev_calib"])
    print(f"  [AMI Real Holds v6] train={tr_n} dev_model={dm_n} dev_calib={dc_n}", flush=True)
    return mm, splits


def apply_light_gain_and_pad(pcm_i16: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply light random gain (-6 to +4 dB) and optional tiny trailing low-level silence (0..250 ms)."""
    s = pcm_i16.astype(np.float32) / 32768.0
    gain_db = float(rng.uniform(-6.0, 4.0))
    s = s * (10.0 ** (gain_db / 20.0))
    if rng.random() < 0.35:
        pad_len = int(rng.integers(0, int(0.25 * SAMPLE_RATE)))
        if pad_len > 0:
            hiss_amp = 10.0 ** (float(rng.uniform(-78.0, -64.0)) / 20.0)
            pad = rng.normal(0.0, hiss_amp, size=pad_len).astype(np.float32)
            s = np.concatenate([s, pad])
    return f32_to_i16(s[-WINDOW_SAMPLES:])


def apply_telephony_bandlimit(pcm_i16: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Simulate 8 kHz narrowband telephony / Bluetooth HFP / phone-codec band-limiting
    (200-350 Hz high-pass, 3200-3850 Hz low-pass, optional 8 kHz decimation/upsampling
    and G.711 mu-law quantization) so `z_ign` never mistakes muffled phone calls for
    far-field background speech.
    """
    if pcm_i16.size < 128:
        return pcm_i16
    s = pcm_i16.astype(np.float32) / 32768.0
    orig_len = s.size

    # Half the time perform exact 16k -> 8k -> 16k resampling matching upsampled PSTN/SIP audio
    if rng.random() < 0.55:
        s8 = resample_poly(s, 1, 2).astype(np.float32)
        s = resample_poly(s8, 2, 1).astype(np.float32)
        if s.size > orig_len:
            s = s[:orig_len]
        elif s.size < orig_len:
            s = np.pad(s, (0, orig_len - s.size))

    lo_hz = float(rng.uniform(180.0, 340.0))
    hi_hz = float(rng.uniform(3250.0, 3850.0))
    sos = butter(4, [lo_hz, hi_hz], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    try:
        s = sosfiltfilt(sos, s).astype(np.float32)
    except ValueError:
        pass

    # Optional G.711 mu-law 8-bit companding noise (50% of telephony clips)
    if rng.random() < 0.50:
        mu = 255.0
        clipped = np.clip(s, -1.0, 1.0)
        comp = np.sign(clipped) * np.log1p(mu * np.abs(clipped)) / math.log1p(mu)
        q = np.round((comp + 1.0) * 127.5) / 127.5 - 1.0
        s = (np.sign(q) * (1.0 / mu) * ((1.0 + mu) ** np.abs(q) - 1.0)).astype(np.float32)

    return f32_to_i16(s[-WINDOW_SAMPLES:])


def convolve_with_rir(
    speech_i16: np.ndarray,
    rir_f32: np.ndarray,
    target_dbfs: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Convolve close-mic speech with a real/simulated medium-or-large room impulse response."""
    if speech_i16.size == 0 or rir_f32.size == 0:
        return speech_i16
    s = speech_i16.astype(np.float32) / 32768.0
    r = rir_f32.astype(np.float32)
    r_norm = float(np.sqrt(np.sum(r * r) + 1e-12))
    if r_norm < 1e-8:
        return speech_i16
    r = r / r_norm
    peak_idx = int(np.argmax(np.abs(r)))
    conv = fftconvolve(s, r, mode="full").astype(np.float32)
    # Trim pre-direct-path delay while preserving up to 0.45s reverberant tail
    end_idx = min(conv.size, peak_idx + s.size + int(0.45 * SAMPLE_RATE))
    conv = conv[peak_idx:end_idx]
    rms = _active_speech_rms(conv)
    if rms > 1e-6:
        target_rms = 10.0 ** (target_dbfs / 20.0)
        conv = conv * (target_rms / rms)
    # Cap peak softly so distant speech doesn't hard-clip
    peak = float(np.max(np.abs(conv))) if conv.size else 0.0
    if peak > 0.95:
        conv = conv * (0.95 / peak)
    return f32_to_i16(conv[-WINDOW_SAMPLES:])


def trim_to_voiced_end(pcm_i16: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Trim trailing studio silence past active speech end and apply the exact same 8 ms
    fade-out used by `make_disfluency_midturn_cut` so complete and mid-cut clips share an
    identical boundary profile before symmetric trailing silence is appended. Also applies
    optional random leading-edge crop on longer clips so `disfl_complete` duration matches
    `disfl_midcut` (killing the clip-length shortcut while preserving end-of-turn prosody)."""
    if pcm_i16.size < int(0.5 * SAMPLE_RATE):
        return pcm_i16
    s = pcm_i16.astype(np.float32) / 32768.0
    frame = 320  # 20 ms
    n_f = s.size // frame
    if n_f < 5:
        return pcm_i16
    rms = np.sqrt(np.mean(s[: n_f * frame].reshape(n_f, frame) ** 2, axis=1) + 1e-12)
    thresh = max(float(np.max(rms)) * 0.12, 0.005)
    voiced = np.where(rms >= thresh)[0]
    if voiced.size == 0:
        return pcm_i16
    end_sample = min(s.size, int(voiced[-1] + 2) * frame)
    out = s[:end_sample].copy()
    if rng is not None and out.size > int(2.2 * SAMPLE_RATE):
        # Keep trailing 45%-85% so complete utterances match mid-cut duration distribution
        keep = max(int(1.2 * SAMPLE_RATE), int(out.size * float(rng.uniform(0.45, 0.85))))
        out = out[-keep:]
    fade = min(128, out.size)
    if fade > 4:
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return f32_to_i16(out[-WINDOW_SAMPLES:])


def make_disfluency_midturn_cut(pcm_i16: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Create a realistic incomplete mid-turn cut from a human disfluent utterance.
    Finds active speech span, cuts cleanly between 35%-78% (favoring local hesitation/pause
    dips when present), and applies an 8 ms fade-out matching `trim_to_voiced_end`.
    Trailing silence is appended symmetrically downstream in `render_item_pcm`.
    """
    if pcm_i16.size < int(0.8 * SAMPLE_RATE):
        return pcm_i16
    s = pcm_i16.astype(np.float32) / 32768.0
    frame = 320  # 20 ms
    n_f = s.size // frame
    rms = np.sqrt(np.mean(s[: n_f * frame].reshape(n_f, frame) ** 2, axis=1) + 1e-12)
    thresh = max(float(np.max(rms)) * 0.12, 0.005)
    voiced = np.where(rms >= thresh)[0]
    if voiced.size < 15:
        cut_sample = int(s.size * float(rng.uniform(0.40, 0.72)))
    else:
        v_start, v_end = int(voiced[0]), int(voiced[-1])
        span = max(v_end - v_start, 10)
        lo = v_start + int(span * 0.35)
        hi = v_start + int(span * 0.78)
        if hi <= lo + 2:
            cut_frame = lo
        else:
            # Prefer a local low-energy hesitation pause inside [lo, hi] half the time
            window_rms = rms[lo:hi]
            low_frames = np.where(window_rms < thresh * 1.3)[0]
            if low_frames.size > 0 and rng.random() < 0.65:
                cut_frame = lo + int(rng.choice(low_frames))
            else:
                cut_frame = int(rng.integers(lo, hi))
        cut_sample = min(s.size, max(int(0.45 * SAMPLE_RATE), cut_frame * frame))

    cut_audio = s[:cut_sample].copy()
    # Tiny 8 ms fade-out matching trim_to_voiced_end (no artificial click, no asymmetric hiss tail)
    fade = min(128, cut_audio.size)
    if fade > 4:
        cut_audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return f32_to_i16(cut_audio[-WINDOW_SAMPLES:])


def generate_silence_or_hiss(rng: np.random.Generator) -> np.ndarray:
    """Generate 1.5-8.0 s of pure silence or realistic low-level mic hiss (-90 to -62 dBFS)."""
    dur = int(rng.integers(int(1.5 * SAMPLE_RATE), WINDOW_SAMPLES + 1))
    mode = rng.random()
    if mode < 0.25:
        return np.zeros(dur, dtype=np.int16)
    dbfs = float(rng.uniform(-90.0, -62.0))
    amp = 10.0 ** (dbfs / 20.0)
    noise = rng.normal(0.0, amp, size=dur).astype(np.float32)
    if mode >= 0.60:
        # Simple 1-pole low-pass for realistic warm/pink mic floor
        alpha = float(rng.uniform(0.15, 0.65))
        out = np.empty_like(noise)
        acc = 0.0
        for i in range(0, dur, 256):
            blk = noise[i : i + 256]
            out[i : i + 256] = alpha * blk + (1.0 - alpha) * acc
            acc = float(out[min(i + 255, dur - 1)])
        # Re-normalize to target dBFS
        cur = float(np.sqrt(np.mean(out * out) + 1e-12))
        noise = out * (amp / cur)
    return f32_to_i16(noise)


# ---------------------------------------------------------------------------
# Pluggable External / User Dataset Loader (--extra-dataset)
# ---------------------------------------------------------------------------

def load_extra_datasets(manifest_paths: list[str]) -> dict[str, list[dict[str, Any]]]:
    """
    Load one or more external/user audio JSONL manifests.

    Line format:
      {
        "audio_path": "clips/user_01.wav",  # relative to manifest parent dir, or absolute
        "label_eot": 1,                     # 0 or 1 (optional when label_ign == 1)
        "label_ign": 0,                     # 0 or 1 (default 0)
        "mask_eot": 1,                      # optional, defaults to 1 - label_ign
        "group": "speaker_ryan",            # optional, defaults to speaker_id or path
        "speaker_id": "ryan",               # optional
        "split": "train",                   # optional, defaults to assign_split(group)
        "weight": 2.0                       # optional sampling weight > 0 (default 1.0)
      }
    """
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev_model": [], "dev_calib": []}
    for mpath_str in manifest_paths:
        assert_not_holdout(mpath_str)
        mpath = Path(mpath_str).expanduser().resolve()
        if not mpath.is_file():
            raise FileNotFoundError(f"--extra-dataset manifest not found: {mpath}")
        parent = mpath.parent
        stem = mpath.stem
        loaded = 0
        with open(mpath, "r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                obj = json.loads(line)
                if "audio_path" not in obj:
                    raise ValueError(f"{mpath}:{line_no} missing required field 'audio_path'")
                ap = Path(obj["audio_path"])
                if not ap.is_absolute():
                    ap = (parent / ap).resolve()
                if not ap.is_file():
                    raise FileNotFoundError(f"{mpath}:{line_no} audio_path not found: {ap}")
                assert_not_holdout(str(ap))

                label_ign = int(obj.get("label_ign", 0))
                if label_ign not in (0, 1):
                    raise ValueError(f"{mpath}:{line_no} label_ign must be 0 or 1, got {label_ign}")
                if "label_eot" in obj:
                    label_eot = int(obj["label_eot"])
                elif "label" in obj:
                    lbl = str(obj["label"]).strip().lower()
                    if lbl in ("complete", "respond", "eot", "1"):
                        label_eot = 1
                    elif lbl in ("incomplete", "wait", "hold", "0"):
                        label_eot = 0
                    elif lbl == "ignore":
                        label_ign = 1
                        label_eot = 0
                    else:
                        raise ValueError(f"{mpath}:{line_no} unrecognized label {obj['label']!r}")
                elif label_ign == 1:
                    label_eot = 0
                else:
                    raise ValueError(f"{mpath}:{line_no} missing required 'label_eot' or 'label' field")
                if label_eot not in (0, 1):
                    raise ValueError(f"{mpath}:{line_no} label_eot must be 0 or 1, got {label_eot}")
                mask_eot = int(obj.get("mask_eot", 1 - label_ign))
                if mask_eot not in (0, 1):
                    raise ValueError(f"{mpath}:{line_no} mask_eot must be 0 or 1, got {mask_eot}")
                if label_ign == 1:
                    mask_eot = 0
                    label_eot = 0

                speaker_id = obj.get("speaker_id")
                group = str(obj.get("group") or (f"spk:{speaker_id}" if speaker_id else f"extra:{stem}:{obj['audio_path']}"))
                sp = str(obj.get("split") or assign_split(group))
                if sp not in splits:
                    raise ValueError(f"{mpath}:{line_no} invalid split {sp!r}; expected train|dev_model|dev_calib")
                weight = float(obj.get("weight", 1.0))
                if not (math.isfinite(weight) and weight > 0.0):
                    raise ValueError(f"{mpath}:{line_no} invalid weight {weight}")

                splits[sp].append({
                    "uid": f"extra:{stem}:{line_no}",
                    "source": f"extra:{stem}",
                    "kind": "extra_file",
                    "audio_path": str(ap),
                    "label_eot": label_eot,
                    "label_ign": label_ign,
                    "mask_eot": mask_eot,
                    "group": group,
                    "speaker_id": speaker_id,
                    "split": sp,
                    "weight": weight,
                })
                loaded += 1
        eot1 = sum(1 for sp_rows in splits.values() for r in sp_rows if r["source"] == f"extra:{stem}" and r["label_ign"] == 0 and r["label_eot"] == 1)
        eot0 = sum(1 for sp_rows in splits.values() for r in sp_rows if r["source"] == f"extra:{stem}" and r["label_ign"] == 0 and r["label_eot"] == 0)
        ign1 = sum(1 for sp_rows in splits.values() for r in sp_rows if r["source"] == f"extra:{stem}" and r["label_ign"] == 1)
        print(f"Loaded --extra-dataset {mpath}: {loaded} rows (eot1={eot1}, eot0={eot0}, ign={ign1})", flush=True)
    return splits


# ---------------------------------------------------------------------------
# RIRS_NOISES Discovery (Apache-2.0) — Strictly File-Disjoint Splits
# ---------------------------------------------------------------------------

def discover_rirs_noises(rirs_dir: Path = RIRS_DIR) -> dict[str, dict[str, list[str]]]:
    """
    Scan `RIRS_NOISES` for:
      - `rirs`: mediumroom + largeroom simulated RIRs + real RIR impulse files
      - `pointsource_noises`: point-source ambient noises (doors, footsteps, typing, TV, babble, etc.)
      - `bg_noises`: isotropic/point-source noises usable for active-speech SNR augmentation
    Strictly partitioned into train / dev_model / dev_calib by relative file path hash.
    """
    out: dict[str, dict[str, list[str]]] = {
        "rirs": {"train": [], "dev_model": [], "dev_calib": []},
        "pointsource_noises": {"train": [], "dev_model": [], "dev_calib": []},
        "bg_noises": {"train": [], "dev_model": [], "dev_calib": []},
    }
    if not rirs_dir.exists():
        print(f"WARN: RIRS_NOISES directory not found at {rirs_dir}", flush=True)
        return out

    # 1. Medium + Large simulated RIRs
    for room in ("mediumroom", "largeroom"):
        room_dir = rirs_dir / "simulated_rirs" / room
        if room_dir.exists():
            for wav in sorted(room_dir.rglob("*.wav")):
                rel = str(wav.relative_to(rirs_dir))
                sp = assign_split(f"rir_sim:{rel}")
                out["rirs"][sp].append(str(wav))

    # 2. Real measured RIRs & isotropic noises
    real_dir = rirs_dir / "real_rirs_isotropic_noises"
    if real_dir.exists():
        for wav in sorted(real_dir.rglob("*.wav")):
            rel = str(wav.relative_to(rirs_dir))
            sp = assign_split(f"rir_real:{rel}")
            low = wav.name.lower()
            if "noise" in low:
                out["bg_noises"][sp].append(str(wav))
            else:
                out["rirs"][sp].append(str(wav))

    # 3. Point-source ambient noises (also added to bg_noises for active SNR augmentation)
    ps_dir = rirs_dir / "pointsource_noises"
    if ps_dir.exists():
        for wav in sorted(ps_dir.rglob("*.wav")):
            rel = str(wav.relative_to(rirs_dir))
            sp = assign_split(f"rir_ps:{rel}")
            out["pointsource_noises"][sp].append(str(wav))
            out["bg_noises"][sp].append(str(wav))

    print(
        f"Discovered RIRS_NOISES ({rirs_dir}): "
        f"rirs(tr={len(out['rirs']['train'])},dm={len(out['rirs']['dev_model'])},dc={len(out['rirs']['dev_calib'])}) | "
        f"pointsource(tr={len(out['pointsource_noises']['train'])},dm={len(out['pointsource_noises']['dev_model'])},dc={len(out['pointsource_noises']['dev_calib'])})",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Commercial-Clean Base Audio Corpus Cache Builder
# Stores 16 kHz mono int16 PCM in a single O(1) memmap file + JSONL index
# ---------------------------------------------------------------------------

def _find_hf_cached_parquets(repo_id: str, subdir_prefix: str = "") -> list[Path]:
    assert_not_holdout(repo_id)
    hub = Path(os.path.expanduser("~/.cache/huggingface/hub"))
    folder = f"datasets--{repo_id.replace('/', '--')}"
    snaps = sorted(glob.glob(str(hub / folder / "snapshots" / "*")))
    if not snaps:
        return []
    snap = Path(snaps[-1])
    files = sorted(snap.rglob("*.parquet"))
    if subdir_prefix:
        files = [p for p in files if str(p.relative_to(snap)).startswith(subdir_prefix)]
    return files


def _is_tts_dataset_name(name: str | None) -> bool:
    low = (name or "").lower()
    return any(low.startswith(pref) or pref in low for pref in TTS_DATASET_PREFIXES)


def build_or_load_base_corpus(
    smartturn_shards: int = 32,
    ami_sdm_shards: int = 27,
    max_ami_sdm: int = 10000,
    max_ami_ihm: int = 6000,
    english_only: bool = False,
    rebuild: bool = False,
) -> tuple[Path, list[dict[str, Any]]]:
    """
    Build (or load cached) 100% commercial-clean 16 kHz int16 PCM memmap + JSONL index:
      - SmartTurn v3.2 real human clips (`synthetic == False`)
      - DisfluencySpeech (CC-BY-4.0) complete + mid-turn cut references
      - AMI SDM far-field room-mic speech (`sdm/train-*.parquet`, meeting-disjoint)
      - AMI IHM speech for RIR-convolved bystander synthesis (`ihm/train-*.parquet`, meeting-disjoint)
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pcm_path = CACHE_DIR / "audio_pcm_v1.bin"
    idx_path = CACHE_DIR / "corpus_audio_v1.jsonl"
    done_path = CACHE_DIR / "corpus_audio_v1.done"

    if not rebuild and done_path.exists() and pcm_path.exists() and idx_path.exists():
        rows = [json.loads(line) for line in open(idx_path, "r", encoding="utf-8") if line.strip()]
        print(f"Loaded cached base audio corpus: {len(rows)} index rows ({pcm_path.stat().st_size / 1e9:.2f} GB PCM)", flush=True)
        return pcm_path, rows

    print("Building 100% commercial-clean base audio PCM cache (zero TTS, zero NC, zero holdouts)...", flush=True)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    offset_samples = 0

    def append_pcm(bin_fh, pcm: np.ndarray) -> tuple[int, int]:
        nonlocal offset_samples
        arr = np.ascontiguousarray(pcm[-WINDOW_SAMPLES:], dtype=np.int16)
        off = offset_samples
        bin_fh.write(arr.tobytes())
        n_s = int(arr.shape[0])
        offset_samples += n_s
        return off, n_s

    with open(pcm_path, "wb") as bin_fh:
        # 1. SmartTurn v3.2 real human speech (synthetic == False ONLY)
        st_parquets = _find_hf_cached_parquets("pipecat-ai/smart-turn-data-v3.2-train", "data/")
        if not st_parquets:
            api = HfApi()
            hf_files = sorted(
                f for f in api.list_repo_files("pipecat-ai/smart-turn-data-v3.2-train", repo_type="dataset")
                if f.endswith(".parquet")
            )[:smartturn_shards]
            st_parquets = [
                Path(hf_hub_download("pipecat-ai/smart-turn-data-v3.2-train", f, repo_type="dataset"))
                for f in hf_files
            ]
        else:
            st_parquets = st_parquets[:smartturn_shards]

        st_kept = 0
        st_skipped_tts = 0
        st_by_ds = Counter()
        for pq_file in st_parquets:
            tb = pq.read_table(pq_file, columns=["audio", "id", "language", "endpoint_bool", "synthetic", "dataset"])
            for i in range(tb.num_rows):
                syn = tb["synthetic"][i].as_py()
                ds_name = tb["dataset"][i].as_py() or "unknown"
                if syn is not False or _is_tts_dataset_name(ds_name):
                    st_skipped_tts += 1
                    continue
                lang = tb["language"][i].as_py() or "unknown"
                if english_only and lang != "eng":
                    continue
                audio_cell = tb["audio"][i].as_py()
                raw_bytes = audio_cell.get("bytes") if isinstance(audio_cell, dict) else None
                if not raw_bytes:
                    continue
                try:
                    pcm = decode_audio_to_i16_16k(raw_bytes)
                except Exception:
                    continue
                if pcm.size < int(0.25 * SAMPLE_RATE):
                    continue
                off, n_s = append_pcm(bin_fh, pcm)
                rid = str(tb["id"][i].as_py() or f"{pq_file.stem}:{i}")
                ep = 1 if bool(tb["endpoint_bool"][i].as_py()) else 0
                group = f"st32:{ds_name}:{rid}"
                rows.append({
                    "uid": f"st32:{rid}",
                    "source": f"smartturn:{ds_name}",
                    "kind": "active_speech",
                    "offset": off,
                    "length": n_s,
                    "label_eot": ep,
                    "label_ign": 0,
                    "mask_eot": 1,
                    "group": group,
                    "split": assign_split(group),
                })
                st_kept += 1
                st_by_ds[ds_name] += 1
        print(
            f"  [SmartTurn v3.2] kept={st_kept} real human clips (skipped TTS={st_skipped_tts}), sources={dict(st_by_ds)}",
            flush=True,
        )

        # 2. DisfluencySpeech (CC-BY-4.0) — store each clip once, emit complete + mid-turn cut entries
        disfl_parquets = _find_hf_cached_parquets("amaai-lab/DisfluencySpeech", "data/")
        if not disfl_parquets:
            api = HfApi()
            hf_files = sorted(
                f for f in api.list_repo_files("amaai-lab/DisfluencySpeech", repo_type="dataset")
                if f.endswith(".parquet") and ("train-" in f or "validation-" in f)
            )
            disfl_parquets = [
                Path(hf_hub_download("amaai-lab/DisfluencySpeech", f, repo_type="dataset"))
                for f in hf_files
            ]
        disfl_kept = 0
        for pq_file in disfl_parquets:
            is_val = "validation" in pq_file.name
            tb = pq.read_table(pq_file, columns=["audio"])
            for i in range(tb.num_rows):
                audio_cell = tb["audio"][i].as_py()
                raw_bytes = audio_cell.get("bytes") if isinstance(audio_cell, dict) else None
                if not raw_bytes:
                    continue
                try:
                    pcm = decode_audio_to_i16_16k(raw_bytes)
                except Exception:
                    continue
                if pcm.size < int(0.8 * SAMPLE_RATE):
                    continue
                off, n_s = append_pcm(bin_fh, pcm)
                group = f"disfl:{pq_file.stem}:{i}"
                if is_val:
                    sp = "dev_model" if (stable_seed(group) % 2 == 0) else "dev_calib"
                else:
                    sp = assign_split(group)
                rows.append({
                    "uid": f"{group}:complete",
                    "source": "disfluency_speech",
                    "kind": "disfl_complete",
                    "offset": off,
                    "length": n_s,
                    "label_eot": 1,
                    "label_ign": 0,
                    "mask_eot": 1,
                    "group": group,
                    "split": sp,
                })
                rows.append({
                    "uid": f"{group}:midcut",
                    "source": "disfluency_speech",
                    "kind": "disfl_midcut",
                    "offset": off,
                    "length": n_s,
                    "label_eot": 0,
                    "label_ign": 0,
                    "mask_eot": 1,
                    "group": group,
                    "split": sp,
                })
                disfl_kept += 1
        print(f"  [DisfluencySpeech] kept={disfl_kept} utterances ({disfl_kept * 2} complete+midcut entries)", flush=True)

        # 3. AMI SDM Far-Field Room-Mic Speech (edinburghcstr/ami sdm/train-*.parquet, CC-BY-4.0)
        sdm_parquets = _find_hf_cached_parquets("edinburghcstr/ami", "sdm/")
        if len(sdm_parquets) < ami_sdm_shards:
            api = HfApi()
            hf_sdm = sorted(
                f for f in api.list_repo_files("edinburghcstr/ami", repo_type="dataset")
                if f.startswith("sdm/train-") and f.endswith(".parquet")
            )[:ami_sdm_shards]
            print(f"  [AMI SDM] Fetching/verifying {len(hf_sdm)} sdm/train shards from HF...", flush=True)
            sdm_parquets = [
                Path(hf_hub_download("edinburghcstr/ami", f, repo_type="dataset"))
                for f in hf_sdm
            ]
        else:
            sdm_parquets = sdm_parquets[:ami_sdm_shards]

        sdm_per_shard = max(1, math.ceil(max_ami_sdm / max(1, len(sdm_parquets))))
        sdm_kept = 0
        sdm_meetings = set()
        for sh_idx, pq_file in enumerate(sdm_parquets):
            tb = pq.read_table(pq_file, columns=["meeting_id", "audio_id", "begin_time", "end_time", "audio"])
            cand = []
            for i in range(tb.num_rows):
                dur = float(tb["end_time"][i].as_py()) - float(tb["begin_time"][i].as_py())
                if 0.8 <= dur <= 10.0:
                    cand.append(i)
            rng_sh = random.Random(stable_seed(f"sdm_sh:{pq_file.name}"))
            rng_sh.shuffle(cand)
            taken = 0
            for i in cand:
                if taken >= sdm_per_shard or sdm_kept >= max_ami_sdm:
                    break
                audio_cell = tb["audio"][i].as_py()
                raw_bytes = audio_cell.get("bytes") if isinstance(audio_cell, dict) else None
                if not raw_bytes:
                    continue
                try:
                    pcm = decode_audio_to_i16_16k(raw_bytes)
                except Exception:
                    continue
                if pcm.size < int(0.8 * SAMPLE_RATE):
                    continue
                off, n_s = append_pcm(bin_fh, pcm)
                mid = str(tb["meeting_id"][i].as_py())
                aid = str(tb["audio_id"][i].as_py() or f"{sh_idx}:{i}")
                sdm_meetings.add(mid)
                group = f"ami_audio:{mid}"
                rows.append({
                    "uid": f"ami_sdm:{aid}",
                    "source": "ami_sdm",
                    "kind": "ami_sdm",
                    "offset": off,
                    "length": n_s,
                    "label_eot": 0,
                    "label_ign": 1,
                    "mask_eot": 0,
                    "group": group,
                    "split": assign_split(group),
                })
                taken += 1
                sdm_kept += 1
        print(f"  [AMI SDM] kept={sdm_kept} far-field segments across {len(sdm_meetings)} meetings", flush=True)

        # 4. AMI IHM speech for RIR-convolved far-field bystander synthesis (same meeting-disjoint split!)
        ihm_parquets = _find_hf_cached_parquets("edinburghcstr/ami", "ihm/")
        if not ihm_parquets:
            api = HfApi()
            hf_ihm = sorted(
                f for f in api.list_repo_files("edinburghcstr/ami", repo_type="dataset")
                if f.startswith("ihm/train-") and f.endswith(".parquet")
            )[:42]
            ihm_parquets = [
                Path(hf_hub_download("edinburghcstr/ami", f, repo_type="dataset"))
                for f in hf_ihm
            ]
        ihm_per_shard = max(1, math.ceil(max_ami_ihm / max(1, len(ihm_parquets))))
        ihm_kept = 0
        ihm_meetings = set()
        for sh_idx, pq_file in enumerate(ihm_parquets):
            tb = pq.read_table(pq_file, columns=["meeting_id", "audio_id", "begin_time", "end_time", "audio"])
            cand = []
            for i in range(tb.num_rows):
                dur = float(tb["end_time"][i].as_py()) - float(tb["begin_time"][i].as_py())
                if 0.8 <= dur <= 10.0:
                    cand.append(i)
            rng_sh = random.Random(stable_seed(f"ihm_sh:{pq_file.name}"))
            rng_sh.shuffle(cand)
            taken = 0
            for i in cand:
                if taken >= ihm_per_shard or ihm_kept >= max_ami_ihm:
                    break
                audio_cell = tb["audio"][i].as_py()
                raw_bytes = audio_cell.get("bytes") if isinstance(audio_cell, dict) else None
                if not raw_bytes:
                    continue
                try:
                    pcm = decode_audio_to_i16_16k(raw_bytes)
                except Exception:
                    continue
                if pcm.size < int(0.8 * SAMPLE_RATE):
                    continue
                off, n_s = append_pcm(bin_fh, pcm)
                mid = str(tb["meeting_id"][i].as_py())
                aid = str(tb["audio_id"][i].as_py() or f"{sh_idx}:{i}")
                ihm_meetings.add(mid)
                group = f"ami_audio:{mid}"
                rows.append({
                    "uid": f"ami_ihm_rir:{aid}",
                    "source": "ami_ihm_rir",
                    "kind": "ami_ihm_rir",
                    "offset": off,
                    "length": n_s,
                    "label_eot": 0,
                    "label_ign": 1,
                    "mask_eot": 0,
                    "group": group,
                    "split": assign_split(group),
                })
                taken += 1
                ihm_kept += 1
        print(f"  [AMI IHM->RIR] kept={ihm_kept} segments across {len(ihm_meetings)} meetings", flush=True)

    with open(idx_path, "w", encoding="utf-8") as out_fh:
        for r in rows:
            out_fh.write(json.dumps(r) + "\n")
    done_path.write_text(
        json.dumps({
            "rows": len(rows),
            "pcm_bytes": pcm_path.stat().st_size,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }, indent=2)
    )
    print(
        f"Built base audio PCM cache: {len(rows)} rows, {pcm_path.stat().st_size / 1e9:.2f} GB "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return pcm_path, rows


# ---------------------------------------------------------------------------
# Split Assembly (Stage 1 Active + Stage 2 Factored ~25% IGNORE 45/25/30 Mix)
# ---------------------------------------------------------------------------

def assemble_corpus_splits(
    base_rows: list[dict[str, Any]],
    rirs_catalog: dict[str, dict[str, list[str]]],
    extra_splits: dict[str, list[dict[str, Any]]] | None = None,
    ignore_ratio: float = 0.25,
) -> dict[str, list[dict[str, Any]]]:
    """
    Assemble strictly group/meeting/file-disjoint splits:
      - `s1_train`, `dev_model_eot`, `dev_calib_eot`: Active speech (`label_ign=0, mask_eot=1`)
      - `s2_train`: Active speech + ~25% IGNORE (45% AMI SDM, 25% AMI IHM+RIR, 30% ambient/silence)
      - `dev_model_ign`, `dev_calib_ign`: Balanced active + disjoint IGNORE (same 45/25/30 IGNORE sub-mix)
    """
    by_split_kind: dict[str, dict[str, list[dict[str, Any]]]] = {
        sp: defaultdict(list) for sp in ("train", "dev_model", "dev_calib")
    }
    for r in base_rows:
        by_split_kind[r["split"]][r["kind"]].append(r)

    extra_splits = {k: list(v) for k, v in (extra_splits or {"train": [], "dev_model": [], "dev_calib": []}).items()}
    _, ami_holds = load_ami_real_holds()
    for sp in ("train", "dev_model", "dev_calib"):
        extra_splits[sp].extend(ami_holds.get(sp, []))

    def build_ignore_pool(sp: str, target_total: int) -> list[dict[str, Any]]:
        rng = random.Random(stable_seed(f"ign_pool:{sp}"))
        n_sdm = int(round(target_total * 0.45))
        n_rir = int(round(target_total * 0.25))
        n_nonspeech = max(1, target_total - n_sdm - n_rir)
        n_ambient = int(round(n_nonspeech * 0.74))  # ~22% of IGNORE
        n_sil = max(1, n_nonspeech - n_ambient)     # ~8% of IGNORE

        def sample_with_wrap(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
            if not pool or k <= 0:
                return []
            idxs = list(range(len(pool)))
            rng.shuffle(idxs)
            out = []
            while len(out) < k:
                for ix in idxs:
                    out.append(pool[ix])
                    if len(out) >= k:
                        break
            return out

        sdm_rows = sample_with_wrap(by_split_kind[sp]["ami_sdm"], n_sdm)
        rir_pool = by_split_kind[sp]["ami_ihm_rir"] if rirs_catalog["rirs"][sp] else by_split_kind[sp]["ami_sdm"]
        rir_rows = sample_with_wrap(rir_pool, n_rir)

        ps_files = rirs_catalog["pointsource_noises"][sp] or rirs_catalog["bg_noises"][sp]
        amb_rows = []
        if ps_files:
            for k in range(n_ambient):
                f = ps_files[k % len(ps_files)]
                amb_rows.append({
                    "uid": f"ambient:{sp}:{k}",
                    "source": "rirs_pointsource_noise",
                    "kind": "ambient_noise",
                    "audio_path": f,
                    "label_eot": 0,
                    "label_ign": 1,
                    "mask_eot": 0,
                    "group": f"amb:{sp}:{k}",
                    "split": sp,
                })
        else:
            n_sil += n_ambient

        sil_rows = [
            {
                "uid": f"silence:{sp}:{k}",
                "source": "silence_hiss",
                "kind": "silence_hiss",
                "label_eot": 0,
                "label_ign": 1,
                "mask_eot": 0,
                "group": f"sil:{sp}:{k}",
                "split": sp,
            }
            for k in range(n_sil)
        ]
        # Also include any user-provided IGNORE rows in this split
        extra_ign = [r for r in extra_splits[sp] if r["label_ign"] == 1]
        combined = sdm_rows + rir_rows + amb_rows + sil_rows + extra_ign
        rng.shuffle(combined)
        return combined

    def active_rows(sp: str) -> list[dict[str, Any]]:
        base_act = (
            list(by_split_kind[sp]["active_speech"])
            + list(by_split_kind[sp]["disfl_complete"])
            + list(by_split_kind[sp]["disfl_midcut"])
        )
        extra_act = [r for r in extra_splits[sp] if r["label_ign"] == 0 and r["mask_eot"] == 1]
        return base_act + extra_act

    s1_train = active_rows("train")
    dev_model_eot = active_rows("dev_model")
    dev_calib_eot = active_rows("dev_calib")

    # Stage 2 train: active + target ignore_ratio (default 25%)
    n_ign_train = int(round(len(s1_train) * (ignore_ratio / max(1e-6, 1.0 - ignore_ratio))))
    s2_train = s1_train + build_ignore_pool("train", n_ign_train)

    # Realistic-prior dev_model_ign and dev_calib_ign (matching Stage-2 ignore_ratio so
    # Platt ignore_bias does not over-shift by +1.1 from an artificial 50/50 split).
    # Deterministically mark 25% of Active dev_ign clips as telephony band-limited so
    # Stage-2B selection & IGNORE calibration explicitly prevent phone-band false-IGNOREs
    # while leaving dev_model_eot / dev_calib_eot 100% untouched.
    def build_dev_ign(sp: str, act: list[dict[str, Any]]) -> list[dict[str, Any]]:
        n_act = min(len(act), 1800)
        rng = random.Random(stable_seed(f"dev_ign_act:{sp}"))
        act_sub = [dict(r) for r in act]
        rng.shuffle(act_sub)
        act_sub = act_sub[:n_act]
        for idx, r in enumerate(act_sub):
            if idx % 4 == 0:
                r["force_telephony"] = True
        n_ign = max(1, int(round(n_act * (ignore_ratio / max(1e-6, 1.0 - ignore_ratio)))))
        ign_sub = build_ignore_pool(sp, n_ign)
        for idx, r in enumerate(ign_sub):
            if idx % 7 == 0 and r.get("kind") in ("ami_sdm", "ami_ihm_rir"):
                r = dict(r)
                r["force_telephony"] = True
                ign_sub[idx] = r
        return act_sub + ign_sub

    dev_model_ign = build_dev_ign("dev_model", dev_model_eot)
    dev_calib_ign = build_dev_ign("dev_calib", dev_calib_eot)

    def summarize(tag: str, items: list[dict[str, Any]]) -> str:
        c_ign = Counter(r["label_ign"] for r in items)
        c_src = Counter(r["source"] for r in items)
        top = dict(c_src.most_common(6))
        return f"  {tag:14s}: n={len(items):6d} (act={c_ign[0]:5d}, ign={c_ign[1]:5d}) top_sources={top}"

    print("Assembled commercial-clean audio splits (meeting & file disjoint):", flush=True)
    for tag, items in (
        ("s1_train", s1_train),
        ("s2_train", s2_train),
        ("dev_model_eot", dev_model_eot),
        ("dev_calib_eot", dev_calib_eot),
        ("dev_model_ign", dev_model_ign),
        ("dev_calib_ign", dev_calib_ign),
    ):
        print(summarize(tag, items), flush=True)

    return {
        "s1_train": s1_train,
        "s2_train": s2_train,
        "dev_model_eot": dev_model_eot,
        "dev_calib_eot": dev_calib_eot,
        "dev_model_ign": dev_model_ign,
        "dev_calib_ign": dev_calib_ign,
    }


# ---------------------------------------------------------------------------
# Spec-09 Factored2 Calibration & Metrics (Exact Rust Parity)
# ---------------------------------------------------------------------------

def sigmoid_np(x: np.ndarray | float) -> np.ndarray | float:
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.where(
        x_arr >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(x_arr, -60.0, 60.0))),
        np.exp(np.clip(x_arr, -60.0, 60.0)) / (1.0 + np.exp(np.clip(x_arr, -60.0, 60.0))),
    )
    return float(out) if np.ndim(x) == 0 else out


def factored2_distribution(
    z_ign: float,
    z_eot: float,
    ignore_temperature: float = 1.0,
    ignore_bias: float = 0.0,
    temperature: float = 1.0,
    eot_bias: float = 0.0,
    ignore_prior_shift: float = 0.0,
) -> tuple[float, float, float]:
    """
    Exact mirror of Spec 09 Factored2 math in `crates/turn-adapters/src/onnx/eot.rs`:
      p_ign = sigmoid(z_ign / ignore_temperature + ignore_bias + ignore_prior_shift)
      p_resp_active = sigmoid(z_eot / temperature + eot_bias)
      return ((1 - p_ign) * p_resp_active, (1 - p_ign) * (1 - p_resp_active), p_ign)
    """
    p_ign = float(sigmoid_np(float(z_ign) / ignore_temperature + ignore_bias + ignore_prior_shift))
    p_resp_act = float(sigmoid_np(float(z_eot) / temperature + eot_bias))
    p_resp = (1.0 - p_ign) * p_resp_act
    p_wait = (1.0 - p_ign) * (1.0 - p_resp_act)
    return p_resp, p_wait, p_ign


def binary_metrics_from_logit(
    z: np.ndarray | list[float],
    y: np.ndarray | list[int],
    temperature: float = 1.0,
    bias: float = 0.0,
) -> dict[str, float]:
    z_arr = np.asarray(z, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if z_arr.size == 0:
        return {"nll": 0.0, "acc": 0.0, "brier": 0.0, "f1": 0.0}
    s = z_arr / float(temperature) + float(bias)
    p = np.clip(sigmoid_np(s), 1e-7, 1.0 - 1e-7)
    nll = float(-np.mean(y_arr * np.log(p) + (1.0 - y_arr) * np.log(1.0 - p)))
    pred = (p >= 0.5).astype(np.float64)
    acc = float(np.mean(pred == y_arr))
    brier = float(np.mean((p - y_arr) ** 2))
    tp = float(np.sum((pred == 1.0) & (y_arr == 1.0)))
    fp = float(np.sum((pred == 1.0) & (y_arr == 0.0)))
    fn = float(np.sum((pred == 0.0) & (y_arr == 1.0)))
    f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-9)
    return {
        "nll": round(nll, 4),
        "acc": round(acc, 4),
        "f1": round(f1, 4),
        "brier": round(brier, 4),
    }


def fit_platt_scaling(
    z_list: np.ndarray | list[float],
    y_list: np.ndarray | list[int],
    min_temp: float = 0.25,
    max_temp: float = 6.0,
    max_bias: float = 4.0,
) -> tuple[float, float]:
    """Fit independent Platt scaling `(temperature, bias)` minimizing NLL on Q8 ONNX logits."""
    z = np.asarray(z_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=np.float64)
    if z.size < 20 or len(np.unique(y)) < 2:
        return 1.0, 0.0

    a, b = 1.0, 0.0  # s = a * z + b, where T = 1 / a
    reg = 1e-5
    for _ in range(30):
        s = a * z + b
        p = sigmoid_np(s)
        w = np.clip(p * (1.0 - p), 1e-9, None)
        g_a = float(np.mean((p - y) * z)) + reg * (a - 1.0)
        g_b = float(np.mean(p - y)) + reg * b
        h_aa = float(np.mean(w * z * z)) + reg
        h_ab = float(np.mean(w * z))
        h_bb = float(np.mean(w)) + reg
        det = h_aa * h_bb - h_ab * h_ab
        if det <= 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        cur_loss = binary_metrics_from_logit(z, y, 1.0 / max(a, 1e-4), b)["nll"]
        step = 1.0
        while step >= 1e-3:
            na = a - step * da
            nb = b - step * db
            if (1.0 / max_temp) < na < (1.0 / min_temp) and abs(nb) <= max_bias:
                new_loss = binary_metrics_from_logit(z, y, 1.0 / na, nb)["nll"]
                if new_loss <= cur_loss + 1e-9:
                    a, b = na, nb
                    break
            step *= 0.5
        if abs(da) + abs(db) < 1e-6:
            break

    T = float(np.clip(1.0 / max(a, 1e-4), min_temp, max_temp))
    for _ in range(15):
        p = sigmoid_np(z / T + b)
        w = np.clip(p * (1.0 - p), 1e-9, None)
        gb = float(np.mean(p - y)) + reg * b
        hb = float(np.mean(w)) + reg
        step_b = gb / hb
        b = float(np.clip(b - step_b, -max_bias, max_bias))
        if abs(step_b) < 1e-6:
            break

    raw_nll = binary_metrics_from_logit(z, y, 1.0, 0.0)["nll"]
    cal_nll = binary_metrics_from_logit(z, y, T, b)["nll"]
    if not (math.isfinite(T) and T > 0.0 and math.isfinite(b)) or cal_nll > raw_nll + 1e-6:
        return 1.0, 0.0
    return round(T, 6), round(b, 6)


# ---------------------------------------------------------------------------
# AudioManifest & AudioParityEntry Strict Schema Validators
# ---------------------------------------------------------------------------

ALLOWED_AUDIO_MANIFEST_KEYS = {
    "manifest_version",
    "model_id",
    "model_version",
    "license",
    "onnx_file",
    "onnx_sha256",
    "models_ignore",
    "format",
    "respond_index",
    "wait_index",
    "ignore_index",
    "sample_rate_hz",
    "window_ms",
    "temperature",
    "eot_bias",
    "ignore_temperature",
    "ignore_bias",
    "ignore_prior_shift",
    "threshold",
}

ALLOWED_AUDIO_PARITY_KEYS = {
    "audio_file",
    "expected_feature_sum",
    "expected_respond_prob",
    "expected_wait_prob",
    "expected_ignore_prob",
    "max_feature_sum_delta",
    "max_logit_delta",
    "max_prob_delta",
}


def validate_audio_manifest(manifest: dict[str, Any]) -> None:
    """Strict validator for `audio_manifest.json` (`manifest_version: 1`, `format: "factored_2"`)."""
    unknown = set(manifest.keys()) - ALLOWED_AUDIO_MANIFEST_KEYS
    assert not unknown, f"Unknown audio_manifest.json fields: {unknown}"
    assert manifest["manifest_version"] == 1, f"Expected manifest_version=1, got {manifest.get('manifest_version')}"
    for req in ("model_id", "model_version", "license", "onnx_file"):
        v = manifest.get(req)
        assert isinstance(v, str) and v.strip(), f"Empty or missing {req}"
    onnx_f = manifest["onnx_file"]
    assert "\\" not in onnx_f and ":" not in onnx_f and ".." not in Path(onnx_f).parts, "Unsafe onnx_file path"
    sha = manifest.get("onnx_sha256")
    assert isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdefABCDEF" for c in sha), "Bad onnx_sha256"
    assert manifest["models_ignore"] is True
    assert manifest["format"] == "factored_2"
    assert manifest["respond_index"] == 1
    assert manifest["ignore_index"] == 0
    assert manifest.get("wait_index") is None, "factored_2 requires wait_index omitted/None"
    assert manifest["sample_rate_hz"] == SAMPLE_RATE
    assert manifest["window_ms"] == WINDOW_MS
    assert manifest["threshold"] == 0.5, "models_ignore=true requires threshold==0.5"
    for pos_t in ("temperature", "ignore_temperature"):
        v = manifest[pos_t]
        assert isinstance(v, (int, float)) and math.isfinite(v) and v > 0.0, f"Invalid {pos_t}={v}"
    for bias_k in ("eot_bias", "ignore_bias", "ignore_prior_shift"):
        v = manifest[bias_k]
        assert isinstance(v, (int, float)) and math.isfinite(v), f"Invalid {bias_k}={v}"


def validate_audio_parity_entries(entries: list[dict[str, Any]]) -> None:
    """Strict validator for `parity_fixture.json` (`AudioParityEntry`)."""
    assert len(entries) > 0, "Audio parity fixture cannot be empty"
    for i, e in enumerate(entries):
        unknown = set(e.keys()) - ALLOWED_AUDIO_PARITY_KEYS
        assert not unknown, f"Entry {i} unknown AudioParityEntry fields: {unknown}"
        af = e["audio_file"]
        assert isinstance(af, str) and af.endswith(".wav") and "/" not in af and "\\" not in af and ".." not in af
        assert isinstance(e["expected_feature_sum"], (int, float)) and math.isfinite(e["expected_feature_sum"])
        pr, pw, pi = e["expected_respond_prob"], e["expected_wait_prob"], e["expected_ignore_prob"]
        for nm, val in (("respond", pr), ("wait", pw), ("ignore", pi)):
            assert isinstance(val, (int, float)) and 0.0 <= val <= 1.0, f"Entry {i} bad {nm}={val}"
        assert abs((pr + pw + pi) - 1.0) < 1e-9, f"Entry {i} probs do not sum to 1: {pr + pw + pi}"
        for tol in ("max_feature_sum_delta", "max_logit_delta", "max_prob_delta"):
            v = e[tol]
            assert isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0, f"Entry {i} bad {tol}={v}"


# ---------------------------------------------------------------------------
# PyTorch Datasets, Factored2 Whisper Architecture & Two-Stage Training
# (Imported lazily so offline --self-test runs even without torch/transformers)
# ---------------------------------------------------------------------------

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "tiny": dict(
        name="kairos-audio-tiny-v3",
        base_id="openai/whisper-tiny",
        lic="mit",
        stage1_lr=5e-5,
        stage1_epochs=5,
        stage2_trunk_lr=1.5e-5,
        stage2_head_lr=3e-4,
        stage2_epochs=3,
        bs=32,
        grad_accum=1,
    ),
    "base": dict(
        name="kairos-audio-base-v3",
        base_id="openai/whisper-base",
        lic="mit",
        stage1_lr=3e-5,
        stage1_epochs=5,
        stage2_trunk_lr=1.0e-5,
        stage2_head_lr=3e-4,
        stage2_epochs=3,
        bs=24,
        grad_accum=2,
    ),
    "small": dict(
        name="kairos-audio-small-v3",
        base_id="openai/whisper-small",
        lic="mit",
        stage1_lr=2e-5,
        stage1_epochs=5,
        stage2_trunk_lr=8e-6,
        stage2_head_lr=3e-4,
        stage2_epochs=3,
        bs=16,
        grad_accum=3,
    ),
    "medium": dict(
        name="kairos-audio-medium-v4",
        base_id="openai/whisper-medium",
        lic="mit",
        stage1_lr=1.5e-5,
        stage1_epochs=4,
        stage2_trunk_lr=6e-6,
        stage2_head_lr=3e-4,
        stage2_epochs=3,
        bs=6,
        grad_accum=8,
    ),
}


def _import_torch_stack():
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    from transformers import WhisperModel, get_cosine_schedule_with_warmup

    return ort, torch, nn, F, QuantType, quantize_dynamic, DataLoader, Dataset, WeightedRandomSampler, WhisperModel, get_cosine_schedule_with_warmup


def _get_device(torch):
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class _AudioFileLRU:
    """Small per-process cache of decoded 16 kHz audio arrays (RIRs, noises, extra WAVs)."""

    def __init__(self, max_items: int = 512):
        self.max_items = max_items
        self._i16: dict[str, np.ndarray] = {}
        self._f32: dict[str, np.ndarray] = {}

    def get_i16(self, path: str) -> np.ndarray:
        arr = self._i16.get(path)
        if arr is None:
            if len(self._i16) >= self.max_items:
                self._i16.pop(next(iter(self._i16)))
            arr = decode_audio_to_i16_16k(path)
            self._i16[path] = arr
        return arr

    def get_f32(self, path: str) -> np.ndarray:
        arr = self._f32.get(path)
        if arr is None:
            if len(self._f32) >= self.max_items:
                self._f32.pop(next(iter(self._f32)))
            arr = decode_audio_to_f32_16k(path)
            self._f32[path] = arr
        return arr


def render_item_pcm(
    item: dict[str, Any],
    pcm_mmap: np.memmap | None,
    rirs_catalog: dict[str, dict[str, list[str]]],
    file_cache: _AudioFileLRU,
    is_train: bool,
    rng: np.random.Generator,
    active_noise_prob: float = 0.35,
    telephony_prob: float = 0.30,
    ign_telephony_prob: float = 0.15,
    ami_holds_mmap: np.memmap | None = None,
) -> np.ndarray:
    """Materialize a 16 kHz mono int16 PCM waveform for any corpus or extra-dataset item."""
    kind = item["kind"]
    sp = item.get("split", "train")

    if kind == "silence_hiss":
        return generate_silence_or_hiss(rng)

    if kind == "ambient_noise":
        full = file_cache.get_i16(item["audio_path"])
        dur = int(rng.integers(int(1.5 * SAMPLE_RATE), WINDOW_SAMPLES + 1))
        seg = crop_or_loop(full, dur, rng)
        # Random realistic ambient level (-55 to -18 dBFS)
        s = seg.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(s * s) + 1e-12))
        if rms > 1e-6:
            target = 10.0 ** (float(rng.uniform(-52.0, -18.0)) / 20.0)
            s = s * (target / rms)
        return f32_to_i16(s)

    if kind == "extra_file":
        pcm = file_cache.get_i16(item["audio_path"])
    elif item.get("use_ami_holds_mmap"):
        assert ami_holds_mmap is not None, f"ami_holds_mmap required for kind={kind}"
        off, ln = int(item["offset"]), int(item["length"])
        pcm = np.array(ami_holds_mmap[off : off + ln], dtype=np.int16, copy=True)
    else:
        assert pcm_mmap is not None, f"pcm_mmap required for kind={kind}"
        off, ln = int(item["offset"]), int(item["length"])
        pcm = np.array(pcm_mmap[off : off + ln], dtype=np.int16, copy=True)

    if kind == "disfl_midcut":
        pcm = make_disfluency_midturn_cut(pcm, rng)
    elif kind == "disfl_complete":
        pcm = trim_to_voiced_end(pcm, rng)

    if kind == "ami_ihm_rir":
        rir_list = rirs_catalog["rirs"].get(sp) or rirs_catalog["rirs"]["train"]
        if rir_list:
            rir_path = rir_list[int(rng.integers(0, len(rir_list)))]
            rir_f32 = file_cache.get_f32(rir_path)
            target_dbfs = float(rng.uniform(-32.0, -18.0))
            pcm = convolve_with_rir(pcm, rir_f32, target_dbfs, rng)
        bg_list = rirs_catalog["bg_noises"].get(sp) or rirs_catalog["bg_noises"]["train"]
        if bg_list and rng.random() < 0.60:
            n_path = bg_list[int(rng.integers(0, len(bg_list)))]
            pcm = mix_at_snr(pcm, file_cache.get_i16(n_path), float(rng.uniform(8.0, 20.0)), rng)
        if item.get("force_telephony") or (is_train and ign_telephony_prob > 0.0 and rng.random() < ign_telephony_prob):
            pcm = apply_telephony_bandlimit(pcm, rng)
        return pcm

    if kind == "ami_sdm":
        if item.get("force_telephony") or (is_train and ign_telephony_prob > 0.0 and rng.random() < ign_telephony_prob):
            pcm = apply_telephony_bandlimit(pcm, rng)
        return pcm

    # Active speech symmetric augmentation:
    # - Train: 35% light RIRS_NOISES background noise (SNR 10-25 dB), 30% telephony band-limit, 50% light gain/pad
    # - Dev IGN (force_telephony): deterministic telephony band-limit to guard against phone-band false-IGNORE
    if is_train and item["label_ign"] == 0:
        bg_list = rirs_catalog["bg_noises"].get(sp) or rirs_catalog["bg_noises"]["train"]
        if bg_list and rng.random() < active_noise_prob:
            n_path = bg_list[int(rng.integers(0, len(bg_list)))]
            snr_db = float(rng.uniform(10.0, 25.0))
            pcm = mix_at_snr(pcm, file_cache.get_i16(n_path), snr_db, rng)
        if telephony_prob > 0.0 and rng.random() < telephony_prob:
            pcm = apply_telephony_bandlimit(pcm, rng)
        if rng.random() < 0.50:
            pcm = apply_light_gain_and_pad(pcm, rng)
        if kind in ("ami_real_hold", "ami_real_handoff", "extra_file", "disfl_complete", "disfl_midcut"):
            # Strictly symmetric trailing silence across HOLD and RESPOND (zero silence-duration shortcut!)
            pcm = append_symmetric_trailing_silence(pcm, rng, target_ms=None, min_ms=150, max_ms=1800)
        elif rng.random() < 0.65:
            pcm = append_symmetric_trailing_silence(pcm, rng, target_ms=None, min_ms=150, max_ms=1800)
    elif item.get("force_telephony"):
        pcm = apply_telephony_bandlimit(pcm, rng)
    elif item["label_ign"] == 0 and kind in ("ami_real_hold", "ami_real_handoff", "extra_file", "disfl_complete", "disfl_midcut"):
        # Deterministic, identically distributed trailing silence across HOLD and RESPOND on dev/calib
        pcm = append_symmetric_trailing_silence(pcm, rng, target_ms=None, min_ms=150, max_ms=1800)

    return pcm


class AudioFactoredDataset:
    """
    Top-level picklable PyTorch-compatible Dataset (safe for macOS `spawn` DataLoader workers).
    Computes Rust-exact `log_mel_rust_exact` on the fly so dynamic noise/RIR/midcut augmentations
    are fresh every epoch on train and 100% deterministic on dev/calib.
    """

    def __init__(
        self,
        items: list[dict[str, Any]],
        pcm_path: Path | None,
        rirs_catalog: dict[str, dict[str, list[str]]],
        is_train: bool,
        active_noise_prob: float = 0.35,
        telephony_prob: float = 0.30,
    ):
        self.items = items
        self.pcm_path = pcm_path
        self.rirs_catalog = rirs_catalog
        self.is_train = is_train
        self.active_noise_prob = active_noise_prob
        self.telephony_prob = telephony_prob
        self.teacher_z_eot: np.ndarray | None = None
        self.teacher_z_ign: np.ndarray | None = None
        self.ami_holds_pcm_path = AMI_HOLDS_PCM if AMI_HOLDS_PCM.exists() else None
        self._mmap: np.memmap | None = None
        self._ami_holds_mmap: np.memmap | None = None
        self._cache: _AudioFileLRU | None = None

    def __getstate__(self):
        st = self.__dict__.copy()
        st["_mmap"] = None
        st["_ami_holds_mmap"] = None
        st["_cache"] = None
        return st

    def _get_ami_holds_mmap(self) -> np.memmap | None:
        if self.ami_holds_pcm_path is None or not self.ami_holds_pcm_path.exists():
            return None
        if self._ami_holds_mmap is None:
            self._ami_holds_mmap = np.memmap(self.ami_holds_pcm_path, dtype="<i2", mode="r")
        return self._ami_holds_mmap

    def __setstate__(self, st):
        self.__dict__.update(st)

    def _get_mmap(self) -> np.memmap | None:
        if self.pcm_path is None or not self.pcm_path.exists():
            return None
        if self._mmap is None:
            self._mmap = np.memmap(self.pcm_path, dtype=np.int16, mode="r")
        return self._mmap

    def _get_cache(self) -> _AudioFileLRU:
        if self._cache is None:
            self._cache = _AudioFileLRU(max_items=512)
        return self._cache

    def set_teacher_logits(self, z_eot: np.ndarray, z_ign: np.ndarray | None = None):
        assert len(z_eot) == len(self.items)
        self.teacher_z_eot = np.asarray(z_eot, dtype=np.float32)
        if z_ign is not None:
            assert len(z_ign) == len(self.items)
            self.teacher_z_ign = np.asarray(z_ign, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        import torch

        item = self.items[idx]
        if self.is_train:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(stable_seed(item["uid"]))
        pcm = render_item_pcm(
            item,
            self._get_mmap(),
            self.rirs_catalog,
            self._get_cache(),
            is_train=self.is_train,
            rng=rng,
            active_noise_prob=self.active_noise_prob,
            telephony_prob=self.telephony_prob,
            ami_holds_mmap=self._get_ami_holds_mmap(),
        )
        feats = log_mel_rust_exact(pcm)  # [80, 800] float32
        y_ign = float(item["label_ign"])
        y_eot = float(item["label_eot"])
        m_eot = float(item["mask_eot"])
        t_eot = float(self.teacher_z_eot[idx]) if self.teacher_z_eot is not None else 0.0
        t_ign = float(self.teacher_z_ign[idx]) if self.teacher_z_ign is not None else 0.0
        is_replay = float(item.get("_is_replay", 0.0))
        return (
            torch.from_numpy(feats),
            torch.tensor(y_ign, dtype=torch.float32),
            torch.tensor(y_eot, dtype=torch.float32),
            torch.tensor(m_eot, dtype=torch.float32),
            torch.tensor(t_eot, dtype=torch.float32),
            torch.tensor(t_ign, dtype=torch.float32),
            torch.tensor(is_replay, dtype=torch.float32),
        )


def make_audio_dataset(
    items: list[dict[str, Any]],
    pcm_path: Path | None,
    rirs_catalog: dict[str, dict[str, list[str]]],
    is_train: bool,
    active_noise_prob: float = 0.35,
    telephony_prob: float = 0.30,
) -> AudioFactoredDataset:
    return AudioFactoredDataset(items, pcm_path, rirs_catalog, is_train, active_noise_prob, telephony_prob)


def build_factored_audio_model(base_id: str):
    _, torch, nn, F, _, _, _, _, _, WhisperModel, _ = _import_torch_stack()

    class FactoredAudioModel(nn.Module):
        """
        Whisper Encoder + [mean_pool, attn_pool, last_1s_pool] -> LayerNorm(3*d)
        -> eot_head + ign_head -> logits `[B, 2]` = `[z_ign, z_eot]`.
        """

        def __init__(self, pretrained_id: str):
            super().__init__()
            self.base_id = pretrained_id
            # Use eager attention for 100% clean opset-17 ONNX export & QInt8 quantization
            whisper = WhisperModel.from_pretrained(pretrained_id, attn_implementation="eager")
            self.encoder = whisper.encoder
            del whisper
            d = int(self.encoder.config.d_model)
            self.d_model = d
            self.attn_pool = nn.Sequential(
                nn.Linear(d, d // 2),
                nn.Tanh(),
                nn.Linear(d // 2, 1),
            )
            self.tail_dw_conv = nn.Conv1d(d, d, kernel_size=5, padding=4, groups=d)
            self.tail_pw_conv = nn.Conv1d(d, d, kernel_size=1)
            self.tail_norm = nn.LayerNorm(d)
            self.pool_norm = nn.LayerNorm(6 * d)
            self.drop = nn.Dropout(0.1)
            self.eot_head = nn.Sequential(
                nn.Linear(6 * d, d // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(d // 2, 1),
            )
            self.ign_head = nn.Sequential(
                nn.Linear(6 * d, d // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(d // 2, 1),
            )

        def encode_pooled(self, input_features: torch.Tensor) -> torch.Tensor:
            # input_features: [B, 80, 800]
            h = F.gelu(self.encoder.conv1(input_features))
            h = F.gelu(self.encoder.conv2(h))            # [B, d, 400]
            h = h.transpose(1, 2)                        # [B, 400, d]
            seq_len = h.shape[1]
            pos = self.encoder.embed_positions.weight[:seq_len].unsqueeze(0)
            h = h + pos
            for layer in self.encoder.layers:
                out = layer(h, attention_mask=None, layer_head_mask=None)
                h = out[0] if isinstance(out, tuple) else out
            h = self.encoder.layer_norm(h)               # [B, 400, d]

            mean_pool = h.mean(dim=1)                    # [B, d]
            attn_w = torch.softmax(self.attn_pool(h), dim=1)  # [B, 400, 1]
            attn_pool = (h * attn_w).sum(dim=1)          # [B, d]
            tail = h[:, -80:, :]                         # [B, 80, d] = last 1.6s
            t_c = tail.transpose(1, 2)                   # [B, d, 80]
            t_c = self.tail_dw_conv(t_c)[:, :, :80]      # strictly causal
            t_c = self.tail_pw_conv(F.gelu(t_c)).transpose(1, 2)
            tail = self.tail_norm(tail + t_c)
            bin0 = tail[:, 0:20, :].mean(dim=1)          # [-1.6s .. -1.2s]
            bin1 = tail[:, 20:40, :].mean(dim=1)         # [-1.2s .. -0.8s]
            bin2 = tail[:, 40:60, :].mean(dim=1)         # [-0.8s .. -0.4s]
            bin3 = tail[:, 60:80, :].mean(dim=1)         # [-0.4s ..  0.0s]
            return self.pool_norm(torch.cat([mean_pool, attn_pool, bin0, bin1, bin2, bin3], dim=-1))

        def forward(self, input_features: torch.Tensor) -> torch.Tensor:
            feat = self.drop(self.encode_pooled(input_features))
            z_ign = self.ign_head(feat)  # [B, 1]
            z_eot = self.eot_head(feat)  # [B, 1]
            return torch.cat([z_ign, z_eot], dim=-1)  # [B, 2] = [z_ign, z_eot]

    return FactoredAudioModel(base_id)


def _bernoulli_kl_loss(torch, F, student_z, teacher_z):
    p_t = torch.sigmoid(teacher_z).detach()
    p_c = p_t.clamp(1e-6, 1.0 - 1e-6)
    entropy = -(p_c * torch.log(p_c) + (1.0 - p_c) * torch.log(1.0 - p_c))
    ce = F.binary_cross_entropy_with_logits(student_z, p_t, reduction="none")
    return (ce - entropy).clamp(min=0.0)


def _make_weighted_loader(ds, batch_size: int, num_workers: int, shuffle: bool = True):
    _, torch, _, _, _, _, DataLoader, _, WeightedRandomSampler, _, _ = _import_torch_stack()
    weights = [float(r.get("weight", 1.0)) for r in ds.items]
    has_non_unit = any(abs(w - 1.0) > 1e-6 for w in weights)
    if shuffle and has_non_unit:
        sampler = WeightedRandomSampler(
            weights=torch.tensor(weights, dtype=torch.double),
            num_samples=len(ds),
            replacement=True,
        )
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def _eval_head(model, dl, device, head_idx: int, torch):
    model.eval()
    zs, ys = [], []
    with torch.no_grad():
        for feats, y_ign, y_eot, *_ in dl:
            logits = model(feats.to(device))
            zs.append(logits[:, head_idx].cpu().numpy())
            ys.append((y_eot if head_idx == 1 else y_ign).numpy())
    return np.concatenate(zs), np.concatenate(ys)


def _precompute_teacher_logits(model, ds, device, batch_size: int, num_workers: int, torch):
    _, _, _, _, _, _, DataLoader, _, _, _, _ = _import_torch_stack()
    # Temporarily disable random augmentation while caching deterministic teacher anchor logits
    prev_train = ds.is_train
    ds.is_train = False
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    z_ign_all, z_eot_all = [], []
    with torch.no_grad():
        for feats, *_ in dl:
            lg = model(feats.to(device))
            z_ign_all.append(lg[:, 0].cpu().numpy())
            z_eot_all.append(lg[:, 1].cpu().numpy())
    ds.is_train = prev_train
    return np.concatenate(z_ign_all, axis=0), np.concatenate(z_eot_all, axis=0)


# ---------------------------------------------------------------------------
# ONNX FP32 -> Q8 Export, Direct Q8 Calibration & 20-WAV Golden Parity Bundle
# ---------------------------------------------------------------------------

def export_and_calibrate_bundle(
    model,
    name: str,
    lic: str,
    model_version: str,
    dev_calib_eot_items: list[dict[str, Any]],
    dev_calib_ign_items: list[dict[str, Any]],
    pcm_path: Path | None,
    rirs_catalog: dict[str, dict[str, list[str]]],
    keep_fp32: bool = False,
) -> Path:
    ort, torch, _, _, QuantType, quantize_dynamic, _, _, _, _, _ = _import_torch_stack()

    model = model.to("cpu").float().eval()
    out_dir = BUNDLE_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "model_fp32.onnx"
    q8_path = out_dir / "model_q8.onnx"

    dummy = torch.zeros((1, N_MELS, N_FRAMES), dtype=torch.float32)
    with torch.no_grad():
        pt_ref = model(dummy).numpy()

    torch.onnx.export(
        model,
        (dummy,),
        str(fp32_path),
        input_names=["input_features"],
        output_names=["logits"],
        dynamic_axes={"input_features": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # Verify PyTorch vs FP32 ONNX exact parity (< 1e-4)
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    onnx_ref = sess_fp32.run(None, {"input_features": dummy.numpy()})[0]
    fp32_diff = float(np.max(np.abs(pt_ref - onnx_ref)))
    assert fp32_diff < 1e-4, f"FP32 ONNX export parity failed: max_abs_diff={fp32_diff:.6f}"
    del sess_fp32

    quantize_dynamic(str(fp32_path), str(q8_path), weight_type=QuantType.QInt8)
    if not keep_fp32:
        fp32_path.unlink(missing_ok=True)

    sess_q8 = ort.InferenceSession(str(q8_path), providers=["CPUExecutionProvider"])
    q8_ref = sess_q8.run(None, {"input_features": dummy.numpy()})[0]
    q8_diff = float(np.max(np.abs(pt_ref - q8_ref)))
    print(f"  [ONNX Export] FP32 max_diff={fp32_diff:.2e} | Q8 max_diff={q8_diff:.4f}", flush=True)

    pcm_mmap = np.memmap(pcm_path, dtype=np.int16, mode="r") if (pcm_path and pcm_path.exists()) else None
    ami_holds_mmap = np.memmap(AMI_HOLDS_PCM, dtype=np.int16, mode="r") if AMI_HOLDS_PCM.exists() else None
    file_cache = _AudioFileLRU(max_items=512)

    def run_q8_item(item: dict[str, Any]):
        rng = np.random.default_rng(stable_seed(item["uid"]))
        pcm = render_item_pcm(
            item,
            pcm_mmap,
            rirs_catalog,
            file_cache,
            is_train=False,
            rng=rng,
            ami_holds_mmap=ami_holds_mmap,
        )
        feats = log_mel_rust_exact(pcm)
        lg = sess_q8.run(None, {"input_features": feats[None, :, :]})[0][0]
        return pcm, feats, float(lg[0]), float(lg[1])

    # 1. Independent Q8 Platt calibration for EOT on untouched real-speech dev_calib
    eot_z, eot_y = [], []
    eot_cache = []
    for item in dev_calib_eot_items:
        pcm, feats, z_i, z_e = run_q8_item(item)
        eot_z.append(z_e)
        eot_y.append(int(item["label_eot"]))
        eot_cache.append((item, pcm, z_i, z_e))
    T_eot, eot_bias = fit_platt_scaling(eot_z, eot_y)
    raw_eot_m = binary_metrics_from_logit(eot_z, eot_y, 1.0, 0.0)
    cal_eot_m = binary_metrics_from_logit(eot_z, eot_y, T_eot, eot_bias)
    print(
        f"  [Q8 Calib EOT (dev_calib n={len(eot_y)})] raw={raw_eot_m} -> "
        f"T_eot={T_eot:.6f} eot_bias={eot_bias:+.6f} cal={cal_eot_m}",
        flush=True,
    )

    # 2. Independent Q8 Platt calibration for IGNORE on meeting/file-disjoint dev_calib_ign
    ign_z, ign_y = [], []
    ign_cache = []
    for item in dev_calib_ign_items:
        pcm, feats, z_i, z_e = run_q8_item(item)
        ign_z.append(z_i)
        ign_y.append(int(item["label_ign"]))
        ign_cache.append((item, pcm, z_i, z_e))
    T_ign, ign_bias = fit_platt_scaling(ign_z, ign_y)
    raw_ign_m = binary_metrics_from_logit(ign_z, ign_y, 1.0, 0.0)
    cal_ign_m = binary_metrics_from_logit(ign_z, ign_y, T_ign, ign_bias)
    print(
        f"  [Q8 Calib IGN (disjoint dev_ign_calib n={len(ign_y)})] raw={raw_ign_m} -> "
        f"T_ign={T_ign:.6f} ign_bias={ign_bias:+.6f} cal={cal_ign_m}",
        flush=True,
    )

    # 3. Build 20-WAV Golden Parity Fixture (parity_00.wav .. parity_19.wav)
    # Coverage: 5 active complete, 5 active incomplete, 4 AMI SDM, 2 RIR reverb, 2 noise, 2 pure/hiss silence
    selected_pcms: list[np.ndarray] = []

    def take_pcms(cache, pred_fn, limit: int):
        got = 0
        for it, pcm, z_i, z_e in cache:
            if got >= limit:
                break
            if pred_fn(it, z_i, z_e):
                selected_pcms.append(pcm)
                got += 1

    take_pcms(eot_cache, lambda it, *_: it["label_eot"] == 1, 5)
    take_pcms(eot_cache, lambda it, *_: it["label_eot"] == 0, 5)
    take_pcms(ign_cache, lambda it, *_: it["kind"] == "ami_sdm", 4)
    take_pcms(ign_cache, lambda it, *_: it["kind"] == "ami_ihm_rir", 2)
    take_pcms(ign_cache, lambda it, *_: it["kind"] == "ambient_noise", 2)

    # Pure silence (1.0 s zeros) + low-level mic hiss (-72 dBFS)
    selected_pcms.append(np.zeros(SAMPLE_RATE, dtype=np.int16))
    hiss_rng = np.random.default_rng(20261222)
    hiss_amp = 10.0 ** (-72.0 / 20.0)
    selected_pcms.append(f32_to_i16(hiss_rng.normal(0.0, hiss_amp, size=2 * SAMPLE_RATE).astype(np.float32)))

    # Pad to exactly 20 entries if any category had fewer items (e.g. tiny custom dataset)
    for it, pcm, _, _ in eot_cache + ign_cache:
        if len(selected_pcms) >= 20:
            break
        selected_pcms.append(pcm)
    selected_pcms = selected_pcms[:20]

    parity_entries: list[dict[str, Any]] = []
    for idx, pcm in enumerate(selected_pcms):
        wav_name = f"parity_{idx:02d}.wav"
        wav_path = out_dir / wav_name
        write_wav_i16_16k(wav_path, pcm)
        # Re-read exact WAV bytes from disk so Rust parity checks exact on-disk int16 samples!
        disk_pcm = decode_audio_to_i16_16k(wav_path)
        feats = log_mel_rust_exact(disk_pcm)
        feat_sum = float(np.sum(feats, dtype=np.float64))
        lg = sess_q8.run(None, {"input_features": feats[None, :, :]})[0][0]
        p_resp, p_wait, p_ign = factored2_distribution(
            float(lg[0]), float(lg[1]), T_ign, ign_bias, T_eot, eot_bias, 0.0
        )
        parity_entries.append({
            "audio_file": wav_name,
            "expected_feature_sum": round(feat_sum, 6),
            "expected_respond_prob": p_resp,
            "expected_wait_prob": p_wait,
            "expected_ignore_prob": p_ign,
            "max_feature_sum_delta": 2.5,
            "max_logit_delta": 0.15,
            "max_prob_delta": 0.02,
        })

    validate_audio_parity_entries(parity_entries)
    (out_dir / "parity_fixture.json").write_text(json.dumps(parity_entries, indent=2), encoding="utf-8")

    # 4. Write exact audio_manifest.json (manifest_version: 1, format: "factored_2")
    sha = hashlib.sha256(q8_path.read_bytes()).hexdigest()
    manifest = {
        "manifest_version": 1,
        "model_id": name,
        "model_version": model_version,
        "license": lic,
        "onnx_file": "model_q8.onnx",
        "onnx_sha256": sha,
        "models_ignore": True,
        "format": "factored_2",
        "respond_index": 1,
        "ignore_index": 0,
        "sample_rate_hz": SAMPLE_RATE,
        "window_ms": WINDOW_MS,
        "temperature": T_eot,
        "eot_bias": eot_bias,
        "ignore_temperature": T_ign,
        "ignore_bias": ign_bias,
        "ignore_prior_shift": 0.0,
        "threshold": 0.5,
    }
    validate_audio_manifest(manifest)
    (out_dir / "audio_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    sz_mb = q8_path.stat().st_size / (1024 * 1024)
    print(
        f"  EXPORTED {name}: Q8={sz_mb:.1f} MB | parity={len(parity_entries)} WAVs | "
        f"audio_manifest.json=VALID -> {out_dir}",
        flush=True,
    )
    del sess_q8
    return out_dir


# ---------------------------------------------------------------------------
# Full Two-Stage Training (Stage 1 -> Stage 2A -> Stage 2B with KL Anchor)
# ---------------------------------------------------------------------------

def train_and_export_audio_v1(
    model_key: str,
    spec: dict[str, Any],
    splits: dict[str, list[dict[str, Any]]],
    pcm_path: Path,
    rirs_catalog: dict[str, dict[str, list[str]]],
    kl_weight: float = 1.0,
    max_eot_drift: float = 0.015,
    num_workers: int = 4,
    skip_stage1_if_cached: bool = True,
    output_name: str | None = None,
    stage1_ckpt_name: str | None = None,
    model_version: str = "v2-3class-q8",
    telephony_prob: float = 0.30,
    keep_fp32: bool = False,
) -> Path:
    _, torch, _, F, _, _, DataLoader, _, _, _, get_cosine_schedule_with_warmup = _import_torch_stack()
    device = _get_device(torch)
    t0 = time.perf_counter()

    name = output_name or spec["name"]
    base_id = spec["base_id"]
    bs = spec["bs"]
    grad_accum = spec["grad_accum"]

    print(
        f"\n================ KAIROS AUDIO ({model_version}): {name} ({base_id}, device={device}, "
        f"bs={bs}x{grad_accum}, kl={kl_weight}, max_drift={max_eot_drift}, tel_p={telephony_prob}) ================",
        flush=True,
    )

    ds_s1_tr = make_audio_dataset(splits["s1_train"], pcm_path, rirs_catalog, is_train=True, telephony_prob=telephony_prob)
    ds_dev_eot = make_audio_dataset(splits["dev_model_eot"], pcm_path, rirs_catalog, is_train=False, telephony_prob=0.0)
    ds_s2_tr = make_audio_dataset(splits["s2_train"], pcm_path, rirs_catalog, is_train=True, telephony_prob=telephony_prob)
    ds_dev_ign = make_audio_dataset(splits["dev_model_ign"], pcm_path, rirs_catalog, is_train=False, telephony_prob=0.0)

    dl_s1_tr = _make_weighted_loader(ds_s1_tr, batch_size=bs, num_workers=num_workers, shuffle=True)
    dl_dev_eot = DataLoader(ds_dev_eot, batch_size=32, shuffle=False, num_workers=num_workers)
    dl_dev_ign = DataLoader(ds_dev_ign, batch_size=32, shuffle=False, num_workers=num_workers)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    s1_ckpt_path = CKPT_DIR / f"{stage1_ckpt_name or spec['name']}_stage1.pt"
    s2_ckpt_path = CKPT_DIR / f"{name}_stage2.pt"

    model = build_factored_audio_model(base_id).to(device)

    # ---- STAGE 1: Clean Binary EOT on Real Active Speech ----
    if skip_stage1_if_cached and s1_ckpt_path.exists():
        print(f"  [Stage 1] Loading cached Stage-1 checkpoint {s1_ckpt_path}", flush=True)
        ckpt = torch.load(s1_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model = model.to(device)
    else:
        print(f"  [Stage 1] Training binary EOT on {len(ds_s1_tr)} active speech clips...", flush=True)
        for p in model.ign_head.parameters():
            p.requires_grad = False
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=spec["stage1_lr"],
            weight_decay=0.01,
        )
        steps_per_ep = math.ceil(len(dl_s1_tr) / grad_accum)
        total_steps = steps_per_ep * spec["stage1_epochs"]
        sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.08), total_steps)

        best_s1_nll = 1e9
        best_s1_state = None
        for ep in range(spec["stage1_epochs"]):
            model.train()
            loss_sum = 0.0
            opt.zero_grad()
            for step_i, (feats, _, y_eot, *_) in enumerate(dl_s1_tr, start=1):
                logits = model(feats.to(device))
                z_eot = logits[:, 1]
                y_sm = y_eot.to(device) * 0.98 + 0.01
                loss = F.binary_cross_entropy_with_logits(z_eot, y_sm) / grad_accum
                loss.backward()
                loss_sum += float(loss.item()) * grad_accum
                if step_i % grad_accum == 0 or step_i == len(dl_s1_tr):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
            dz, dy = _eval_head(model, dl_dev_eot, device, head_idx=1, torch=torch)
            dm = binary_metrics_from_logit(dz, dy)
            print(f"    S1 ep {ep + 1}/{spec['stage1_epochs']} loss={loss_sum / len(dl_s1_tr):.4f} dev_eot={dm}", flush=True)
            if dm["nll"] < best_s1_nll:
                best_s1_nll = dm["nll"]
                best_s1_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_s1_state)
        torch.save(
            {"model_key": model_key, "base_id": base_id, "state_dict": best_s1_state, "stage1_eot_nll": best_s1_nll},
            s1_ckpt_path,
        )
        print(f"  [Stage 1] Saved checkpoint -> {s1_ckpt_path}", flush=True)
        model = model.to(device)

    s1_dz, s1_dy = _eval_head(model, dl_dev_eot, device, head_idx=1, torch=torch)
    s1_metrics = binary_metrics_from_logit(s1_dz, s1_dy)
    stage1_eot_nll = s1_metrics["nll"]
    print(
        f"  [Stage 1 Anchor] dev_eot={s1_metrics} (drift ceiling={stage1_eot_nll + max_eot_drift:.4f})",
        flush=True,
    )

    # Precompute frozen Stage-1 teacher z_eot logits aligned 1:1 with Stage-2 dataset
    print(f"  [Stage 1 Teacher] Caching frozen z_eot teacher logits on {len(ds_s2_tr)} Stage-2 clips...", flush=True)
    _, teacher_z_eot = _precompute_teacher_logits(model, ds_s2_tr, device, batch_size=32, num_workers=num_workers, torch=torch)
    ds_s2_tr.set_teacher_logits(teacher_z_eot)
    dl_s2_tr = _make_weighted_loader(ds_s2_tr, batch_size=bs, num_workers=num_workers, shuffle=True)

    # ---- STAGE 2A: Frozen-Encoder `ign_head` Warmup (0.0000 EOT Drift Baseline) ----
    print("  [Stage 2A] Frozen-encoder ign_head warmup (guaranteed 0.0000 EOT drift)...", flush=True)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.ign_head.parameters():
        p.requires_grad = True

    opt_2a = torch.optim.AdamW(model.ign_head.parameters(), lr=spec["stage2_head_lr"] * 2.0, weight_decay=0.01)
    s2a_epochs = 2
    sched_2a = get_cosine_schedule_with_warmup(opt_2a, int(len(dl_s2_tr) * s2a_epochs * 0.08), len(dl_s2_tr) * s2a_epochs)

    best_2a_nll = 1e9
    best_2a_ign_state = None
    for ep in range(s2a_epochs):
        model.eval()
        model.ign_head.train()
        loss_sum = 0.0
        for feats, y_ign, *_ in dl_s2_tr:
            with torch.no_grad():
                pooled = model.encode_pooled(feats.to(device))
            z_ign = model.ign_head(pooled.detach()).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(z_ign, y_ign.to(device) * 0.98 + 0.01)
            opt_2a.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.ign_head.parameters(), 1.0)
            opt_2a.step()
            sched_2a.step()
            loss_sum += float(loss.item())
        iz, iy = _eval_head(model, dl_dev_ign, device, head_idx=0, torch=torch)
        im = binary_metrics_from_logit(iz, iy)
        print(f"    S2A ep {ep + 1}/{s2a_epochs} ign_loss={loss_sum / len(dl_s2_tr):.4f} dev_ign={im}", flush=True)
        if im["nll"] < best_2a_nll:
            best_2a_nll = im["nll"]
            best_2a_ign_state = {k: v.detach().cpu().clone() for k, v in model.ign_head.state_dict().items()}

    model.ign_head.load_state_dict(best_2a_ign_state)
    stage2a_combined = best_2a_nll + stage1_eot_nll
    print(
        f"  [Stage 2A Baseline] dev_ign_nll={best_2a_nll:.4f} dev_eot_nll={stage1_eot_nll:.4f} "
        f"combined={stage2a_combined:.4f} drift=0.0000",
        flush=True,
    )

    # ---- STAGE 2B: Joint Low-LR Adaptation + KL Anchor + Strict Drift Gate ----
    print(
        f"  [Stage 2B] Joint low-LR adaptation with Bernoulli KL anchor (kl_weight={kl_weight}, "
        f"max_eot_drift={max_eot_drift:.4f})...",
        flush=True,
    )
    del opt_2a
    gc.collect()
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    for p in model.parameters():
        p.requires_grad = True
    trunk_params = (
        list(model.encoder.parameters())
        + list(model.attn_pool.parameters())
        + list(model.pool_norm.parameters())
    )
    opt_2b = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": spec["stage2_trunk_lr"], "weight_decay": 0.01},
            {"params": list(model.eot_head.parameters()), "lr": spec["stage2_trunk_lr"], "weight_decay": 0.01},
            {"params": list(model.ign_head.parameters()), "lr": spec["stage2_head_lr"], "weight_decay": 0.01},
        ]
    )
    steps_2b = math.ceil(len(dl_s2_tr) / grad_accum) * spec["stage2_epochs"]
    sched_2b = get_cosine_schedule_with_warmup(opt_2b, int(steps_2b * 0.10), steps_2b)

    best_2b_combined = stage2a_combined
    best_2b_state = None
    best_2b_meta = None

    for ep in range(spec["stage2_epochs"]):
        model.train()
        loss_sum = ign_sum = eot_sum = kl_sum = 0.0
        opt_2b.zero_grad()
        for step_i, (feats, y_ign, y_eot, m_eot, t_eot, _, _) in enumerate(dl_s2_tr, start=1):
            feats_d = feats.to(device)
            y_ign_d = y_ign.to(device)
            y_eot_d = y_eot.to(device)
            m_eot_d = m_eot.to(device)
            t_eot_d = t_eot.to(device)

            logits = model(feats_d)
            z_ign = logits[:, 0]
            z_eot = logits[:, 1]

            l_ign = F.binary_cross_entropy_with_logits(z_ign, y_ign_d * 0.98 + 0.01)
            eot_row = F.binary_cross_entropy_with_logits(z_eot, y_eot_d * 0.98 + 0.01, reduction="none")
            l_eot = (eot_row * m_eot_d).sum() / m_eot_d.sum().clamp(min=1.0)

            kl_row = _bernoulli_kl_loss(torch, F, z_eot, t_eot_d)
            kl_w = torch.where(m_eot_d > 0.5, torch.ones_like(m_eot_d), torch.full_like(m_eot_d, 0.25))
            l_kl = (kl_row * kl_w).sum() / kl_w.sum().clamp(min=1.0)

            loss = (l_ign + l_eot + kl_weight * l_kl) / grad_accum
            loss.backward()
            loss_sum += float(loss.item()) * grad_accum
            ign_sum += float(l_ign.item())
            eot_sum += float(l_eot.item())
            kl_sum += float(l_kl.item())

            if step_i % grad_accum == 0 or step_i == len(dl_s2_tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_2b.step()
                sched_2b.step()
                opt_2b.zero_grad()

        ez, ey = _eval_head(model, dl_dev_eot, device, head_idx=1, torch=torch)
        iz, iy = _eval_head(model, dl_dev_ign, device, head_idx=0, torch=torch)
        em = binary_metrics_from_logit(ez, ey)
        im = binary_metrics_from_logit(iz, iy)
        drift = em["nll"] - stage1_eot_nll
        combined = im["nll"] + em["nll"]
        gate_ok = drift <= max_eot_drift
        status = "PASS" if gate_ok else "REJECT_DRIFT"
        print(
            f"    S2B ep {ep + 1}/{spec['stage2_epochs']} loss={loss_sum / len(dl_s2_tr):.4f} "
            f"(ign={ign_sum / len(dl_s2_tr):.4f} eot={eot_sum / len(dl_s2_tr):.4f} kl={kl_sum / len(dl_s2_tr):.4f}) "
            f"dev_eot={em} (drift={drift:+.4f}) dev_ign={im} combined={combined:.4f} [{status}]",
            flush=True,
        )
        if gate_ok and combined < best_2b_combined:
            best_2b_combined = combined
            best_2b_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_2b_meta = {"epoch": ep + 1, "eot": em, "ign": im, "drift": round(drift, 4)}

    if best_2b_state is not None:
        print(
            f"  [Winner] Stage 2B ep {best_2b_meta['epoch']} (drift={best_2b_meta['drift']:+.4f}, "
            f"combined={best_2b_combined:.4f})",
            flush=True,
        )
        model.load_state_dict(best_2b_state)
        winner_state = best_2b_state
    else:
        print(
            f"  [Winner] Stage 2A zero-drift fallback (drift=0.0000, combined={stage2a_combined:.4f})",
            flush=True,
        )
        ckpt1 = torch.load(s1_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt1["state_dict"], strict=True)
        model.ign_head.load_state_dict(best_2a_ign_state)
        winner_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Save Stage-2 checkpoint for future fast --fine-tune-from personalization
    torch.save(
        {
            "model_key": model_key,
            "name": name,
            "base_id": base_id,
            "lic": spec["lic"],
            "stage1_eot_nll": stage1_eot_nll,
            "state_dict": winner_state,
        },
        s2_ckpt_path,
    )
    print(f"  [Stage 2] Saved checkpoint for future --fine-tune-from -> {s2_ckpt_path}", flush=True)

    out_dir = export_and_calibrate_bundle(
        model=model,
        name=name,
        lic=spec["lic"],
        model_version=model_version,
        dev_calib_eot_items=splits["dev_calib_eot"],
        dev_calib_ign_items=splits["dev_calib_ign"],
        pcm_path=pcm_path,
        rirs_catalog=rirs_catalog,
        keep_fp32=keep_fp32,
    )
    print(f"  FINISHED {name} in {time.perf_counter() - t0:.0f}s", flush=True)

    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return out_dir


# ---------------------------------------------------------------------------
# Fast KL-Anchored User Personalization (--fine-tune-from)
# ---------------------------------------------------------------------------

def personalize_from_checkpoint(
    ckpt_path: Path,
    extra_splits: dict[str, list[dict[str, Any]]],
    base_splits: dict[str, list[dict[str, Any]]],
    pcm_path: Path | None,
    rirs_catalog: dict[str, dict[str, list[str]]],
    personalize_epochs: int = 3,
    personalize_lr: float = 1.0e-5,
    kl_weight: float = 1.0,
    replay_size: int = 4000,
    max_eot_drift: float = 0.02,
    num_workers: int = 4,
    output_name: str | None = None,
    model_version: str = "v4-3class-q8",
    batch_size: int = 12,
    keep_fp32: bool = False,
) -> Path:
    _, torch, _, F, _, _, DataLoader, _, _, _, get_cosine_schedule_with_warmup = _import_torch_stack()
    device = _get_device(torch)
    t0 = time.perf_counter()

    if not extra_splits["train"]:
        raise ValueError("--fine-tune-from requires at least one training clip in --extra-dataset")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_id = ckpt["base_id"]
    lic = ckpt.get("lic", "mit")
    base_name = ckpt.get("name", ckpt_path.stem.replace("_stage2", ""))
    out_name = output_name or f"{base_name}-personalized"

    print(
        f"\n================ PERSONALIZE: {out_name} from {ckpt_path} "
        f"(user_train={len(extra_splits['train'])}, replay={replay_size}, epochs={personalize_epochs}) ================",
        flush=True,
    )

    model = build_factored_audio_model(base_id).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)

    # Build replay buffer from base Stage-2 train split + user train items
    rng = random.Random(stable_seed(f"replay:{out_name}"))
    base_pool = list(base_splits["s2_train"])
    rng.shuffle(base_pool)
    replay_items = [dict(r, _is_replay=1.0) for r in base_pool[: min(replay_size, len(base_pool))]]
    user_items = [dict(r, _is_replay=0.0) for r in extra_splits["train"]]

    # Balance user influence: if user dataset is small, ensure user clips aren't drowned out by replay
    if user_items and replay_items:
        target_user_weight = max(1.0, (len(replay_items) * 0.35) / max(1.0, sum(r.get("weight", 1.0) for r in user_items)))
        for r in user_items:
            r["weight"] = float(r.get("weight", 1.0)) * min(target_user_weight, 8.0)

    pers_items = user_items + replay_items
    ds_pers = make_audio_dataset(pers_items, pcm_path, rirs_catalog, is_train=True)

    # Precompute frozen base teacher logits [z_ign, z_eot] for KL anchor on replay buffer
    t_ign, t_eot = _precompute_teacher_logits(model, ds_pers, device, batch_size=max(batch_size, 16), num_workers=num_workers, torch=torch)
    ds_pers.set_teacher_logits(t_eot, t_ign)

    dev_eot_items = list(base_splits["dev_model_eot"]) + [
        r for r in extra_splits["dev_model"] if r["label_ign"] == 0 and r["mask_eot"] == 1
    ]
    dev_ign_items = list(base_splits["dev_model_ign"]) + list(extra_splits["dev_model"])
    ds_dev_eot = make_audio_dataset(dev_eot_items, pcm_path, rirs_catalog, is_train=False)
    ds_dev_ign = make_audio_dataset(dev_ign_items, pcm_path, rirs_catalog, is_train=False)

    grad_accum = max(1, 24 // max(1, batch_size))
    dl_pers = _make_weighted_loader(ds_pers, batch_size=batch_size, num_workers=num_workers, shuffle=True)
    dl_dev_eot = DataLoader(ds_dev_eot, batch_size=max(batch_size, 16), shuffle=False, num_workers=num_workers)
    dl_dev_ign = DataLoader(ds_dev_ign, batch_size=max(batch_size, 16), shuffle=False, num_workers=num_workers)

    base_ez, base_ey = _eval_head(model, dl_dev_eot, device, head_idx=1, torch=torch)
    base_iz, base_iy = _eval_head(model, dl_dev_ign, device, head_idx=0, torch=torch)
    base_eot_m = binary_metrics_from_logit(base_ez, base_ey)
    base_ign_m = binary_metrics_from_logit(base_iz, base_iy)
    print(f"  [Base Before Personalization] dev_eot={base_eot_m} dev_ign={base_ign_m}", flush=True)

    trunk_params = (
        list(model.encoder.parameters())
        + list(model.attn_pool.parameters())
        + list(model.pool_norm.parameters())
    )
    opt = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": personalize_lr, "weight_decay": 0.01},
            {"params": list(model.eot_head.parameters()), "lr": personalize_lr * 3.0, "weight_decay": 0.01},
            {"params": list(model.ign_head.parameters()), "lr": personalize_lr * 5.0, "weight_decay": 0.01},
        ]
    )
    total_steps = max(1, (len(dl_pers) + grad_accum - 1) // grad_accum) * personalize_epochs
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.10), total_steps)

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_combined = base_eot_m["nll"] + base_ign_m["nll"]

    for ep in range(personalize_epochs):
        model.train()
        loss_sum = 0.0
        opt.zero_grad()
        for step_idx, (feats, y_ign, y_eot, m_eot, t_eot_b, t_ign_b, is_rep) in enumerate(dl_pers):
            feats_d = feats.to(device)
            y_ign_d = y_ign.to(device)
            y_eot_d = y_eot.to(device)
            m_eot_d = m_eot.to(device)
            t_eot_d = t_eot_b.to(device)
            t_ign_d = t_ign_b.to(device)
            is_rep_d = is_rep.to(device)

            logits = model(feats_d)
            z_ign = logits[:, 0]
            z_eot = logits[:, 1]

            l_ign = F.binary_cross_entropy_with_logits(z_ign, y_ign_d * 0.98 + 0.01)
            eot_row = F.binary_cross_entropy_with_logits(z_eot, y_eot_d * 0.98 + 0.01, reduction="none")
            l_eot = (eot_row * m_eot_d).sum() / m_eot_d.sum().clamp(min=1.0)

            # Anchor BOTH heads on replay rows so personalization never forgets base EOT or IGNORE
            kl_eot = _bernoulli_kl_loss(torch, F, z_eot, t_eot_d) * is_rep_d
            kl_ign = _bernoulli_kl_loss(torch, F, z_ign, t_ign_d) * is_rep_d
            rep_denom = is_rep_d.sum().clamp(min=1.0)
            l_kl = (kl_eot.sum() + kl_ign.sum()) / rep_denom

            loss = l_ign + l_eot + kl_weight * l_kl
            (loss / grad_accum).backward()
            loss_sum += float(loss.item())
            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(dl_pers):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()

        ez, ey = _eval_head(model, dl_dev_eot, device, head_idx=1, torch=torch)
        iz, iy = _eval_head(model, dl_dev_ign, device, head_idx=0, torch=torch)
        em = binary_metrics_from_logit(ez, ey)
        im = binary_metrics_from_logit(iz, iy)
        drift = em["nll"] - base_eot_m["nll"]
        combined = em["nll"] + im["nll"]
        gate_ok = drift <= max_eot_drift
        print(
            f"    Pers ep {ep + 1}/{personalize_epochs} loss={loss_sum / len(dl_pers):.4f} "
            f"dev_eot={em} (drift={drift:+.4f}) dev_ign={im} [{'PASS' if gate_ok else 'REJECT_DRIFT'}]",
            flush=True,
        )
        if gate_ok and combined <= best_combined + 0.005:
            best_combined = min(best_combined, combined)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    pers_ckpt = CKPT_DIR / f"{out_name}_stage2.pt"
    torch.save(
        {
            "model_key": ckpt.get("model_key", "tiny"),
            "name": out_name,
            "base_id": base_id,
            "lic": lic,
            "state_dict": best_state,
        },
        pers_ckpt,
    )

    calib_eot = list(base_splits["dev_calib_eot"]) + [
        r for r in extra_splits["dev_calib"] if r["label_ign"] == 0 and r["mask_eot"] == 1
    ]
    calib_ign = list(base_splits["dev_calib_ign"]) + list(extra_splits["dev_calib"])
    out_dir = export_and_calibrate_bundle(
        model=model,
        name=out_name,
        lic=lic,
        model_version=model_version,
        dev_calib_eot_items=calib_eot,
        dev_calib_ign_items=calib_ign,
        pcm_path=pcm_path,
        rirs_catalog=rirs_catalog,
        keep_fp32=keep_fp32,
    )
    print(f"  PERSONALIZED {out_name} in {time.perf_counter() - t0:.0f}s -> {out_dir}", flush=True)
    return out_dir


# ---------------------------------------------------------------------------
# Fast ONNX FP32 + QInt8 Smoke Test (~10s on Apple Silicon)
# ---------------------------------------------------------------------------

def run_onnx_smoke_test(model_key: str = "tiny") -> dict[str, Any]:
    ort, torch, _, _, QuantType, quantize_dynamic, _, _, _, _, _ = _import_torch_stack()
    spec = MODEL_SPECS[model_key]
    t0 = time.perf_counter()
    print(f"\n=== ONNX FP32 + Q8 SMOKE TEST ({model_key}: {spec['base_id']}) ===", flush=True)
    model = build_factored_audio_model(spec["base_id"]).eval()

    # Deterministic synthetic waveforms: speech-like multi-sine + pure silence
    t = np.arange(32000, dtype=np.float32) / SAMPLE_RATE
    wave_sig = f32_to_i16(0.35 * np.sin(2.0 * math.pi * 220.0 * t) + 0.15 * np.sin(2.0 * math.pi * 880.0 * t))
    f_sig = log_mel_rust_exact(wave_sig)[None, :, :]
    f_sil = log_mel_rust_exact(np.zeros(16000, dtype=np.int16))[None, :, :]
    batch = np.concatenate([f_sig, f_sil], axis=0)

    with torch.no_grad():
        pt_out = model(torch.from_numpy(batch)).numpy()

    with tempfile.TemporaryDirectory() as td:
        fp32_p = Path(td) / "smoke_fp32.onnx"
        q8_p = Path(td) / "smoke_q8.onnx"
        torch.onnx.export(
            model,
            (torch.from_numpy(f_sig),),
            str(fp32_p),
            input_names=["input_features"],
            output_names=["logits"],
            dynamic_axes={"input_features": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        sess_fp32 = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"])
        fp32_out = sess_fp32.run(None, {"input_features": batch})[0]
        max_fp32_diff = float(np.max(np.abs(pt_out - fp32_out)))
        assert max_fp32_diff < 1e-4, f"FP32 ONNX diff too large: {max_fp32_diff}"

        quantize_dynamic(str(fp32_p), str(q8_p), weight_type=QuantType.QInt8)
        sess_q8 = ort.InferenceSession(str(q8_p), providers=["CPUExecutionProvider"])
        # Warmup + 10-run CPU latency benchmark on batch=1
        _ = sess_q8.run(None, {"input_features": f_sig})
        t_lat = time.perf_counter()
        for _ in range(10):
            q8_one = sess_q8.run(None, {"input_features": f_sig})[0]
        lat_ms = (time.perf_counter() - t_lat) * 100.0
        q8_out = sess_q8.run(None, {"input_features": batch})[0]
        max_q8_diff = float(np.max(np.abs(pt_out - q8_out)))
        q8_mb = q8_p.stat().st_size / (1024 * 1024)
        fp32_mb = fp32_p.stat().st_size / (1024 * 1024)

    res = {
        "model_key": model_key,
        "fp32_mb": round(fp32_mb, 2),
        "q8_mb": round(q8_mb, 2),
        "max_fp32_diff": max_fp32_diff,
        "max_q8_diff": round(max_q8_diff, 5),
        "cpu_lat_ms": round(lat_ms, 2),
        "output_shape": list(q8_one.shape),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(
        f"SMOKE TEST PASSED: {model_key} | FP32={res['fp32_mb']}MB -> Q8={res['q8_mb']}MB | "
        f"fp32_max_diff={max_fp32_diff:.2e} (< 1e-4) | q8_max_diff={res['max_q8_diff']:.5f} | "
        f"CPU_lat={res['cpu_lat_ms']:.1f}ms | shape={res['output_shape']} | elapsed={res['elapsed_s']}s",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Offline Self-Test (--self-test)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    """
    Offline self-test verifying:
      1. Exact Rust-parity `log_mel_rust_exact()` against all `features.rs` / `onnx.rs` invariants.
      2. `AudioManifest` (manifest_version: 1, factored_2) schema validation.
      3. `AudioParityEntry` schema validation.
      4. `Factored2` Platt math matching `crates/turn-adapters/src/onnx/eot.rs::tests::independent_platt_heads`.
      5. `--extra-dataset` JSONL loader + automatic 44.1 kHz stereo -> 16 kHz mono resampling.
      6. `fit_platt_scaling()` and holdout guardrails.
      7. `MODEL_SPECS` registers tiny / base / small with one consistent schema and unique bundle names.
    """
    # 1. Rust features.rs / onnx.rs exact log_mel tests
    silence = log_mel_rust_exact(np.array([], dtype=np.int16))
    assert silence.shape == (80, 800) and silence.dtype == np.float32
    assert float(np.max(np.abs(silence + 1.5))) < 1e-5, f"Empty silence not -1.5: min={silence.min()} max={silence.max()}"

    # Exact mirror of onnx.rs::tests::features
    tone_pcm = np.tile(np.array([0, 12000, 0, -12000], dtype=np.int16), 4000)
    tone = log_mel_rust_exact(tone_pcm)
    assert tone.shape == (80, 800) and np.all(np.isfinite(tone))
    assert bool(np.any((tone[:, 750] > 1.0) & (tone[:, 0] < 0.0))), "Tone energy alignment mismatch"

    # Exact mirror of features.rs::hiss_stays_below_normal_speech_energy
    def peak(amp: int) -> float:
        p = np.tile(np.array([amp, amp, -amp, -amp], dtype=np.int16), 32000)
        return float(np.max(log_mel_rust_exact(p)))

    hiss_peak = peak(16)
    speech_peak = peak(1600)
    assert hiss_peak + 0.12 < speech_peak, f"Hiss guard failed: hiss={hiss_peak:.4f}, speech={speech_peak:.4f}"

    # Tail truncation (> 128000 samples takes exact last 128000)
    long_pcm = np.concatenate([np.full(5000, 10000, dtype=np.int16), np.zeros(128000, dtype=np.int16)])
    assert float(np.max(np.abs(log_mel_rust_exact(long_pcm) + 1.5))) < 1e-5

    # Deterministic chirp waveform check
    idx = np.arange(24000, dtype=np.float64)
    chirp = np.round(14000.0 * np.sin(2.0 * math.pi * (200.0 + 1200.0 * (idx / 24000.0)) * (idx / 16000.0))).astype(np.int16)
    chirp_mel = log_mel_rust_exact(chirp)
    assert np.all(np.isfinite(chirp_mel)) and chirp_mel.shape == (80, 800)

    # 2. Factored2 Platt math (exact match to Rust eot.rs::tests::independent_platt_heads)
    pr, pw, pi = factored2_distribution(
        z_ign=2.0, z_eot=8.0,
        ignore_temperature=2.0, ignore_bias=-2.0,
        temperature=4.0, eot_bias=-1.0, ignore_prior_shift=1.0,
    )
    assert abs(pi - 0.5) < 1e-12
    assert abs((pr / pw) - math.exp(1.0)) < 1e-10
    assert abs((pr + pw + pi) - 1.0) < 1e-12

    # 3. Platt scaling convergence test
    rng_p = np.random.default_rng(42)
    z_syn = rng_p.normal(0.0, 3.0, size=400)
    p_true = sigmoid_np(z_syn / 2.2 - 0.6)
    y_syn = (rng_p.random(400) < p_true).astype(np.int64)
    T_fit, b_fit = fit_platt_scaling(z_syn, y_syn)
    assert binary_metrics_from_logit(z_syn, y_syn, T_fit, b_fit)["nll"] < binary_metrics_from_logit(z_syn, y_syn)["nll"]

    # 4. AudioManifest & AudioParityEntry schema validation
    sample_manifest = {
        "manifest_version": 1,
        "model_id": "kairos-audio-tiny-v3",
        "model_version": "v1-3class-q8",
        "license": "mit",
        "onnx_file": "model_q8.onnx",
        "onnx_sha256": "a" * 64,
        "models_ignore": True,
        "format": "factored_2",
        "respond_index": 1,
        "ignore_index": 0,
        "sample_rate_hz": 16000,
        "window_ms": 8000,
        "temperature": 1.15,
        "eot_bias": -0.05,
        "ignore_temperature": 1.08,
        "ignore_bias": 0.12,
        "ignore_prior_shift": 0.0,
        "threshold": 0.5,
    }
    validate_audio_manifest(sample_manifest)
    validate_audio_parity_entries([{
        "audio_file": "parity_00.wav",
        "expected_feature_sum": float(np.sum(chirp_mel, dtype=np.float64)),
        "expected_respond_prob": pr,
        "expected_wait_prob": pw,
        "expected_ignore_prob": pi,
        "max_feature_sum_delta": 0.5,
        "max_logit_delta": 0.15,
        "max_prob_delta": 0.02,
    }])

    # 5. --extra-dataset loader + 44.1 kHz stereo -> 16 kHz mono resampling test
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        clips = tdir / "clips"
        clips.mkdir()
        wav_44k = clips / "user_01.wav"
        # Write 0.5 s stereo 44.1 kHz PCM-16 WAV using stdlib wave
        n_44k = 22050
        t44 = np.arange(n_44k, dtype=np.float32) / 44100.0
        ch_l = f32_to_i16(0.4 * np.sin(2.0 * math.pi * 440.0 * t44))
        ch_r = f32_to_i16(0.2 * np.sin(2.0 * math.pi * 440.0 * t44))
        stereo = np.stack([ch_l, ch_r], axis=1).reshape(-1)
        with wave.open(str(wav_44k), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            wf.writeframes(stereo.tobytes())

        manifest_jsonl = tdir / "manifest.jsonl"
        manifest_jsonl.write_text(
            json.dumps({
                "audio_path": "clips/user_01.wav",
                "label_eot": 1,
                "label_ign": 0,
                "group": "speaker_ryan",
                "speaker_id": "ryan",
                "split": "train",
                "weight": 2.0,
            }) + "\n" + json.dumps({
                "audio_path": "clips/user_01.wav",
                "label_eot": 0,
                "label_ign": 1,
                "group": "bg_room_01",
            }) + "\n",
            encoding="utf-8",
        )
        loaded = load_extra_datasets([str(manifest_jsonl)])
        assert len(loaded["train"]) >= 1
        row0 = loaded["train"][0]
        assert row0["mask_eot"] == 1 and row0["weight"] == 2.0 and row0["speaker_id"] == "ryan"
        decoded = decode_audio_to_i16_16k(row0["audio_path"])
        assert decoded.dtype == np.int16 and abs(decoded.shape[0] - 8000) <= 2, f"Bad resampled len={decoded.shape}"
        all_extra = loaded["train"] + loaded["dev_model"] + loaded["dev_calib"]
        ign_rows = [r for r in all_extra if r["label_ign"] == 1]
        assert len(ign_rows) == 1 and ign_rows[0]["mask_eot"] == 0

    # 6. Telephony band-limiting augmentation check (verifies high-freq >= 4.5 kHz attenuation)
    t_tel = np.arange(16000, dtype=np.float32) / SAMPLE_RATE
    hi_tone = f32_to_i16(0.5 * np.sin(2.0 * math.pi * 5500.0 * t_tel))
    tel_rng = np.random.default_rng(7)
    hi_filtered = apply_telephony_bandlimit(hi_tone, tel_rng)
    assert hi_filtered.shape == hi_tone.shape and hi_filtered.dtype == np.int16
    hi_in_rms = float(np.sqrt(np.mean((hi_tone.astype(np.float32) / 32768.0) ** 2)))
    hi_out_rms = float(np.sqrt(np.mean((hi_filtered.astype(np.float32) / 32768.0) ** 2)))
    assert hi_out_rms < hi_in_rms * 0.20, f"Telephony filter failed to attenuate 5.5 kHz: {hi_out_rms:.4f} vs {hi_in_rms:.4f}"

    # 7. Eval holdout guard check
    for forbidden in ("WearVox/clip.wav", "pipecat-ai/smart-turn-data-v3.2-test", "CANDOR/x.jsonl"):
        try:
            assert_not_holdout(forbidden)
            raise AssertionError(f"Holdout guard missed {forbidden}")
        except ValueError:
            pass

    # 8. Model registry check
    assert "small" in MODEL_SPECS, "Whisper-small backbone missing from MODEL_SPECS"
    assert MODEL_SPECS["small"]["base_id"] == "openai/whisper-small"
    assert MODEL_SPECS["small"]["name"] == "kairos-audio-small-v3"
    assert all(spec.keys() == MODEL_SPECS["tiny"].keys() for spec in MODEL_SPECS.values()), "MODEL_SPECS schema mismatch"
    assert len({spec["name"] for spec in MODEL_SPECS.values()}) == len(MODEL_SPECS), "Duplicate bundle name"

    print(
        f"SELF-TEST PASSED: log_mel_rust_exact (silence=-1.5, hiss={hiss_peak:.3f} < speech={speech_peak:.3f}, "
        f"chirp_sum={float(np.sum(chirp_mel, dtype=np.float64)):.4f}), AudioManifest v1, AudioParityEntry, "
        f"Factored2 Platt math, --extra-dataset 44.1kHz stereo->16kHz mono loader, MODEL_SPECS ({'/'.join(MODEL_SPECS)}), and holdout guards verified.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Kairos Audio v1: Commercial-Clean 3-Class (RESPOND/WAIT/IGNORE) Audio Judge Training & Q8 ONNX Export"
    )
    ap.add_argument("--models", nargs="+", choices=list(MODEL_SPECS.keys()), default=["tiny", "base"])
    ap.add_argument("--extra-dataset", action="append", default=[], help="Repeatable path to external/user JSONL audio manifest.")
    ap.add_argument("--fine-tune-from", type=str, default=None, help="Path to trained *_stage2.pt checkpoint for fast KL-anchored personalization.")
    ap.add_argument("--export-only-from", type=str, default=None, help="Path to trained *_stage2.pt checkpoint to export & Platt-calibrate without retraining.")
    ap.add_argument("--output-name", type=str, default=None, help="Optional bundle/checkpoint output name override.")
    ap.add_argument("--stage1-ckpt-name", type=str, default=None, help="Optional Stage-1 checkpoint base name to reuse (defaults to spec name).")
    ap.add_argument("--model-version", type=str, default="v2-3class-q8", help="Manifest model_version string.")
    ap.add_argument("--telephony-prob", type=float, default=0.30, help="Fraction of active train clips with symmetric telephony band-limiting.")
    ap.add_argument("--ignore-ratio", type=float, default=0.25, help="Target IGNORE fraction in Stage-2 training (default 0.25).")
    ap.add_argument("--smartturn-shards", type=int, default=32)
    ap.add_argument("--ami-sdm-shards", type=int, default=27)
    ap.add_argument("--max-ami-sdm", type=int, default=10000)
    ap.add_argument("--max-ami-ihm", type=int, default=6000)
    ap.add_argument("--english-only", action="store_true", help="Restrict SmartTurn human clips to language=='eng'.")
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--max-eot-drift", type=float, default=0.015)
    ap.add_argument("--personalize-epochs", type=int, default=3)
    ap.add_argument("--personalize-lr", type=float, default=1.0e-5)
    ap.add_argument("--personalize-batch-size", type=int, default=12)
    ap.add_argument("--replay-size", type=int, default=4000)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--rebuild-corpus", action="store_true")
    ap.add_argument("--build-corpus-only", action="store_true")
    ap.add_argument("--no-stage1-cache", action="store_true")
    ap.add_argument("--keep-fp32", action="store_true")
    ap.add_argument("--self-test", action="store_true", help="Run offline parity/schema/loader self-test and exit.")
    ap.add_argument("--smoke-test", action="store_true", help="Run ~10s Whisper ONNX FP32 + Q8 export smoke test and exit.")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.smoke_test:
        for key in args.models:
            run_onnx_smoke_test(key)
        return

    rirs_catalog = discover_rirs_noises(RIRS_DIR)
    extra_splits = load_extra_datasets(args.extra_dataset) if args.extra_dataset else {"train": [], "dev_model": [], "dev_calib": []}

    pcm_path, base_rows = build_or_load_base_corpus(
        smartturn_shards=args.smartturn_shards,
        ami_sdm_shards=args.ami_sdm_shards,
        max_ami_sdm=args.max_ami_sdm,
        max_ami_ihm=args.max_ami_ihm,
        english_only=args.english_only,
        rebuild=args.rebuild_corpus,
    )
    splits = assemble_corpus_splits(
        base_rows=base_rows,
        rirs_catalog=rirs_catalog,
        extra_splits=extra_splits,
        ignore_ratio=args.ignore_ratio,
    )
    if args.build_corpus_only:
        return

    if args.export_only_from:
        _, torch, *_ = _import_torch_stack()
        ckpt_path = Path(args.export_only_from).expanduser().resolve()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = build_factored_audio_model(ckpt["base_id"])
        model.load_state_dict(ckpt["state_dict"], strict=True)
        export_and_calibrate_bundle(
            model=model,
            name=args.output_name or ckpt["name"],
            lic=ckpt["lic"],
            model_version=args.model_version,
            dev_calib_eot_items=splits["dev_calib_eot"],
            dev_calib_ign_items=splits["dev_calib_ign"],
            pcm_path=pcm_path,
            rirs_catalog=rirs_catalog,
            keep_fp32=args.keep_fp32,
        )
        return

    if args.fine_tune_from:
        personalize_from_checkpoint(
            ckpt_path=Path(args.fine_tune_from).expanduser().resolve(),
            extra_splits=extra_splits,
            base_splits=splits,
            pcm_path=pcm_path,
            rirs_catalog=rirs_catalog,
            personalize_epochs=args.personalize_epochs,
            personalize_lr=args.personalize_lr,
            kl_weight=args.kl_weight,
            replay_size=args.replay_size,
            max_eot_drift=max(args.max_eot_drift, 0.02),
            num_workers=args.num_workers,
            output_name=args.output_name,
            model_version=args.model_version,
            batch_size=args.personalize_batch_size,
            keep_fp32=args.keep_fp32,
        )
        return

    for key in args.models:
        train_and_export_audio_v1(
            model_key=key,
            spec=MODEL_SPECS[key],
            splits=splits,
            pcm_path=pcm_path,
            rirs_catalog=rirs_catalog,
            kl_weight=args.kl_weight,
            max_eot_drift=args.max_eot_drift,
            num_workers=args.num_workers,
            skip_stage1_if_cached=not args.no_stage1_cache,
            output_name=args.output_name if len(args.models) == 1 else None,
            stage1_ckpt_name=args.stage1_ckpt_name if len(args.models) == 1 else None,
            model_version=args.model_version,
            telephony_prob=args.telephony_prob,
            keep_fp32=args.keep_fp32,
        )


if __name__ == "__main__":
    main()
