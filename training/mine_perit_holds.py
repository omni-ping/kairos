"""Mine real within-speaker 250-2800ms holds (WAIT) and clean speaker handoffs (RESPOND)
from perit-ai/perit-duplex-support-en (CC-BY-4.0, 45 stereo full-duplex customer-support calls).

Each channel holds a single speaker (ground-truth speaker separation without diarization).
Uses Silero VAD (onnxruntime CPU) per channel at 16 kHz to extract speech segments, then
mines call-disjoint holds and handoffs into an `--extra-dataset`-compatible JSONL manifest.
"""
import argparse
import concurrent.futures
import glob
import hashlib
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000
MAX_SAMPLES = 8 * TARGET_SR  # 8.0s tail window matching kairos-audio
SILERO_WIN = 512  # 32ms @ 16kHz


def assign_split(call_id: str) -> str:
    b = int(hashlib.sha256(f"perit:{call_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if b < 84:
        return "train"
    if b < 92:
        return "dev_model"
    return "dev_calib"


def silero_segments(pcm_f32: np.ndarray, vad_path: str, threshold: float = 0.45,
                    min_speech_ms: int = 200, min_sil_ms: int = 180) -> list[tuple[float, float]]:
    """Run Silero VAD v5 ONNX on a mono 16 kHz float32 waveform and return (start_s, end_s) segments."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(vad_path, sess_options=so, providers=["CPUExecutionProvider"])

    # Detect Silero input names (v5 uses input/state/sr; v4 uses input/h/c/sr)
    in_names = {i.name for i in sess.get_inputs()}
    sr = np.array([TARGET_SR], dtype=np.int64)
    use_state = "state" in in_names
    state = np.zeros((2, 1, 128), dtype=np.float32) if use_state else None
    h = np.zeros((2, 1, 64), dtype=np.float32) if not use_state else None
    c = np.zeros((2, 1, 64), dtype=np.float32) if not use_state else None
    ctx = np.zeros((1, 64), dtype=np.float32)

    probs = []
    n = len(pcm_f32)
    for start in range(0, n - SILERO_WIN + 1, SILERO_WIN):
        chunk = pcm_f32[start : start + SILERO_WIN][None, :]
        if use_state:
            inp = np.concatenate([ctx, chunk], axis=1)
            out, state = sess.run(None, {"input": inp, "state": state, "sr": sr})
            ctx = chunk[:, -64:]
        else:
            out, h, c = sess.run(None, {"input": chunk, "h": h, "c": c, "sr": sr})
        probs.append(float(out.reshape(-1)[0]))

    # Hysteresis segmentation
    frame_s = SILERO_WIN / TARGET_SR
    min_speech_frames = max(1, int(round(min_speech_ms / 1000.0 / frame_s)))
    min_sil_frames = max(1, int(round(min_sil_ms / 1000.0 / frame_s)))

    segs = []
    in_speech = False
    seg_start = 0
    sil_count = 0
    for idx, p in enumerate(probs):
        if not in_speech:
            if p >= threshold:
                in_speech = True
                seg_start = idx
                sil_count = 0
        else:
            if p < threshold * 0.7:
                sil_count += 1
                if sil_count >= min_sil_frames:
                    seg_end = idx - sil_count + 1
                    if seg_end - seg_start >= min_speech_frames:
                        segs.append((seg_start * frame_s, seg_end * frame_s))
                    in_speech = False
                    sil_count = 0
            else:
                sil_count = 0
    if in_speech:
        seg_end = len(probs)
        if seg_end - seg_start >= min_speech_frames:
            segs.append((seg_start * frame_s, seg_end * frame_s))
    return segs


def process_call(args):
    wav_path, vad_path, out_clips_dir = args
    call_id = Path(wav_path).stem
    split = assign_split(call_id)
    wav, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    if wav.shape[1] < 2:
        return [], 0, 0

    ch_wavs = []
    for ch in (0, 1):
        sig = wav[:, ch]
        if sr != TARGET_SR:
            sig = resample_poly(sig, TARGET_SR, sr).astype(np.float32)
        ch_wavs.append(sig)

    segs_all = []
    for ch in (0, 1):
        for s0, e0 in silero_segments(ch_wavs[ch], vad_path):
            segs_all.append((s0, e0, ch))
    segs_all.sort(key=lambda x: (x[0], x[1]))

    holds, handoffs = [], []
    n = len(segs_all)
    for i in range(n - 1):
        b0, e0, ch0 = segs_all[i]
        dur0 = e0 - b0
        if dur0 < 0.50 or dur0 > 14.0:
            continue

        # Look for next speech event on EITHER channel starting after e0 - 0.15s
        b1, e1, ch1 = segs_all[i + 1]
        dur1 = e1 - b1
        gap = b1 - e0

        # Ensure other speaker wasn't already overlapping through e0
        other_active_at_e0 = any(
            (s_b < e0 - 0.05 and s_e > e0 + 0.05 and s_ch != ch0)
            for s_b, s_e, s_ch in segs_all[max(0, i - 4) : min(n, i + 4)]
        )
        if other_active_at_e0:
            continue

        # Build clip covering up to 8s ending at e0 (+ 80ms natural release)
        end_idx = min(len(ch_wavs[ch0]), int(round((e0 + 0.08) * TARGET_SR)))
        # Include preceding turns by the SAME speaker within the 8s window for full prosodic context
        start_idx = max(0, end_idx - MAX_SAMPLES)
        # Trim leading silence before earliest speech of this speaker in window
        earliest_b = b0
        for j in range(i - 1, -1, -1):
            pb, pe, pch = segs_all[j]
            if pch != ch0:
                break
            if (e0 - pb) <= 7.8:
                earliest_b = pb
            else:
                break
        start_idx = max(start_idx, int(round(max(0.0, earliest_b - 0.12) * TARGET_SR)))
        clip = ch_wavs[ch0][start_idx:end_idx]
        rms = float(np.sqrt(np.mean(clip ** 2) + 1e-12))
        if len(clip) < int(0.45 * TARGET_SR) or rms < 5e-4:
            continue

        if ch1 == ch0:
            # Ground-truth within-speaker hold (0.25s - 2.80s): same channel resumes, other channel silent!
            if 0.25 <= gap <= 2.80 and dur1 >= 0.35:
                holds.append((i, clip, int(round(gap * 1000)), int(round(dur0 * 1000)), ch0))
        else:
            # Ground-truth clean turn handoff: other channel responds cleanly without ch0 jumping back in
            if -0.10 <= gap <= 2.50 and dur0 >= 0.65 and dur1 >= 0.45:
                overlap_back = (
                    i + 2 < n
                    and segs_all[i + 2][2] == ch0
                    and (segs_all[i + 2][0] - e0) < 0.70
                )
                if not overlap_back:
                    handoffs.append((i, clip, int(round(max(0.0, gap) * 1000)), int(round(dur0 * 1000)), ch0))

    # Write balanced per-call clips
    rng = random.Random(int(hashlib.sha256(call_id.encode()).hexdigest()[:8], 16))
    rng.shuffle(holds)
    rng.shuffle(handoffs)
    k = min(len(holds), len(handoffs))
    if k == 0:
        return [], len(holds), len(handoffs)

    rows = []
    for label_eot, kind, subset in [(0, "perit_real_hold", holds[:k]), (1, "perit_real_handoff", handoffs[:k])]:
        for seg_idx, clip, gap_ms, dur_ms, ch0 in subset:
            uid = f"{kind}:{call_id}:ch{ch0}:s{seg_idx}"
            fn = f"{hashlib.sha1(uid.encode()).hexdigest()[:16]}.wav"
            out_wav = Path(out_clips_dir) / fn
            pcm16 = np.clip(clip * 32767.0, -32768, 32767).astype(np.int16)
            sf.write(str(out_wav), pcm16, TARGET_SR, subtype="PCM_16")
            rows.append({
                "audio_path": str(out_wav),
                "label": "complete" if label_eot == 1 else "incomplete",
                "label_eot": label_eot,
                "label_ign": 0,
                "mask_eot": 1,
                "split": split,
                "group": f"perit:{call_id}",
                "source": kind,
                "gap_ms": gap_ms,
                "dur_ms": dur_ms,
                "uid": uid,
            })
    return rows, len(holds), len(handoffs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perit-dir", default=os.path.expanduser("~/kairos-train/data/stage_c_audio/perit/data"))
    ap.add_argument("--vad-path", default=os.path.expanduser("~/kairos-eval/.cache/models/silero_vad.onnx"))
    ap.add_argument("--out-dir", default=os.path.expanduser("~/kairos-train/data/perit_holds_v7"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    wavs = sorted(glob.glob(os.path.join(args.perit_dir, "*.wav")))
    assert wavs, f"No WAVs found in {args.perit_dir}"

    all_rows = []
    tot_h = tot_r = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for rows, nh, nr in ex.map(process_call, [(w, args.vad_path, str(clips_dir)) for w in wavs]):
            all_rows.extend(rows)
            tot_h += nh
            tot_r += nr

    man_path = out_dir / "manifest.jsonl"
    with open(man_path, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    by_sp = {}
    for r in all_rows:
        by_sp[r["split"]] = by_sp.get(r["split"], 0) + 1
    print(
        f"PERIT_MINING_DONE: {len(all_rows)} balanced clips (raw holds={tot_h}, handoffs={tot_r}) "
        f"splits={by_sp} -> {man_path} in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
