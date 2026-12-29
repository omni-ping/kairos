"""Mine real within-speaker holds (WAIT) and clean turn/sentence endings (RESPOND)
from distil-whisper/earnings22 (CC-BY-4.0, ~120h real financial Q&A telephone calls).

Uses Silero VAD (onnxruntime CPU) at 16 kHz to detect genuine internal mid-sentence pauses
(300-2200ms) inside single-sentence telephony segments as WAIT, paired 1:1 (call-disjoint by
file_id) with complete sentence/question endings followed by >=500ms gaps as RESPOND.
Both classes are trimmed symmetrically at `last_speech_end + 80ms` so there is zero
trailing-silence duration shortcut.
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download
from scipy.signal import resample_poly

TARGET_SR = 16000
MAX_SAMPLES = 8 * TARGET_SR  # 8.0s tail window matching kairos-audio
SILERO_WIN = 512  # 32ms @ 16kHz


def assign_split(file_id: str) -> str:
    b = int(hashlib.sha256(f"e22:{file_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if b < 84:
        return "train"
    if b < 92:
        return "dev_model"
    return "dev_calib"


def make_vad_session(vad_path: str):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(vad_path, sess_options=so, providers=["CPUExecutionProvider"])
    in_names = {i.name for i in sess.get_inputs()}
    return sess, ("state" in in_names)


def silero_segments(
    pcm_f32: np.ndarray,
    sess,
    use_state: bool,
    threshold: float = 0.45,
    min_speech_ms: int = 200,
    min_sil_ms: int = 200,
) -> list[tuple[float, float]]:
    sr = np.array([TARGET_SR], dtype=np.int64)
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


def is_single_sentence_text(txt: str) -> bool:
    """True if transcript has no internal sentence boundary (.?! followed by space + word)."""
    body = txt.strip()
    if not body:
        return False
    # Strip trailing terminal punct and check no internal .?! remains
    trimmed = body.rstrip(".?!")
    return not bool(re.search(r"[.?!]\s+\S", trimmed))


def decode_audio(raw_bytes: bytes) -> np.ndarray | None:
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != TARGET_SR:
            wav = resample_poly(wav, TARGET_SR, sr).astype(np.float32)
        return wav
    except Exception:
        return None


def process_shard(args):
    shard_rel, vad_path, out_clips_dir = args
    pq_path = hf_hub_download("distil-whisper/earnings22", shard_rel, repo_type="dataset")
    pf = pq.ParquetFile(pq_path)
    t = pf.read(columns=["file_id", "segment_id", "transcription", "start_ts", "end_ts", "audio"])

    by_call = defaultdict(list)
    n_rows = t.num_rows
    fids = t["file_id"].to_pylist()
    sids = t["segment_id"].to_pylist()
    txts = t["transcription"].to_pylist()
    stss = t["start_ts"].to_pylist()
    etss = t["end_ts"].to_pylist()
    auds = t["audio"]
    for i in range(n_rows):
        by_call[fids[i]].append((float(stss[i]), float(etss[i]), str(sids[i]), txts[i] or "", i))

    sess, use_state = make_vad_session(vad_path)
    records = []
    n_holds = 0
    n_ends = 0

    for fid, items in by_call.items():
        items.sort(key=lambda x: (x[0], x[1]))
        split = assign_split(fid)
        for idx in range(len(items)):
            st0, et0, sid0, txt0, row_i = items[idx]
            dur0 = et0 - st0
            txt0 = " ".join(txt0.strip().split())
            words0 = txt0.split()
            if dur0 < 0.8 or dur0 > 15.0 or len(words0) < 3 or "<inaudible>" in txt0.lower():
                continue

            gap_next = (items[idx + 1][0] - et0) if (idx + 1 < len(items)) else 2.0
            aobj = auds[row_i].as_py()
            raw = aobj.get("bytes") if isinstance(aobj, dict) else None
            if not raw:
                continue
            wav = decode_audio(raw)
            if wav is None or len(wav) < int(0.6 * TARGET_SR):
                continue

            segs = silero_segments(wav, sess, use_state)
            if not segs:
                continue

            # 1) HOLD from genuine internal mid-sentence pause (single-sentence segment only)
            found_hold = False
            if is_single_sentence_text(txt0) and len(segs) >= 2:
                # Find longest internal pause between 0.30s and 2.20s with substantial speech on both sides
                best_k = None
                best_gap = 0.0
                for k in range(len(segs) - 1):
                    g = segs[k + 1][0] - segs[k][1]
                    pre_dur = segs[k][1] - segs[0][0]
                    post_dur = segs[-1][1] - segs[k + 1][0]
                    if 0.30 <= g <= 2.20 and pre_dur >= 0.65 and post_dur >= 0.55 and g > best_gap:
                        best_gap = g
                        best_k = k
                if best_k is not None:
                    e_cut = segs[best_k][1]
                    end_idx = min(len(wav), int(round((e_cut + 0.08) * TARGET_SR)))
                    start_idx = max(0, end_idx - MAX_SAMPLES)
                    start_idx = max(start_idx, int(round(max(0.0, segs[0][0] - 0.12) * TARGET_SR)))
                    clip = wav[start_idx:end_idx]
                    rms = float(np.sqrt(np.mean(clip ** 2) + 1e-12))
                    if len(clip) >= int(0.55 * TARGET_SR) and rms >= 5e-4:
                        rel = f"clips/e22_{fid}_{sid0}_h{best_k}.wav"
                        sf.write(os.path.join(out_clips_dir, os.path.basename(rel)), clip, TARGET_SR, subtype="PCM_16")
                        records.append({
                            "audio_path": rel,
                            "label_eot": 0,
                            "label_ign": 0,
                            "mask_eot": 1,
                            "group": f"e22:{fid}",
                            "speaker_id": f"e22_{fid}",
                            "split": split,
                            "weight": 1.0,
                            "kind": "earnings22_real_hold",
                            "gap_ms": int(round(best_gap * 1000)),
                            "dur_ms": int(round(len(clip) / TARGET_SR * 1000)),
                        })
                        n_holds += 1
                        found_hold = True

            # 2) HOLD from explicit incomplete/ellipsis segment boundary
            if (not found_hold) and (not txt0.endswith((".", "?", "!"))) and 0.25 <= gap_next <= 2.50:
                e_cut = segs[-1][1]
                end_idx = min(len(wav), int(round((e_cut + 0.08) * TARGET_SR)))
                start_idx = max(0, end_idx - MAX_SAMPLES)
                start_idx = max(start_idx, int(round(max(0.0, segs[0][0] - 0.12) * TARGET_SR)))
                clip = wav[start_idx:end_idx]
                rms = float(np.sqrt(np.mean(clip ** 2) + 1e-12))
                if len(clip) >= int(0.55 * TARGET_SR) and rms >= 5e-4:
                    rel = f"clips/e22_{fid}_{sid0}_hb.wav"
                    sf.write(os.path.join(out_clips_dir, os.path.basename(rel)), clip, TARGET_SR, subtype="PCM_16")
                    records.append({
                        "audio_path": rel,
                        "label_eot": 0,
                        "label_ign": 0,
                        "mask_eot": 1,
                        "group": f"e22:{fid}",
                        "speaker_id": f"e22_{fid}",
                        "split": split,
                        "weight": 1.0,
                        "kind": "earnings22_real_hold_boundary",
                        "gap_ms": int(round(gap_next * 1000)),
                        "dur_ms": int(round(len(clip) / TARGET_SR * 1000)),
                    })
                    n_holds += 1

            # 3) RESPOND from clean complete sentence/question ending followed by >= 0.50s gap
            if txt0.endswith((".", "?")) and gap_next >= 0.50 and len(words0) >= 4 and 0.9 <= dur0 <= 10.0:
                e_cut = segs[-1][1]
                end_idx = min(len(wav), int(round((e_cut + 0.08) * TARGET_SR)))
                start_idx = max(0, end_idx - MAX_SAMPLES)
                start_idx = max(start_idx, int(round(max(0.0, segs[0][0] - 0.12) * TARGET_SR)))
                clip = wav[start_idx:end_idx]
                rms = float(np.sqrt(np.mean(clip ** 2) + 1e-12))
                if len(clip) >= int(0.65 * TARGET_SR) and rms >= 5e-4:
                    rel = f"clips/e22_{fid}_{sid0}_r.wav"
                    sf.write(os.path.join(out_clips_dir, os.path.basename(rel)), clip, TARGET_SR, subtype="PCM_16")
                    records.append({
                        "audio_path": rel,
                        "label_eot": 1,
                        "label_ign": 0,
                        "mask_eot": 1,
                        "group": f"e22:{fid}",
                        "speaker_id": f"e22_{fid}",
                        "split": split,
                        "weight": 1.0,
                        "kind": "earnings22_real_handoff",
                        "gap_ms": int(round(min(gap_next, 5.0) * 1000)),
                        "dur_ms": int(round(len(clip) / TARGET_SR * 1000)),
                    })
                    n_ends += 1

    return records, n_holds, n_ends


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vad-model", default=os.path.expanduser("~/kairos-train/silero_vad.onnx"))
    ap.add_argument("--out-dir", default=os.path.expanduser("~/kairos-train/data/earnings22_holds_v7"))
    ap.add_argument("--max-shards", type=int, default=38)
    ap.add_argument("--cap-train-per-class", type=int, default=6000)
    ap.add_argument("--cap-dev-per-class", type=int, default=750)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    shards = sorted(
        f for f in api.list_repo_files("distil-whisper/earnings22", repo_type="dataset")
        if f.startswith("chunked/test-") and f.endswith(".parquet")
    )[: args.max_shards]
    print(f"Mining {len(shards)} earnings22 shards (CC-BY-4.0) with {args.workers} CPU workers...", flush=True)

    all_recs = []
    tot_h, tot_r = 0, 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_shard, (s, args.vad_model, str(clips_dir))) for s in shards]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            recs, nh, nr = fut.result()
            all_recs.extend(recs)
            tot_h += nh
            tot_r += nr
            if idx % 5 == 0 or idx == len(shards):
                print(f"  [{idx}/{len(shards)}] raw holds={tot_h} handoffs={tot_r} ({time.time()-t0:.0f}s)", flush=True)

    rng = random.Random(42)
    selected = []
    keep_files = set()
    for sp, cap in [("train", args.cap_train_per_class), ("dev_model", args.cap_dev_per_class), ("dev_calib", args.cap_dev_per_class)]:
        h = [r for r in all_recs if r["split"] == sp and r["label_eot"] == 0]
        r_list = [r for r in all_recs if r["split"] == sp and r["label_eot"] == 1]
        rng.shuffle(h)
        rng.shuffle(r_list)
        k = min(len(h), len(r_list), cap)
        print(f"  split={sp:9s}: holds_avail={len(h):5d} handoffs_avail={len(r_list):5d} -> keeping {k}+{k} ({2*k})", flush=True)
        for item in h[:k] + r_list[:k]:
            selected.append(item)
            keep_files.add(os.path.basename(item["audio_path"]))

    # Prune unselected WAVs to save disk
    pruned = 0
    for wav_file in clips_dir.glob("*.wav"):
        if wav_file.name not in keep_files:
            wav_file.unlink()
            pruned += 1

    man_path = out_dir / "manifest.jsonl"
    with open(man_path, "w") as f:
        for item in selected:
            f.write(json.dumps(item) + "\n")
    print(f"EARNINGS22_MINING_DONE: {len(selected)} balanced clips (pruned {pruned}) -> {man_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
