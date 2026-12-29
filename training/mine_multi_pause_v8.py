#!/usr/bin/env python3
"""
Mine duration-matched REAL MULTI-PAUSE turns (2-4 same-speaker segments separated by
0.25-2.80s pauses) from locally cached commercial-clean AMI IHM parquets (CC-BY-4.0).

Why this directly attacks Kairos's -7 multi_hold gap vs Grok:
- `ami_holds_v7` extracted only SINGLE segments `segs[i]`.
- Real `multi_hold` utterances contain 1-3 prior pauses INSIDE the same turn, and their
  full semantic setup often exceeds Whisper's 8s audio window!
- Here we stitch the full multi-pause turn audio (cropped to trailing 8.0s with the real
  inter-segment silence gaps preserved!) AND record the FULL cumulative multi-pause text
  plus the preceding other-speaker prompt (`prev_other_text`), `pause_count`, and
  `max_prior_pause_ms`.
- Strictly meeting-disjoint across `train / dev_model / dev_calib` (same hash as ami_holds_v7)
  and strictly 1:1 duration-matched + pause-count-matched between multi-pause HOLD (`label_eot=0`)
  and multi-pause HANDOFF (`label_eot=1`) so there is ZERO length or pause-count shortcut!
"""
from __future__ import annotations

import concurrent.futures
import glob
import hashlib
import io
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000
MAX_SAMPLES = 8 * TARGET_SR
OUT_DIR = Path.home() / "kairos-train" / "data" / "ami_multipause_v8"
CLIPS_DIR = OUT_DIR / "clips"
FILLERS_ONLY = {
    "yeah", "yes", "no", "okay", "ok", "mm", "uh", "um",
    "mhm", "uh-huh", "mm-hmm", "right", "hmm", "hm", "oh", "ah",
}


def assign_split(meeting_id: str) -> str:
    b = int(hashlib.sha256(f"ami:{meeting_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if b < 84:
        return "train"
    if b < 92:
        return "dev_model"
    return "dev_calib"


def dur_bucket(dur_ms: int) -> int:
    if dur_ms < 2500:
        return 0
    if dur_ms < 4500:
        return 1
    if dur_ms < 6500:
        return 2
    return 3


def read_meta(pq_path: str):
    pf = pq.ParquetFile(pq_path)
    cols = ["meeting_id", "audio_id", "text", "begin_time", "end_time", "speaker_id"]
    rows = []
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=cols)
        mids = t["meeting_id"].to_pylist()
        aids = t["audio_id"].to_pylist()
        txts = t["text"].to_pylist()
        begs = t["begin_time"].to_pylist()
        ends = t["end_time"].to_pylist()
        spks = t["speaker_id"].to_pylist()
        for i in range(t.num_rows):
            rows.append((mids[i], float(begs[i]), float(ends[i]), spks[i], txts[i] or "", aids[i], pq_path, rg, i))
    return rows


def clean_text(s: str) -> str:
    s = " ".join((s or "").strip().split())
    if not s:
        return ""
    words = s.lower().split()
    out = []
    for i, w in enumerate(words):
        if w in ("i", "i'm", "i've", "i'll", "i'd"):
            w = "I" + w[1:]
        if i == 0 and w:
            w = w[0].upper() + w[1:]
        out.append(w)
    return " ".join(out)


def is_filler_only(txt: str) -> bool:
    ws = txt.strip().split()
    return len(ws) <= 2 and all(w.lower().strip(".,?!") in FILLERS_ONLY for w in ws)


def decode_needed_segments(needed: dict[tuple[str, int, int], None]) -> dict[tuple[str, int, int], np.ndarray]:
    by_pq: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for pqp, rg, ridx in needed:
        by_pq[pqp][rg].append(ridx)

    def _load_pq(args):
        pqp, rg_map = args
        pf = pq.ParquetFile(pqp)
        res = {}
        for rg, ridxs in rg_map.items():
            t = pf.read_row_group(rg, columns=["audio"])
            col = t["audio"]
            for ridx in ridxs:
                raw = col[ridx].as_py().get("bytes")
                if not raw:
                    continue
                try:
                    wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                    if wav.ndim > 1:
                        wav = wav.mean(axis=1)
                    if sr != TARGET_SR:
                        wav = resample_poly(wav, TARGET_SR, sr).astype(np.float32)
                    res[(pqp, rg, ridx)] = wav
                except Exception:
                    continue
        return res

    audio_map = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for part in ex.map(_load_pq, by_pq.items()):
            audio_map.update(part)
    return audio_map


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--edinburghcstr--ami/snapshots/*/ihm/train-*.parquet")))
    print(f"Scanning {len(files)} AMI IHM shards for multi-pause turns...", flush=True)
    all_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for part in ex.map(read_meta, files):
            all_rows.extend(part)

    by_meeting = defaultdict(list)
    for r in all_rows:
        by_meeting[r[0]].append(r)

    holds, handoffs = [], []
    for mid, segs in sorted(by_meeting.items()):
        segs.sort(key=lambda x: (x[1], x[2]))
        sp = assign_split(mid)
        n = len(segs)
        # Walk runs of consecutive same-speaker segments separated by 0.25-2.80s pauses
        i = 0
        while i < n:
            spk = segs[i][3]
            run = [segs[i]]
            gaps = []
            j = i + 1
            while j < n and segs[j][3] == spk:
                g = segs[j][1] - segs[j - 1][2]
                if 0.25 <= g <= 2.80:
                    gaps.append(g)
                    run.append(segs[j])
                    j += 1
                else:
                    break
            # Preceding other-speaker prompt right before run[0]
            prev_other = ""
            if i > 0 and segs[i - 1][3] != spk and (segs[i][1] - segs[i - 1][2]) < 3.0:
                prev_other = clean_text(segs[i - 1][4])

            # Only keep genuine MULTI-PAUSE turns (at least 2 segments in prefix -> pause_count >= 1!)
            if len(run) >= 2:
                # 1. Multi-pause HOLDs: prefix run[0..k] (k >= 1, so pause_count >= 1) followed by run[k+1] by SAME speaker!
                for k in range(1, min(len(run) - 1, 4)):
                    prefix = run[: k + 1]
                    next_seg = run[k + 1]
                    next_gap = next_seg[1] - prefix[-1][2]
                    if not (0.25 <= next_gap <= 2.80) or is_filler_only(next_seg[4]) or is_filler_only(prefix[-1][4]):
                        continue
                    total_span = prefix[-1][2] - prefix[0][1]
                    if total_span < 1.2 or total_span > 25.0:
                        continue
                    prior_gaps = gaps[:k]
                    holds.append({
                        "uid": f"ami_mp_hold:{prefix[-1][5]}:pc{k}",
                        "meeting_id": mid,
                        "split": sp,
                        "label_eot": 0,
                        "label": "incomplete",
                        "source": "ami_multipause_hold",
                        "pause_count": k,
                        "max_prior_pause_ms": int(round(max(prior_gaps) * 1000)),
                        "gap_ms": int(round(next_gap * 1000)),
                        "dur_ms": int(round(min(total_span, 8.0) * 1000)),
                        "prev_other_text": prev_other,
                        "ref_text": " ".join(clean_text(s[4]) for s in prefix if s[4].strip()),
                        "segs": [(s[6], s[7], s[8], s[1], s[2]) for s in prefix],
                    })

                # 2. Multi-pause HANDOFF: entire run[0..len-1] (pause_count >= 1) followed by OTHER speaker taking the floor cleanly!
                if j < n and segs[j][3] != spk:
                    next_seg = segs[j]
                    next_gap = next_seg[1] - run[-1][2]
                    if -0.10 <= next_gap <= 2.80 and not is_filler_only(next_seg[4]) and not is_filler_only(run[-1][4]):
                        overlap_back = (j + 1 < n and segs[j + 1][3] == spk and (segs[j + 1][1] - run[-1][2]) < 0.70)
                        total_span = run[-1][2] - run[0][1]
                        pc = len(run) - 1
                        if not overlap_back and 1.2 <= total_span <= 25.0 and pc <= 4:
                            handoffs.append({
                                "uid": f"ami_mp_handoff:{run[-1][5]}:pc{pc}",
                                "meeting_id": mid,
                                "split": sp,
                                "label_eot": 1,
                                "label": "complete",
                                "source": "ami_multipause_handoff",
                                "pause_count": pc,
                                "max_prior_pause_ms": int(round(max(gaps) * 1000)),
                                "gap_ms": int(round(max(0.0, next_gap) * 1000)),
                                "dur_ms": int(round(min(total_span, 8.0) * 1000)),
                                "prev_other_text": prev_other,
                                "ref_text": " ".join(clean_text(s[4]) for s in run if s[4].strip()),
                                "segs": [(s[6], s[7], s[8], s[1], s[2]) for s in run],
                            })
            i = j

    print(f"Raw multi-pause candidates: holds={len(holds)}, handoffs={len(handoffs)}", flush=True)

    # Strict 1:1 matching inside (split, dur_bucket, min(pause_count, 3)) so ZERO duration or pause_count shortcut!
    rng = random.Random(20261227)
    by_key_h = defaultdict(list)
    by_key_r = defaultdict(list)
    for x in holds:
        by_key_h[(x["split"], dur_bucket(x["dur_ms"]), min(x["pause_count"], 3))].append(x)
    for x in handoffs:
        by_key_r[(x["split"], dur_bucket(x["dur_ms"]), min(x["pause_count"], 3))].append(x)

    selected = []
    for key in sorted(set(by_key_h) & set(by_key_r)):
        hs = by_key_h[key]
        rs = by_key_r[key]
        rng.shuffle(hs)
        rng.shuffle(rs)
        k = min(len(hs), len(rs))
        selected.extend(hs[:k])
        selected.extend(rs[:k])
    print(f"Matched 1:1 by (split, dur_bucket, pause_count): total={len(selected)}", flush=True)

    # Decode only needed parquet rows and stitch trailing 8s audio preserving true inter-segment pause gaps
    needed = {(pqp, rg, ridx): None for item in selected for (pqp, rg, ridx, _, _) in item["segs"]}
    print(f"Decoding {len(needed)} unique AMI IHM segments...", flush=True)
    audio_map = decode_needed_segments(needed)

    manifest_path = OUT_DIR / "manifest.jsonl"
    written = 0
    counts = defaultdict(int)
    with manifest_path.open("w", encoding="utf-8") as mf:
        for item in selected:
            pieces = []
            prev_end = None
            ok = True
            for pqp, rg, ridx, b_t, e_t in item["segs"]:
                w = audio_map.get((pqp, rg, ridx))
                if w is None or len(w) == 0:
                    ok = False
                    break
                if prev_end is not None:
                    gap_s = max(0.05, b_t - prev_end)
                    gap_n = int(round(gap_s * TARGET_SR))
                    # Fill inter-segment gap with realistic quiet room floor matched to segment quiet tail (not digital zeros)
                    noise_rms = float(np.percentile(np.abs(w), 5)) * 0.25
                    gap_rng = np.random.default_rng(int(hashlib.sha256(f"{item['uid']}:{b_t}".encode()).hexdigest()[:8], 16))
                    gap_wav = gap_rng.normal(0.0, max(noise_rms, 1e-5), size=gap_n).astype(np.float32)
                    pieces.append(gap_wav)
                pieces.append(w)
                prev_end = e_t
            if not ok or not pieces:
                continue
            wav = np.concatenate(pieces)
            if len(wav) > MAX_SAMPLES:
                wav = wav[-MAX_SAMPLES:]
            rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
            if len(wav) < int(0.8 * TARGET_SR) or rms < 1e-4:
                continue
            cid = hashlib.sha256(item["uid"].encode("utf-8")).hexdigest()[:16]
            wav_path = CLIPS_DIR / f"{cid}.wav"
            sf.write(str(wav_path), np.clip(wav, -1.0, 1.0), TARGET_SR, subtype="PCM_16")
            rec = {
                "audio_path": str(wav_path),
                "label": item["label"],
                "label_eot": item["label_eot"],
                "label_ign": 0,
                "split": item["split"],
                "group": f"ami:{item['meeting_id']}",
                "source": item["source"],
                "gap_ms": item["gap_ms"],
                "dur_ms": int(len(wav) * 1000 // TARGET_SR),
                "pause_count": item["pause_count"],
                "max_prior_pause_ms": item["max_prior_pause_ms"],
                "prev_other_text": item["prev_other_text"],
                "ref_text": item["ref_text"],
                "uid": item["uid"],
            }
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
            counts[(item["split"], item["label_eot"])] += 1

    print(f"DONE ami_multipause_v8 in {time.time()-t0:.1f}s: written={written} | splits={dict(counts)} -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
