"""Mine real within-speaker 350-1800ms holds (WAIT) and clean speaker handoffs (RESPOND)
from locally cached edinburghcstr/ami IHM parquets (CC-BY-4.0) using 8 CPU workers."""
import concurrent.futures, glob, hashlib, io, json, os, random, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

t0 = time.time()
OUT_DIR = Path.home() / "kairos-train" / "data" / "ami_holds_v6"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TARGET_SR = 16000
MAX_SAMPLES = 128000  # 8.0s

def assign_split(group_key: str) -> str:
    b = int(hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if b < 84: return "train"
    if b < 92: return "dev_model"
    return "dev_calib"

def read_meta(pq_path: str):
    pf = pq.ParquetFile(pq_path)
    cols = ["meeting_id", "audio_id", "text", "begin_time", "end_time", "speaker_id"]
    rows = []
    idx = 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=cols)
        n = t.num_rows
        mids = t["meeting_id"].to_pylist()
        aids = t["audio_id"].to_pylist()
        txts = t["text"].to_pylist()
        begs = t["begin_time"].to_pylist()
        ends = t["end_time"].to_pylist()
        spks = t["speaker_id"].to_pylist()
        for i in range(n):
            rows.append((mids[i], float(begs[i]), float(ends[i]), spks[i], txts[i] or "", aids[i], pq_path, rg, i))
        idx += n
    return rows

def clean_text(s: str) -> str:
    # AMI transcripts are ALL CAPS; convert to natural lowercase sentence-ish case for text EOT
    s = " ".join(s.strip().split())
    if not s: return ""
    low = s.lower()
    # Capitalize first char and standalone "i" / "im / ive" / "ill / id"
    words = low.split()
    out = []
    for i, w in enumerate(words):
        if w in ("i", "i'm", "i've", "i'll", "i'd"):
            w = "I" + w[1:]
        if i == 0 and w:
            w = w[0].upper() + w[1:]
        out.append(w)
    return " ".join(out)

def decode_shard_selections(args):
    pq_path, items = args
    # items: list of (rg, row_idx, meta_dict)
    by_rg = defaultdict(list)
    for rg, ridx, meta in items:
        by_rg[rg].append((ridx, meta))
    pf = pq.ParquetFile(pq_path)
    out = []
    for rg, rg_items in by_rg.items():
        t = pf.read_row_group(rg, columns=["audio"])
        audio_col = t["audio"]
        for ridx, meta in rg_items:
            aobj = audio_col[ridx].as_py()
            raw = aobj.get("bytes")
            if not raw:
                continue
            try:
                wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if sr != TARGET_SR:
                    wav = resample_poly(wav, TARGET_SR, sr).astype(np.float32)
                # Peak/RMS sanity check (skip silent/corrupt clips)
                rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
                if len(wav) < int(0.45 * TARGET_SR) or rms < 1e-4:
                    continue
                if len(wav) > MAX_SAMPLES:
                    wav = wav[-MAX_SAMPLES:]
                pcm = np.clip(wav * 32767.0, -32768, 32767).astype("<i2").tobytes()
                out.append((meta, pcm, len(wav)))
            except Exception:
                continue
    return out

files = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--edinburghcstr--ami/snapshots/*/ihm/train-*.parquet")))
print(f"Scanning {len(files)} AMI IHM parquet shards across 8 CPU workers...", flush=True)
all_rows = []
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
    for part in ex.map(read_meta, files):
        all_rows.extend(part)
print(f"Loaded {len(all_rows)} AMI IHM utterances in {time.time()-t0:.1f}s", flush=True)

by_meeting = defaultdict(list)
for r in all_rows:
    by_meeting[r[0]].append(r)

FILLERS_ONLY = {"yeah", "yes", "no", "okay", "ok", "mm", "uh", "um", "mhm", "uh-huh", "mm-hmm", "right", "hmm", "hm", "oh", "ah"}

holds = []
handoffs = []
for mid, segs in sorted(by_meeting.items()):
    segs.sort(key=lambda x: (x[1], x[2]))
    sp = assign_split(f"ami:{mid}")
    n = len(segs)
    for i in range(n - 1):
        m0, b0, e0, spk0, txt0, aid0, pqp0, rg0, ridx0 = segs[i]
        dur0 = e0 - b0
        w0 = txt0.strip().split()
        if dur0 < 0.55 or dur0 > 12.0 or len(w0) < 2 or len(w0) > 45:
            continue
        if len(w0) <= 2 and all(w.lower().strip(".,?!") in FILLERS_ONLY for w in w0):
            continue

        # Check next chronological segment in the meeting
        m1, b1, e1, spk1, txt1, aid1, pqp1, rg1, ridx1 = segs[i + 1]
        w1 = txt1.strip().split()
        gap = b1 - e0

        # Build up to 2 prior turns of meeting context (for text EOT realism)
        prev_txt = clean_text(segs[i - 1][4]) if i > 0 and segs[i - 1][3] != spk0 and (b0 - segs[i - 1][2]) < 3.0 else ""

        if spk1 == spk0:
            # Real within-speaker hold! No other speaker intervened between segs[i] and segs[i+1]
            if 0.35 <= gap <= 1.80 and len(w1) >= 2:
                # Avoid tiny standalone backchannel continuations
                if not (len(w1) <= 2 and all(w.lower().strip(".,?!") in FILLERS_ONLY for w in w1)):
                    holds.append({
                        "uid": f"ami_hold:{aid0}",
                        "meeting_id": mid,
                        "speaker_id": spk0,
                        "split": sp,
                        "text": clean_text(txt0),
                        "continuation": clean_text(txt1),
                        "prev_other_text": prev_txt,
                        "dur_ms": int(round(dur0 * 1000)),
                        "gap_ms": int(round(gap * 1000)),
                        "label_eot": 0,
                        "label_ign": 0,
                        "mask_eot": 1,
                        "mask_ign": 0,
                        "kind": "ami_real_hold",
                        "pq_path": pqp0,
                        "rg": rg0,
                        "ridx": ridx0,
                    })
        else:
            # Real clean speaker handoff!
            if -0.10 <= gap <= 2.50 and len(w0) >= 3 and len(w1) >= 2 and dur0 >= 0.70:
                # Ensure spk0 does not immediately resume within 0.5s (not an overlap)
                overlap = (i + 2 < n and segs[i + 2][3] == spk0 and (segs[i + 2][1] - e0) < 0.60)
                if not overlap:
                    handoffs.append({
                        "uid": f"ami_handoff:{aid0}",
                        "meeting_id": mid,
                        "speaker_id": spk0,
                        "split": sp,
                        "text": clean_text(txt0),
                        "next_other_text": clean_text(txt1),
                        "prev_other_text": prev_txt,
                        "dur_ms": int(round(dur0 * 1000)),
                        "gap_ms": int(round(max(0.0, gap) * 1000)),
                        "label_eot": 1,
                        "label_ign": 0,
                        "mask_eot": 1,
                        "mask_ign": 0,
                        "kind": "ami_real_handoff",
                        "pq_path": pqp0,
                        "rg": rg0,
                        "ridx": ridx0,
                    })

print(f"Mined candidates: holds={len(holds)}, handoffs={len(handoffs)} across {len(by_meeting)} meetings", flush=True)

# Balance per split: keep ALL holds (up to 8000 train, 1000 dev_model, 1000 dev_calib) and 1:1 matched handoffs
rng = random.Random(42)
selected = []
for sp, cap in [("train", 8000), ("dev_model", 1000), ("dev_calib", 1000)]:
    sp_h = [x for x in holds if x["split"] == sp]
    sp_r = [x for x in handoffs if x["split"] == sp]
    rng.shuffle(sp_h)
    rng.shuffle(sp_r)
    k = min(len(sp_h), len(sp_r), cap)
    print(f"  split={sp}: holds_avail={len(sp_h)} handoffs_avail={len(sp_r)} -> keeping {k}+{k}", flush=True)
    selected.extend(sp_h[:k])
    selected.extend(sp_r[:k])

# Save text-only manifest immediately
text_path = OUT_DIR / "ami_holds_text_v6.jsonl"
with open(text_path, "w") as f:
    for item in selected:
        rec = {k: v for k, v in item.items() if k not in ("pq_path", "rg", "ridx")}
        f.write(json.dumps(rec) + "\n")
print(f"Wrote {len(selected)} text rows -> {text_path}", flush=True)

# Decode audio across 8 CPU workers grouped by parquet shard
by_pq = defaultdict(list)
for item in selected:
    meta = {k: v for k, v in item.items() if k not in ("pq_path", "rg", "ridx")}
    by_pq[item["pq_path"]].append((item["rg"], item["ridx"], meta))

pcm_path = OUT_DIR / "audio_pcm16.bin"
man_path = OUT_DIR / "audio_manifest_v6.jsonl"
written = 0
offset = 0
with open(pcm_path, "wb") as fpcm, open(man_path, "w") as fman:
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for batch in ex.map(decode_shard_selections, list(by_pq.items())):
            for meta, pcm_bytes, n_samples in batch:
                fpcm.write(pcm_bytes)
                meta["offset"] = offset
                meta["length"] = n_samples
                meta["group"] = f"ami:{meta['meeting_id']}"
                fman.write(json.dumps(meta) + "\n")
                offset += n_samples
                written += 1

print(f"AMI_MINING_DONE: {written} audio+text clips ({offset * 2 / 1e6:.1f} MB PCM16) in {time.time()-t0:.1f}s", flush=True)
