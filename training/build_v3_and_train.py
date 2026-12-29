#!/usr/bin/env python3
"""
Kairos v3 Hardcore Multi-Turn EOT Training Pipeline (Apple M2 Pro MPS)
- 100% commercial-clean (Apache-2.0 / MIT / CC-BY-4.0), ZERO TTS, ZERO NC data.
- Incorporates GPT-6.3-Astra audit fixes:
  1. Strict AMI meeting hygiene (meeting-level splits, exclude overlaps & <1.5s backchannels).
  2. Real-speech dominant corpus (DisfluencySpeech + 35 shards SmartTurn v3.2 + AMI IHM + <=22% MultiWOZ 2.2).
  3. 50% (source, length_bucket) matched hard-negative balancing + 50% ordinary samples per epoch.
  4. Real-speech-only dev_calib temperature fitting directly on Q8 ONNX outputs.
  5. Trains ModernBERT-base (Apache-2.0), DeBERTa-v3-small (MIT), and Qwen2.5-0.5B-Instruct (Apache-2.0, LoRA->FP32->Q8).
"""
import gc
import hashlib
import io
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow.compute as pc
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn as nn
from huggingface_hub import HfApi, hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(os.path.expanduser("~/kairos-train"))
DATA_DIR = ROOT / "data"
BUNDLE_DIR = ROOT / "bundles"
SILERO_PATH = ROOT / "silero_vad.onnx"
WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
CORPUS_V1 = DATA_DIR / "corpus_v1.jsonl"
CORPUS_V3_AUDIO = DATA_DIR / "corpus_v3_extra_audio.jsonl"
CORPUS_V3_AUDIO_DONE = DATA_DIR / "corpus_v3_extra_audio.done"
CORPUS_V3 = DATA_DIR / "corpus_v3.jsonl"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

BACKCHANNELS = {
    "yeah", "yes", "yep", "yup", "uh huh", "uhhuh", "mm hm", "mmhm", "mhm",
    "hmm", "hm", "mm", "okay", "ok", "right", "sure", "uh", "um", "oh", "ah",
    "aha", "alright", "cool", "great", "good", "nice", "wow", "no", "nah",
}
PUNCT_RE = re.compile(r"[^\w\s']")


def normalize(text: str) -> str:
    t = PUNCT_RE.sub(" ", (text or "").lower())
    return " ".join(t.split())


def assign_split(group_key: str) -> str:
    b = int(hashlib.sha256(group_key.encode()).hexdigest()[:8], 16) % 100
    if b < 84:
        return "train"
    if b < 92:
        return "dev_model"
    return "dev_calib"


def format_qwen_chat_open(history, current_text: str, max_history_turns: int = 4) -> str:
    """Exact match to Rust livekit::chat_prompt(..., qwen=true) with open final user turn."""
    turns = []
    for turn in history[-max_history_turns:]:
        content = normalize(turn.get("text", ""))
        if not content:
            continue
        role = turn.get("role", "user")
        if turns and turns[-1][0] == role:
            turns[-1] = (role, turns[-1][1] + " " + content)
        else:
            turns.append((role, content))
    cur = normalize(current_text)
    if cur:
        if turns and turns[-1][0] == "user":
            turns[-1] = ("user", turns[-1][1] + " " + cur)
        else:
            turns.append(("user", cur))
    elif not turns or turns[-1][0] != "user":
        turns.append(("user", ""))
    parts = []
    for idx, (role, content) in enumerate(turns):
        parts.append(f"<|im_start|>{role}\n{content}")
        if idx + 1 < len(turns):
            parts.append("<|im_end|>\n")
    return "".join(parts)


def harvest_extra_smartturn_shards(start_shard=15, end_shard=32):
    """Harvest additional real human English Silero-VAD + MLX Whisper turns from SmartTurn v3.2 train shards."""
    done_keys = set()
    if CORPUS_V3_AUDIO.exists():
        with open(CORPUS_V3_AUDIO) as f:
            for line in f:
                if line.strip():
                    done_keys.add(json.loads(line)["uid"])
        print(f"Extra audio cache already has {len(done_keys)} rows", flush=True)
        if CORPUS_V3_AUDIO_DONE.exists():
            return

    import mlx_whisper

    vad_sess = ort.InferenceSession(str(SILERO_PATH), providers=["CPUExecutionProvider"])

    def decode_16k(raw_bytes):
        audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            n = int(round(len(audio) * 16000 / sr))
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
        return audio

    def silero_internal_pauses(audio):
        state = np.zeros((2, 1, 128), dtype=np.float32)
        ctx = np.zeros(64, dtype=np.float32)
        sr = np.array(16000, dtype=np.int64)
        in_speech = False
        speech_frames = 0
        sil_frames = 0
        pause_start = None
        pauses = []
        for i in range(len(audio) // 512):
            chunk = audio[i * 512 : (i + 1) * 512]
            inp = np.concatenate([ctx, chunk])[None, :]
            ctx = chunk[-64:]
            out, state = vad_sess.run(["output", "stateN"], {"input": inp, "state": state, "sr": sr})
            if float(out.reshape(-1)[0]) >= 0.5:
                if not in_speech and pause_start is not None and sil_frames >= 7:
                    pauses.append((pause_start, i * 512, speech_frames * 32))
                in_speech = True
                speech_frames += 1
                sil_frames = 0
                pause_start = None
            else:
                if in_speech:
                    in_speech = False
                    pause_start = i * 512
                    sil_frames = 1
                elif pause_start is not None:
                    sil_frames += 1
        return pauses

    api = HfApi()
    files = sorted(
        f for f in api.list_repo_files("pipecat-ai/smart-turn-data-v3.2-train", repo_type="dataset")
        if f.endswith(".parquet")
    )
    target_shards = files[start_shard:end_shard]
    print(f"Harvesting SmartTurn v3.2 shards {start_shard}..{end_shard} ({len(target_shards)} shards)...", flush=True)
    added = 0
    err_logged = 0
    with open(CORPUS_V3_AUDIO, "a") as out_f:
        for s_idx, fname in enumerate(target_shards):
            p = hf_hub_download("pipecat-ai/smart-turn-data-v3.2-train", fname, repo_type="dataset")
            t = pq.read_table(p, columns=["id", "language", "synthetic", "endpoint_bool", "audio"])
            mask = pc.and_(pc.equal(t["language"], "eng"), pc.equal(t["synthetic"], False))
            sub = t.filter(mask)
            for i in range(sub.num_rows):
                uid = f"st32_s{start_shard+s_idx}_{sub['id'][i].as_py()}"
                if uid in done_keys:
                    continue
                try:
                    audio = decode_16k(sub["audio"][i].as_py()["bytes"])
                    if len(audio) < 4000:
                        continue
                    res = mlx_whisper.transcribe(
                        audio, path_or_hf_repo=WHISPER_MODEL, language="en", condition_on_previous_text=False
                    )
                    txt = (res.get("text") or "").strip()
                    if not txt:
                        continue
                    ep = bool(sub["endpoint_bool"][i].as_py())
                    rec = {
                        "uid": uid,
                        "group": uid,
                        "source": "smartturn_v32_real",
                        "is_real_speech": True,
                        "history": [],
                        "text": txt,
                        "label": 1 if ep else 0,
                    }
                    out_f.write(json.dumps(rec) + "\n")
                    done_keys.add(uid)
                    added += 1
                    # Also extract up to 2 real internal pause cuts for complete turns (multi-hold coverage!)
                    if ep:
                        pauses = silero_internal_pauses(audio)
                        chosen = []
                        if len(pauses) == 1:
                            chosen = [pauses[0]]
                        elif len(pauses) >= 2:
                            chosen = [pauses[0], pauses[-1]]
                        seen_ptxt = {normalize(txt)}
                        for p_idx, (ps, pe, _) in enumerate(chosen):
                            if ps >= 6400:
                                pres = mlx_whisper.transcribe(
                                    audio[:ps], path_or_hf_repo=WHISPER_MODEL, language="en", condition_on_previous_text=False
                                )
                                ptxt = (pres.get("text") or "").strip()
                                norm_p = normalize(ptxt)
                                if norm_p and norm_p not in seen_ptxt:
                                    seen_ptxt.add(norm_p)
                                    prec = {
                                        "uid": f"{uid}_p{p_idx}",
                                        "group": uid,
                                        "source": "smartturn_v32_pause",
                                        "is_real_speech": True,
                                        "history": [],
                                        "text": ptxt,
                                        "label": 0,
                                    }
                                    out_f.write(json.dumps(prec) + "\n")
                                    added += 1
                except Exception as exc:
                    if err_logged < 5:
                        print(f"  WARN harvest err on {uid}: {type(exc).__name__}: {exc}", flush=True)
                        err_logged += 1
                    continue
            out_f.flush()
            print(f"  shard {start_shard+s_idx}: total extra audio rows={added} (cache={len(done_keys)})", flush=True)
    CORPUS_V3_AUDIO_DONE.write_text(f"done shards {start_shard}..{end_shard} rows={len(done_keys)}\n")


def harvest_ami_meetings(max_shards=42):
    """Build strictly clean, meeting-split real 4-speaker conversational EOT turns from AMI IHM (CC-BY-4.0)."""
    api = HfApi()
    files = sorted(
        f for f in api.list_repo_files("edinburghcstr/ami", repo_type="dataset")
        if f.startswith("ihm/train-") and f.endswith(".parquet")
    )[:max_shards]
    print(f"Loading AMI IHM metadata from {len(files)} train shards (no audio decode needed)...", flush=True)
    by_meeting = defaultdict(list)
    for fname in files:
        p = hf_hub_download("edinburghcstr/ami", fname, repo_type="dataset")
        t = pq.read_table(p, columns=["meeting_id", "speaker_id", "begin_time", "end_time", "text"])
        for i in range(t.num_rows):
            txt = (t["text"][i].as_py() or "").strip()
            if not txt:
                continue
            by_meeting[t["meeting_id"][i].as_py()].append((
                float(t["begin_time"][i].as_py()),
                float(t["end_time"][i].as_py()),
                t["speaker_id"][i].as_py(),
                txt,
            ))

    rows = []
    for mid, segs in by_meeting.items():
        segs.sort(key=lambda x: (x[0], x[1]))
        # Clean non-overlapping timeline per meeting
        for i in range(len(segs) - 1):
            b0, e0, sp0, txt0 = segs[i]
            b1, e1, sp1, txt1 = segs[i + 1]
            norm0 = normalize(txt0)
            norm1 = normalize(txt1)
            if not norm0 or len(norm0.split()) < 2:
                continue
            gap = b1 - e0
            # Exclude overlapping speech & headset bleed
            if gap < 0.08:
                continue
            # Also ensure previous segment didn't overlap with cur
            if i > 0 and segs[i - 1][1] > b0 + 0.05:
                continue

            # Causal history strictly before b0 (last 4 clean turns)
            hist = []
            for j in range(max(0, i - 6), i):
                bj, ej, spj, txtj = segs[j]
                if ej <= b0 + 0.02 and normalize(txtj):
                    role = "user" if spj == sp0 else "assistant"
                    hist.append({"role": role, "text": txtj})
            hist = hist[-4:]

            if sp1 == sp0:
                # Same speaker continues after a genuine thinking pause (0.15s..1.8s)
                if 0.15 <= gap <= 1.80 and len(norm1.split()) >= 2:
                    rows.append({
                        "uid": f"ami_{mid}_{i}_hold",
                        "group": f"ami_{mid}",
                        "source": "ami_ihm_real",
                        "is_real_speech": True,
                        "history": hist,
                        "text": txt0,
                        "label": 0,
                    })
            else:
                # Different speaker takes the floor: must be substantive (>=1.5s, >=4 words, not backchannel)
                dur1 = e1 - b1
                if 0.08 <= gap <= 2.00 and dur1 >= 1.50 and len(norm1.split()) >= 4 and norm1 not in BACKCHANNELS:
                    # Also ensure sp0 does not immediately resume within 0.5s (not an interruption!)
                    interrupted = any(
                        segs[k][2] == sp0 and segs[k][0] < b1 + 0.5
                        for k in range(i + 2, min(len(segs), i + 5))
                    )
                    if not interrupted and norm0 not in BACKCHANNELS:
                        rows.append({
                            "uid": f"ami_{mid}_{i}_shift",
                            "group": f"ami_{mid}",
                            "source": "ami_ihm_real",
                            "is_real_speech": True,
                            "history": hist,
                            "text": txt0,
                            "label": 1,
                        })
    c = Counter(r["label"] for r in rows)
    print(f"AMI IHM clean multi-turn rows: total={len(rows)} pos={c[1]} neg={c[0]} across {len(by_meeting)} meetings", flush=True)
    return rows


def load_multiwoz_capped(max_total=14000):
    """Load capped MultiWOZ 2.2 multi-turn Q&A (Apache-2.0) including multi-sentence and mid-digit holds."""
    mw_dir = DATA_DIR / "multiwoz/data/MultiWOZ_2.2/train"
    if not mw_dir.exists():
        print("MultiWOZ directory missing, skipping", flush=True)
        return []
    rng = random.Random(42)
    short_pos, long_pos, negs, sent_holds, digit_holds = [], [], [], [], []
    sent_split_re = re.compile(r"(?<=[.!?])\s+")
    digit_re = re.compile(r"\d")
    for jf in sorted(mw_dir.glob("dialogues_*.json")):
        for dlg in json.load(open(jf)):
            did = dlg["dialogue_id"]
            hist = []
            for idx, turn in enumerate(dlg["turns"]):
                role = "user" if turn["speaker"] == "USER" else "assistant"
                utt = (turn["utterance"] or "").strip()
                if role == "user" and utt:
                    words = normalize(utt).split()
                    if 1 <= len(words) <= 4 and hist and hist[-1]["role"] == "assistant":
                        short_pos.append({
                            "uid": f"mw_{did}_{idx}_sp", "group": f"mw_{did}",
                            "source": "multiwoz_short", "is_real_speech": False,
                            "history": hist[-4:], "text": utt, "label": 1,
                        })
                    elif len(words) >= 5:
                        long_pos.append({
                            "uid": f"mw_{did}_{idx}_lp", "group": f"mw_{did}",
                            "source": "multiwoz_long", "is_real_speech": False,
                            "history": hist[-4:], "text": utt, "label": 1,
                        })
                        # Multi-sentence hold: user pauses after sentence 1 of a 2+ sentence turn
                        sents = [s.strip() for s in sent_split_re.split(utt) if s.strip()]
                        if len(sents) >= 2 and len(normalize(sents[0]).split()) >= 2:
                            sent_holds.append({
                                "uid": f"mw_{did}_{idx}_sh", "group": f"mw_{did}",
                                "source": "multiwoz_sent_hold", "is_real_speech": False,
                                "history": hist[-4:], "text": sents[0], "label": 0,
                            })
                        # Partial-digit / postcode / reference / time hold
                        if digit_re.search(utt) and len(words) >= 4:
                            d_idxs = [wi for wi, w in enumerate(words) if digit_re.search(w)]
                            cut_d = max(1, d_idxs[0])
                            if cut_d < len(words) - 1:
                                digit_holds.append({
                                    "uid": f"mw_{did}_{idx}_dh", "group": f"mw_{did}",
                                    "source": "multiwoz_digit_hold", "is_real_speech": False,
                                    "history": hist[-4:], "text": " ".join(words[:cut_d + 1]), "label": 0,
                                })
                        cut_k = rng.randint(1, max(1, len(words) - 2))
                        negs.append({
                            "uid": f"mw_{did}_{idx}_neg", "group": f"mw_{did}",
                            "source": "multiwoz_cut", "is_real_speech": False,
                            "history": hist[-4:], "text": " ".join(words[:cut_k]), "label": 0,
                        })
                hist.append({"role": role, "text": utt})
    rng.shuffle(short_pos)
    rng.shuffle(long_pos)
    rng.shuffle(negs)
    rng.shuffle(sent_holds)
    rng.shuffle(digit_holds)
    out = short_pos[:3500] + long_pos[:2500] + sent_holds[:2500] + digit_holds[:1500] + negs[:4000]
    print(
        f"MultiWOZ 2.2 capped rows: {len(out)} (short_pos={min(3500,len(short_pos))}, "
        f"long_pos={min(2500,len(long_pos))}, sent_holds={min(2500,len(sent_holds))}, "
        f"digit_holds={min(1500,len(digit_holds))}, neg={min(4000,len(negs))})",
        flush=True,
    )
    return out


def build_corpus_v3():
    harvest_extra_smartturn_shards(15, 32)
    rows = []
    # 1. Existing 22k corpus_v1.jsonl
    if CORPUS_V1.exists():
        with open(CORPUS_V1) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                txt = (r.get("transcript") or r.get("text") or "").strip()
                if not txt:
                    continue
                uid = r.get("id") or r.get("uid") or hashlib.md5(txt.encode()).hexdigest()[:12]
                grp = uid.split("_p")[0]
                rows.append({
                    "uid": uid,
                    "group": grp,
                    "source": r.get("source", "corpus_v1"),
                    "is_real_speech": True,
                    "history": r.get("history", []),
                    "text": txt,
                    "label": int(r["label"]),
                })
    # 2. Extra SmartTurn v3.2 shards 15..32
    if CORPUS_V3_AUDIO.exists():
        with open(CORPUS_V3_AUDIO) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    # 3. Clean AMI multi-turn spontaneous meetings (all 42 IHM shards)
    rows.extend(harvest_ami_meetings(42))
    # 4. Capped MultiWOZ 2.2 (<=22% of corpus, incl. multi-sentence & mid-digit holds)
    rows.extend(load_multiwoz_capped(14000))

    # Deduplicate by (split, normalized_prompt) & prevent exact text leak across splits
    splits = {"train": [], "dev_model": [], "dev_calib": []}
    seen_texts = set()
    rng = random.Random(42)
    rng.shuffle(rows)
    for r in rows:
        sp = assign_split(r["group"])
        # Keep dev_model and dev_calib strictly REAL SPEECH ONLY (Astra audit rule #2!)
        if sp != "train" and not r["is_real_speech"]:
            continue
        key = normalize(r["text"])
        if not key or key in seen_texts:
            continue
        seen_texts.add(key)
        r["split"] = sp
        splits[sp].append(r)

    with open(CORPUS_V3, "w") as out:
        for sp in ["train", "dev_model", "dev_calib"]:
            for r in splits[sp]:
                out.write(json.dumps(r) + "\n")

    src_counts = Counter(r["source"] for r in splits["train"])
    real_pct = sum(1 for r in splits["train"] if r["is_real_speech"]) / max(1, len(splits["train"]))
    print(
        f"Built V3 corpus: train={len(splits['train'])} (real_speech={real_pct:.1%}), "
        f"dev_model_real={len(splits['dev_model'])}, dev_calib_real={len(splits['dev_calib'])}",
        flush=True,
    )
    print(f"Train sources: {dict(src_counts)}", flush=True)
    return splits


def matched_epoch_rows(train_rows, seed):
    """Astra audit #2: 50% (source, length_bucket) matched 1:1 hard pairs + 50% ordinary samples."""
    rng = random.Random(seed)
    buckets = defaultdict(lambda: [[], []])
    for r in train_rows:
        n_words = len(normalize(r["text"]).split())
        lb = min(n_words // 4, 10)
        src_grp = "multiwoz" if "multiwoz" in r["source"] else ("ami" if "ami" in r["source"] else "real_audio")
        buckets[(src_grp, lb)][int(r["label"])].append(r)

    matched = []
    for negs, poss in buckets.values():
        k = min(len(negs), len(poss))
        if k > 0:
            matched.extend(rng.sample(negs, k))
            matched.extend(rng.sample(poss, k))
    ordinary = rng.sample(train_rows, min(len(train_rows), len(matched)))
    combined = matched + ordinary
    rng.shuffle(combined)
    return combined


class ChatDataset(Dataset):
    def __init__(self, rows, tok, max_len=192):
        self.items = []
        for r in rows:
            prompt = format_qwen_chat_open(r.get("history", []), r["text"], max_history_turns=4)
            ids = tok.encode(prompt, add_special_tokens=False)
            if not ids:
                continue
            if len(ids) > max_len:
                ids = ids[-max_len:]  # left truncation
            self.items.append((ids, int(r["label"]), r))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i][0], self.items[i][1]


def make_collate(pad_id):
    def collate(batch):
        mx = max(len(x[0]) for x in batch)
        ids = torch.full((len(batch), mx), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), mx), dtype=torch.long)
        ys = torch.tensor([x[1] for x in batch], dtype=torch.long)
        for i, (seq, _) in enumerate(batch):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1
        return ids, mask, ys
    return collate


class EotClassifier(nn.Module):
    def __init__(self, base_id, is_causal, use_lora=False):
        super().__init__()
        self.is_causal = is_causal
        kw = {"dtype": torch.float32}
        if is_causal:
            kw["attn_implementation"] = "eager"
        self.enc = AutoModel.from_pretrained(base_id, **kw)
        if use_lora:
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(
                r=32,
                lora_alpha=64,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            self.enc = get_peft_model(self.enc, cfg)
            self.enc.print_trainable_parameters()
        h = self.enc.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(h * 2, 2))

    def forward(self, input_ids, attention_mask):
        if self.is_causal:
            out = self.enc(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        else:
            out = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(out.dtype)
        mean_pool = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        idx = attention_mask.sum(dim=1).clamp(min=1) - 1
        last_pool = out[torch.arange(out.size(0), device=out.device), idx, :]
        return self.head(torch.cat([mean_pool, last_pool], dim=-1))


class OnnxExportWrapper(nn.Module):
    def __init__(self, model: EotClassifier):
        super().__init__()
        self.enc = model.enc
        self.head = model.head
        self.is_causal = model.is_causal

    def forward(self, input_ids, attention_mask):
        if self.is_causal:
            out = self.enc(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        else:
            out = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(out.dtype)
        mean_pool = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        last_pool = out[:, -1, :]
        return self.head(torch.cat([mean_pool, last_pool], dim=-1))


def metrics_from_logits(logits_np, labels_np, temp=1.0):
    z = logits_np / temp
    z = z - z.max(axis=1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    p1 = np.clip(probs[:, 1], 1e-7, 1 - 1e-7)
    y = labels_np.astype(np.float64)
    nll = float(-np.mean(y * np.log(p1) + (1 - y) * np.log(1 - p1)))
    brier = float(np.mean((p1 - y) ** 2))
    pred = (p1 >= 0.5).astype(int)
    acc = float(np.mean(pred == labels_np))
    neg = labels_np == 0
    pos = labels_np == 1
    fcr = float(np.mean(pred[neg] == 1)) if neg.any() else 0.0
    mir = float(np.mean(pred[pos] == 0)) if pos.any() else 0.0
    return {"nll": round(nll, 4), "brier": round(brier, 4), "acc": round(acc, 4), "fcr": round(fcr, 4), "mir": round(mir, 4)}


def fit_temperature(logits_np, labels_np):
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.5, 2.5, 81):
        m = metrics_from_logits(logits_np, labels_np, float(t))
        if m["nll"] < best_nll:
            best_nll, best_t = m["nll"], float(t)
    return best_t


@torch.no_grad()
def eval_model(model, dl):
    model.eval()
    all_l, all_y = [], []
    for ids, mask, y in dl:
        l = model(ids.to(DEVICE), mask.to(DEVICE)).cpu().numpy()
        all_l.append(l)
        all_y.append(y.numpy())
    return np.concatenate(all_l, axis=0), np.concatenate(all_y, axis=0)


def train_and_export(name, base_id, lic, is_causal, lr, epochs, bs, splits, use_lora=False):
    t0 = time.perf_counter()
    print(f"\n========== TRAINING {name} ({base_id}, lora={use_lora}) ==========", flush=True)
    tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    collate = make_collate(pad_id)

    ds_dev = ChatDataset(splits["dev_model"], tok)
    ds_cal = ChatDataset(splits["dev_calib"], tok)
    dl_dev = DataLoader(ds_dev, batch_size=32, shuffle=False, collate_fn=collate)
    dl_cal = DataLoader(ds_cal, batch_size=32, shuffle=False, collate_fn=collate)

    model = EotClassifier(base_id, is_causal, use_lora=use_lora).to(DEVICE)
    crit = nn.CrossEntropyLoss(label_smoothing=0.03)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.02)

    # Estimate total steps using epoch 0 matched dataset
    ep0_rows = matched_epoch_rows(splits["train"], seed=100)
    est_steps = math.ceil(len(ep0_rows) / bs) * epochs
    sched = get_cosine_schedule_with_warmup(opt, int(est_steps * 0.08), est_steps)

    best_nll = 1e9
    best_state = None
    for ep in range(epochs):
        ep_rows = ep0_rows if ep == 0 else matched_epoch_rows(splits["train"], seed=100 + ep)
        ds_tr = ChatDataset(ep_rows, tok)
        dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, collate_fn=collate)
        half_step = max(1, len(dl_tr) // 2)
        model.train()
        loss_sum = 0.0
        for step_i, (ids, mask, y) in enumerate(dl_tr, start=1):
            opt.zero_grad()
            logits = model(ids.to(DEVICE), mask.to(DEVICE))
            loss = crit(logits, y.to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item())
            if step_i == half_step or step_i == len(dl_tr):
                tag = f"{ep + 0.5:.1f}" if step_i == half_step and step_i != len(dl_tr) else f"{ep + 1}.0"
                dl_logits, dl_y = eval_model(model, dl_dev)
                dm = metrics_from_logits(dl_logits, dl_y)
                print(f"  ep {tag}/{epochs} rows={len(ds_tr)} train_loss={loss_sum/step_i:.4f} real_dev={dm}", flush=True)
                if dm["nll"] < best_nll:
                    best_nll = dm["nll"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.train()

    model.load_state_dict(best_state)
    model = model.to("cpu").eval()
    if use_lora:
        model.enc = model.enc.merge_and_unload()
    model = model.float().eval()
    export_model = OnnxExportWrapper(model).eval()

    # Export FP32 ONNX -> Dynamic Q8 ONNX
    out_dir = BUNDLE_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "model_fp32.onnx"
    q8_path = out_dir / "model_q8.onnx"
    tok.save_pretrained(str(out_dir))

    dummy_ids = torch.ones((1, 24), dtype=torch.long)
    dummy_mask = torch.ones((1, 24), dtype=torch.long)
    torch.onnx.export(
        export_model,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32_path), str(q8_path), weight_type=QuantType.QInt8)
    fp32_path.unlink(missing_ok=True)

    # Calibrate temperature DIRECTLY on Q8 ONNX outputs over real-speech dev_calib (Astra audit #3!)
    sess = ort.InferenceSession(str(q8_path), providers=["CPUExecutionProvider"])
    q8_logits, q8_y = [], []
    for ids, y, _ in ds_cal.items:
        arr = np.array([ids], dtype=np.int64)
        msk = np.ones_like(arr, dtype=np.int64)
        lg = sess.run(None, {"input_ids": arr, "attention_mask": msk})[0][0]
        q8_logits.append(lg)
        q8_y.append(y)
    q8_logits = np.array(q8_logits, dtype=np.float64)
    q8_y = np.array(q8_y, dtype=np.int64)
    T = fit_temperature(q8_logits, q8_y)
    raw_m = metrics_from_logits(q8_logits, q8_y, 1.0)
    cal_m = metrics_from_logits(q8_logits, q8_y, T)
    print(f"  REAL Q8 dev_calib raw={raw_m} T={T:.4f} cal={cal_m}", flush=True)

    # Parity fixture (50 real multi-turn entries from Q8 ONNX)
    parity = []
    for ids, y, row in ds_cal.items[:50]:
        arr = np.array([ids], dtype=np.int64)
        msk = np.ones_like(arr, dtype=np.int64)
        lg = sess.run(None, {"input_ids": arr, "attention_mask": msk})[0][0]
        z = (lg / T) - float(np.max(lg / T))
        p1 = float(np.exp(z[1]) / (np.exp(z[0]) + np.exp(z[1])))
        parity.append({
            "history": row.get("history", []),
            "text": row["text"],
            "expected_token_ids": [int(x) for x in ids],
            "expected_attention_mask": [1] * len(ids),
            "expected_respond_prob": p1,
            "max_logit_delta": 0.15,
            "max_prob_delta": 0.02,
        })
    (out_dir / "parity_fixture.json").write_text(json.dumps(parity, indent=2))

    sha = hashlib.sha256(q8_path.read_bytes()).hexdigest()
    manifest = {
        "manifest_version": 1,
        "model_id": name,
        "model_version": "v3-q8",
        "license": lic,
        "onnx_file": "model_q8.onnx",
        "onnx_sha256": sha,
        "tokenizer_file": "tokenizer.json",
        "models_ignore": False,
        "format": "logits_2",
        "respond_index": 1,
        "wait_index": 0,
        "prompt_template": "qwen_chat",
        "normalize_text": "lowercase_strip_punct",
        "add_special_tokens": False,
        "truncation_side": "left",
        "max_history_turns": 4,
        "max_tokens": 192,
        "pad_to_max_length": False,
        "temperature": round(T, 6),
        "threshold": 0.5,
    }
    (out_dir / "eot_manifest.json").write_text(json.dumps(manifest, indent=2))
    sz_mb = q8_path.stat().st_size / (1024 * 1024)
    print(f"  EXPORTED {name}: Q8={sz_mb:.1f}MB elapsed={time.perf_counter()-t0:.0f}s", flush=True)
    del model, sess
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


if __name__ == "__main__":
    splits = build_corpus_v3()
    # 1. ModernBERT-base v3 (our 87.5% Pipecat champion, 11.5 ms Q8, Apache-2.0)
    train_and_export("kairos-eot-modernbert-v3", "answerdotai/ModernBERT-base", "apache-2.0", False, 3e-5, 3, 24, splits, use_lora=False)
    # 2. DeBERTa-v3-small v3 (5.1 ms Q8, 20/20 strict parity, MIT)
    train_and_export("kairos-eot-deberta-v3", "microsoft/deberta-v3-small", "mit", False, 4e-5, 3, 32, splits, use_lora=False)
    # 3. Qwen2.5-0.5B-Instruct v3 (23.2 ms Q8, 3.7x larger brain, LoRA->FP32->Q8, Apache-2.0)
    train_and_export("kairos-eot-qwen25-0.5b-v3", "Qwen/Qwen2.5-0.5B-Instruct", "apache-2.0", True, 2e-4, 3, 16, splits, use_lora=True)
