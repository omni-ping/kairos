#!/usr/bin/env python3
"""
Kairos v4 Clean Real-Speech Multi-Turn EOT Training Pipeline (Apple M2 Pro MPS)
- 100% commercial-clean (Apache-2.0 / MIT / CC-BY-4.0), ZERO TTS, ZERO NC data.
- Built directly from v2 vs v3 ablation findings:
  * Keeps v2's exact bit-for-bit Rust normalize(), hesitation/filler/digit cuts, and [mean_pool, last_pool] head.
  * Drops noisy 4-party AMI stenographer labels and complete-sentence sent_hold negatives.
  * Doubles clean real-speech Whisper+Silero audio using all 32 SmartTurn v3.2 shards (already cached in corpus_v3_extra_audio.jsonl) + DisfluencySpeech, with v2's balanced 0.75 pause-cut cap.
  * Clean 1x epoch pass (3 epochs cosine decay, half-epoch real-speech dev_model checkpointing).
  * Direct Q8 ONNX temperature calibration on real-speech-only dev_calib.
  * Trains:
    1. kairos-eot-modernbert-v4       (ModernBERT-base, 149M, Apache-2.0)
    2. kairos-eot-qwen25-0.5b-v4      (Qwen2.5-0.5B-Instruct, 494M LoRA r=32 -> FP32 -> Q8, Apache-2.0)
    3. kairos-eot-modernbert-large-v4 (ModernBERT-large, 395M, Apache-2.0)
    4. kairos-eot-deberta-v4          (DeBERTa-v3-small, 44M, MIT)
"""
import gc
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(os.path.expanduser("~/kairos-train"))
DATA_DIR = ROOT / "data"
BUNDLE_DIR = ROOT / "bundles"
CORPUS_V1 = DATA_DIR / "corpus_v1.jsonl"
CORPUS_V3_AUDIO = DATA_DIR / "corpus_v3_extra_audio.jsonl"
CORPUS_V4 = DATA_DIR / "corpus_v4.jsonl"
MULTIWOZ_DIR = DATA_DIR / "multiwoz"
MAX_HISTORY_TURNS = 4
MAX_TOKENS = 192
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

HESITATION_WORDS = {
    "and", "but", "or", "so", "because", "if", "when", "while", "that", "which",
    "who", "where", "about", "for", "with", "to", "of", "in", "on", "at", "from",
    "the", "a", "an", "my", "your", "our", "their", "this", "these", "those",
    "is", "are", "was", "were", "be", "have", "has", "had", "would", "could",
    "should", "will", "can", "need", "want", "like", "just", "also", "then",
}
FILLERS = ["um", "uh", "er", "like", "so"]


def normalize(text: str) -> str:
    """Exact bit-for-bit match to Rust turn-adapters/src/onnx/livekit.rs::normalize."""
    out = []
    space = False
    for ch in (text or "").lower():
        if ch in ("\u2018", "\u2019"):
            ch = "'"
        elif ch in ("\u2013", "\u2014"):
            ch = "-"
        if ch.isspace():
            space = len(out) > 0
        elif ch in ("'", "-") or ch.isalnum():
            if space:
                out.append(" ")
                space = False
            out.append(ch)
    return "".join(out)


def format_qwen_chat_open(history, current_text: str, max_history_turns: int = MAX_HISTORY_TURNS) -> str:
    """Exact bit-for-bit match to Rust livekit::chat_prompt(..., qwen=true) with open final user turn."""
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


def assign_split(group_key: str) -> str:
    b = int(hashlib.sha256(group_key.encode()).hexdigest()[:8], 16) % 100
    if b < 84:
        return "train"
    if b < 92:
        return "dev_model"
    return "dev_calib"


def make_incomplete_cut(text: str, rng: random.Random):
    """Create a realistic spoken mid-turn incomplete prefix (hesitation/conjunction/digit-aware)."""
    norm = normalize(text)
    words = norm.split()
    if len(words) < 3:
        return None
    candidates = []
    for idx in range(1, len(words) - 1):
        w = words[idx]
        if w in HESITATION_WORDS or any(c.isdigit() for c in w):
            candidates.append(idx + 1)
    if candidates and rng.random() < 0.78:
        cut_len = rng.choice(candidates)
    else:
        cut_len = rng.randint(1, len(words) - 1)
    prefix = " ".join(words[:cut_len])
    if rng.random() < 0.15:
        prefix = prefix + " " + rng.choice(FILLERS)
    return prefix


def build_corpus_v4():
    rng = random.Random(42)
    real_complete, real_incomp, real_pause = [], [], []

    # 1. Clean Whisper + Silero real audio from corpus_v1.jsonl (DisfluencySpeech + SmartTurn shards 0..14)
    if CORPUS_V1.exists():
        with open(CORPUS_V1) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                txt = (r.get("text") or r.get("transcript") or "").strip()
                if not normalize(txt):
                    continue
                uid = r.get("row_id") or r.get("id") or hashlib.md5(txt.encode()).hexdigest()[:12]
                grp = uid.split(":pause")[0].split("_p")[0]
                item = {
                    "uid": uid,
                    "group": grp,
                    "source": r.get("source", "corpus_v1"),
                    "is_real_speech": True,
                    "split": r.get("split") or assign_split(grp),
                    "label": int(r["label"]),
                    "history": [],
                    "text": txt,
                }
                if item["label"] == 1:
                    real_complete.append(item)
                elif r.get("is_vad_pause_cut"):
                    real_pause.append(item)
                else:
                    real_incomp.append(item)

    # 2. Extra Whisper + Silero real audio from SmartTurn v3.2 shards 15..31
    if CORPUS_V3_AUDIO.exists():
        with open(CORPUS_V3_AUDIO) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                txt = (r.get("text") or "").strip()
                if not normalize(txt):
                    continue
                uid = r["uid"]
                grp = r.get("group") or uid.split("_p")[0]
                item = {
                    "uid": uid,
                    "group": grp,
                    "source": r.get("source", "smartturn_v32_real"),
                    "is_real_speech": True,
                    "split": assign_split(grp),
                    "label": int(r["label"]),
                    "history": [],
                    "text": txt,
                }
                if item["label"] == 1:
                    real_complete.append(item)
                elif r.get("source") == "smartturn_v32_pause":
                    real_pause.append(item)
                else:
                    real_incomp.append(item)

    # Cap internal pause cuts at 0.75x complete (v2's proven ratio so real speech isn't Wait-skewed)
    rng.shuffle(real_pause)
    cap_pause = int(len(real_complete) * 0.75)
    real_rows = real_complete + real_incomp + real_pause[:cap_pause]
    print(
        f"Clean real audio: complete={len(real_complete)} incomp_full={len(real_incomp)} "
        f"pause_cuts={min(len(real_pause), cap_pause)} (total={len(real_rows)})",
        flush=True,
    )

    # 3. Clean MultiWOZ 2.2 multi-turn dialogues (Apache-2.0) — exact v2 recipe (short answers + hesitation/digit cuts)
    mw_pos, mw_neg = [], []
    for folder in ["train", "dev"]:
        dpath = MULTIWOZ_DIR / "data/MultiWOZ_2.2" / folder
        if not dpath.exists():
            continue
        for jf in sorted(dpath.glob("*.json")):
            for dlg in json.load(open(jf)):
                did = dlg["dialogue_id"]
                sp = "dev_model" if folder == "dev" else assign_split(f"mw22:{did}")
                hist = []
                for ti, turn in enumerate(dlg["turns"]):
                    role = "user" if turn["speaker"] == "USER" else "assistant"
                    utt = (turn["utterance"] or "").strip()
                    if role == "user" and normalize(utt):
                        h_copy = [dict(x) for x in hist[-MAX_HISTORY_TURNS:]]
                        mw_pos.append({
                            "uid": f"mw22:{did}:{ti}:pos",
                            "group": f"mw22:{did}",
                            "source": "multiwoz-2.2",
                            "is_real_speech": False,
                            "split": sp,
                            "label": 1,
                            "history": h_copy,
                            "text": utt,
                        })
                        cut = make_incomplete_cut(utt, rng)
                        if cut:
                            mw_neg.append({
                                "uid": f"mw22:{did}:{ti}:cut",
                                "group": f"mw22:{did}",
                                "source": "multiwoz-2.2",
                                "is_real_speech": False,
                                "split": sp,
                                "label": 0,
                                "history": h_copy,
                                "text": cut,
                            })
                    hist.append({"role": role, "text": utt})

    short_pos = [x for x in mw_pos if len(normalize(x["text"]).split()) <= 4]
    long_pos = [x for x in mw_pos if len(normalize(x["text"]).split()) > 4]
    rng.shuffle(short_pos)
    rng.shuffle(long_pos)
    rng.shuffle(mw_neg)
    mw_selected = short_pos[:6000] + long_pos[:6000] + mw_neg[:12000]
    print(
        f"MultiWOZ 2.2 clean rows: short_pos={min(len(short_pos), 6000)} "
        f"long_pos={min(len(long_pos), 6000)} neg_cuts={min(len(mw_neg), 12000)}",
        flush=True,
    )

    all_rows = real_rows + mw_selected
    rng.shuffle(all_rows)

    # Deduplicate normalized prompt across splits (prevent exact text leak); keep dev_model/dev_calib REAL SPEECH ONLY
    splits = {"train": [], "dev_model": [], "dev_calib": []}
    seen_real_prompts = set()
    # Reserve real-speech dev prompts first so train can never leak them
    for r in all_rows:
        if r["is_real_speech"] and r["split"] in ("dev_model", "dev_calib"):
            key = normalize(r["text"])
            if key in seen_real_prompts:
                continue
            seen_real_prompts.add(key)
            splits[r["split"]].append(r)

    seen_train = set(seen_real_prompts)
    for r in all_rows:
        if r["split"] != "train":
            continue
        key = format_qwen_chat_open(r["history"], r["text"])
        norm_t = normalize(r["text"])
        if norm_t in seen_real_prompts or key in seen_train:
            continue
        seen_train.add(key)
        splits["train"].append(r)

    with open(CORPUS_V4, "w") as out:
        for sp in ("train", "dev_model", "dev_calib"):
            for r in splits[sp]:
                out.write(json.dumps(r) + "\n")

    tr_real = sum(1 for r in splits["train"] if r["is_real_speech"])
    tr_pos = sum(1 for r in splits["train"] if r["label"] == 1)
    print(
        f"Built V4 corpus: train={len(splits['train'])} (real_speech={tr_real}/{len(splits['train'])} "
        f"{tr_real/max(1,len(splits['train'])):.1%}, pos={tr_pos/max(1,len(splits['train'])):.1%}), "
        f"dev_model_real={len(splits['dev_model'])}, dev_calib_real={len(splits['dev_calib'])}",
        flush=True,
    )
    print(f"Train sources: {dict(Counter(r['source'] for r in splits['train']))}", flush=True)
    return splits


class ChatDataset(Dataset):
    def __init__(self, rows, tok, max_len=MAX_TOKENS):
        self.items = []
        for r in rows:
            prompt = format_qwen_chat_open(r.get("history", []), r["text"])
            ids = tok.encode(prompt, add_special_tokens=False)
            if not ids:
                continue
            if len(ids) > max_len:
                ids = ids[-max_len:]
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
    def __init__(self, base_id, is_causal, use_lora=False, lora_r=32):
        super().__init__()
        self.is_causal = is_causal
        kw = {"dtype": torch.float32}
        if is_causal:
            kw["attn_implementation"] = "eager"
        self.enc = AutoModel.from_pretrained(base_id, **kw)
        if use_lora:
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_r * 2,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            self.enc = get_peft_model(self.enc, cfg)
            self.enc.print_trainable_parameters()
        h = self.enc.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h * 2, 2))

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


def train_and_export(name, base_id, lic, is_causal, lr, epochs, bs, splits, use_lora=False, grad_accum=1):
    t0 = time.perf_counter()
    print(f"\n========== TRAINING {name} ({base_id}, lora={use_lora}, bs={bs}x{grad_accum}, lr={lr}) ==========", flush=True)
    tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    collate = make_collate(pad_id)

    ds_tr = ChatDataset(splits["train"], tok)
    ds_dev = ChatDataset(splits["dev_model"], tok)
    ds_cal = ChatDataset(splits["dev_calib"], tok)
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, collate_fn=collate)
    dl_dev = DataLoader(ds_dev, batch_size=32, shuffle=False, collate_fn=collate)

    model = EotClassifier(base_id, is_causal, use_lora=use_lora).to(DEVICE)
    crit = nn.CrossEntropyLoss(label_smoothing=0.02)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    opt_steps_per_ep = math.ceil(len(dl_tr) / grad_accum)
    total_steps = opt_steps_per_ep * epochs
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.08), total_steps)

    best_nll = 1e9
    best_state = None
    half_step = max(1, len(dl_tr) // 2)

    for ep in range(epochs):
        model.train()
        loss_sum = 0.0
        opt.zero_grad()
        for step_i, (ids, mask, y) in enumerate(dl_tr, start=1):
            logits = model(ids.to(DEVICE), mask.to(DEVICE))
            loss = crit(logits, y.to(DEVICE)) / grad_accum
            loss.backward()
            loss_sum += float(loss.item()) * grad_accum
            if step_i % grad_accum == 0 or step_i == len(dl_tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            if step_i == half_step or step_i == len(dl_tr):
                tag = f"{ep + 0.5:.1f}" if step_i == half_step and step_i != len(dl_tr) else f"{ep + 1}.0"
                dl_logits, dl_y = eval_model(model, dl_dev)
                dm = metrics_from_logits(dl_logits, dl_y)
                print(f"  ep {tag}/{epochs} train_loss={loss_sum/step_i:.4f} real_dev={dm}", flush=True)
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

    # Calibrate temperature DIRECTLY on Q8 ONNX outputs over real-speech dev_calib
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

    # 50-entry parity fixture from real-speech dev_calib Q8 ONNX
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
        "model_version": "v4-q8",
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
        "max_history_turns": MAX_HISTORY_TURNS,
        "max_tokens": MAX_TOKENS,
        "pad_to_max_length": False,
        "temperature": round(T, 6),
        "threshold": 0.5,
    }
    (out_dir / "eot_manifest.json").write_text(json.dumps(manifest, indent=2))
    sz_mb = q8_path.stat().st_size / (1024 * 1024)
    print(f"  EXPORTED {name}: Q8={sz_mb:.1f}MB elapsed={time.perf_counter()-t0:.0f}s", flush=True)
    del model, export_model, sess
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


if __name__ == "__main__":
    splits = build_corpus_v4()
    # 1. ModernBERT-base v4 (149M, 11.5 ms Q8, Apache-2.0 — direct clean 2x-audio upgrade over 87.5% v2!)
    train_and_export("kairos-eot-modernbert-v4", "answerdotai/ModernBERT-base", "apache-2.0", False, 3e-5, 3, 24, splits, use_lora=False, grad_accum=1)
    # 2. Qwen2.5-0.5B-Instruct v4 (494M = 3.3x larger brain, 23.2 ms Q8, LoRA r=32->FP32->Q8, Apache-2.0)
    train_and_export("kairos-eot-qwen25-0.5b-v4", "Qwen/Qwen2.5-0.5B-Instruct", "apache-2.0", True, 2e-4, 3, 12, splits, use_lora=True, grad_accum=2)
    # 3. ModernBERT-large v4 (395M bidirectional encoder, Apache-2.0)
    train_and_export("kairos-eot-modernbert-large-v4", "answerdotai/ModernBERT-large", "apache-2.0", False, 2e-5, 3, 12, splits, use_lora=False, grad_accum=2)
    # 4. DeBERTa-v3-small v4 (44M, 5.1 ms Q8, 20/20 strict parity, MIT)
    train_and_export("kairos-eot-deberta-v4", "microsoft/deberta-v3-small", "mit", False, 4e-5, 3, 32, splits, use_lora=False, grad_accum=1)
