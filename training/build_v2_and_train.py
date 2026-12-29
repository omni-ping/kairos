import os
import re
import sys
import json
import time
import random
import hashlib
import warnings
import subprocess

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from scipy.optimize import minimize_scalar

ROOT = os.path.expanduser("~/kairos-train")
CORPUS_V1 = os.path.join(ROOT, "data/corpus_v1.jsonl")
CORPUS_V2 = os.path.join(ROOT, "data/corpus_v2.jsonl")
MULTIWOZ_DIR = os.path.join(ROOT, "data/multiwoz")
OUT_ROOT = os.path.join(ROOT, "bundles")
os.makedirs(OUT_ROOT, exist_ok=True)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MAX_TOKENS = 192
MAX_HISTORY_TURNS = 4

HESITATION_WORDS = {
    "and", "or", "but", "so", "because", "if", "when", "while", "that", "which",
    "to", "for", "with", "from", "in", "on", "at", "of", "about", "into",
    "the", "a", "an", "my", "your", "our", "their", "this", "these", "those",
    "is", "are", "was", "were", "be", "have", "has", "had", "would", "could",
    "should", "will", "can", "need", "want", "like", "just", "also", "then",
}
FILLERS = ["um", "uh", "er", "like", "so"]


def normalize(text: str) -> str:
    """Exact bit-for-bit match to Rust turn-adapters/src/onnx/livekit.rs::normalize."""
    out = []
    space = False
    for ch in text.lower():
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


def format_qwen_chat(history, text: str) -> str:
    """Exact bit-for-bit match to Rust LocalOnnxEotDecision prompt_template='qwen_chat'."""
    turns = []
    for turn in history[-MAX_HISTORY_TURNS:]:
        content = normalize(turn["text"])
        if not content:
            continue
        if turns and turns[-1][0] == turn["role"]:
            turns[-1] = (turns[-1][0], turns[-1][1] + " " + content)
        else:
            turns.append((turn["role"], content))
    current = normalize(text)
    if current:
        if turns and turns[-1][0] == "user":
            turns[-1] = ("user", turns[-1][1] + " " + current)
        else:
            turns.append(("user", current))
    elif not turns or turns[-1][0] != "user":
        turns.append(("user", ""))
    parts = []
    for idx, (role, content) in enumerate(turns):
        parts.append(f"<|im_start|>{role}\n{content}")
        if idx + 1 < len(turns):
            parts.append("<|im_end|>\n")
    return "".join(parts)


def assign_split(key: str) -> str:
    b = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100
    if b < 84:
        return "train"
    if b < 92:
        return "dev_model"
    return "dev_calib"


def make_incomplete_cut(text: str, rng: random.Random):
    """Create a realistic spoken mid-turn incomplete prefix (strictly normalized)."""
    norm = normalize(text)
    words = norm.split()
    if len(words) < 3:
        return None
    # Prefer cutting right after a natural hesitation/conjunction word or mid-digit sequence
    candidates = []
    for idx in range(1, len(words) - 1):
        w = words[idx]
        if w in HESITATION_WORDS or any(c.isdigit() for c in w):
            candidates.append(idx + 1)
    if candidates and rng.random() < 0.75:
        cut_len = rng.choice(candidates)
    else:
        cut_len = rng.randint(1, len(words) - 1)
    prefix = " ".join(words[:cut_len])
    if rng.random() < 0.15:
        prefix = prefix + " " + rng.choice(FILLERS)
    return prefix


def build_v2_corpus():
    rng = random.Random(42)
    if not os.path.isdir(os.path.join(MULTIWOZ_DIR, "data/MultiWOZ_2.2")):
        print("Cloning MultiWOZ 2.2 (Apache-2.0)...", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/budzianowski/multiwoz.git", MULTIWOZ_DIR],
            check=True,
        )

    rows = []

    # 1. Load real human Whisper + Silero-VAD turns from corpus_v1.jsonl (CC-BY-4.0 / Apache-2.0)
    v1_complete, v1_incomp_full, v1_pause_cuts = [], [], []
    with open(CORPUS_V1) as f:
        for line in f:
            r = json.loads(line)
            if not normalize(r["text"]):
                continue
            item = {
                "row_id": r["row_id"],
                "source": r["source"],
                "license": r["license"],
                "split": r["split"],
                "label": int(r["label"]),
                "history": [],
                "text": r["text"],
            }
            if r["label"] == 1:
                v1_complete.append(item)
            elif r.get("is_vad_pause_cut"):
                v1_pause_cuts.append(item)
            else:
                v1_incomp_full.append(item)

    # Cap pause cuts so real audio isn't 65% Wait-skewed by mid-sentence cuts
    rng.shuffle(v1_pause_cuts)
    cap_cuts = int(len(v1_complete) * 0.75)
    real_audio_rows = v1_complete + v1_incomp_full + v1_pause_cuts[:cap_cuts]
    rows.extend(real_audio_rows)
    print(
        f"Real audio rows: complete={len(v1_complete)} incomp_full={len(v1_incomp_full)} pause_cuts={min(len(v1_pause_cuts), cap_cuts)}",
        flush=True,
    )

    # 2. Load MultiWOZ 2.2 (Apache-2.0) multi-turn task-oriented human dialogues
    mw_pos, mw_neg = [], []
    for folder in ["train", "dev"]:
        dpath = os.path.join(MULTIWOZ_DIR, "data/MultiWOZ_2.2", folder)
        for fn in sorted(os.listdir(dpath)):
            if not fn.endswith(".json"):
                continue
            dialogs = json.load(open(os.path.join(dpath, fn)))
            for dlg in dialogs:
                did = dlg["dialogue_id"]
                split = "dev_model" if folder == "dev" else assign_split(f"mw22:{did}")
                hist = []
                for ti, turn in enumerate(dlg["turns"]):
                    role = "user" if turn["speaker"] == "USER" else "assistant"
                    utt = turn["utterance"].strip()
                    if role == "user" and normalize(utt):
                        h_copy = [dict(x) for x in hist[-MAX_HISTORY_TURNS:]]
                        # Complete turn (including natural short answers like "yes", "tuesday", "that's fine"!)
                        mw_pos.append(
                            {
                                "row_id": f"mw22:{did}:{ti}:pos",
                                "source": "multiwoz-2.2",
                                "license": "apache-2.0",
                                "split": split,
                                "label": 1,
                                "history": h_copy,
                                "text": utt,
                            }
                        )
                        # Realistic mid-turn cut
                        cut = make_incomplete_cut(utt, rng)
                        if cut:
                            mw_neg.append(
                                {
                                    "row_id": f"mw22:{did}:{ti}:cut",
                                    "source": "multiwoz-2.2",
                                    "license": "apache-2.0",
                                    "split": split,
                                    "label": 0,
                                    "history": h_copy,
                                    "text": cut,
                                }
                            )
                    hist.append({"role": role, "text": utt})

    # Sample MultiWOZ so it's balanced with real Whisper audio (keeps ASR robustness dominant while teaching multi-turn Q&A!)
    # Prioritize keeping ALL short answers (<= 4 words) from MultiWOZ!
    short_pos = [x for x in mw_pos if len(normalize(x["text"]).split()) <= 4]
    long_pos = [x for x in mw_pos if len(normalize(x["text"]).split()) > 4]
    rng.shuffle(short_pos)
    rng.shuffle(long_pos)
    rng.shuffle(mw_neg)
    # Take ~6,000 short complete answers + ~6,000 longer complete turns + ~12,000 realistic cuts
    mw_selected = short_pos[:6000] + long_pos[:6000] + mw_neg[:12000]
    rows.extend(mw_selected)
    print(
        f"MultiWOZ rows: short_pos={min(len(short_pos), 6000)} long_pos={min(len(long_pos), 6000)} neg_cuts={min(len(mw_neg), 12000)}",
        flush=True,
    )

    with open(CORPUS_V2, "w") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")
    print(f"Wrote {len(rows)} rows to {CORPUS_V2}", flush=True)
    return rows


class EotModel(nn.Module):
    def __init__(self, base, hidden, is_causal):
        super().__init__()
        self.base = base
        self.is_causal = is_causal
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden * 2, 2))

    def forward(self, input_ids, attention_mask):
        if self.is_causal:
            out = self.base(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        else:
            out = self.base(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        mean_pool = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        lengths = attention_mask.sum(dim=1).clamp(min=1) - 1
        batch_idx = torch.arange(h.size(0), device=h.device)
        last_pool = h[batch_idx, lengths, :]
        return self.head(torch.cat([mean_pool, last_pool], dim=-1))


class OnnxExportWrapper(nn.Module):
    def __init__(self, model: EotModel):
        super().__init__()
        self.base = model.base
        self.head = model.head
        self.is_causal = model.is_causal

    def forward(self, input_ids, attention_mask):
        if self.is_causal:
            out = self.base(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        else:
            out = self.base(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        mean_pool = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        last_pool = h[:, -1, :]
        return self.head(torch.cat([mean_pool, last_pool], dim=-1))


class ChatDataset(Dataset):
    def __init__(self, rows, tok):
        self.items = []
        for r in rows:
            prompt = format_qwen_chat(r["history"], r["text"])
            ids = tok.encode(prompt, add_special_tokens=False)
            if not ids:
                continue
            ids = ids[-MAX_TOKENS:]
            self.items.append((ids, int(r["label"]), r["history"], r["text"]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(pad_id):
    def collate(batch):
        max_len = max(len(x[0]) for x in batch)
        ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.tensor([x[1] for x in batch], dtype=torch.long)
        for i, (seq, _, _, _) in enumerate(batch):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1
        return ids, mask, labels

    return collate


def eval_logits(model, loader):
    model.eval()
    all_logits, all_y = [], []
    with torch.no_grad():
        for ids, mask, y in loader:
            logits = model(ids.to(DEVICE), mask.to(DEVICE)).cpu().numpy()
            all_logits.append(logits)
            all_y.append(y.numpy())
    return np.concatenate(all_logits), np.concatenate(all_y)


def metrics_from_logits(logits, y, T=1.0):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    p1 = np.clip(p[:, 1], 1e-7, 1 - 1e-7)
    nll = float(-np.mean(y * np.log(p1) + (1 - y) * np.log(1 - p1)))
    brier = float(np.mean((p1 - y) ** 2))
    acc = float(np.mean((p1 >= 0.5) == y))
    fcr = float(np.mean(p1[y == 0] >= 0.5)) if np.any(y == 0) else 0.0
    mir = float(np.mean(p1[y == 1] < 0.5)) if np.any(y == 1) else 0.0
    return {"nll": round(nll, 4), "brier": round(brier, 4), "acc": round(acc, 4), "fcr": round(fcr, 4), "mir": round(mir, 4)}


def fit_temperature(logits, y):
    res = minimize_scalar(lambda T: metrics_from_logits(logits, y, T)["nll"], bounds=(0.25, 5.0), method="bounded")
    return float(res.x)


def wait_for_v1():
    while True:
        out = subprocess.run(["pgrep", "-f", "train_students.py"], capture_output=True, text=True)
        if out.returncode != 0:
            break
        print("Waiting 30s for v1 DeBERTa training to finish MPS...", flush=True)
        time.sleep(30)


def main():
    rows = build_v2_corpus()
    wait_for_v1()

    splits = {"train": [], "dev_model": [], "dev_calib": []}
    for r in rows:
        if r["split"] in splits:
            splits[r["split"]].append(r)
    print("V2 Splits:", {k: len(v) for k, v in splits.items()}, "device=", DEVICE, flush=True)

    specs = [
        ("kairos-eot-smollm2-135m-v2", "HuggingFaceTB/SmolLM2-135M-Instruct", "apache-2.0", True, 3e-5, 3, 24),
        ("kairos-eot-modernbert-v2", "answerdotai/ModernBERT-base", "apache-2.0", False, 3e-5, 3, 24),
    ]

    for name, base_id, lic, is_causal, lr, epochs, bs in specs:
        t_start = time.perf_counter()
        print(f"\n========== TRAINING {name} ({base_id}, multi-turn qwen_chat) ==========", flush=True)
        tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        ds_tr = ChatDataset(splits["train"], tok)
        ds_dm = ChatDataset(splits["dev_model"], tok)
        ds_dc = ChatDataset(splits["dev_calib"], tok)
        col = make_collate(pad_id)
        dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, collate_fn=col)
        dl_dm = DataLoader(ds_dm, batch_size=bs, shuffle=False, collate_fn=col)
        dl_dc = DataLoader(ds_dc, batch_size=bs, shuffle=False, collate_fn=col)

        base = AutoModel.from_pretrained(base_id, dtype=torch.float32, attn_implementation="eager")
        model = EotModel(base, base.config.hidden_size, is_causal).to(DEVICE)

        n0 = sum(1 for x in ds_tr.items if x[1] == 0)
        n1 = sum(1 for x in ds_tr.items if x[1] == 1)
        w_cls = torch.tensor([len(ds_tr) / (2 * n0), len(ds_tr) / (2 * n1)], dtype=torch.float32, device=DEVICE)
        crit = nn.CrossEntropyLoss(weight=w_cls, label_smoothing=0.02)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = len(dl_tr) * epochs
        sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.08), total_steps)

        best_nll = 1e9
        best_state = None
        for ep in range(epochs):
            model.train()
            loss_sum = 0.0
            for ids, mask, y in dl_tr:
                opt.zero_grad()
                logits = model(ids.to(DEVICE), mask.to(DEVICE))
                loss = crit(logits, y.to(DEVICE))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                loss_sum += float(loss.item())
            dm_logits, dm_y = eval_logits(model, dl_dm)
            m = metrics_from_logits(dm_logits, dm_y)
            print(f"  ep {ep+1}/{epochs} train_loss={loss_sum/len(dl_tr):.4f} dev_model={m}", flush=True)
            if m["nll"] < best_nll:
                best_nll = m["nll"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        dc_logits, dc_y = eval_logits(model, dl_dc)
        T = fit_temperature(dc_logits, dc_y)
        print(f"  dev_calib raw={metrics_from_logits(dc_logits, dc_y, 1.0)} T={T:.4f} cal={metrics_from_logits(dc_logits, dc_y, T)}", flush=True)

        bdir = os.path.join(OUT_ROOT, name)
        os.makedirs(bdir, exist_ok=True)
        tok.save_pretrained(bdir)
        model_cpu = model.to("cpu").eval()
        wrapper = OnnxExportWrapper(model_cpu).eval()
        fp32_path = os.path.join(bdir, "model_fp32.onnx")
        q8_path = os.path.join(bdir, "model_q8.onnx")
        dummy_ids = torch.ones((1, 24), dtype=torch.long)
        dummy_mask = torch.ones((1, 24), dtype=torch.long)
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask),
            fp32_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
            opset_version=18,
            dynamo=False,
        )
        quantize_dynamic(fp32_path, q8_path, weight_type=QuantType.QInt8)

        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        s_q8 = ort.InferenceSession(q8_path, sess_options=so, providers=["CPUExecutionProvider"])
        entries = []
        for ids, y, hist, orig_text in ds_dc.items[:20]:
            a = np.array([ids], dtype=np.int64)
            l8 = s_q8.run(None, {"input_ids": a, "attention_mask": np.ones_like(a)})[0][0]
            z = l8 / T
            z = z - z.max()
            e = np.exp(z)
            p8 = float(e[1] / e.sum())
            entries.append(
                {
                    "history": hist,
                    "text": orig_text,
                    "expected_token_ids": [int(x) for x in ids],
                    "expected_attention_mask": [1] * len(ids),
                    "expected_respond_prob": p8,
                }
            )
        sha = hashlib.sha256(open(q8_path, "rb").read()).hexdigest()
        manifest = {
            "manifest_version": 1,
            "model_id": name,
            "model_version": "v2-q8",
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
        json.dump(manifest, open(os.path.join(bdir, "eot_manifest.json"), "w"), indent=2)
        json.dump({"entries": entries}, open(os.path.join(bdir, "parity_fixture.json"), "w"), indent=2)
        print(f"  EXPORTED {name}: Q8={os.path.getsize(q8_path)/1e6:.1f}MB elapsed={time.perf_counter()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
