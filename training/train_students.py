import os
import sys
import json
import time
import hashlib
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from scipy.optimize import minimize_scalar

DATA_PATH = os.path.expanduser("~/kairos-train/data/corpus_snap_v1.jsonl")
OUT_ROOT = os.path.expanduser("~/kairos-train/bundles")
os.makedirs(OUT_ROOT, exist_ok=True)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MAX_TOKENS = 128


def normalize(text: str) -> str:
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


class EotModel(nn.Module):
    def __init__(self, base, hidden, is_causal):
        super().__init__()
        self.base = base
        self.is_causal = is_causal
        self.head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden * 2, 2),
        )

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
    """Batch=1 unpadded ONNX export wrapper (exact match when attention_mask is all 1s)."""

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


class RowDataset(Dataset):
    def __init__(self, rows, tok):
        self.items = []
        for r in rows:
            txt = normalize(r["text"])
            if not txt:
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if not ids:
                continue
            ids = ids[-MAX_TOKENS:]
            self.items.append((ids, int(r["label"]), r["text"]))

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
        for i, (seq, _, _) in enumerate(batch):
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
    return {
        "nll": round(nll, 4),
        "brier": round(brier, 4),
        "acc": round(acc, 4),
        "fcr": round(fcr, 4),
        "mir": round(mir, 4),
    }


def fit_temperature(logits, y):
    res = minimize_scalar(
        lambda T: metrics_from_logits(logits, y, T)["nll"],
        bounds=(0.25, 5.0),
        method="bounded",
    )
    return float(res.x)


def main():
    rows = [json.loads(l) for l in open(DATA_PATH)]
    splits = {"train": [], "dev_model": [], "dev_calib": []}
    for r in rows:
        if r["split"] in splits:
            splits[r["split"]].append(r)
    print({k: len(v) for k, v in splits.items()}, "device=", DEVICE, flush=True)

    specs = [
        ("kairos-eot-modernbert-v1", "answerdotai/ModernBERT-base", "apache-2.0", False, 3e-5, 3, 24),
        ("kairos-eot-smollm2-135m-v1", "HuggingFaceTB/SmolLM2-135M-Instruct", "apache-2.0", True, 3e-5, 3, 24),
        ("kairos-eot-deberta-v1", "microsoft/deberta-v3-small", "mit", False, 4e-5, 4, 32),
    ]

    only = sys.argv[1] if len(sys.argv) > 1 else None
    for name, base_id, lic, is_causal, lr, epochs, bs in specs:
        if only and only not in name:
            continue
        t_start = time.perf_counter()
        print(f"\n========== TRAINING {name} ({base_id}) ==========", flush=True)
        tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        ds_tr = RowDataset(splits["train"], tok)
        ds_dm = RowDataset(splits["dev_model"], tok)
        ds_dc = RowDataset(splits["dev_calib"], tok)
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
        m_raw = metrics_from_logits(dc_logits, dc_y, 1.0)
        m_cal = metrics_from_logits(dc_logits, dc_y, T)
        print(f"  dev_calib raw={m_raw} T={T:.4f} cal={m_cal}", flush=True)

        bdir = os.path.join(OUT_ROOT, name)
        os.makedirs(bdir, exist_ok=True)
        tok.save_pretrained(bdir)
        if not os.path.exists(os.path.join(bdir, "tokenizer.json")):
            print(f"  WARN: {name} did not emit tokenizer.json, skipping bundle!", flush=True)
            continue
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
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "logits": {0: "batch"},
            },
            opset_version=18,
            dynamo=False,
        )
        quantize_dynamic(fp32_path, q8_path, weight_type=QuantType.QInt8)

        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        s_fp32 = ort.InferenceSession(fp32_path, sess_options=so, providers=["CPUExecutionProvider"])
        s_q8 = ort.InferenceSession(q8_path, sess_options=so, providers=["CPUExecutionProvider"])
        entries = []
        max_dp = 0.0
        for ids, y, orig_text in ds_dc.items[:20]:
            a = np.array([ids], dtype=np.int64)
            m_arr = np.ones_like(a)
            l32 = s_fp32.run(None, {"input_ids": a, "attention_mask": m_arr})[0][0]
            l8 = s_q8.run(None, {"input_ids": a, "attention_mask": m_arr})[0][0]

            def sm(z):
                z = z / T
                z = z - z.max()
                e = np.exp(z)
                return float(e[1] / e.sum())

            p32, p8 = sm(l32), sm(l8)
            max_dp = max(max_dp, abs(p32 - p8))
            entries.append(
                {
                    "history": [],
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
            "model_version": "v1-q8",
            "license": lic,
            "onnx_file": "model_q8.onnx",
            "onnx_sha256": sha,
            "tokenizer_file": "tokenizer.json",
            "models_ignore": False,
            "format": "logits_2",
            "respond_index": 1,
            "wait_index": 0,
            "prompt_template": "plain_text",
            "normalize_text": "lowercase_strip_punct",
            "add_special_tokens": False,
            "truncation_side": "left",
            "max_history_turns": 0,
            "max_tokens": MAX_TOKENS,
            "pad_to_max_length": False,
            "temperature": round(T, 6),
            "threshold": 0.5,
        }
        json.dump(manifest, open(os.path.join(bdir, "eot_manifest.json"), "w"), indent=2)
        json.dump({"entries": entries}, open(os.path.join(bdir, "parity_fixture.json"), "w"), indent=2)
        print(
            f"  EXPORTED {name}: Q8={os.path.getsize(q8_path)/1e6:.1f}MB max_fp32_vs_q8_dp={max_dp:.4f} elapsed={time.perf_counter()-t_start:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
