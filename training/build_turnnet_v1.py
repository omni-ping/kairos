#!/usr/bin/env python3
"""
Kairos TurnNet v1 — Unified Local Multimodal Turn-Taking Model (RESPOND / WAIT / IGNORE).

Replaces the 3-model ensemble (Qwen-0.5B + ModernBERT-large + Whisper-medium) and 15-knob
hand-tuned linear combiner with ONE unified multimodal bundle (`kairos-turnnet-v1/`):
  - `audio_encoder_q8.onnx`: Frozen shortcut-free Whisper-medium encoder (`kairos-audio-medium-v4_stage2.pt`,
    verified 0.4966 blanked-speech AUC) -> `(audio_logits[B, 2], audio_emb[B, 512])`
  - `text_encoder_q8.onnx`:  Qwen2.5-0.5B-Instruct (initialized from commercial-clean `Qwen-v5`
    with BOTH pretrained `eot_head` & `ign_head` preserved, LoRA r=16 fine-tuned on 42,404 real
    punct-stripped causal Whisper-large-v3-turbo transcripts + 12,000 WearVox-clean `corpus_v5_3`
    IGNORE replay) -> `(text_logits[B, 2], text_emb[B, 512])`
  - `fusion_head.onnx`:      <50 KB FP32 zero-memorization confidence-gated logit fusion head
    (<0.05 ms CPU), fit strictly on OUT-OF-SAMPLE `dev_model` predictions (NEVER on in-sample
    `s2_train` where audio is 0.9946 AUC!) with 5-fold grouped cross-validation.
  - `turnnet_manifest.json`: SHA-256 checksums, `strip_trailing_punct: true`, post-Q8 Platt calibration.

Architecture & training invariants (4-model unanimous consensus: Codex Astra, Claude Fable,
Codex Luna, Gemini Helium-Low):
  1. 100% commercial-clean data (Apache-2.0 / MIT / BSD / CC-BY-4.0 / CC0 ONLY).
  2. Unified causal transcript normalization (`strip_trailing_punct`) identical across cache,
     training, evaluation, Q8 export, and Rust inference (eliminates Whisper fake-period bias).
  3. Text-first Stage A (Qwen LoRA with direct EOT + IGNORE supervision on 100% of examples,
     2.5x upweighting on hard conversational holds `ami_v7` + `extra:manifest`, light KL anchor
     on WearVox-clean `corpus_v5_3` IGNORE, 0.5-epoch evals + per-checkpoint saves).
  4. Out-of-sample Stage B fusion on `dev_model` (5-fold grouped CV comparing audio-only vs
     linear stacker vs confidence-gated residual MLP; excludes 6144-d static audio embeddings).
  5. Stage C post-Q8 Platt calibration + mandatory 5-gate anti-shortcut audit on `dev_calib`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import build_audio_v3 as ba

TRAIN_ROOT = Path.home() / "kairos-train"
TURNNET_CKPT_DIR = TRAIN_ROOT / "checkpoints_turnnet_v1"
TURNNET_BUNDLE_DIR = TRAIN_ROOT / "bundles"
TRANSCRIPT_BASE = TRAIN_ROOT / "data" / "turnnet_v1_transcripts.jsonl"
CORPUS_V5_3 = TRAIN_ROOT / "data" / "corpus_v5_3_3class.jsonl"
QWEN_S1_CKPT = TRAIN_ROOT / "checkpoints_v5" / "kairos-eot-qwen25-0.5b-v5-3class_stage1_merged.pt"
AUDIO_S2_CKPT = TRAIN_ROOT / "checkpoints_audio_v3" / "kairos-audio-medium-v4_stage2.pt"
QWEN_BASE_ID = "Qwen/Qwen2.5-0.5B-Instruct"
WHISPER_BASE_ID = "openai/whisper-medium"
EMB_DIM = 512
MAX_TEXT_TOKENS = 192

_TRAIL_PUNCT_RE = re.compile(r"[\s\.\,\?\!\;\:\-\u2026]+$")


def strip_trailing_punct(text: str) -> str:
    return _TRAIL_PUNCT_RE.sub("", (text or "").strip())


def format_qwen_chat_open(history: list[dict[str, str]], current_text: str, drop_trail_punct: bool = True) -> str:
    """Bit-for-bit match to Rust `livekit::chat_prompt(..., qwen=true)` with unified trailing-punct strip."""
    parts: list[str] = []
    for turn in (history or [])[-4:]:
        role = (turn.get("role") or "user").strip().lower()
        txt = (turn.get("text") or "").strip()
        if not txt:
            continue
        parts.append(f"<|im_start|>{role}\n{txt}<|im_end|>\n")
    cur = strip_trailing_punct(current_text) if drop_trail_punct else (current_text or "").strip()
    parts.append(f"<|im_start|>user\n{cur}")
    return "".join(parts)


def source_group(item: dict[str, Any]) -> str:
    src = str(item.get("source", item.get("kind", "unknown")))
    uid = str(item.get("uid", ""))
    if src in ("ami_real_hold", "ami_real_handoff") or "ami_real" in src:
        return "ami_v7"
    if "multipause" in src or "multipause" in uid:
        return "ami_multipause_v8"
    if "perit" in src or "perit" in uid:
        return "perit_holds_v7"
    if src.startswith("smartturn"):
        return "smartturn"
    return src


def meeting_group(item: dict[str, Any]) -> str:
    """Stable conversation/meeting cluster key for leak-free grouped cross-validation."""
    uid = str(item.get("uid", ""))
    src = source_group(item)
    parts = uid.split(":")
    for tok in parts:
        if re.match(r"^[A-Z]{2}\d{4}[a-z]?$", tok):
            return f"{src}:{tok}"
    return f"{src}:{parts[0]}:{parts[1] if len(parts) > 1 else uid[:8]}"


def load_all_transcripts(base_path: Path) -> dict[str, dict[str, Any]]:
    """Load merged causal Whisper transcripts across base + any `.shard*.jsonl` files."""
    out: dict[str, dict[str, Any]] = {}
    candidates = [base_path] + sorted(base_path.parent.glob(f"{base_path.stem}.shard*.jsonl"))
    for p in candidates:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    out[rec["uid"]] = rec
                except Exception:
                    continue
    return out


def load_text_only_ignore_rows(corpus_path: Path, max_train_ign: int = 8000, max_train_act: int = 4000) -> dict[str, list[dict[str, Any]]]:
    """Load commercial-clean WearVox-free text-only IGNORE & active rows from corpus_v5_3_3class.jsonl."""
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev_ign": [], "dev_ign_calib": []}
    if not corpus_path.exists():
        return splits
    rng = random.Random(20261227)
    tr_ign, tr_act = [], []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            sp = r.get("split", "train")
            item = {
                "uid": r.get("uid") or f"txt53:{hashlib.sha256(line.encode()).hexdigest()[:12]}",
                "text": (r.get("text") or "").strip(),
                "history": r.get("history") or [],
                "label_ign": int(r.get("label_ign", 0)),
                "label_eot": int(r.get("label_eot", 0)),
                "mask_eot": int(r.get("mask_eot", 0 if int(r.get("label_ign", 0)) == 1 else 1)),
                "source": r.get("source", "corpus_v5_3"),
                "text_only": True,
            }
            if sp == "train":
                if item["label_ign"] == 1:
                    tr_ign.append(item)
                else:
                    tr_act.append(item)
            elif sp in ("dev_ign", "dev_model_ign", "dev_model"):
                splits["dev_ign"].append(item)
            elif sp in ("dev_ign_calib", "dev_calib_ign", "dev_calib"):
                splits["dev_ign_calib"].append(item)
    rng.shuffle(tr_ign)
    rng.shuffle(tr_act)
    splits["train"] = tr_ign[:max_train_ign] + tr_act[:max_train_act]
    return splits


def auc_score(scores: list[float] | np.ndarray, labels: list[int] | np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        for val_idx in np.where(counts > 1)[0]:
            mask = inv == val_idx
            ranks[mask] = ranks[mask].mean()
    sum_pos_ranks = ranks[y == 1].sum()
    n_pos, n_neg = len(pos), len(neg)
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def nll_from_logits(logits: np.ndarray, y: np.ndarray) -> float:
    z = np.asarray(logits, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    eps = 1e-7
    return float(-np.mean(yy * np.log(np.clip(p, eps, 1.0 - eps)) + (1.0 - yy) * np.log(np.clip(1.0 - p, eps, 1.0 - eps))))


def _import_turnnet_modules():
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from tokenizers import Tokenizer as RustTokenizer
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

    class AudioEncoderBranch(nn.Module):
        """Wraps FactoredAudioModel (Whisper-medium) to emit (logits[B,2], emb[B,512])."""

        def __init__(self, base_audio_model: nn.Module, emb_dim: int = EMB_DIM):
            super().__init__()
            self.base = base_audio_model
            d_in = 6 * int(base_audio_model.d_model)
            self.audio_proj = nn.Sequential(
                nn.Linear(d_in, emb_dim),
                nn.LayerNorm(emb_dim),
            )

        def encode_raw(self, input_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            pooled = self.base.encode_pooled(input_features)
            z_ign = self.base.ign_head(pooled)
            z_eot = self.base.eot_head(pooled)
            logits = torch.cat([z_ign, z_eot], dim=-1)
            return logits, pooled

        def forward(self, input_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            logits, pooled = self.encode_raw(input_features)
            emb = self.audio_proj(pooled)
            return logits, emb

    class TextEncoderBranch(nn.Module):
        """Wraps Qwen2.5-0.5B FactoredEotModel to emit (logits[B,2], emb[B,512])."""

        def __init__(self, base_id: str = QWEN_BASE_ID, emb_dim: int = EMB_DIM):
            super().__init__()
            self.enc = AutoModel.from_pretrained(base_id, dtype=torch.float32, attn_implementation="eager")
            h = int(self.enc.config.hidden_size)
            self.hidden_size = h
            self.eot_head = nn.Sequential(nn.LayerNorm(h * 2), nn.Dropout(0.1), nn.Linear(h * 2, 1))
            self.ign_head = nn.Sequential(
                nn.LayerNorm(h * 2),
                nn.Dropout(0.1),
                nn.Linear(h * 2, h // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(h // 2, 1),
            )
            self.text_proj = nn.Sequential(
                nn.Linear(h * 2, emb_dim),
                nn.LayerNorm(emb_dim),
            )

        def pool_raw(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            out = self.enc(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            m = attention_mask.unsqueeze(-1).to(out.dtype)
            mean_pool = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            idx = attention_mask.sum(dim=1).clamp(min=1) - 1
            last_pool = out[torch.arange(out.size(0), device=out.device), idx, :]
            return torch.cat([mean_pool, last_pool], dim=-1)

        def encode_raw(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            feat = self.pool_raw(input_ids, attention_mask)
            logits = torch.cat([self.ign_head(feat), self.eot_head(feat)], dim=-1)
            return logits, feat

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            logits, feat = self.encode_raw(input_ids, attention_mask)
            emb = self.text_proj(feat)
            return logits, emb

    class OnnxTextExportWrapper(nn.Module):
        """Batch-1 ONNX export matching Rust `pad_to_max_length: false` (last token = out[:, -1, :])."""

        def __init__(self, branch: TextEncoderBranch):
            super().__init__()
            self.enc = branch.enc
            self.ign_head = branch.ign_head
            self.eot_head = branch.eot_head
            self.text_proj = branch.text_proj

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            out = self.enc(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            m = attention_mask.unsqueeze(-1).to(out.dtype)
            mean_pool = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            last_pool = out[:, -1, :]
            feat = torch.cat([mean_pool, last_pool], dim=-1)
            logits = torch.cat([self.ign_head(feat), self.eot_head(feat)], dim=-1)
            emb = self.text_proj(feat)
            return logits, emb

    class TurnNetFusionHead(nn.Module):
        """
        Zero-memorization, confidence-gated cross-modal logit fusion head (<50 KB FP32, <0.05 ms CPU).
        Preserves the clean 5-input ONNX contract for Rust `TurnNetAdapter`:
          audio_emb[B, 512], audio_logits[B, 2],
          text_emb[B, 512],  text_logits[B, 2],
          modality_mask[B, 2] = [has_audio, has_text] in {0, 1}.
        Outputs:
          logits[B, 2] = [z_ign, z_eot].
        """

        def __init__(self, emb_dim: int = EMB_DIM, hidden: int = 32, linear_mode: bool = False):
            super().__init__()
            self.emb_dim = emb_dim
            self.linear_mode = linear_mode
            self.w_ao = nn.Parameter(torch.ones(2))
            self.b_ao = nn.Parameter(torch.zeros(2))
            self.w_to = nn.Parameter(torch.ones(2))
            self.b_to = nn.Parameter(torch.zeros(2))
            self.w_mm_a = nn.Parameter(torch.tensor([0.5, 0.85]))
            self.w_mm_t = nn.Parameter(torch.tensor([0.5, 0.15]))
            self.b_mm = nn.Parameter(torch.zeros(2))
            self.register_buffer("residual_scale", torch.tensor(0.0 if linear_mode else 1.0))

            self.mlp = nn.Sequential(
                nn.Linear(12, hidden),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(hidden, 2),
            )
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

        def forward(
            self,
            audio_emb: torch.Tensor,
            audio_logits: torch.Tensor,
            text_emb: torch.Tensor,
            text_logits: torch.Tensor,
            modality_mask: torch.Tensor,
        ) -> torch.Tensor:
            emb_noop = 0.0 * (audio_emb[:, :2] + text_emb[:, :2])
            has_a = modality_mask[:, 0:1]
            has_t = modality_mask[:, 1:2]
            both = has_a * has_t
            only_a = has_a * (1.0 - has_t)
            only_t = (1.0 - has_a) * has_t

            az = audio_logits * has_a
            tz = text_logits * has_t

            z_ao = self.w_ao * az + self.b_ao
            z_to = self.w_to * tz + self.b_to
            z_mm_lin = self.w_mm_a * az + self.w_mm_t * tz + self.b_mm

            feats = torch.cat([az, tz, az.abs(), tz.abs(), az * tz, modality_mask], dim=-1)
            z_mm = z_mm_lin + self.residual_scale * self.mlp(feats)
            return only_a * z_ao + only_t * z_to + both * z_mm + emb_noop

    return (
        ort, torch, nn, F, QuantType, quantize_dynamic,
        RustTokenizer, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup,
        AudioEncoderBranch, TextEncoderBranch, OnnxTextExportWrapper, TurnNetFusionHead,
    )


def _load_qwen_v5_strict(text_branch, torch):
    """Load pretrained Qwen-v5 backbone + BOTH eot_head and ign_head with strict key verification."""
    assert QWEN_S1_CKPT.exists(), f"Missing pretrained Qwen-v5 checkpoint: {QWEN_S1_CKPT}"
    q_sd = torch.load(QWEN_S1_CKPT, map_location="cpu", weights_only=False)
    missing, unexpected = text_branch.load_state_dict(q_sd, strict=False)
    allowed_missing = {"text_proj.0.weight", "text_proj.0.bias", "text_proj.1.weight", "text_proj.1.bias"}
    bad_missing = set(missing) - allowed_missing
    assert not bad_missing, f"REFUSING silent head re-init! Missing Qwen-v5 keys: {sorted(bad_missing)}"
    assert not unexpected, f"Unexpected Qwen-v5 keys: {unexpected}"
    print(f"Verified Qwen-v5 strict load: eot_head + ign_head + backbone restored (only text_proj uninitialized)", flush=True)


def _fit_logreg_lbfgs(X: np.ndarray, y: np.ndarray, l2: float = 0.05):
    import torch
    import torch.nn.functional as F

    Xt = torch.tensor(X, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = Xt @ w + b
        loss = F.binary_cross_entropy_with_logits(z, yt) + 0.5 * l2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.detach().item())


def _make_grouped_folds(groups: list[str], n_folds: int = 5) -> np.ndarray:
    uniq = sorted(set(groups))
    g2f = {g: i % n_folds for i, g in enumerate(uniq)}
    return np.array([g2f[g] for g in groups], dtype=np.int64)


def _grouped_cv_linear_stack(a_log: np.ndarray, t_log: np.ndarray, y: np.ndarray, groups: list[str], l2: float = 0.05):
    """5-fold grouped-CV out-of-sample predictions for audio-only vs audio+text linear logit stacker."""
    folds = _make_grouped_folds(groups, n_folds=5)
    z_ao = np.zeros(len(y), dtype=np.float64)
    z_mm = np.zeros(len(y), dtype=np.float64)
    X_mm = np.column_stack([a_log, t_log])
    X_ao = a_log[:, None]
    for f in range(5):
        va = folds == f
        tr = ~va
        wa, ba_ = _fit_logreg_lbfgs(X_ao[tr], y[tr], l2=l2)
        wm, bm_ = _fit_logreg_lbfgs(X_mm[tr], y[tr], l2=l2)
        z_ao[va] = X_ao[va] @ wa + ba_
        z_mm[va] = X_mm[va] @ wm + bm_
    return z_ao, z_mm


def build_feature_cache(
    splits: dict[str, list[dict[str, Any]]],
    transcripts: dict[str, dict[str, Any]],
    text_only_splits: dict[str, list[dict[str, Any]]],
    pcm_path: Path,
    rirs: dict[str, Any],
    cache_dir: Path,
) -> Path:
    """Reuse existing frozen-backbone cache (already computed on Apple Silicon) or build it once."""
    (
        _, torch, _, _, _, _, _, _, AutoTokenizer, _,
        AudioEncoderBranch, TextEncoderBranch, _, _,
    ) = _import_turnnet_modules()

    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "stageA_cache_meta.json"
    if meta_path.exists():
        print(f"Reusing cached frozen-backbone audio/text features in {cache_dir}", flush=True)
        return cache_dir

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Building frozen-backbone feature cache on {device} -> {cache_dir}", flush=True)

    audio_base = ba.build_factored_audio_model(WHISPER_BASE_ID)
    audio_base.load_state_dict(torch.load(AUDIO_S2_CKPT, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    audio_branch = AudioEncoderBranch(audio_base).to(device).eval()

    text_branch = TextEncoderBranch(QWEN_BASE_ID)
    _load_qwen_v5_strict(text_branch, torch)
    tokenizer = AutoTokenizer.from_pretrained(QWEN_BASE_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    text_branch = text_branch.to(device).eval()

    pcm_mmap = np.memmap(pcm_path, dtype=np.int16, mode="r") if pcm_path.exists() else None
    ami_mmap = np.memmap(ba.AMI_HOLDS_PCM, dtype=np.int16, mode="r") if ba.AMI_HOLDS_PCM.exists() else None
    fc = ba._AudioFileLRU(max_items=512)

    def encode_audio_items(items: list[dict[str, Any]], tag: str):
        n = len(items)
        a_log = np.zeros((n, 2), dtype=np.float32)
        t0 = time.perf_counter()
        batch_x, batch_i = [], []
        with torch.no_grad():
            for idx, it in enumerate(items):
                rng = np.random.default_rng(ba.stable_seed(it["uid"]))
                pcm = ba.render_item_pcm(it, pcm_mmap, rirs, fc, is_train=False, rng=rng, ami_holds_mmap=ami_mmap)
                batch_x.append(ba.log_mel_rust_exact(pcm))
                batch_i.append(idx)
                if len(batch_x) == 16 or idx == n - 1:
                    x = torch.from_numpy(np.stack(batch_x)).to(device)
                    lg, _ = audio_branch.encode_raw(x)
                    a_log[batch_i] = lg.cpu().numpy()
                    batch_x.clear()
                    batch_i.clear()
        print(f"  [AudioCache {tag}] n={n} in {time.perf_counter()-t0:.1f}s", flush=True)
        return a_log

    def encode_text_strings(prompts: list[str], tag: str):
        n = len(prompts)
        t_log = np.zeros((n, 2), dtype=np.float32)
        t0 = time.perf_counter()
        with torch.no_grad():
            for s in range(0, n, 32):
                chunk = prompts[s : s + 32]
                enc = tokenizer(chunk, padding=True, truncation=True, max_length=MAX_TEXT_TOKENS, return_tensors="pt")
                lg, _ = text_branch.encode_raw(enc["input_ids"].to(device), enc["attention_mask"].to(device))
                t_log[s : s + len(chunk)] = lg.cpu().numpy()
        print(f"  [TextCache {tag}] n={n} in {time.perf_counter()-t0:.1f}s", flush=True)
        return t_log

    for tag, rows in [("txt_train", text_only_splits["train"]), ("txt_dev_ign", text_only_splits["dev_ign"]), ("txt_calib_ign", text_only_splits["dev_ign_calib"])]:
        if not rows:
            continue
        prompts = [format_qwen_chat_open(r["history"], r["text"], drop_trail_punct=True) for r in rows]
        tl = encode_text_strings(prompts, tag)
        np.save(cache_dir / f"{tag}_tlog.npy", tl)
        (cache_dir / f"{tag}_meta.json").write_text(json.dumps([
            {"uid": r["uid"], "label_ign": r["label_ign"], "label_eot": r["label_eot"], "mask_eot": r["mask_eot"], "source": r["source"]}
            for r in rows
        ]))

    split_manifest = {}
    for sp_name in ("dev_model_eot", "dev_calib_eot", "dev_model_ign", "dev_calib_ign"):
        items = splits[sp_name]
        al = encode_audio_items(items, sp_name)
        meta_rows = []
        for it in items:
            tr = transcripts.get(it["uid"])
            meta_rows.append({
                "uid": it["uid"],
                "kind": it["kind"],
                "source": it.get("source", it["kind"]),
                "label_eot": int(it["label_eot"]),
                "label_ign": int(it["label_ign"]),
                "mask_eot": int(it["mask_eot"]),
                "text": (tr["text"] if tr else "") or "",
                "prev_other_text": it.get("prev_other_text", ""),
            })
        np.save(cache_dir / f"{sp_name}_alog.npy", al)
        (cache_dir / f"{sp_name}_meta.json").write_text(json.dumps(meta_rows))
        split_manifest[sp_name] = len(items)

    meta_path.write_text(json.dumps({"splits": split_manifest, "created_at": time.time()}, indent=2))
    del audio_branch, text_branch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return cache_dir


def train_stage_a_qwen_lora(
    splits: dict[str, list[dict[str, Any]]],
    transcripts: dict[str, dict[str, Any]],
    text_only_splits: dict[str, list[dict[str, Any]]],
    cache_dir: Path,
    epochs: int = 3,
    bs: int = 16,
    grad_accum: int = 3,
    lora_r: int = 16,
) -> Path:
    """
    Stage A (Text-First): Fine-tune Qwen2.5-0.5B LoRA r=16 + restored pretrained v5 heads directly
    on 42,404 real punct-stripped causal Whisper transcripts + 12,000 WearVox-clean corpus_v5_3
    IGNORE replay. Whisper stays 100% frozen (no audio dominance, 5x faster!).
    Evaluates every 0.5 epoch on dev_model_eot (both standalone Qwen AND 5-fold grouped-CV
    multimodal lift over frozen medium-v4 audio-only) + dev_model_ign + txt_dev_ign.
    """
    (
        _, torch, _, F, _, _, _, _, AutoTokenizer, get_cosine_schedule_with_warmup,
        _, TextEncoderBranch, _, _,
    ) = _import_turnnet_modules()
    from peft import LoraConfig, get_peft_model

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(
        f"\n=== Stage A Text-First Qwen2.5-0.5B LoRA (device={device}, bs={bs}x{grad_accum}, "
        f"lora_r={lora_r}, epochs={epochs}, strip_trailing_punct=True) ===",
        flush=True,
    )

    text_branch = TextEncoderBranch(QWEN_BASE_ID)
    _load_qwen_v5_strict(text_branch, torch)
    tokenizer = AutoTokenizer.from_pretrained(QWEN_BASE_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    lcfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    text_branch.enc = get_peft_model(text_branch.enc, lcfg)
    for mod in (text_branch.eot_head, text_branch.ign_head, text_branch.text_proj):
        for p in mod.parameters():
            p.requires_grad = True
    text_branch.to(device)

    # Prebuild prompts + per-source training weights (upweight hard conversational holds 2.5x!)
    tr_items = splits["s2_train"]
    dm_eot = splits["dev_model_eot"]
    dm_ign = splits["dev_model_ign"]
    txt_tr = text_only_splits["train"]
    txt_dev = text_only_splits["dev_ign"]

    def make_prompt(it: dict[str, Any]) -> str:
        tr_rec = transcripts.get(it["uid"])
        txt = (tr_rec["text"] if tr_rec else "") or ""
        prev = it.get("prev_other_text", "")
        hist = [{"role": "assistant", "text": prev}] if prev else []
        return format_qwen_chat_open(hist, txt, drop_trail_punct=True)

    tr_prompts = [make_prompt(it) for it in tr_items]
    tr_ye = np.array([float(it["label_eot"]) for it in tr_items], dtype=np.float32)
    tr_yi = np.array([float(it["label_ign"]) for it in tr_items], dtype=np.float32)
    tr_me = np.array([float(it["mask_eot"]) for it in tr_items], dtype=np.float32)
    tr_w = np.ones(len(tr_items), dtype=np.float32)
    for i, it in enumerate(tr_items):
        g = source_group(it)
        if g in ("ami_v7", "ami_multipause_v8", "perit_holds_v7", "extra:manifest"):
            tr_w[i] = 2.5
        elif g == "disfluency_speech":
            tr_w[i] = 1.2
        elif g == "smartturn":
            tr_w[i] = 0.8

    dm_eot_prompts = [make_prompt(it) for it in dm_eot]
    dm_eot_y = np.array([int(it["label_eot"]) for it in dm_eot], dtype=np.int64)
    dm_eot_src = [source_group(it) for it in dm_eot]
    dm_eot_grp = [meeting_group(it) for it in dm_eot]
    dm_eot_alog = np.load(cache_dir / "dev_model_eot_alog.npy")[:, 1]

    dm_ign_prompts = [make_prompt(it) for it in dm_ign]
    dm_ign_y = np.array([int(it["label_ign"]) for it in dm_ign], dtype=np.int64)

    txt_tr_prompts = [format_qwen_chat_open(r["history"], r["text"], drop_trail_punct=True) for r in txt_tr]
    txt_tr_yi = np.array([float(r["label_ign"]) for r in txt_tr], dtype=np.float32)
    txt_tr_ye = np.array([float(r["label_eot"]) for r in txt_tr], dtype=np.float32)
    txt_tr_me = np.array([float(r["mask_eot"]) for r in txt_tr], dtype=np.float32)
    txt_tr_tlog_teacher = (
        np.load(cache_dir / "txt_train_tlog.npy")[:, 0]
        if (cache_dir / "txt_train_tlog.npy").exists()
        else None
    )

    txt_dev_prompts = [format_qwen_chat_open(r["history"], r["text"], drop_trail_punct=True) for r in txt_dev]
    txt_dev_yi = np.array([int(r["label_ign"]) for r in txt_dev], dtype=np.int64)

    def eval_text_logits(prompts: list[str]) -> np.ndarray:
        text_branch.eval()
        out = np.zeros((len(prompts), 2), dtype=np.float32)
        with torch.no_grad():
            for s0 in range(0, len(prompts), 32):
                chunk = prompts[s0 : s0 + 32]
                enc = tokenizer(chunk, padding=True, truncation=True, max_length=MAX_TEXT_TOKENS, return_tensors="pt")
                lg, _ = text_branch.encode_raw(enc["input_ids"].to(device), enc["attention_mask"].to(device))
                out[s0 : s0 + len(chunk)] = lg.cpu().numpy()
        return out

    def run_eval_report(tag: str) -> dict[str, float]:
        t0 = time.perf_counter()
        dm_tl = eval_text_logits(dm_eot_prompts)
        dm_ign_tl = eval_text_logits(dm_ign_prompts)
        txt_dev_tl = eval_text_logits(txt_dev_prompts) if txt_dev_prompts else np.zeros((0, 2), dtype=np.float32)

        t_eot = dm_tl[:, 1]
        z_ao, z_mm = _grouped_cv_linear_stack(dm_eot_alog, t_eot, dm_eot_y, dm_eot_grp, l2=0.05)

        metrics: dict[str, float] = {}
        print(f"\n  --- Eval [{tag}] ({time.perf_counter()-t0:.1f}s) on dev_model_eot (5-fold grouped-CV stacker vs frozen medium-v4) ---", flush=True)
        for name in ["POOLED", "ami_v7", "extra:manifest", "disfluency_speech", "smartturn"]:
            idx = [i for i in range(len(dm_eot)) if name == "POOLED" or dm_eot_src[i] == name]
            if not idx or len(set(dm_eot_y[idx])) < 2:
                continue
            a_ao = auc_score(z_ao[idx], dm_eot_y[idx])
            a_t = auc_score(t_eot[idx], dm_eot_y[idx])
            a_mm = auc_score(z_mm[idx], dm_eot_y[idx])
            nll_ao = nll_from_logits(z_ao[idx], dm_eot_y[idx])
            nll_mm = nll_from_logits(z_mm[idx], dm_eot_y[idx])
            acc_ao = float(((z_ao[idx] >= 0.0) == dm_eot_y[idx]).mean())
            acc_mm = float(((z_mm[idx] >= 0.0) == dm_eot_y[idx]).mean())
            metrics[f"t_{name}"] = a_t
            metrics[f"mm_{name}"] = a_mm
            metrics[f"nll_{name}"] = nll_mm
            print(
                f"    {name:18s} (n={len(idx):4d}): text={a_t:.4f} | audio={a_ao:.4f} -> mm={a_mm:.4f} ({a_mm-a_ao:+.4f}) | "
                f"Acc {acc_ao:.4f}->{acc_mm:.4f} | NLL {nll_ao:.4f}->{nll_mm:.4f} ({nll_mm-nll_ao:+.4f})",
                flush=True,
            )
        auc_dm_ign = auc_score(dm_ign_tl[:, 0], dm_ign_y)
        auc_txt_ign = auc_score(txt_dev_tl[:, 0], txt_dev_yi) if len(txt_dev_yi) else float("nan")
        metrics["dm_ign_auc"] = auc_dm_ign
        metrics["txt_ign_auc"] = auc_txt_ign
        print(f"    dev_model_ign text AUC={auc_dm_ign:.4f} | corpus_v5_3 txt_dev_ign AUC={auc_txt_ign:.4f}", flush=True)
        # Hard-hold + WearVox-clean composite ranking score
        m_ami = metrics.get("mm_ami_v7", 0.0)
        m_ext = metrics.get("mm_extra:manifest", metrics.get("mm_POOLED", 0.0))
        m_pool = metrics.get("mm_POOLED", 0.0)
        m_ign = auc_txt_ign if not math.isnan(auc_txt_ign) else auc_dm_ign
        metrics["rank_score"] = 0.45 * m_ami + 0.30 * m_ext + 0.15 * m_pool + 0.10 * m_ign
        return metrics

    def save_qwen_snapshot(out_path: Path, tag: str, metrics: dict[str, float]):
        q_copy = copy.deepcopy(text_branch.enc).cpu().merge_and_unload()
        merged_sd = {k: v.cpu() for k, v in q_copy.state_dict().items()}
        del q_copy
        payload = {
            "tag": tag,
            "metrics": metrics,
            "text_enc_merged": merged_sd,
            "text_eot_head": {k: v.detach().cpu() for k, v in text_branch.eot_head.state_dict().items()},
            "text_ign_head": {k: v.detach().cpu() for k, v in text_branch.ign_head.state_dict().items()},
            "text_proj": {k: v.detach().cpu() for k, v in text_branch.text_proj.state_dict().items()},
        }
        torch.save(payload, out_path)
        print(f"  Saved Qwen LoRA checkpoint -> {out_path} (rank_score={metrics['rank_score']:.4f})", flush=True)

    # Step-0 Sanity Check BEFORE step 1 (proves pretrained v5 heads loaded cleanly!)
    m0 = run_eval_report("step0_pretrained_v5")
    assert m0["t_POOLED"] >= 0.76, f"Step-0 Qwen-v5 nopunct AUC too low ({m0['t_POOLED']:.4f}); check head init!"

    TURNNET_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = TURNNET_CKPT_DIR / "turnnet_v1_qwen_best.pt"
    best_score = m0["rank_score"]
    save_qwen_snapshot(best_path, "step0_pretrained_v5", m0)

    param_groups = [
        {"params": [p for p in text_branch.enc.parameters() if p.requires_grad], "lr": 4e-5},
        {"params": list(text_branch.eot_head.parameters()) + list(text_branch.ign_head.parameters()), "lr": 1e-4},
    ]
    n_micro_per_ep = math.ceil(len(tr_items) / bs)
    steps_per_ep = math.ceil(n_micro_per_ep / grad_accum)
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(20, steps_per_ep // 10), num_training_steps=steps_per_ep * epochs)
    rng = np.random.default_rng(20261227)

    def bernoulli_kl(z_stud: torch.Tensor, z_teach: torch.Tensor) -> torch.Tensor:
        p_t = torch.sigmoid(z_teach.detach())
        ent = -(p_t * torch.log(p_t.clamp(min=1e-6)) + (1.0 - p_t) * torch.log((1.0 - p_t).clamp(min=1e-6)))
        return -(p_t * F.logsigmoid(z_stud) + (1.0 - p_t) * F.logsigmoid(-z_stud)) - ent

    half_step = n_micro_per_ep // 2
    for ep in range(1, epochs + 1):
        text_branch.train()
        order = rng.permutation(len(tr_items))
        opt.zero_grad()
        tot_loss, n_steps = 0.0, 0
        t_ep = time.perf_counter()

        for step_i, s0 in enumerate(range(0, len(tr_items), bs), start=1):
            idxs = order[s0 : s0 + bs]
            prompts = [tr_prompts[int(k)] for k in idxs]
            enc = tokenizer(prompts, padding=True, truncation=True, max_length=MAX_TEXT_TOKENS, return_tensors="pt")
            lg, _ = text_branch.encode_raw(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            ye = torch.from_numpy(tr_ye[idxs]).to(device)
            yi = torch.from_numpy(tr_yi[idxs]).to(device)
            me = torch.from_numpy(tr_me[idxs]).to(device)
            wt = torch.from_numpy(tr_w[idxs]).to(device)

            eot_raw = F.binary_cross_entropy_with_logits(lg[:, 1], ye, reduction="none") * me * wt
            loss_eot = eot_raw.sum() / (me * wt).sum().clamp(min=1.0)
            loss_ign = F.binary_cross_entropy_with_logits(lg[:, 0], yi)
            loss = (loss_eot + 0.50 * loss_ign) / grad_accum
            loss.backward()

            # WearVox-clean corpus_v5_3 text-only IGNORE/active replay every 2 micro-batches
            if txt_tr_prompts and step_i % 2 == 0:
                k_txt = max(6, bs // 2)
                t_idxs = rng.integers(0, len(txt_tr_prompts), size=k_txt)
                t_enc = tokenizer([txt_tr_prompts[int(k)] for k in t_idxs], padding=True, truncation=True, max_length=MAX_TEXT_TOKENS, return_tensors="pt")
                t_lg, _ = text_branch.encode_raw(t_enc["input_ids"].to(device), t_enc["attention_mask"].to(device))
                yi2 = torch.from_numpy(txt_tr_yi[t_idxs]).to(device)
                ye2 = torch.from_numpy(txt_tr_ye[t_idxs]).to(device)
                me2 = torch.from_numpy(txt_tr_me[t_idxs]).to(device)
                l_ign2 = F.binary_cross_entropy_with_logits(t_lg[:, 0], yi2)
                l_eot2 = (F.binary_cross_entropy_with_logits(t_lg[:, 1], ye2, reduction="none") * me2).sum() / me2.sum().clamp(min=1.0)
                l_rep = 0.65 * l_ign2 + 0.25 * l_eot2
                if txt_tr_tlog_teacher is not None:
                    teach_ign = torch.from_numpy(txt_tr_tlog_teacher[t_idxs]).to(device)
                    l_rep = l_rep + 0.15 * bernoulli_kl(t_lg[:, 0], teach_ign).mean()
                (l_rep / grad_accum).backward()

            tot_loss += float(loss.item()) * grad_accum
            n_steps += 1
            if step_i % grad_accum == 0 or step_i == n_micro_per_ep:
                torch.nn.utils.clip_grad_norm_([p for p in text_branch.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            if step_i % 400 == 0:
                print(f"  [Qwen ep {ep}/{epochs} micro {step_i}/{n_micro_per_ep}] loss={tot_loss/n_steps:.4f} ({(time.perf_counter()-t_ep)/60:.1f}m)", flush=True)
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()

            if step_i == half_step or step_i == n_micro_per_ep:
                frac = f"{ep - 0.5:.1f}" if step_i == half_step else f"{ep:.1f}"
                tag = f"ep{frac}"
                m = run_eval_report(f"{tag} loss={tot_loss/max(1,n_steps):.4f}")
                snap = TURNNET_CKPT_DIR / f"turnnet_v1_qwen_{tag}.pt"
                save_qwen_snapshot(snap, tag, m)
                if m["rank_score"] > best_score:
                    best_score = m["rank_score"]
                    shutil.copy2(snap, best_path)
                    print(f"  *** NEW BEST QWEN LORA -> {best_path} (rank_score={best_score:.4f}) ***", flush=True)
                text_branch.train()

    del text_branch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return best_path


def train_stage_b_oos_fusion(
    splits: dict[str, list[dict[str, Any]]],
    transcripts: dict[str, dict[str, Any]],
    text_only_splits: dict[str, list[dict[str, Any]]],
    cache_dir: Path,
    qwen_ckpt_path: Path,
) -> Path:
    """
    Stage B (Out-of-Sample Fusion): Fit TurnNetFusionHead strictly on OUT-OF-SAMPLE `dev_model`
    predictions (NEVER on in-sample `s2_train` where medium-v4 is 0.9946 AUC!).
    Runs 5-fold grouped CV comparing audio-only vs linear_stacker vs confidence-gated residual MLP,
    auto-selects the honest CV winner, and fits all 3 modality masks ([1,0], [0,1], [1,1]).
    """
    (
        _, torch, _, F, _, _, _, _, AutoTokenizer, _,
        _, TextEncoderBranch, _, TurnNetFusionHead,
    ) = _import_turnnet_modules()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n=== Stage B Out-of-Sample Fusion on dev_model (qwen_ckpt={qwen_ckpt_path.name}) ===", flush=True)

    # Compute winning Qwen LoRA text logits on dev_model_eot, dev_model_ign, and txt_dev_ign
    ck = torch.load(qwen_ckpt_path, map_location="cpu", weights_only=False)
    text_branch = TextEncoderBranch(QWEN_BASE_ID)
    text_branch.enc.load_state_dict(ck["text_enc_merged"], strict=True)
    text_branch.eot_head.load_state_dict(ck["text_eot_head"], strict=True)
    text_branch.ign_head.load_state_dict(ck["text_ign_head"], strict=True)
    text_branch.text_proj.load_state_dict(ck["text_proj"], strict=True)
    text_branch.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(QWEN_BASE_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    def encode_prompts(prompts: list[str]) -> np.ndarray:
        out = np.zeros((len(prompts), 2), dtype=np.float32)
        with torch.no_grad():
            for s0 in range(0, len(prompts), 32):
                chunk = prompts[s0 : s0 + 32]
                enc = tokenizer(chunk, padding=True, truncation=True, max_length=MAX_TEXT_TOKENS, return_tensors="pt")
                lg, _ = text_branch.encode_raw(enc["input_ids"].to(device), enc["attention_mask"].to(device))
                out[s0 : s0 + len(chunk)] = lg.cpu().numpy()
        return out

    def make_prompt(it: dict[str, Any]) -> str:
        tr_rec = transcripts.get(it["uid"])
        txt = (tr_rec["text"] if tr_rec else "") or ""
        prev = it.get("prev_other_text", "")
        hist = [{"role": "assistant", "text": prev}] if prev else []
        return format_qwen_chat_open(hist, txt, drop_trail_punct=True)

    dm_eot = splits["dev_model_eot"]
    dm_ign = splits["dev_model_ign"]
    txt_dev = text_only_splits["dev_ign"]

    al_eot = np.load(cache_dir / "dev_model_eot_alog.npy")
    tl_eot = encode_prompts([make_prompt(it) for it in dm_eot])
    y_eot = np.array([int(it["label_eot"]) for it in dm_eot], dtype=np.int64)
    src_eot = [source_group(it) for it in dm_eot]
    grp_eot = [meeting_group(it) for it in dm_eot]

    al_ign = np.load(cache_dir / "dev_model_ign_alog.npy")
    tl_ign = encode_prompts([make_prompt(it) for it in dm_ign])
    y_ign = np.array([int(it["label_ign"]) for it in dm_ign], dtype=np.int64)

    tl_txt = encode_prompts([format_qwen_chat_open(r["history"], r["text"], drop_trail_punct=True) for r in txt_dev]) if txt_dev else np.zeros((0, 2), dtype=np.float32)
    y_txt_ign = np.array([int(r["label_ign"]) for r in txt_dev], dtype=np.int64)

    del text_branch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # 5-fold grouped CV comparing audio_only vs linear_stacker vs confidence-gated residual MLP
    folds = _make_grouped_folds(grp_eot, n_folds=5)
    z_ao_cv, z_lin_cv = _grouped_cv_linear_stack(al_eot[:, 1], tl_eot[:, 1], y_eot, grp_eot, l2=0.05)

    def fit_gated_head(al_tr, tl_tr, y_tr, linear_mode: bool, steps: int = 350):
        head = TurnNetFusionHead(EMB_DIM, hidden=32, linear_mode=linear_mode)
        # Initialize linear stack weights from exact L-BFGS logistic regression!
        w_ao, b_ao = _fit_logreg_lbfgs(al_tr[:, 1:2], y_tr, l2=0.05)
        w_to, b_to = _fit_logreg_lbfgs(tl_tr[:, 1:2], y_tr, l2=0.05)
        w_mm, b_mm = _fit_logreg_lbfgs(np.column_stack([al_tr[:, 1], tl_tr[:, 1]]), y_tr, l2=0.05)
        with torch.no_grad():
            head.w_ao[1] = float(w_ao[0])
            head.b_ao[1] = float(b_ao)
            head.w_to[1] = float(w_to[0])
            head.b_to[1] = float(b_to)
            head.w_mm_a[1] = float(w_mm[0])
            head.w_mm_t[1] = float(w_mm[1])
            head.b_mm[1] = float(b_mm)
        if linear_mode:
            return head.eval()
        # Only optimize gated MLP residual + multimodal linear weights with strong L2 + modality dropout!
        opt = torch.optim.AdamW(
            [
                {"params": [head.w_mm_a, head.w_mm_t, head.b_mm], "lr": 1e-3, "weight_decay": 0.02},
                {"params": list(head.mlp.parameters()), "lr": 2e-3, "weight_decay": 0.08},
            ]
        )
        al_t = torch.tensor(al_tr, dtype=torch.float32)
        tl_t = torch.tensor(tl_tr, dtype=torch.float32)
        y_t = torch.tensor(y_tr, dtype=torch.float32)
        ae0 = torch.zeros((len(y_tr), EMB_DIM), dtype=torch.float32)
        te0 = torch.zeros((len(y_tr), EMB_DIM), dtype=torch.float32)
        mk11 = torch.ones((len(y_tr), 2), dtype=torch.float32)
        head.train()
        for _ in range(steps):
            out = head(ae0, al_t, te0, tl_t, mk11)[:, 1]
            loss = F.binary_cross_entropy_with_logits(out, y_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return head.eval()

    z_mlp_cv = np.zeros(len(y_eot), dtype=np.float64)
    for f in range(5):
        va = folds == f
        tr = ~va
        h_f = fit_gated_head(al_eot[tr], tl_eot[tr], y_eot[tr], linear_mode=False)
        with torch.no_grad():
            ae0 = torch.zeros((va.sum(), EMB_DIM), dtype=torch.float32)
            out = h_f(ae0, torch.tensor(al_eot[va], dtype=torch.float32), ae0, torch.tensor(tl_eot[va], dtype=torch.float32), torch.ones((va.sum(), 2), dtype=torch.float32))
            z_mlp_cv[va] = out[:, 1].numpy()

    print("\n=== Stage B 5-Fold Grouped-CV Fusion Selection on dev_model_eot (Out-of-Sample for Audio) ===", flush=True)
    for name in ["POOLED", "ami_v7", "extra:manifest", "disfluency_speech", "smartturn"]:
        idx = [i for i in range(len(dm_eot)) if name == "POOLED" or src_eot[i] == name]
        if not idx or len(set(y_eot[idx])) < 2:
            continue
        print(
            f"  {name:18s} (n={len(idx):4d}): "
            f"AO AUC={auc_score(z_ao_cv[idx], y_eot[idx]):.4f} NLL={nll_from_logits(z_ao_cv[idx], y_eot[idx]):.4f} | "
            f"LIN AUC={auc_score(z_lin_cv[idx], y_eot[idx]):.4f} NLL={nll_from_logits(z_lin_cv[idx], y_eot[idx]):.4f} | "
            f"MLP AUC={auc_score(z_mlp_cv[idx], y_eot[idx]):.4f} NLL={nll_from_logits(z_mlp_cv[idx], y_eot[idx]):.4f}",
            flush=True,
        )

    nll_lin = nll_from_logits(z_lin_cv, y_eot)
    nll_mlp = nll_from_logits(z_mlp_cv, y_eot)
    ami_idx = [i for i in range(len(dm_eot)) if src_eot[i] == "ami_v7"]
    ami_lin = auc_score(z_lin_cv[ami_idx], y_eot[ami_idx])
    ami_mlp = auc_score(z_mlp_cv[ami_idx], y_eot[ami_idx])
    # Require gated MLP to beat linear stacker by >= 0.002 NLL without regressing ami_v7 AUC
    use_linear = not ((nll_mlp <= nll_lin - 0.002) and (ami_mlp >= ami_lin - 0.002))
    print(
        f"  Selected Fusion Architecture: {'LINEAR_STACKER (zero-overfit)' if use_linear else 'CONFIDENCE_GATED_MLP'} "
        f"(CV NLL lin={nll_lin:.4f} vs mlp={nll_mlp:.4f} | ami_v7 lin={ami_lin:.4f} vs mlp={ami_mlp:.4f})",
        flush=True,
    )

    # Refit winning fusion head cleanly on full dev_model (both EOT and IGNORE across all 3 modality masks!)
    fusion_head = fit_gated_head(al_eot, tl_eot, y_eot, linear_mode=use_linear)

    # Fit IGNORE fusion weights cleanly on dev_model_ign (audio+text) + txt_dev_ign (text-only WearVox-clean!)
    w_ao_i, b_ao_i = _fit_logreg_lbfgs(al_ign[:, 0:1], y_ign, l2=0.05)
    # Combine audio-IGN + corpus_v5_3 text-IGN for text-only [0,1] head calibration
    tl_all_ign = np.concatenate([tl_ign[:, 0], tl_txt[:, 0]]) if len(tl_txt) else tl_ign[:, 0]
    y_all_ign = np.concatenate([y_ign, y_txt_ign]) if len(y_txt_ign) else y_ign
    w_to_i, b_to_i = _fit_logreg_lbfgs(tl_all_ign[:, None], y_all_ign, l2=0.05)
    w_mm_i, b_mm_i = _fit_logreg_lbfgs(np.column_stack([al_ign[:, 0], tl_ign[:, 0]]), y_ign, l2=0.05)
    with torch.no_grad():
        fusion_head.w_ao[0] = float(w_ao_i[0])
        fusion_head.b_ao[0] = float(b_ao_i)
        fusion_head.w_to[0] = float(w_to_i[0])
        fusion_head.b_to[0] = float(b_to_i)
        # Keep positive non-degenerate weights for multimodal IGNORE (audio + text)
        fusion_head.w_mm_a[0] = float(max(0.25, w_mm_i[0]))
        fusion_head.w_mm_t[0] = float(max(0.25, w_mm_i[1]))
        fusion_head.b_mm[0] = float(b_mm_i)

    print(
        f"  Final Fusion Weights:\n"
        f"    EOT: audio_only=({fusion_head.w_ao[1].item():.3f}, {fusion_head.b_ao[1].item():+.3f}) | "
        f"text_only=({fusion_head.w_to[1].item():.3f}, {fusion_head.b_to[1].item():+.3f}) | "
        f"multimodal=(w_a={fusion_head.w_mm_a[1].item():.3f}, w_t={fusion_head.w_mm_t[1].item():.3f}, b={fusion_head.b_mm[1].item():+.3f})\n"
        f"    IGN: audio_only=({fusion_head.w_ao[0].item():.3f}, {fusion_head.b_ao[0].item():+.3f}) | "
        f"text_only=({fusion_head.w_to[0].item():.3f}, {fusion_head.b_to[0].item():+.3f}) | "
        f"multimodal=(w_a={fusion_head.w_mm_a[0].item():.3f}, w_t={fusion_head.w_mm_t[0].item():.3f}, b={fusion_head.b_mm[0].item():+.3f})",
        flush=True,
    )

    out_ckpt = TURNNET_CKPT_DIR / "turnnet_v1_fusion_best.pt"
    torch.save(
        {
            "linear_mode": use_linear,
            "qwen_ckpt": str(qwen_ckpt_path),
            "cv_nll_ao": nll_from_logits(z_ao_cv, y_eot),
            "cv_nll_lin": nll_lin,
            "cv_nll_mlp": nll_mlp,
            "fusion_head": {k: v.detach().cpu() for k, v in fusion_head.state_dict().items()},
        },
        out_ckpt,
    )
    print(f"Saved Stage B out-of-sample fusion checkpoint -> {out_ckpt}", flush=True)
    return out_ckpt


def export_and_audit_turnnet_bundle(
    splits: dict[str, list[dict[str, Any]]],
    transcripts: dict[str, dict[str, Any]],
    text_only_splits: dict[str, list[dict[str, Any]]],
    pcm_path: Path,
    rirs: dict[str, Any],
    qwen_ckpt_path: Path,
    fusion_ckpt_path: Path,
    bundle_name: str = "kairos-turnnet-v1",
) -> Path:
    """
    Stage C: Export ONE unified `kairos-turnnet-v1/` bundle (`audio_encoder_q8.onnx`,
    `text_encoder_q8.onnx`, `fusion_head.onnx`, `tokenizer.json`, `turnnet_manifest.json`,
    20-clip multimodal `parity_fixture.json`), calibrate directly on Q8 ONNX outputs,
    and run the mandatory 5-gate anti-shortcut audit on `dev_calib`!
    """
    (
        ort, torch, _, _, QuantType, quantize_dynamic,
        _, _, AutoTokenizer, _,
        AudioEncoderBranch, TextEncoderBranch, OnnxTextExportWrapper, TurnNetFusionHead,
    ) = _import_turnnet_modules()

    out_dir = TURNNET_BUNDLE_DIR / bundle_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Stage C Exporting Unified Bundle -> {out_dir} ===", flush=True)

    # 1. Frozen verified medium-v4 audio branch
    audio_base = ba.build_factored_audio_model(WHISPER_BASE_ID)
    audio_base.load_state_dict(torch.load(AUDIO_S2_CKPT, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    audio_branch = AudioEncoderBranch(audio_base).cpu().float().eval()

    # 2. Winning Stage A causal-Whisper Qwen LoRA merged branch
    q_ck = torch.load(qwen_ckpt_path, map_location="cpu", weights_only=False)
    text_branch = TextEncoderBranch(QWEN_BASE_ID)
    text_branch.enc.load_state_dict(q_ck["text_enc_merged"], strict=True)
    text_branch.eot_head.load_state_dict(q_ck["text_eot_head"], strict=True)
    text_branch.ign_head.load_state_dict(q_ck["text_ign_head"], strict=True)
    text_branch.text_proj.load_state_dict(q_ck["text_proj"], strict=True)
    text_branch.cpu().float().eval()

    # 3. Winning Stage B out-of-sample fusion head
    f_ck = torch.load(fusion_ckpt_path, map_location="cpu", weights_only=False)
    fusion_head = TurnNetFusionHead(EMB_DIM, hidden=32, linear_mode=bool(f_ck.get("linear_mode", True)))
    fusion_head.load_state_dict(f_ck["fusion_head"], strict=True)
    fusion_head.cpu().float().eval()

    # Export & Q8-quantize audio_encoder
    a_fp32 = out_dir / "_tmp_audio_fp32.onnx"
    a_q8 = out_dir / "audio_encoder_q8.onnx"
    dummy_a = torch.zeros((1, ba.N_MELS, ba.N_FRAMES), dtype=torch.float32)
    torch.onnx.export(
        audio_branch, (dummy_a,), str(a_fp32),
        input_names=["input_features"], output_names=["audio_logits", "audio_emb"],
        dynamic_axes={"input_features": {0: "batch"}, "audio_logits": {0: "batch"}, "audio_emb": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    quantize_dynamic(str(a_fp32), str(a_q8), weight_type=QuantType.QInt8)
    a_fp32.unlink(missing_ok=True)

    # Export & Q8-quantize text_encoder + tokenizer.json
    t_wrap = OnnxTextExportWrapper(text_branch).cpu().float().eval()
    t_fp32 = out_dir / "_tmp_text_fp32.onnx"
    t_q8 = out_dir / "text_encoder_q8.onnx"
    dummy_ids = torch.tensor([[151644, 872, 198, 9707]], dtype=torch.int64)
    dummy_mask = torch.ones_like(dummy_ids, dtype=torch.int64)
    torch.onnx.export(
        t_wrap, (dummy_ids, dummy_mask), str(t_fp32),
        input_names=["input_ids", "attention_mask"], output_names=["text_logits", "text_emb"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "text_logits": {0: "batch"},
            "text_emb": {0: "batch"},
        },
        opset_version=17, dynamo=False,
    )
    quantize_dynamic(str(t_fp32), str(t_q8), weight_type=QuantType.QInt8)
    t_fp32.unlink(missing_ok=True)
    tok = AutoTokenizer.from_pretrained(QWEN_BASE_ID)
    tok.backend_tokenizer.save(str(out_dir / "tokenizer.json"))

    # Export FP32 fusion_head (<50 KB, <0.05 ms)
    f_onnx = out_dir / "fusion_head.onnx"
    torch.onnx.export(
        fusion_head,
        (
            torch.zeros((1, EMB_DIM), dtype=torch.float32),
            torch.zeros((1, 2), dtype=torch.float32),
            torch.zeros((1, EMB_DIM), dtype=torch.float32),
            torch.zeros((1, 2), dtype=torch.float32),
            torch.ones((1, 2), dtype=torch.float32),
        ),
        str(f_onnx),
        input_names=["audio_emb", "audio_logits", "text_emb", "text_logits", "modality_mask"],
        output_names=["logits"],
        dynamic_axes={
            "audio_emb": {0: "batch"},
            "audio_logits": {0: "batch"},
            "text_emb": {0: "batch"},
            "text_logits": {0: "batch"},
            "modality_mask": {0: "batch"},
            "logits": {0: "batch"},
        },
        opset_version=17, dynamo=False,
    )

    print(
        f"  Exported ONNX: audio_q8={a_q8.stat().st_size/1e6:.1f}MB | "
        f"text_q8={t_q8.stat().st_size/1e6:.1f}MB | fusion_fp32={f_onnx.stat().st_size/1e3:.1f}KB",
        flush=True,
    )

    # Post-Q8 calibration & mandatory 5-gate anti-shortcut audit directly on Q8 ONNX sessions!
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    sess_a = ort.InferenceSession(str(a_q8), sess_options=so, providers=["CPUExecutionProvider"])
    sess_t = ort.InferenceSession(str(t_q8), sess_options=so, providers=["CPUExecutionProvider"])
    sess_f = ort.InferenceSession(str(f_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    pcm_mmap = np.memmap(pcm_path, dtype=np.int16, mode="r") if pcm_path.exists() else None
    ami_mmap = np.memmap(ba.AMI_HOLDS_PCM, dtype=np.int16, mode="r") if ba.AMI_HOLDS_PCM.exists() else None
    fc = ba._AudioFileLRU(max_items=512)

    def run_q8_text(prompt: str):
        ids = tok.encode(prompt, add_special_tokens=False)[:MAX_TEXT_TOKENS]
        if not ids:
            ids = [tok.eos_token_id]
        inp_ids = np.array([ids], dtype=np.int64)
        inp_msk = np.ones_like(inp_ids, dtype=np.int64)
        return sess_t.run(None, {"input_ids": inp_ids, "attention_mask": inp_msk})

    def run_q8_one(item: dict[str, Any], blank_speech: bool = False, use_text: bool = True):
        rng = np.random.default_rng(ba.stable_seed(item["uid"]))
        pcm = ba.render_item_pcm(item, pcm_mmap, rirs, fc, is_train=False, rng=rng, ami_holds_mmap=ami_mmap)
        if blank_speech:
            pcm_f = pcm.astype(np.float32) / 32768.0
            win = 320
            rms = np.array([np.sqrt(np.mean(pcm_f[i : i + win] ** 2) + 1e-12) for i in range(0, max(1, len(pcm_f) - win + 1), win)])
            voiced = np.where(rms > 0.015)[0]
            if len(voiced) > 0:
                end_v = min(len(pcm), int((voiced[-1] + 1) * win))
                pcm = pcm.copy()
                pcm[:end_v] = 0
        feats = ba.log_mel_rust_exact(pcm)
        al, ae = sess_a.run(None, {"input_features": feats[None, :, :]})
        tr_rec = transcripts.get(item["uid"])
        txt = (tr_rec["text"] if tr_rec else "") or ""
        prev = item.get("prev_other_text", "")
        hist = [{"role": "assistant", "text": prev}] if prev else []
        prompt = format_qwen_chat_open(hist, txt, drop_trail_punct=True)
        if use_text:
            tl, te = run_q8_text(prompt)
            mm = np.array([[1.0, 1.0]], dtype=np.float32)
        else:
            tl = np.zeros((1, 2), dtype=np.float32)
            te = np.zeros((1, EMB_DIM), dtype=np.float32)
            mm = np.array([[1.0, 0.0]], dtype=np.float32)
        lg = sess_f.run(None, {"audio_emb": ae, "audio_logits": al, "text_emb": te, "text_logits": tl, "modality_mask": mm})[0][0]
        return pcm, prompt, float(lg[0]), float(lg[1]), float(al[0][1]), float(tl[0][1])

    # Balanced audit set from dev_calib_eot across every real source
    cal_eot_items = splits["dev_calib_eot"]
    by_src = defaultdict(list)
    for it in cal_eot_items:
        by_src[source_group(it)].append(it)

    audit_items, audit_srcs = [], []
    for src, rows in sorted(by_src.items()):
        pos = [x for x in rows if x["label_eot"] == 1][:120]
        neg = [x for x in rows if x["label_eot"] == 0][:120]
        audit_items.extend(pos + neg)
        audit_srcs.extend([src] * (len(pos) + len(neg)))

    z_mm, z_ao, z_to, z_blank, y_eot = [], [], [], [], []
    parity_rows = []
    for i, it in enumerate(audit_items):
        pcm, prompt, zi, ze, za, zt = run_q8_one(it, blank_speech=False, use_text=True)
        _, _, _, ze_ao, _, _ = run_q8_one(it, blank_speech=False, use_text=False)
        _, _, _, ze_bl, _, _ = run_q8_one(it, blank_speech=True, use_text=False)
        z_mm.append(ze)
        z_ao.append(ze_ao)
        z_to.append(zt)
        z_blank.append(ze_bl)
        y_eot.append(int(it["label_eot"]))
        if len(parity_rows) < 20 and i % max(1, len(audit_items) // 20) == 0:
            parity_rows.append((it, pcm, prompt, zi, ze))

    T_eot, eot_bias = ba.fit_platt_scaling(z_mm, y_eot)
    print("\n=== MANDATORY 5-GATE POST-Q8 AUDIT (dev_calib_eot, strip_trailing_punct=True) ===", flush=True)
    print(
        f"  [Gate 1: Q8 Real Multimodal] POOLED mm={auc_score(z_mm, y_eot):.4f} | "
        f"audio_only={auc_score(z_ao, y_eot):.4f} | text_only={auc_score(z_to, y_eot):.4f}",
        flush=True,
    )
    print(f"  [Gate 2: Blanked-Speech Audio Shortcut (MUST <= 0.55)] POOLED={auc_score(z_blank, y_eot):.4f}", flush=True)
    for src in sorted(set(audit_srcs)):
        idx_s = [k for k, s in enumerate(audit_srcs) if s == src]
        yy = [y_eot[k] for k in idx_s]
        am = auc_score([z_mm[k] for k in idx_s], yy)
        aa = auc_score([z_ao[k] for k in idx_s], yy)
        at = auc_score([z_to[k] for k in idx_s], yy)
        ab = auc_score([z_blank[k] for k in idx_s], yy)
        flag = "[PASS]" if ab <= 0.55 else "[SHORTCUT_WARN]"
        print(f"    {src:18s} (n={len(idx_s):3d}): mm={am:.4f} ({am-aa:+.4f}) | ao={aa:.4f} | text={at:.4f} | blank={ab:.4f} {flag}", flush=True)

    # Gate 3: Audio+Text IGN on dev_calib_ign
    ign_items = splits["dev_calib_ign"]
    cal_ign = [x for x in ign_items if x["label_ign"] == 1][:300] + [x for x in ign_items if x["label_ign"] == 0][:300]
    zi_cal, yi_cal = [], []
    for it in cal_ign:
        _, _, zi, _, _, _ = run_q8_one(it, blank_speech=False, use_text=True)
        zi_cal.append(zi)
        yi_cal.append(int(it["label_ign"]))
    T_ign, ign_bias = ba.fit_platt_scaling(zi_cal, yi_cal)
    print(f"  [Gate 3: Q8 Calib Multimodal IGN (n={len(yi_cal)})] AUC={auc_score(zi_cal, yi_cal):.4f} | T_ign={T_ign:.4f} bias={ign_bias:+.4f}", flush=True)

    # Gate 4: Text-only WearVox-clean corpus_v5_3 IGNORE
    txt_cal = text_only_splits["dev_ign_calib"]
    txt_pos = [x for x in txt_cal if x["label_ign"] == 1][:250]
    txt_neg = [x for x in txt_cal if x["label_ign"] == 0][:250]
    if txt_pos and txt_neg:
        zi_t, yi_t = [], []
        ae0 = np.zeros((1, EMB_DIM), dtype=np.float32)
        al0 = np.zeros((1, 2), dtype=np.float32)
        mm01 = np.array([[0.0, 1.0]], dtype=np.float32)
        for r in txt_pos + txt_neg:
            p = format_qwen_chat_open(r["history"], r["text"], drop_trail_punct=True)
            tl, te = run_q8_text(p)
            lg = sess_f.run(None, {"audio_emb": ae0, "audio_logits": al0, "text_emb": te, "text_logits": tl, "modality_mask": mm01})[0][0]
            zi_t.append(float(lg[0]))
            yi_t.append(int(r["label_ign"]))
        print(f"  [Gate 4: Q8 Text-Only WearVox-Clean IGNORE (n={len(yi_t)})] AUC={auc_score(zi_t, yi_t):.4f}", flush=True)

    print(f"  [Gate 5: Q8 Calib EOT (n={len(y_eot)})] T_eot={T_eot:.4f} eot_bias={eot_bias:+.4f} cal={ba.binary_metrics_from_logit(z_mm, y_eot, T_eot, eot_bias)}", flush=True)

    # Write 20-clip golden multimodal parity fixture
    import soundfile as sf

    parity_entries = []
    for idx, (it, pcm, prompt, zi, ze) in enumerate(parity_rows):
        wav_name = f"parity_{idx:02d}.wav"
        sf.write(str(out_dir / wav_name), pcm, ba.SAMPLE_RATE, subtype="PCM_16")
        p_ign = 1.0 / (1.0 + math.exp(-(zi / T_ign + ign_bias)))
        p_ra = 1.0 / (1.0 + math.exp(-(ze / T_eot + eot_bias)))
        parity_entries.append({
            "audio_file": wav_name,
            "prompt": prompt,
            "expected_z_ign": zi,
            "expected_z_eot": ze,
            "expected_respond_prob": (1.0 - p_ign) * p_ra,
            "expected_wait_prob": (1.0 - p_ign) * (1.0 - p_ra),
            "expected_ignore_prob": p_ign,
            "max_logit_delta": 0.15,
            "max_prob_delta": 0.05,
        })
    (out_dir / "parity_fixture.json").write_text(json.dumps(parity_entries, indent=2), encoding="utf-8")

    manifest = {
        "manifest_version": 1,
        "model_id": bundle_name,
        "model_version": "v1-multimodal-q8",
        "license": "apache-2.0",
        "strip_trailing_punct": True,
        "fusion_mode": "linear" if bool(f_ck.get("linear_mode", True)) else "gated_mlp",
        "audio_onnx_file": "audio_encoder_q8.onnx",
        "audio_onnx_sha256": hashlib.sha256(a_q8.read_bytes()).hexdigest(),
        "text_onnx_file": "text_encoder_q8.onnx",
        "text_onnx_sha256": hashlib.sha256(t_q8.read_bytes()).hexdigest(),
        "fusion_onnx_file": "fusion_head.onnx",
        "fusion_onnx_sha256": hashlib.sha256(f_onnx.read_bytes()).hexdigest(),
        "tokenizer_file": "tokenizer.json",
        "embedding_dim": EMB_DIM,
        "max_text_tokens": MAX_TEXT_TOKENS,
        "sample_rate_hz": ba.SAMPLE_RATE,
        "window_ms": ba.WINDOW_MS,
        "temperature": T_eot,
        "eot_bias": eot_bias,
        "ignore_temperature": T_ign,
        "ignore_bias": ign_bias,
        "ignore_prior_shift": 0.0,
    }
    (out_dir / "turnnet_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"EXPORTED_TURNNET_BUNDLE_DONE -> {out_dir}", flush=True)
    return out_dir


def self_test():
    """Fast offline structural & numerical sanity test (runs without checkpoints or GPU)."""
    assert strip_trailing_punct("I'm worried that it might...") == "I'm worried that it might"
    assert strip_trailing_punct("Hello? ") == "Hello"
    p = format_qwen_chat_open([{"role": "assistant", "text": "How can I help?"}], "Well, I think.")
    assert p == "<|im_start|>assistant\nHow can I help?<|im_end|>\n<|im_start|>user\nWell, I think"
    assert abs(auc_score([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) - 0.75) < 1e-9
    assert source_group({"source": "ami_real_hold", "uid": "x"}) == "ami_v7"
    assert source_group({"source": "ami_real_handoff", "uid": "x"}) == "ami_v7"

    import torch

    (*_, TurnNetFusionHead) = _import_turnnet_modules()
    for lm in (True, False):
        head = TurnNetFusionHead(EMB_DIM, hidden=32, linear_mode=lm).eval()
        ae = torch.randn(4, EMB_DIM)
        al = torch.randn(4, 2)
        te = torch.randn(4, EMB_DIM)
        tl = torch.randn(4, 2)
        out_ao = head(ae, al, te, tl, torch.tensor([[1.0, 0.0]] * 4))
        assert torch.allclose(out_ao, al, atol=1e-5), f"Audio-only init mismatch (linear={lm})"
        out_to = head(ae, al, te, tl, torch.tensor([[0.0, 1.0]] * 4))
        assert torch.allclose(out_to, tl, atol=1e-5), f"Text-only init mismatch (linear={lm})"
        out_mm = head(ae, al, te, tl, torch.tensor([[1.0, 1.0]] * 4))
        expected_mm = torch.stack([0.5 * al[:, 0] + 0.5 * tl[:, 0], 0.85 * al[:, 1] + 0.15 * tl[:, 1]], dim=-1)
        assert torch.allclose(out_mm, expected_mm, atol=1e-5), f"Multimodal zero-init mismatch (linear={lm})"
    print("SELF_TEST_PASSED: TurnNet v1 text-first / OOS fusion / zero-init parity / punct strip verified!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", choices=["cache", "qwen", "fusion", "export", "full"], default="full")
    ap.add_argument("--extra-dataset", action="append", default=[])
    ap.add_argument("--cache-dir", default=str(TRAIN_ROOT / "data" / "turnnet_v1_cache"))
    ap.add_argument("--qwen-epochs", type=int, default=3)
    ap.add_argument("--bundle-name", default="kairos-turnnet-v1")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    extra_paths = args.extra_dataset or [
        str(TRAIN_ROOT / "data/perit_holds_v7/manifest.jsonl"),
        str(TRAIN_ROOT / "data/ami_multipause_v8/manifest.jsonl"),
    ]
    rirs = ba.discover_rirs_noises(ba.RIRS_DIR)
    extra = ba.load_extra_datasets(extra_paths)
    pcm_path, base_rows = ba.build_or_load_base_corpus()
    splits = ba.assemble_corpus_splits(base_rows, rirs, extra_splits=extra)
    transcripts = load_all_transcripts(TRANSCRIPT_BASE)
    print(f"Loaded causal transcripts: {len(transcripts)} unique UIDs", flush=True)
    text_only = load_text_only_ignore_rows(CORPUS_V5_3)

    cache_dir = Path(args.cache_dir).expanduser()
    qwen_ckpt = TURNNET_CKPT_DIR / "turnnet_v1_qwen_best.pt"
    fusion_ckpt = TURNNET_CKPT_DIR / "turnnet_v1_fusion_best.pt"

    if args.stage in ("cache", "full"):
        build_feature_cache(splits, transcripts, text_only, pcm_path, rirs, cache_dir)
    if args.stage in ("qwen", "full"):
        qwen_ckpt = train_stage_a_qwen_lora(splits, transcripts, text_only, cache_dir, epochs=args.qwen_epochs)
    if args.stage in ("fusion", "full"):
        fusion_ckpt = train_stage_b_oos_fusion(splits, transcripts, text_only, cache_dir, qwen_ckpt)
    if args.stage in ("export", "full"):
        export_and_audit_turnnet_bundle(splits, transcripts, text_only, pcm_path, rirs, qwen_ckpt, fusion_ckpt, bundle_name=args.bundle_name)


if __name__ == "__main__":
    main()
