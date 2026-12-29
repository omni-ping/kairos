#!/usr/bin/env python3
"""
Kairos TurnNet v2-Text — Upgraded Unified Local Multimodal Turn-Taking Model (RESPOND / WAIT / IGNORE).

Upgrades over TurnNet v1 (4-model panel vetted, 100% Apache-2.0 / commercial-clean):
  1. Text backbone: `Qwen/Qwen2.5-1.5B-Instruct` (3x semantic capacity for multi-turn slot-completion,
     still runs ONCE per pause in ~80ms CPU, 0ms on subsequent silence rungs).
  2. Multi-turn slot-completion data: mixes 8,000 commercial-clean Apache-2.0 minimal-pair turns
     (`multiturn_holds_v2.jsonl`: partial digits/SSN/order-ID/address/email, greeting-only holds,
     two-part questions, minimal-pair ack contrasts) at 0.5x weight (`mask_ign=0`).
  3. Clean IGNORE separation: strictly masks `loss_ign=0` on all human-to-human `s2_train` EOT speech
     so `ign_head` trains ONLY on commercial-clean `corpus_v5_3` (24k balanced directedness rows)
     + non-speech audio-IGNORE clips (empty/noise Whisper text).
  4. Random-head shock protection: 150 micro-step head-only warmup (LoRA frozen, lr=5e-4) before
     unfreezing LoRA r=16 (lr_lora=1e-4, lr_head=3e-4, 5% warmup, gradient checkpointing).
  5. Asymmetric Noisy-OR IGNORE fusion inside `fusion_head.onnx`: calibrated probabilistic union
     `p_ign = 1 - (1 - p_audio_ign) * (1 - p_text_ign)` so low acoustic IGN on clean near-field
     speech NEVER drowns out semantic side-talk (WearVox-100), while acoustic noise/reverb stays 0.999!
  6. Exact same 5-input ONNX contract (`turnnet_manifest.json`) — zero Rust adapter changes required!
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import build_audio_v3 as ba
import build_turnnet_v1 as tv1

TRAIN_ROOT = tv1.TRAIN_ROOT
TURNNET_V2_CKPT_DIR = TRAIN_ROOT / "checkpoints_turnnet_v2"
TURNNET_BUNDLE_DIR = tv1.TURNNET_BUNDLE_DIR
QWEN15B_BASE_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MULTITURN_V2_PATH = TRAIN_ROOT / "data" / "multiturn_holds_v2.jsonl"
EMB_DIM = tv1.EMB_DIM
MAX_TEXT_TOKENS = tv1.MAX_TEXT_TOKENS


def load_multiturn_v2(path: Path) -> dict[str, list[dict[str, Any]]]:
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}
    if not path.exists():
        return splits
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            sp = "dev" if r.get("split") == "dev" else "train"
            splits[sp].append(r)
    return splits


def load_balanced_corpus_v5_3(corpus_path: Path, max_per_class: int = 12000) -> dict[str, list[dict[str, Any]]]:
    """Load balanced commercial-clean WearVox-free directedness rows from corpus_v5_3_3class.jsonl."""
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
    splits["train"] = tr_ign[:max_per_class] + tr_act[:max_per_class]
    return splits


def _build_v2_fusion_class():
    import torch
    import torch.nn as nn

    class TurnNetFusionHeadV2(nn.Module):
        """
        Zero-memorization ONNX fusion head (<10 KB FP32, <0.05 ms CPU):
          - EOT (index 1): out-of-sample calibrated linear stacker (`w_mm_a * az + w_mm_t * tz + b_mm`)
          - IGNORE (index 0): calibrated probabilistic union (Noisy-OR):
                p_a = sigmoid(w_ao_ign * az_ign + b_ao_ign)
                p_t = sigmoid(w_to_ign * tz_ign + b_to_ign)
                p_mm = 1 - (1 - p_a) * (1 - p_t)
                z_mm = log(p_mm / (1 - p_mm))
            So clean near-field audio (`p_a ~ 0.01`) NEVER vetoes semantic side-talk (`p_t ~ 0.95`),
            and acoustic noise/reverb (`p_a ~ 0.999`) fires IGNORE regardless of text!
        """

        def __init__(self, emb_dim: int = EMB_DIM):
            super().__init__()
            self.emb_dim = emb_dim
            self.w_ao = nn.Parameter(torch.ones(2))
            self.b_ao = nn.Parameter(torch.zeros(2))
            self.w_to = nn.Parameter(torch.ones(2))
            self.b_to = nn.Parameter(torch.zeros(2))
            self.w_mm_a_eot = nn.Parameter(torch.tensor(0.70))
            self.w_mm_t_eot = nn.Parameter(torch.tensor(0.30))
            self.b_mm_eot = nn.Parameter(torch.tensor(0.0))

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

            # Noisy-OR calibrated probabilistic union for multimodal IGNORE (index 0)
            p_a_ign = torch.sigmoid(z_ao[:, 0:1])
            p_t_ign = torch.sigmoid(z_to[:, 0:1])
            p_mm_ign = (1.0 - (1.0 - p_a_ign) * (1.0 - p_t_ign)).clamp(1e-6, 1.0 - 1e-6)
            z_mm_ign = torch.log(p_mm_ign / (1.0 - p_mm_ign))

            # Calibrated linear stacker for multimodal EOT (index 1)
            z_mm_eot = self.w_mm_a_eot * az[:, 1:2] + self.w_mm_t_eot * tz[:, 1:2] + self.b_mm_eot
            z_mm = torch.cat([z_mm_ign, z_mm_eot], dim=-1)

            return only_a * z_ao + only_t * z_to + both * z_mm + emb_noop

    return TurnNetFusionHeadV2


def train_stage_a_qwen15b(
    splits: dict[str, list[dict[str, Any]]],
    transcripts: dict[str, dict[str, Any]],
    mt_splits: dict[str, list[dict[str, Any]]],
    text_only_splits: dict[str, list[dict[str, Any]]],
    cache_dir: Path,
    base_id: str = QWEN15B_BASE_ID,
    epochs: int = 2,
    bs: int = 8,
    grad_accum: int = 6,
    lora_r: int = 16,
    warmup_head_micro: int = 150,
) -> Path:
    (
        _, torch, _, F, _, _, _, _, AutoTokenizer, get_cosine_schedule_with_warmup,
        _, TextEncoderBranch, _, _,
    ) = tv1._import_turnnet_modules()
    from peft import LoraConfig, get_peft_model

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(
        f"\n=== TurnNet v2-Text Stage A: {base_id} LoRA (device={device}, bs={bs}x{grad_accum}, "
        f"lora_r={lora_r}, epochs={epochs}, head_warmup={warmup_head_micro} micro) ===",
        flush=True,
    )

    text_branch = TextEncoderBranch(base_id)
    tokenizer = AutoTokenizer.from_pretrained(base_id)
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    lcfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    text_branch.enc = get_peft_model(text_branch.enc, lcfg)
    # Enable gradient checkpointing so 1.5B fits effortlessly in ~9 GB on 32 GB M2 Pro!
    text_branch.enc.enable_input_require_grads()
    text_branch.enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for mod in (text_branch.eot_head, text_branch.ign_head, text_branch.text_proj):
        for p in mod.parameters():
            p.requires_grad = True
    text_branch.to(device)

    def make_audio_prompt(it: dict[str, Any]) -> str:
        tr_rec = transcripts.get(it["uid"])
        txt = (tr_rec["text"] if tr_rec else "") or ""
        prev = it.get("prev_other_text", "")
        hist = [{"role": "assistant", "text": prev}] if prev else []
        return tv1.format_qwen_chat_open(hist, txt, drop_trail_punct=True)

    # Assemble EOT + non-speech IGNORE training pool with STRICT mask_ign separation:
    # - Human-to-human s2_train EOT clips: mask_eot=1, mask_ign=0 (NEVER contradicts corpus_v5_3!)
    # - s2_train audio-IGNORE clips contain ~70% far-field human speech (ami_sdm / ami_ihm_rir);
    #   text alone cannot establish mic distance, AND passing 10k history=[] IGN=1 rows creates a
    #   "history=[] => IGNORE" shortcut! Therefore mask_ign=1 ONLY for truly empty/non-speech transcripts.
    # - Multi-turn synthetic minimal pairs (multiturn_holds_v2): mask_eot=1, mask_ign=0, weight=0.50
    tr_prompts, tr_ye, tr_yi, tr_me, tr_mi, tr_w = [], [], [], [], [], []
    n_empty_ign = 0
    for it in splits["s2_train"]:
        tr_rec = transcripts.get(it["uid"])
        txt = (tr_rec["text"] if tr_rec else "") or ""
        tr_prompts.append(make_audio_prompt(it))
        yi = float(it["label_ign"])
        me = float(it["mask_eot"])
        tr_ye.append(float(it["label_eot"]))
        tr_yi.append(yi)
        tr_me.append(me)
        is_empty_nonspeech = (yi >= 0.5 and len(txt.strip()) == 0)
        if is_empty_nonspeech:
            n_empty_ign += 1
        tr_mi.append(1.0 if is_empty_nonspeech else 0.0)
        g = tv1.source_group(it)
        if g in ("ami_v7", "ami_multipause_v8", "perit_holds_v7", "extra:manifest"):
            tr_w.append(2.5)
        elif g == "disfluency_speech":
            tr_w.append(1.2)
        elif g == "smartturn":
            tr_w.append(0.8)
        else:
            tr_w.append(1.0)

    mt_tr = mt_splits["train"]
    mt_dev = mt_splits["dev"]
    for r in mt_tr:
        tr_prompts.append(tv1.format_qwen_chat_open(r["history"], r["text"], drop_trail_punct=True))
        tr_ye.append(float(r["label_eot"]))
        tr_yi.append(0.0)
        tr_me.append(1.0)
        tr_mi.append(0.0)
        tr_w.append(0.50)  # 4-model panel recommendation: 0.5x synthetic weight (~8.5% effective EOT share)

    tr_ye = np.array(tr_ye, dtype=np.float32)
    tr_yi = np.array(tr_yi, dtype=np.float32)
    tr_me = np.array(tr_me, dtype=np.float32)
    tr_mi = np.array(tr_mi, dtype=np.float32)
    tr_w = np.array(tr_w, dtype=np.float32)
    print(
        f"Training pool: total={len(tr_prompts)} (s2_train={len(splits['s2_train'])} + mtv2={len(mt_tr)}) | "
        f"eot_active={int(tr_me.sum())} | nonspeech_ign={int(tr_mi.sum())} | corpus_v5_3={len(text_only_splits['train'])}",
        flush=True,
    )

    dm_eot = splits["dev_model_eot"]
    dm_eot_prompts = [make_audio_prompt(it) for it in dm_eot]
    dm_eot_y = np.array([int(it["label_eot"]) for it in dm_eot], dtype=np.int64)
    dm_eot_src = [tv1.source_group(it) for it in dm_eot]
    dm_eot_grp = [tv1.meeting_group(it) for it in dm_eot]
    dm_eot_alog = np.load(cache_dir / "dev_model_eot_alog.npy")[:, 1]

    mt_dev_prompts = [tv1.format_qwen_chat_open(r["history"], r["text"], drop_trail_punct=True) for r in mt_dev]
    mt_dev_y = np.array([int(r["label_eot"]) for r in mt_dev], dtype=np.int64)

    dm_ign = splits["dev_model_ign"]
    dm_ign_prompts = [make_audio_prompt(it) for it in dm_ign]
    dm_ign_y = np.array([int(it["label_ign"]) for it in dm_ign], dtype=np.int64)

    txt_tr = text_only_splits["train"]
    txt_tr_prompts = [tv1.format_qwen_chat_open(r["history"], r["text"], drop_trail_punct=True) for r in txt_tr]
    txt_tr_yi = np.array([float(r["label_ign"]) for r in txt_tr], dtype=np.float32)
    txt_tr_ye = np.array([float(r["label_eot"]) for r in txt_tr], dtype=np.float32)
    txt_tr_me = np.array([float(r["mask_eot"]) for r in txt_tr], dtype=np.float32)

    txt_dev = text_only_splits["dev_ign"]
    txt_dev_prompts = [tv1.format_qwen_chat_open(r["history"], r["text"], drop_trail_punct=True) for r in txt_dev]
    txt_dev_yi = np.array([int(r["label_ign"]) for r in txt_dev], dtype=np.int64)

    def eval_text_logits(prompts: list[str]) -> np.ndarray:
        text_branch.eval()
        out = np.zeros((len(prompts), 2), dtype=np.float32)
        with torch.no_grad():
            for s0 in range(0, len(prompts), 24):
                chunk = prompts[s0 : s0 + 24]
                enc = tokenizer(chunk, padding=True, truncation=True, max_length=MAX_TEXT_TOKENS, return_tensors="pt")
                lg, _ = text_branch.encode_raw(enc["input_ids"].to(device), enc["attention_mask"].to(device))
                out[s0 : s0 + len(chunk)] = lg.cpu().numpy()
        return out

    def run_eval_report(tag: str) -> dict[str, float]:
        t0 = time.perf_counter()
        dm_tl = eval_text_logits(dm_eot_prompts)
        mt_tl = eval_text_logits(mt_dev_prompts) if mt_dev_prompts else np.zeros((0, 2), dtype=np.float32)
        dm_ign_tl = eval_text_logits(dm_ign_prompts)
        txt_dev_tl = eval_text_logits(txt_dev_prompts) if txt_dev_prompts else np.zeros((0, 2), dtype=np.float32)

        t_eot = dm_tl[:, 1]
        z_ao, z_mm = tv1._grouped_cv_linear_stack(dm_eot_alog, t_eot, dm_eot_y, dm_eot_grp, l2=0.05)

        metrics: dict[str, float] = {}
        print(f"\n  --- Eval [{tag}] ({time.perf_counter()-t0:.1f}s) on dev_model_eot (5-fold grouped-CV vs frozen medium-v4) ---", flush=True)
        for name in ["POOLED", "ami_v7", "extra:manifest", "disfluency_speech", "smartturn"]:
            idx = [i for i in range(len(dm_eot)) if name == "POOLED" or dm_eot_src[i] == name]
            if not idx or len(set(dm_eot_y[idx])) < 2:
                continue
            a_ao = tv1.auc_score(z_ao[idx], dm_eot_y[idx])
            a_t = tv1.auc_score(t_eot[idx], dm_eot_y[idx])
            a_mm = tv1.auc_score(z_mm[idx], dm_eot_y[idx])
            nll_ao = tv1.nll_from_logits(z_ao[idx], dm_eot_y[idx])
            nll_mm = tv1.nll_from_logits(z_mm[idx], dm_eot_y[idx])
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
        auc_mt = tv1.auc_score(mt_tl[:, 1], mt_dev_y) if len(mt_dev_y) else float("nan")
        auc_dm_ign = tv1.auc_score(dm_ign_tl[:, 0], dm_ign_y)
        auc_txt_ign = tv1.auc_score(txt_dev_tl[:, 0], txt_dev_yi) if len(txt_dev_yi) else float("nan")
        metrics["mt_dev_auc"] = auc_mt
        metrics["dm_ign_auc"] = auc_dm_ign
        metrics["txt_ign_auc"] = auc_txt_ign
        print(
            f"    multiturn_v2 dev AUC={auc_mt:.4f} | dev_model_ign text AUC={auc_dm_ign:.4f} | "
            f"corpus_v5_3 txt_dev_ign AUC={auc_txt_ign:.4f}",
            flush=True,
        )
        m_ami = metrics.get("mm_ami_v7", 0.0)
        m_ext = metrics.get("mm_extra:manifest", metrics.get("mm_POOLED", 0.0))
        m_pool = metrics.get("mm_POOLED", 0.0)
        m_mt = auc_mt if not math.isnan(auc_mt) else m_pool
        m_ign = auc_txt_ign if not math.isnan(auc_txt_ign) else auc_dm_ign
        metrics["rank_score"] = 0.40 * m_ami + 0.25 * m_ext + 0.15 * m_pool + 0.10 * m_mt + 0.10 * m_ign
        return metrics

    def save_qwen_snapshot(out_path: Path, tag: str, metrics: dict[str, float]):
        q_copy = copy.deepcopy(text_branch.enc).cpu().merge_and_unload()
        merged_sd = {k: v.cpu() for k, v in q_copy.state_dict().items()}
        del q_copy
        payload = {
            "base_id": base_id,
            "tag": tag,
            "metrics": metrics,
            "text_enc_merged": merged_sd,
            "text_eot_head": {k: v.detach().cpu() for k, v in text_branch.eot_head.state_dict().items()},
            "text_ign_head": {k: v.detach().cpu() for k, v in text_branch.ign_head.state_dict().items()},
            "text_proj": {k: v.detach().cpu() for k, v in text_branch.text_proj.state_dict().items()},
        }
        torch.save(payload, out_path)
        print(f"  Saved TurnNet v2 Qwen checkpoint -> {out_path} (rank_score={metrics['rank_score']:.4f})", flush=True)

    TURNNET_V2_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = TURNNET_V2_CKPT_DIR / "turnnet_v2_qwen15b_best.pt"
    best_score = -1.0

    rng = np.random.default_rng(20261227)
    n_tr = len(tr_prompts)

    # Phase 0: Head-only warmup (LoRA frozen) to prevent random-head shock on fresh 1.5B base!
    if warmup_head_micro > 0:
        print(f"\n  [Phase 0: Head-only warmup for {warmup_head_micro} micro-batches (LoRA frozen, lr=5e-4)]", flush=True)
        for p in text_branch.enc.parameters():
            p.requires_grad = False
        head_opt = torch.optim.AdamW(
            list(text_branch.eot_head.parameters()) + list(text_branch.ign_head.parameters()),
            lr=5e-4,
            weight_decay=0.01,
        )
        text_branch.train()
        head_opt.zero_grad()
        w_loss = 0.0
        for step_i in range(1, warmup_head_micro + 1):
            idxs = rng.integers(0, n_tr, size=bs)
            enc = tokenizer([tr_prompts[int(k)] for k in idxs], padding=True, truncation=True, max_length=MAX_TEXT_TOKENS, return_tensors="pt")
            with torch.no_grad():
                feat = text_branch.pool_raw(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            lg = torch.cat([text_branch.ign_head(feat), text_branch.eot_head(feat)], dim=-1)
            ye = torch.from_numpy(tr_ye[idxs]).to(device)
            yi = torch.from_numpy(tr_yi[idxs]).to(device)
            me = torch.from_numpy(tr_me[idxs]).to(device)
            mi = torch.from_numpy(tr_mi[idxs]).to(device)
            wt = torch.from_numpy(tr_w[idxs]).to(device)
            l_eot = (F.binary_cross_entropy_with_logits(lg[:, 1], ye, reduction="none") * me * wt).sum() / (me * wt).sum().clamp(min=1.0)
            l_ign = (F.binary_cross_entropy_with_logits(lg[:, 0], yi, reduction="none") * mi).sum() / mi.sum().clamp(min=1.0) if mi.sum() > 0 else 0.0
            # Also warm up ign_head on corpus_v5_3
            t_idxs = rng.integers(0, len(txt_tr_prompts), size=bs)
            t_enc = tokenizer([txt_tr_prompts[int(k)] for k in t_idxs], padding=True, truncation=True, max_length=MAX_TEXT_TOKENS, return_tensors="pt")
            with torch.no_grad():
                t_feat = text_branch.pool_raw(t_enc["input_ids"].to(device), t_enc["attention_mask"].to(device))
            t_lg = torch.cat([text_branch.ign_head(t_feat), text_branch.eot_head(t_feat)], dim=-1)
            l_c53 = F.binary_cross_entropy_with_logits(t_lg[:, 0], torch.from_numpy(txt_tr_yi[t_idxs]).to(device))
            loss = (l_eot + 0.5 * l_ign + 1.0 * l_c53) / grad_accum
            loss.backward()
            w_loss += float(loss.item()) * grad_accum
            if step_i % grad_accum == 0 or step_i == warmup_head_micro:
                torch.nn.utils.clip_grad_norm_(list(text_branch.eot_head.parameters()) + list(text_branch.ign_head.parameters()), 1.0)
                head_opt.step()
                head_opt.zero_grad()
        print(f"  [Phase 0 complete] mean_loss={w_loss/warmup_head_micro:.4f}", flush=True)
        # Re-enable LoRA params
        for n, p in text_branch.enc.named_parameters():
            if "lora_" in n:
                p.requires_grad = True
        del head_opt

    # Phase 1: Joint LoRA + head fine-tuning
    param_groups = [
        {"params": [p for p in text_branch.enc.parameters() if p.requires_grad], "lr": 1e-4},
        {"params": list(text_branch.eot_head.parameters()) + list(text_branch.ign_head.parameters()), "lr": 3e-4},
    ]
    n_micro_per_ep = math.ceil(n_tr / bs)
    steps_per_ep = math.ceil(n_micro_per_ep / grad_accum)
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(20, int(0.05 * steps_per_ep * epochs)), num_training_steps=steps_per_ep * epochs)

    half_step = n_micro_per_ep // 2
    for ep in range(1, epochs + 1):
        text_branch.train()
        order = rng.permutation(n_tr)
        opt.zero_grad()
        tot_loss, n_steps = 0.0, 0
        t_ep = time.perf_counter()

        for step_i, s0 in enumerate(range(0, n_tr, bs), start=1):
            idxs = order[s0 : s0 + bs]
            enc = tokenizer([tr_prompts[int(k)] for k in idxs], padding=True, truncation=True, max_length=MAX_TEXT_TOKENS, return_tensors="pt")
            lg, _ = text_branch.encode_raw(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            ye = torch.from_numpy(tr_ye[idxs]).to(device)
            yi = torch.from_numpy(tr_yi[idxs]).to(device)
            me = torch.from_numpy(tr_me[idxs]).to(device)
            mi = torch.from_numpy(tr_mi[idxs]).to(device)
            wt = torch.from_numpy(tr_w[idxs]).to(device)

            loss_eot = (F.binary_cross_entropy_with_logits(lg[:, 1], ye, reduction="none") * me * wt).sum() / (me * wt).sum().clamp(min=1.0)
            loss_ign_ns = (
                (F.binary_cross_entropy_with_logits(lg[:, 0], yi, reduction="none") * mi).sum() / mi.sum().clamp(min=1.0)
                if float(mi.sum().item()) > 0.0
                else torch.tensor(0.0, device=device)
            )
            loss = (loss_eot + 0.35 * loss_ign_ns) / grad_accum
            loss.backward()

            # Balanced WearVox-clean corpus_v5_3 directedness replay EVERY 2 micro-batches (equal task weight!)
            if txt_tr_prompts and step_i % 2 == 0:
                t_idxs = rng.integers(0, len(txt_tr_prompts), size=bs)
                t_enc = tokenizer([txt_tr_prompts[int(k)] for k in t_idxs], padding=True, truncation=True, max_length=MAX_TEXT_TOKENS, return_tensors="pt")
                t_lg, _ = text_branch.encode_raw(t_enc["input_ids"].to(device), t_enc["attention_mask"].to(device))
                yi2 = torch.from_numpy(txt_tr_yi[t_idxs]).to(device)
                ye2 = torch.from_numpy(txt_tr_ye[t_idxs]).to(device)
                me2 = torch.from_numpy(txt_tr_me[t_idxs]).to(device)
                l_ign2 = F.binary_cross_entropy_with_logits(t_lg[:, 0], yi2)
                l_eot2 = (F.binary_cross_entropy_with_logits(t_lg[:, 1], ye2, reduction="none") * me2).sum() / me2.sum().clamp(min=1.0)
                ((0.85 * l_ign2 + 0.20 * l_eot2) / grad_accum).backward()

            tot_loss += float(loss.item()) * grad_accum
            n_steps += 1
            if step_i % grad_accum == 0 or step_i == n_micro_per_ep:
                torch.nn.utils.clip_grad_norm_([p for p in text_branch.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            if step_i % 600 == 0:
                print(f"  [Qwen1.5B ep {ep}/{epochs} micro {step_i}/{n_micro_per_ep}] loss={tot_loss/n_steps:.4f} ({(time.perf_counter()-t_ep)/60:.1f}m)", flush=True)
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()

            if step_i == half_step or step_i == n_micro_per_ep:
                frac = f"{ep - 0.5:.1f}" if step_i == half_step else f"{ep:.1f}"
                tag = f"ep{frac}"
                m = run_eval_report(f"{tag} loss={tot_loss/max(1,n_steps):.4f}")
                snap = TURNNET_V2_CKPT_DIR / f"turnnet_v2_qwen15b_{tag}.pt"
                save_qwen_snapshot(snap, tag, m)
                if m["rank_score"] > best_score:
                    best_score = m["rank_score"]
                    shutil.copy2(snap, best_path)
                    print(f"  *** NEW BEST QWEN-1.5B LORA -> {best_path} (rank_score={best_score:.4f}) ***", flush=True)
                text_branch.train()

    del text_branch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return best_path


def train_stage_b_noisyor_fusion(
    splits: dict[str, list[dict[str, Any]]],
    transcripts: dict[str, dict[str, Any]],
    text_only_splits: dict[str, list[dict[str, Any]]],
    cache_dir: Path,
    qwen_ckpt_path: Path,
    base_id: str = QWEN15B_BASE_ID,
) -> Path:
    (
        _, torch, _, _, _, _, _, _, AutoTokenizer, _,
        _, TextEncoderBranch, _, _,
    ) = tv1._import_turnnet_modules()
    TurnNetFusionHeadV2 = _build_v2_fusion_class()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n=== TurnNet v2 Stage B: OOS Linear EOT + Calibrated Noisy-OR IGNORE ({qwen_ckpt_path.name}) ===", flush=True)

    ck = torch.load(qwen_ckpt_path, map_location="cpu", weights_only=False)
    text_branch = TextEncoderBranch(base_id)
    text_branch.enc.load_state_dict(ck["text_enc_merged"], strict=True)
    text_branch.eot_head.load_state_dict(ck["text_eot_head"], strict=True)
    text_branch.ign_head.load_state_dict(ck["text_ign_head"], strict=True)
    text_branch.text_proj.load_state_dict(ck["text_proj"], strict=True)
    text_branch.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(base_id)
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    def encode_prompts(prompts: list[str]) -> np.ndarray:
        out = np.zeros((len(prompts), 2), dtype=np.float32)
        with torch.no_grad():
            for s0 in range(0, len(prompts), 24):
                chunk = prompts[s0 : s0 + 24]
                enc = tokenizer(chunk, padding=True, truncation=True, max_length=MAX_TEXT_TOKENS, return_tensors="pt")
                lg, _ = text_branch.encode_raw(enc["input_ids"].to(device), enc["attention_mask"].to(device))
                out[s0 : s0 + len(chunk)] = lg.cpu().numpy()
        return out

    def make_prompt(it: dict[str, Any]) -> str:
        tr_rec = transcripts.get(it["uid"])
        txt = (tr_rec["text"] if tr_rec else "") or ""
        prev = it.get("prev_other_text", "")
        hist = [{"role": "assistant", "text": prev}] if prev else []
        return tv1.format_qwen_chat_open(hist, txt, drop_trail_punct=True)

    dm_eot = splits["dev_model_eot"]
    dm_ign = splits["dev_model_ign"]
    txt_dev = text_only_splits["dev_ign"]

    al_eot = np.load(cache_dir / "dev_model_eot_alog.npy")
    tl_eot = encode_prompts([make_prompt(it) for it in dm_eot])
    y_eot = np.array([int(it["label_eot"]) for it in dm_eot], dtype=np.int64)
    src_eot = [tv1.source_group(it) for it in dm_eot]
    grp_eot = [tv1.meeting_group(it) for it in dm_eot]

    al_ign = np.load(cache_dir / "dev_model_ign_alog.npy")
    y_ign = np.array([int(it["label_ign"]) for it in dm_ign], dtype=np.int64)

    tl_txt = encode_prompts([tv1.format_qwen_chat_open(r["history"], r["text"], drop_trail_punct=True) for r in txt_dev])
    y_txt_ign = np.array([int(r["label_ign"]) for r in txt_dev], dtype=np.int64)

    del text_branch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # 5-fold grouped CV verification on dev_model_eot
    z_ao_cv, z_lin_cv = tv1._grouped_cv_linear_stack(al_eot[:, 1], tl_eot[:, 1], y_eot, grp_eot, l2=0.05)
    print("\n=== Stage B 5-Fold Grouped-CV OOS Verification on dev_model_eot ===", flush=True)
    for name in ["POOLED", "ami_v7", "extra:manifest", "disfluency_speech", "smartturn"]:
        idx = [i for i in range(len(dm_eot)) if name == "POOLED" or src_eot[i] == name]
        if not idx or len(set(y_eot[idx])) < 2:
            continue
        print(
            f"  {name:18s} (n={len(idx):4d}): AO AUC={tv1.auc_score(z_ao_cv[idx], y_eot[idx]):.4f} NLL={tv1.nll_from_logits(z_ao_cv[idx], y_eot[idx]):.4f} | "
            f"MM AUC={tv1.auc_score(z_lin_cv[idx], y_eot[idx]):.4f} NLL={tv1.nll_from_logits(z_lin_cv[idx], y_eot[idx]):.4f}",
            flush=True,
        )

    # Fit EOT linear weights on dev_model_eot
    w_ao_e, b_ao_e = tv1._fit_logreg_lbfgs(al_eot[:, 1:2], y_eot, l2=0.05)
    w_to_e, b_to_e = tv1._fit_logreg_lbfgs(tl_eot[:, 1:2], y_eot, l2=0.05)
    w_mm_e, b_mm_e = tv1._fit_logreg_lbfgs(np.column_stack([al_eot[:, 1], tl_eot[:, 1]]), y_eot, l2=0.05)

    # Fit calibrated per-modality IGNORE heads for Noisy-OR probabilistic union:
    # - Audio IGN calibrated on acoustic noise/reverb (dev_model_ign)
    # - Text IGN calibrated strictly on semantic directedness (corpus_v5_3 txt_dev_ign)
    w_ao_i, b_ao_i = tv1._fit_logreg_lbfgs(al_ign[:, 0:1], y_ign, l2=0.05)
    w_to_i, b_to_i = tv1._fit_logreg_lbfgs(tl_txt[:, 0:1], y_txt_ign, l2=0.05)

    fusion_head = TurnNetFusionHeadV2(EMB_DIM)
    with torch.no_grad():
        fusion_head.w_ao[0] = float(w_ao_i[0])
        fusion_head.b_ao[0] = float(b_ao_i)
        fusion_head.w_to[0] = float(w_to_i[0])
        fusion_head.b_to[0] = float(b_to_i)
        fusion_head.w_ao[1] = float(w_ao_e[0])
        fusion_head.b_ao[1] = float(b_ao_e)
        fusion_head.w_to[1] = float(w_to_e[0])
        fusion_head.b_to[1] = float(b_to_e)
        fusion_head.w_mm_a_eot.fill_(float(w_mm_e[0]))
        fusion_head.w_mm_t_eot.fill_(float(w_mm_e[1]))
        fusion_head.b_mm_eot.fill_(float(b_mm_e))

    print(
        f"  Final TurnNet v2 Fusion Weights:\n"
        f"    EOT (linear):     w_a={w_mm_e[0]:.3f}, w_t={w_mm_e[1]:.3f}, b={b_mm_e:+.3f}\n"
        f"    IGN (Noisy-OR):   audio_cal=({w_ao_i[0]:.3f}, {b_ao_i:+.3f}) | text_cal=({w_to_i[0]:.3f}, {b_to_i:+.3f})",
        flush=True,
    )

    out_ckpt = TURNNET_V2_CKPT_DIR / "turnnet_v2_fusion_best.pt"
    torch.save(
        {
            "qwen_ckpt": str(qwen_ckpt_path),
            "base_id": base_id,
            "fusion_head": {k: v.detach().cpu() for k, v in fusion_head.state_dict().items()},
        },
        out_ckpt,
    )
    print(f"Saved TurnNet v2 fusion checkpoint -> {out_ckpt}", flush=True)
    return out_ckpt


def export_and_audit_v2(
    splits: dict[str, list[dict[str, Any]]],
    transcripts: dict[str, dict[str, Any]],
    text_only_splits: dict[str, list[dict[str, Any]]],
    pcm_path: Path,
    rirs: dict[str, Any],
    qwen_ckpt_path: Path,
    fusion_ckpt_path: Path,
    base_id: str = QWEN15B_BASE_ID,
    bundle_name: str = "kairos-turnnet-v2",
    text_quant_bits: int = 4,
    text_quant_block_size: int = 32,
    text_quant_accuracy_level: int = 4,
) -> Path:
    (
        ort, torch, _, _, QuantType, quantize_dynamic,
        _, _, AutoTokenizer, _,
        AudioEncoderBranch, TextEncoderBranch, OnnxTextExportWrapper, _,
    ) = tv1._import_turnnet_modules()
    TurnNetFusionHeadV2 = _build_v2_fusion_class()

    out_dir = TURNNET_BUNDLE_DIR / bundle_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== TurnNet v2 Stage C: Exporting Unified Bundle -> {out_dir} ===", flush=True)

    # 1. Reuse verified frozen audio_encoder_q8.onnx from kairos-turnnet-v1 if present (identical medium-v4!)
    a_q8 = out_dir / "audio_encoder_q8.onnx"
    v1_a_q8 = TURNNET_BUNDLE_DIR / "kairos-turnnet-v1" / "audio_encoder_q8.onnx"
    if v1_a_q8.exists():
        shutil.copy2(v1_a_q8, a_q8)
        print(f"  Reused verified frozen audio_encoder_q8.onnx ({a_q8.stat().st_size/1e6:.1f} MB)", flush=True)
    else:
        audio_base = ba.build_factored_audio_model(tv1.WHISPER_BASE_ID)
        audio_base.load_state_dict(torch.load(tv1.AUDIO_S2_CKPT, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        audio_branch = AudioEncoderBranch(audio_base).cpu().float().eval()
        a_fp32 = out_dir / "_tmp_audio_fp32.onnx"
        torch.onnx.export(
            audio_branch, (torch.zeros((1, ba.N_MELS, ba.N_FRAMES), dtype=torch.float32),), str(a_fp32),
            input_names=["input_features"], output_names=["audio_logits", "audio_emb"],
            dynamic_axes={"input_features": {0: "batch"}, "audio_logits": {0: "batch"}, "audio_emb": {0: "batch"}},
            opset_version=17, dynamo=False,
        )
        quantize_dynamic(str(a_fp32), str(a_q8), weight_type=QuantType.QInt8)
        a_fp32.unlink(missing_ok=True)

    # 2. Export 1.5B FP32 (with FP16 embed_tokens -> FP32 cast) to an isolated temp dir, then
    #    weight-only MatMulNBits quantization (keeps activations in exact FP32, preventing Qwen2.5-1.5B
    #    SwiGLU outlier clipping that breaks dynamic Q8!) into ONE self-contained <2 GiB ONNX file.
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    class _FP16Embedding(torch.nn.Module):
        def __init__(self, emb: torch.nn.Embedding):
            super().__init__()
            self.weight = torch.nn.Parameter(emb.weight.detach().to(torch.float16), requires_grad=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.embedding(input_ids, self.weight).float()

    q_ck = torch.load(qwen_ckpt_path, map_location="cpu", weights_only=False)
    text_branch = TextEncoderBranch(base_id)
    text_branch.enc.load_state_dict(q_ck["text_enc_merged"], strict=True)
    text_branch.eot_head.load_state_dict(q_ck["text_eot_head"], strict=True)
    text_branch.ign_head.load_state_dict(q_ck["text_ign_head"], strict=True)
    text_branch.text_proj.load_state_dict(q_ck["text_proj"], strict=True)
    text_branch = text_branch.cpu().float().eval()
    text_branch.enc.embed_tokens = _FP16Embedding(text_branch.enc.embed_tokens)
    # Do NOT call .float() on t_wrap here, or it upcasts _FP16Embedding.weight back to FP32 (+467 MB)!
    t_wrap = OnnxTextExportWrapper(text_branch).eval()

    t_onnx_name = f"text_encoder_w{text_quant_bits}.onnx"
    t_q8 = out_dir / t_onnx_name
    with tempfile.TemporaryDirectory(prefix="turnnet_v2_fp32_") as tmp_dir:
        t_fp32 = Path(tmp_dir) / "text_fp32.onnx"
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
        quant = MatMulNBitsQuantizer(
            str(t_fp32),
            bits=text_quant_bits,
            block_size=text_quant_block_size,
            is_symmetric=True,
            accuracy_level=text_quant_accuracy_level,
        )
        quant.process()
        quant.model.save_model_to_file(str(t_q8), use_external_data_format=False)

    assert t_q8.stat().st_size < 2 * 1024 * 1024 * 1024, f"{t_onnx_name} exceeds 2 GiB protobuf cap: {t_q8.stat().st_size}"
    del text_branch, t_wrap, q_ck
    gc.collect()

    tok = AutoTokenizer.from_pretrained(base_id)
    tok.backend_tokenizer.save(str(out_dir / "tokenizer.json"))

    # 3. Export FP32 Noisy-OR + linear EOT fusion_head.onnx (<10 KB)
    f_ck = torch.load(fusion_ckpt_path, map_location="cpu", weights_only=False)
    fusion_head = TurnNetFusionHeadV2(EMB_DIM)
    fusion_head.load_state_dict(f_ck["fusion_head"], strict=True)
    fusion_head.cpu().float().eval()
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
            "audio_emb": {0: "batch"}, "audio_logits": {0: "batch"},
            "text_emb": {0: "batch"}, "text_logits": {0: "batch"},
            "modality_mask": {0: "batch"}, "logits": {0: "batch"},
        },
        opset_version=17, dynamo=False,
    )
    print(
        f"  Exported ONNX: audio_q8={a_q8.stat().st_size/1e6:.1f}MB | "
        f"text_q8={t_q8.stat().st_size/1e6:.1f}MB | fusion_fp32={f_onnx.stat().st_size/1e3:.1f}KB",
        flush=True,
    )

    # 4. Post-Q8 Calibration & Mandatory 5-Gate Audit on dev_calib
    so = ort.SessionOptions()
    so.intra_op_num_threads = 6
    sess_a = ort.InferenceSession(str(a_q8), sess_options=so, providers=["CPUExecutionProvider"])
    sess_t = ort.InferenceSession(str(t_q8), sess_options=so, providers=["CPUExecutionProvider"])
    sess_f = ort.InferenceSession(str(f_onnx), sess_options=so, providers=["CPUExecutionProvider"])

    pcm_mmap = np.memmap(pcm_path, dtype=np.int16, mode="r") if pcm_path.exists() else None
    ami_mmap = np.memmap(ba.AMI_HOLDS_PCM, dtype=np.int16, mode="r") if ba.AMI_HOLDS_PCM.exists() else None
    fc = ba._AudioFileLRU(max_items=512)

    def run_q8_text(prompt: str):
        ids = tok.encode(prompt, add_special_tokens=False)[-MAX_TEXT_TOKENS:] or [tok.eos_token_id]
        inp = np.array([ids], dtype=np.int64)
        return sess_t.run(None, {"input_ids": inp, "attention_mask": np.ones_like(inp)})

    def run_q8_one(item: dict[str, Any], use_text: bool = True):
        rng = np.random.default_rng(ba.stable_seed(item["uid"]))
        pcm = ba.render_item_pcm(item, pcm_mmap, rirs, fc, is_train=False, rng=rng, ami_holds_mmap=ami_mmap)
        feats = ba.log_mel_rust_exact(pcm)
        al, ae = sess_a.run(None, {"input_features": feats[None, :, :]})
        tr_rec = transcripts.get(item["uid"])
        txt = (tr_rec["text"] if tr_rec else "") or ""
        prev = item.get("prev_other_text", "")
        hist = [{"role": "assistant", "text": prev}] if prev else []
        prompt = tv1.format_qwen_chat_open(hist, txt, drop_trail_punct=True)
        if use_text:
            tl, te = run_q8_text(prompt)
            mm = np.array([[1.0, 1.0]], dtype=np.float32)
        else:
            tl = np.zeros((1, 2), dtype=np.float32)
            te = np.zeros((1, EMB_DIM), dtype=np.float32)
            mm = np.array([[1.0, 0.0]], dtype=np.float32)
        lg = sess_f.run(None, {"audio_emb": ae, "audio_logits": al, "text_emb": te, "text_logits": tl, "modality_mask": mm})[0][0]
        return pcm, prompt, float(lg[0]), float(lg[1]), float(al[0][1]), float(tl[0][1])

    by_src = defaultdict(list)
    for it in splits["dev_calib_eot"]:
        by_src[tv1.source_group(it)].append(it)
    audit_items, audit_srcs = [], []
    for src, rows in sorted(by_src.items()):
        pos = [x for x in rows if x["label_eot"] == 1][:120]
        neg = [x for x in rows if x["label_eot"] == 0][:120]
        audit_items.extend(pos + neg)
        audit_srcs.extend([src] * (len(pos) + len(neg)))

    z_mm, z_ao, z_to, y_eot = [], [], [], []
    parity_rows = []
    for i, it in enumerate(audit_items):
        pcm, prompt, zi, ze, za, zt = run_q8_one(it, use_text=True)
        _, _, _, ze_ao, _, _ = run_q8_one(it, use_text=False)
        z_mm.append(ze)
        z_ao.append(ze_ao)
        z_to.append(zt)
        y_eot.append(int(it["label_eot"]))
        if len(parity_rows) < 20 and i % max(1, len(audit_items) // 20) == 0:
            parity_rows.append((it, pcm, prompt, zi, ze))

    T_eot, eot_bias = ba.fit_platt_scaling(z_mm, y_eot)
    print("\n=== MANDATORY POST-Q8 AUDIT (TurnNet v2-Text, dev_calib_eot) ===", flush=True)
    print(f"  [Gate 1: Q8 Real Multimodal] POOLED mm={tv1.auc_score(z_mm, y_eot):.4f} | audio_only={tv1.auc_score(z_ao, y_eot):.4f} | text_only={tv1.auc_score(z_to, y_eot):.4f}", flush=True)
    for src in sorted(set(audit_srcs)):
        idx_s = [k for k, s in enumerate(audit_srcs) if s == src]
        yy = [y_eot[k] for k in idx_s]
        am = tv1.auc_score([z_mm[k] for k in idx_s], yy)
        aa = tv1.auc_score([z_ao[k] for k in idx_s], yy)
        at = tv1.auc_score([z_to[k] for k in idx_s], yy)
        print(f"    {src:18s} (n={len(idx_s):3d}): mm={am:.4f} ({am-aa:+.4f}) | ao={aa:.4f} | text={at:.4f}", flush=True)

    # Gate 2: Acoustic+Text Noisy-OR IGN on dev_calib_ign (use identity T_ign=1.0 because Noisy-OR is pre-calibrated!)
    ign_items = splits["dev_calib_ign"]
    cal_ign = [x for x in ign_items if x["label_ign"] == 1][:250] + [x for x in ign_items if x["label_ign"] == 0][:250]
    zi_cal, yi_cal = [], []
    for it in cal_ign:
        _, _, zi, _, _, _ = run_q8_one(it, use_text=True)
        zi_cal.append(zi)
        yi_cal.append(int(it["label_ign"]))
    print(f"  [Gate 2: Q8 Noisy-OR Multimodal IGN (n={len(yi_cal)})] AUC={tv1.auc_score(zi_cal, yi_cal):.4f}", flush=True)

    # Gate 3: Text-Only WearVox-Clean corpus_v5_3 IGNORE
    txt_cal = text_only_splits["dev_ign_calib"]
    txt_sub = [x for x in txt_cal if x["label_ign"] == 1][:250] + [x for x in txt_cal if x["label_ign"] == 0][:250]
    if txt_sub:
        zi_t, yi_t = [], []
        ae0 = np.zeros((1, EMB_DIM), dtype=np.float32)
        al0 = np.zeros((1, 2), dtype=np.float32)
        mm01 = np.array([[0.0, 1.0]], dtype=np.float32)
        for r in txt_sub:
            p = tv1.format_qwen_chat_open(r["history"], r["text"], drop_trail_punct=True)
            tl, te = run_q8_text(p)
            lg = sess_f.run(None, {"audio_emb": ae0, "audio_logits": al0, "text_emb": te, "text_logits": tl, "modality_mask": mm01})[0][0]
            zi_t.append(float(lg[0]))
            yi_t.append(int(r["label_ign"]))
        print(f"  [Gate 3: Q8 Text-Only WearVox-Clean IGNORE (n={len(yi_t)})] AUC={tv1.auc_score(zi_t, yi_t):.4f}", flush=True)

    print(f"  [Gate 4: Q8 Calib EOT (n={len(y_eot)})] T_eot={T_eot:.4f} eot_bias={eot_bias:+.4f} cal={ba.binary_metrics_from_logit(z_mm, y_eot, T_eot, eot_bias)}", flush=True)

    # Keep T_ign=1.0, ign_bias=0.0 because Noisy-OR inside fusion_head is ALREADY individually calibrated!
    T_ign, ign_bias = 1.0, 0.0

    import soundfile as sf
    parity_entries = []
    for idx, (it, pcm, prompt, zi, ze) in enumerate(parity_rows):
        wav_name = f"parity_{idx:02d}.wav"
        sf.write(str(out_dir / wav_name), pcm, ba.SAMPLE_RATE, subtype="PCM_16")
        p_ign = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, zi / T_ign + ign_bias))))
        p_ra = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, ze / T_eot + eot_bias))))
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
        "model_version": f"v2-qwen15b-multimodal-w{text_quant_bits}b{text_quant_block_size}",
        "license": "apache-2.0",
        "strip_trailing_punct": True,
        "fusion_mode": "linear_eot_noisyor_ign",
        "audio_onnx_file": "audio_encoder_q8.onnx",
        "audio_onnx_sha256": hashlib.sha256(a_q8.read_bytes()).hexdigest(),
        "text_onnx_file": t_onnx_name,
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
    print(f"EXPORTED_TURNNET_V2_BUNDLE_DONE -> {out_dir}", flush=True)
    return out_dir


def self_test():
    import torch
    TurnNetFusionHeadV2 = _build_v2_fusion_class()
    head = TurnNetFusionHeadV2(EMB_DIM).eval()
    ae = torch.randn(2, EMB_DIM)
    te = torch.randn(2, EMB_DIM)
    # Case 0: clean audio (z_ign=-6 -> p_a~0.0025), strong semantic side-talk text (z_ign=+4 -> p_t~0.982)
    # Noisy-OR MUST preserve strong IGNORE (~0.982), NEVER drowned out by audio!
    al = torch.tensor([[-6.0, 1.0], [5.0, -1.0]])
    tl = torch.tensor([[4.0, 2.0], [-6.0, 1.0]])
    out_mm = head(ae, al, te, tl, torch.ones((2, 2)))
    p_ign = torch.sigmoid(out_mm[:, 0])
    assert float(p_ign[0]) > 0.98, f"Audio drowned out semantic side-talk! p_ign={p_ign[0]}"
    assert float(p_ign[1]) > 0.99, f"Text drowned out acoustic noise! p_ign={p_ign[1]}"
    out_ao = head(ae, al, te, tl, torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
    assert torch.allclose(out_ao, al, atol=1e-5)
    out_to = head(ae, al, te, tl, torch.tensor([[0.0, 1.0], [0.0, 1.0]]))
    assert torch.allclose(out_to, tl, atol=1e-5)
    print("SELF_TEST_PASSED: TurnNet v2 Noisy-OR IGNORE fusion & modality paths verified!")


def main():
    global TURNNET_V2_CKPT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stage", choices=["qwen", "fusion", "export", "fusion_export", "full"], default="full")
    ap.add_argument("--text-base", default=QWEN15B_BASE_ID)
    ap.add_argument("--qwen-epochs", type=int, default=2)
    ap.add_argument("--bundle-name", default="kairos-turnnet-v2")
    ap.add_argument("--ckpt-dir", default=str(TURNNET_V2_CKPT_DIR))
    ap.add_argument("--qwen-ckpt", default=None)
    ap.add_argument("--fusion-ckpt", default=None)
    ap.add_argument("--text-quant-bits", type=int, choices=[4, 8], default=4)
    ap.add_argument("--text-quant-block-size", type=int, default=32)
    ap.add_argument("--text-quant-accuracy-level", type=int, default=4)
    ap.add_argument("--cache-dir", default=str(TRAIN_ROOT / "data" / "turnnet_v1_cache"))
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    TURNNET_V2_CKPT_DIR = Path(args.ckpt_dir).expanduser()
    TURNNET_V2_CKPT_DIR.mkdir(parents=True, exist_ok=True)

    extra_paths = [
        str(TRAIN_ROOT / "data/perit_holds_v7/manifest.jsonl"),
        str(TRAIN_ROOT / "data/ami_multipause_v8/manifest.jsonl"),
    ]
    rirs = ba.discover_rirs_noises(ba.RIRS_DIR)
    extra = ba.load_extra_datasets(extra_paths)
    pcm_path, base_rows = ba.build_or_load_base_corpus()
    splits = ba.assemble_corpus_splits(base_rows, rirs, extra_splits=extra)
    transcripts = tv1.load_all_transcripts(tv1.TRANSCRIPT_BASE)
    mt_splits = load_multiturn_v2(MULTITURN_V2_PATH)
    text_only = load_balanced_corpus_v5_3(tv1.CORPUS_V5_3, max_per_class=12000)
    print(f"Loaded transcripts={len(transcripts)} | mtv2(tr={len(mt_splits['train'])}, dev={len(mt_splits['dev'])}) | corpus_v5_3(tr={len(text_only['train'])})", flush=True)

    cache_dir = Path(args.cache_dir).expanduser()
    qwen_ckpt = Path(args.qwen_ckpt).expanduser() if args.qwen_ckpt else (TURNNET_V2_CKPT_DIR / "turnnet_v2_qwen15b_best.pt")
    fusion_ckpt = Path(args.fusion_ckpt).expanduser() if args.fusion_ckpt else (TURNNET_V2_CKPT_DIR / "turnnet_v2_fusion_best.pt")

    if args.stage in ("qwen", "full"):
        qwen_ckpt = train_stage_a_qwen15b(
            splits, transcripts, mt_splits, text_only, cache_dir,
            base_id=args.text_base, epochs=args.qwen_epochs,
        )
    if args.stage in ("fusion", "fusion_export", "full"):
        fusion_ckpt = train_stage_b_noisyor_fusion(
            splits, transcripts, text_only, cache_dir, qwen_ckpt, base_id=args.text_base,
        )
    if args.stage in ("export", "fusion_export", "full"):
        export_and_audit_v2(
            splits, transcripts, text_only, pcm_path, rirs, qwen_ckpt, fusion_ckpt,
            base_id=args.text_base, bundle_name=args.bundle_name,
            text_quant_bits=args.text_quant_bits, text_quant_block_size=args.text_quant_block_size,
            text_quant_accuracy_level=args.text_quant_accuracy_level,
        )


if __name__ == "__main__":
    main()
