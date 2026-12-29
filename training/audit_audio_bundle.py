"""Anti-shortcut & complete-clause HOLD audit suite for Kairos Audio ONNX Q8 bundles.

Implements the exact acceptance gates recommended by our multi-tier advisory panel:
  1. Blanked-speech shortcut audit: keeps ONLY trailing silence / channel on dev_calib_eot
     clips (speech samples replaced with matched low-level room floor) and verifies
     per-source AUC <= 0.55 (proving the model hears prosody/speech, not silence/channel).
  2. Per-source EOT AUC & accuracy across every commercial-clean source
     (SmartTurn, DisfluencySpeech, AMI v7, Perit) so no source hides behind pooled AUC.
  3. Complete-clause HOLD slice audit on eot100 checkpoints: measures HOLD false-commit
     rate on pauses whose transcript ends in terminal punctuation (., ?, !) at matched
     RESPOND recall (e.g., 98% / MIR=2%).
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_audio_v3 as ba


def auc(scores, labels) -> float:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    pos = sum(1 for _, l in pairs if l == 1)
    neg = len(pairs) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def blank_speech_keep_tail_silence(pcm: np.ndarray, tail_ms: int = 350) -> np.ndarray:
    """Replace everything before the final `tail_ms` with low-level Gaussian floor matching
    the tail's own RMS, isolating trailing-silence/channel shortcuts from speech content."""
    n = len(pcm)
    tail_n = min(n, int(tail_ms * ba.SAMPLE_RATE / 1000))
    out = pcm.copy()
    if n > tail_n:
        tail = pcm[-tail_n:].astype(np.float32)
        rms = float(np.sqrt(np.mean(tail * tail) + 1e-6))
        rng = np.random.default_rng(12345 + n)
        noise = rng.normal(0.0, max(1.0, min(rms, 60.0)), size=n - tail_n)
        out[: n - tail_n] = np.clip(noise, -32768, 32767).astype(np.int16)
    return out


def score_bundle(bundle_dir: Path, items: list[dict], pcm_mmap, ami_mmap, rirs, blank_speech: bool = False, threads: int = 4):
    manifest = json.load(open(bundle_dir / "audio_manifest.json"))
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    model_file = manifest.get("onnx_file") or manifest.get("model_file") or "model_q8.onnx"
    sess = ort.InferenceSession(str(bundle_dir / model_file), sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    T = float(manifest.get("temperature", 1.0))
    b = float(manifest.get("eot_bias", 0.0))
    resp_idx = int(manifest.get("respond_index", 1))

    cache = ba._AudioFileLRU(max_items=256)
    scores, labels, sources = [], [], []
    for item in items:
        rng = np.random.default_rng(ba.stable_seed(item["uid"]))
        pcm = ba.render_item_pcm(
            item, pcm_mmap, rirs, cache, is_train=False, rng=rng, ami_holds_mmap=ami_mmap
        )
        if blank_speech:
            pcm = blank_speech_keep_tail_silence(pcm, tail_ms=350)
        mel = ba.log_mel_rust_exact(pcm)[None, :, :]
        logits = sess.run(None, {in_name: mel})[0][0]
        z_eot = float(logits[resp_idx]) / T + b
        scores.append(z_eot)
        labels.append(int(item["label_eot"]))
        src = item.get("source", "unknown")
        if src.startswith("smartturn:"):
            src = "smartturn"
        elif src.startswith("extra:") or "perit" in item.get("uid", ""):
            src = "perit"
        elif "ami" in src or "ami" in item.get("kind", ""):
            src = "ami_v7"
        sources.append(src)
    return scores, labels, sources


def audit_eot100_complete_clause(ckpt_jsonl: Path, member_idx: int = 2):
    rows = [json.loads(l) for l in open(ckpt_jsonl)]
    rows = [r for r in rows if r.get("expected_action") in ("RESPOND", "WAIT") and len(r.get("member_predictions", [])) > member_idx]
    resp_z, hold_all_z, hold_punct_z, hold_nopunct_z = [], [], [], []
    for r in rows:
        d = r["member_predictions"][member_idx]["distribution"]["TurnAction"]
        z = math.log(max(float(d["respond"]), 1e-6) / max(float(d["wait"]), 1e-6))
        txt = (r.get("transcript_text") or "").strip()
        if r["expected_action"] == "RESPOND":
            resp_z.append(z)
        else:
            hold_all_z.append(z)
            if txt.endswith((".", "?", "!")):
                hold_punct_z.append(z)
            else:
                hold_nopunct_z.append(z)

    # Threshold achieving 95% and 90% RESPOND recall (matched-recall operating points)
    resp_sorted = sorted(resp_z)
    print(f"\n=== Complete-Clause HOLD Slice Audit ({ckpt_jsonl.name}, member[{member_idx}]) ===")
    print(f"  Overall EOT AUC     : {auc(resp_z + hold_all_z, [1]*len(resp_z) + [0]*len(hold_all_z)):.4f} (R={len(resp_z)}, H={len(hold_all_z)})")
    print(f"  Punct-end HOLD AUC  : {auc(resp_z + hold_punct_z, [1]*len(resp_z) + [0]*len(hold_punct_z)):.4f} (H_punct={len(hold_punct_z)})")
    print(f"  No-punct HOLD AUC   : {auc(resp_z + hold_nopunct_z, [1]*len(resp_z) + [0]*len(hold_nopunct_z)):.4f} (H_nopunct={len(hold_nopunct_z)})")
    for recall in (0.95, 0.90, 0.85):
        idx = max(0, int(math.floor((1.0 - recall) * len(resp_sorted))))
        thr = resp_sorted[idx]
        pir_all = sum(1 for z in hold_all_z if z >= thr) / max(1, len(hold_all_z))
        pir_punct = sum(1 for z in hold_punct_z if z >= thr) / max(1, len(hold_punct_z))
        print(f"  @ {int(recall*100)}% RESPOND recall (thr={thr:+.2f}): HOLD FPR all={pir_all*100:5.1f}% | punct-end={pir_punct*100:5.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--extra-dataset", action="append", default=[])
    ap.add_argument("--max-per-source", type=int, default=200)
    ap.add_argument("--ckpt-eot100", default=None)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    bundle_dir = Path(args.bundle).expanduser().resolve()
    print(f"=== AUDITING BUNDLE: {bundle_dir.name} ===", flush=True)

    rirs = ba.discover_rirs_noises(ba.RIRS_DIR)
    extra = ba.load_extra_datasets(args.extra_dataset) if args.extra_dataset else {"train": [], "dev_model": [], "dev_calib": []}
    pcm_path, base_rows = ba.build_or_load_base_corpus()
    splits = ba.assemble_corpus_splits(base_rows, rirs, extra_splits=extra)

    # Subsample up to max_per_source balanced per source from dev_calib_eot
    by_src = defaultdict(list)
    for r in splits["dev_calib_eot"]:
        src = r.get("source", "unknown")
        if src.startswith("smartturn:"):
            src = "smartturn"
        elif src.startswith("extra:") or "perit" in r.get("uid", ""):
            src = "perit"
        elif "ami" in src or "ami" in r.get("kind", ""):
            src = "ami_v7"
        by_src[src].append(r)

    eval_items = []
    for src, rows in sorted(by_src.items()):
        pos = [x for x in rows if x["label_eot"] == 1][: args.max_per_source // 2]
        neg = [x for x in rows if x["label_eot"] == 0][: args.max_per_source // 2]
        eval_items.extend(pos + neg)

    pcm_mmap = np.memmap(pcm_path, dtype=np.int16, mode="r")
    ami_mmap = np.memmap(ba.AMI_HOLDS_PCM, dtype=np.int16, mode="r") if ba.AMI_HOLDS_PCM.exists() else None

    for mode, blank in [("REAL AUDIO (per-source EOT AUC)", False), ("BLANKED SPEECH (shortcut test, MUST be <= 0.55)", True)]:
        scores, labels, sources = score_bundle(bundle_dir, eval_items, pcm_mmap, ami_mmap, rirs, blank_speech=blank, threads=args.threads)
        print(f"\n=== {mode} ===")
        print(f"  POOLED (n={len(scores):4d}): AUC={auc(scores, labels):.4f}")
        for src in sorted(set(sources)):
            s_sc = [sc for sc, sr in zip(scores, sources) if sr == src]
            s_lb = [lb for lb, sr in zip(labels, sources) if sr == src]
            a = auc(s_sc, s_lb)
            flag = ""
            if blank and not math.isnan(a):
                flag = " [PASS]" if a <= 0.55 else " [SHORTCUT_WARN]"
            print(f"  {src:18s} (n={len(s_sc):3d}): AUC={a:.4f}{flag}")

    if args.ckpt_eot100:
        audit_eot100_complete_clause(Path(args.ckpt_eot100).expanduser())


if __name__ == "__main__":
    main()
