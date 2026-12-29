#!/usr/bin/env python3
"""
Causal Whisper-large-v3-turbo transcript builder for Kairos TurnNet v1 (sharded & resumable).

Transcribes every unique spoken clip in the commercial-clean shortcut-free audio corpus
(`s2_train`, `dev_model_eot`, `dev_calib_eot`, `dev_model_ign`, `dev_calib_ign`, plus any
`--extra-dataset` manifests like Perit + multi-pause v8) using the EXACT same
`mlx-community/whisper-large-v3-turbo` model used by Kairos at runtime.

Causal guarantee:
- Every clip is materialized with `render_item_pcm(..., is_train=False, rng=stable_seed(uid))`
  so audio ends strictly at its pause onset (zero future speech leakage).
- Non-speech IGNORE items (`silence_hiss`, `ambient_noise`) emit `text=""` directly.
- Append-only resumable per-shard JSONL output so interrupted runs resume cleanly.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import build_audio_v3 as ba

KNOWN_ENGLISH_PREFIXES = (
    "disfluency_speech",
    "ami_",
    "perit",
    "extra:",
    "smartturn:liva_1",
    "smartturn:midcentury_1",
)


def is_known_english(source: str, kind: str) -> bool:
    s = (source or "").lower()
    k = (kind or "").lower()
    return any(s.startswith(p) or k.startswith(p) for p in KNOWN_ENGLISH_PREFIXES)


def load_done_uids(paths: list[Path]) -> set[str]:
    done: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["uid"])
                except Exception:
                    continue
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default=str(Path.home() / "kairos-train/data/turnnet_v1_transcripts.jsonl"),
        help="Base output JSONL path (shards append .shard{k}.jsonl when num-shards > 1)",
    )
    ap.add_argument(
        "--extra-dataset",
        action="append",
        default=[],
    )
    ap.add_argument("--model", default="mlx-community/whisper-large-v3-turbo")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    extra_paths = args.extra_dataset or [
        str(Path.home() / "kairos-train/data/perit_holds_v7/manifest.jsonl"),
    ]

    base_out = Path(args.out).expanduser()
    base_out.parent.mkdir(parents=True, exist_ok=True)
    if args.num_shards > 1:
        out_path = base_out.with_name(f"{base_out.stem}.shard{args.shard_id}.jsonl")
        done_check_paths = [base_out] + [
            base_out.with_name(f"{base_out.stem}.shard{k}.jsonl") for k in range(args.num_shards)
        ]
    else:
        out_path = base_out
        done_check_paths = [base_out]

    rirs = ba.discover_rirs_noises(ba.RIRS_DIR)
    extra = ba.load_extra_datasets(extra_paths) if extra_paths else {"train": [], "dev_model": [], "dev_calib": []}
    pcm_path, base_rows = ba.build_or_load_base_corpus()
    splits = ba.assemble_corpus_splits(base_rows, rirs, extra_splits=extra)

    seen: dict[str, dict] = {}
    for split_name in ("dev_model_eot", "dev_calib_eot", "dev_model_ign", "dev_calib_ign", "s2_train"):
        for item in splits[split_name]:
            uid = item["uid"]
            if uid not in seen:
                seen[uid] = item

    all_items = list(seen.values())
    shard_items = [it for idx, it in enumerate(all_items) if idx % args.num_shards == args.shard_id]
    done_uids = load_done_uids(done_check_paths)
    todo = [item for item in shard_items if item["uid"] not in done_uids]
    if args.limit > 0:
        todo = todo[: args.limit]

    print(
        f"TurnNet v1 causal transcription [shard {args.shard_id}/{args.num_shards}]: "
        f"unique={len(seen)} | shard={len(shard_items)} | already_done={len(done_uids)} | todo={len(todo)} -> {out_path}",
        flush=True,
    )
    if not todo:
        print(f"SHARD_{args.shard_id}_COMPLETE", flush=True)
        return

    import mlx_whisper

    _ = mlx_whisper.transcribe(
        np.zeros(1600, dtype=np.float32),
        path_or_hf_repo=args.model,
        language="en",
        temperature=0.0,
        condition_on_previous_text=False,
        verbose=None,
    )

    pcm_mmap = np.memmap(pcm_path, dtype=np.int16, mode="r") if pcm_path.exists() else None
    ami_mmap = np.memmap(ba.AMI_HOLDS_PCM, dtype=np.int16, mode="r") if ba.AMI_HOLDS_PCM.exists() else None
    fc = ba._AudioFileLRU(max_items=512)

    t0 = time.perf_counter()
    written = 0
    with out_path.open("a", encoding="utf-8") as out_f:
        for item in todo:
            uid = item["uid"]
            kind = item["kind"]
            src = item.get("source", kind)
            if kind in ("silence_hiss", "ambient_noise"):
                rec = {
                    "uid": uid,
                    "kind": kind,
                    "source": src,
                    "text": "",
                    "no_speech_prob": 1.0,
                    "avg_logprob": -2.0,
                    "pcm_ms": 0,
                }
            else:
                rng = np.random.default_rng(ba.stable_seed(uid))
                pcm = ba.render_item_pcm(
                    item,
                    pcm_mmap,
                    rirs,
                    fc,
                    is_train=False,
                    rng=rng,
                    ami_holds_mmap=ami_mmap,
                )
                audio_f32 = pcm.astype(np.float32) / 32768.0
                lang = "en" if is_known_english(src, kind) else None
                res = mlx_whisper.transcribe(
                    audio_f32,
                    path_or_hf_repo=args.model,
                    language=lang,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    verbose=None,
                )
                text = (res.get("text") or "").strip()
                segs = res.get("segments") or []
                nsp = float(np.mean([s.get("no_speech_prob", 0.0) for s in segs])) if segs else 0.0
                alp = float(np.mean([s.get("avg_logprob", -0.3) for s in segs])) if segs else -0.3
                rec = {
                    "uid": uid,
                    "kind": kind,
                    "source": src,
                    "text": text,
                    "no_speech_prob": round(nsp, 5),
                    "avg_logprob": round(alp, 5),
                    "pcm_ms": int(len(pcm) * 1000 // ba.SAMPLE_RATE),
                }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
            if written % 50 == 0:
                out_f.flush()
            if written % 500 == 0 or written == len(todo):
                dt = time.perf_counter() - t0
                rate = written / max(dt, 1e-6)
                print(
                    f"  [shard {args.shard_id}: {written:5d}/{len(todo)}] rate={rate:.2f} clips/s | elapsed={dt/60:.1f}m | src={src}",
                    flush=True,
                )
    print(f"SHARD_{args.shard_id}_COMPLETE written={written}", flush=True)


if __name__ == "__main__":
    main()
