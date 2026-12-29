#!/usr/bin/env python3
"""
Calibrated, batched offline teacher filter for Kairos Stage B (v6) using
`mlx-community/Qwen2.5-14B-Instruct-4bit` (Apache-2.0) on Apple M2 Pro GPU.

Focuses strictly on the noisy heuristic IGNORE pool (`ignore_ami_third_party`, `ignore_hard_topic_ami`
~6,976 rows) to purge AMI meeting utterances that actually read like direct AI assistant requests
(using unambiguous YES/NO single-token logprobs, batch_size=8 left-padded for ~8x speedup).
Clean active sources (Taskmaster, MINDS-14, MultiWOZ, hesitation holds) are never falsely purged.
"""
import argparse, json, math, time
from pathlib import Path

DATA_DIR = Path.home() / "kairos-train" / "data"
CORPUS_V6 = DATA_DIR / "corpus_v6_3class.jsonl"
OUT_PATH = DATA_DIR / "teacher_scores_v6.jsonl"
MODEL_ID = "mlx-community/Qwen2.5-14B-Instruct-4bit"

TARGET_SOURCES = {
    "ignore_ami_third_party",
    "ignore_hard_topic_ami",
}

SYS_PROMPT = (
    "You audit training labels for an always-listening voice AI assistant. "
    "The user's microphone picked up the utterance below from a meeting. "
    "Could this utterance plausibly be a direct request or reply spoken TO the AI assistant "
    "(e.g., asking a question, answering the assistant's previous prompt, giving a command)? "
    "Reply ONLY YES if it sounds directed at the AI assistant, or NO if it is clearly "
    "side-talk / meeting chatter between other people."
)


def build_prompt(tok, history: list[dict], text: str) -> str:
    lines = []
    if history:
        lines.append("Previous context:")
        for h in history[-3:]:
            role = "Assistant" if h.get("role") == "assistant" else "User"
            lines.append(f"  {role}: {h.get('text', '').strip()}")
    else:
        lines.append("Previous context: (none)")
    lines.append(f"Utterance: {text.strip()}")
    lines.append("Directed at the AI assistant? Reply YES or NO:")
    msgs = [
        {"role": "system", "content": SYS_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-rows", type=int, default=8000)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        assert CORPUS_V6.exists(), f"Missing {CORPUS_V6}"
        print(f"teacher_score_v6.py (calibrated batched YES/NO) check OK ({CORPUS_V6})")
        return

    import mlx.core as mx
    from mlx_lm import load

    t0 = time.time()
    print(f"Loading local teacher {MODEL_ID} (Apache-2.0) on MLX GPU...", flush=True)
    model, tok = load(MODEL_ID)
    id_yes = tok.encode("YES", add_special_tokens=False)[-1]
    id_no = tok.encode("NO", add_special_tokens=False)[-1]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    print(f"Loaded in {time.time()-t0:.1f}s (YES={id_yes}, NO={id_no}, pad={pad_id})", flush=True)

    done_uids = set()
    if OUT_PATH.exists():
        with open(OUT_PATH) as f:
            for line in f:
                if line.strip():
                    done_uids.add(json.loads(line)["uid"])

    rows = []
    with open(CORPUS_V6) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split") != "train":
                continue
            if r.get("source") not in TARGET_SOURCES:
                continue
            if r["uid"] in done_uids:
                continue
            rows.append(r)

    if len(rows) > args.max_rows:
        rows = rows[: args.max_rows]

    # Sort by tokenized length so left-padded batches have near-zero wasted padding!
    encoded = [(r, tok.encode(build_prompt(tok, r.get("history", []), r["text"]))) for r in rows]
    encoded.sort(key=lambda x: len(x[1]))
    print(f"Scoring {len(encoded)} AMI IGNORE rows in batches of {args.batch_size}...", flush=True)

    bs = max(1, args.batch_size)
    purged = 0
    done = 0
    with open(OUT_PATH, "a", encoding="utf-8") as fout:
        for start in range(0, len(encoded), bs):
            batch = encoded[start : start + bs]
            max_len = max(len(ids) for _, ids in batch)
            # Left-pad so last token index -1 is always the generation prompt!
            arr = [[pad_id] * (max_len - len(ids)) + ids for _, ids in batch]
            x = mx.array(arr)
            logits = model(x)[:, -1, :]  # [B, V]
            yes_l = logits[:, id_yes].tolist()
            no_l = logits[:, id_no].tolist()
            for (r, _), ly, ln in zip(batch, yes_l, no_l):
                mxv = max(ly, ln)
                ey, en = math.exp(ly - mxv), math.exp(ln - mxv)
                p_ign = en / (ey + en)  # NO = genuine IGNORE, YES = collision (active)
                if p_ign < 0.20:
                    purged += 1
                fout.write(json.dumps({
                    "uid": r["uid"],
                    "source": r["source"],
                    "label_ign": 1,
                    "p_ign": round(p_ign, 5),
                }) + "\n")
                done += 1
            if done % 400 < bs or done == len(encoded):
                fout.flush()
                rate = done / max(time.time() - t0, 1e-6)
                print(
                    f"  [{done}/{len(encoded)}] {rate:.1f} rows/s | ami_collisions={purged} ({100*purged/done:.1f}%)",
                    flush=True,
                )
    print(f"TEACHER_SCORING_DONE: {done} rows in {time.time()-t0:.1f}s (ami_collisions={purged})", flush=True)


if __name__ == "__main__":
    main()
