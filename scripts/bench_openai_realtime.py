"""Stream Kairos EOT fixtures in real time to OpenAI Realtime API (wss://api.openai.com/v1/realtime)
with exact Kairos checkpoint grading, 16kHz->24kHz polyphase resampling, semantic_vad/server_vad,
create_response=False (zero output tokens), and per-clip JSONL resume support.

Reads OPENAI_API_KEY from environment (or stdin first line when --key-from-stdin is set) so the
key never appears in process argv or log files.
"""
import argparse
import asyncio
import base64
import json
import os
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import websockets


def find_cases(root: Path) -> list[dict]:
    found = []
    for dirpath, _, filenames in os.walk(root, followlinks=True):
        if "case.json" in filenames:
            found.append(Path(dirpath) / "case.json")
    found.sort()
    cases = []
    for p in found:
        raw = json.load(open(p))
        cases.append({
            "id": raw["id"],
            "category": raw.get("category", "unknown"),
            "dir": str(p.parent),
            "audio_file": raw["audio_file"],
            "duration_ms": int(raw["duration_ms"]),
            "checkpoints": raw["checkpoints"],
        })
    return cases


def grade_case(c: dict, commits: list[int]) -> dict:
    previous = None
    outcomes = []
    for p in c["checkpoints"]:
        win = p.get("acceptable_window_ms") or [p["pause_start_ms"], p["pause_end_ms"]]
        a, b = int(win[0]), int(win[1])
        hits = []
        early = []
        for t in commits:
            if (a <= t <= b) or (p["expected_action"] == "IGNORE" and len(c["checkpoints"]) == 1):
                hits.append(t)
            elif (
                p["expected_action"] == "RESPOND"
                and t < a
                and (previous is None or t > previous)
                and not any(
                    other["expected_action"] != "RESPOND"
                    and other["pause_start_ms"] <= t <= other["pause_end_ms"]
                    for other in c["checkpoints"]
                )
            ):
                early.append(t)
        if p["expected_action"] == "RESPOND":
            previous = b
        expected = p["expected_action"]
        actual = "RESPOND" if (hits or early) else ("IGNORE" if expected == "IGNORE" else "WAIT")
        dead_air_ms = (min(hits) - p["pause_start_ms"]) if (expected == "RESPOND" and hits) else None
        outcomes.append({
            "checkpoint": p["id"],
            "expected": expected,
            "actual": actual,
            "passed": (expected == actual and len(early) == 0),
            "dead_air_ms": dead_air_ms,
        })
    return {"passed": all(o["passed"] for o in outcomes), "outcomes": outcomes}


def read_pcm16_as_24k(wav_path: str) -> bytes:
    buf = Path(wav_path).read_bytes()
    off = 12
    pcm16 = buf[44:]
    while off + 8 <= len(buf):
        cid = buf[off : off + 4].decode("ascii", errors="ignore")
        size = struct.unpack_from("<I", buf, off + 4)[0]
        if cid == "data":
            pcm16 = buf[off + 8 : off + 8 + size]
            break
        off += 8 + size + (size % 2)
    arr16 = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32)
    arr24 = np.clip(np.round(resample_poly(arr16, 3, 2)), -32768, 32767).astype(np.int16)
    return arr24.tobytes()


def list_realtime_models(api_key: str) -> list[str]:
    req = urllib.request.Request(
        "https://api.openai.com/v1/models",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read())["data"]
    return sorted(m["id"] for m in data if "realtime" in m["id"])


async def run_one(
    c: dict,
    api_key: str,
    model: str,
    vad_type: str,
    eagerness: str,
    attempt: int = 1,
) -> dict:
    pcm24 = read_pcm16_as_24k(os.path.join(c["dir"], c["audio_file"]))
    commits: list[int] = []
    speech_stopped: list[int] = []
    audio_end_ms_list: list[int] = []
    error = None
    timeout_s = max(25.0, c["duration_ms"] / 1000.0 + 15.0)
    url = f"wss://api.openai.com/v1/realtime?model={model}"

    try:
        async with asyncio.timeout(timeout_s):
            async with websockets.connect(
                url,
                additional_headers={"Authorization": f"Bearer {api_key}"},
                max_size=16 * 1024 * 1024,
            ) as ws:
                first = json.loads(await asyncio.wait_for(ws.recv(), timeout=10.0))
                is_ga = first.get("session", {}).get("type") == "realtime" or "audio" in first.get("session", {})
                td: dict = {
                    "type": vad_type,
                    "create_response": False,
                    "interrupt_response": False,
                }
                if vad_type == "semantic_vad":
                    td["eagerness"] = eagerness
                if is_ga:
                    upd = {
                        "type": "session.update",
                        "session": {
                            "type": "realtime",
                            "audio": {
                                "input": {
                                    "format": {"type": "audio/pcm", "rate": 24000},
                                    "turn_detection": td,
                                }
                            },
                        },
                    }
                else:
                    upd = {
                        "type": "session.update",
                        "session": {
                            "input_audio_format": "pcm16",
                            "turn_detection": td,
                        },
                    }
                await ws.send(json.dumps(upd))

                stream_start = 0.0
                session_ready = asyncio.Event()

                async def reader():
                    nonlocal error
                    async for raw_msg in ws:
                        m = json.loads(raw_msg)
                        t = m.get("type")
                        now_ms = int((time.monotonic() - stream_start) * 1000) if stream_start else 0
                        if t == "error":
                            error = f"ws_error: {json.dumps(m.get('error'))}"
                            session_ready.set()
                            return
                        if t == "input_audio_buffer.speech_stopped":
                            speech_stopped.append(now_ms)
                            if m.get("audio_end_ms") is not None:
                                audio_end_ms_list.append(int(m["audio_end_ms"]))
                        elif t == "input_audio_buffer.committed":
                            commits.append(now_ms)
                        elif t == "response.created":
                            try:
                                await ws.send(json.dumps({"type": "response.cancel"}))
                            except Exception:
                                pass
                        elif t == "session.updated":
                            session_ready.set()

                read_task = asyncio.create_task(reader())
                await asyncio.wait_for(session_ready.wait(), timeout=10.0)
                if error:
                    read_task.cancel()
                else:
                    stream_start = time.monotonic()
                    chunk_bytes = 4800  # 100ms @ 24kHz PCM16
                    for off in range(0, len(pcm24), chunk_bytes):
                        if read_task.done():
                            break
                        chunk = pcm24[off : min(len(pcm24), off + chunk_bytes)]
                        await ws.send(json.dumps({
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(chunk).decode("ascii"),
                        }))
                        target_elapsed = ((off + chunk_bytes) / chunk_bytes) * 0.100
                        wait_s = target_elapsed - (time.monotonic() - stream_start)
                        if wait_s > 0.002:
                            await asyncio.sleep(wait_s)

                    await asyncio.sleep(0.5)
                    read_task.cancel()
                    try:
                        await read_task
                    except asyncio.CancelledError:
                        pass
    except Exception as e:
        error = f"{type(e).__name__}: {e}"

    if error and attempt < 3:
        await asyncio.sleep(1.5 * attempt)
        return await run_one(c, api_key, model, vad_type, eagerness, attempt + 1)

    return {
        "id": c["id"],
        "category": c["category"],
        "commits": commits,
        "speech_stopped": speech_stopped,
        "audio_end_ms": audio_end_ms_list,
        "error": error,
        "grade": grade_case(c, commits),
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--out-jsonl")
    ap.add_argument("--out-json")
    ap.add_argument("--model", default="auto")
    ap.add_argument("--vad-type", default="semantic_vad", choices=["semantic_vad", "server_vad"])
    ap.add_argument("--eagerness", default="auto", choices=["low", "medium", "high", "auto"])
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--key-from-stdin", action="store_true")
    ap.add_argument("--smoke-test", type=int, default=0)
    args = ap.parse_args()

    api_key = sys.stdin.readline().strip() if args.key_from_stdin else os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("Missing OPENAI_API_KEY", file=sys.stderr)
        sys.exit(1)

    model = args.model
    if model == "auto":
        models = list_realtime_models(api_key)
        print("Available realtime models:", models, flush=True)
        preferred = ["gpt-realtime", "gpt-realtime-1.5", "gpt-realtime-2025-08-28", "gpt-4o-realtime-preview", "gpt-realtime-mini", "gpt-4o-mini-realtime-preview"]
        model = next((m for m in preferred if m in models), models[0] if models else "gpt-realtime")
    print(f"Selected model: {model} | vad={args.vad_type} (eagerness={args.eagerness})", flush=True)

    cases = find_cases(Path(args.fixtures).expanduser())
    if args.smoke_test > 0:
        for c in cases[: args.smoke_test]:
            r = await run_one(c, api_key, model, args.vad_type, args.eagerness)
            print("SMOKE:", json.dumps(r), flush=True)
        return

    out_jsonl = Path(args.out_jsonl).expanduser()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_map: dict[str, dict] = {}
    if out_jsonl.exists():
        for line in open(out_jsonl):
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):
                    done_map[r["id"]] = r

    todo = [c for c in cases if c["id"] not in done_map]
    total_sec = sum(c["duration_ms"] for c in todo) / 1000.0
    print(
        f"Running OpenAI Realtime ({model}, {args.vad_type}/{args.eagerness}) on {Path(args.fixtures).name}: "
        f"total={len(cases)} cached={len(done_map)} todo={len(todo)} ({total_sec:.1f}s audio, concurrency={args.concurrency})...",
        flush=True,
    )

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    done_count = len(done_map)
    passed_count = sum(1 for r in done_map.values() if r["grade"]["passed"])

    async def worker(c: dict):
        nonlocal done_count, passed_count
        async with sem:
            r = await run_one(c, api_key, model, args.vad_type, args.eagerness)
        async with lock:
            done_map[r["id"]] = r
            with open(out_jsonl, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            done_count += 1
            if r["grade"]["passed"]:
                passed_count += 1
            if done_count % 25 == 0 or done_count == len(cases):
                errs = sum(1 for x in done_map.values() if x.get("error"))
                print(
                    f"  progress {done_count}/{len(cases)} | passed={passed_count}/{done_count} ({100*passed_count/done_count:.1f}%) | errors={errs}",
                    flush=True,
                )

    await asyncio.gather(*(worker(c) for c in todo))

    results = [done_map[c["id"]] for c in cases]
    Path(args.out_json).expanduser().write_text(json.dumps(results, indent=2))

    passed = sum(1 for r in results if r["grade"]["passed"])
    errs = sum(1 for r in results if r.get("error"))
    by_cat: dict[str, list[bool]] = {}
    total_holds = cut_holds = total_turns = missed_turns = cut_turns = 0
    airs = []
    for r in results:
        by_cat.setdefault(r.get("category", "unknown"), []).append(r["grade"]["passed"])
        has_eot = any(o["expected"] == "RESPOND" for o in r["grade"]["outcomes"])
        turn_cut = False
        for o in r["grade"]["outcomes"]:
            if o["expected"] == "WAIT":
                total_holds += 1
                if not o["passed"]:
                    cut_holds += 1
                    turn_cut = True
            elif o["expected"] == "RESPOND":
                total_turns += 1
                if o["actual"] != "RESPOND":
                    missed_turns += 1
                if not o["passed"] and o["actual"] == "RESPOND":
                    turn_cut = True
                if o["dead_air_ms"] is not None:
                    airs.append(o["dead_air_ms"])
        if has_eot and turn_cut:
            cut_turns += 1

    airs.sort()
    mean_air = round(sum(airs) / len(airs)) if airs else 0
    p50_air = airs[len(airs) // 2] if airs else 0
    p90_air = airs[int(len(airs) * 0.9)] if airs else 0
    print(f"\n=== OPENAI REALTIME ({model} / {args.vad_type}:{args.eagerness}) — {Path(args.fixtures).name} ===")
    print(f"Passed       : {passed}/{len(cases)} ({100*passed/len(cases):.1f}%)")
    for cat, arr in sorted(by_cat.items()):
        print(f"  {cat:14s}: {sum(arr)}/{len(arr)} ({100*sum(arr)/len(arr):.1f}%)")
    print(f"Errors       : {errs}")
    print(f"Turn FCR     : {cut_turns}/{total_turns} ({100*cut_turns/max(1,total_turns):.1f}%)")
    print(f"Hold FCR     : {cut_holds}/{total_holds} ({100*cut_holds/max(1,total_holds):.1f}%)")
    print(f"Missed turns : {missed_turns}/{total_turns}")
    print(f"Dead air     : mean={mean_air}ms, p50={p50_air}ms, p90={p90_air}ms")


if __name__ == "__main__":
    asyncio.run(main())
