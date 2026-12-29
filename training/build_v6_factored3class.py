#!/usr/bin/env python3
"""
Kairos v5 Factored 3-Class (RESPOND / WAIT / IGNORE) Training & ONNX Q8 Export Pipeline
(Apple M2 Pro MPS)

Design invariants (frontier-audited against Spec 09 `turn-adapters/src/onnx/eot.rs` & `cli/src/verify.rs`):
1. 100% Commercial-Clean Data (Apache-2.0 / MIT / BSD / CC-BY-4.0 / CC0 ONLY):
   - Active (RESPOND / WAIT): Clean Whisper+Silero+MultiWOZ `corpus_v4.jsonl` (39,794 rows; 24,235 real speech).
     plus hand-authored, split-disjoint hesitation holds (ACTIVE WAIT) and multi-turn replies (ACTIVE).
     Spoken hesitation fillers ("um", "uh", "hmm", ...) are never labeled IGNORE.
   - IGNORE (~24% of Stage-2 rows, strictly `label_ign=1, mask_eot=0`; see `IGNORE_FAMILY_SHARES`):
     * empty / Whisper non-speech hallucinations.
     * close-mic human-to-human third-party speech from `edinburghcstr/ami` (`ihm` train shards, CC-BY-4.0),
       strictly meeting-disjoint across `train` / `dev_model` / `dev_ign_calib`.
     * vocative-wrapped CLINC150 minimal pairs and topically-adjacent human-addressed side-talk.
     * third-person talk ABOUT the assistant, and cold-start personal narrative / human phone closings.
   - ZERO NC data, ZERO TTS, ZERO eval leakage (never touches WearVox, ESC-50, WHAM!, DEMAND, Krisp, TurnBench,
     CANDOR, eot100, eot150-blind, or pipecat-test-200).
2. Factored Two-Head Architecture (`manifest_version: 2`, `format: "factored_2"`):
   - Single ONNX output `"logits"` of shape `[batch, 2]` = `[z_ign, z_eot]`
     (`ignore_index: 0`, `respond_index: 1`, `wait_index` omitted / `None`, `models_ignore: true`, `threshold: 0.5`).
   - Exact Spec 09 math:
     `p_ign = sigmoid(z_ign / ignore_temperature + ignore_bias + ignore_prior_shift)`
     `p_resp_active = sigmoid(z_eot / temperature + eot_bias)`
     `P(IGNORE) = p_ign`, `P(RESPOND) = (1 - p_ign) * p_resp_active`, `P(WAIT) = (1 - p_ign) * (1 - p_resp_active)`.
3. Zero `z_eot` Trunk Drift Guarantee:
   - Stage 1: Clean binary EOT on `corpus_v4.jsonl` -> merged teacher checkpoint + cached frozen `z_eot_teacher` logits.
   - Stage 2A: Frozen-trunk `ign_head` baseline (guaranteed 0.0000 `eot_nll` drift).
   - Stage 2B: Dedicated Stage-2 LoRA (`r=16` on Qwen) / low-LR trunk (ModernBERT) with exact Bernoulli KL-divergence
     anchor (`kl_weight=1.0`) against frozen Stage-1 `z_eot_teacher` logits and `mask_eot=0` on all IGNORE rows.
   - Checkpoint Gate: Rejects any Stage-2B epoch where real-speech `dev_model` `eot_nll` degrades by `> 0.015`,
     selecting minimum `dev_ign_nll + dev_eot_nll` (falling back to zero-drift Stage 2A automatically if needed).
4. Independent Platt Calibration Directly on Q8 ONNX Outputs:
   - `(temperature, eot_bias)` fit strictly on untouched real-speech `dev_calib`.
   - `(ignore_temperature, ignore_bias)` fit strictly on meeting-disjoint `dev_ign_calib`.
   - `ignore_prior_shift = 0.0` (deployment-tunable in `eot_manifest.json`).
5. Target Models:
   - Primary: `kairos-eot-qwen25-0.5b-v6-3class` (`Qwen/Qwen2.5-0.5B-Instruct`, Apache-2.0, LoRA r=32 -> FP32 -> Q8)
   - Large: `kairos-eot-qwen25-1.5b-v6-3class` (`Qwen/Qwen2.5-1.5B-Instruct`, Apache-2.0, `--models qwen15b`)
   - Companion: `kairos-eot-modernbert-v6-3class` (`answerdotai/ModernBERT-base`, Apache-2.0)
"""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import os
import random
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

# ML dependencies are imported inside the functions that use them, so `--self-test` runs on the stdlib alone.
if TYPE_CHECKING:
    import numpy as np
    import torch
    import torch.nn as nn
    from tokenizers import Tokenizer as RustTokenizer
    from torch.utils.data import DataLoader

ROOT = Path(os.path.expanduser("~/kairos-train"))
DATA_DIR = ROOT / "data"
BUNDLE_DIR = ROOT / "bundles"
CKPT_DIR = ROOT / "checkpoints_v6"
CORPUS_V4 = DATA_DIR / "corpus_v4.jsonl"
CORPUS_V5 = DATA_DIR / "corpus_v6_3class.jsonl"
MULTIWOZ_DIR = DATA_DIR / "multiwoz"

MAX_HISTORY_TURNS = 4
MAX_TOKENS = 192


@lru_cache(maxsize=1)
def get_device() -> torch.device:
    import torch

    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Exact Rust-parity text normalization & Qwen chat formatting
# Matches crates/turn-adapters/src/onnx.rs::normalize & livekit.rs::chat_prompt
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    """Exact bit-for-bit match to Rust turn-adapters/src/onnx.rs::normalize."""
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


def format_qwen_chat_open(
    history,
    current_text: str,
    max_history_turns: int = MAX_HISTORY_TURNS,
    drop_punct: bool = False,
) -> str:
    """Exact bit-for-bit match to Rust livekit::chat_prompt(..., qwen=true) with Normalization::None
    (or optional punctuation dropout during training augmentation)."""
    def _clean(s: str) -> str:
        if drop_punct:
            return normalize(s)
        return (s or "").strip()

    turns = []
    sliced = history[-max_history_turns:] if max_history_turns > 0 else []
    for turn in sliced:
        content = _clean(turn.get("text", ""))
        if not content:
            continue
        role = turn.get("role", "user")
        if turns and turns[-1][0] == role:
            turns[-1] = (role, turns[-1][1] + " " + content)
        else:
            turns.append((role, content))
    cur = _clean(current_text)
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
    """Deterministic group-disjoint 84 / 8 / 8 split."""
    b = int(hashlib.sha256(group_key.encode()).hexdigest()[:8], 16) % 100
    if b < 84:
        return "train"
    if b < 92:
        return "dev_model"
    return "dev_calib"


# ---------------------------------------------------------------------------
# Commercial-clean IGNORE pools (Whisper non-speech, AMI IHM, hard side-talk)
# ---------------------------------------------------------------------------

# Empty string + unmistakable Whisper non-speech / silence hallucination artifacts.
# Excludes legitimate assistant-directed closings ("thank you", "bye") and short
# confirmations ("oh", "ah", "right", "yeah") so active multi-turn users are never ignored.
# Also excludes HESITATION_FILLERS: a user thinking aloud is holding the floor, not absent.
HESITATION_FILLERS = frozenset({"hmm", "hm", "uh", "um", "mm", "mhm"})
WHISPER_HALLUCINATIONS = [
    "", "", "", "", "", "", "", "",  # ~32% pure empty transcript (silence / VAD false trigger)
    "thanks for watching",
    "thank you for watching",
    "thanks for listening",
    "thank you for listening",
    "see you next time",
    "see you in the next video",
    "please subscribe",
    "please like and subscribe",
    "subtitles by the amara org community",
    "transcribed by",
    "music",
    "applause",
    "laughter",
    "cough",
    "sigh",
    "beep",
    "inaudible",
]

# Assistant-like direct request openers to exclude from AMI third-party speech
ASSISTANT_QUERY_PREFIXES = (
    "what is ", "what's ", "whats ", "who is ", "who's ", "where is ", "where's ",
    "when is ", "when's ", "how do i ", "how do you ", "how much ", "how many ",
    "can you ", "could you ", "would you ", "will you ", "please ",
    "tell me ", "give me ", "show me ", "find me ", "book me ", "book a ",
    "search for ", "set a ", "remind me ", "play ", "turn on ", "turn off ",
    "i need a ", "i want to book ", "i'd like to book ", "i would like ",
)

# Linguistic markers strongly indicative of close-mic human-to-human / group speech
# (Excludes assistant-query nouns like "meeting", "reminder", "calendar", "weather".)
HUMAN_THIRD_PARTY_MARKERS = {
    "guys", "everybody", "everyone", "folks", "team", "mate", "man", "dude",
    "we", "we're", "we've", "we'll", "us", "our", "ours", "let's", "lets",
    "he", "he's", "him", "his", "she", "she's", "her", "hers", "they", "they're", "them", "their",
    "slide", "slides", "board", "whiteboard", "projector", "presentation",
    "remote", "prototype", "design", "project", "budget", "marketing", "manager",
    "sorry", "excuse", "pardon", "haha",
}

# Only unmistakable listener/laughter backchannels; excludes HESITATION_FILLERS and active confirmations
# ("yeah", "right", "alright", "exactly", "true", "fair enough", "no no").
AMI_BACKCHANNELS = {
    "uh huh", "uhhuh", "mm hm", "mmhm", "haha",
}

# Disjoint human-name pools so dev_model / dev_calib measure true generalization to unseen names!
TRAIN_FIRST_NAMES = [
    "sarah", "mike", "alex", "dave", "emma", "chris", "katie", "tom", "rachel", "ben",
    "lisa", "kevin", "hannah", "jordan", "marcus", "claire", "dan", "nicole", "josh", "laura",
    "matt", "jessica", "ryan", "ashley", "brian", "megan", "tyler", "amanda", "eric", "stephanie",
    "kyle", "heather", "aaron", "melissa", "adam", "rebecca", "nathan", "amber", "zach", "brittany",
    "sean", "tiffany", "patrick", "kelly", "cody",
]
TRAIN_KINSHIP_TERMS = [
    "babe", "honey", "sweetie", "mom", "dad", "dude", "bro", "man", "guys", "everyone", "buddy", "love", "dear",
]
DEV_FIRST_NAMES = [
    "olivia", "noah", "sophia", "liam", "mia", "ethan", "chloe", "lucas", "grace", "owen",
    "zoe", "henry", "lily", "leo", "maya", "caleb", "elena", "victor",
]
DEV_KINSHIP_TERMS = [
    "pal", "folks", "sweetheart", "kiddo", "boss", "partner",
]
SIDE_TALK_NAMES = TRAIN_FIRST_NAMES + TRAIN_KINSHIP_TERMS

# Minimal-pair vocative wrappers applied to commercial-clean CLINC150 queries -> IGNORE
VOCATIVE_LEAD_TEMPLATES = [
    "hey {name} {q}",
    "yo {name} {q}",
    "wait {name} {q}",
    "{name} {q}",
    "oh {name} {q}",
    "um {name} {q}",
    "listen {name} {q}",
    "excuse me {name} {q}",
    "say {name} {q}",
    "hold on {name} {q}",
]
VOCATIVE_TRAIL_TEMPLATES = [
    "{q} {name}",
    "{q} {term}",
]
VOCATIVE_THIRD_PERSON_TEMPLATES = [
    "ask {name} {q}",
    "tell {name} {q}",
    "did {name} ask {q}",
    "{name} was asking {q}",
]

# Symmetric active assistant commands mentioning a person's name in 3rd person -> ACTIVE
# Prevents the lazy shortcut "contains a person's name == IGNORE"!
ACTIVE_NAME_COMMAND_TEMPLATES = [
    "text {name} that i am running late",
    "call {name} on mobile",
    "send {name} a quick message",
    "email {name} about the schedule",
    "what is {name}'s phone number",
    "remind me to call {name} tomorrow",
    "add a reminder for {name}'s birthday",
    "check if {name} sent me an email",
    "schedule a call with {name} at three",
    "send fifty dollars to {name}",
    "tell me when {name}'s flight lands",
    "set an alarm before {name} gets here",
    "find the message from {name}",
    "read my latest text from {name}",
    "reply to {name} and say sounds good",
    "share my location with {name}",
    "what time is dinner with {name}",
    "can you message {name} for me",
    "please add {name} to the invite",
    "look up {name}'s address in my contacts",
]

# Standalone short active acknowledgments/confirmations (balanced across hist==0 and hist>0)
SHORT_ACTIVE_CONFIRMATIONS = [
    "you got it", "right", "got it", "makes sense", "sounds good", "sure thing",
    "no problem", "all set", "exactly", "absolutely", "fair enough", "works for me",
    "yes please", "no thanks", "not yet", "maybe later", "good point", "that helps",
    "that works", "perfect", "awesome", "okay great", "cool thanks", "yep", "nope",
    "for sure", "definitely", "of course", "i agree", "true", "gotcha", "understood",
    "will do", "deal", "alright", "fine by me", "go ahead", "please do", "never mind",
    "yes that's right", "no that's all", "yes thank you", "no thank you", "yeah sure",
    "okay sounds good", "alright thanks", "great thank you", "that's fine", "all good",
    "not right now", "yes i do", "no i don't", "correct", "agreed", "totally",
    "for real", "good idea", "let's do it", "yes go ahead", "sure why not",
]

EVERYDAY_SIDE_TALK_TOPICS = [
    "groceries", "laundry", "dentist appointment", "soccer practice", "car keys",
    "garbage bins", "front door", "wifi router", "package delivery", "dog food",
    "dinner reservations", "movie tickets", "weekend trip", "birthday gift",
    "airline check in", "school pickup", "coffee order", "electric bill",
    "parking pass", "flight gate", "luggage", "jacket", "charger", "sunglasses",
    "spreadsheet", "report draft", "client call", "team lunch", "printer paper",
    "lease renewal", "insurance card", "prescription", "plumber", "babysitter",
    "haircut", "gym bag", "bike helmet", "laptop bag", "notebook", "snacks",
]

EVERYDAY_TRIVIA_SUBJECTS = [
    "that coffee shop down the street", "the new subway line", "the neighborhood bakery",
    "the museum downtown", "that documentary we watched", "the highway construction",
    "the local library", "the corner bookstore", "our old apartment building",
    "that podcast from yesterday", "the farmers market", "the baseball stadium",
]

# Natural human-to-human side-talk frames explicitly sharing an active topic OR everyday errand.
# Used symmetrically at BOTH hist==0 (cold-start) and hist>0 (mid-session)!
HARD_SIDE_TALK_TEMPLATES = [
    "hey {name} did you want the {topic} too",
    "hold on {name} i'm checking the {topic} right now",
    "wait {name} did you say {topic} or something else",
    "one sec {name} let me ask about the {topic}",
    "{name} can you check if we still need the {topic}",
    "shh {name} i'm on the phone about the {topic}",
    "no not you {name} i'm looking up the {topic}",
    "{name} he's asking about the {topic} what do you think",
    "{name} do we already have the {topic} sorted out",
    "tell {name} we're handling the {topic} now",
    "hang on {name} what time did you want the {topic}",
    "hey {name} pass me my notes for the {topic}",
    "{name} wait did you already pay for the {topic}",
    "sorry {name} give me a second with this {topic}",
    "actually {name} should we even do the {topic} today",
    "did {name} text back about the {topic} yet",
    "look {name} it's asking me about the {topic}",
    "quiet {name} i'm trying to finish the {topic}",
    "{name} did you call about the {topic} for this weekend",
    "hey {name} when is your sister's {topic} again",
    "hey {name} do you think we should get the {topic} or wait",
    "oh hey {name} did you grab that new {topic} you were talking about",
    "{name} i don't think it knows about the {topic} anyway",
    "wait {name} let me check the {topic} before we leave",
    "{name} where did you put the {topic} last night",
    "hey {name} remind me later to deal with the {topic}",
    "{name} are you still coming to the {topic} with us",
    "excuse me {name} did you see the {topic} over there",
    "wait let me think where did i put my {topic}",
    "oh man i totally forgot about the {topic} today",
    "did you know {trivia} closes early on sundays",
    "i heard {trivia} finally reopened this month",
    "she told me {trivia} was super crowded yesterday",
    "he said we should skip {trivia} until next week",
    "my brother was just saying {trivia} changed owners",
    "haha no way did {name} really forget the {topic}",
]

# ---------------------------------------------------------------------------
# v5.3 hand-authored phrase families (original text, commercial-clean)
# Every family is keyed "train" / "dev" with disjoint phrasing; `split_pool()` further
# halves "dev" so dev_model and dev_calib never share a phrase or template.
# ---------------------------------------------------------------------------

def compose_holds(standalone: Sequence[str], stems: Sequence[str], stalls: Sequence[str]) -> list[str]:
    """Standalone holds first, then every "{unfinished stem} {stall}" combination in a fixed mixed order."""
    composed = [f"{stem} {stall}" for stem in stems for stall in stalls]
    random.Random(53).shuffle(composed)  # A prefix of the pool still covers every stem and stall
    return list(dict.fromkeys([*standalone, *composed]))


# Thinking aloud / mid-turn holds -> ACTIVE WAIT (label_ign=0, label_eot=0, mask_eot=1).
# Train needs >= 300 distinct strings: cold-start rows with identical text collapse in train dedup.
ACTIVE_HESITATION_HOLDS: dict[str, list[str]] = {
    "train": compose_holds(
        standalone=[
            "um", "uh", "hmm", "can i uh", "can i uh um", "can i uh let me think", "let me think",
            "hold on let me think", "give me a second", "wait a second", "um let me check",
            "yeah let's uh", "actually wait", "hang on one sec", "let me see", "so i want to",
            "uh let me see here", "okay so um", "hold on a second", "wait let me check",
            "one moment let me look", "just a sec", "hmm let me think about that",
        ],
        stems=[
            "can i uh", "so i want to", "yeah let's uh", "i need um", "could you uh", "what about um",
            "i was going to", "make it for uh", "it should be um", "the name is uh", "maybe on um",
            "i'm looking for uh", "we'd like um", "my number is uh", "put it under um", "so the thing is",
            "let's do uh", "it's going to be", "can we um", "i think it's uh",
        ],
        stalls=[
            "let me think", "hold on", "give me a second", "wait a second", "let me check",
            "hang on one sec", "let me see", "actually wait", "one second", "hmm", "just a moment",
            "let me look that up", "bear with me", "hold on let me think", "wait let me check",
            "what was it", "how do i say this", "let me find it",
        ],
    ),
    "dev": compose_holds(
        standalone=[
            "mm", "hm", "can you um", "let me have a think", "give me one moment", "wait hang on",
            "uh let me look", "oh wait actually", "hold that thought", "so basically i'd", "well uh",
            "let me pull that up",
        ],
        stems=[
            "would you um", "i'd rather uh", "the address is um", "start with uh", "it was around",
            "how about uh", "i guess we", "that would be um",
        ],
        stalls=[
            "give me a moment", "let me remember", "wait hang on", "i'm thinking", "let me dig it out",
            "two seconds", "where is it", "hmm wait", "let me double check", "hold on a tick",
        ],
    ),
}

# Short third-person answers and polite closings that ARE for the assistant mid-call.
# Always paired with a real MultiWOZ history -> ACTIVE (label_ign=0, label_eot=1, mask_eot=0).
ACTIVE_MULTITURN_REPLIES: dict[str, list[str]] = {
    "train": [
        "he got it", "she got it", "they confirmed it", "he told me tomorrow", "she said friday works",
        "they said it was fine", "he already has it", "she's the one paying", "he's coming with me",
        "they're both adults", "she asked for a window seat", "he said around seven", "they gave me the number",
        "she did", "he does", "they are", "he wasn't there", "she hasn't yet", "they never called back",
        "no that was everything", "no that is all thank you", "no that's all i need thanks",
        "yes that's all i needed", "yes please", "perfect", "perfect thank you so much", "that's everything",
        "yeah if you could send that email i would appreciate it", "yes if you could book that i would appreciate it",
        "yeah that would be great thanks", "yes that sounds right", "no i think we're good",
        "no nothing else thank you", "that's it for today thanks", "great thanks for your help",
        "okay that's all then thank you", "yes that's the one", "yeah he can do that", "yes she knows about it",
        "they want the earlier one", "he prefers the cheaper one", "she'll be there at noon",
        "yep that's correct thank you", "no thanks that covers it", "you've been very helpful thank you",
        "yes go ahead and send it", "sure that works for them", "he said yes", "she said no", "they agreed",
    ],
    "dev": [
        "he picked it up", "she received it", "they approved it", "he mentioned wednesday", "she'd like the later one",
        "they're fine with that", "he hasn't decided", "she told me it's okay", "they sent it over already",
        "no you covered everything", "no i'm all set thank you", "yes that answers it", "that will be all thanks",
        "wonderful thank you", "yes i'd appreciate that", "if you could text me the details that would be lovely",
        "nope that takes care of it", "yes she can make it", "he says that's fine", "lovely that's all from me",
    ],
}

# Any AMI utterance with exactly this text would contradict an ACTIVE label, so it is dropped from IGNORE.
ACTIVE_PHRASE_NORMS = frozenset(
    normalize(phrase)
    for pool in (
        SHORT_ACTIVE_CONFIRMATIONS,
        *ACTIVE_HESITATION_HOLDS.values(),
        *ACTIVE_MULTITURN_REPLIES.values(),
    )
    for phrase in pool
)

# The user talks to another human ABOUT the assistant -> IGNORE.
THIRD_PERSON_AI_SIDE_TALK: dict[str, list[str]] = {
    "train": [
        "hold on {name} let me ask this thing about the {topic}",
        "this ai is telling me about the {topic} what do you think {term}",
        "i'm asking this thing about the {topic} {name}",
        "it doesn't know anything about the {topic} {name}",
        "{name} it doesn't know what i mean by the {topic}",
        "the assistant says the {topic} is all sorted {name}",
        "{name} this thing keeps talking about the {topic}",
        "i'm just trying to get this ai to find the {topic} {term}",
        "no {name} i'm talking to the assistant about the {topic}",
        "{name} do you trust this thing with the {topic}",
        "it got the {topic} wrong again {name}",
        "look {name} this ai actually understood the {topic}",
        "wait {term} it's still looking up the {topic}",
        "{name} says this thing is terrible with the {topic}",
        "the assistant can't do anything about the {topic} {term}",
        "i don't think this ai heard me say {topic} {name}",
        "one second {name} the assistant is reading me the {topic} stuff",
        "{term} come see what this thing said about the {topic}",
        "it thinks i want the {topic} {name} can you believe that",
        "{name} i told this thing about the {topic} twice already",
    ],
    "dev": [
        "{name} the ai wants to know about the {topic}",
        "give me a minute {term} this bot is checking the {topic}",
        "it has no idea about the {topic} does it {name}",
        "{name} should i let this machine handle the {topic}",
        "apparently the ai can sort out the {topic} {term}",
        "this gadget just made up something about the {topic} {name}",
        "i'm seeing if the bot can figure out the {topic} {name}",
        "{term} listen to how it describes the {topic}",
        "it keeps misunderstanding me about the {topic} {name}",
        "{name} the bot says we should change the {topic}",
    ],
}

# Nouns that read naturally after "the" when borrowed from a MultiWOZ history.
SIDE_TALK_TOPIC_NOUNS = {
    "hotel", "room", "rooms", "train", "trains", "restaurant", "food", "taxi", "cab", "flight", "ticket",
    "tickets", "price", "parking", "wifi", "breakfast", "dinner", "lunch", "museum", "college", "theatre",
    "theater", "cinema", "park", "pool", "club", "pub", "hospital", "station", "booking", "reservation",
    "address", "postcode", "schedule",
}

# Personal/family commentary, self-talk and human phone closings with no request -> IGNORE, cold-start only.
COLD_START_PERSONAL_NARRATIVE: dict[str, list[str]] = {
    "train": [
        "all right see you later love you bye",
        "talk to you later bye",
        "heading to the store right now",
        "my sister made pasta last night",
        "our flight got pushed to tomorrow",
        "ended up in third place pretty happy with that",
        "just need to make sure i write that down",
        "i wonder how well this is working",
        "all right {person} see you {soon} love you bye",
        "okay {person} talk to you {soon} bye",
        "{person} made {dish} {past}",
        "{person} burned the {dish} {past}",
        "{person} is heading to the {place} right now",
        "i'm heading to the {place} {soon}",
        "our {trip} got pushed to {soon}",
        "{person} had to cancel the {trip} {past}",
        "we ended up at the {place} {past}",
        "{person} left the {item} at the {place} {past}",
        "i can't believe i forgot the {item} at the {place}",
        "just need to remember to grab the {item} {soon}",
        "i should really clean out the {item} {soon}",
        "{person} and i went to the {place} {past}",
        "i had {dish} at the {place} {past}",
        "{person} finally fixed the {item} {past}",
        "the {place} was packed {past}",
        "i wonder if {person} remembered the {item}",
        "now where did i leave that {item}",
        "{person} came in second at the {place} {past}",
        "{person} was so tired after the {trip} {past}",
        "i think the {dish} needs a bit more salt",
    ],
    "dev": [
        "okay sweet dreams talk in the morning",
        "right i'd better get going take care now",
        "miss you too {person} speak {soon} bye bye",
        "{person} baked {dish} {past}",
        "{person} got stuck at the {place} {past}",
        "we finally booked the {trip} for {soon}",
        "i spilled {dish} all over the {item}",
        "{person} lost the {item} somewhere near the {place}",
        "the {trip} was exhausting but {person} loved it",
        "i really ought to replace that {item} {soon}",
        "{person} keeps going on about the {trip}",
        "{person} is picking up {dish} from the {place}",
        "pretty sure {person} still has my {item}",
        "that {place} has gone downhill since {past}",
    ],
}
NARRATIVE_SLOTS: dict[str, dict[str, list[str]]] = {
    "train": {
        "person": ["my sister", "my brother", "my mom", "my dad", "my roommate", "my wife", "my husband",
                   "my neighbor", "grandma", "my best friend", "my son", "my daughter"],
        "dish": ["pasta", "chili", "lasagna", "pancakes", "chicken soup", "tacos", "banana bread", "fried rice"],
        "place": ["store", "gym", "beach", "pharmacy", "mall", "lake", "hardware store", "ballpark", "vet", "office"],
        "trip": ["flight", "road trip", "camping trip", "barbecue", "piano recital", "soccer game"],
        "item": ["umbrella", "garage", "toaster", "blue jacket", "backpack", "lawn mower", "water bottle", "fridge"],
        "past": ["last night", "yesterday", "this morning", "over the weekend", "on monday", "last week"],
        "soon": ["tomorrow", "later", "tonight", "this weekend", "after work", "on friday"],
    },
    "dev": {
        "person": ["my cousin", "my aunt", "my uncle", "my nephew", "my flatmate", "grandpa", "my niece", "my partner"],
        "dish": ["meatloaf", "apple pie", "curry", "scones", "dumplings", "tomato soup"],
        "place": ["bakery", "swimming pool", "garden center", "post office", "campsite", "barber shop"],
        "trip": ["ferry ride", "hiking trip", "wedding", "school play", "ski trip"],
        "item": ["scarf", "kettle", "phone case", "rake", "suitcase", "attic key"],
        "past": ["last month", "the other day", "on sunday", "two days ago", "last spring"],
        "soon": ["next week", "in a bit", "on tuesday", "next month", "soon"],
    },
}

# Share of the IGNORE slice per family; the remainder is everyday / topic-adjacent hard side-talk.
IGNORE_FAMILY_SHARES = {
    "whisper": 0.15,
    "ami": 0.34,
    "vocative": 0.20,
    "third_person_ai": 0.08,
    "cold_narrative": 0.06,
}


def split_pool(pools: Mapping[str, Sequence[str]], split_name: str) -> list[str]:
    """Phrases visible to a split; dev_model and dev_calib each get a disjoint half of "dev"."""
    if split_name == "train":
        return list(pools["train"])
    return list(pools["dev"][0 if split_name == "dev_model" else 1::2])


def draw_texts(
    rng: random.Random,
    templates: Sequence[str],
    slots: Mapping[str, Sequence[str]],
    n: int,
    forbidden_norms: set[str],
) -> list[str]:
    """Draw `n` distinct slot-filled texts, or raise when the templates cannot supply that many."""
    seen: set[str] = set()
    out: list[str] = []
    for _ in range(200 * n):
        if len(out) == n:
            break
        text = rng.choice(templates).format(**{slot: rng.choice(values) for slot, values in slots.items()})
        if text not in seen and normalize(text) not in forbidden_norms:
            seen.add(text)
            out.append(text)
    if len(out) < n:
        raise ValueError(f"Phrase templates yielded only {len(out)} of {n} distinct texts")
    return out


def phrase_row(
    source: str, split_name: str, idx: int, text: str, history: list, *, label_ign: int, label_eot: int, mask_eot: int
) -> dict:
    uid = f"{source}:{split_name}:{idx}"
    return {
        "uid": uid,
        "group": uid,
        "source": source,
        "is_real_speech": False,
        "split": split_name,
        "label_ign": label_ign,
        "label_eot": label_eot,
        "mask_eot": mask_eot,
        "history": history,
        "text": text,
    }


def build_hesitation_hold_rows(
    split_name: str, n: int, mw_histories: list, rng: random.Random, forbidden_norms: set[str]
) -> list[dict]:
    """ACTIVE WAIT rows. Each phrase appears once cold and once with history, so history carries no signal."""
    pool = [p for p in split_pool(ACTIVE_HESITATION_HOLDS, split_name) if normalize(p) not in forbidden_norms]
    if len(pool) < n // 2:
        raise ValueError(f"{split_name} needs {n // 2} distinct hesitation holds, found {len(pool)}")
    return [
        phrase_row(
            "active_hesitation_hold", split_name, idx, pool[(idx // 2) % len(pool)],
            rng.choice(mw_histories) if idx % 2 == 1 else [],
            label_ign=0, label_eot=0, mask_eot=1,
        )
        for idx in range(n)
    ]


def build_multiturn_reply_rows(
    split_name: str, n: int, mw_histories: list, rng: random.Random, forbidden_norms: set[str]
) -> list[dict]:
    """ACTIVE replies, always answering a real MultiWOZ assistant turn."""
    pool = [p for p in split_pool(ACTIVE_MULTITURN_REPLIES, split_name) if normalize(p) not in forbidden_norms]
    return [
        phrase_row(
            "active_multiturn_reply", split_name, idx, pool[idx % len(pool)], rng.choice(mw_histories),
            label_ign=0, label_eot=1, mask_eot=0,
        )
        for idx in range(n)
    ]


def build_third_person_ai_rows(
    split_name: str, n: int, mw_histories: list, rng: random.Random, forbidden_norms: set[str]
) -> list[dict]:
    """IGNORE side-talk about the assistant, 50% hist==0 / 50% hist>0 (70% of warm rows reuse a history topic)."""
    templates = split_pool(THIRD_PERSON_AI_SIDE_TALK, split_name)
    slots = {
        "name": TRAIN_FIRST_NAMES if split_name == "train" else DEV_FIRST_NAMES,
        "term": TRAIN_KINSHIP_TERMS if split_name == "train" else DEV_KINSHIP_TERMS,
        "topic": EVERYDAY_SIDE_TALK_TOPICS,
    }
    rows = []
    for idx, cold_text in enumerate(draw_texts(rng, templates, slots, n, forbidden_norms)):
        text, hist = cold_text, []
        if idx % 2 == 1:
            hist = rng.choice(mw_histories)
            topics = [w for w in extract_topic_keywords(hist) if w in SIDE_TALK_TOPIC_NOUNS]
            if topics and rng.random() < 0.70:
                text = draw_texts(rng, templates, {**slots, "topic": topics}, 1, forbidden_norms)[0]
        rows.append(phrase_row(
            "ignore_third_person_ai", split_name, idx, text, hist, label_ign=1, label_eot=0, mask_eot=0,
        ))
    return rows


def build_cold_narrative_rows(
    split_name: str, n: int, rng: random.Random, forbidden_norms: set[str]
) -> list[dict]:
    """IGNORE personal narrative and human phone closings, strictly hist==0."""
    slots = NARRATIVE_SLOTS["train" if split_name == "train" else "dev"]
    texts = draw_texts(rng, split_pool(COLD_START_PERSONAL_NARRATIVE, split_name), slots, n, forbidden_norms)
    return [
        phrase_row("ignore_cold_narrative", split_name, idx, text, [], label_ign=1, label_eot=0, mask_eot=0)
        for idx, text in enumerate(texts)
    ]


def stage2_dedup_key(row: dict) -> tuple[str, int]:
    return format_qwen_chat_open(row["history"], row["text"]), row["label_ign"]


def history_counts(rows: list[dict], dedupe: bool) -> tuple[int, int]:
    """`(rows with hist>0, rows)`, counted after Stage-2 dedup when `dedupe` is set."""
    kept = list({stage2_dedup_key(r): r for r in reversed(rows)}.values()) if dedupe else rows
    return sum(1 for r in kept if r["history"]), len(kept)


def history_rate(rows: list[dict], dedupe: bool) -> float:
    n_warm, n_rows = history_counts(rows, dedupe)
    return n_warm / max(1, n_rows)


TOPIC_STOPWORDS = {
    "what", "when", "where", "which", "would", "could", "should", "there", "their",
    "about", "please", "thank", "thanks", "hello", "sorry", "great", "good", "okay",
    "sure", "just", "like", "have", "need", "want", "looking", "help", "with", "from",
    "that", "this", "they", "them", "your", "mine", "some", "more", "very", "also",
    "will", "does", "dont", "cant", "wont", "been", "were", "here", "then", "than",
    "into", "only", "make", "made", "know", "think", "going", "well", "much", "many",
}

DOMAIN_TOPIC_WORDS = {
    "hotel", "room", "rooms", "train", "trains", "restaurant", "food", "taxi", "cab",
    "flight", "ticket", "tickets", "price", "cheap", "expensive", "moderate", "centre",
    "center", "north", "south", "east", "west", "cambridge", "london", "airport",
    "parking", "wifi", "internet", "breakfast", "dinner", "lunch", "italian", "chinese",
    "indian", "british", "thai", "spanish", "french", "museum", "college", "theatre",
    "theater", "cinema", "park", "pool", "club", "pub", "hospital", "police", "station",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "people", "nights", "stars", "booking", "reservation", "reference", "number",
    "phone", "address", "postcode", "departure", "arrival", "time", "schedule",
}


def extract_topic_keywords(history) -> list[str]:
    """Extract informative domain/content keywords from a MultiWOZ conversation history."""
    text = " ".join(normalize(t.get("text", "")) for t in history)
    words = text.split()
    domain_hits = [w for w in words if w in DOMAIN_TOPIC_WORDS]
    if domain_hits:
        # Preserve order while deduplicating
        return list(dict.fromkeys(domain_hits))
    content = [w for w in words if len(w) >= 4 and w not in TOPIC_STOPWORDS and w.isalpha()]
    return list(dict.fromkeys(content))


def load_multiwoz_histories():
    """
    Load clean Apache-2.0 MultiWOZ 2.2 assistant-ended histories AND short active user replies
    (1-5 words following an assistant prompt, e.g. "yes", "that's right", "no that's all"),
    partitioned cleanly into train / dev_model / dev_calib.
    """
    histories = {"train": [], "dev_model": [], "dev_calib": []}
    short_replies = {"train": [], "dev_model": [], "dev_calib": []}
    if not MULTIWOZ_DIR.exists():
        print(f"WARN: MultiWOZ dir {MULTIWOZ_DIR} not found; falling back to empty histories.", flush=True)
        return histories, short_replies
    for folder in ["train", "dev"]:
        dpath = MULTIWOZ_DIR / "data/MultiWOZ_2.2" / folder
        if not dpath.exists():
            continue
        for jf in sorted(dpath.glob("*.json")):
            for dlg in json.load(open(jf)):
                did = dlg["dialogue_id"]
                if folder == "dev":
                    b = int(hashlib.sha256(f"mw22dev:{did}".encode()).hexdigest()[:8], 16) % 2
                    sp = "dev_model" if b == 0 else "dev_calib"
                else:
                    sp = assign_split(f"mw22:{did}")
                hist = []
                for ti, turn in enumerate(dlg["turns"]):
                    role = "user" if turn["speaker"] == "USER" else "assistant"
                    utt = (turn["utterance"] or "").strip()
                    norm_u = normalize(utt)
                    if not norm_u:
                        continue
                    if role == "user" and hist and hist[-1]["role"] == "assistant":
                        n_words = len(norm_u.split())
                        if 1 <= n_words <= 5:
                            short_replies[sp].append({
                                "uid": f"mw22_short_active:{did}:{ti}",
                                "group": f"mw22:{did}",
                                "source": "active_multiwoz_short_reply",
                                "is_real_speech": False,
                                "split": sp,
                                "history": [dict(x) for x in hist[-MAX_HISTORY_TURNS:]],
                                "text": utt,
                            })
                    hist.append({"role": role, "text": utt})
                    if role == "assistant":
                        histories[sp].append([dict(x) for x in hist[-MAX_HISTORY_TURNS:]])
    print(
        f"Loaded MultiWOZ histories: train={len(histories['train'])} "
        f"dev_model={len(histories['dev_model'])} dev_calib={len(histories['dev_calib'])} | "
        f"short_replies: train={len(short_replies['train'])} dev_model={len(short_replies['dev_model'])} "
        f"dev_calib={len(short_replies['dev_calib'])}",
        flush=True,
    )
    return histories, short_replies


def load_clinc_active_queries():
    """
    100% Commercial-Clean (CC-BY-4.0 ONLY) voice-assistant active queries replacing CLINC150 (CC-BY-3.0):
      - PolyAI/minds14 (en-US, en-GB, en-AU, CC-BY-4.0): 1,809 real spoken assistant queries.
      - Google Taskmaster-1/2/3 (CC-BY-4.0): multi-domain dialogue-disjoint assistant user requests.
    Strictly `label_ign=0, mask_eot=0` (with vocative-wrapped minimal pairs for IGNORE).
    """
    import glob as _glob
    from datasets import load_dataset

    out = {"train": [], "dev_model": [], "dev_calib": []}
    seen = set()

    # 1. PolyAI/minds14 (CC-BY-4.0 real spoken voice commands)
    minds_cnt = 0
    for cfg in ("en-US", "en-GB", "en-AU"):
        try:
            ds = load_dataset("PolyAI/minds14", cfg, split="train").select_columns(["transcription"])
            for idx, row in enumerate(ds):
                txt = (row.get("transcription") or "").strip()
                norm = normalize(txt)
                if not norm or len(norm.split()) < 2 or norm in seen:
                    continue
                seen.add(norm)
                gid = f"minds14:{cfg}:{idx}"
                sp = assign_split(gid)
                out[sp].append({
                    "uid": gid,
                    "group": gid,
                    "source": "active_minds14_query",
                    "is_real_speech": True,
                    "split": sp,
                    "text": txt,
                    "norm": norm,
                })
                minds_cnt += 1
        except Exception as e:
            print(f"  [WARN] PolyAI/minds14/{cfg} skipped: {e}", flush=True)

    # 2. Taskmaster-1/2/3 (CC-BY-4.0 multi-turn spoken/written assistant dialogues)
    tm_root = DATA_DIR / "taskmaster"
    tm_files = sorted(
        _glob.glob(str(tm_root / "TM-1-2019" / "*.json"))
        + _glob.glob(str(tm_root / "TM-2-2020" / "data" / "*.json"))
        + _glob.glob(str(tm_root / "TM-3-2020" / "data" / "*.json"))
    )
    tm_cnt = 0
    rng = random.Random(2026)
    tm_candidates = []
    for fp in tm_files:
        if "ontology" in fp.lower():
            continue
        try:
            dlgs = json.load(open(fp, "r", encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(dlgs, list):
            continue
        for dlg in dlgs:
            cid = str(dlg.get("conversation_id", ""))
            utts = dlg.get("utterances") or []
            sp = assign_split(f"tm:{cid}")
            hist = []
            for ui, u in enumerate(utts):
                spk = str(u.get("speaker", "")).upper()
                txt = (u.get("text") or "").strip()
                norm = normalize(txt)
                if not norm:
                    continue
                role = "user" if spk == "USER" else "assistant"
                if role == "user" and 2 <= len(norm.split()) <= 35:
                    tm_candidates.append((sp, f"tm:{cid}:{ui}", f"tm:{cid}", txt, norm, list(hist[-4:])))
                hist.append({"role": role, "text": txt})

    rng.shuffle(tm_candidates)
    caps = {"train": 14000, "dev_model": 1400, "dev_calib": 1400}
    counts = {"train": 0, "dev_model": 0, "dev_calib": 0}
    for sp, uid, grp, txt, norm, hist in tm_candidates:
        if counts[sp] >= caps[sp] or norm in seen:
            continue
        seen.add(norm)
        out[sp].append({
            "uid": uid,
            "group": grp,
            "source": "active_taskmaster_query",
            "is_real_speech": False,
            "split": sp,
            "text": txt,
            "norm": norm,
            "history": hist,
        })
        counts[sp] += 1
        tm_cnt += 1

    print(
        f"Loaded 100% CC-BY-4.0 active queries (MINDS-14={minds_cnt}, Taskmaster={tm_cnt}): "
        f"train={len(out['train'])} dev_model={len(out['dev_model'])} dev_calib={len(out['dev_calib'])}",
        flush=True,
    )
    return out


def load_ami_real_holds_text():
    """Load mined real within-speaker 350-1800ms holds (label=0) and clean speaker handoffs (label=1)
    from AMI IHM (CC-BY-4.0, meeting-disjoint). Supervised on z_eot ONLY (`mask_eot=1, mask_ign=0`)."""
    path = DATA_DIR / "ami_holds_v6" / "ami_holds_text_v6.jsonl"
    out = {"train": [], "dev_model": [], "dev_calib": []}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sp = r["split"]
            if sp not in out:
                continue
            hist = []
            if r.get("prev_other_text"):
                hist.append({"role": "assistant", "text": r["prev_other_text"]})
            out[sp].append({
                "uid": r["uid"],
                "group": f"ami:{r['meeting_id']}",
                "source": r["kind"],
                "is_real_speech": True,
                "split": sp,
                "history": hist,
                "text": r["text"],
                "label": int(r["label_eot"]),
                "label_eot": int(r["label_eot"]),
                "label_ign": 0,
                "mask_eot": 1,
                "mask_ign": 0,
            })
    print(
        f"Loaded AMI IHM real holds & handoffs (CC-BY-4.0, mask_ign=0): "
        f"train={len(out['train'])} dev_model={len(out['dev_model'])} dev_calib={len(out['dev_calib'])}",
        flush=True,
    )
    return out


def is_clean_ami_third_party(raw_text: str) -> bool:
    """Keep genuine close-mic human-to-human / meeting remarks; drop standalone assistant-style queries."""
    norm = normalize(raw_text)
    if not norm:
        return False
    words = norm.split()
    if len(words) < 2 or len(words) > 28:
        return False
    # Exclude utterances that look like clean standalone assistant requests
    for pref in ASSISTANT_QUERY_PREFIXES:
        if norm.startswith(pref):
            return False
    # Keep conversational backchannels / interjections or utterances with human/meeting markers
    if norm in AMI_BACKCHANNELS:
        return True
    # Never teach IGNORE on pure hesitation ("um uh um uh") or on text we label ACTIVE elsewhere ("he got it")
    if norm in ACTIVE_PHRASE_NORMS or all(w in HESITATION_FILLERS for w in words):
        return False
    if any(w in HUMAN_THIRD_PARTY_MARKERS for w in words):
        return True
    # Also keep mid-length non-question conversational meeting statements (>= 4 words, not ending with '?')
    if len(words) >= 4 and not raw_text.strip().endswith("?"):
        return True
    return False


def harvest_ami_ignore_rows(max_shards: int = 42):
    """
    Harvest close-mic human-to-human third-party speech from `edinburghcstr/ami` (`ihm/train-*.parquet`, CC-BY-4.0).
    Strictly meeting-disjoint into train / dev_model / dev_calib.
    NEVER touches `z_eot` (every row has `label_ign=1, mask_eot=0`).
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = sorted(
        f for f in api.list_repo_files("edinburghcstr/ami", repo_type="dataset")
        if f.startswith("ihm/train-") and f.endswith(".parquet")
    )[:max_shards]
    print(f"Loading AMI IHM third-party speech from {len(files)} train shards (CC-BY-4.0)...", flush=True)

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

    per_split = {"train": [], "dev_model": [], "dev_calib": []}
    for mid, segs in by_meeting.items():
        sp = assign_split(f"ami_ign:{mid}")
        segs.sort(key=lambda x: (x[0], x[1]))
        seen_in_meeting = set()
        for i, (b0, e0, sp0, txt0) in enumerate(segs):
            if not is_clean_ami_third_party(txt0):
                continue
            norm0 = normalize(txt0)
            if norm0 in seen_in_meeting:
                continue
            seen_in_meeting.add(norm0)
            # Optional causal prior meeting turns (for realistic multi-party context)
            ami_hist = []
            for j in range(max(0, i - 4), i):
                bj, ej, spj, txtj = segs[j]
                if ej <= b0 + 0.02 and normalize(txtj):
                    role = "user" if spj == sp0 else "assistant"
                    ami_hist.append({"role": role, "text": txtj})
            per_split[sp].append({
                "uid": f"ami_ign:{mid}:{i}",
                "group": f"ami_ign:{mid}",
                "source": "ami_ihm_third_party",
                "text": txt0,
                "norm": norm0,
                "ami_hist": ami_hist[-MAX_HISTORY_TURNS:],
            })

    print(
        f"AMI IHM third-party candidates ({len(by_meeting)} meetings): "
        f"train={len(per_split['train'])} dev_model={len(per_split['dev_model'])} dev_calib={len(per_split['dev_calib'])}",
        flush=True,
    )
    return per_split


def load_corpus_v4():
    """Load clean commercial-only binary EOT rows from `corpus_v4.jsonl`."""
    if not CORPUS_V4.exists():
        # Clean fallback: import and run build_corpus_v4 from sibling script if needed
        import importlib.util
        v4_script = Path(__file__).resolve().parent / "build_v4_and_train.py"
        if not v4_script.exists():
            raise FileNotFoundError(f"Missing {CORPUS_V4} and fallback {v4_script}")
        spec = importlib.util.spec_from_file_location("build_v4_and_train", str(v4_script))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.build_corpus_v4()

    splits = {"train": [], "dev_model": [], "dev_calib": []}
    with open(CORPUS_V4) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sp = r["split"]
            if sp in splits:
                splits[sp].append(r)
    ami_holds = load_ami_real_holds_text()
    for sp in ("train", "dev_model", "dev_calib"):
        splits[sp].extend(ami_holds.get(sp, []))
    print(f"Loaded corpus_v4 + AMI real holds: train={len(splits['train'])} dev_model={len(splits['dev_model'])} dev_calib={len(splits['dev_calib'])}", flush=True)
    return splits


def build_ignore_subset(
    split_name: str,
    target_ignore_count: int,
    ami_pool: list,
    mw_histories: list,
    clinc_pool: list,
    rng: random.Random,
    forbidden_norms: set,
    target_hist_rate: float = 0.5,
):
    """
    Construct the history-balanced v5.3 IGNORE slice for a split (`train`, `dev_model`, or `dev_calib`),
    sized by `IGNORE_FAMILY_SHARES`:
      - empty / unmistakable Whisper non-speech hallucinations (50% hist==0 / 50% hist>0).
      - everyday & topic-adjacent human-to-human side-talk (50% hist==0 / 50% hist>0).
      - minimal-pair contrastive vocative-wrapped CLINC queries (e.g. "hey {name} <query>", "<query> {term}",
        strictly split-disjoint queries & unseen dev names, 50% hist==0 / 50% hist>0).
      - third-person talk about the assistant (50% hist==0 / 50% hist>0).
      - cold-start personal narrative (strictly hist==0).
      - close-mic human-to-human third-party speech from AMI IHM (meeting-disjoint), whose hist>0 share is
        chosen so the whole slice lands on `target_hist_rate` (the ACTIVE rate) despite the cold-only family.
    Matching the ACTIVE history rate eliminates both the `hist>0 -> IGNORE` and `hist==0 -> IGNORE` shortcuts.
    Every row strictly has `label_ign=1, label_eot=0, mask_eot=0`.
    """
    n_whisper, n_ami, n_voc, n_third, n_cold = (
        max(1, int(round(target_ignore_count * IGNORE_FAMILY_SHARES[family])))
        for family in ("whisper", "ami", "vocative", "third_person_ai", "cold_narrative")
    )
    n_hard = max(1, target_ignore_count - n_whisper - n_ami - n_voc - n_third - n_cold)

    first_names = TRAIN_FIRST_NAMES if split_name == "train" else DEV_FIRST_NAMES
    kinship_terms = TRAIN_KINSHIP_TERMS if split_name == "train" else DEV_KINSHIP_TERMS
    all_names = first_names + kinship_terms

    # Index MultiWOZ histories by topic keyword for topic-matched AMI pairing
    kw_to_hists = defaultdict(list)
    for h in mw_histories:
        for kw in extract_topic_keywords(h):
            kw_to_hists[kw].append(h)

    rows = []

    # 1. Empty / Whisper non-speech hallucinations (exact 50% cold-start / 50% active history)
    for idx in range(n_whisper):
        txt = rng.choice(WHISPER_HALLUCINATIONS)
        hist = rng.choice(mw_histories) if (mw_histories and (idx % 2 == 1)) else []
        rows.append({
            "uid": f"ign_whisper:{split_name}:{idx}",
            "group": f"ign_whisper:{split_name}:{idx}",
            "source": "ignore_whisper_nonspeech",
            "is_real_speech": False,
            "split": split_name,
            "label_ign": 1,
            "label_eot": 0,
            "mask_eot": 0,
            "history": hist,
            "text": txt,
        })

    # 2. Minimal-pair contrastive vocative-wrapped CLINC queries (exact 50% hist==0 / 50% hist>0)
    clinc_cands = [x for x in clinc_pool if x["norm"] not in forbidden_norms]
    rng.shuffle(clinc_cands)
    if clinc_cands:
        for idx in range(n_voc):
            item = clinc_cands[idx % len(clinc_cands)]
            q_text = item["norm"]
            name = rng.choice(first_names)
            term = rng.choice(kinship_terms)
            r_kind = rng.random()
            if r_kind < 0.55:
                txt = rng.choice(VOCATIVE_LEAD_TEMPLATES).format(name=name, q=q_text)
            elif r_kind < 0.85:
                txt = rng.choice(VOCATIVE_TRAIL_TEMPLATES).format(name=name, term=term, q=q_text)
            else:
                txt = rng.choice(VOCATIVE_THIRD_PERSON_TEMPLATES).format(name=name, q=q_text)
            hist = rng.choice(mw_histories) if (mw_histories and (idx % 2 == 1)) else []
            rows.append({
                "uid": f"ign_vocative:{split_name}:{idx}",
                "group": f"ign_vocative:{split_name}:{item['group']}",
                "source": "ignore_vocative_tm_pair",
                "is_real_speech": False,
                "split": split_name,
                "label_ign": 1,
                "label_eot": 0,
                "mask_eot": 0,
                "history": hist,
                "text": txt,
            })

    rows.extend(build_third_person_ai_rows(split_name, n_third, mw_histories, rng, forbidden_norms))
    rows.extend(build_cold_narrative_rows(split_name, n_cold, rng, forbidden_norms))

    # Separate AMI pool into topic-overlapping vs general third-party candidates
    ami_shuffled = [x for x in ami_pool if x["norm"] not in forbidden_norms]
    rng.shuffle(ami_shuffled)

    topic_matched_ami = []
    general_ami = []
    for item in ami_shuffled:
        overlap_kws = [w for w in item["norm"].split() if w in kw_to_hists and w in DOMAIN_TOPIC_WORDS]
        if overlap_kws:
            topic_matched_ami.append((item, overlap_kws))
        else:
            general_ami.append(item)

    # 3. Everyday & topically-adjacent human-to-human side-talk (exact 50% hist==0 / 50% hist>0)
    hard_rows = []
    n_hard_ami_target = min(len(topic_matched_ami), n_hard // 4)
    for idx, (item, kws) in enumerate(topic_matched_ami[:n_hard_ami_target]):
        if idx % 2 == 1:
            kw = rng.choice(kws)
            hist = rng.choice(kw_to_hists[kw])
        else:
            hist = []
        hard_rows.append({
            "uid": f"ign_hard_ami:{split_name}:{item['uid']}",
            "group": item["group"],
            "source": "ignore_hard_topic_ami",
            "is_real_speech": True,
            "split": split_name,
            "label_ign": 1,
            "label_eot": 0,
            "mask_eot": 0,
            "history": hist,
            "text": item["text"],
        })

    n_hard_tpl = n_hard - len(hard_rows)
    hist_with_topics = [(h, extract_topic_keywords(h)) for h in mw_histories]
    hist_with_topics = [(h, kws) for h, kws in hist_with_topics if kws]
    for idx in range(n_hard_tpl):
        use_hist = bool(hist_with_topics) and (idx % 2 == 1)
        if use_hist:
            hist, kws = rng.choice(hist_with_topics)
            topic = rng.choice(kws) if rng.random() < 0.70 else rng.choice(EVERYDAY_SIDE_TALK_TOPICS)
        else:
            hist = []
            topic = rng.choice(EVERYDAY_SIDE_TALK_TOPICS)
        name = rng.choice(all_names)
        trivia = rng.choice(EVERYDAY_TRIVIA_SUBJECTS)
        tpl = rng.choice(HARD_SIDE_TALK_TEMPLATES)
        txt = tpl.format(name=name, topic=topic, trivia=trivia)
        hard_rows.append({
            "uid": f"ign_hard_sidetalk:{split_name}:{idx}",
            "group": f"ign_hard_sidetalk:{split_name}:{idx}",
            "source": "ignore_cold_sidetalk" if not use_hist else "ignore_hard_topic_sidetalk",
            "is_real_speech": False,
            "split": split_name,
            "label_ign": 1,
            "label_eot": 0,
            "mask_eot": 0,
            "history": hist,
            "text": txt,
        })
    rows.extend(hard_rows)

    # 4. Close-mic human-to-human third-party speech from AMI IHM. Its hist>0 count absorbs the imbalance of
    # every other family (cold-only narrative, cold duplicates that train dedup collapses).
    remaining_ami = general_ami + [item for item, _ in topic_matched_ami[n_hard_ami_target:]]
    rng.shuffle(remaining_ami)
    ami_selected = remaining_ami[:n_ami]
    n_warm_other, n_other = history_counts(rows, dedupe=split_name == "train")
    n_warm_ami = round(target_hist_rate * (n_other + len(ami_selected))) - n_warm_other
    for idx, item in enumerate(ami_selected):
        if idx >= n_warm_ami:
            hist = []  # Cold-start ambient human-to-human speech
        elif rng.random() < 0.75 and mw_histories:
            hist = rng.choice(mw_histories)  # Side-talk during active assistant session
        else:
            hist = item["ami_hist"] or (rng.choice(mw_histories) if mw_histories else [])
        rows.append({
            "uid": f"ign_ami:{split_name}:{item['uid']}",
            "group": item["group"],
            "source": "ignore_ami_third_party",
            "is_real_speech": True,
            "split": split_name,
            "label_ign": 1,
            "label_eot": 0,
            "mask_eot": 0,
            "history": hist,
            "text": item["text"],
        })

    return rows


def assemble_stage2_splits(
    v4: dict,
    mw_histories: dict,
    mw_short_replies: dict,
    clinc_splits: dict,
    ami_splits: dict,
    ignore_ratio: float,
) -> dict[str, list[dict]]:
    """
    Assemble the Stage-2 buckets from already-loaded sources (no I/O, deterministic).
    Asserts `|P(hist>0 | ACTIVE) - P(hist>0 | IGNORE)| < 0.08` on every bucket.
    """
    rng = random.Random(2026051)
    dev_real_norms = {
        normalize(r["text"])
        for sp in ("dev_model", "dev_calib")
        for r in v4[sp]
        if normalize(r["text"])
    }
    dev_ami_norms = {
        item["norm"]
        for sp in ("dev_model", "dev_calib")
        for item in ami_splits[sp]
    }
    dev_clinc_norms = {
        item["norm"]
        for sp in ("dev_model", "dev_calib")
        for item in clinc_splits[sp]
    }
    train_forbidden_norms = dev_real_norms | dev_ami_norms | dev_clinc_norms

    def build_active_stage2_rows(
        active_rows,
        split_mw_hists,
        split_mw_shorts,
        split_clinc,
        bucket_name: str,
        split_name: str,
        clinc_cap: int,
        short_cap: int,
        seed_offset: int,
        forbidden_norms: set,
    ):
        """
        Assemble history-balanced ACTIVE rows (`~50% hist==0 / ~50% hist>0`):
          1. `corpus_v4` rows (`mask_eot=1`): attach MultiWOZ history to 40% of >=4-word real-speech rows,
             strip history on 25% of >=4-word MultiWOZ rows.
          2. `clinc/clinc_oos` human assistant queries (`mask_eot=0`): 50% hist==0, 50% hist>0.
          3. MultiWOZ short active confirmations (`mask_eot=0`): real `hist>0` so short replies never get ignored.
        """
        lrng = random.Random(5100 + seed_offset)
        out = []
        swapped = 0
        for r in active_rows:
            hist = [dict(x) for x in r.get("history", [])]
            words = normalize(r["text"]).split()
            if len(words) >= 4:
                if hist and lrng.random() < 0.25:
                    hist = []
                    swapped += 1
                elif not hist and split_mw_hists and lrng.random() < 0.48:
                    hist = lrng.choice(split_mw_hists)
                    swapped += 1
            out.append({
                "uid": r["uid"],
                "group": r["group"],
                "source": r["source"],
                "is_real_speech": bool(r.get("is_real_speech", False)),
                "split": split_name,
                "v5_bucket": bucket_name,
                "label_ign": 0,
                "label_eot": int(r["label"]),
                "mask_eot": 1,
                "mask_ign": int(r.get("mask_ign", 1)),
                "history": hist,
                "text": r["text"],
            })

        clinc_cands = [x for x in split_clinc if x["norm"] not in forbidden_norms]
        lrng.shuffle(clinc_cands)
        for idx, item in enumerate(clinc_cands[:clinc_cap]):
            hist = lrng.choice(split_mw_hists) if (split_mw_hists and (idx % 2 == 1)) else []
            out.append({
                "uid": item["uid"],
                "group": item["group"],
                "source": item["source"],
                "is_real_speech": False,
                "split": split_name,
                "v5_bucket": bucket_name,
                "label_ign": 0,
                "label_eot": 1,
                "mask_eot": 0,
                "history": hist,
                "text": item["text"],
            })

        short_cands = list(split_mw_shorts)
        lrng.shuffle(short_cands)
        for idx, item in enumerate(short_cands[:short_cap]):
            # Strip history on 35% of short confirmations so cold-start short replies
            # ("you got it", "right", "yes please") are never mistaken for IGNORE.
            use_hist = item["history"] if (idx % 10 >= 4) else []
            out.append({
                "uid": item["uid"],
                "group": item["group"],
                "source": "active_multiwoz_short_reply",
                "is_real_speech": False,
                "split": split_name,
                "v5_bucket": bucket_name,
                "label_ign": 0,
                "label_eot": 1,
                "mask_eot": 0,
                "history": use_hist,
                "text": item["text"],
            })

        # Symmetric active 3rd-person name commands (anti-shortcut against "any human name == IGNORE")
        first_names = TRAIN_FIRST_NAMES if split_name == "train" else DEV_FIRST_NAMES
        n_name_cmds = 600 if split_name == "train" else 60
        for idx in range(n_name_cmds):
            nm = lrng.choice(first_names)
            tpl = lrng.choice(ACTIVE_NAME_COMMAND_TEMPLATES)
            hist = lrng.choice(split_mw_hists) if (split_mw_hists and (idx % 2 == 1)) else []
            out.append({
                "uid": f"active_name_cmd:{split_name}:{idx}",
                "group": f"active_name_cmd:{split_name}:{nm}",
                "source": "active_name_mention_cmd",
                "is_real_speech": False,
                "split": split_name,
                "v5_bucket": bucket_name,
                "label_ign": 0,
                "label_eot": 1,
                "mask_eot": 0,
                "history": hist,
                "text": tpl.format(name=nm),
            })

        # Standalone short active acknowledgments balanced 50/50 hist==0 / hist>0
        n_conf = 300 if split_name == "train" else 40
        for idx in range(n_conf):
            phrase = SHORT_ACTIVE_CONFIRMATIONS[idx % len(SHORT_ACTIVE_CONFIRMATIONS)]
            hist = lrng.choice(split_mw_hists) if (split_mw_hists and (idx % 2 == 1)) else []
            out.append({
                "uid": f"active_short_conf:{split_name}:{idx}",
                "group": f"active_short_conf:{split_name}:{idx}",
                "source": "active_short_confirmation",
                "is_real_speech": False,
                "split": split_name,
                "v5_bucket": bucket_name,
                "label_ign": 0,
                "label_eot": 1,
                "mask_eot": 0,
                "history": hist,
                "text": phrase,
            })

        n_new = {"train": (600, 400), "dev_model": (60, 40), "dev_calib": (60, 40)}[split_name]
        holds = build_hesitation_hold_rows(split_name, n_new[0], split_mw_hists, lrng, forbidden_norms)
        replies = build_multiturn_reply_rows(split_name, n_new[1], split_mw_hists, lrng, forbidden_norms)
        for row in holds + replies:
            row["v5_bucket"] = bucket_name
            out.append(row)

        hist_rate = sum(1 for x in out if x["history"]) / max(1, len(out))
        print(
            f"  [{bucket_name}] active={len(out)} (v4={len(active_rows)}, "
            f"clinc={min(len(clinc_cands), clinc_cap)}, short_replies={min(len(short_cands), short_cap)}, "
            f"name_cmds={n_name_cmds}, short_conf={n_conf}, holds={len(holds)}, mt_replies={len(replies)}, swapped={swapped}, hist>0={hist_rate:.1%})",
            flush=True,
        )
        return out

    # Stage-2 train
    active_tr = build_active_stage2_rows(
        v4["train"], mw_histories["train"], mw_short_replies["train"], clinc_splits["train"],
        "stage2_train", "train", clinc_cap=8000, short_cap=3000, seed_offset=1,
        forbidden_norms=train_forbidden_norms,
    )
    n_ign_tr = int(round(len(active_tr) * ignore_ratio / (1.0 - ignore_ratio)))
    ign_tr = build_ignore_subset(
        "train", n_ign_tr, ami_splits["train"], mw_histories["train"], clinc_splits["train"], rng, train_forbidden_norms,
        target_hist_rate=history_rate(active_tr, dedupe=True),
    )
    for r in ign_tr:
        r["v5_bucket"] = "stage2_train"

    seen_tr_keys = set()
    stage2_train = []
    for r in active_tr + ign_tr:
        key = stage2_dedup_key(r)
        if key in seen_tr_keys:
            continue
        seen_tr_keys.add(key)
        stage2_train.append(r)
    rng.shuffle(stage2_train)

    # dev_model_ign
    active_dev_m = build_active_stage2_rows(
        v4["dev_model"], mw_histories["dev_model"], mw_short_replies["dev_model"], clinc_splits["dev_model"],
        "dev_model_ign", "dev_model", clinc_cap=600, short_cap=300, seed_offset=2,
        forbidden_norms=set(),
    )
    n_ign_dev_m = int(round(len(active_dev_m) * ignore_ratio / (1.0 - ignore_ratio)))
    ign_dev_m = build_ignore_subset(
        "dev_model", n_ign_dev_m, ami_splits["dev_model"], mw_histories["dev_model"], clinc_splits["dev_model"], rng, set(),
        target_hist_rate=history_rate(active_dev_m, dedupe=False),
    )
    for r in ign_dev_m:
        r["v5_bucket"] = "dev_model_ign"
    dev_model_ign = active_dev_m + ign_dev_m

    # dev_ign_calib
    active_dev_c = build_active_stage2_rows(
        v4["dev_calib"], mw_histories["dev_calib"], mw_short_replies["dev_calib"], clinc_splits["dev_calib"],
        "dev_ign_calib", "dev_calib", clinc_cap=600, short_cap=300, seed_offset=3,
        forbidden_norms=set(),
    )
    n_ign_dev_c = int(round(len(active_dev_c) * ignore_ratio / (1.0 - ignore_ratio)))
    ign_dev_c = build_ignore_subset(
        "dev_calib", n_ign_dev_c, ami_splits["dev_calib"], mw_histories["dev_calib"], clinc_splits["dev_calib"], rng, set(),
        target_hist_rate=history_rate(active_dev_c, dedupe=False),
    )
    for r in ign_dev_c:
        r["v5_bucket"] = "dev_ign_calib"
    dev_ign_calib = active_dev_c + ign_dev_c

    stage2 = {
        "stage2_train": stage2_train,
        "dev_model_ign": dev_model_ign,
        "dev_ign_calib": dev_ign_calib,
    }
    for name, rows in stage2.items():
        act_rows = [r for r in rows if r["label_ign"] == 0]
        ign_rows = [r for r in rows if r["label_ign"] == 1]
        act_hr = sum(1 for r in act_rows if r["history"]) / max(1, len(act_rows))
        ign_hr = sum(1 for r in ign_rows if r["history"]) / max(1, len(ign_rows))
        src_counts = dict(Counter(r["source"] for r in rows))
        print(
            f"Built {name}: total={len(rows)} ignore={len(ign_rows)} ({len(ign_rows)/max(1,len(rows)):.1%}) "
            f"hist>0_active={act_hr:.1%} hist>0_ignore={ign_hr:.1%} sources={src_counts}",
            flush=True,
        )
        assert abs(act_hr - ign_hr) < 0.08, (
            f"History-length skew detected in {name}: active={act_hr:.1%} vs ignore={ign_hr:.1%}"
        )
    return stage2


def build_corpus_v5(ignore_ratio: float = 0.24, max_ami_shards: int = 42, rebuild: bool = False):
    """
    Build the v5.3 history-balanced 3-class factored corpus (`corpus_v6_3class.jsonl`):
      - `stage1_train` / `dev_model_eot` / `dev_calib_eot`: exact clean `corpus_v4.jsonl` rows
        (100% untouched real-speech `dev_model_eot` and `dev_calib_eot` for drift gating & EOT Platt calibration).
      - `stage2_train` / `dev_model_ign` / `dev_ign_calib`:
        * `corpus_v4.jsonl` active rows (`label_ign=0, mask_eot=1`) with balanced `hist==0` / `hist>0`.
        * `clinc/clinc_oos` (CC-BY-3.0) active assistant queries (`label_ign=0, mask_eot=0`, 50/50 hist).
        * MultiWOZ 2.2 short active replies (`label_ign=0, mask_eot=0`, real `hist>0` confirmations).
        * Hesitation holds (ACTIVE WAIT, `mask_eot=1`) and multi-turn replies (`mask_eot=0`, real `hist>0`).
        * ~24% IGNORE rows (`label_ign=1, mask_eot=0`) matched to the ACTIVE history rate.
      - Asserts `|P(hist>0 | ACTIVE) - P(hist>0 | IGNORE)| < 0.08` on every split BEFORE writing, so a
        skewed corpus is never cached.
    """
    v4 = load_corpus_v4()
    if CORPUS_V5.exists() and not rebuild:
        stage2 = {"stage2_train": [], "dev_model_ign": [], "dev_ign_calib": []}
        with open(CORPUS_V5) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                bucket = r.get("v5_bucket")
                if bucket in stage2:
                    stage2[bucket].append(r)
        if all(len(v) > 0 for v in stage2.values()):
            print(
                f"Reusing cached {CORPUS_V5}: "
                + ", ".join(f"{k}={len(v)}" for k, v in stage2.items()),
                flush=True,
            )
            return v4, stage2

    mw_histories, mw_short_replies = load_multiwoz_histories()
    clinc_splits = load_clinc_active_queries()
    ami_splits = harvest_ami_ignore_rows(max_shards=max_ami_shards)
    stage2 = assemble_stage2_splits(
        v4, mw_histories, mw_short_replies, clinc_splits, ami_splits, ignore_ratio
    )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(CORPUS_V5, "w") as out:
        for bucket in ("stage2_train", "dev_model_ign", "dev_ign_calib"):
            for r in stage2[bucket]:
                out.write(json.dumps(r) + "\n")
    return v4, stage2


# ---------------------------------------------------------------------------
# Datasets & Collation
# ---------------------------------------------------------------------------

def encode_qwen_prompt_ids(tok, history, text: str, max_len: int = MAX_TOKENS, drop_punct: bool = False) -> list[int]:
    prompt = format_qwen_chat_open(history, text, MAX_HISTORY_TURNS, drop_punct=drop_punct)
    ids = tok.encode(prompt, add_special_tokens=False)
    if len(ids) > max_len:
        ids = ids[-max_len:]
    return ids


class Stage1EotDataset:
    def __init__(self, rows, tok, max_len: int = MAX_TOKENS, is_train: bool = False, punct_drop_prob: float = 0.35):
        self.tok = tok
        self.max_len = max_len
        self.is_train = is_train
        self.punct_drop_prob = punct_drop_prob
        self.items = []
        for r in rows:
            ids_raw = encode_qwen_prompt_ids(tok, r.get("history", []), r["text"], max_len, drop_punct=False)
            if not ids_raw:
                continue
            ids_drop = encode_qwen_prompt_ids(tok, r.get("history", []), r["text"], max_len, drop_punct=True) if is_train else None
            if not ids_drop:
                ids_drop = ids_raw
            self.items.append((ids_raw, ids_drop, int(r["label"]), r))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids_raw, ids_drop, y, _ = self.items[i]
        if self.is_train and random.random() < self.punct_drop_prob:
            return ids_drop, y
        return ids_raw, y


def make_stage1_collate(pad_id: int):
    import torch

    def collate(batch):
        mx = max(len(x[0]) for x in batch)
        ids = torch.full((len(batch), mx), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), mx), dtype=torch.long)
        ys = torch.tensor([x[1] for x in batch], dtype=torch.float32)
        for i, (seq, _) in enumerate(batch):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1
        return ids, mask, ys
    return collate


class Stage2FactoredDataset:
    def __init__(self, rows, tok, max_len: int = MAX_TOKENS, is_train: bool = False, punct_drop_prob: float = 0.35):
        self.is_train = is_train
        self.punct_drop_prob = punct_drop_prob
        self.items = []
        for r in rows:
            ids_raw = encode_qwen_prompt_ids(tok, r.get("history", []), r["text"], max_len, drop_punct=False)
            if not ids_raw:
                continue
            ids_drop = encode_qwen_prompt_ids(tok, r.get("history", []), r["text"], max_len, drop_punct=True) if is_train else None
            if not ids_drop:
                ids_drop = ids_raw
            y_ign = float(r.get("y_ign_soft", r["label_ign"]))
            y_eot = float(r.get("y_eot_soft", r["label_eot"]))
            self.items.append([
                ids_raw,
                ids_drop,
                y_ign,
                y_eot,
                int(r["mask_eot"]),
                int(r.get("mask_ign", 1)),
                0.0,
                r,
            ])

    def set_teacher_logits(self, teacher_z_eot: np.ndarray):
        assert len(teacher_z_eot) == len(self.items), (
            f"teacher logits length {len(teacher_z_eot)} != items {len(self.items)}"
        )
        for i, z in enumerate(teacher_z_eot):
            self.items[i][6] = float(z)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids_raw, ids_drop, y_ign, y_eot, m_eot, m_ign, t_eot, _ = self.items[i]
        ids = ids_drop if (self.is_train and random.random() < self.punct_drop_prob) else ids_raw
        return ids, (ids_drop if ids_drop is not None else ids_raw), y_ign, y_eot, m_eot, m_ign, t_eot


def make_stage2_collate(pad_id: int):
    import torch

    def collate(batch):
        mx = max(len(x[0]) for x in batch)
        mx_d = max(len(x[1]) for x in batch)
        ids = torch.full((len(batch), mx), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), mx), dtype=torch.long)
        ids_drop = torch.full((len(batch), mx_d), pad_id, dtype=torch.long)
        mask_drop = torch.zeros((len(batch), mx_d), dtype=torch.long)
        y_ign = torch.tensor([x[2] for x in batch], dtype=torch.float32)
        y_eot = torch.tensor([x[3] for x in batch], dtype=torch.float32)
        m_eot = torch.tensor([x[4] for x in batch], dtype=torch.float32)
        m_ign = torch.tensor([x[5] for x in batch], dtype=torch.float32)
        t_eot = torch.tensor([x[6] for x in batch], dtype=torch.float32)
        for i, (seq, seq_d, _, _, _, _, _) in enumerate(batch):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1
            ids_drop[i, : len(seq_d)] = torch.tensor(seq_d, dtype=torch.long)
            mask_drop[i, : len(seq_d)] = 1
        return ids, mask, ids_drop, mask_drop, y_ign, y_eot, m_eot, m_ign, t_eot
    return collate


# ---------------------------------------------------------------------------
def factored_model_classes() -> tuple[type[nn.Module], type[nn.Module]]:
    """`(FactoredEotModel, OnnxFactoredExportWrapper)`, defined on first use because they subclass `nn.Module`."""
    import torch
    import torch.nn as nn
    from transformers import AutoModel

    class FactoredEotModel(nn.Module):
        def __init__(self, base_id: str, is_causal: bool, use_lora: bool = False, lora_r: int = 32):
            super().__init__()
            self.base_id = base_id
            self.is_causal = is_causal
            kw = {"dtype": torch.float32}
            if is_causal:
                kw["attn_implementation"] = "eager"
            self.enc = AutoModel.from_pretrained(base_id, **kw)
            if use_lora:
                self.attach_lora(lora_r)
            h = self.enc.config.hidden_size
            self.eot_head = nn.Sequential(nn.LayerNorm(h * 2), nn.Dropout(0.1), nn.Linear(h * 2, 1))
            self.ign_head = nn.Sequential(
                nn.LayerNorm(h * 2),
                nn.Dropout(0.1),
                nn.Linear(h * 2, h // 2),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(h // 2, 1),
            )

        def attach_lora(self, lora_r: int):
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_r * 2,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            self.enc = get_peft_model(self.enc, cfg)
            self.enc.print_trainable_parameters()

        def pool(self, input_ids, attention_mask):
            if self.is_causal:
                out = self.enc(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            else:
                out = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            m = attention_mask.unsqueeze(-1).to(out.dtype)
            mean_pool = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            idx = attention_mask.sum(dim=1).clamp(min=1) - 1
            last_pool = out[torch.arange(out.size(0), device=out.device), idx, :]
            return torch.cat([mean_pool, last_pool], dim=-1)

        def forward(self, input_ids, attention_mask):
            feat = self.pool(input_ids, attention_mask)
            z_ign = self.ign_head(feat)  # index 0 = ignore_index
            z_eot = self.eot_head(feat)  # index 1 = respond_index
            return torch.cat([z_ign, z_eot], dim=-1)

    class OnnxFactoredExportWrapper(nn.Module):
        """
        ONNX export wrapper emitting `[batch, 2]` = `[z_ign, z_eot]` under output `"logits"`.
        Matches Rust `LocalOnnxEotDecision` (`pad_to_max_length: false`, batch=1 all-ones mask).
        """
        def __init__(self, model: FactoredEotModel):
            super().__init__()
            self.enc = model.enc
            self.ign_head = model.ign_head
            self.eot_head = model.eot_head
            self.is_causal = model.is_causal

        def forward(self, input_ids, attention_mask):
            if self.is_causal:
                out = self.enc(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            else:
                out = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            m = attention_mask.unsqueeze(-1).to(out.dtype)
            mean_pool = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            last_pool = out[:, -1, :]
            feat = torch.cat([mean_pool, last_pool], dim=-1)
            z_ign = self.ign_head(feat)
            z_eot = self.eot_head(feat)
            return torch.cat([z_ign, z_eot], dim=-1)

    return FactoredEotModel, OnnxFactoredExportWrapper


# ---------------------------------------------------------------------------
# Spec 09 Factored2 Math, Metrics & Convex Platt Calibration
# ---------------------------------------------------------------------------

def sigmoid_np(x):
    import numpy as np

    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_scalar(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def factored2_distribution(
    z_ign: float,
    z_eot: float,
    ignore_temperature: float,
    ignore_bias: float,
    temperature: float,
    eot_bias: float,
    ignore_prior_shift: float = 0.0,
) -> tuple[float, float, float]:
    """Exact bit-for-bit match to `crates/turn-adapters/src/onnx/eot.rs` Format::Factored2."""
    p_ign = sigmoid_scalar(float(z_ign) / ignore_temperature + ignore_bias + ignore_prior_shift)
    p_resp_active = sigmoid_scalar(float(z_eot) / temperature + eot_bias)
    p_resp = (1.0 - p_ign) * p_resp_active
    p_wait = (1.0 - p_ign) * (1.0 - p_resp_active)
    return p_resp, p_wait, p_ign


def binary_metrics_from_logit(z_np, y_np, temp: float = 1.0, bias: float = 0.0):
    import numpy as np

    z = np.asarray(z_np, dtype=np.float64) / float(temp) + float(bias)
    y = np.asarray(y_np, dtype=np.float64)
    p = np.clip(sigmoid_np(z), 1e-7, 1.0 - 1e-7)
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    pred = (p >= 0.5).astype(int)
    yi = y.astype(int)
    acc = float(np.mean(pred == yi))
    neg = yi == 0
    pos = yi == 1
    fpr = float(np.mean(pred[neg] == 1)) if neg.any() else 0.0
    fnr = float(np.mean(pred[pos] == 0)) if pos.any() else 0.0
    return {
        "nll": round(nll, 4),
        "brier": round(brier, 4),
        "acc": round(acc, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
    }


def fit_platt_scaling(z_np, y_np, min_temp: float = 0.35, max_temp: float = 3.5, max_bias: float = 4.0):
    """
    Convex 2D Newton-Raphson Platt calibration minimizing NLL of sigmoid(z / T + b).
    Returns `(T, b)` with strictly positive finite `T` and finite `b`.
    """
    import numpy as np

    z = np.asarray(z_np, dtype=np.float64)
    y = np.asarray(y_np, dtype=np.float64)
    if len(z) == 0 or np.all(y == y[0]):
        return 1.0, 0.0

    # Parameterize linearly as s = a * z + b where a = 1 / T > 0
    a, b = 1.0, 0.0
    reg = 1e-5
    for _ in range(30):
        s = a * z + b
        p = sigmoid_np(s)
        w = np.clip(p * (1.0 - p), 1e-9, None)
        g_a = float(np.mean((p - y) * z)) + reg * (a - 1.0)
        g_b = float(np.mean(p - y)) + reg * b
        h_aa = float(np.mean(w * z * z)) + reg
        h_ab = float(np.mean(w * z))
        h_bb = float(np.mean(w)) + reg
        det = h_aa * h_bb - h_ab * h_ab
        if det <= 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        # Backtracking line search keeping a > 0
        cur_loss = binary_metrics_from_logit(z, y, 1.0 / max(a, 1e-4), b)["nll"]
        step = 1.0
        while step >= 1e-3:
            na = a - step * da
            nb = b - step * db
            if na > (1.0 / max_temp) and na < (1.0 / min_temp) and abs(nb) <= max_bias:
                new_loss = binary_metrics_from_logit(z, y, 1.0 / na, nb)["nll"]
                if new_loss <= cur_loss + 1e-9:
                    a, b = na, nb
                    break
            step *= 0.5
        if abs(da) + abs(db) < 1e-6:
            break

    T = float(np.clip(1.0 / max(a, 1e-4), min_temp, max_temp))
    # Polish bias at clamped T via 1D Newton
    for _ in range(15):
        p = sigmoid_np(z / T + b)
        w = np.clip(p * (1.0 - p), 1e-9, None)
        gb = float(np.mean(p - y)) + reg * b
        hb = float(np.mean(w)) + reg
        step_b = gb / hb
        b = float(np.clip(b - step_b, -max_bias, max_bias))
        if abs(step_b) < 1e-6:
            break

    raw_nll = binary_metrics_from_logit(z, y, 1.0, 0.0)["nll"]
    cal_nll = binary_metrics_from_logit(z, y, T, b)["nll"]
    if not (math.isfinite(T) and T > 0.0 and math.isfinite(b)) or cal_nll > raw_nll + 1e-6:
        return 1.0, 0.0
    return round(T, 6), round(b, 6)


def bernoulli_kl_loss(student_z: torch.Tensor, teacher_z: torch.Tensor) -> torch.Tensor:
    """Exact non-negative KL(Ber(sigmoid(teacher_z)) || Ber(sigmoid(student_z))) per example."""
    import torch
    import torch.nn.functional as F

    p_t = torch.sigmoid(teacher_z).detach()
    p_c = p_t.clamp(1e-6, 1.0 - 1e-6)
    entropy = -(p_c * torch.log(p_c) + (1.0 - p_c) * torch.log(1.0 - p_c))
    ce = F.binary_cross_entropy_with_logits(student_z, p_t, reduction="none")
    return (ce - entropy).clamp(min=0.0)


def eval_eot_head(model: nn.Module, dl: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np
    import torch

    model.eval()
    zs, ys = [], []
    with torch.no_grad():
        for ids, mask, y in dl:
            logits = model(ids.to(get_device()), mask.to(get_device()))
            zs.append(logits[:, 1].cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(zs), np.concatenate(ys)


def eval_ign_head(model: nn.Module, dl: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    import numpy as np
    import torch

    model.eval()
    zs, ys = [], []
    with torch.no_grad():
        for ids, mask, _, _, y_ign, _, _, m_ign, _ in dl:
            logits = model(ids.to(get_device()), mask.to(get_device()))
            keep = m_ign.numpy() > 0.5
            if keep.any():
                zs.append(logits[:, 0].cpu().numpy()[keep])
                ys.append((y_ign.numpy()[keep] >= 0.5).astype(np.float32))
    return np.concatenate(zs), np.concatenate(ys)


def precompute_teacher_z_eot(model: nn.Module, ds: Stage2FactoredDataset, pad_id: int, bs: int = 32) -> np.ndarray:
    """Precompute frozen Stage-1 teacher `z_eot` logits aligned 1:1 with `ds.items`."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    model.eval()
    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=make_stage2_collate(pad_id))
    preds = []
    with torch.no_grad():
        for ids, mask, *_ in dl:
            logits = model(ids.to(get_device()), mask.to(get_device()))
            preds.append(logits[:, 1].cpu().numpy())
    return np.concatenate(preds, axis=0)


# ---------------------------------------------------------------------------
# Spec 09 Manifest v2 & Parity Fixture Schema Self-Validator
# Mirrors crates/turn-adapters/src/onnx/eot.rs::EotManifest::validate()
# and cli/src/verify.rs::ParityEntry
# ---------------------------------------------------------------------------

ALLOWED_MANIFEST_KEYS = {
    "manifest_version", "model_id", "model_version", "license",
    "onnx_file", "onnx_sha256", "tokenizer_file", "models_ignore",
    "format", "respond_index", "wait_index", "ignore_index",
    "ignore_temperature", "eot_bias", "ignore_bias", "ignore_prior_shift",
    "eou_token", "prompt_template", "normalize_text", "add_special_tokens",
    "truncation_side", "max_history_turns", "max_tokens", "pad_to_max_length",
    "pad_token_id", "temperature", "threshold",
}

ALLOWED_PARITY_KEYS = {
    "history", "text", "expected_token_ids", "expected_attention_mask",
    "expected_respond_prob", "expected_wait_prob", "expected_ignore_prob",
    "max_logit_delta", "max_prob_delta",
}


def validate_manifest_v2_factored2(manifest: dict) -> None:
    """Strict Python mirror of `EotManifest::validate()` (`#[serde(deny_unknown_fields)]`)."""
    unknown = set(manifest.keys()) - ALLOWED_MANIFEST_KEYS
    assert not unknown, f"Unknown EotManifest fields: {unknown}"
    assert manifest["manifest_version"] == 2
    for req in ("model_id", "model_version", "license", "onnx_file", "tokenizer_file"):
        assert isinstance(manifest[req], str) and manifest[req].strip(), f"Empty {req}"
    sha = manifest.get("onnx_sha256")
    if sha is not None:
        assert len(sha) == 64 and all(c in "0123456789abcdefABCDEF" for c in sha), "Bad SHA-256"
    assert manifest["models_ignore"] is True
    assert manifest["format"] == "factored_2"
    assert manifest["ignore_index"] == 0
    assert manifest["respond_index"] == 1
    assert manifest.get("wait_index") is None, "factored_2 requires wait_index=None"
    assert manifest["threshold"] == 0.5, "models_ignore=true requires threshold==0.5"
    for pos_t in ("temperature", "ignore_temperature"):
        v = manifest[pos_t]
        assert isinstance(v, (int, float)) and math.isfinite(v) and v > 0.0, f"Bad {pos_t}={v}"
    for b in ("eot_bias", "ignore_bias", "ignore_prior_shift"):
        v = manifest[b]
        assert isinstance(v, (int, float)) and math.isfinite(v), f"Bad {b}={v}"
    assert manifest["prompt_template"] == "qwen_chat"
    assert manifest["normalize_text"] in ("none", "lowercase_strip_punct")
    assert manifest["add_special_tokens"] is False
    assert manifest["truncation_side"] == "left"
    assert manifest["max_tokens"] > 0
    assert manifest["pad_to_max_length"] is False


def validate_parity_entries(entries: list[dict]) -> None:
    """Strict Python mirror of `cli/src/verify.rs::load()` (`#[serde(deny_unknown_fields)]`)."""
    assert len(entries) > 0, "Parity fixture cannot be empty"
    for i, e in enumerate(entries):
        unknown = set(e.keys()) - ALLOWED_PARITY_KEYS
        assert not unknown, f"Entry {i} unknown ParityEntry fields: {unknown}"
        assert isinstance(e["text"], str)
        assert isinstance(e["history"], list)
        for m in e["history"]:
            assert set(m.keys()) == {"role", "text"} and m["role"] in ("user", "assistant")
        assert len(e["expected_token_ids"]) == len(e["expected_attention_mask"]) > 0
        pr, pw, pi = e["expected_respond_prob"], e["expected_wait_prob"], e["expected_ignore_prob"]
        for name, val in (("respond", pr), ("wait", pw), ("ignore", pi)):
            assert isinstance(val, (int, float)) and 0.0 <= val <= 1.0, f"Entry {i} bad {name}={val}"
        assert abs((pr + pw + pi) - 1.0) < 1e-9, f"Entry {i} probs do not sum to 1: {pr+pw+pi}"
        assert math.isfinite(e["max_logit_delta"]) and e["max_logit_delta"] >= 0.0
        assert math.isfinite(e["max_prob_delta"]) and e["max_prob_delta"] >= 0.0


def rust_exact_encode(rust_tok: RustTokenizer, history, text: str, pad_id: int) -> tuple[list[int], list[int]]:
    """Exact mirror of `EotManifest::encode()` in `crates/turn-adapters/src/onnx/eot.rs`."""
    prompt = format_qwen_chat_open(history, text, MAX_HISTORY_TURNS)
    ids = list(rust_tok.encode(prompt, add_special_tokens=False).ids)
    if len(ids) > MAX_TOKENS:
        ids = ids[-MAX_TOKENS:]
    mask = [1] * len(ids)
    if not ids:
        ids = [int(pad_id)]
        mask = [0]
    return ids, mask


# ---------------------------------------------------------------------------
# Two-Stage Training + Q8 ONNX Export + Independent Platt Calibration
# ---------------------------------------------------------------------------

def export_q8_onnx(export_model: nn.Module, q8_path: Path) -> None:
    """
    Export FP32 ONNX and quantize it to `q8_path`, leaving nothing else in the bundle directory.
    Above 2 GB (Qwen2.5-1.5B) torch writes FP32 weights as ~200 external files next to the graph,
    so the FP32 export lives in a temporary directory that is removed as a whole.
    """
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    dummy_ids = torch.ones((1, 24), dtype=torch.long)
    dummy_mask = torch.ones((1, 24), dtype=torch.long)
    with tempfile.TemporaryDirectory(dir=q8_path.parent, prefix=".fp32-") as td:
        fp32_path = Path(td) / "model_fp32.onnx"
        torch.onnx.export(
            export_model,
            (dummy_ids, dummy_mask),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "logits": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
        quantize_dynamic(str(fp32_path), str(q8_path), weight_type=QuantType.QInt8)


def train_and_export_v5(
    name: str,
    base_id: str,
    lic: str,
    is_causal: bool,
    stage1_lr: float,
    stage1_epochs: int,
    stage2_trunk_lr: float,
    stage2_head_lr: float,
    stage2_epochs: int,
    bs: int,
    grad_accum: int,
    use_lora: bool,
    v4_splits: dict,
    v5_splits: dict,
    kl_weight: float = 1.0,
    max_eot_drift: float = 0.015,
    skip_stage1_if_cached: bool = True,
    stage1_ckpt_name: str | None = None,
    ign_invariance_kl: float = 0.0,
):
    import numpy as np
    import onnxruntime as ort
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer as RustTokenizer
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    FactoredEotModel, OnnxFactoredExportWrapper = factored_model_classes()
    t0 = time.perf_counter()
    print(
        f"\n================ V6 FACTORED-3CLASS: {name} ({base_id}, lora={use_lora}, "
        f"bs={bs}x{grad_accum}, kl={kl_weight}, max_drift={max_eot_drift}) ================",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    collate_s1 = make_stage1_collate(pad_id)
    collate_s2 = make_stage2_collate(pad_id)

    ds_s1_tr = Stage1EotDataset(v4_splits["train"], tok, is_train=True)
    ds_dev_eot = Stage1EotDataset(v4_splits["dev_model"], tok)
    dl_s1_tr = DataLoader(ds_s1_tr, batch_size=bs, shuffle=True, collate_fn=collate_s1)
    dl_dev_eot = DataLoader(ds_dev_eot, batch_size=32, shuffle=False, collate_fn=collate_s1)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    stage1_merged_path = CKPT_DIR / f"{stage1_ckpt_name or name}_stage1_merged.pt"

    # ---- STAGE 1: Clean Binary EOT Anchor (or load cached merged Stage-1 checkpoint) ----
    if skip_stage1_if_cached and stage1_merged_path.exists():
        print(f"  [Stage 1] Loading cached merged Stage-1 checkpoint {stage1_merged_path}", flush=True)
        model = FactoredEotModel(base_id, is_causal, use_lora=False).to(get_device())
        model.load_state_dict(torch.load(stage1_merged_path, map_location="cpu"), strict=True)
        model = model.to(get_device())
    else:
        print(f"  [Stage 1] Training clean binary EOT anchor on corpus_v4 ({len(ds_s1_tr)} rows)...", flush=True)
        model = FactoredEotModel(base_id, is_causal, use_lora=use_lora, lora_r=32).to(get_device())
        # Freeze ign_head during Stage 1
        for p in model.ign_head.parameters():
            p.requires_grad = False
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=stage1_lr,
            weight_decay=0.01,
        )
        opt_steps_per_ep = math.ceil(len(dl_s1_tr) / grad_accum)
        total_steps = opt_steps_per_ep * stage1_epochs
        sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.08), total_steps)
        half_step = max(1, len(dl_s1_tr) // 2)

        best_s1_nll = 1e9
        best_s1_state = None

        for ep in range(stage1_epochs):
            model.train()
            loss_sum = 0.0
            opt.zero_grad()
            for step_i, (ids, mask, y) in enumerate(dl_s1_tr, start=1):
                logits = model(ids.to(get_device()), mask.to(get_device()))
                z_eot = logits[:, 1]
                y_smooth = y.to(get_device()) * 0.98 + 0.01
                loss = F.binary_cross_entropy_with_logits(z_eot, y_smooth) / grad_accum
                loss.backward()
                loss_sum += float(loss.item()) * grad_accum
                if step_i % grad_accum == 0 or step_i == len(dl_s1_tr):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                if step_i == half_step or step_i == len(dl_s1_tr):
                    tag = f"{ep + 0.5:.1f}" if step_i == half_step and step_i != len(dl_s1_tr) else f"{ep + 1}.0"
                    dz, dy = eval_eot_head(model, dl_dev_eot)
                    dm = binary_metrics_from_logit(dz, dy)
                    print(f"    S1 ep {tag}/{stage1_epochs} loss={loss_sum/step_i:.4f} real_dev_eot={dm}", flush=True)
                    if dm["nll"] < best_s1_nll:
                        best_s1_nll = dm["nll"]
                        best_s1_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    model.train()

        model.load_state_dict(best_s1_state)
        model = model.to("cpu").eval()
        if use_lora:
            model.enc = model.enc.merge_and_unload()
        model = model.float()
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, stage1_merged_path)
        print(f"  [Stage 1] Saved merged Stage-1 checkpoint -> {stage1_merged_path}", flush=True)
        model = model.to(get_device())

    # Measure exact Stage-1 real-speech dev_model baseline EOT NLL (drift reference)
    s1_dz, s1_dy = eval_eot_head(model, dl_dev_eot)
    s1_dev_metrics = binary_metrics_from_logit(s1_dz, s1_dy)
    stage1_eot_nll = s1_dev_metrics["nll"]
    print(f"  [Stage 1 Anchor] real_dev_eot={s1_dev_metrics} (drift ceiling={stage1_eot_nll + max_eot_drift:.4f})", flush=True)

    # Build Stage-2 datasets and precompute frozen Stage-1 teacher z_eot logits aligned 1:1
    ds_s2_tr = Stage2FactoredDataset(v5_splits["stage2_train"], tok, is_train=True)
    ds_dev_ign = Stage2FactoredDataset(v5_splits["dev_model_ign"], tok)
    print(f"  [Stage 1 Teacher] Caching frozen z_eot teacher logits on {len(ds_s2_tr)} Stage-2 rows...", flush=True)
    teacher_z_eot = precompute_teacher_z_eot(model, ds_s2_tr, pad_id, bs=32)
    ds_s2_tr.set_teacher_logits(teacher_z_eot)
    dl_s2_tr = DataLoader(ds_s2_tr, batch_size=bs, shuffle=True, collate_fn=collate_s2)
    dl_dev_ign = DataLoader(ds_dev_ign, batch_size=32, shuffle=False, collate_fn=collate_s2)

    # ---- STAGE 2A: Frozen-Trunk `ign_head` Warmup & Zero-Drift Baseline ----
    print("  [Stage 2A] Training frozen-trunk ign_head baseline (guaranteed 0.0000 z_eot drift)...", flush=True)
    for p in model.enc.parameters():
        p.requires_grad = False
    for p in model.eot_head.parameters():
        p.requires_grad = False
    for p in model.ign_head.parameters():
        p.requires_grad = True

    opt_2a = torch.optim.AdamW(model.ign_head.parameters(), lr=stage2_head_lr * 2.0, weight_decay=0.01)
    s2a_epochs = 2
    s2a_steps = len(dl_s2_tr) * s2a_epochs
    sched_2a = get_cosine_schedule_with_warmup(opt_2a, int(s2a_steps * 0.08), s2a_steps)

    best_2a_ign_nll = 1e9
    best_2a_ign_state = None
    for ep in range(s2a_epochs):
        model.train()
        model.enc.eval()  # Keep encoder dropout off while frozen
        loss_sum = 0.0
        for step_i, (ids, mask, ids_drop, mask_drop, y_ign, _, _, m_ign, _) in enumerate(dl_s2_tr, start=1):
            y_ign_sm = y_ign.to(get_device()) * 0.98 + 0.01
            m_ign_d = m_ign.to(get_device())
            if ign_invariance_kl > 0.0:
                with torch.no_grad():
                    feat_n = model.pool(ids_drop.to(get_device()), mask_drop.to(get_device()))
                    feat_p = model.pool(ids.to(get_device()), mask.to(get_device()))
                z_ign_n = model.ign_head(feat_n.detach()).squeeze(-1)
                z_ign_p = model.ign_head(feat_p.detach()).squeeze(-1)
                ign_per_row = F.binary_cross_entropy_with_logits(z_ign_n, y_ign_sm, reduction="none")
                inv_per_row = bernoulli_kl_loss(z_ign_p, z_ign_n.detach())
                loss = ((ign_per_row + ign_invariance_kl * inv_per_row) * m_ign_d).sum() / m_ign_d.sum().clamp(min=1.0)
            else:
                with torch.no_grad():
                    feat = model.pool(ids.to(get_device()), mask.to(get_device()))
                z_ign = model.ign_head(feat.detach()).squeeze(-1)
                ign_per_row = F.binary_cross_entropy_with_logits(z_ign, y_ign_sm, reduction="none")
                loss = (ign_per_row * m_ign_d).sum() / m_ign_d.sum().clamp(min=1.0)
            opt_2a.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.ign_head.parameters(), 1.0)
            opt_2a.step()
            sched_2a.step()
            loss_sum += float(loss.item())
        iz, iy = eval_ign_head(model, dl_dev_ign)
        im = binary_metrics_from_logit(iz, iy)
        print(f"    S2A ep {ep+1}/{s2a_epochs} ign_loss={loss_sum/len(dl_s2_tr):.4f} dev_ign={im}", flush=True)
        if im["nll"] < best_2a_ign_nll:
            best_2a_ign_nll = im["nll"]
            best_2a_ign_state = {k: v.detach().cpu().clone() for k, v in model.ign_head.state_dict().items()}

    model.ign_head.load_state_dict(best_2a_ign_state)
    stage2a_combined = best_2a_ign_nll + stage1_eot_nll
    print(
        f"  [Stage 2A Baseline] dev_ign_nll={best_2a_ign_nll:.4f} dev_eot_nll={stage1_eot_nll:.4f} "
        f"combined={stage2a_combined:.4f} drift=0.0000",
        flush=True,
    )
    del opt_2a, sched_2a
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # ---- STAGE 2B: Dedicated Stage-2 LoRA / Low-LR Trunk + KL Anchor (kl_weight=1.0) ----
    print(
        f"  [Stage 2B] Joint adaptation with KL anchor (kl_weight={kl_weight}) & "
        f"strict drift gate (<= {max_eot_drift:.4f})...",
        flush=True,
    )
    if use_lora:
        # Attach a fresh dedicated Stage-2 LoRA (r=16) on top of Stage-1 merged weights
        model.attach_lora(lora_r=16)
        model = model.to(get_device())
        trunk_params = [p for p in model.enc.parameters() if p.requires_grad]
    else:
        for p in model.enc.parameters():
            p.requires_grad = True
        trunk_params = list(model.enc.parameters())

    for p in model.eot_head.parameters():
        p.requires_grad = True
    for p in model.ign_head.parameters():
        p.requires_grad = True

    opt_2b = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": stage2_trunk_lr, "weight_decay": 0.01},
            {"params": list(model.eot_head.parameters()), "lr": stage2_trunk_lr, "weight_decay": 0.01},
            {"params": list(model.ign_head.parameters()), "lr": stage2_head_lr, "weight_decay": 0.01},
        ]
    )
    opt_steps_per_ep = math.ceil(len(dl_s2_tr) / grad_accum)
    total_steps_2b = opt_steps_per_ep * stage2_epochs
    sched_2b = get_cosine_schedule_with_warmup(opt_2b, int(total_steps_2b * 0.10), total_steps_2b)
    half_step_2b = max(1, len(dl_s2_tr) // 2)

    best_2b_combined = stage2a_combined
    best_2b_state = None
    best_2b_meta = None

    for ep in range(stage2_epochs):
        model.train()
        loss_sum = ign_sum = eot_sum = kl_sum = 0.0
        opt_2b.zero_grad()
        for step_i, (ids, mask, ids_drop, mask_drop, y_ign, y_eot, m_eot, m_ign, t_eot) in enumerate(dl_s2_tr, start=1):
            ids_d = ids.to(get_device())
            mask_d = mask.to(get_device())
            y_ign_d = y_ign.to(get_device())
            y_eot_d = y_eot.to(get_device())
            m_eot_d = m_eot.to(get_device())
            m_ign_d = m_ign.to(get_device())
            t_eot_d = t_eot.to(get_device())

            logits = model(ids_d, mask_d)
            z_ign = logits[:, 0]
            z_eot = logits[:, 1]

            # 1. Ignore head BCE strictly masked by mask_ign (0 on AMI real holds/handoffs!)
            # With ign_invariance_kl > 0: supervise z_ign on stripped view (ids_drop) so punctuation/casing
            # cannot act as a shortcut, and KL-tie the punctuated view to stopgrad(stripped view).
            if ign_invariance_kl > 0.0:
                logits_n = model(ids_drop.to(get_device()), mask_drop.to(get_device()))
                z_ign_n = logits_n[:, 0]
                ign_per_row = F.binary_cross_entropy_with_logits(z_ign_n, y_ign_d * 0.98 + 0.01, reduction="none")
                inv_per_row = bernoulli_kl_loss(z_ign, z_ign_n.detach())
                l_ign = ((ign_per_row + ign_invariance_kl * inv_per_row) * m_ign_d).sum() / m_ign_d.sum().clamp(min=1.0)
            else:
                ign_per_row = F.binary_cross_entropy_with_logits(z_ign, y_ign_d * 0.98 + 0.01, reduction="none")
                l_ign = (ign_per_row * m_ign_d).sum() / m_ign_d.sum().clamp(min=1.0)

            # 2. Supervised EOT BCE strictly masked to active rows (`mask_eot = 0` on ALL IGNORE rows!)
            eot_per_row = F.binary_cross_entropy_with_logits(z_eot, y_eot_d * 0.98 + 0.01, reduction="none")
            denom = m_eot_d.sum().clamp(min=1.0)
            l_eot = (eot_per_row * m_eot_d).sum() / denom

            # 3. Exact Bernoulli KL-divergence anchor to frozen Stage-1 z_eot teacher logits
            kl_per_row = bernoulli_kl_loss(z_eot, t_eot_d)
            # Full anchor on active rows + 0.25x stability anchor on IGNORE rows so z_eot never explodes
            kl_weights_row = torch.where(m_eot_d > 0.5, torch.ones_like(m_eot_d), torch.full_like(m_eot_d, 0.25))
            l_kl = (kl_per_row * kl_weights_row).sum() / kl_weights_row.sum().clamp(min=1.0)

            loss = (l_ign + l_eot + kl_weight * l_kl) / grad_accum
            loss.backward()

            loss_sum += float(loss.item()) * grad_accum
            ign_sum += float(l_ign.item())
            eot_sum += float(l_eot.item())
            kl_sum += float(l_kl.item())

            if step_i % grad_accum == 0 or step_i == len(dl_s2_tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_2b.step()
                sched_2b.step()
                opt_2b.zero_grad()
            if step_i % 500 == 0 and torch.backends.mps.is_available():
                torch.mps.empty_cache()

            if step_i == half_step_2b or step_i == len(dl_s2_tr):
                tag = f"{ep + 0.5:.1f}" if step_i == half_step_2b and step_i != len(dl_s2_tr) else f"{ep + 1}.0"
                ez, ey = eval_eot_head(model, dl_dev_eot)
                iz, iy = eval_ign_head(model, dl_dev_ign)
                em = binary_metrics_from_logit(ez, ey)
                im = binary_metrics_from_logit(iz, iy)
                drift = em["nll"] - stage1_eot_nll
                combined = im["nll"] + em["nll"]
                gate_ok = drift <= max_eot_drift
                status = "PASS" if gate_ok else "REJECT_DRIFT"
                print(
                    f"    S2B ep {tag}/{stage2_epochs} loss={loss_sum/step_i:.4f} "
                    f"(ign={ign_sum/step_i:.4f} eot={eot_sum/step_i:.4f} kl={kl_sum/step_i:.4f}) "
                    f"dev_eot={em} (drift={drift:+.4f}) dev_ign={im} combined={combined:.4f} [{status}]",
                    flush=True,
                )
                if gate_ok and combined < best_2b_combined:
                    best_2b_combined = combined
                    best_2b_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_2b_meta = {"tag": tag, "eot": em, "ign": im, "drift": round(drift, 4)}
                model.train()

    # Select winning checkpoint cleanly (Stage 2B if passed gate & improved, else zero-drift Stage 2A)
    if best_2b_state is not None:
        print(f"  [Winner] Stage 2B checkpoint ep {best_2b_meta['tag']} (drift={best_2b_meta['drift']:+.4f}, combined={best_2b_combined:.4f})", flush=True)
        model.load_state_dict(best_2b_state)
        model = model.to("cpu").eval()
        if use_lora:
            model.enc = model.enc.merge_and_unload()
        model = model.float().eval()
    else:
        print(f"  [Winner] Stage 2A zero-drift fallback (drift=0.0000, combined={stage2a_combined:.4f})", flush=True)
        del model
        gc.collect()
        model = FactoredEotModel(base_id, is_causal, use_lora=False)
        model.load_state_dict(torch.load(stage1_merged_path, map_location="cpu"), strict=True)
        model.ign_head.load_state_dict(best_2a_ign_state)
        model = model.float().eval()

    # ---- ONNX FP32 -> Q8 EXPORT ----
    export_model = OnnxFactoredExportWrapper(model).eval()
    out_dir = BUNDLE_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    q8_path = out_dir / "model_q8.onnx"
    tok.save_pretrained(str(out_dir))
    export_q8_onnx(export_model, q8_path)

    # Load Rust-exact tokenizer.json so Q8 calibration & parity fixture are 100% bit-for-bit aligned with Rust!
    rust_tok = RustTokenizer.from_file(str(out_dir / "tokenizer.json"))
    rust_tok.no_truncation()
    rust_tok.no_padding()

    sess = ort.InferenceSession(str(q8_path), providers=["CPUExecutionProvider"])

    def run_q8_one(history, text: str):
        ids, mask = rust_exact_encode(rust_tok, history, text, pad_id)
        arr = np.array([ids], dtype=np.int64)
        msk = np.array([mask], dtype=np.int64)
        lg = sess.run(None, {"input_ids": arr, "attention_mask": msk})[0][0]
        return ids, mask, float(lg[0]), float(lg[1])

    # ---- INDEPENDENT Q8 PLATT CALIBRATION ----
    # 1. Calibrate (T_eot, eot_bias) strictly on untouched real-speech dev_calib
    eot_z, eot_y = [], []
    eot_calib_cache = []
    for r in v4_splits["dev_calib"]:
        ids, mask, z_i, z_e = run_q8_one(r.get("history", []), r["text"])
        eot_z.append(z_e)
        eot_y.append(int(r["label"]))
        eot_calib_cache.append((r, ids, mask, z_i, z_e))
    T_eot, eot_bias = fit_platt_scaling(eot_z, eot_y)
    raw_eot_m = binary_metrics_from_logit(eot_z, eot_y, 1.0, 0.0)
    cal_eot_m = binary_metrics_from_logit(eot_z, eot_y, T_eot, eot_bias)
    print(
        f"  [Q8 Calib EOT (real dev_calib n={len(eot_y)})] "
        f"raw={raw_eot_m} -> T_eot={T_eot:.6f} eot_bias={eot_bias:+.6f} cal={cal_eot_m}",
        flush=True,
    )

    # 2. Calibrate (T_ign, ignore_bias) strictly on meeting-disjoint dev_ign_calib (skip mask_ign==0 rows like AMI holds)
    ign_z, ign_y = [], []
    ign_calib_cache = []
    for r in v5_splits["dev_ign_calib"]:
        if int(r.get("mask_ign", 1)) == 0:
            continue
        ids, mask, z_i, z_e = run_q8_one(r.get("history", []), r["text"])
        ign_z.append(z_i)
        ign_y.append(int(r["label_ign"]))
        ign_calib_cache.append((r, ids, mask, z_i, z_e))
    T_ign, ign_bias = fit_platt_scaling(ign_z, ign_y)
    raw_ign_m = binary_metrics_from_logit(ign_z, ign_y, 1.0, 0.0)
    cal_ign_m = binary_metrics_from_logit(ign_z, ign_y, T_ign, ign_bias)
    print(
        f"  [Q8 Calib IGN (disjoint dev_ign_calib n={len(ign_y)})] "
        f"raw={raw_ign_m} -> T_ign={T_ign:.6f} ign_bias={ign_bias:+.6f} cal={cal_ign_m}",
        flush=True,
    )

    # ---- 3-CLASS GOLDEN PARITY FIXTURE (verified against cli/src/verify.rs) ----
    parity = []

    def add_parity_item(history, text: str, ids, mask, z_i: float, z_e: float, allow_boundary: bool = False):
        p_resp, p_wait, p_ign = factored2_distribution(z_i, z_e, T_ign, ign_bias, T_eot, eot_bias, 0.0)
        if not allow_boundary and abs(p_resp - 0.5) < 0.015:
            return False
        parity.append({
            "history": [{"role": t["role"], "text": t["text"]} for t in history],
            "text": text,
            "expected_token_ids": [int(x) for x in ids],
            "expected_attention_mask": [int(x) for x in mask],
            "expected_respond_prob": p_resp,
            "expected_wait_prob": p_wait,
            "expected_ignore_prob": p_ign,
            "max_logit_delta": 0.15,
            "max_prob_delta": 0.02,
        })
        return True

    # 30 real-speech active entries (15 RESPOND + 15 WAIT)
    pos_added = neg_added = 0
    for r, ids, mask, z_i, z_e in eot_calib_cache:
        lbl = int(r["label"])
        if lbl == 1 and pos_added < 15:
            if add_parity_item(r.get("history", []), r["text"], ids, mask, z_i, z_e):
                pos_added += 1
        elif lbl == 0 and neg_added < 15:
            if add_parity_item(r.get("history", []), r["text"], ids, mask, z_i, z_e):
                neg_added += 1
        if pos_added >= 15 and neg_added >= 15:
            break

    # 20 multi-turn + IGNORE entries from dev_ign_calib (covering AMI, hard topic side-talk, Whisper, decorrelated active)
    ign_added = mt_active_added = 0
    for r, ids, mask, z_i, z_e in ign_calib_cache:
        if r["label_ign"] == 1 and ign_added < 15:
            if add_parity_item(r.get("history", []), r["text"], ids, mask, z_i, z_e):
                ign_added += 1
        elif r["label_ign"] == 0 and r.get("history") and mt_active_added < 5:
            if add_parity_item(r.get("history", []), r["text"], ids, mask, z_i, z_e):
                mt_active_added += 1
        if ign_added >= 15 and mt_active_added >= 5:
            break

    # Explicit edge cases: empty transcript (cold-start & with history), punctuation-only, unicode normalization, merged user turns
    edge_cases = [
        ([], ""),
        ([{"role": "assistant", "text": "What time would you like to book your table?"}], ""),
        ([], "..."),
        ([{"role": "user", "text": "Wait,"}], "don\u2019t go \u2014 I\u2019m still checking"),
        ([{"role": "assistant", "text": "Do you need parking at the hotel?"}], "hey sarah did you want parking too"),
    ]
    for hist, txt in edge_cases:
        ids, mask, z_i, z_e = run_q8_one(hist, txt)
        add_parity_item(hist, txt, ids, mask, z_i, z_e, allow_boundary=True)

    validate_parity_entries(parity)
    (out_dir / "parity_fixture.json").write_text(json.dumps(parity, indent=2))

    # ---- MANIFEST V2 (Spec 09 Factored2 exact schema) ----
    sha = hashlib.sha256(q8_path.read_bytes()).hexdigest()
    manifest = {
        "manifest_version": 2,
        "model_id": name,
        "model_version": "v6-3class-q8",
        "license": lic,
        "onnx_file": "model_q8.onnx",
        "onnx_sha256": sha,
        "tokenizer_file": "tokenizer.json",
        "models_ignore": True,
        "format": "factored_2",
        "respond_index": 1,
        "ignore_index": 0,
        "ignore_temperature": T_ign,
        "eot_bias": eot_bias,
        "ignore_bias": ign_bias,
        "ignore_prior_shift": 0.0,
        "prompt_template": "qwen_chat",
        "normalize_text": "none",
        "add_special_tokens": False,
        "truncation_side": "left",
        "max_history_turns": MAX_HISTORY_TURNS,
        "max_tokens": MAX_TOKENS,
        "pad_to_max_length": False,
        "pad_token_id": int(pad_id),
        "temperature": T_eot,
        "threshold": 0.5,
    }
    validate_manifest_v2_factored2(manifest)
    (out_dir / "eot_manifest.json").write_text(json.dumps(manifest, indent=2))

    sz_mb = q8_path.stat().st_size / (1024 * 1024)
    print(
        f"  EXPORTED {name}: Q8={sz_mb:.1f}MB parity={len(parity)} entries "
        f"manifest_v2=VALID elapsed={time.perf_counter()-t0:.0f}s",
        flush=True,
    )

    del model, export_model, sess
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def check_corpus_vocabulary() -> None:
    """Static invariants of the hand-authored phrase pools and model registry."""
    assert HESITATION_FILLERS == {"hmm", "hm", "uh", "um", "mm", "mhm"}
    assert not HESITATION_FILLERS & {normalize(t) for t in WHISPER_HALLUCINATIONS}, "Hesitation filler labeled IGNORE"
    assert not HESITATION_FILLERS & AMI_BACKCHANNELS, "Hesitation filler kept as AMI backchannel"
    assert {"", "thanks for watching", "applause", "laughter", "cough", "sigh", "music", "beep", "inaudible"} <= set(
        WHISPER_HALLUCINATIONS
    )
    assert not is_clean_ami_third_party("Um, uh, um, uh.")
    assert not is_clean_ami_third_party("He got it.")
    assert is_clean_ami_third_party("We moved the slides around.")

    assert "qwen15b" in MODEL_SPECS
    assert MODEL_SPECS["qwen15b"]["base_id"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert MODEL_SPECS["qwen"]["stage1_ckpt_name"] == "kairos-eot-qwen25-0.5b-v6-stage1", "Stage 1 must be reused"
    names = [str(spec["name"]) for spec in MODEL_SPECS.values()]
    assert len(set(names)) == len(names) and all(("v6" in n or "v7" in n) for n in names)

    assert not set(TRAIN_FIRST_NAMES + TRAIN_KINSHIP_TERMS) & set(DEV_FIRST_NAMES + DEV_KINSHIP_TERMS)
    families = {
        "ACTIVE_HESITATION_HOLDS": ACTIVE_HESITATION_HOLDS,
        "ACTIVE_MULTITURN_REPLIES": ACTIVE_MULTITURN_REPLIES,
        "THIRD_PERSON_AI_SIDE_TALK": THIRD_PERSON_AI_SIDE_TALK,
        "COLD_START_PERSONAL_NARRATIVE": COLD_START_PERSONAL_NARRATIVE,
    }
    for label, pools in families.items():
        by_split = {sp: {normalize(t) for t in split_pool(pools, sp)} for sp in ("train", "dev_model", "dev_calib")}
        assert all(by_split.values()), f"{label} has an empty split"
        assert sum(map(len, by_split.values())) == len(set().union(*by_split.values())), f"{label} leaks across splits"
    for slot, values in NARRATIVE_SLOTS["train"].items():
        assert not set(values) & set(NARRATIVE_SLOTS["dev"][slot]), f"Narrative slot {slot} leaks across splits"


def check_corpus_assembly() -> None:
    """Run the full Stage-2 assembly on small synthetic sources and check every new family and the history balance."""
    splits = ("train", "dev_model", "dev_calib")
    sizes = {"train": 3000, "dev_model": 400, "dev_calib": 400}
    histories = {
        sp: [
            [{"role": "user", "text": f"{sp} trip {i}"}, {"role": "assistant", "text": f"Which hotel for trip {i}?"}]
            for i in range(200)
        ]
        for sp in splits
    }
    v4 = {
        sp: [
            {
                "uid": f"v4:{sp}:{i}", "group": f"v4:{sp}:{i}", "source": "synthetic", "is_real_speech": True,
                "label": i % 2, "history": histories[sp][i % 200] if i % 2 else [],
                "text": f"please reserve table {sp} {i}",
            }
            for i in range(n)
        ]
        for sp, n in sizes.items()
    }
    shorts = {
        sp: [
            {"uid": f"s:{sp}:{i}", "group": f"s:{sp}:{i}", "history": h, "text": f"option {i}"}
            for i, h in enumerate(histories[sp][:50])
        ]
        for sp in splits
    }
    clinc = {
        sp: [
            {
                "uid": f"c:{sp}:{i}", "group": f"c:{sp}:{i}", "source": "active_commercial_query",
                "text": f"what is {sp} balance {i}", "norm": f"what is {sp} balance {i}",
            }
            for i in range(n // 5)
        ]
        for sp, n in sizes.items()
    }
    ami = {
        sp: [
            {
                "uid": f"a:{sp}:{i}", "group": f"a:{sp}", "text": f"we moved {sp} slide {i}",
                "norm": f"we moved {sp} slide {i}", "ami_hist": [],
            }
            for i in range(n)
        ]
        for sp, n in sizes.items()
    }
    # Asserts the ACTIVE vs IGNORE history-rate invariant on every bucket.
    stage2 = assemble_stage2_splits(v4, histories, shorts, clinc, ami, ignore_ratio=0.24)

    # source -> (label_ign, label_eot, mask_eot, expected hist>0 share)
    expected = {
        "active_hesitation_hold": (0, 0, 1, 0.5),
        "active_multiturn_reply": (0, 1, 0, 1.0),
        "ignore_third_person_ai": (1, 0, 0, 0.5),
        "ignore_cold_narrative": (1, 0, 0, 0.0),
    }
    texts: dict[str, dict[str, set[str]]] = {source: {} for source in expected}
    for bucket, rows in stage2.items():
        n_hold, n_reply = (600, 400) if bucket == "stage2_train" else (60, 40)
        for source, (label_ign, label_eot, mask_eot, warm_share) in expected.items():
            fam = [r for r in rows if r["source"] == source]
            assert fam, f"{bucket} has no {source} rows"
            assert {(r["label_ign"], r["label_eot"], r["mask_eot"]) for r in fam} == {(label_ign, label_eot, mask_eot)}
            warm = sum(1 for r in fam if r["history"]) / len(fam)
            assert abs(warm - warm_share) < 0.02, f"{bucket}/{source} hist>0={warm:.1%}"
            assert all(h[-1]["role"] == "assistant" for h in (r["history"] for r in fam) if h)
            texts[source][bucket] = {normalize(r["text"]) for r in fam}
        # Train dedup may drop a few repeated (phrase, history) reply pairs, never holds
        assert sum(r["source"] == "active_hesitation_hold" for r in rows) == n_hold
        assert n_reply * 0.95 <= sum(r["source"] == "active_multiturn_reply" for r in rows) <= n_reply
        ignored = {normalize(r["text"]) for r in rows if r["label_ign"] == 1}
        assert not ignored & (ACTIVE_PHRASE_NORMS | HESITATION_FILLERS), f"{bucket} labels an ACTIVE phrase IGNORE"
        gap = abs(
            history_rate([r for r in rows if r["label_ign"] == 0], dedupe=False)
            - history_rate([r for r in rows if r["label_ign"] == 1], dedupe=False)
        )
        assert gap < 0.02, f"{bucket} history gap {gap:.1%} despite AMI compensation"
    for source, by_bucket in texts.items():
        assert sum(map(len, by_bucket.values())) == len(set().union(*by_bucket.values())), f"{source} leaks across splits"


def check_stdlib_only_imports() -> None:
    """The module must import without any ML package, so nothing third-party may be imported at the top level."""
    third_party = {"huggingface_hub", "numpy", "onnxruntime", "peft", "pyarrow", "tokenizers", "torch", "transformers"}
    imported: set[str] = set()
    for node in ast.parse(Path(__file__).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "json" in imported, "Import scan found nothing"
    assert not imported & third_party, f"Eager ML imports: {sorted(imported & third_party)}"


def run_schema_self_test():
    """Offline self-test validating Manifest v2, Factored2 math, normalize, chat_prompt, and ParityEntry schemas."""
    assert normalize("Wait, don\u2019t go \u2014 yet!") == "wait don't go - yet"
    assert format_qwen_chat_open([], "") == "<|im_start|>user\n"
    assert (
        format_qwen_chat_open([{"role": "assistant", "text": "Hi!"}], "Hello!")
        == "<|im_start|>assistant\nHi!<|im_end|>\n<|im_start|>user\nHello!"
    )
    assert (
        format_qwen_chat_open([{"role": "assistant", "text": "Hi!"}], "Hello!", drop_punct=True)
        == "<|im_start|>assistant\nhi<|im_end|>\n<|im_start|>user\nhello"
    )
    # Exact match to crates/turn-adapters/src/onnx/eot.rs::tests::independent_platt_heads
    pr, pw, pi = factored2_distribution(
        z_ign=2.0, z_eot=8.0, ignore_temperature=2.0, ignore_bias=-2.0,
        temperature=4.0, eot_bias=-1.0, ignore_prior_shift=1.0,
    )
    assert abs(pi - 0.5) < 1e-12
    assert abs((pr / pw) - math.exp(1.0)) < 1e-10
    assert abs((pr + pw + pi) - 1.0) < 1e-12

    sample_manifest = {
        "manifest_version": 2,
        "model_id": "kairos-eot-qwen25-0.5b-v6-stage1",
        "model_version": "v5-3class-q8",
        "license": "apache-2.0",
        "onnx_file": "model_q8.onnx",
        "onnx_sha256": "0" * 64,
        "tokenizer_file": "tokenizer.json",
        "models_ignore": True,
        "format": "factored_2",
        "respond_index": 1,
        "ignore_index": 0,
        "ignore_temperature": 1.15,
        "eot_bias": -0.05,
        "ignore_bias": 0.12,
        "ignore_prior_shift": 0.0,
        "prompt_template": "qwen_chat",
        "normalize_text": "none",
        "add_special_tokens": False,
        "truncation_side": "left",
        "max_history_turns": MAX_HISTORY_TURNS,
        "max_tokens": MAX_TOKENS,
        "pad_to_max_length": False,
        "pad_token_id": 151643,
        "temperature": 1.25,
        "threshold": 0.5,
    }
    validate_manifest_v2_factored2(sample_manifest)
    validate_parity_entries([{
        "history": [{"role": "assistant", "text": "How can I help?"}],
        "text": "",
        "expected_token_ids": [1, 2, 3],
        "expected_attention_mask": [1, 1, 1],
        "expected_respond_prob": pr,
        "expected_wait_prob": pw,
        "expected_ignore_prob": pi,
        "max_logit_delta": 0.15,
        "max_prob_delta": 0.02,
    }])
    check_stdlib_only_imports()
    check_corpus_vocabulary()
    check_corpus_assembly()
    print(
        "SELF-TEST PASSED: Manifest v2 (Factored2), ParityEntry (3-class), normalize(), chat_prompt(), Platt math, "
        "v5.3 phrase families, and synthetic Stage-2 corpus assembly verified."
    )


MODEL_SPECS = {
    "qwen": dict(
        name="kairos-eot-qwen25-0.5b-v6-3class",
        stage1_ckpt_name="kairos-eot-qwen25-0.5b-v6-stage1",
        base_id="Qwen/Qwen2.5-0.5B-Instruct",
        lic="apache-2.0",
        is_causal=True,
        stage1_lr=2e-4,
        stage1_epochs=3,
        stage2_trunk_lr=6e-5,
        stage2_head_lr=2e-4,
        stage2_epochs=2,
        bs=8,
        grad_accum=3,
        use_lora=True,
    ),
    "qwen_v7": dict(
        name="kairos-eot-qwen25-0.5b-v7-3class",
        stage1_ckpt_name="kairos-eot-qwen25-0.5b-v6-stage1",
        base_id="Qwen/Qwen2.5-0.5B-Instruct",
        lic="apache-2.0",
        is_causal=True,
        stage1_lr=2e-4,
        stage1_epochs=3,
        stage2_trunk_lr=6e-5,
        stage2_head_lr=2e-4,
        stage2_epochs=2,
        bs=6,
        grad_accum=4,
        use_lora=True,
    ),
    "modernbert_large_v7": dict(
        name="kairos-eot-modernbert-large-v7-3class",
        stage1_ckpt_name="kairos-eot-modernbert-large-v6-stage1",
        base_id="answerdotai/ModernBERT-large",
        lic="apache-2.0",
        is_causal=False,
        stage1_lr=2e-5,
        stage1_epochs=3,
        stage2_trunk_lr=6e-6,
        stage2_head_lr=2e-4,
        stage2_epochs=2,
        bs=4,
        grad_accum=8,
        use_lora=False,
    ),
    "qwen15b": dict(
        name="kairos-eot-qwen25-1.5b-v6-3class",
        stage1_ckpt_name="kairos-eot-qwen25-1.5b-v5-3class",
        base_id="Qwen/Qwen2.5-1.5B-Instruct",
        lic="apache-2.0",
        is_causal=True,
        stage1_lr=1.5e-4,
        stage1_epochs=3,
        stage2_trunk_lr=4e-5,
        stage2_head_lr=2e-4,
        stage2_epochs=2,
        bs=6,
        grad_accum=4,
        use_lora=True,
    ),
    "modernbert_large": dict(
        name="kairos-eot-modernbert-large-v6-3class",
        stage1_ckpt_name="kairos-eot-modernbert-large-v6-stage1",
        base_id="answerdotai/ModernBERT-large",
        lic="apache-2.0",
        is_causal=False,
        stage1_lr=2e-5,
        stage1_epochs=3,
        stage2_trunk_lr=6e-6,
        stage2_head_lr=2e-4,
        stage2_epochs=2,
        bs=8,
        grad_accum=4,
        use_lora=False,
    ),
    "modernbert": dict(
        name="kairos-eot-modernbert-v6-3class",
        stage1_ckpt_name="kairos-eot-modernbert-v5-3class",
        base_id="answerdotai/ModernBERT-base",
        lic="apache-2.0",
        is_causal=False,
        stage1_lr=3e-5,
        stage1_epochs=3,
        stage2_trunk_lr=8e-6,
        stage2_head_lr=2e-4,
        stage2_epochs=2,
        bs=24,
        grad_accum=1,
        use_lora=False,
    ),
}


def main():
    ap = argparse.ArgumentParser(description="Kairos v5.3 Factored 3-Class (RESPOND/WAIT/IGNORE) Training & Q8 Export")
    ap.add_argument("--models", nargs="+", choices=list(MODEL_SPECS.keys()), default=["qwen", "modernbert"])
    ap.add_argument("--ignore-ratio", type=float, default=0.24)
    ap.add_argument("--ami-shards", type=int, default=42)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--ign-invariance-kl", type=float, default=0.0, help="Paired formatting-invariance KL weight on z_ign (v7 shortcut fix).")
    ap.add_argument("--max-eot-drift", type=float, default=0.015)
    ap.add_argument("--rebuild-corpus", action="store_true")
    ap.add_argument("--build-corpus-only", action="store_true", help="Build and validate corpus_v6_3class.jsonl without training.")
    ap.add_argument("--no-stage1-cache", action="store_true")
    ap.add_argument("--self-test", action="store_true", help="Run offline Manifest v2 & Parity schema self-test and exit.")
    args = ap.parse_args()

    if args.self_test:
        run_schema_self_test()
        return

    def apply_qwen14b_teacher_scores(v5_splits: dict) -> dict:
        tpath = DATA_DIR / "teacher_scores_v6.jsonl"
        if not tpath.exists():
            return v5_splits
        scores = {}
        with open(tpath, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                scores[obj["uid"]] = obj
        kept, purged, softened = 0, 0, 0
        new_train = []
        for r in v5_splits["stage2_train"]:
            sc = scores.get(r.get("uid"))
            if sc is not None and int(r.get("mask_ign", 1)) == 1:
                p_ign = float(sc["p_ign"])
                if r["label_ign"] == 1 and p_ign < 0.20:
                    purged += 1
                    continue
                if r["label_ign"] == 0 and p_ign > 0.85:
                    purged += 1
                    continue
                r = dict(r)
                r["y_ign_soft"] = 0.70 * float(r["label_ign"]) + 0.30 * p_ign
                softened += 1
            new_train.append(r)
            kept += 1
        print(f"  [Qwen2.5-14B Teacher Filter] kept={kept} purged_collisions={purged} softened={softened}", flush=True)
        out_sp = dict(v5_splits)
        out_sp["stage2_train"] = new_train
        return out_sp

    v4_splits, v5_splits = build_corpus_v5(
        ignore_ratio=args.ignore_ratio,
        max_ami_shards=args.ami_shards,
        rebuild=args.rebuild_corpus,
    )
    v5_splits = apply_qwen14b_teacher_scores(v5_splits)
    if args.build_corpus_only:
        return
    for key in args.models:
        spec = MODEL_SPECS[key]
        train_and_export_v5(
            **spec,
            v4_splits=v4_splits,
            v5_splits=v5_splits,
            kl_weight=args.kl_weight,
            max_eot_drift=args.max_eot_drift,
            skip_stage1_if_cached=not args.no_stage1_cache,
            ign_invariance_kl=args.ign_invariance_kl,
        )


if __name__ == "__main__":
    main()
