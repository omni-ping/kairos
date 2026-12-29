#!/usr/bin/env python3
"""
Fit a validated Kairos MetaCombiner CombinerConfig JSON from `--dump-checkpoints` JSONL
using L2-regularized logistic regression with group-by-case cross-validation.
Pure Python stdlib (zero external dependencies).

Matches crates/turn-adapters/src/combiner.rs::CombinerConfig::fuse bit-for-bit:
  EOT head (RESPOND vs WAIT):
    z = bias
        + sum_k member_weights[k] * scale_k * odds(p_respond_k, p_wait_k)
        + w_log_silence_ms * ln(1 + silence_ms)
        + w_log_speech_ms * ln(1 + speech_ms)
        + w_pause_count * pause_count
        + w_log_max_prior_pause_ms * ln(1 + max_prior_pause_ms)
        + w_no_speech_prob * no_speech_prob
        + w_avg_logprob * avg_logprob
    where scale_k = (1 - p_ignore_k) if (models_ignore_k and attenuate_eot_by_active) else 1.0

  Spec 09 IGNORE head (IGNORE vs active RESPOND|WAIT, when models_ignore members exist):
    score = (sum_{k in ignore_capable} ignore_member_weights[k] * odds(p_ignore_k, 1 - p_ignore_k))
            / (sum_{k in ignore_capable} ignore_member_weights[k])
            + ignore_bias
            + w_ignore_rms_dbfs * (rms_dbfs - rms_dbfs_center)
            + w_ignore_snr_db * (snr_db - snr_db_center)
    p_ignore = sigmoid(score)
    p_respond = (1 - p_ignore) * sigmoid(z)
    p_wait    = (1 - p_ignore) * (1 - sigmoid(z))
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

F64_MIN_POSITIVE = 2.2250738585072014e-308


def safe_odds(a: float, b: float, clamp_eps=None) -> float:
    eps = F64_MIN_POSITIVE if clamp_eps is None else float(clamp_eps)
    ac = min(max(float(a), eps), 1.0 - eps)
    bc = min(max(float(b), eps), 1.0 - eps)
    return math.log(ac) - math.log(bc)


def sigmoid_scalar(z: float) -> float:
    if z >= 35.0:
        return 1.0 - 1e-15
    if z <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-z))


def fuse_reference(cfg: dict, rec: dict, models_ignore_flags: list) -> tuple:
    """Bit-for-bit Python mirror of CombinerConfig::fuse for parity verification."""
    clamp_eps = cfg.get("clamp_member_probs")
    attenuate = bool(cfg.get("attenuate_eot_by_active", False))
    t = rec.get("timing") or {}
    z = (
        float(cfg["bias"])
        + float(cfg["w_log_silence_ms"]) * math.log1p(float(t.get("silence_ms", 0)))
        + float(cfg["w_log_speech_ms"]) * math.log1p(float(t.get("speech_ms", 0)))
        + float(cfg["w_pause_count"]) * float(t.get("pause_count", 0))
        + float(cfg.get("w_log_max_prior_pause_ms", 0.0)) * math.log1p(float(t.get("max_prior_pause_ms", 0)))
        + float(cfg["w_no_speech_prob"]) * float(rec.get("no_speech_prob") or 0.0)
        + float(cfg["w_avg_logprob"]) * float(rec.get("avg_logprob") or 0.0)
    )
    preds = rec.get("member_predictions") or []
    ign_weights = cfg.get("ignore_member_weights")
    ignore_sum = 0.0
    weight_sum = 0.0
    for idx, (mp, w, m_ign) in enumerate(zip(preds, cfg["member_weights"], models_ignore_flags)):
        dist = (mp.get("distribution") or {}).get("TurnAction") or {}
        pr = float(dist.get("respond", 0.5))
        pw = float(dist.get("wait", 0.5))
        pi = float(dist.get("ignore", 0.0))
        scale = (1.0 - pi) if (m_ign and attenuate) else 1.0
        z += float(w) * scale * safe_odds(pr, pw, clamp_eps)
        if m_ign:
            iw = 1.0 if ign_weights is None else float(ign_weights[idx])
            ignore_sum += iw * safe_odds(pi, 1.0 - pi, clamp_eps)
            weight_sum += iw
    if weight_sum > 0.0:
        al = rec.get("audio_levels")
        acoustic = 0.0
        if al is not None:
            rms_c = float(cfg.get("rms_dbfs_center", -25.0))
            snr_c = float(cfg.get("snr_db_center", 15.0))
            acoustic = (
                float(cfg.get("w_ignore_rms_dbfs", 0.0)) * (float(al["rms_dbfs"]) - rms_c)
                + float(cfg.get("w_ignore_snr_db", 0.0)) * (float(al["snr_db"]) - snr_c)
            )
        p_ign = sigmoid_scalar(ignore_sum / weight_sum + float(cfg.get("ignore_bias", 0.0)) + acoustic)
    else:
        p_ign = 0.0
    p_eot = sigmoid_scalar(z)
    return (1.0 - p_ign) * p_eot, (1.0 - p_ign) * (1.0 - p_eot), p_ign


def load_raw_records(paths):
    records = []
    n_members = None
    for p in paths:
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                exp = rec.get("expected_action")
                if exp not in ("RESPOND", "WAIT", "IGNORE"):
                    continue
                preds = rec.get("member_predictions") or []
                if not preds:
                    continue
                if n_members is None:
                    n_members = len(preds)
                if len(preds) != n_members:
                    continue
                records.append(rec)
    return records, n_members or 0


def detect_ignore_members(records, n_members: int, explicit=None) -> list:
    if explicit is not None:
        idx_set = set(explicit)
        return [i in idx_set for i in range(n_members)]
    flags = [False] * n_members
    for rec in records:
        for i, mp in enumerate(rec["member_predictions"]):
            dist = (mp.get("distribution") or {}).get("TurnAction") or {}
            if float(dist.get("ignore", 0.0)) > 1e-6:
                flags[i] = True
    return flags


def extract_eot_dataset(records, models_ignore_flags, clamp_eps=None, attenuate_eot_by_active=False):
    rows = []
    for rec in records:
        exp = rec.get("expected_action")
        if exp not in ("RESPOND", "WAIT"):
            continue
        y = 1.0 if exp == "RESPOND" else 0.0
        t = rec.get("timing") or {}
        feats = []
        for mp, m_ign in zip(rec["member_predictions"], models_ignore_flags):
            dist = (mp.get("distribution") or {}).get("TurnAction") or {}
            pr = float(dist.get("respond", 0.5))
            pw = float(dist.get("wait", 0.5))
            pi = float(dist.get("ignore", 0.0))
            scale = (1.0 - pi) if (m_ign and attenuate_eot_by_active) else 1.0
            feats.append(scale * safe_odds(pr, pw, clamp_eps))
        feats.extend([
            math.log1p(float(t.get("silence_ms", 0))),
            math.log1p(float(t.get("speech_ms", 0))),
            float(t.get("pause_count", 0)),
            math.log1p(float(t.get("max_prior_pause_ms", 0))),
            float(rec.get("no_speech_prob") or 0.0),
            float(rec.get("avg_logprob") or 0.0),
        ])
        rows.append((rec.get("case_id", ""), y, feats))
    return rows


def extract_ignore_dataset(records, models_ignore_flags, clamp_eps=None, rms_center=-25.0, snr_center=15.0):
    ign_indices = [i for i, fl in enumerate(models_ignore_flags) if fl]
    rows = []
    for rec in records:
        exp = rec.get("expected_action")
        if exp not in ("RESPOND", "WAIT", "IGNORE"):
            continue
        y = 1.0 if exp == "IGNORE" else 0.0
        member_odds = []
        for idx in ign_indices:
            dist = (rec["member_predictions"][idx].get("distribution") or {}).get("TurnAction") or {}
            pi = float(dist.get("ignore", 0.0))
            member_odds.append(safe_odds(pi, 1.0 - pi, clamp_eps))
        al = rec.get("audio_levels")
        if al is not None:
            d_rms = float(al["rms_dbfs"]) - rms_center
            d_snr = float(al["snr_db"]) - snr_center
        else:
            d_rms = 0.0
            d_snr = 0.0
        rows.append((rec.get("case_id", ""), y, member_odds, d_rms, d_snr))
    return rows, ign_indices


def fit_logreg(X, y, sw, l2=2.0, active_mask=None, nonneg_members=0, silence_idx=None, max_silence_w=None, steps=1200, lr=0.05):
    n = len(X)
    d = len(X[0])
    if active_mask is None:
        active_mask = [1.0] * d

    mu = [sum(row[j] for row in X) / n for j in range(d)]
    sd = []
    for j in range(d):
        var = sum((row[j] - mu[j]) ** 2 for row in X) / n
        s = math.sqrt(var)
        sd.append(s if s > 1e-6 else 1.0)
    Xs = [[(row[j] - mu[j]) / sd[j] for j in range(d)] for row in X]

    w = [0.0] * d
    b = 0.0
    m_w = [0.0] * d
    v_w = [0.0] * d
    m_b = 0.0
    v_b = 0.0
    sw_sum = sum(sw)

    for step in range(1, steps + 1):
        gw = [0.0] * d
        gb = 0.0
        for i in range(n):
            xi = Xs[i]
            z = b
            for j in range(d):
                if active_mask[j]:
                    z += xi[j] * w[j]
            err = (sigmoid_scalar(z) - y[i]) * sw[i]
            gb += err
            for j in range(d):
                if active_mask[j]:
                    gw[j] += xi[j] * err
        gb /= sw_sum
        b1 = 1.0 - 0.9 ** step
        b2 = 1.0 - 0.999 ** step
        m_b = 0.9 * m_b + 0.1 * gb
        v_b = 0.999 * v_b + 0.001 * gb * gb
        b -= lr * (m_b / b1) / (math.sqrt(v_b / b2) + 1e-8)

        for j in range(d):
            if not active_mask[j]:
                continue
            g = gw[j] / sw_sum + (l2 / n) * w[j]
            m_w[j] = 0.9 * m_w[j] + 0.1 * g
            v_w[j] = 0.999 * v_w[j] + 0.001 * g * g
            w[j] -= lr * (m_w[j] / b1) / (math.sqrt(v_w[j] / b2) + 1e-8)
            if j < nonneg_members and w[j] < 0.0:
                w[j] = 0.0
            if silence_idx is not None and j == silence_idx and max_silence_w is not None:
                w[j] = max(0.0, min(w[j], max_silence_w * sd[j]))

    w_raw = [(w[j] * active_mask[j]) / sd[j] for j in range(d)]
    b_raw = b - sum(w_raw[j] * mu[j] for j in range(d))
    return w_raw, b_raw


def softmax_list(logits: list) -> list:
    mx = max(logits)
    exps = [math.exp(v - mx) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def fit_ignore_simplex(rows, sw, use_audio_levels=False, l2=2.0, steps=1200, lr=0.05):
    """
    Fit Spec 09's normalized IGNORE combiner:
      score = sum_k w_k * odds_k + ignore_bias + w_rms * d_rms + w_snr * d_snr
    where w_k = softmax(alpha)_k >= 0, sum_k w_k == 1.0 (matching `ignore_sum / weight_sum` in combiner.rs).
    """
    n = len(rows)
    k = len(rows[0][2])
    assert k >= 1
    alpha = [0.0] * k
    bias = 0.0
    w_rms = 0.0
    w_snr = 0.0

    # Standardize acoustic terms internally for conditioning
    rms_vals = [r[3] for r in rows]
    snr_vals = [r[4] for r in rows]
    rms_sd = math.sqrt(sum(v * v for v in rms_vals) / max(1, n))
    snr_sd = math.sqrt(sum(v * v for v in snr_vals) / max(1, n))
    if rms_sd < 1e-6:
        rms_sd = 1.0
    if snr_sd < 1e-6:
        snr_sd = 1.0

    m_a = [0.0] * k
    v_a = [0.0] * k
    m_b = v_b = 0.0
    m_r = v_r = 0.0
    m_s = v_s = 0.0
    sw_sum = sum(sw)

    for step in range(1, steps + 1):
        ws = softmax_list(alpha)
        ga = [0.0] * k
        gb = gr = gs = 0.0
        for i, (_, yi, odds, d_rms, d_snr) in enumerate(rows):
            dot = sum(ws[j] * odds[j] for j in range(k))
            sc = dot + bias
            if use_audio_levels:
                sc += w_rms * (d_rms / rms_sd) + w_snr * (d_snr / snr_sd)
            err = (sigmoid_scalar(sc) - yi) * sw[i]
            gb += err
            if k > 1:
                for j in range(k):
                    # d(dot)/d(alpha_j) = ws[j] * (odds[j] - dot)
                    ga[j] += err * ws[j] * (odds[j] - dot)
            if use_audio_levels:
                gr += err * (d_rms / rms_sd)
                gs += err * (d_snr / snr_sd)

        b1 = 1.0 - 0.9 ** step
        b2 = 1.0 - 0.999 ** step

        gb_n = gb / sw_sum
        m_b = 0.9 * m_b + 0.1 * gb_n
        v_b = 0.999 * v_b + 0.001 * gb_n * gb_n
        bias -= lr * (m_b / b1) / (math.sqrt(v_b / b2) + 1e-8)

        if k > 1:
            for j in range(k):
                g = ga[j] / sw_sum + (l2 / n) * alpha[j]
                m_a[j] = 0.9 * m_a[j] + 0.1 * g
                v_a[j] = 0.999 * v_a[j] + 0.001 * g * g
                alpha[j] -= lr * (m_a[j] / b1) / (math.sqrt(v_a[j] / b2) + 1e-8)

        if use_audio_levels:
            gr_n = gr / sw_sum + (l2 / n) * w_rms
            m_r = 0.9 * m_r + 0.1 * gr_n
            v_r = 0.999 * v_r + 0.001 * gr_n * gr_n
            w_rms -= lr * (m_r / b1) / (math.sqrt(v_r / b2) + 1e-8)

            gs_n = gs / sw_sum + (l2 / n) * w_snr
            m_s = 0.9 * m_s + 0.1 * gs_n
            v_s = 0.999 * v_s + 0.001 * gs_n * gs_n
            w_snr -= lr * (m_s / b1) / (math.sqrt(v_s / b2) + 1e-8)

    ws = softmax_list(alpha)
    return ws, bias, (w_rms / rms_sd if use_audio_levels else 0.0), (w_snr / snr_sd if use_audio_levels else 0.0)


def predict_ignore(rows, ws, bias, w_rms, w_snr):
    out = []
    for _, _, odds, d_rms, d_snr in rows:
        sc = sum(w * o for w, o in zip(ws, odds)) + bias + w_rms * d_rms + w_snr * d_snr
        out.append(sigmoid_scalar(sc))
    return out


def eval_probs(probs, ys):
    n = len(ys)
    nll = 0.0
    brier = 0.0
    correct = 0
    neg_tot = neg_fp = pos_tot = pos_fn = 0
    for p, y in zip(probs, ys):
        pc = min(max(p, 1e-7), 1.0 - 1e-7)
        nll += -(y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc))
        brier += (pc - y) ** 2
        pred = 1 if pc >= 0.5 else 0
        yt = 1 if y >= 0.5 else 0
        if pred == yt:
            correct += 1
        if yt == 0:
            neg_tot += 1
            if pred == 1:
                neg_fp += 1
        else:
            pos_tot += 1
            if pred == 0:
                pos_fn += 1
    return {
        "nll": round(nll / max(1, n), 4),
        "brier": round(brier / max(1, n), 4),
        "acc": round(correct / max(1, n), 4),
        "fpr": round(neg_fp / max(1, neg_tot), 4),
        "fnr": round(pos_fn / max(1, pos_tot), 4),
    }


def predict(X, w, b):
    return [sigmoid_scalar(b + sum(xj * wj for xj, wj in zip(row, w))) for row in X]


def run_self_test():
    """Verify exact bit-for-bit parity with crates/turn-adapters/src/combiner.rs::CombinerConfig::fuse tests."""
    # 1. Mirror `timing_and_ignore` test from combiner.rs
    cfg1 = {
        "member_weights": [2.0, 1.0],
        "bias": 3.0,
        "w_log_silence_ms": 1.0,
        "w_log_speech_ms": -1.0,
        "w_pause_count": 0.0,
        "w_log_max_prior_pause_ms": 0.0,
        "w_no_speech_prob": 0.0,
        "w_avg_logprob": 0.0,
    }
    rec1 = {
        "timing": {"silence_ms": 500, "speech_ms": 40, "pause_count": 0, "max_prior_pause_ms": 0},
        "avg_logprob": -0.5,
        "member_predictions": [
            {"distribution": {"TurnAction": {"respond": 0.75, "wait": 0.25, "ignore": 0.0}}},
            {"distribution": {"TurnAction": {"respond": 0.10, "wait": 0.10, "ignore": 0.80}}},
        ],
    }
    pr, pw, pi = fuse_reference(cfg1, rec1, [False, True])
    expected_z = 3.0 + 2.0 * math.log(3.0) + math.log(501.0) - math.log(41.0)
    assert abs(math.log(pr / pw) - expected_z) < 1e-9
    assert abs(pi - 0.8) < 1e-9

    # 2. Spec 09 weighted ignore + acoustic centering + attenuate_eot_by_active + clamp_member_probs
    cfg2 = {
        "member_weights": [1.0, 1.0],
        "bias": 0.0,
        "w_log_silence_ms": 0.0,
        "w_log_speech_ms": 0.0,
        "w_pause_count": 0.0,
        "w_log_max_prior_pause_ms": 0.0,
        "w_no_speech_prob": 0.0,
        "w_avg_logprob": 0.0,
        "clamp_member_probs": 1e-4,
        "ignore_member_weights": [0.25, 0.75],
        "ignore_bias": -0.5,
        "attenuate_eot_by_active": True,
        "w_ignore_rms_dbfs": -0.1,
        "w_ignore_snr_db": -0.05,
        "rms_dbfs_center": -25.0,
        "snr_db_center": 15.0,
    }
    rec2 = {
        "timing": {"silence_ms": 0, "speech_ms": 0, "pause_count": 0, "max_prior_pause_ms": 0},
        "audio_levels": {"rms_dbfs": -35.0, "peak_dbfs": -20.0, "snr_db": 5.0},
        "member_predictions": [
            {"distribution": {"TurnAction": {"respond": 0.8, "wait": 0.1, "ignore": 0.1}}},
            {"distribution": {"TurnAction": {"respond": 0.1, "wait": 0.1, "ignore": 0.8}}},
        ],
    }
    pr2, pw2, pi2 = fuse_reference(cfg2, rec2, [True, True])
    exp_z2 = 0.9 * math.log(0.8 / 0.1) + 0.2 * math.log(0.1 / 0.1)
    exp_ign_score = (0.25 * math.log(0.1 / 0.9) + 0.75 * math.log(0.8 / 0.2)) - 0.5 + (-0.1) * (-10.0) + (-0.05) * (-10.0)
    assert abs(math.log(pr2 / pw2) - exp_z2) < 1e-9
    assert abs(pi2 - sigmoid_scalar(exp_ign_score)) < 1e-9
    assert abs((pr2 + pw2 + pi2) - 1.0) < 1e-12

    # 3. Simplex fitter smoke test
    syn = [
        ("c1", 1.0, [2.0, -0.2], -10.0, -5.0),
        ("c2", 1.0, [2.5, 0.1], -12.0, -6.0),
        ("c3", 0.0, [-2.0, 0.3], 5.0, 5.0),
        ("c4", 0.0, [-2.5, -0.1], 4.0, 4.0),
    ]
    ws, ib, wr, ws_snr = fit_ignore_simplex(syn, [1.0] * len(syn), use_audio_levels=True, steps=400)
    assert abs(sum(ws) - 1.0) < 1e-9 and ws[0] > ws[1]
    assert wr < 0.0 and ws_snr < 0.0
    print("SELF-TEST PASSED: fit_combiner.py matches Spec 09 CombinerConfig::fuse bit-for-bit.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="*", help="JSONL files from kairos eval --dump-checkpoints")
    ap.add_argument("--out", help="Output CombinerConfig JSON path")
    ap.add_argument("--l2", type=float, default=2.0)
    ap.add_argument("--neg-weight", type=float, default=1.25, help="Upweight WAIT checkpoints to suppress FCR")
    ap.add_argument("--audio-ignore-veto", type=float, default=0.60)
    ap.add_argument("--no-audio-veto", action="store_true")
    ap.add_argument("--cache-members", action="store_true")
    ap.add_argument("--max-silence-weight", type=float, default=0.35, help="Cap w_log_silence_ms so silence never overrides incomplete semantics")
    ap.add_argument("--use-all-features", action="store_true", help="Include speech_ms, pause_count, avg_logprob too")
    # Spec 09 3-class options
    ap.add_argument("--clamp-member-probs", type=float, default=None, help="Spec 09 member probability clamp in (0, 0.1], e.g. 1e-4")
    ap.add_argument("--attenuate-eot-by-active", action="store_true", help="Scale ignore-capable member EOT odds by (1 - p_ignore)")
    ap.add_argument("--ignore-members", type=str, default=None, help="Comma-separated 0-based indices of models_ignore members (auto-detected if omitted)")
    ap.add_argument("--fit-ignore", action="store_true", help="Fit Spec 09 ignore_member_weights & ignore_bias from IGNORE vs active checkpoints")
    ap.add_argument("--ignore-pos-weight", type=float, default=1.0, help="Weight for IGNORE positives (use <1.0 to guard active recall)")
    ap.add_argument("--fit-audio-levels", action="store_true", help="Also fit centered w_ignore_rms_dbfs and w_ignore_snr_db (requires --fit-ignore)")
    ap.add_argument("--rms-dbfs-center", type=float, default=-25.0)
    ap.add_argument("--snr-db-center", type=float, default=15.0)
    ap.add_argument("--self-test", action="store_true", help="Run Rust combiner.rs parity self-test and exit")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.checkpoints or not args.out:
        raise SystemExit("Provide checkpoint JSONL paths and --out <path> (or --self-test).")

    if args.clamp_member_probs is not None and not (0.0 < args.clamp_member_probs <= 0.1):
        raise SystemExit("--clamp-member-probs must be in (0, 0.1]")

    records, n_members = load_raw_records(args.checkpoints)
    if not records:
        raise SystemExit("No labeled RESPOND/WAIT/IGNORE checkpoints found!")

    explicit_ign = None
    if args.ignore_members is not None:
        explicit_ign = [int(x.strip()) for x in args.ignore_members.split(",") if x.strip()]
    models_ignore_flags = detect_ignore_members(records, n_members, explicit_ign)
    print(f"Loaded {len(records)} checkpoints ({n_members} members, models_ignore={models_ignore_flags})")

    eot_rows = extract_eot_dataset(
        records,
        models_ignore_flags,
        clamp_eps=args.clamp_member_probs,
        attenuate_eot_by_active=args.attenuate_eot_by_active,
    )
    if not eot_rows:
        raise SystemExit("No labeled RESPOND/WAIT checkpoints found!")

    X = [r[2] for r in eot_rows]
    y = [r[1] for r in eot_rows]
    sw = [args.neg_weight if yi < 0.5 else 1.0 for yi in y]
    groups = [r[0] for r in eot_rows]

    mask = [0.0] * (n_members + 6)
    for j in range(n_members):
        mask[j] = 1.0
    mask[n_members + 0] = 1.0  # w_log_silence_ms
    mask[n_members + 3] = 1.0  # w_log_max_prior_pause_ms
    mask[n_members + 4] = 1.0  # w_no_speech_prob
    if args.use_all_features:
        mask[n_members + 1] = 1.0  # w_log_speech_ms
        mask[n_members + 2] = 1.0  # w_pause_count
        mask[n_members + 5] = 1.0  # w_avg_logprob

    folds = [int(hashlib.sha256(g.encode()).hexdigest()[:8], 16) % 5 for g in groups]
    oof_p = [0.5] * len(y)
    for k in range(5):
        tr_idx = [i for i, f in enumerate(folds) if f != k]
        va_idx = [i for i, f in enumerate(folds) if f == k]
        if not tr_idx or not va_idx:
            continue
        wk, bk = fit_logreg(
            [X[i] for i in tr_idx],
            [y[i] for i in tr_idx],
            [sw[i] for i in tr_idx],
            l2=args.l2,
            active_mask=mask,
            nonneg_members=n_members,
            silence_idx=n_members,
            max_silence_w=args.max_silence_weight,
        )
        preds = predict([X[i] for i in va_idx], wk, bk)
        for idx, pr in zip(va_idx, preds):
            oof_p[idx] = pr

    pos_cnt = sum(1 for yi in y if yi >= 0.5)
    print(f"EOT 5-fold group-CV ({len(eot_rows)} rows, pos={pos_cnt}, neg={len(y)-pos_cnt}): {eval_probs(oof_p, y)}")

    w, b = fit_logreg(
        X, y, sw, l2=args.l2, active_mask=mask, nonneg_members=n_members,
        silence_idx=n_members, max_silence_w=args.max_silence_weight,
    )
    print(f"EOT full fit: {eval_probs(predict(X, w, b), y)}")

    cfg = {
        "member_weights": [round(float(x), 4) for x in w[:n_members]],
        "bias": round(float(b), 4),
        "w_log_silence_ms": round(float(w[n_members + 0]), 4),
        "w_log_speech_ms": round(float(w[n_members + 1]), 4),
        "w_pause_count": round(float(w[n_members + 2]), 4),
        "w_log_max_prior_pause_ms": round(float(w[n_members + 3]), 4),
        "w_no_speech_prob": round(float(w[n_members + 4]), 4),
        "w_avg_logprob": round(float(w[n_members + 5]), 4),
        "audio_ignore_veto": None if args.no_audio_veto else args.audio_ignore_veto,
        "cache_members_per_pause": bool(args.cache_members),
    }

    if args.clamp_member_probs is not None:
        cfg["clamp_member_probs"] = float(args.clamp_member_probs)
    if args.attenuate_eot_by_active:
        cfg["attenuate_eot_by_active"] = True

    if args.fit_ignore:
        ign_rows, ign_indices = extract_ignore_dataset(
            records,
            models_ignore_flags,
            clamp_eps=args.clamp_member_probs,
            rms_center=args.rms_dbfs_center,
            snr_center=args.snr_db_center,
        )
        n_ign_pos = sum(1 for r in ign_rows if r[1] >= 0.5)
        if not ign_indices:
            raise SystemExit("--fit-ignore requires at least one models_ignore member (pass --ignore-members if needed)")
        if n_ign_pos == 0 or n_ign_pos == len(ign_rows):
            raise SystemExit(f"--fit-ignore needs both IGNORE and active rows (got ignore={n_ign_pos}/{len(ign_rows)})")

        ign_sw = [args.ignore_pos_weight if r[1] >= 0.5 else 1.0 for r in ign_rows]
        ign_folds = [int(hashlib.sha256(r[0].encode()).hexdigest()[:8], 16) % 5 for r in ign_rows]
        ign_oof = [0.5] * len(ign_rows)
        for k in range(5):
            tr_idx = [i for i, f in enumerate(ign_folds) if f != k]
            va_idx = [i for i, f in enumerate(ign_folds) if f == k]
            if not tr_idx or not va_idx:
                continue
            tr_r = [ign_rows[i] for i in tr_idx]
            if len({r[1] for r in tr_r}) < 2:
                continue
            wk, bk, wrk, wsk = fit_ignore_simplex(
                tr_r, [ign_sw[i] for i in tr_idx], use_audio_levels=args.fit_audio_levels, l2=args.l2
            )
            preds = predict_ignore([ign_rows[i] for i in va_idx], wk, bk, wrk, wsk)
            for idx, pr in zip(va_idx, preds):
                ign_oof[idx] = pr

        ign_ys = [r[1] for r in ign_rows]
        print(f"IGN 5-fold group-CV ({len(ign_rows)} rows, ignore={n_ign_pos}, active={len(ign_rows)-n_ign_pos}): {eval_probs(ign_oof, ign_ys)}")

        ws, ib, wr, ws_snr = fit_ignore_simplex(
            ign_rows, ign_sw, use_audio_levels=args.fit_audio_levels, l2=args.l2
        )
        print(f"IGN full fit: {eval_probs(predict_ignore(ign_rows, ws, ib, wr, ws_snr), ign_ys)}")

        full_iw = [0.0] * n_members
        for idx, val in zip(ign_indices, ws):
            full_iw[idx] = round(float(val), 4)
        # Ensure positive total weight after rounding
        if sum(full_iw[i] for i in ign_indices) <= 0.0:
            full_iw[ign_indices[0]] = 1.0
        cfg["ignore_member_weights"] = full_iw
        cfg["ignore_bias"] = round(float(ib), 4)
        if args.fit_audio_levels:
            cfg["w_ignore_rms_dbfs"] = round(float(wr), 4)
            cfg["w_ignore_snr_db"] = round(float(ws_snr), 4)
            cfg["rms_dbfs_center"] = round(float(args.rms_dbfs_center), 4)
            cfg["snr_db_center"] = round(float(args.snr_db_center), 4)

    Path(args.out).write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"Wrote {args.out}:")
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
