# ==== AnyChip int2 percentile-scale retest (card 3) — CPU job on the PC.
# Batch 1's int2 used scale = max|w|/2 and lost to ternary (w_rel_rms
# 0.627): outliers ate the range. This retest changes ONLY the scale
# source: 99.9th and 99th percentile of |w|. Same level set {-2,-1,0,1},
# same grading (fp64 anchor, w_rel_rms + dot_rel_rms), same synthetic
# weight vector as batch 1 (seed 20261226), plus the real Qwen4 tensor
# values batch A/B graded.
import base64
import glob
import json
import math
import os
import random

import numpy as np

SEED = 20261226
N_ERR = 2048
TRIALS = 8
RESULTS = {"job": "anychip-int2-percentile-retest", "sets": []}


def progress(done, total, label):
    print(f"PROGRESS label=int2 done={done} total={total} value={label}",
          flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def rms(vals):
    return math.sqrt(sum(v * v for v in vals) / len(vals))


def gen_vec(n, seed):
    rng = random.Random(seed)
    return [rng.gauss(0.0, 1.0) for _ in range(n)]


def anchor_dot(a, w):
    s = 0.0
    for i in range(len(a)):
        s += a[i] * w[i]
    return s


def grade_int2(label, w, scale, scale_name):
    q = [max(-2, min(1, int(round(x / scale)))) for x in w]
    dq = [qi * scale for qi in q]
    w_rel = rms([dq[i] - w[i] for i in range(len(w))]) / rms(w)
    diffs, refs = [], []
    for t in range(TRIALS):
        a = gen_vec(N_ERR, SEED + 100 + t)
        ref = anchor_dot(a, w)
        got = 0.0
        for i in range(len(a)):
            got += q[i] * a[i]
        diffs.append(got * scale - ref)
        refs.append(ref)
    rec = {"set": label, "scale": scale_name, "scale_value": scale,
           "w_rel_rms": w_rel, "dot_rel_rms": rms(diffs) / rms(refs),
           "clip_frac": sum(1 for x in w if abs(x) > 2 * scale) / len(w),
           "zero_frac": q.count(0) / len(q)}
    result_line("int2", rec)
    return rec


def grade_set(label, w):
    abs_sorted = np.sort(np.abs(np.asarray(w, dtype=np.float64)))
    n = len(abs_sorted)

    def pct(p):
        idx = min(n - 1, int(math.ceil(p / 100.0 * n)) - 1)
        return float(abs_sorted[max(0, idx)])

    variants = [("max", float(abs_sorted[-1]) / 2.0),
                ("p99.9", pct(99.9) / 2.0),
                ("p99", pct(99.0) / 2.0)]
    out = []
    for name, scale in variants:
        out.append(grade_int2(label, w, scale, name))
    RESULTS["sets"].append({"set": label, "n": len(w), "variants": out})
    return out


def main():
    print("ANYCHIP INT2 PERCENTILE-SCALE RETEST", flush=True)
    w = gen_vec(N_ERR, SEED)
    grade_set("synthetic_gauss", w)
    progress(1, 2, "synthetic_gauss")
    rec = {"status": "not attempted"}
    try:
        paths = sorted(glob.glob(
            r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF\*.gguf"))
        chosen = None
        for path in paths:
            _meta, tensors, ds = read_directory(path)
            t = pick_tensor(tensors, 4_300_000)
            if t is not None:
                chosen = (path, t, ds)
                break
        if chosen is None:
            rec = {"status": "no suitable tensor found",
                   "files_scanned": [os.path.basename(p) for p in paths]}
        else:
            path, t, ds = chosen
            vals, n = extract_tensor(path, t, ds, 262144)
            rec = {"status": "ok", "file": os.path.basename(path),
                   "tensor": t["name"], "extracted": int(n)}
            grade_set("real_qwen4_blk10_ffn_gate_exps",
                      [float(x) for x in vals])
    except Exception as exc:
        rec = {"status": f"failed: {type(exc).__name__}: {exc}"}
    RESULTS["real_tensor"] = rec
    result_line("real_tensor", rec)
    progress(2, 2, "real_tensor")
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-int2.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    blob = json.dumps(RESULTS, separators=(",", ":")).encode()
    print("RESULTS_JSON_B64_BEGIN", flush=True)
    b64 = base64.b64encode(blob).decode()
    for i in range(0, len(b64), 1000):
        print(b64[i:i + 1000], flush=True)
    print("RESULTS_JSON_B64_END", flush=True)
    print("=== ANYCHIP-INT2-PERCENTILE-RETEST DONE (status=done) ===",
          flush=True)


main()
