# ==== AnyChip card 7: structured sparsity probes.
# Error grades (host, fp64 anchor) on the real Qwen4 tensor for
# structured 2:4 and 1:4 magnitude sparsity (consecutive groups of 4
# along the flattened tensor), on fp32 weights and on fp8_e4m3-quantized
# weights, with unstructured same-density masks as reference.
# Throughput: the existing dense gemv path (fp32 and fp8_e4m3) run with
# masked vs unmasked weights on all three GPUs - the question is whether
# zeros buy anything on a dense kernel (expected: nothing), measured.
import base64
import glob
import json
import math
import os
import struct

import numpy as np

RESULTS = {"job": "anychip-sparsity-probes", "device_runs": [],
           "errors_grade": [], "real_tensor": None, "errors": []}
STEP = [0]
TOTAL = 14


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=sparsity done={STEP[0]} total={TOTAL} "
          f"value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def structured_mask(w, keep):
    """keep=2 -> 2:4, keep=1 -> 1:4, groups of 4 consecutive elements."""
    n = (len(w) // 4) * 4
    g = np.abs(w[:n]).reshape(-1, 4)
    idx = np.argsort(g, axis=1)
    mask = np.zeros_like(g)
    rows = np.arange(g.shape[0])[:, None]
    mask[rows, idx[:, 4 - keep:]] = 1.0
    out = w.copy()
    out[:n] = (w[:n].reshape(-1, 4) * mask).ravel()
    return out


def unstructured_mask(w, density, rng):
    m = (rng.random(len(w)) < density).astype(np.float64)
    return w * m


def grade(w64, masked, label, rng):
    rel = float(np.sqrt(np.mean((masked - w64) ** 2))
                / np.sqrt(np.mean(w64 ** 2)))
    diffs, refs = [], []
    k = 4096
    for _ in range(4):
        a = rng.standard_normal(k)
        idx = rng.integers(0, len(w64) - k)
        ref = float(np.dot(a, w64[idx:idx + k]))
        got = float(np.dot(a, masked[idx:idx + k]))
        diffs.append(got - ref)
        refs.append(ref)
    dot_rel = float(np.sqrt(np.mean(np.square(diffs)))
                    / np.sqrt(np.mean(np.square(refs))))
    rec = {"variant": label, "rel_rms_error": rel, "dot_rel_rms": dot_rel,
           "zero_frac": float(np.mean(masked == 0))}
    RESULTS["errors_grade"].append(rec)
    result_line("sparsity_grade", rec)
    return rec


def error_leg():
    paths = sorted(glob.glob(r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF\*.gguf"))
    chosen = None
    for path in paths:
        _meta, tensors, ds = read_directory(path)
        t = pick_tensor(tensors, 4_300_000)
        if t is not None:
            chosen = (path, t, ds)
            break
    if chosen is None:
        RESULTS["real_tensor"] = {"status": "no suitable tensor found"}
        result_line("real_tensor", RESULTS["real_tensor"])
        return
    path, t, ds = chosen
    vals, n = extract_tensor(path, t, ds, 4_200_000)
    RESULTS["real_tensor"] = {"status": "ok", "tensor": t["name"],
                              "extracted": int(n)}
    result_line("real_tensor", RESULTS["real_tensor"])
    rng = np.random.default_rng(777)
    w64 = vals.astype(np.float64)
    grade(w64, w64, "dense_fp32", rng)
    progress("grade-dense")
    grade(w64, structured_mask(w64, 2), "structured_2of4_fp32", rng)
    progress("grade-2of4-fp32")
    grade(w64, structured_mask(w64, 1), "structured_1of4_fp32", rng)
    progress("grade-1of4-fp32")
    grade(w64, unstructured_mask(w64, 0.5, rng), "unstructured_50pct_fp32",
          rng)
    progress("grade-unstruct50")
    grade(w64, unstructured_mask(w64, 0.25, rng), "unstructured_25pct_fp32",
          rng)
    progress("grade-unstruct25")
    q = quantize_array_np(w64, FORMATS["fp8_e4m3"])
    grade(w64, q, "dense_fp8_e4m3", rng)
    progress("grade-dense-e4m3")
    grade(w64, structured_mask(q, 2), "structured_2of4_fp8_e4m3", rng)
    progress("grade-2of4-e4m3")
    grade(w64, structured_mask(q, 1), "structured_1of4_fp8_e4m3", rng)
    progress("grade-1of4-e4m3")


class Gpu:
    def __init__(self, match, gemv_spv):
        self.cx = Compute(match)
        self.pipe, _ = self.cx.make_pipeline(gemv_spv, 16)

    def gemv(self, fmt_code, packed_a, packed_b, rows, k, reps, groups=256):
        cx = self.cx
        ba = cx.make_buffer(max(len(packed_a), 4))
        ba.write(packed_a)
        bb = cx.make_buffer(max(len(packed_b), 4))
        bb.write(packed_b)
        bo = cx.make_buffer(groups * 4)
        cx.bind(self.pipe, [ba, bb, bo])
        cx.run(self.pipe, struct.pack("<IIII", fmt_code, rows, k, 1), groups)
        return cx.run(self.pipe, struct.pack("<IIII", fmt_code, rows, k, reps),
                      groups)


def pack_codes(codes, bits):
    codes = np.asarray(codes, dtype=np.uint32)
    if bits == 4:
        pad = (-len(codes)) % 8
        if pad:
            codes = np.concatenate([codes, np.zeros(pad, np.uint32)])
        w = codes.reshape(-1, 8)
        word = np.zeros(len(w), np.uint32)
        for j in range(8):
            word |= w[:, j] << (4 * j)
        return word.tobytes()
    pad = (-len(codes)) % 4
    if pad:
        codes = np.concatenate([codes, np.zeros(pad, np.uint32)])
    w = codes.reshape(-1, 4)
    word = np.zeros(len(w), np.uint32)
    for j in range(4):
        word |= w[:, j] << (8 * j)
    return word.tobytes()


def codes_np(qvals_np, cand):
    encode, _ = ENCODERS[cand["name"]]
    uniq, inv = np.unique(qvals_np, return_inverse=True)
    lut = np.array([encode(float(u)) for u in uniq], dtype=np.uint32)
    return lut[inv]


ENCODERS = {name: build_encoder(FORMATS[name]) for name in FORMAT_ORDER}


def throughput_leg():
    rows, k, reps = 1024, 4096, 8
    rng = np.random.default_rng(4242)
    W = (rng.standard_normal(rows * k) * 0.05).astype(np.float32)
    B = (rng.standard_normal(k) * 0.3).astype(np.float32)
    Wm = structured_mask(W.astype(np.float64), 2).astype(np.float32)
    q_dense = quantize_array_np(W.astype(np.float64), FORMATS["fp8_e4m3"])
    q_masked = quantize_array_np(Wm.astype(np.float64), FORMATS["fp8_e4m3"])
    qb = quantize_array_np(B.astype(np.float64), FORMATS["fp8_e4m3"])
    variants = [
        ("fp32_dense", 5, W.astype(np.float32).tobytes(),
         B.astype(np.float32).tobytes()),
        ("fp32_masked_2of4", 5, Wm.tobytes(), B.astype(np.float32).tobytes()),
        ("fp8_e4m3_dense", FMT_CODE["fp8_e4m3"],
         pack_codes(codes_np(q_dense, FORMATS["fp8_e4m3"]), 8),
         pack_codes(codes_np(qb, FORMATS["fp8_e4m3"]), 8)),
        ("fp8_e4m3_masked_2of4", FMT_CODE["fp8_e4m3"],
         pack_codes(codes_np(q_masked, FORMATS["fp8_e4m3"]), 8),
         pack_codes(codes_np(qb, FORMATS["fp8_e4m3"]), 8)),
    ]
    for match in ("9070", "5700", "Graphics"):
        try:
            gpu = Gpu(match, base64.b64decode(GEMV_SPV_B64))
            run = {"match": match, "device": gpu.cx.device_name,
                   "index": gpu.cx.device_index, "throughput": []}
            for label, code, pa, pb in variants:
                secs = gpu.gemv(code, pa, pb, rows, k, reps)
                rec = {"variant": label,
                       "gelem_per_s": rows * k * reps / secs / 1e9,
                       "seconds": secs}
                run["throughput"].append(rec)
                result_line("sparsity_tp",
                            {"device": gpu.cx.device_name, **rec})
            RESULTS["device_runs"].append(run)
        except Exception as exc:
            RESULTS["errors"].append(f"{match}: {type(exc).__name__}: {exc}")
            result_line("device_error",
                        {"match": match, "error": str(exc)})
        progress(f"tp-{match}")


def main():
    print("ANYCHIP CARD 7 - STRUCTURED SPARSITY PROBES", flush=True)
    error_leg()
    throughput_leg()
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-sparsity.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-SPARSITY-PROBES DONE (status=done) ===", flush=True)


main()
