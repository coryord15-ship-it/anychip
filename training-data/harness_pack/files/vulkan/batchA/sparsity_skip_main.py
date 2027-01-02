# ==== AnyChip card 15: skipping 2:4 sparsity kernel vs dense fp32.
# Bar (pre-registered): >= 1.5x dense fp32 throughput at the measured
# 2:4 error (0.355) on the 9070 XT. Shapes: batch A (1024x4096x8)
# plus the T9 fence shapes. Correctness: single-row dot vs the fp64
# anchor over the masked values; masked error re-graded in-session.
import base64
import json
import math
import os
import struct

import numpy as np

GROUPS = 256
BAR = 1.5
SHAPES = [(1024, 4096, 8), (512, 8192, 8), (2048, 2048, 8),
          (256, 16384, 8), (4096, 1024, 8)]
RESULTS = {"job": "anychip-sparsity-skip-24", "bar_speedup": BAR,
           "shapes": [], "errors": []}
STEP = [0]
TOTAL = [0]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=sparsityskip done={STEP[0]} "
          f"total={TOTAL[0]} value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def structured_mask_24(w):
    """Keep the 2 largest-|value| elements per group of 4 (card 7's
    rule). Returns (masked, kept_values, kept_idx) with kept in
    position order."""
    n = len(w)
    g = np.abs(w).reshape(-1, 4)
    order = np.argsort(g, axis=1)
    keep = np.zeros_like(g, dtype=bool)
    rows = np.arange(g.shape[0])
    keep[rows, order[:, 2]] = True
    keep[rows, order[:, 3]] = True
    w4 = w.reshape(-1, 4)
    masked = (w4 * keep).ravel()
    rows = np.arange(g.shape[0])
    first = np.argmax(keep, axis=1)
    keep2 = keep.copy()
    keep2[rows, first] = False
    second = np.argmax(keep2, axis=1)
    idx = np.stack([first, second], axis=1).astype(np.uint32)
    vals = np.stack([w4[rows, first], w4[rows, second]], axis=1)
    return masked, vals, idx


def pack_idx(idx):
    per = idx[:, 0] | (idx[:, 1] << 2)
    pad = (-len(per)) % 8
    if pad:
        per = np.concatenate([per, np.zeros(pad, np.uint32)])
    w = per.reshape(-1, 8).astype(np.uint32)
    word = np.zeros(len(w), np.uint32)
    for j in range(8):
        word |= w[:, j] << (4 * j)
    return word.tobytes()


class Gpu:
    def __init__(self, match):
        self.cx = Compute(match)
        self.dense_pipe, _ = self.cx.make_pipeline(
            base64.b64decode(GEMV_SPV_B64), 16)
        self.skip_pipe, _ = self.cx.make_pipeline(
            base64.b64decode(SKIP_SPV_B64), 12, n_buffers=4)

    def _buf(self, data):
        b = self.cx.make_buffer(max(len(data), 4))
        b.write(data)
        return b

    def dense(self, a_bytes, b_bytes, rows, k, reps):
        cx = self.cx
        ba, bb = self._buf(a_bytes), self._buf(b_bytes)
        bo = cx.make_buffer(GROUPS * 4)
        cx.bind(self.dense_pipe, [ba, bb, bo])
        cx.run(self.dense_pipe, struct.pack("<IIII", 5, rows, k, 1),
               GROUPS)
        secs = cx.run(self.dense_pipe,
                      struct.pack("<IIII", 5, rows, k, reps), GROUPS)
        sink = math.fsum(struct.unpack(f"<{GROUPS}f",
                                       bo.read(GROUPS * 4)))
        return secs, sink

    def skip(self, v_bytes, i_bytes, b_bytes, rows, k, reps):
        cx = self.cx
        bv, bi, bb = (self._buf(v_bytes), self._buf(i_bytes),
                      self._buf(b_bytes))
        bo = cx.make_buffer(GROUPS * 4)
        cx.bind(self.skip_pipe, [bv, bi, bb, bo])
        cx.run(self.skip_pipe, struct.pack("<III", rows, k, 1), GROUPS)
        secs = cx.run(self.skip_pipe,
                      struct.pack("<III", rows, k, reps), GROUPS)
        sink = math.fsum(struct.unpack(f"<{GROUPS}f",
                                       bo.read(GROUPS * 4)))
        return secs, sink


def main():
    print("ANYCHIP CARD 15 - SKIPPING 2:4 SPARSITY KERNEL", flush=True)
    gpu = Gpu("9070")
    RESULTS["device"] = gpu.cx.device_name
    print(f"DEVICE -> index {gpu.cx.device_index} {gpu.cx.device_name}",
          flush=True)
    TOTAL[0] = 1 + len(SHAPES) * 2
    # correctness: rows=1 dot vs fp64 anchor over masked values
    rng = np.random.default_rng(99)
    a1 = rng.standard_normal(4096) * 0.05
    b1 = rng.standard_normal(4096) * 0.3
    m1, v1, i1 = structured_mask_24(a1)
    _s, sink = gpu.skip(v1.astype(np.float32).tobytes(), pack_idx(i1),
                        b1.astype(np.float32).tobytes(), 1, 4096, 1)
    anchor = float(np.dot(m1, b1))
    rel = abs(sink - anchor) / abs(anchor) if anchor else 0.0
    err24 = float(np.sqrt(np.mean((m1 - a1) ** 2))
                  / np.sqrt(np.mean(a1 ** 2)))
    RESULTS["correctness"] = {"dot_rel_err": rel,
                              "masked_elem_rel_rms": err24}
    result_line("correctness", RESULTS["correctness"])
    progress("correctness")
    for rows, k, reps in SHAPES:
        rng = np.random.default_rng(4242)
        a = rng.standard_normal(rows * k) * 0.05
        b = rng.standard_normal(k) * 0.3
        b_bytes = b.astype(np.float32).tobytes()
        secs_d, sink_d = gpu.dense(a.astype(np.float32).tobytes(),
                                   b_bytes, rows, k, reps)
        tp_d = rows * k * reps / secs_d / 1e9
        result_line("throughput", {"variant": "dense_fp32",
                                   "rows": rows, "k": k,
                                   "gelem_per_s": tp_d, "sink": sink_d})
        progress(f"dense-{rows}x{k}")
        masked, vals, idx = structured_mask_24(a)
        secs_s, sink_s = gpu.skip(vals.astype(np.float32).tobytes(),
                                  pack_idx(idx), b_bytes, rows, k,
                                  reps)
        tp_s = rows * k * reps / secs_s / 1e9
        rec = {"rows": rows, "k": k, "reps": reps,
               "dense_gelem_s": tp_d, "skip24_gelem_s": tp_s,
               "speedup": tp_s / tp_d,
               "bar_cleared": (tp_s / tp_d) >= BAR,
               "dense_sink": sink_d, "skip_sink": sink_s,
               "masked_elem_rel_rms": float(
                   np.sqrt(np.mean((masked - a) ** 2))
                   / np.sqrt(np.mean(a ** 2)))}
        RESULTS["shapes"].append(rec)
        result_line("shape", rec)
        progress(f"skip-{rows}x{k}")
    main_shape = RESULTS["shapes"][0]
    RESULTS["verdict"] = {
        "shape": "1024x4096x8 (batch A)",
        "speedup": main_shape["speedup"],
        "bar": BAR, "bar_cleared": main_shape["bar_cleared"]}
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-sparsityskip.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-SPARSITY-SKIP-24 DONE (status=done) ===",
          flush=True)


main()
