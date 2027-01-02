# ==== AnyChip card 6: GPU split-fp32 (3xBF16) + accumulation check.
# Runs on the RX 9070 XT (verified by enumerated name).
# Legs:
#  1. split3 correctness: one long dot, weights split into 3 bf16 pieces,
#     three fp32 partial streams in shader; graded vs the fp64 anchor on
#     the original weights and on the reconstructed weights.
#  2. split3 throughput: batched dot 1024x4096x8, vs the fp32 gemv path
#     from batch A at the same shape.
#  3. accumulation: fp16-valued inputs, k=65536 sequential dots, fp32
#     accumulator vs fp16-rounded accumulator in shader; fp64 anchor on
#     the host over the same inputs (batch 1's CPU design, on GPU).
import base64
import json
import math
import os
import struct

import numpy as np

RESULTS = {"job": "anychip-gpu-split-accum-9070", "device": {},
           "split": {}, "accum": {}, "errors": []}
STEP = [0]
TOTAL = 5


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=splitacc done={STEP[0]} total={TOTAL} "
          f"value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def bf16_round(x):
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def split3(w):
    w0 = bf16_round(w)
    w1 = bf16_round(w - w0)
    w2 = bf16_round(w - w0 - w1)
    return w0, w1, w2


class Gpu:
    def __init__(self, split_spv, gemv_spv):
        self.cx = Compute("9070")
        self.split_pipe, _ = self.cx.make_pipeline(split_spv, 16, n_buffers=5)
        self.gemv_pipe, _ = self.cx.make_pipeline(gemv_spv, 16, n_buffers=3)

    def buf(self, arr):
        b = self.cx.make_buffer(max(arr.nbytes, 4))
        b.write(arr.astype(np.float32).tobytes())
        return b

    def run_split(self, mode, bufs, push, groups, out_floats):
        out = self.cx.make_buffer(max(out_floats * 4, 4))
        self.cx.bind(self.split_pipe, bufs + [out])
        secs = self.cx.run(self.split_pipe, push, groups)
        raw = out.read(out_floats * 4)
        return secs, list(struct.unpack(f"<{out_floats}f", raw))

    def run_gemv_fp32(self, a, b, rows, k, reps, groups=256):
        ba = self.cx.make_buffer(max(a.nbytes, 4))
        ba.write(a.astype(np.float32).tobytes())
        bb = self.cx.make_buffer(max(b.nbytes, 4))
        bb.write(b.astype(np.float32).tobytes())
        out = self.cx.make_buffer(groups * 4)
        self.cx.bind(self.gemv_pipe, [ba, bb, out])
        push = struct.pack("<IIII", 5, rows, k, 1)
        self.cx.run(self.gemv_pipe, push, groups)
        push = struct.pack("<IIII", 5, rows, k, reps)
        return self.cx.run(self.gemv_pipe, push, groups)


def main():
    print("ANYCHIP CARD 6 - GPU SPLIT-FP32 + ACCUMULATION (9070 XT)",
          flush=True)
    split_spv = base64.b64decode(SPLITACC_SPV_B64)
    gemv_spv = base64.b64decode(GEMV_SPV_B64)
    gpu = Gpu(split_spv, gemv_spv)
    cx = gpu.cx
    for idx, name, dtype in cx.devices:
        print(f"DEVICE {idx}: {name} (type {dtype})", flush=True)
    print(f"SELECTED index={cx.device_index} name={cx.device_name}",
          flush=True)
    RESULTS["device"] = {"index": cx.device_index, "name": cx.device_name,
                         "all": [n for _i, n, _t in cx.devices]}
    rng = np.random.default_rng(20261226)

    # ---- leg 1: split correctness on one long dot
    k = 8192
    w = (rng.standard_normal(k) * 0.05).astype(np.float32)
    a = rng.standard_normal(k).astype(np.float32)
    w0, w1, w2 = split3(w)
    recon = (w0.astype(np.float64) + w1.astype(np.float64)
             + w2.astype(np.float64))
    anchor_orig = float(np.dot(a.astype(np.float64), w.astype(np.float64)))
    anchor_recon = float(np.dot(a.astype(np.float64), recon))
    repr_rel = float(np.sqrt(np.mean((recon - w.astype(np.float64)) ** 2))
                     / np.sqrt(np.mean(w.astype(np.float64) ** 2)))
    bufs = [gpu.buf(w0), gpu.buf(w1), gpu.buf(w2), gpu.buf(a)]
    _s, partials = gpu.run_split(3, bufs, struct.pack("<IIII", 3, 1, k, 1),
                                 32, 96)
    gpu_total = math.fsum(partials)
    rec = {"k": k, "repr_rel_rms_fp64": repr_rel,
           "gpu_dot": gpu_total, "anchor_original": anchor_orig,
           "anchor_reconstructed": anchor_recon,
           "err_vs_original": abs(gpu_total - anchor_orig) / abs(anchor_orig),
           "err_vs_reconstructed": (abs(gpu_total - anchor_recon)
                                    / abs(anchor_recon))}
    RESULTS["split"]["correctness"] = rec
    result_line("split_correctness", rec)
    progress("split-correctness")

    # ---- leg 2: split throughput vs fp32 at batch A's shape
    rows, kk, reps = 1024, 4096, 8
    W = (rng.standard_normal(rows * kk) * 0.05).astype(np.float32)
    B = (rng.standard_normal(kk) * 0.3).astype(np.float32)
    W0, W1, W2 = split3(W)
    bufs = [gpu.buf(W0), gpu.buf(W1), gpu.buf(W2), gpu.buf(B)]
    gpu.run_split(0, bufs, struct.pack("<IIII", 0, rows, kk, 1), 256, 256)
    secs_split, _ = gpu.run_split(
        0, bufs, struct.pack("<IIII", 0, rows, kk, reps), 256, 256)
    secs_fp32 = gpu.run_gemv_fp32(W, B, rows, kk, reps)
    elems = rows * kk * reps
    rec = {"rows": rows, "k": kk, "reps": reps,
           "split3_gelem_s": elems / secs_split / 1e9,
           "fp32_gelem_s": elems / secs_fp32 / 1e9,
           "split3_seconds": secs_split, "fp32_seconds": secs_fp32,
           "note": "split components travel as three fp32 streams in this "
                   "harness (bandwidth artifact); the compute shape - 3 "
                   "partial streams, fp32 accumulators - is the measured "
                   "quantity"}
    RESULTS["split"]["throughput"] = rec
    result_line("split_throughput", rec)
    progress("split-throughput")

    # ---- leg 3: accumulation precision over long sequential dots
    trials, ka = 8, 65536
    A = rng.standard_normal((trials, ka)).astype(np.float16)
    Bm = rng.standard_normal((trials, ka)).astype(np.float16)
    A32 = A.astype(np.float32)
    B32 = Bm.astype(np.float32)
    anchors = [float(np.dot(A[t].astype(np.float64),
                            Bm[t].astype(np.float64)))
               for t in range(trials)]
    ba = gpu.buf(A32.ravel())
    bb = gpu.buf(B32.ravel())
    dummy = gpu.buf(np.zeros(4, np.float32))
    outbuf = cx.make_buffer(trials * 4)
    cx.bind(gpu.split_pipe, [ba, bb, dummy, dummy, outbuf])
    push = struct.pack("<IIII", 1, trials, ka, 1)
    cx.run(gpu.split_pipe, push, trials)
    acc32 = list(struct.unpack(f"<{trials}f", outbuf.read(trials * 4)))
    progress("acc-fp32")
    push = struct.pack("<IIII", 2, trials, ka, 1)
    cx.run(gpu.split_pipe, push, trials)
    acc16 = list(struct.unpack(f"<{trials}f", outbuf.read(trials * 4)))
    progress("acc-fp16")

    def rel_stats(vals):
        diffs = [vals[t] - anchors[t] for t in range(trials)]
        num = math.sqrt(sum(d * d for d in diffs) / trials)
        den = math.sqrt(sum(x * x for x in anchors) / trials)
        return {"dot_rel_rms": num / den,
                "worst_rel_err": max(abs(diffs[t]) / abs(anchors[t])
                                     for t in range(trials)),
                "values": vals}

    rec = {"trials": trials, "k": ka,
           "acc_fp32": rel_stats(acc32), "acc_fp16": rel_stats(acc16),
           "anchors": anchors,
           "note": "inputs rounded to fp16; products exact in fp32; "
                   "acc16 rounds the accumulator to fp16 after every add "
                   "(bit-manipulation roundF16 path); sequential order, thread 0 per "
                   "workgroup - batch 1's CPU design on GPU"}
    RESULTS["accum"] = rec
    result_line("accum", {k2: v for k2, v in rec.items()
                          if k2 not in ("anchors",)})
    progress("accum-done")

    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-splitacc.json")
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
    print("=== ANYCHIP-GPU-SPLIT-ACCUM-9070 DONE (status=done) ===",
          flush=True)


main()
