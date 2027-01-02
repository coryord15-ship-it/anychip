# ==== AnyChip paper test T9 (Vulkan-lane form): holdout shape fence.
# Batch A's format/throughput verdict came from ONE shape
# (1024x4096). This fence re-runs the same gemv probe at shapes the
# original campaign never measured - (512,8192), (2048,2048),
# (256,16384), (4096,1024) - plus the original shape as control, and
# checks whether the pick (fp32 first on this path; e4m3 the best
# packed) holds everywhere or is a point. The ROCm kernel-pick form
# of T9 belongs to the Linux lane; this is the same question asked of
# the lane that is live today.
import base64
import json
import math
import os
import struct

import numpy as np

SHAPES = [(1024, 4096), (512, 8192), (2048, 2048), (256, 16384),
          (4096, 1024)]
FORMATS_RUN = ["fp32", "fp8_e4m3", "fp8_e5m2", "fp8_e3m4", "fp4_e2m1"]
TARGET_ELEMS = 33_554_432
RESULTS = {"job": "anychip-t-holdout-fence", "device": {}, "shapes": [],
           "errors": []}
ENCODERS = {name: build_encoder(FORMATS[name]) for name in FORMAT_ORDER}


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


class Gpu:
    def __init__(self, gemv_spv):
        self.cx = Compute("9070")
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
        secs = cx.run(self.pipe, struct.pack("<IIII", fmt_code, rows, k,
                                             reps), groups)
        raw = bo.read(groups * 4)
        sink = math.fsum(struct.unpack(f"<{groups}f", raw))
        return secs, sink


def main():
    print("ANYCHIP T9 - HOLDOUT SHAPE FENCE (VULKAN LANE, 9070 XT)",
          flush=True)
    gpu = Gpu(base64.b64decode(GEMV_SPV_B64))
    cx = gpu.cx
    for idx, name, dtype in cx.devices:
        print(f"DEVICE {idx}: {name} (type {dtype})", flush=True)
    print(f"SELECTED index={cx.device_index} name={cx.device_name}",
          flush=True)
    RESULTS["device"] = {"index": cx.device_index, "name": cx.device_name}
    rng = np.random.default_rng(20261226)
    step = 0
    total = len(SHAPES) * len(FORMATS_RUN)
    for rows, k in SHAPES:
        reps = max(1, TARGET_ELEMS // (rows * k))
        a_vals = rng.standard_normal(rows * k) * 0.05
        b_vals = rng.standard_normal(k) * 0.3
        shape_rec = {"rows": rows, "k": k, "reps": reps, "formats": []}
        for name in FORMATS_RUN:
            try:
                if name == "fp32":
                    pa = a_vals.astype(np.float32).tobytes()
                    pb = b_vals.astype(np.float32).tobytes()
                    code = 5
                else:
                    cand = FORMATS[name]
                    qa = quantize_array_np(a_vals, cand)
                    qb = quantize_array_np(b_vals, cand)
                    pa = pack_codes(codes_np(qa, cand),
                                    4 if name.startswith("fp4") else 8)
                    pb = pack_codes(codes_np(qb, cand),
                                    4 if name.startswith("fp4") else 8)
                    code = FMT_CODE[name]
                secs, sink = gpu.gemv(code, pa, pb, rows, k, reps)
                rec = {"format": name, "seconds": secs,
                       "gelem_per_s": rows * k * reps / secs / 1e9,
                       "sink": sink}
            except Exception as exc:
                rec = {"format": name,
                       "error": f"{type(exc).__name__}: {exc}"}
                RESULTS["errors"].append(f"{rows}x{k} {name}: {rec['error']}")
            shape_rec["formats"].append(rec)
            print("RESULT " + json.dumps({"kind": "shape_format",
                                          "rows": rows, "k": k, **rec}),
                  flush=True)
            step += 1
            print(f"PROGRESS label=holdout done={step} total={total} "
                  f"value={rows}x{k}-{name}", flush=True)
        RESULTS["shapes"].append(shape_rec)
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-holdout.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-T-HOLDOUT-FENCE DONE (status=done) ===", flush=True)


main()
