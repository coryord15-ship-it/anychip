# ==== AnyChip Vulkan batch A - main driver (runs on the PC as a Joe Link
# job, or locally against lavapipe with ANYCHIP_DEV_MATCH=llvmpipe). ====
import base64
import glob
import json
import math
import os
import random
import struct
import sys
import time

import numpy as np

DEV_MATCH = os.environ.get("ANYCHIP_DEV_MATCH", "9070")
NO_MODEL = os.environ.get("ANYCHIP_NO_MODEL") == "1"
TP_ROWS = int(os.environ.get("ANYCHIP_TP_ROWS", "1024"))
TP_K = int(os.environ.get("ANYCHIP_TP_K", "4096"))
TP_REPS = int(os.environ.get("ANYCHIP_TP_REPS", "8"))
TP_GROUPS = 256

ENCODERS = {name: build_encoder(FORMATS[name]) for name in FORMAT_ORDER}
def fresh_results():
    return {"job": "anychip-vulkan-batchB-5700-igpu", "device": {},
            "subsets": [], "real_tensor": None, "throughput": [],
            "errors": []}


RESULTS = fresh_results()
TOTAL_STEPS = [2 * (15 + 6 + (0 if NO_MODEL else 5))]
STEP = [0]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=batchA done={STEP[0]} total={TOTAL_STEPS[0]} "
          f"value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec}, separators=(",", ":")),
          flush=True)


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


def pack_py_list(qvals, cand):
    encode, _ = ENCODERS[cand["name"]]
    codes = [encode(v) for v in qvals]
    return pack_codes(codes, 4 if cand["name"].startswith("fp4") else 8)


def codes_np(qvals_np, cand):
    encode, _ = ENCODERS[cand["name"]]
    uniq, inv = np.unique(qvals_np, return_inverse=True)
    lut = np.array([encode(float(u)) for u in uniq], dtype=np.uint32)
    return lut[inv]


class Gpu:
    def __init__(self, probe_spv, gemv_spv):
        self.cx = Compute(DEV_MATCH)
        self.probe_pipe, _ = self.cx.make_pipeline(probe_spv, 12)
        self.gemv_pipe, _ = self.cx.make_pipeline(gemv_spv, 16)

    def probe(self, fmt_code, mode, packed_a, packed_b, n):
        cx = self.cx
        buf_a = cx.make_buffer(max(len(packed_a), 4))
        buf_a.write(packed_a)
        buf_b = cx.make_buffer(max(len(packed_b), 4))
        buf_b.write(packed_b)
        out_floats = 32 if mode == 0 else n
        buf_o = cx.make_buffer(max(out_floats * 4, 4))
        cx.bind(self.probe_pipe, [buf_a, buf_b, buf_o])
        push = struct.pack("<III", fmt_code, mode, n)
        groups = 32 if mode == 0 else (n + 255) // 256
        cx.run(self.probe_pipe, push, groups)
        raw = buf_o.read(out_floats * 4)
        return list(struct.unpack(f"<{out_floats}f", raw))

    def gemv(self, fmt_code, packed_a, packed_b, rows, k, reps):
        cx = self.cx
        buf_a = cx.make_buffer(max(len(packed_a), 4))
        buf_a.write(packed_a)
        buf_b = cx.make_buffer(max(len(packed_b), 4))
        buf_b.write(packed_b)
        buf_o = cx.make_buffer(TP_GROUPS * 4)
        cx.bind(self.gemv_pipe, [buf_a, buf_b, buf_o])
        push = struct.pack("<IIII", fmt_code, rows, k, 1)
        cx.run(self.gemv_pipe, push, TP_GROUPS)  # warmup
        push = struct.pack("<IIII", fmt_code, rows, k, reps)
        secs = cx.run(self.gemv_pipe, push, TP_GROUPS)
        raw = buf_o.read(TP_GROUPS * 4)
        sink = math.fsum(struct.unpack(f"<{TP_GROUPS}f", raw))
        return secs, sink


def grade_pair(gpu, label, a_list, b_list):
    """Correctness grade of one (A, B) pair across all five formats."""
    out = []
    for name in FORMAT_ORDER:
        cand = FORMATS[name]
        qa = [quantize_one(x, cand) for x in a_list]
        qb = [quantize_one(x, cand) for x in b_list]
        kept = [i for i in range(len(a_list))
                if math.isfinite(qa[i]) and math.isfinite(qb[i])]
        rec = {"set": label, "format": name, "n_in": len(a_list),
               "kept": len(kept),
               "overflow_a": sum(1 for v in qa if math.isinf(v)),
               "overflow_b": sum(1 for v in qb if math.isinf(v))}
        if kept:
            ka = [qa[i] for i in kept]
            kb = [qb[i] for i in kept]
            packed_a = pack_py_list(ka, cand)
            packed_b = pack_py_list(kb, cand)
            code = FMT_CODE[name]
            dec_a = gpu.probe(code, 1, packed_a, packed_b, len(kept))
            dec_b = gpu.probe(code, 2, packed_a, packed_b, len(kept))
            mism_a = sum(1 for g, h in zip(dec_a, ka) if g != h)
            mism_b = sum(1 for g, h in zip(dec_b, kb) if g != h)
            partials = gpu.probe(code, 0, packed_a, packed_b, len(kept))
            gpu_dot = math.fsum(partials)
            anchor_q = math.fsum(x * y for x, y in zip(ka, kb))
            anchor_o = math.fsum(a_list[i] * b_list[i] for i in kept)
            rec.update({
                "decode_mismatch_a": mism_a, "decode_mismatch_b": mism_b,
                "gpu_dot": gpu_dot, "anchor_quantized_dot": anchor_q,
                "anchor_original_dot": anchor_o,
                "err_vs_quantized": (abs(gpu_dot - anchor_q) / abs(anchor_q)
                                     if anchor_q else None),
                "err_vs_original": (abs(gpu_dot - anchor_o) / abs(anchor_o)
                                    if anchor_o else None),
            })
        out.append(rec)
        result_line("subset", rec)
        progress(f"{label}-{name}")
    return out


def subsets_leg(gpu):
    sets = sim_value_sets()
    rng = random.Random(777)
    b_streams = {
        "house+unit": [rng.gauss(0.0, 1.0) for _ in range(len(sets["house+unit"]))],
        "weight_small": [rng.gauss(0.0, 0.05) for _ in range(len(sets["weight_small"]))],
        "wide": [rng.uniform(-300.0, 300.0) for _ in range(len(sets["wide"]))],
    }
    for label in ("house+unit", "weight_small", "wide"):
        RESULTS["subsets"].extend(grade_pair(gpu, label, sets[label],
                                             b_streams[label]))


def real_tensor_leg(gpu):
    rec = {"status": "not attempted"}
    try:
        paths = sorted(glob.glob(r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF\*.gguf"))
        chosen = None
        for path in paths:
            _meta, tensors, ds = read_directory(path)
            t = pick_tensor(tensors, 4_300_000)
            if t is not None:
                chosen = (path, t, ds)
                break
        if chosen is None:
            rec = {"status": "no Q4_K/Q6_K tensor with >= 4.3M elements found",
                   "files_scanned": [os.path.basename(p) for p in paths]}
            RESULTS["real_tensor"] = rec
            result_line("real_tensor", rec)
            for name in FORMAT_ORDER:
                progress(f"real-{name}-skipped")
            return
        path, t, ds = chosen
        vals, n = extract_tensor(path, t, ds, 4_200_000)
        rec = {"status": "ok", "file": os.path.basename(path),
               "tensor": t["name"], "type": t["type"], "dims": t["dims"],
               "extracted": int(n),
               "stats": {"mean": float(vals.mean()), "std": float(vals.std()),
                         "min": float(vals.min()), "max": float(vals.max())}}
        if t["type_id"] in (12, 14):
            conv = dequant_q4_k_scalar if t["type_id"] == 12 else dequant_q6_k_scalar
            per_block = 144 if t["type_id"] == 12 else 210
            with open(path, "rb") as fh:
                fh.seek(ds + t["offset"])
                raw = fh.read(per_block * 40)
            ref = conv(raw, 256 * 40)
            rec["dequant_scalar_check_max_diff"] = float(
                np.abs(ref - vals[:256 * 40]).max())
        grades = []
        v64 = vals.astype(np.float64)
        for name in FORMAT_ORDER:
            q = quantize_array_np(v64, FORMATS[name])
            g = {"format": name, **format_metrics(v64, q)}
            grades.append(g)
            result_line("real_format", {"tensor": t["name"], **g})
        rec["elementwise"] = grades
        a_list = [float(x) for x in vals[:8506]]
        b_list = [float(x) for x in vals[8506:17012]]
        rec["gpu_grade"] = grade_pair(gpu, "real", a_list, b_list)
        RESULTS["real_tensor"] = rec
    except Exception as exc:
        rec = {"status": f"failed: {type(exc).__name__}: {exc}"}
        RESULTS["real_tensor"] = rec
        RESULTS["errors"].append(rec["status"])
        result_line("real_tensor", rec)
        for name in FORMAT_ORDER:
            progress(f"real-{name}-failed")


def throughput_leg(gpu):
    rng = np.random.default_rng(4242)
    a_vals = rng.standard_normal(TP_ROWS * TP_K) * 0.05
    b_vals = rng.standard_normal(TP_K) * 0.3
    for name in FORMAT_ORDER + ["fp32"]:
        try:
            if name == "fp32":
                packed_a = a_vals.astype(np.float32).tobytes()
                packed_b = b_vals.astype(np.float32).tobytes()
                code = 5
            else:
                cand = FORMATS[name]
                qa = quantize_array_np(a_vals, cand)
                qb = quantize_array_np(b_vals, cand)
                if not (np.all(np.isfinite(qa)) and np.all(np.isfinite(qb))):
                    raise ValueError("non-finite quantized throughput values")
                packed_a = pack_codes(codes_np(qa, cand),
                                      4 if name.startswith("fp4") else 8)
                packed_b = pack_codes(codes_np(qb, cand),
                                      4 if name.startswith("fp4") else 8)
                code = FMT_CODE[name]
            secs, sink = gpu.gemv(code, packed_a, packed_b, TP_ROWS, TP_K,
                                  TP_REPS)
            elems = TP_ROWS * TP_K * TP_REPS
            rec = {"format": name, "rows": TP_ROWS, "k": TP_K, "reps": TP_REPS,
                   "seconds": secs, "gelem_per_s": elems / secs / 1e9,
                   "sink": sink}
        except Exception as exc:
            rec = {"format": name,
                   "error": f"{type(exc).__name__}: {exc}"}
            RESULTS["errors"].append(f"throughput {name}: {rec['error']}")
        RESULTS["throughput"].append(rec)
        result_line("throughput", rec)
        progress(f"throughput-{name}")


def run_one_device(match):
    global RESULTS, DEV_MATCH
    DEV_MATCH = match
    RESULTS = fresh_results()
    probe_spv = base64.b64decode(PROBE_SPV_B64)
    gemv_spv = base64.b64decode(GEMV_SPV_B64)
    gpu = Gpu(probe_spv, gemv_spv)
    cx = gpu.cx
    for idx, name, dtype in cx.devices:
        print(f"DEVICE {idx}: {name} (type {dtype})", flush=True)
    print(f"SELECTED index={cx.device_index} name={cx.device_name}",
          flush=True)
    RESULTS["device"] = {"index": cx.device_index, "name": cx.device_name,
                         "all": [n for _i, n, _t in cx.devices]}
    subsets_leg(gpu)
    if not NO_MODEL:
        real_tensor_leg(gpu)
    throughput_leg(gpu)
    return RESULTS


def main():
    print("ANYCHIP VULKAN BATCH B - packed-format probes on 5700 XT + iGPU",
          flush=True)
    combined = {"job": "anychip-vulkan-batchB-5700-igpu", "devices": {}}
    for match in ("5700", "Graphics"):
        try:
            res = run_one_device(match)
            combined["devices"][res["device"].get("name", match)] = res
        except Exception as exc:
            combined["devices"][match] = {
                "error": f"{type(exc).__name__}: {exc}"}
            print(f"DEVICE {match} FAILED: {type(exc).__name__}: {exc}",
                  flush=True)
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-batchB.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(combined, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    blob = json.dumps(combined, separators=(",", ":")).encode()
    print("RESULTS_JSON_B64_BEGIN", flush=True)
    b64 = base64.b64encode(blob).decode()
    for i in range(0, len(b64), 1000):
        print(b64[i:i + 1000], flush=True)
    print("RESULTS_JSON_B64_END", flush=True)
    print("=== ANYCHIP-VULKAN-BATCHB-5700-IGPU DONE (status=done) ===",
          flush=True)


main()
