# ==== AnyChip card 12: packed-dot v2 (vectorized LUT unpack + int-dot
# fast path), judged against batch A's fp32 bar of 108.9 Gelem/s.
# Legs per device: (1) v2 LUT decode check on batch A's synthetic sets
# (0 mismatches required) + single-row dot check vs the fp64 anchor;
# (2) throughput at batch A's shape: v1 fp32 (same-session reference),
# v1 scalar fp8_e4m3 (bridge to batch A), v2 x 5 formats, int8 sdot.
import base64
import json
import math
import os
import random
import struct

import numpy as np

DEVICES = os.environ.get("ANYCHIP_DEVICES", "9070,5700,Graphics").split(",")
TP_ROWS = int(os.environ.get("ANYCHIP_TP_ROWS", "1024"))
TP_K = int(os.environ.get("ANYCHIP_TP_K", "4096"))
TP_REPS = int(os.environ.get("ANYCHIP_TP_REPS", "8"))
TP_GROUPS = 256
BAR_FP32 = 108.9

ENCODERS = {name: build_encoder(FORMATS[name]) for name in FORMAT_ORDER}
RESULTS = {"job": "anychip-packed-dot-v2", "bar_fp32_gelem_s": BAR_FP32,
           "devices": [], "errors": []}
STEP = [0]
TOTAL = [0]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=packeddot done={STEP[0]} total={TOTAL[0]} "
          f"value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def build_lut():
    lut = np.zeros(5 * 256, dtype=np.float32)
    for name in FORMAT_ORDER:
        _enc, table = ENCODERS[name]
        f = FMT_CODE[name]
        bits = 4 if name.startswith("fp4") else 8
        for code in range(2 ** bits):
            v = table[code]
            lut[f * 256 + code] = np.float32(v) if math.isfinite(v) else v
    return lut.tobytes()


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
    def __init__(self, match, lut_bytes):
        self.cx = Compute(match)
        self.v1_pipe, _ = self.cx.make_pipeline(
            base64.b64decode(GEMV_SPV_B64), 16)
        self.v2_pipe, _ = self.cx.make_pipeline(
            base64.b64decode(GEMV2_SPV_B64), 20, n_buffers=4)
        self.lut_buf = self.cx.make_buffer(len(lut_bytes))
        self.lut_buf.write(lut_bytes)
        self.i8_cx = None
        self.i8_pipe = None
        try:
            self.i8_cx = Compute(match, int_dot=True)
            self.i8_pipe, _ = self.i8_cx.make_pipeline(
                base64.b64decode(GEMV_I8_SPV_B64), 12)
        except Exception as exc:
            RESULTS["errors"].append(
                f"int8 pipeline {match}: {type(exc).__name__}: {exc}")
            result_line("int8_unavailable",
                        {"match": match, "error": str(exc)})

    def _buf(self, data):
        b = self.cx.make_buffer(max(len(data), 4))
        b.write(data)
        return b

    def v1_gemv(self, fmt_code, pa, pb, rows, k, reps):
        cx = self.cx
        ba, bb = self._buf(pa), self._buf(pb)
        bo = cx.make_buffer(TP_GROUPS * 4)
        cx.bind(self.v1_pipe, [ba, bb, bo])
        cx.run(self.v1_pipe, struct.pack("<IIII", fmt_code, rows, k, 1),
               TP_GROUPS)
        secs = cx.run(self.v1_pipe,
                      struct.pack("<IIII", fmt_code, rows, k, reps),
                      TP_GROUPS)
        sink = math.fsum(struct.unpack(f"<{TP_GROUPS}f",
                                       bo.read(TP_GROUPS * 4)))
        return secs, sink

    def v2_decode(self, fmt_code, mode, pa, pb, n):
        cx = self.cx
        ba, bb = self._buf(pa), self._buf(pb)
        bo = cx.make_buffer(max(n * 4, 4))
        cx.bind(self.v2_pipe, [ba, bb, bo, self.lut_buf])
        per_word = 8 if fmt_code <= 1 else 4
        words = (n + per_word - 1) // per_word
        groups = (words + 255) // 256
        cx.run(self.v2_pipe,
               struct.pack("<IIIII", fmt_code, mode, n, 0, 0), groups)
        return list(struct.unpack(f"<{n}f", bo.read(n * 4)))

    def v2_dot1(self, fmt_code, pa, pb, k):
        cx = self.cx
        ba, bb = self._buf(pa), self._buf(pb)
        bo = cx.make_buffer(TP_GROUPS * 4)
        cx.bind(self.v2_pipe, [ba, bb, bo, self.lut_buf])
        cx.run(self.v2_pipe,
               struct.pack("<IIIII", fmt_code, 0, 1, k, 1), 1)
        return struct.unpack("<f", bo.read(4))[0]

    def v2_gemv(self, fmt_code, pa, pb, rows, k, reps):
        cx = self.cx
        ba, bb = self._buf(pa), self._buf(pb)
        bo = cx.make_buffer(TP_GROUPS * 4)
        cx.bind(self.v2_pipe, [ba, bb, bo, self.lut_buf])
        cx.run(self.v2_pipe,
               struct.pack("<IIIII", fmt_code, 0, rows, k, 1), TP_GROUPS)
        secs = cx.run(self.v2_pipe,
                      struct.pack("<IIIII", fmt_code, 0, rows, k, reps),
                      TP_GROUPS)
        sink = math.fsum(struct.unpack(f"<{TP_GROUPS}f",
                                       bo.read(TP_GROUPS * 4)))
        return secs, sink

    def i8_gemv(self, pa, pb, rows, k, reps, groups=TP_GROUPS):
        cx = self.i8_cx
        ba = cx.make_buffer(max(len(pa), 4))
        ba.write(pa)
        bb = cx.make_buffer(max(len(pb), 4))
        bb.write(pb)
        bo = cx.make_buffer(groups * 4)
        cx.bind(self.i8_pipe, [ba, bb, bo])
        cx.run(self.i8_pipe, struct.pack("<III", rows, k, 1), groups)
        secs = cx.run(self.i8_pipe, struct.pack("<III", rows, k, reps),
                      groups)
        sink = math.fsum(struct.unpack(f"<{groups}f", bo.read(groups * 4)))
        return secs, sink


def decode_check_leg(gpu, dev_rec):
    sets = sim_value_sets()
    rng = random.Random(777)
    b_streams = {
        "house+unit": [rng.gauss(0.0, 1.0)
                       for _ in range(len(sets["house+unit"]))],
        "weight_small": [rng.gauss(0.0, 0.05)
                         for _ in range(len(sets["weight_small"]))],
        "wide": [rng.uniform(-300.0, 300.0)
                 for _ in range(len(sets["wide"]))],
    }
    total_mism = 0
    for label in ("house+unit", "weight_small", "wide"):
        a_list, b_list = sets[label], b_streams[label]
        for name in FORMAT_ORDER:
            cand = FORMATS[name]
            qa = [quantize_one(x, cand) for x in a_list]
            qb = [quantize_one(x, cand) for x in b_list]
            kept = [i for i in range(len(a_list))
                    if math.isfinite(qa[i]) and math.isfinite(qb[i])]
            ka = [qa[i] for i in kept]
            kb = [qb[i] for i in kept]
            bits = 4 if name.startswith("fp4") else 8
            pa = pack_codes(codes_np(np.array(ka), cand), bits)
            pb = pack_codes(codes_np(np.array(kb), cand), bits)
            code = FMT_CODE[name]
            dec_a = gpu.v2_decode(code, 1, pa, pb, len(ka))
            dec_b = gpu.v2_decode(code, 2, pa, pb, len(kb))
            mism = (sum(1 for g, h in zip(dec_a, ka) if g != h)
                    + sum(1 for g, h in zip(dec_b, kb) if g != h))
            total_mism += mism
            # single-row dot check over the kept values, zero-padded
            pad = (-len(ka)) % 8
            ka_p = ka + [0.0] * pad
            kb_p = kb + [0.0] * pad
            pa_p = pack_codes(codes_np(np.array(ka_p), cand), bits)
            pb_p = pack_codes(codes_np(np.array(kb_p), cand), bits)
            gpu_dot = gpu.v2_dot1(code, pa_p, pb_p, len(ka_p))
            anchor = math.fsum(x * y for x, y in zip(ka, kb))
            rel = (abs(gpu_dot - anchor) / abs(anchor)) if anchor else 0.0
            rec = {"set": label, "format": name, "kept": len(kept),
                   "decode_mismatches": mism, "dot_rel_err": rel}
            dev_rec["decode_checks"].append(rec)
            result_line("decode_check",
                        {"device": gpu.cx.device_name, **rec})
            progress(f"decode-{label}-{name}")
    dev_rec["decode_mismatches_total"] = total_mism
    return total_mism


def throughput_leg(gpu, dev_rec):
    rng = np.random.default_rng(4242)
    a_vals = rng.standard_normal(TP_ROWS * TP_K) * 0.05
    b_vals = rng.standard_normal(TP_K) * 0.3
    elems = TP_ROWS * TP_K * TP_REPS

    def rec_tp(label, secs, sink=None):
        rec = {"variant": label, "seconds": secs,
               "gelem_per_s": elems / secs / 1e9, "sink": sink}
        dev_rec["throughput"].append(rec)
        result_line("throughput", {"device": gpu.cx.device_name, **rec})
        progress(f"tp-{label}")
        return rec

    # v1 fp32 same-session reference
    secs, sink = gpu.v1_gemv(5, a_vals.astype(np.float32).tobytes(),
                             b_vals.astype(np.float32).tobytes(),
                             TP_ROWS, TP_K, TP_REPS)
    rec_tp("v1_fp32", secs, sink)
    # v1 scalar fp8_e4m3 bridge to batch A
    cand = FORMATS["fp8_e4m3"]
    qa = quantize_array_np(a_vals, cand)
    qb = quantize_array_np(b_vals, cand)
    secs, sink = gpu.v1_gemv(FMT_CODE["fp8_e4m3"],
                             pack_codes(codes_np(qa, cand), 8),
                             pack_codes(codes_np(qb, cand), 8),
                             TP_ROWS, TP_K, TP_REPS)
    rec_tp("v1_fp8_e4m3_scalar", secs, sink)
    # v2, all five formats
    for name in FORMAT_ORDER:
        cand = FORMATS[name]
        qa = quantize_array_np(a_vals, cand)
        qb = quantize_array_np(b_vals, cand)
        bits = 4 if name.startswith("fp4") else 8
        secs, sink = gpu.v2_gemv(FMT_CODE[name],
                                 pack_codes(codes_np(qa, cand), bits),
                                 pack_codes(codes_np(qb, cand), bits),
                                 TP_ROWS, TP_K, TP_REPS)
        rec_tp(f"v2_{name}", secs, sink)
    # int8 sdot fast path
    if gpu.i8_pipe is not None:
        sa = float(np.max(np.abs(a_vals))) / 127.0
        sb = float(np.max(np.abs(b_vals))) / 127.0
        ca = np.clip(np.round(a_vals / sa), -127, 127).astype(np.int8)
        cb = np.clip(np.round(b_vals / sb), -127, 127).astype(np.int8)
        pa = ca.view(np.uint8).tobytes()
        pb = cb.view(np.uint8).tobytes()
        # liveness: single-row int dot must equal the host int anchor
        _s, sink1 = gpu.i8_gemv(pa[:TP_K], pb, 1, TP_K, 1, groups=1)
        anchor_int = int(np.sum(ca[:TP_K].astype(np.int64)
                                * cb.astype(np.int64)))
        live_rel = (abs(sink1 - anchor_int) / abs(anchor_int)
                    if anchor_int else 0.0)
        dq_a = (ca.astype(np.float64) * sa)
        dq_b = (cb.astype(np.float64) * sb)
        err_a = float(np.sqrt(np.mean((dq_a - a_vals) ** 2))
                      / np.sqrt(np.mean(a_vals ** 2)))
        err_b = float(np.sqrt(np.mean((dq_b - b_vals) ** 2))
                      / np.sqrt(np.mean(b_vals ** 2)))
        secs, sink = gpu.i8_gemv(pa, pb, TP_ROWS, TP_K, TP_REPS)
        rec = rec_tp("int8_sdot", secs, sink)
        rec.update({"liveness_dot_rel_err": live_rel,
                    "int8_elem_rel_rms_a": err_a,
                    "int8_elem_rel_rms_b": err_b,
                    "scale_a": sa, "scale_b": sb})
        result_line("int8_grade", {"device": gpu.cx.device_name, **rec})


def main():
    print("ANYCHIP CARD 12 - PACKED-DOT V2", flush=True)
    lut_bytes = build_lut()
    n_dev = len(DEVICES)
    TOTAL[0] = n_dev * (15 + 8)
    for match in DEVICES:
        dev_rec = {"match": match, "decode_checks": [], "throughput": []}
        try:
            gpu = Gpu(match, lut_bytes)
            dev_rec["device"] = gpu.cx.device_name
            dev_rec["index"] = gpu.cx.device_index
            dev_rec["all_devices"] = [n for _i, n, _t in gpu.cx.devices]
            print(f"DEVICE {match!r} -> index {gpu.cx.device_index} "
                  f"{gpu.cx.device_name}", flush=True)
            result_line("device", {"match": match,
                                   "name": gpu.cx.device_name,
                                   "index": gpu.cx.device_index})
            decode_check_leg(gpu, dev_rec)
            throughput_leg(gpu, dev_rec)
            if match == "9070":
                tp = {r["variant"]: r["gelem_per_s"]
                      for r in dev_rec["throughput"]}
                best_packed = max(
                    (v, k) for k, v in tp.items() if k.startswith("v2_"))
                dev_rec["bar"] = {
                    "bar_fp32_batchA": BAR_FP32,
                    "v1_fp32_same_session": tp.get("v1_fp32"),
                    "best_packed_v2": {"variant": best_packed[1],
                                       "gelem_per_s": best_packed[0]},
                    "bar_cleared": best_packed[0] > BAR_FP32}
                result_line("bar", dev_rec["bar"])
        except Exception as exc:
            dev_rec["error"] = f"{type(exc).__name__}: {exc}"
            RESULTS["errors"].append(f"{match}: {dev_rec['error']}")
            result_line("device_error", dev_rec)
        RESULTS["devices"].append(dev_rec)
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-packeddot.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-PACKED-DOT-V2 DONE (status=done) ===", flush=True)


main()
