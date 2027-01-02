# ==== AnyChip card 13: block-scaled fp4, shader-graded on the real
# blk.10 Qwen4 tensor (4,199,936 Q4_K weights, same extraction as
# batch A). Configs: e2m1/e1m2 x blocks 32/64/128 x scales
# max_fp32 (ideal) / max_e8m0. Per config: shader decode writeback ->
# element rel RMS; shader dots vs 8 seeded unit-gaussian activations
# (the sim's dot_rel_rms draws, seed 20261226) -> dot rel RMS; and
# the host sim grades the SAME full tensor for a direct comparison.
# Registered prediction: shader e2m1/b32/max_fp32 = 0.08-0.13 rel RMS.
import base64
import glob
import json
import math
import os
import struct

import numpy as np

ENCODERS = {name: build_encoder(FORMATS[name]) for name in FORMAT_ORDER}

GGUF_CAP = 4_200_000
GROUPS = 256
DRAWS = 8
DRAW_SEED = 20261226
RESULTS = {"job": "anychip-blockscale-fp4-shader",
           "prediction_e2m1_b32_ideal": [0.08, 0.13],
           "configs": [], "errors": []}
STEP = [0]
TOTAL = [0]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=blockscale done={STEP[0]} total={TOTAL[0]} "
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


def e8m0_scale(raw):
    if raw <= 0:
        return 1.0
    return float(2.0 ** math.ceil(math.log2(raw)))


def block_scales(vals, cand, blk, mode):
    n = len(vals)
    nblk = (n + blk - 1) // blk
    padded = np.zeros(nblk * blk)
    padded[:n] = vals
    blocks = padded.reshape(nblk, blk)
    amax = np.max(np.abs(blocks), axis=1)
    raw = amax / max_finite(cand)
    if mode == "max_fp32":
        s = raw.copy()
    else:
        s = np.array([e8m0_scale(r) for r in raw])
    s[amax == 0.0] = 1.0
    return s


def codes_for_scaled(vals, scales, blk, cand):
    n = len(vals)
    nblk = len(scales)
    padded = np.zeros(nblk * blk)
    padded[:n] = vals
    scaled = (padded.reshape(nblk, blk) / scales[:, None]).ravel()[:n]
    q = quantize_array_np(scaled, cand)
    encode, _table = ENCODERS[cand["name"]]
    uniq, inv = np.unique(q, return_inverse=True)
    lut = np.array([encode(float(u)) for u in uniq], dtype=np.uint32)
    return lut[inv]


def pack4(codes):
    codes = np.asarray(codes, dtype=np.uint32)
    pad = (-len(codes)) % 8
    if pad:
        codes = np.concatenate([codes, np.zeros(pad, np.uint32)])
    w = codes.reshape(-1, 8)
    word = np.zeros(len(w), np.uint32)
    for j in range(8):
        word |= w[:, j] << (4 * j)
    return word.tobytes()


class Bs:
    def __init__(self, match, lut_bytes):
        self.cx = Compute(match)
        self.pipe, _ = self.cx.make_pipeline(
            base64.b64decode(BS_SPV_B64), 20, n_buffers=5)
        self.lut = self.cx.make_buffer(len(lut_bytes))
        self.lut.write(lut_bytes)

    def _buf(self, data):
        b = self.cx.make_buffer(max(len(data), 4))
        b.write(data)
        return b

    def decode(self, fmt_code, pa, scales_b, n, blk):
        cx = self.cx
        ba, bs = self._buf(pa), self._buf(scales_b)
        bb = cx.make_buffer(4)
        bo = cx.make_buffer(n * 4)
        cx.bind(self.pipe, [ba, bs, bb, bo, self.lut])
        words = (n + 7) // 8
        groups = (words + 255) // 256
        cx.run(self.pipe, struct.pack("<IIIII", fmt_code, 1, n, 0, blk),
               groups)
        return np.frombuffer(bo.read(n * 4), dtype=np.float32).copy()

    def dot(self, fmt_code, pa, scales_b, b_bytes, k, blk):
        cx = self.cx
        ba, bs, bb = self._buf(pa), self._buf(scales_b), self._buf(b_bytes)
        bo = cx.make_buffer(GROUPS * 4)
        cx.bind(self.pipe, [ba, bs, bb, bo, self.lut])
        cx.run(self.pipe, struct.pack("<IIIII", fmt_code, 0, 0, k, blk),
               GROUPS)
        return math.fsum(struct.unpack(f"<{GROUPS}f",
                                       bo.read(GROUPS * 4)))


def main():
    print("ANYCHIP CARD 13 - BLOCK-SCALED FP4 SHADER PROBE", flush=True)
    paths = sorted(glob.glob(
        r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF\*.gguf"))
    vals = None
    tensor_name = None
    for path in paths:
        _meta, tensors, ds = read_directory(path)
        t = pick_tensor(tensors, 4_300_000)
        if t is None:
            continue
        v, n = extract_tensor(path, t, ds, GGUF_CAP)
        if n >= 4_000_000:
            vals, tensor_name = np.asarray(v, dtype=np.float64), t["name"]
            break
    if vals is None:
        RESULTS["errors"].append("tensor extraction failed")
        print("TENSOR_EXTRACTION_FAILED", flush=True)
        print("=== ANYCHIP-BLOCKSCALE-FP4-SHADER DONE (status=done) ===",
              flush=True)
        return
    RESULTS["tensor"] = tensor_name
    RESULTS["n_values"] = int(len(vals))
    print(f"TENSOR {tensor_name} n={len(vals)} "
          f"std={float(np.std(vals)):.5f}", flush=True)
    result_line("tensor", {"name": tensor_name, "n": int(len(vals)),
                           "std": float(np.std(vals))})

    rng = np.random.default_rng(DRAW_SEED)
    draws = [rng.standard_normal(len(vals)) for _ in range(DRAWS)]
    anchors = [float(np.dot(vals, a)) for a in draws]
    anchor_rms = math.sqrt(float(np.mean(np.square(anchors))))

    gpu = Bs("9070", build_lut())
    RESULTS["device"] = gpu.cx.device_name
    print(f"DEVICE -> index {gpu.cx.device_index} {gpu.cx.device_name}",
          flush=True)

    configs = [(fmt, blk, mode)
               for fmt in ("fp4_e2m1", "fp4_e1m2")
               for blk in (32, 64, 128)
               for mode in ("max_fp32", "max_e8m0")]
    TOTAL[0] = len(configs)
    denom = math.sqrt(float(np.mean(vals ** 2)))
    for fmt_name, blk, mode in configs:
        cand = FORMATS[fmt_name]
        scales = block_scales(vals, cand, blk, mode)
        codes = codes_for_scaled(vals, scales, blk, cand)
        pa = pack4(codes)
        scales_b = scales.astype(np.float32).tobytes()
        dec = gpu.decode(FMT_CODE[fmt_name], pa, scales_b, len(vals),
                         blk).astype(np.float64)
        # host reference dequantization (fp64) for the mismatch count
        nblk = len(scales)
        padded = np.zeros(nblk * blk)
        blocks = codes.astype(np.uint32)
        _enc, table = ENCODERS[fmt_name]
        tvals = np.array([table[int(c)] for c in range(16)])
        ref = (tvals[blocks].reshape(-1)[:len(vals)]
               * np.repeat(scales, blk)[:len(vals)])
        near = int(np.sum(np.abs(dec - ref)
                          > 1e-6 * np.maximum(1.0, np.abs(ref))))
        elem_rms = float(np.sqrt(np.mean((dec - vals) ** 2)) / denom)
        errs = []
        for a in draws:
            d = gpu.dot(FMT_CODE[fmt_name], pa, scales_b,
                        a.astype(np.float32).tobytes(), len(vals), blk)
            errs.append(d)
        # dot error uses fp64 anchors; per-draw shader-vs-anchor diffs
        diffs = [e - a0 for e, a0 in zip(errs, anchors)]
        dot_rms = float(math.sqrt(float(np.mean(np.square(diffs))))
                        / anchor_rms)
        # host sim on the same full tensor (its own dequant path)
        sim_q = (tvals[blocks].reshape(-1)[:len(vals)]
                 * np.repeat(scales, blk)[:len(vals)])
        sim_elem = float(np.sqrt(np.mean((sim_q - vals) ** 2)) / denom)
        sim_diffs = [float(np.dot(sim_q, a)) - a0
                     for a, a0 in zip(draws, anchors)]
        sim_dot = float(math.sqrt(float(np.mean(np.square(sim_diffs))))
                        / anchor_rms)
        rec = {"format": fmt_name, "block": blk, "scale_mode": mode,
               "shader_elem_rel_rms": elem_rms,
               "shader_dot_rel_rms": dot_rms,
               "sim_elem_rel_rms": sim_elem,
               "sim_dot_rel_rms": sim_dot,
               "decode_near_mismatches": near}
        RESULTS["configs"].append(rec)
        result_line("config", rec)
        progress(f"{fmt_name}-b{blk}-{mode}")
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-blockscale.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-BLOCKSCALE-FP4-SHADER DONE (status=done) ===",
          flush=True)


main()
