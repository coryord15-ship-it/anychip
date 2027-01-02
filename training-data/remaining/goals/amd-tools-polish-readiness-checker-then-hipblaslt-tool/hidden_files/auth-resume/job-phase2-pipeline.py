#!/usr/bin/env python3
"""Phase 2 conversion pipeline (the critical path, built FIRST):
Qwen4-35B-A3B UD-Q4_K_M GGUF -> F16 (llama-quantize) -> per-candidate
damage -> Q8_0 (llama-quantize). Baseline = undamaged F16 through the
identical Q8_0 path (common-mode requantization).

Damage method: byte-level surgical rewrite. The damaged F16 file is a
byte-for-byte copy of the F16 master (identical header, KV, tensor
layout, types, shapes); only the DATA of damaged tensors is
overwritten with the quantize->dequantize image (authkit, fp64 math,
stored F16). Damaged F16 intermediates are deleted once their Q8_0
lands. DONE markers make every stage resume-safe.

Damage set (stated for the record): every weight tensor except
token_embd.weight and output.weight; 1D tensors (norms, biases) and
rope/freq tensors stay clean; 3D expert tensors are damaged per
expert 2D slice.

Desktop headroom rule: niced, OMP/MKL capped at 8.
Milestone outputs: artifact sizes, tensor counts, and a load-check of
the baseline F16->Q8_0 artifact (C1 config, one prompt).
"""
import json, os, shutil, subprocess, sys, time

os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

# ---- filled from recon (job-phase2-recon) ----
LLAMA_DIR = "__LLAMA_DIR__"
SUBJECT = "__SUBJECT_GGUF__"
GGUF_PY = "__GGUF_PY_DIR__"
# ----------------------------------------------
P2 = "/mnt/nvme-stage/auth-work/phase2"
F16 = f"{P2}/qwen4-f16.gguf"
ACT = "~/joe-link/activity.json"
ENV1 = "HIP_VISIBLE_DEVICES=0"
sys.path.insert(0, "~/amd-tools")
sys.path.insert(0, GGUF_PY)
os.makedirs(P2, exist_ok=True)

CANDS = ["f16_e4m11", "blk_int8el_b16_fp16", "B8-X2", "B8-X1",
         "blk_f8_e4m3_b32_fp16", "blk_int4el_b16_fp16", "B4-X1", "F4-X1"]
SKIP_NAMES = {"token_embd.weight", "output.weight"}

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def activity(progress, state="running"):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "9070 XT (gfx1201)",
                       "working_on": "spillover pipeline",
                       "started": time.strftime("%I:%M %p"),
                       "state": state, "progress": progress}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

def run(cmd, timeout=6900, heartbeat=True):
    hb(f"$ {cmd[:150]}")
    t0 = time.time()
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    tail = []
    while True:
        line = p.stdout.readline()
        if line:
            tail.append(line)
            tail = tail[-30:]
            if heartbeat and int(time.time() - t0) % 60 < 2:
                pass
        elif p.poll() is not None:
            break
        if time.time() - t0 > timeout:
            p.kill()
            return -9, "".join(tail)
    return p.wait(), "".join(tail)

def quantize(src, dst, outtype):
    if os.path.exists(dst) and os.path.getsize(dst) > 1e9:
        hb(f"quantize skip (exists): {os.path.basename(dst)}")
        return 0
    rc, out = run(f"{LLAMA_DIR}/llama-quantize {src} {dst} {outtype}")
    if rc == 0:
        hb(f"quantize OK -> {os.path.basename(dst)} "
           f"({os.path.getsize(dst)/1e9:.2f} GB)")
    else:
        hb(f"quantize FAILED rc={rc}: {out[-800:]}")
    return rc

# ---- stage 1: subject -> F16 ----
activity("stage 1: dequantize subject to F16")
if quantize(SUBJECT, F16, "F16") != 0:
    hb("ABORT: F16 dequantize failed")
    raise SystemExit(2)
hb(f"F16 master: {os.path.getsize(F16)/1e9:.2f} GB")

# ---- stage 2: baseline Q8_0 + load check ----
activity("stage 2: baseline Q8_0")
BASE_Q8 = f"{P2}/qwen4-q8_0-baseline.gguf"
if quantize(F16, BASE_Q8, "Q8_0") != 0:
    hb("ABORT: baseline Q8_0 failed")
    raise SystemExit(2)
activity("stage 2: baseline load check (C1)")
rc, out = run(f"{ENV1} {LLAMA_DIR}/llama-cli -m {BASE_Q8} -ngl 99 "
              f"--n-cpu-moe 20 -p 'The city of Paris is the capital of "
              f"France. The city of Berlin is the capital of' -n 16 "
              f"--temp 0 --no-warmup", timeout=1200)
hb(f"load check rc={rc}")
print(out[-1200:], flush=True)
if rc != 0:
    hb("ABORT: baseline Q8_0 load check failed")
    raise SystemExit(2)
hb("MILESTONE: pipeline baseline artifact load-checked OK")

# ---- stage 3: per-candidate damage + Q8_0 ----
import numpy as np
import authkit
from gguf import GGUFReader

reader = GGUFReader(F16)
tensors = reader.tensors
n_total = len(tensors)
dmg = [t for t in tensors
       if t.name not in SKIP_NAMES and len(t.shape) >= 2
       and "weight" in t.name]
hb(f"tensors total={n_total} damage-set={len(dmg)}")
del reader

def damage_f16(dst_path, cand):
    shutil.copyfile(F16, dst_path)
    r = GGUFReader(dst_path)
    by_name = {t.name: t for t in r.tensors}
    with open(dst_path, "r+b") as f:
        for i, t in enumerate(dmg):
            rt = by_name[t.name]
            arr = np.array(rt.data)  # logical shape, float16
            if arr.ndim == 2:
                q = authkit.quantize_matrix(
                    arr.astype(np.float64), cand)
                out = q.astype(np.float16)
            else:
                out = np.empty_like(arr)
                for s in range(arr.shape[0]):
                    out[s] = authkit.quantize_matrix(
                        arr[s].astype(np.float64), cand).astype(np.float16)
            f.seek(rt.data_offset)
            f.write(np.ascontiguousarray(out).tobytes())
            if (i + 1) % 60 == 0:
                hb(f"{cand}: {i+1}/{len(dmg)} tensors damaged")
                activity(f"damage — {cand}: tensor {i+1} of {len(dmg)}")
    del r

for cand in CANDS:
    q8 = f"{P2}/qwen4-q8_0-{cand}.gguf"
    done = f"{P2}/qwen4-q8_0-{cand}.DONE"
    if os.path.exists(done):
        hb(f"{cand}: already done, skip")
        continue
    activity(f"damage — {cand}")
    dmg_f16 = f"{P2}/qwen4-f16-{cand}.gguf"
    t0 = time.time()
    damage_f16(dmg_f16, cand)
    hb(f"{cand}: damaged F16 written in {time.time()-t0:.0f}s")
    activity(f"requantize — {cand} to Q8_0")
    if quantize(dmg_f16, q8, "Q8_0") != 0:
        hb(f"ABORT: Q8_0 requantize failed for {cand}")
        raise SystemExit(2)
    os.remove(dmg_f16)
    open(done, "w").write(cand + "\n")
    hb(f"{cand}: Q8_0 done ({os.path.getsize(q8)/1e9:.2f} GB)")

activity("pipeline complete", state="done")
hb("PIPELINE COMPLETE")
print(json.dumps({
    "f16_gb": round(os.path.getsize(F16) / 1e9, 2),
    "baseline_q8_gb": round(os.path.getsize(BASE_Q8) / 1e9, 2),
    "tensors_total": n_total,
    "tensors_damaged": len(dmg),
    "q8_files": {c: round(os.path.getsize(f"{P2}/qwen4-q8_0-{c}.gguf") / 1e9, 2)
                 for c in CANDS},
}, indent=1), flush=True)
