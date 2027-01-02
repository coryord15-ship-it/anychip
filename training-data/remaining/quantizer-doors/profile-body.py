import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import json, sys, time, hashlib, subprocess
import numpy as np
try:
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

OUTDIR = r"D:\our-exl3\doors"
sys.path.insert(0, r"D:\our-exl3\step1b")
sys.path.insert(0, OUTDIR)
import tq_ref as tq
import step1b_lib as lib
import doors_lib as dl

MASTER = r"D:\models\work\auth-phase2\qwen4-f16.gguf"
CB = np.load(r"D:\our-exl3\codebook\codebook_trellis_shared_had.npy")

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def res(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]

# ---- FIX (refire): the CUDA/HIP availability probe runs in an ISOLATED
# subprocess. In the original profiler this probe ran in-process
# (torch.cuda.is_available()) and died with an access violation
# (exit 3221225477 = 0xC0000005) on this ROCm-torch build, killing the
# whole profile after stage C. A crashed probe now just means
# "not available", with the evidence printed.
PROBE = ("import torch, json;"
         "a = torch.cuda.is_available();"
         "print(json.dumps({'available': bool(a),"
         " 'device': (torch.cuda.get_device_name(0) if a else None)}))")
t0 = time.time()
try:
    p = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=180)
    probe = {"rc": p.returncode, "stdout": (p.stdout or "").strip()[-200:],
             "stderr": (p.stderr or "").strip()[-200:], "s": round(time.time() - t0, 1)}
    try:
        pj = json.loads(probe["stdout"])
        cuda_ok, cuda_dev = bool(pj.get("available")), pj.get("device")
    except Exception:
        cuda_ok, cuda_dev = False, None
except Exception as e:
    probe = {"error": str(e)[:200]}
    cuda_ok, cuda_dev = False, None
res("torch_probe_isolated", probe=probe, cuda_available=cuda_ok, device=cuda_dev)

tensors, mbase = tq.gguf_header(MASTER)
NAME = "blk.0.attn_qkv_gate.weight"
W = tq.read_f16(MASTER, mbase, tensors[NAME])
log(f"loaded {NAME} {W.shape}")

t0 = time.time(); Wr = lib.rotate_tensor(W, 256); t_rot = time.time() - t0
t0 = time.time(); vecs, scales16, _ = lib.split_groups(Wr, 256); del Wr; t_split = time.time() - t0
G = vecs.shape[0]
flat = np.ascontiguousarray(vecs.reshape(-1, tq.D))
res("stage", stage="rotate", s=round(t_rot, 2)); res("stage", stage="split", s=round(t_split, 2))
log(f"vecs={flat.shape} groups={G}")
off = (np.arange(tq.NSUB) * tq.SUB)[None, None, :, None]
codes_by_path = {}

def finish_path(tag, idxTg, dstT):
    codes = lib.encode_viterbi_tables(idxTg, dstT)
    What_q = lib.dequant_from_codes(codes, CB, scales16, W.shape, 256)
    What = lib.rotate_tensor(What_q, 256)
    rl = round(tq.rel_l2(W, What), 5)
    codes_by_path[tag] = codes
    res("check", path=tag, rel_l2=rl, codes_sha=sha(codes))
    del What, What_q
    return codes

# A: tq._subset_nearest (argmin only)
t0 = time.time(); bj, dj = tq._subset_nearest(flat, CB); tA = time.time() - t0
res("stage", stage="subset_nearest_tq", s=round(tA, 2))
idxTg = (bj.reshape(G, 64, tq.NSUB, 1) + off).astype(np.int32)
dstT = dj.reshape(G, 64, tq.NSUB, 1)
t0 = time.time(); codesA = finish_path("A_tq_nearest", idxTg, dstT); tV = time.time() - t0
res("stage", stage="viterbi_tables_A", s=round(tV, 2))
del bj, dj, idxTg, dstT

# B: subset_topm_fast M=8 (current doors_lib path)
t0 = time.time(); idxT, dstT = lib.subset_topm_fast(flat, CB, M=8); tB = time.time() - t0
res("stage", stage="topm_fast_m8", s=round(tB, 2))
idxTg = idxT.reshape(G, 64, tq.NSUB, 8); dstTg = dstT.reshape(G, 64, tq.NSUB, 8)
codesB = finish_path("B_topm_m8", idxTg, dstTg)
del idxT, dstT, idxTg, dstTg

# C: torch CPU chunked argmin per subset
try:
    import torch
    torch.set_num_threads(8)
    Ct = torch.from_numpy(CB)
    cn = (CB * CB).sum(1)
    t0 = time.time()
    N = len(flat)
    bjT = np.empty((N, tq.NSUB), np.int32); djT = np.empty((N, tq.NSUB), np.float32)
    CH = 32768
    for i in range(0, N, CH):
        V = torch.from_numpy(flat[i:i + CH])
        dd = torch.from_numpy(cn)[None, :] - 2.0 * (V @ Ct.T) + (V * V).sum(1)[:, None]
        dd = dd.reshape(-1, tq.NSUB, tq.SUB)
        vals, inds = dd.min(dim=2)
        bjT[i:i + CH] = inds.numpy(); djT[i:i + CH] = vals.numpy()
        del V, dd, vals, inds
    tC = time.time() - t0
    res("stage", stage="torch_cpu_argmin", s=round(tC, 2))
    idxTg = (bjT.reshape(G, 64, tq.NSUB, 1) + off).astype(np.int32)
    dstT = djT.reshape(G, 64, tq.NSUB, 1)
    codesC = finish_path("C_torch_cpu", idxTg, dstT)
    del bjT, djT, idxTg, dstT

    # D: torch GPU only if the ISOLATED probe proved availability
    if cuda_ok:
        dev = "cuda"
        Cg = torch.from_numpy(CB).to(dev)
        cng = torch.from_numpy(cn).to(dev)
        t0 = time.time()
        bjG = np.empty((N, tq.NSUB), np.int32); djG = np.empty((N, tq.NSUB), np.float32)
        for i in range(0, N, CH):
            V = torch.from_numpy(flat[i:i + CH]).to(dev)
            dd = cng[None, :] - 2.0 * (V @ Cg.T) + (V * V).sum(1)[:, None]
            dd = dd.reshape(-1, tq.NSUB, tq.SUB)
            vals, inds = dd.min(dim=2)
            bjG[i:i + CH] = inds.cpu().numpy(); djG[i:i + CH] = vals.cpu().numpy()
            del V, dd, vals, inds
        torch.cuda.synchronize()
        tD2 = time.time() - t0
        res("stage", stage="torch_gpu_argmin", s=round(tD2, 2))
        idxTg = (bjG.reshape(G, 64, tq.NSUB, 1) + off).astype(np.int32)
        dstT = djG.reshape(G, 64, tq.NSUB, 1)
        finish_path("D_torch_gpu", idxTg, dstT)
        del bjG, djG, idxTg, dstT
    else:
        res("stage", stage="torch_gpu_argmin", s=None, skipped="probe_unavailable")
except Exception as e:
    import traceback; traceback.print_exc()
    res("torch_error", err=str(e)[:200])

# pairwise codes agreement (the encode-path equivalence evidence)
tags = list(codes_by_path.keys())
for i in range(len(tags)):
    for j in range(i + 1, len(tags)):
        a, b = codes_by_path[tags[i]], codes_by_path[tags[j]]
        diff = int((a != b).sum())
        res("codes_agree", a=tags[i], b=tags[j], diff=diff, total=int(a.size),
            diff_frac=round(diff / a.size, 6))

t0 = time.time(); b = dl.q8_0_bytes(np.zeros((2048, 2048), np.float32)); tq8 = time.time() - t0
res("stage", stage="q8_bytes_4M", s=round(tq8, 3))
print("PROGRESS label=door-profile done=1 total=1 value=done", flush=True)
log("=== DOOR PROFILE DONE (status=done) ===")
