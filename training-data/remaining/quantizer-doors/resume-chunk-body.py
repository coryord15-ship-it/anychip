import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import hashlib, json, sys, time
import numpy as np
try:
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

CONFIG = __CFG__  # {"mode": "verify"|"chunk", "shard": int, "nshards": 24,
                  #  "budget_s": int, "verify_names": [..]}
MODE = CONFIG["mode"]

OUTDIR = r"D:\our-exl3\doors"
SHDIR = os.path.join(OUTDIR, "shadow")
PARTS = os.path.join(SHDIR, "parts")
os.makedirs(PARTS, exist_ok=True)
sys.path.insert(0, r"D:\our-exl3\step1b")
sys.path.insert(0, OUTDIR)
import step1b_lib as lib
import doors_lib as dl

MASTER = r"D:\models\work\auth-phase2\qwen4-f16.gguf"
CB = np.load(r"D:\our-exl3\codebook\codebook_trellis_shared_had.npy")

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def res(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

version, kvs, tensors, mbase = dl.gguf_read_full(MASTER)
names = list(tensors.keys())

def encode_tensor(name):
    dims, ty, off = tensors[name]
    t0 = time.time()
    num = 0.0; den = 0.0; npar = 0
    out = bytearray()
    if len(dims) == 3:
        W3 = dl.read_f16_any(MASTER, mbase, tensors[name])
        for e in range(W3.shape[0]):
            W = W3[e]
            What = dl.encode_matrix(W, CB, lib)
            num += float(((W - What) ** 2).sum()); den += float((W ** 2).sum())
            out += dl.q8_0_bytes(What); npar += W.size
            del W, What
        del W3
    else:
        W = dl.read_f16_any(MASTER, mbase, tensors[name])
        for r0 in range(0, W.shape[0], 8192):
            Wc = np.ascontiguousarray(W[r0:r0 + 8192])
            What = dl.encode_matrix(Wc, CB, lib)
            num += float(((Wc - What) ** 2).sum()); den += float((Wc ** 2).sum())
            out += dl.q8_0_bytes(What); npar += Wc.size
            del Wc, What
        del W
    return bytes(out), (num / den) ** 0.5 if den > 0 else 0.0, time.time() - t0, npar

def san(nm):
    return nm.replace("/", "_")

if MODE == "verify":
    ok_all = True
    for nm in CONFIG["verify_names"]:
        pf = os.path.join(PARTS, san(nm) + ".q8")
        if not os.path.exists(pf):
            res("verify", name=nm, match=False, err="part missing"); ok_all = False; continue
        data, rl, sec, npar = encode_tensor(nm)
        mine = hashlib.sha256(data).hexdigest()
        theirs = hashlib.sha256(open(pf, "rb").read()).hexdigest()
        res("verify", name=nm, match=(mine == theirs), serial_sha=mine, part_sha=theirs,
            seconds=round(sec, 1), params=npar)
        log(f"VERIFY {nm}: match={mine == theirs} ({sec:.0f}s)")
        if mine != theirs:
            ok_all = False
    print("PROGRESS label=door3-verify done=1 total=1 value=done", flush=True)
    log(f"=== DOOR3 VERIFY DONE ok={ok_all} ===")
    sys.exit(0 if ok_all else 3)

elif MODE == "chunk":
    shard, nsh = CONFIG["shard"], CONFIG["nshards"]
    budget = float(CONFIG.get("budget_s", 5200))
    man_path = os.path.join(SHDIR, f"manifest-{shard}.json")
    man = {}
    if os.path.exists(man_path):
        man = json.load(open(man_path))
    todo = [nm for i, nm in enumerate(names)
            if dl.recipe_eligible(nm, tensors[nm][0], tensors[nm][1])
            and i % nsh == shard and nm not in man]
    rem_params = sum(int(np.prod(tensors[nm][0])) for nm in todo)
    res("todo", shard=shard, tensors=len(todo), params=rem_params, already=len(man))
    log(f"shard {shard}/{nsh}: {len(todo)} tensors to do ({rem_params} params), {len(man)} already done")
    t_start = time.time()
    did = 0
    for k, nm in enumerate(todo):
        if k > 0 and time.time() - t_start > budget:
            log(f"budget {budget:.0f}s reached after {did} tensors - stopping clean")
            break
        print(f"PROGRESS label=door3-resume-s{shard} done={k} total={len(todo)} value={nm}", flush=True)
        data, rl, sec, npar = encode_tensor(nm)
        pf = os.path.join(PARTS, san(nm) + ".q8")
        with open(pf, "wb") as f:
            f.write(data)
        dims, ty, _ = tensors[nm]
        man[nm] = {"part": pf, "len": len(data), "type_id": 8, "dims": list(dims),
                   "recipe": True, "rel_l2": rl, "params": npar, "seconds": sec}
        with open(man_path, "w") as f:
            json.dump(man, f, indent=1)
        did += 1
        res("tensor", name=nm, rel_l2=round(rl, 5), seconds=round(sec, 1), params=npar)
        log(f"S{shard} {nm}: rel_l2={rl:.5f} {sec:.0f}s ({did} this chunk)")
    left = [nm for nm in todo[did:]]
    left_params = sum(int(np.prod(tensors[nm][0])) for nm in left)
    res("chunk_done", shard=shard, did=did, remaining=len(left), remaining_params=left_params,
        wall=round(time.time() - t_start, 1))
    print(f"PROGRESS label=door3-resume-s{shard} done={did} total={len(todo)} value=chunk-done", flush=True)
    log(f"=== DOOR3 RESUME CHUNK S{shard} DONE did={did} remaining={len(left)} ===")
