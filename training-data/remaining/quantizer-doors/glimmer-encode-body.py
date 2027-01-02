import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import json, sys, time
import numpy as np
try:
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

CONFIG = __CFG__
MODE = CONFIG["mode"]  # "bench" | "shard" | "passthrough"

OUTDIR = r"D:\our-exl3\doors"
SHDIR = os.path.join(OUTDIR, "glimmer", "shadow")
PARTS = os.path.join(SHDIR, "parts")
os.makedirs(PARTS, exist_ok=True)
LIBDIR = r"D:\our-exl3\step1b"
sys.path.insert(0, LIBDIR)
sys.path.insert(0, OUTDIR)
import tq_ref as tq
import step1b_lib as lib
import doors_lib as dl

MASTER = r"D:\our-exl3\doors\glimmer\glimmer-master-f16.gguf"
CB = np.load(r"D:\our-exl3\codebook\codebook_trellis_shared_had.npy")

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def res(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

version, kvs, tensors, mbase = dl.gguf_read_full(MASTER)
names = list(tensors.keys())
log(f"master tensors={len(names)}")

def san(nm):
    return nm.replace("/", "_")

def encode_tensor(name):
    """Returns (q8 bytes, rel_l2, seconds, nparams). Encodes slice-by-slice."""
    dims, ty, off = tensors[name]
    t0 = time.time()
    num = 0.0; den = 0.0; npar = 0
    out = bytearray()
    if len(dims) == 3:
        W3 = dl.read_f16_any(MASTER, mbase, tensors[name])  # (nexp, rows, cols)
        for e in range(W3.shape[0]):
            W = W3[e]
            What = dl.encode_matrix(W, CB, lib)
            num += float(((W - What) ** 2).sum()); den += float((W ** 2).sum())
            out += dl.q8_0_bytes(What); npar += W.size
            del W, What
        del W3
    else:
        W = dl.read_f16_any(MASTER, mbase, tensors[name])  # (rows, cols)
        for r0 in range(0, W.shape[0], 8192):
            Wc = np.ascontiguousarray(W[r0:r0 + 8192])
            What = dl.encode_matrix(Wc, CB, lib)
            num += float(((Wc - What) ** 2).sum()); den += float((Wc ** 2).sum())
            out += dl.q8_0_bytes(What); npar += Wc.size
            del Wc, What
        del W
    return bytes(out), (num / den) ** 0.5 if den > 0 else 0.0, time.time() - t0, npar

if MODE == "bench":
    tests = ["blk.0.ffn_down.weight", "blk.51.attn_v.weight",
             "blk.30.ffn_up.weight", "blk.10.ffn_gate.weight", "blk.25.attn_q.weight"]
    for nm in tests:
        dims, ty, _ = tensors[nm]
        if not dl.recipe_eligible(nm, dims, ty):
            res("bench_skip", name=nm, dims=list(dims), type=ty); continue
        data, rl, sec, npar = encode_tensor(nm)
        res("bench", name=nm, dims=list(dims), rel_l2=round(rl, 5),
            seconds=round(sec, 1), params=npar, q8_mb=round(len(data) / 2**20, 1))
        log(f"BENCH {nm}: rel_l2={rl:.5f} {sec:.0f}s")
    # q8_0 roundtrip sanity on one tensor
    W = tq.read_f16(MASTER, mbase, tensors["blk.0.ffn_gate.weight"])
    res("q8_roundtrip", rel_l2=dl.q8_0_roundtrip_rel_l2(W))
    # identify non-standard-typed tensors (raw-copy sizes come from offsets)
    offs = sorted((off, nm) for nm, (d, t, off) in tensors.items())
    fsize = os.path.getsize(MASTER)
    for i, (off, nm) in enumerate(offs):
        d, t, _ = tensors[nm]
        if t not in ("F16", "F32"):
            end = offs[i + 1][0] if i + 1 < len(offs) else fsize - mbase
            res("oddtype", name=nm, type=t, dims=list(d), bytes=end - off)
    print("PROGRESS label=door3-bench done=1 total=1 value=done", flush=True)
    log("=== DOOR3 BENCH DONE (status=done) ===")

elif MODE == "shard":
    shard, nsh = CONFIG["shard"], CONFIG["nshards"]
    man_path = os.path.join(SHDIR, f"manifest-{shard}.json")
    man = {}
    if os.path.exists(man_path):
        man = json.load(open(man_path))
    hold = {"output.weight"}
    try:
        smap = json.load(open(r"D:\our-exl3\doors\glimmer\sensitivity-map.json"))
        hold |= {r["name"] for r in smap["ranking"][:30]}
    except Exception as e:
        log(f"holdout map read failed: {e}")
    log(f"shard {shard}: holdout={len(hold)} matrices awaiting probe decision")
    todo = [nm for i, nm in enumerate(names)
            if dl.recipe_eligible(nm, tensors[nm][0], tensors[nm][1])
            and i % nsh == shard and nm not in man and nm not in hold]
    log(f"shard {shard}/{nsh}: {len(todo)} tensors to do, {len(man)} already done")
    for k, nm in enumerate(todo):
        print(f"PROGRESS label=door3-shard{shard} done={k} total={len(todo)} value={nm}", flush=True)
        data, rl, sec, npar = encode_tensor(nm)
        pf = os.path.join(PARTS, san(nm) + ".q8")
        with open(pf, "wb") as f:
            f.write(data)
        dims, ty, _ = tensors[nm]
        man[nm] = {"part": pf, "len": len(data), "type_id": 8, "dims": list(dims),
                   "recipe": True, "rel_l2": rl, "params": npar, "seconds": sec}
        with open(man_path, "w") as f:
            json.dump(man, f, indent=1)
        res("tensor", name=nm, rel_l2=round(rl, 5), seconds=round(sec, 1), params=npar)
        log(f"SHARD{shard} {nm}: rel_l2={rl:.5f} {sec:.0f}s ({k+1}/{len(todo)})")
    print(f"PROGRESS label=door3-shard{shard} done={len(todo)} total={len(todo)} value=done", flush=True)
    log(f"=== DOOR3 SHARD {shard} DONE (status=done) ===")

elif MODE == "passthrough":
    man_path = os.path.join(SHDIR, "manifest-pass.json")
    man = {}
    todo = [nm for nm in names if not dl.recipe_eligible(nm, tensors[nm][0], tensors[nm][1])]
    log(f"passthrough tensors: {len(todo)}")
    for nm in todo:
        dims, ty, off = tensors[nm]
        n = 1
        for d in dims: n *= d
        if nm in dl.EMBED_TABLES:
            # F16 -> Q8_0 in row chunks (dims[0]=cols fastest)
            cols = dims[0]
            rows_total = n // cols
            pf = os.path.join(PARTS, san(nm) + ".q8")
            if nm not in man:
                with open(pf, "wb") as f:
                    done_rows = 0
                    while done_rows < rows_total:
                        chunk_rows = min(4096, rows_total - done_rows)
                        raw = dl.read_raw(MASTER, mbase, off + done_rows * cols * 2, chunk_rows * cols * 2)
                        W = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(chunk_rows, cols)
                        f.write(dl.q8_0_bytes(W))
                        done_rows += chunk_rows
                man[nm] = {"part": pf, "len": (n // 32) * 34, "type_id": 8, "dims": list(dims),
                           "recipe": False, "params": n, "seconds": 0}
                log(f"PASS-Q8 {nm}: {man[nm]['len']/2**30:.2f} GiB")
        else:
            # byte length from GGUF offsets (exact for any type, incl. unknown)
            all_offs = sorted((o, n2) for n2, (d2, t2, o) in tensors.items())
            idx = [n2 for _, n2 in all_offs].index(nm)
            end = all_offs[idx + 1][0] if idx + 1 < len(all_offs) else os.path.getsize(MASTER) - mbase
            tid = dl.TYPE_IDS.get(ty)
            if tid is None and ty.startswith("T"):
                tid = int(ty[1:])
            man[nm] = {"src": MASTER, "src_off": mbase + off, "len": end - off,
                       "type_id": tid, "dims": list(dims),
                       "recipe": False, "params": n, "seconds": 0}
        with open(man_path, "w") as f:
            json.dump(man, f, indent=1)
        res("pass", name=nm, type=ty, dims=list(dims))
    print("PROGRESS label=door3-passthrough done=1 total=1 value=done", flush=True)
    log("=== DOOR3 PASSTHROUGH DONE (status=done) ===")
