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

version, kvs, tensors, mbase = dl.gguf_read_full(MASTER)
inv = {nm: {"dims": list(d), "type": t, "n": int(np.prod(d))} for nm, (d, t, o) in tensors.items()}

def q4k_rel(W):
    raw = tq.quantize_q4_k_ref(np.ascontiguousarray(W, dtype=np.float32))
    dec = tq.dequant_q4_k(raw, W.size).reshape(W.shape)
    return tq.rel_l2(W, dec)

def grade_2d(W):
    What = dl.encode_matrix(W, CB, lib)
    return tq.rel_l2(W, What), q4k_rel(W)

def grade_tensor(name):
    """Returns dict with tq3 rel_l2 (pooled), q4k rel_l2 (pooled), worst-slice ratio."""
    dims, ty, off = tensors[name]
    if len(dims) == 3:
        W3 = dl.read_f16_any(MASTER, mbase, tensors[name])
        num = den = 0.0; qnum = 0.0; worst = 0.0
        for e in range(W3.shape[0]):
            W = W3[e]
            What = dl.encode_matrix(W, CB, lib)
            raw = tq.quantize_q4_k_ref(np.ascontiguousarray(W))
            dec = tq.dequant_q4_k(raw, W.size).reshape(W.shape)
            et = float(((W - What) ** 2).sum()); eq = float(((W - dec) ** 2).sum()); dd = float((W ** 2).sum())
            num += et; qnum += eq; den += dd
            worst = max(worst, (et / dd) ** 0.5 / max((eq / dd) ** 0.5, 1e-12))
            del W, What, dec
        del W3
        return {"tq3": (num / den) ** 0.5, "q4k": (qnum / den) ** 0.5,
                "ratio": ((num / den) ** 0.5) / ((qnum / den) ** 0.5), "worst_slice_ratio": worst}
    W = dl.read_f16_any(MASTER, mbase, tensors[name])
    t_r, q_r = grade_2d(W)
    del W
    return {"tq3": t_r, "q4k": q_r, "ratio": t_r / q_r, "worst_slice_ratio": t_r / q_r}

CLASSES = {
    "attn_qkv_gate": ["blk.1.attn_qkv_gate.weight", "blk.20.attn_qkv_gate.weight", "blk.40.attn_qkv_gate.weight"],
    "ffn_gate_exps": ["blk.0.ffn_gate_exps.weight", "blk.20.ffn_gate_exps.weight", "blk.40.ffn_gate_exps.weight"],
    "ffn_up_exps": ["blk.0.ffn_up_exps.weight", "blk.20.ffn_up_exps.weight", "blk.40.ffn_up_exps.weight"],
    "ffn_down_exps": ["blk.0.ffn_down_exps.weight", "blk.20.ffn_down_exps.weight", "blk.40.ffn_down_exps.weight"],
    "ffn_gate_shexp": ["blk.0.ffn_gate_shexp.weight", "blk.20.ffn_gate_shexp.weight"],
    "ffn_up_shexp": ["blk.0.ffn_up_shexp.weight", "blk.20.ffn_up_shexp.weight"],
    "ffn_down_shexp": ["blk.0.ffn_down_shexp.weight", "blk.20.ffn_down_shexp.weight"],
    "ssm_out": ["blk.0.ssm_out.weight", "blk.20.ssm_out.weight", "blk.40.ssm_out.weight"],
    "attn_q": ["blk.3.attn_q.weight", "blk.19.attn_q.weight"],
    "attn_k": ["blk.3.attn_k.weight", "blk.19.attn_k.weight"],
    "attn_v": ["blk.3.attn_v.weight", "blk.19.attn_v.weight"],
    "attn_output": ["blk.3.attn_output.weight", "blk.19.attn_output.weight"],
    "indexer_q": ["blk.3.indexer.q_proj.weight", "blk.19.indexer.q_proj.weight"],
    "indexer_k": ["blk.3.indexer.k_proj.weight", "blk.19.indexer.k_proj.weight"],
    "hc_attn_up": ["blk.0.hc_attn_up.weight", "blk.20.hc_attn_up.weight"],
    "hc_attn_down_inject": ["blk.0.hc_attn_down_inject.weight", "blk.20.hc_attn_down_inject.weight"],
    "hc_ffn_up": ["blk.0.hc_ffn_up.weight", "blk.20.hc_ffn_up.weight"],
    "hc_ffn_down_inject": ["blk.0.hc_ffn_down_inject.weight", "blk.20.hc_ffn_down_inject.weight"],
    "ple_key": ["blk.1.ple_key.weight"],
    "ple_value": ["blk.1.ple_value.weight"],
    "ssm_beta_alpha": ["blk.0.ssm_beta_alpha.weight"],
}

out_path = os.path.join(OUTDIR, "door1-classes.json")
results = {}
if os.path.exists(out_path):
    results = json.load(open(out_path))
results.setdefault("classes", {})

todo = [(c, n) for c, ns in CLASSES.items() for n in ns
        if n in tensors and n not in results["classes"].get(c, {})]
log(f"door1 grade: {len(todo)} tensors queued")
for k, (cls, nm) in enumerate(todo):
    print(f"PROGRESS label=door1-grade done={k} total={len(todo)} value={nm}", flush=True)
    dims, ty, _ = tensors[nm]
    if not dl.recipe_eligible(nm, dims, ty):
        results["classes"].setdefault(cls, {})[nm] = {"ineligible": True, "dims": list(dims), "type": ty}
        res("ineligible", cls=cls, name=nm, dims=list(dims), type=ty)
        continue
    t0 = time.time()
    g = grade_tensor(nm)
    g["seconds"] = round(time.time() - t0, 1); g["params"] = inv[nm]["n"]
    results["classes"].setdefault(cls, {})[nm] = g
    with open(out_path, "w") as f:
        json.dump(results, f, indent=1)
    res("grade", cls=cls, name=nm, tq3=round(g["tq3"], 5), q4k=round(g["q4k"], 5),
        ratio=round(g["ratio"], 3), worst=round(g["worst_slice_ratio"], 3), seconds=g["seconds"])
    log(f"{cls} {nm}: ratio={g['ratio']:.3f} ({g['seconds']:.0f}s)")

# output.weight: chunked grade (3 row-chunks)
if "output.weight" not in results.get("classes", {}).get("output", {}):
    nm = "output.weight"
    W = dl.read_f16_any(MASTER, mbase, tensors[nm])
    rows = W.shape[0]
    chunks = [(0, 8192), (rows // 2, rows // 2 + 8192), (rows - 8192, rows)]
    tqs = []; qks = []
    for a, b in chunks:
        t_r, q_r = grade_2d(np.ascontiguousarray(W[a:b]))
        tqs.append(t_r); qks.append(q_r)
    g = {"tq3": float(np.mean(tqs)), "q4k": float(np.mean(qks)),
         "ratio": float(np.mean(tqs) / np.mean(qks)), "worst_slice_ratio": float(np.max(np.array(tqs) / np.array(qks))),
         "params": inv[nm]["n"], "chunked": True}
    results["classes"].setdefault("output", {})[nm] = g
    with open(out_path, "w") as f:
        json.dump(results, f, indent=1)
    res("grade", cls="output", name=nm, ratio=round(g["ratio"], 3))
    del W

# class params totals from inventory (for mixed-layout accounting)
tot = {}
for nm, d in inv.items():
    parts = nm.split(".")
    key = "blk.*." + ".".join(parts[2:]) if parts[0] == "blk" else nm
    tot[key] = tot.get(key, 0) + d["n"]
results["class_params"] = tot
with open(out_path, "w") as f:
    json.dump(results, f, indent=1)
print(f"PROGRESS label=door1-grade done={len(todo)} total={len(todo)} value=done", flush=True)
log("=== DOOR1 CLASS GRADE DONE (status=done) ===")
