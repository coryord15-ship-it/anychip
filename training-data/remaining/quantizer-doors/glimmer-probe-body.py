import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import base64, json, re, subprocess, sys, time
import numpy as np
try:
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

CONFIG = __CFG__  # {"mode": "list"|"background"|"probe", "name": str, "text_b64": str}
MODE = CONFIG["mode"]

OUTDIR = r"D:\our-exl3\doors"
GDIR = os.path.join(OUTDIR, "glimmer")
SHDIR = os.path.join(GDIR, "shadow")
PARTS = os.path.join(SHDIR, "parts")
os.makedirs(PARTS, exist_ok=True)
sys.path.insert(0, r"D:\our-exl3\step1b")
sys.path.insert(0, OUTDIR)
import tq_ref as tq
import step1b_lib as lib
import doors_lib as dl

MASTER = os.path.join(GDIR, "glimmer-master-f16.gguf")
BASE = os.path.join(GDIR, "glimmer-baseline-q4km.gguf")
CB = np.load(r"D:\our-exl3\codebook\codebook_trellis_shared_had.npy")
BIN = r"D:\tools\llamacpp-vulkan-current\llama-perplexity.exe"
CAL = os.path.join(GDIR, "calib-text.txt")
ENCJ = os.path.join(SHDIR, "probe-enc.json")

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def res(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

def san(nm):
    return nm.replace("/", "_")

def holdout_names():
    hold = {"output.weight"}
    smap = json.load(open(os.path.join(GDIR, "sensitivity-map.json")))
    hold |= {r["name"] for r in smap["ranking"][:30]}
    return hold

def run_ppl(model):
    cmd = [BIN, "-m", model, "-f", CAL, "-c", "512", "-ngl", "99", "--flash-attn", "on"]
    env = dict(os.environ); env["GGML_VK_VISIBLE_DEVICES"] = "0"; env["TENSILE_AUTO_GSU_ALGO"] = "1"
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=3000)
    tail = (p.stdout + "\n" + p.stderr)[-3000:]
    m = re.findall(r"Final estimate: PPL = ([0-9.]+)", tail)
    ppl = float(m[-1]) if m else None
    log(f"ppl {os.path.basename(model)}: {ppl} ({time.time()-t0:.0f}s rc={p.returncode})")
    if ppl is None:
        log("PPL TAIL: " + tail.replace("\n", " | ")[:1500])
    return ppl

if MODE == "list":
    version, kvs, tensors, mbase = dl.gguf_read_full(MASTER)
    out = []
    for nm in sorted(holdout_names()):
        dims, ty, _ = tensors[nm]
        n = 1
        for d in dims: n *= d
        out.append({"name": nm, "dims": list(dims), "params": n})
    res("holdouts", items=out)
    log("=== GLIMMER HOLDLIST DONE (status=done) ===")

elif MODE in ("background", "probe"):
    with open(CAL, "wb") as f:
        f.write(base64.b64decode(CONFIG["text_b64"]))
    if MODE == "background":
        ppl = run_ppl(BASE)
        res("background", ppl=ppl)
        log("=== GLIMMER BACKGROUND DONE (status=done) ===")
    else:
        name = CONFIG["name"]
        version, kvs, tensors, mbase = dl.gguf_read_full(MASTER)
        dims, ty, _ = tensors[name]
        npar = 1
        for d in dims: npar *= d
        # 1) recipe-encode the holdout (cached part file, reused by the final build)
        pf = os.path.join(PARTS, san(name) + ".q8")
        enc = {}
        if os.path.exists(ENCJ):
            enc = json.load(open(ENCJ))
        if name in enc and os.path.exists(pf):
            rl = enc[name]["rel_l2"]
            log(f"encode cached for {name}: rel_l2={rl}")
        else:
            t0 = time.time()
            num = 0.0; den = 0.0
            out = bytearray()
            W = dl.read_f16_any(MASTER, mbase, tensors[name])
            for r0 in range(0, W.shape[0], 8192):
                Wc = np.ascontiguousarray(W[r0:r0 + 8192])
                What = dl.encode_matrix(Wc, CB, lib)
                num += float(((Wc - What) ** 2).sum()); den += float((Wc ** 2).sum())
                out += dl.q8_0_bytes(What)
                del Wc, What
            del W
            with open(pf, "wb") as f:
                f.write(bytes(out))
            rl = (num / den) ** 0.5 if den > 0 else 0.0
            enc[name] = {"rel_l2": rl, "params": npar, "seconds": round(time.time() - t0, 1),
                         "part": pf, "len": len(out)}
            with open(ENCJ, "w") as f:
                json.dump(enc, f, indent=1)
            log(f"encoded {name}: rel_l2={rl:.5f} {time.time()-t0:.0f}s")
        # 2) build the probe GGUF: baseline with this one tensor swapped to the recipe bytes
        bver, bkvs, btensors, bmbase = dl.gguf_read_full(BASE)
        bnames = list(btensors.keys())
        offs = sorted((off, nm) for nm, (d, t, off) in btensors.items())
        fsize = os.path.getsize(BASE)
        lens = {}
        for i, (off, nm) in enumerate(offs):
            end = offs[i + 1][0] if i + 1 < len(offs) else fsize - bmbase
            lens[nm] = end - off
        entries = []
        for nm in bnames:
            d, t, off = btensors[nm]
            if nm == name:
                entries.append({"name": nm, "dims": list(dims), "type_id": 8,
                                "src": pf, "src_off": 0, "len": os.path.getsize(pf)})
            else:
                tid = dl.TYPE_IDS.get(t)
                if tid is None and t.startswith("T"):
                    tid = int(t[1:])
                entries.append({"name": nm, "dims": list(d), "type_id": tid,
                                "src": BASE, "src_off": bmbase + off, "len": lens[nm]})
        probe_path = os.path.join(GDIR, "probe.gguf")
        total = dl.gguf_write_file(probe_path, bver, bkvs, entries)
        log(f"probe file written: {total/2**30:.2f} GiB")
        # 3) perplexity on the calibration text, then clean up the probe file
        ppl = run_ppl(probe_path)
        try:
            os.remove(probe_path)
        except Exception as e:
            log(f"probe cleanup failed: {e}")
        res("probe", name=name, ppl=ppl, rel_l2=rl, params=npar)
        log(f"=== GLIMMER PROBE {name} DONE (status=done) ===")
