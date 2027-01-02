import os, subprocess, sys, json, struct, shutil

CONFIG = __CFG__  # fill_submit placeholder (unused)

PY = sys.executable
HF = r"D:\models\glimmer-1.5-hf"
TREE = r"D:\tools\llama-loyal"
CONV = os.path.join(TREE, "convert_hf_to_gguf.py")
OUTDIR = r"D:\our-exl3\doors\glimmer"
os.makedirs(OUTDIR, exist_ok=True)
MASTER = os.path.join(OUTDIR, "glimmer-master-f16.gguf")
BASELINE = os.path.join(OUTDIR, "glimmer-baseline-q4km.gguf")
QUANT = r"D:\tools\llamacpp-vulkan-current\llama-quantize.exe"

# ---- Stage 1: convert HF -> F16 GGUF master ----
if os.path.exists(MASTER) and os.path.getsize(MASTER) > 1_000_000_000:
    print("CONVERT SKIP master exists", os.path.getsize(MASTER), flush=True)
else:
    cmd = [PY, CONV, HF, "--outfile", MASTER, "--outtype", "f16"]
    print("CONVERT_START", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=TREE, capture_output=True, text=True)
    print("CONVERT_RC", r.returncode, flush=True)
    print("CONVERT_STDOUT_TAIL", (r.stdout or "")[-1500:], flush=True)
    print("CONVERT_STDERR_TAIL", (r.stderr or "")[-1500:], flush=True)
    if r.returncode != 0 or not os.path.exists(MASTER):
        print("=== GLIMMER BUILD FAILED AT CONVERT ===", flush=True)
        sys.exit(1)
print("MASTER_BYTES", os.path.getsize(MASTER), flush=True)

# ---- Stage 2: the matrix map (full tensor inventory + recipe eligibility) ----
def read_gguf_header(path):
    with open(path, "rb") as f:
        data = f.read(16 << 20)
    assert data[:4] == b"GGUF", "not gguf"
    ver, nt, nkv = struct.unpack_from("<IQQ", data, 4)
    off = 24
    def rd_str(b, o):
        (n,) = struct.unpack_from("<Q", b, o)
        return b[o + 8:o + 8 + n].decode("utf-8", "replace"), o + 8 + n
    def skip_val(b, o, ty):
        if ty == 8:
            _, o = rd_str(b, o); return o
        if ty == 9:
            (et,) = struct.unpack_from("<I", b, o); o += 4
            (n,) = struct.unpack_from("<Q", b, o); o += 8
            for _ in range(n):
                o = skip_val(b, o, et)
            return o
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        return o + sizes[ty]
    for _ in range(nkv):
        _, off = rd_str(data, off)
        (ty,) = struct.unpack_from("<I", data, off); off += 4
        off = skip_val(data, off, ty)
    tensors = []
    for _ in range(nt):
        name, off = rd_str(data, off)
        (nd,) = struct.unpack_from("<I", data, off); off += 4
        dims = []
        for _ in range(nd):
            (d,) = struct.unpack_from("<Q", data, off); off += 8; dims.append(d)
        (ty,) = struct.unpack_from("<I", data, off); off += 4
        (tofs,) = struct.unpack_from("<Q", data, off); off += 8
        n = 1
        for d in dims:
            n *= d
        tensors.append({"name": name, "dims": dims, "type": ty, "params": n})
    return tensors

def eligible(t):
    n = t["name"].lower()
    if "token_embd" in n or "per_layer" in n:
        return False
    if n.startswith("v.") or n.startswith("mm.") or "vision" in n or "projector" in n or "multi_modal" in n:
        return False
    if t["type"] != 1:  # F16 only
        return False
    d = t["dims"]
    if len(d) < 2:
        return False
    return d[0] % 256 == 0 and d[1] >= 16

tensors = read_gguf_header(MASTER)
tot = sum(t["params"] for t in tensors)
elig = [t for t in tensors if eligible(t)]
ep = sum(t["params"] for t in elig)
inv = {"model": "glimmer-1.5", "master": MASTER, "total_params": tot,
       "eligible_params": ep, "n_tensors": len(tensors), "n_eligible": len(elig),
       "tensors": [{**t, "eligible": eligible(t)} for t in tensors]}
with open(os.path.join(OUTDIR, "master-inventory.json"), "w") as f:
    json.dump(inv, f, indent=1)
print("MAP total_params", tot, "eligible_params", ep, "tensors", len(tensors), "eligible", len(elig), flush=True)
for t in sorted(tensors, key=lambda x: -x["params"])[:8]:
    print("MAP_TOP", t["name"], t["dims"], "params", t["params"], "eligible", eligible(t), flush=True)
print("MAP_PACKED_GB_AT_3.067BPW", round(ep * 3.067 / 8 / 1e9, 2), flush=True)

# ---- Stage 3: Q4_K_M baseline from the same master ----
if os.path.exists(BASELINE) and os.path.getsize(BASELINE) > 1_000_000_000:
    print("QUANTIZE SKIP baseline exists", os.path.getsize(BASELINE), flush=True)
else:
    cmd = [QUANT, MASTER, BASELINE, "Q4_K_M"]
    print("QUANTIZE_START", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("QUANTIZE_RC", r.returncode, flush=True)
    print("QUANTIZE_TAIL", ((r.stdout or "") + (r.stderr or ""))[-1200:], flush=True)
    if r.returncode != 0 or not os.path.exists(BASELINE):
        print("=== GLIMMER BUILD FAILED AT QUANTIZE ===", flush=True)
        sys.exit(1)
print("BASELINE_BYTES", os.path.getsize(BASELINE), flush=True)
t, u, f = shutil.disk_usage("D:\\")
print("D_FREE_GB", round(f / 1e9, 1), flush=True)
print("=== GLIMMER BUILD DONE ===", flush=True)
