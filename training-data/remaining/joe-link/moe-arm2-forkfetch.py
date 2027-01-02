# moe-arm2-forkfetch.py -- fetch the adrianhoehne fork's
# release asset (Windows build) and parse the 30B GGUF tensor
# layout for exact per-layer expert bytes (budget math).
# ASCII only.
import os
import re
import struct
import sys
import urllib.request
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WORK = r"D:\YourProject\moe-arm2"
FORK_DIR = os.path.join(WORK, "fork")
os.makedirs(FORK_DIR, exist_ok=True)
GGUF = (r"~\.lmstudio\models\lmstudio-community"
        r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
        r"\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf")
TAG = "release-05-07-2026"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

print("=== release assets ===", flush=True)
url = ("https://github.com/adrianhoehne/llama.cpp/releases/"
       f"expanded_assets/{TAG}")
try:
    req = urllib.request.Request(url, headers=UA)
    html = urllib.request.urlopen(req, timeout=60).read().decode(
        "utf-8", "replace")
    links = sorted(set(re.findall(
        r'href="([^"]*/releases/download/[^"]+)"', html)))
    for link in links:
        print("  asset:", link, flush=True)
except Exception as e:
    links = []
    print("asset list failed:", repr(e), flush=True)

pick = None
for link in links:
    low = link.lower()
    if "win" in low and ("vulkan" in low or "-vk" in low):
        pick = link
        break
if pick is None:
    for link in links:
        if "win" in link.lower():
            pick = link
            break
print("picked:", pick, flush=True)

if pick:
    if not pick.startswith("http"):
        pick = "https://github.com" + pick
    fname = os.path.join(FORK_DIR, pick.rsplit("/", 1)[-1])
    if not os.path.exists(fname):
        print("downloading...", flush=True)
        req = urllib.request.Request(pick, headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r, \
                open(fname, "wb") as f:
            done = 0
            while True:
                chunk = r.read(1 << 22)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if done % (100 << 20) < (1 << 22):
                    print(f"  {done / 1e6:.0f} MB", flush=True)
    print("saved:", fname, os.path.getsize(fname), "bytes",
          flush=True)
    if fname.lower().endswith(".zip"):
        with zipfile.ZipFile(fname) as z:
            z.extractall(FORK_DIR)
        print("extracted zip", flush=True)
    print("=== fork tree (exes) ===", flush=True)
    for root, dirs, files in os.walk(FORK_DIR):
        for fn in files:
            if fn.lower().endswith((".exe", ".dll")) and (
                    "llama" in fn.lower() or "ggml" in fn.lower()):
                print("  ", os.path.join(root, fn), flush=True)

print("\n=== GGUF tensor layout (30B) ===", flush=True)


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def skip_value(f, vtype):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
             10: 8, 11: 8, 12: 8}
    if vtype == 8:  # string
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == 9:  # array
        etype = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if etype == 8:
            for _ in range(n):
                ln = struct.unpack("<Q", f.read(8))[0]
                f.seek(ln, 1)
        else:
            f.seek(sizes[etype] * n, 1)
    else:
        f.seek(sizes[vtype], 1)


with open(GGUF, "rb") as f:
    magic = f.read(4)
    assert magic == b"GGUF", magic
    version = struct.unpack("<I", f.read(4))[0]
    n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
    print(f"gguf v{version}: {n_tensors} tensors, {n_kv} kv",
          flush=True)
    for _ in range(n_kv):
        key = read_str(f)
        vtype = struct.unpack("<I", f.read(4))[0]
        skip_value(f, vtype)
    tensors = []
    for _ in range(n_tensors):
        name = read_str(f)
        n_dims = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack("<" + "Q" * n_dims, f.read(8 * n_dims))
        ttype = struct.unpack("<I", f.read(4))[0]
        offset = struct.unpack("<Q", f.read(8))[0]
        tensors.append((offset, name))
    tensors.sort()
    sizes = {}
    for i, (off, name) in enumerate(tensors):
        nxt = tensors[i + 1][0] if i + 1 < len(tensors) else None
        sizes[name] = (nxt - off) if nxt is not None else None

exp_re = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")
per_layer_exp = {}
dense_bytes = 0
last_unknown = None
for name, sz in sizes.items():
    if sz is None:
        last_unknown = name
        continue
    m = exp_re.match(name)
    if m:
        per_layer_exp[int(m.group(1))] = \
            per_layer_exp.get(int(m.group(1)), 0) + sz
    else:
        dense_bytes += sz
print("tensor with unknown size (last in file):", last_unknown,
      flush=True)
layers = sorted(per_layer_exp)
vals = [per_layer_exp[l] / 1e6 for l in layers]
print(f"expert layers: {len(layers)} "
      f"(blk {layers[0]}..{layers[-1]})", flush=True)
print(f"expert stack per layer MB: min {min(vals):.1f} "
      f"max {max(vals):.1f} mean {sum(vals)/len(vals):.1f}",
      flush=True)
print(f"total expert bytes: {sum(per_layer_exp.values())/1e9:.2f} GB",
      flush=True)
print(f"total dense (non-expert) bytes: {dense_bytes/1e9:.2f} GB",
      flush=True)
print("FORKFETCH DONE", flush=True)
