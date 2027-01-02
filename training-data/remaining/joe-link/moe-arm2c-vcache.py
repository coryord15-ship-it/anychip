# moe-arm2c-vcache.py -- Arm 2C: SAME hotness placement as
# Arm 2B (read from arm2b-placement.json), but the server's
# compute threads pinned to the 9900X3D's V-Cache CCD.
# Steps: (1) CPU topology probe via
# GetLogicalProcessorInformationEx -- find the CCD whose L3
# is ~96 MB (stacked) vs ~32 MB; do not assume which mask it
# is, print all L3 records as evidence. (2) Check the
# mainline server --help for --cpu-mask/--cpu-strict; pin
# via flags if present, else SetProcessAffinityMask on the
# child (with GetProcessAffinityMask readback). If the flag
# route dies at launch, fall back to affinity in-job.
# (3) Battery x2, identical to Arm 2B. ASCII only.
import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
WORK = r"D:\YourProject\moe-arm2"
BACKEND = os.path.join(
    USER, ".lmstudio", "extensions", "backends",
    "llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0")
VENDOR_BIN = os.path.join(
    USER, ".lmstudio", "extensions", "backends", "vendor",
    "win-llama-rocm-vendor-v6", "bin")
MODEL = os.path.join(
    USER, ".lmstudio", "models", "lmstudio-community",
    "Qwen3-Coder-30B-A3B-Instruct-GGUF",
    "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf")
PLACE_JSON = os.path.join(WORK, "arm2b-placement.json")
SERVER = os.path.join(BACKEND, "llama-server.exe")
PORT = 18104
BASE = f"http://127.0.0.1:{PORT}"
LM = "http://127.0.0.1:1298"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")

PROMPTS = [
    ("code",
     "Write a Python function that implements a binary search tree "
     "with insert, delete, and in-order traversal. Include "
     "docstrings and example usage."),
    ("math",
     "Prove that the sum of the first n odd numbers equals n "
     "squared, then compute the sum of the first 500 odd numbers "
     "step by step."),
    ("story",
     "Write the opening of a fantasy story about a lighthouse "
     "keeper who finds a door in the sea caves below the "
     "lighthouse."),
    ("chat",
     "Explain how to change a bicycle tire, then give tips for "
     "avoiding flat tires in the future."),
]


def http(base, path, payload=None, timeout=30):
    url = base + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def lm_loaded():
    found = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("state") == "loaded" and "id" in node:
                found.append(node["id"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(http(LM, "/api/v0/models", timeout=15))
    return found


def kill_tree(pid):
    try:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, text=True, timeout=30)
        print(f"  tree killed (pid {pid})", flush=True)
    except Exception as e:
        print("  kill failed:", repr(e), flush=True)


# ---------- topology probe ----------------------------------
class GROUP_AFFINITY(ctypes.Structure):
    _fields_ = [("Mask", ctypes.c_size_t),
                ("Group", ctypes.c_uint16),
                ("Reserved", ctypes.c_uint16 * 3)]


class CACHE_REL(ctypes.Structure):
    _fields_ = [("Level", ctypes.c_uint8),
                ("Associativity", ctypes.c_uint8),
                ("LineSize", ctypes.c_uint16),
                ("CacheSize", ctypes.c_uint32),
                ("Type", ctypes.c_uint32),
                ("Reserved", ctypes.c_uint8 * 18),
                ("GroupMask", GROUP_AFFINITY)]


def fetch_relation(fn, rel):
    length = ctypes.c_uint32(0)
    fn(rel, None, ctypes.byref(length))
    buf = ctypes.create_string_buffer(length.value)
    if not fn(rel, buf, ctypes.byref(length)):
        raise ctypes.WinError(ctypes.get_last_error())
    return buf, length.value


def topology():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    fn = k32.GetLogicalProcessorInformationEx
    fn.argtypes = [ctypes.c_uint32, ctypes.c_void_p,
                   ctypes.POINTER(ctypes.c_uint32)]
    fn.restype = ctypes.c_int
    l3 = []       # (size_bytes, mask, group)
    cores = {}    # tally of processor-core records
    for rel_want in (0, 2):
        buf, total = fetch_relation(fn, rel_want)
        off = 0
        while off < total:
            rel = ctypes.c_uint32.from_address(
                ctypes.addressof(buf) + off).value
            size = ctypes.c_uint32.from_address(
                ctypes.addressof(buf) + off + 4).value
            if rel == 0:  # RelationProcessorCore: one record
                # per physical core -- just tally them
                cores["__records__"] = \
                    cores.get("__records__", 0) + 1
            elif rel == 2:  # RelationCache
                cr = CACHE_REL.from_address(
                    ctypes.addressof(buf) + off + 8)
                if cr.Level == 3:
                    l3.append((cr.CacheSize, cr.GroupMask.Mask,
                               cr.GroupMask.Group))
            off += size
    return l3, cores


print("=== CPU topology (L3 records) ===", flush=True)
l3_records, core_info = topology()
for size_b, mask, group in l3_records:
    print(f"  L3: {size_b / 1048576:.0f} MiB  group {group}  "
          f"mask 0x{mask:x}  popcount "
          f"{bin(mask).count('1')}", flush=True)
print(f"  processor-core records: "
      f"{core_info.get('__records__')}", flush=True)
if not l3_records:
    print("ABORT: no L3 records found.", flush=True)
    sys.exit(0)
# V-Cache CCD = the processor group whose L3 is largest
by_mask = {}
for size_b, mask, group in l3_records:
    by_mask[mask] = by_mask.get(mask, 0) + size_b
vcache_mask = max(by_mask, key=lambda m: by_mask[m])
vcache_mb = by_mask[vcache_mask] / 1048576
popcount = bin(vcache_mask).count("1")
print(f"V-Cache CCD: mask 0x{vcache_mask:x} "
      f"(L3 total {vcache_mb:.0f} MiB, {popcount} LPs)",
      flush=True)

# ---------- pinning support in the build --------------------
env = dict(os.environ)
env["PATH"] = (BACKEND + os.pathsep + VENDOR_BIN + os.pathsep
               + env.get("PATH", ""))
help_out = ""
try:
    r = subprocess.run([SERVER, "--help"], capture_output=True,
                       text=True, timeout=60, env=env, cwd=BACKEND)
    help_out = (r.stdout or "") + (r.stderr or "")
except Exception as e:
    print("help failed:", repr(e), flush=True)
has_mask = "--cpu-mask" in help_out
has_range = "--cpu-range" in help_out
has_strict = "--cpu-strict" in help_out
print(f"build flags: --cpu-mask {has_mask}, --cpu-range "
      f"{has_range}, --cpu-strict {has_strict}", flush=True)
for line in help_out.splitlines():
    if "cpu" in line.lower() and ("mask" in line.lower()
                                  or "range" in line.lower()
                                  or "strict" in line.lower()):
        print("  HELP: " + line.strip()[:200], flush=True)

# ---------- placement (identical to Arm 2B) -----------------
with open(PLACE_JSON, "r") as f:
    place = json.load(f)
cpu_layers = place["cpu_layers"]
print(f"placement: CPU expert layers {cpu_layers} "
      f"(GPU weights {place['gpu_weight_gb']} GB)", flush=True)
pat = (r"blk\.(" + "|".join(str(l) for l in cpu_layers) +
       r")\.ffn_(gate|up|down)_exps\.weight=CPU")

print("\n=== OOM guard: LM Studio state ===", flush=True)
try:
    loaded = lm_loaded()
    print("LM loaded:", loaded if loaded else "(none)", flush=True)
    if loaded:
        print("ABORT: LM Studio not empty.", flush=True)
        sys.exit(0)
except Exception as e:
    print("LM check failed:", repr(e), "-- aborting.", flush=True)
    sys.exit(0)

nthreads = min(12, popcount) if popcount else 12
print(f"threads: -t {nthreads} (mask popcount {popcount})",
      flush=True)


def run_battery(tag, extra_args, use_affinity, logname):
    print(f"\n########## ARM 2C attempt: {tag} ##########",
          flush=True)
    logpath = os.path.join(TMP, logname)
    args = [SERVER, "-m", MODEL, "--host", "127.0.0.1",
            "--port", str(PORT), "-c", "16384", "-ngl", "99",
            "-t", str(nthreads), "-ot", pat] + extra_args
    print("launch:", " ".join(args), flush=True)
    proc = None
    try:
        lf = open(logpath, "w")
        proc = subprocess.Popen(args, stdout=lf,
                                stderr=subprocess.STDOUT,
                                env=env, cwd=BACKEND)
        print("server pid:", proc.pid, flush=True)
        if use_affinity:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            ok = k32.SetProcessAffinityMask(
                ctypes.c_void_p(proc._handle),
                ctypes.c_size_t(vcache_mask))
            print(f"  SetProcessAffinityMask -> {ok} "
                  f"(err {ctypes.get_last_error()})", flush=True)
            pm = ctypes.c_size_t(0)
            sm = ctypes.c_size_t(0)
            if k32.GetProcessAffinityMask(
                    ctypes.c_void_p(proc._handle),
                    ctypes.byref(pm), ctypes.byref(sm)):
                print(f"  readback: process mask 0x{pm.value:x} "
                      f"system mask 0x{sm.value:x}", flush=True)
        deadline = time.time() + 420
        healthy = False
        while time.time() < deadline:
            if proc.poll() is not None:
                print("SERVER EXITED EARLY, rc:",
                      proc.returncode, flush=True)
                break
            try:
                http(BASE, "/health", timeout=5)
                healthy = True
                break
            except Exception:
                time.sleep(4)
        if not healthy:
            print("NOT HEALTHY within 420s", flush=True)
            try:
                with open(logpath, "r", errors="replace") as f:
                    for line in f.read().splitlines()[-20:]:
                        print("  LOG: " + line[:220], flush=True)
            except OSError:
                pass
            return False
        print("healthy; running battery x2", flush=True)
        for p in (1, 2):
            rows = []
            for name, prompt in PROMPTS:
                t0 = time.time()
                r = http(BASE, "/v1/chat/completions",
                         {"messages": [{"role": "user",
                                        "content": prompt}],
                          "max_tokens": 300, "temperature": 0},
                         timeout=1200)
                dt = time.time() - t0
                out_tok = r.get("usage", {}).get(
                    "completion_tokens", 0)
                tps = out_tok / dt if dt > 0 else 0
                rows.append((name, out_tok, dt, tps))
                print(f"  pass{p} {name}: {out_tok} tok in "
                      f"{dt:.1f}s = {tps:.2f} tok/s", flush=True)
            mean = sum(x[3] for x in rows) / len(rows)
            print(f"  pass{p} MEAN: {mean:.2f} tok/s", flush=True)
        return True
    finally:
        if proc is not None:
            kill_tree(proc.pid)
        time.sleep(5)


done = False
route = None
if has_mask:
    extra = ["--cpu-mask", "0x%x" % vcache_mask]
    if has_strict:
        extra += ["--cpu-strict", "1"]
    done = run_battery("pinned via --cpu-mask" +
                       (" + --cpu-strict" if has_strict else ""),
                       extra, False, "moe-arm2c-flag-server.log")
    route = "cpu-mask flag"
if not done:
    print("falling back to process affinity pinning", flush=True)
    done = run_battery("pinned via SetProcessAffinityMask",
                       [], True, "moe-arm2c-affinity-server.log")
    route = "process affinity"
print(f"\nArm 2C pinning route used: {route}; success: {done}",
      flush=True)
print("ARM2C DONE", flush=True)
