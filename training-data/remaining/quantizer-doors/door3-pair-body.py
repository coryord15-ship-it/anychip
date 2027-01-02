import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import base64, ctypes, hashlib, json, subprocess, sys, time
import numpy as np
# Cory (Dec 27, 23:24 ET): movie done, box fully ours - children get
# 12 threads each (24 total = every logical thread). Set BEFORE the
# verify subprocess and the child launches so the byte-identity gate
# tests the exact configuration the children will run with. The child
# bodies only setdefault these vars, so the inherited values win.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "12"
try:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:
    pass

CONFIG = __CFG__  # {"shards": [7, 8], "bodies_b64": {"7": "...", "8": "..."}}
SHARDS = CONFIG["shards"]
OUTDIR = r"D:\our-exl3\doors"
SHDIR = os.path.join(OUTDIR, "shadow")
PAIRDIR = os.path.join(OUTDIR, "pair")
os.makedirs(PAIRDIR, exist_ok=True)
MASTER = r"D:\models\work\auth-phase2\qwen4-f16.gguf"
VERIFY_NAME = "blk.5.attn_qkv_gate.weight"
VERIFY_PART = os.path.join(SHDIR, "parts", VERIFY_NAME + ".q8")

def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def res(kind, **kw):
    print("RESULT " + json.dumps({"kind": kind, **kw}), flush=True)

def avail_gb():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS(); m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30

# ---------- system monitor (Cory's spec, Dec 27 23:39 ET) ----------
# Samples total CPU %, RAM, and each child encode's CPU % into the job
# log: first sample 60 s after launch, then every 300 s. CPU % is
# Task-Manager style: share of total machine capacity.
NCPU = os.cpu_count() or 24
_k32 = ctypes.windll.kernel32

def _ft100ns(ft):
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

def sys_times():
    class FT(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]
    idle, kern, user = FT(), FT(), FT()
    if not _k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
        return None
    return _ft100ns(idle), _ft100ns(kern), _ft100ns(user)

def proc_times(pid):
    class FT(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_ulong), ("dwHighDateTime", ctypes.c_ulong)]
    h = _k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    c, e, k, u = FT(), FT(), FT(), FT()
    ok = _k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u))
    _k32.CloseHandle(h)
    if not ok:
        return None
    return _ft100ns(k) + _ft100ns(u)

sys.path.insert(0, r"D:\our-exl3\step1b")
sys.path.insert(0, OUTDIR)
import doors_lib as dl

# ---------- serial baselines from the manifests ----------
tot_p = 0; tot_s = 0.0
for s in range(24):
    mp = os.path.join(SHDIR, f"manifest-{s}.json")
    if os.path.exists(mp):
        man = json.load(open(mp))
        p = sum(v["params"] for v in man.values()); sec = sum(v["seconds"] for v in man.values())
        res("baseline_shard", shard=s, tensors=len(man), params=p, seconds=round(sec, 1))
        tot_p += p; tot_s += sec
res("baseline_serial", params=tot_p, seconds=round(tot_s, 1),
    rate=round(tot_p / max(tot_s, 1)))

# ---------- remaining work for the trial shards ----------
version, kvs, tensors, mbase = dl.gguf_read_full(MASTER)
names = list(tensors.keys())
before = {}
for s in SHARDS:
    mp = os.path.join(SHDIR, f"manifest-{s}.json")
    man = json.load(open(mp)) if os.path.exists(mp) else {}
    before[s] = {k: v["params"] for k, v in man.items()}
    rem = [nm for i, nm in enumerate(names)
           if dl.recipe_eligible(nm, tensors[nm][0], tensors[nm][1])
           and i % 24 == s and nm not in man]
    rp = sum(int(np.prod(tensors[nm][0])) for nm in rem)
    res("trial_workload", shard=s, tensors=len(rem), params=rp)

# ---------- byte-identity gate ----------
# Re-encode one tensor that serial shard 0 already encoded, in a child
# process with the exact child configuration, and compare bytes against
# the part file the serial run wrote. Mismatch -> abort before the pair.
verify_src = r'''
import os, sys, hashlib
sys.path.insert(0, r"D:\our-exl3\step1b")
sys.path.insert(0, r"D:\our-exl3\doors")
import numpy as np
import step1b_lib as lib
import doors_lib as dl
MASTER = r"D:\models\work\auth-phase2\qwen4-f16.gguf"
CB = np.load(r"D:\our-exl3\codebook\codebook_trellis_shared_had.npy")
NAME = "blk.5.attn_qkv_gate.weight"
version, kvs, tensors, mbase = dl.gguf_read_full(MASTER)
W = dl.read_f16_any(MASTER, mbase, tensors[NAME])
out = bytearray()
for r0 in range(0, W.shape[0], 8192):
    Wc = np.ascontiguousarray(W[r0:r0 + 8192])
    What = dl.encode_matrix(Wc, CB, lib)
    out += dl.q8_0_bytes(What)
    del Wc, What
print("VERIFY_SHA " + hashlib.sha256(bytes(out)).hexdigest())
'''
vp = os.path.join(PAIRDIR, "verify_encode.py")
with open(vp, "w") as f:
    f.write(verify_src)
vr = subprocess.run([sys.executable, vp], capture_output=True, text=True, timeout=1200)
vsha = None
for line in vr.stdout.splitlines():
    if line.startswith("VERIFY_SHA "):
        vsha = line.split()[1]
psha = hashlib.sha256(open(VERIFY_PART, "rb").read()).hexdigest() if os.path.exists(VERIFY_PART) else None
res("verify", tensor=VERIFY_NAME, child_sha=vsha, serial_part_sha=psha,
    match=(vsha is not None and vsha == psha), verify_rc=vr.returncode)
if vsha is None or vsha != psha:
    log("VERIFY_FAIL - pair NOT launched")
    print("PROGRESS label=door3-pair done=0 total=2 value=verify-fail", flush=True)
    sys.exit(3)
log("VERIFY_OK - bytes identical, launching pair")

# ---------- launch the pair ----------
child_paths = {}
for s in SHARDS:
    cp = os.path.join(PAIRDIR, f"shard{s}_body.py")
    with open(cp, "wb") as f:
        f.write(base64.b64decode(CONFIG["bodies_b64"][str(s)]))
    child_paths[s] = cp

procs = {}
t0 = time.time()
for s in SHARDS:
    lf = open(os.path.join(PAIRDIR, f"shard{s}.log"), "w")
    p = subprocess.Popen([sys.executable, child_paths[s]], stdout=lf, stderr=subprocess.STDOUT)
    procs[s] = {"p": p, "lf": lf, "t_start": time.time(), "rc": None}
    log(f"child shard {s} launched pid={p.pid}")

aborted = False
prev_sys = sys_times()
prev_proc = {s: proc_times(procs[s]["p"].pid) for s in SHARDS}
prev_t = time.time()
next_sample = t0 + 60  # first sys_sample 60 s after launch, then every 300 s
while True:
    alive = []
    for s, c in procs.items():
        if c["rc"] is None:
            rc = c["p"].poll()
            if rc is None:
                alive.append(s)
            else:
                c["rc"] = rc; c["t_end"] = time.time()
                res("child_done", shard=s, rc=rc, wall=round(c["t_end"] - c["t_start"], 1))
    if not alive:
        break
    av = avail_gb()
    print(f"PROGRESS label=door3-pair done={len(SHARDS) - len(alive)} total={len(SHARDS)} value=elapsed{int(time.time() - t0)}s", flush=True)
    res("pair_heartbeat", elapsed=round(time.time() - t0), avail_gb=round(av, 2), alive=alive)
    now = time.time()
    if now >= next_sample:
        next_sample = now + 300
        cur_sys = sys_times()
        total_cpu = None
        if cur_sys and prev_sys:
            d_idle = cur_sys[0] - prev_sys[0]
            d_tot = (cur_sys[1] - prev_sys[1]) + (cur_sys[2] - prev_sys[2])
            if d_tot > 0:
                total_cpu = round(100.0 * (d_tot - d_idle) / d_tot, 1)
        child_cpu = {}
        for s in alive:
            cur_p = proc_times(procs[s]["p"].pid)
            if cur_p is not None and prev_proc.get(s) is not None and now > prev_t:
                child_cpu[str(s)] = round(100.0 * (cur_p - prev_proc[s]) / 1e7 / (now - prev_t) / NCPU, 1)
            if cur_p is not None:
                prev_proc[s] = cur_p
        if cur_sys:
            prev_sys = cur_sys
        prev_t = now
        res("sys_sample", elapsed=round(now - t0), total_cpu_pct=total_cpu,
            avail_gb=round(av, 2), child_cpu_pct=child_cpu, alive=alive)
    if av < 4.0 and len(alive) == 2 and not aborted:
        victim = alive[-1]
        procs[victim]["p"].terminate()
        aborted = True
        res("ram_abort", shard_terminated=victim, avail_gb=round(av, 2))
        log(f"RAM_ABORT terminated shard {victim} child at avail {av:.2f} GB (guardrail: under ~4 GB free)")
    time.sleep(30)

wall = time.time() - t0
newp = {}
for s in SHARDS:
    mp = os.path.join(SHDIR, f"manifest-{s}.json")
    man = json.load(open(mp)) if os.path.exists(mp) else {}
    newp[s] = sum(v["params"] for k, v in man.items() if k not in before[s])
    lf = procs[s]["lf"]; lf.close()
    tail = open(os.path.join(PAIRDIR, f"shard{s}.log"), errors="replace").read().splitlines()
    for line in tail[-12:]:
        print(f"[S{s}] {line}", flush=True)
res("pair_done", wall=round(wall, 1), new_params=newp,
    combined_rate=round(sum(newp.values()) / max(wall, 1)),
    rcs={str(s): procs[s]["rc"] for s in SHARDS}, ram_aborted=aborted)
print(f"PROGRESS label=door3-pair done=2 total=2 value=done", flush=True)
log("=== DOOR3 PAIR DONE (status=done) ===")
sys.exit(0 if all(procs[s]["rc"] == 0 for s in SHARDS) and not aborted else 1)
