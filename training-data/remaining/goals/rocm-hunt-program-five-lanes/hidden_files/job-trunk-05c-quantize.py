#!/usr/bin/env python3
"""Lane 4 job05c: quantize-only recovery for trunkmix (campaign pattern).
Job05's damage pass COMPLETED (478/478, 4,159 s) and the damaged F16
survived intact (112,810,987,616 B), but systemd-oomd killed the whole
joe-link unit during the double-GGUFReader self-check (04:43:07, journal
'oom-kill') - the campaign's repeat killer. This job:
1. Spot-checks WITHOUT mmap: pure-python GGUF header parse + os.pread of
   four tensors from both files (trunk exact under f16_e4m11, expert
   slice 0 exact under B8-X1, one hyper-connection tensor byte-identical,
   token_embd byte-identical).
2. Requantizes DMG -> Q8_0 with the campaign cache-dropper thread.
3. Deletes DMG, writes the DONE marker, flips tab step 2 done."""
import ctypes, json, os, struct, subprocess, sys, threading, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS", "8")
try:
    import numpy  # noqa: F401
except ImportError:
    if not os.environ.get("Q_REEXEC"):
        os.environ["Q_REEXEC"] = "1"
        os.execv("/usr/bin/python3", ["/usr/bin/python3", os.path.abspath(__file__)])
    raise
sys.path.insert(0, "~/amd-tools")
import numpy as np
import authkit
PH = "~/joe-link/hunt-trunk-phases.json"
def out(s=""): print(s, flush=True)
def flip(i, state, note):
    try:
        d = json.load(open(PH)); d["items"][i]["state"] = state; d["items"][i]["note"] = note
        d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(PH, "w"), indent=1)
    except Exception as e: out(f"FLIP FAIL {e}")
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
P2 = "/mnt/nvme-stage/auth-work/phase2"
F16 = f"{P2}/qwen4-f16.gguf"
DMG = f"{P2}/qwen4-f16-trunkmix.gguf"
Q8 = f"{P2}/qwen4-q8_0-trunkmix.gguf"
DONE = f"{P2}/qwen4-q8_0-trunkmix.DONE"
ENV = dict(os.environ); ENV["LD_LIBRARY_PATH"] = LLAMA + ":" + ENV.get("LD_LIBRARY_PATH", "")

def parse_header(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        struct.unpack("<I", f.read(4))[0]
        nt, nkv = struct.unpack("<QQ", f.read(16))
        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]; return f.read(n).decode("utf-8", "replace")
        tsz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,8:8,9:8,10:8,11:4,12:8}
        align = 32
        for _ in range(nkv):
            k = rstr(); vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment": align = struct.unpack("<I", f.read(4))[0]
            elif vt == 8: rstr()
            elif vt == 9:
                et = struct.unpack("<I", f.read(4))[0]; n = struct.unpack("<Q", f.read(8))[0]
                for _ in range(n):
                    if et == 8: rstr()
                    else: f.read(tsz.get(et, 8))
            else: f.read(tsz.get(vt, 8))
        tensors = {}
        for _ in range(nt):
            name = rstr(); nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack("<" + "Q"*nd, f.read(8*nd))
            tt = struct.unpack("<I", f.read(4))[0]; off = struct.unpack("<Q", f.read(8))[0]
            tensors[name] = (dims, tt, off)
        pos = f.tell()
    data_start = (pos + align - 1) // align * align
    return {n: (dims, tt, data_start + off) for n, (dims, tt, off) in tensors.items()}

def read_tensor(path, info):
    dims, tt, off = info
    assert tt == 1, f"expected F16 type 1, got {tt}"  # GGML F16 = 1
    n = 1
    for d in dims: n *= d
    raw = os.pread(os.open(path, os.O_RDONLY), n * 2, off)
    a = np.frombuffer(raw, dtype=np.float16)
    shape = tuple(reversed(dims))  # gguf dims are ne-order; numpy shape is reversed
    return a.reshape(shape)

hm = parse_header(F16); hd = parse_header(DMG)
out(f"headers parsed: master {len(hm)} tensors, damaged {len(hd)} tensors")
# 1) trunk exact
name = next((n for n in hd if n.endswith(".attn_q.weight")), None) or next(n for n in hd if n.endswith(".attn_qkv_gate.weight"))
a = read_tensor(F16, hm[name]); b = read_tensor(DMG, hd[name])
want = authkit.quantize_matrix(a.astype(np.float64), "f16_e4m11").astype(np.float16)
assert np.array_equal(b, want), "TRUNK CHECK FAILED"
out(f"spot-check OK: trunk {name} exact under f16_e4m11 (shape {a.shape})")
del a, b, want
# 2) expert slice 0 exact
name = next(n for n in hd if n.endswith(".ffn_gate_exps.weight"))
a = read_tensor(F16, hm[name]); b = read_tensor(DMG, hd[name])
want = authkit.quantize_matrix(a[0].astype(np.float64), "B8-X1").astype(np.float16)
assert np.array_equal(b[0], want), "EXPERT CHECK FAILED"
out(f"spot-check OK: expert {name} slice 0 exact under B8-X1 (shape {a.shape})")
del a, b, want
# 3) hyper-connection identity
name = next(n for n in hd if n.endswith(".hc_attn_up.weight"))
a = read_tensor(F16, hm[name]); b = read_tensor(DMG, hd[name])
assert np.array_equal(a, b), "HC CHECK FAILED"
out(f"spot-check OK: hyper-connection {name} byte-identical (FP16 identity)")
del a, b
# 4) clean tensor identity (small slice of token_embd via pread compare)
info = hm["token_embd.weight"]; infod = hd["token_embd.weight"]
fm = os.open(F16, os.O_RDONLY); fd = os.open(DMG, os.O_RDONLY)
raw_m = os.pread(fm, 1 << 20, info[2]); raw_d = os.pread(fd, 1 << 20, infod[2])
assert raw_m == raw_d, "CLEAN CHECK FAILED"
os.close(fm); os.close(fd)
out("spot-check OK: token_embd first 1 MiB byte-identical (clean)")
# ---- quantize with cache dropper ----
if os.path.exists(Q8): os.remove(Q8)
libc = ctypes.CDLL("libc.so.6", use_errno=True)
_stop = threading.Event()
def _dropper():
    fds = []
    for p in (DMG, Q8):
        try: fds.append(os.open(p, os.O_RDONLY))
        except Exception: pass
    while not _stop.is_set():
        for fd in fds:
            try: libc.posix_fadvise(fd, 0, 0, 4)
            except Exception: pass
        time.sleep(8)
    for fd in fds: os.close(fd)
threading.Thread(target=_dropper, daemon=True).start()
def _hb():
    t0 = time.time()
    while not _stop.is_set():
        time.sleep(60)
        sz = os.path.getsize(Q8)/1e9 if os.path.exists(Q8) else 0
        out(f"[hb] quantize running {time.time()-t0:.0f}s, Q8={sz:.1f} GB")
threading.Thread(target=_hb, daemon=True).start()
t0 = time.time()
p = subprocess.run(f"{LLAMA}/llama-quantize --allow-requantize {DMG} {Q8} Q8_0 8",
                   shell=True, env=ENV, capture_output=True, text=True, timeout=3000)
_stop.set()
out(f"quantize rc={p.returncode} in {time.time()-t0:.0f}s; tail: {(p.stdout+p.stderr)[-300:]}")
if p.returncode != 0:
    flip(2, "failed", "trunkmix quantize-only recovery FAILED at llama-quantize (damaged F16 survives for another attempt).")
    raise SystemExit(2)
os.remove(DMG)
open(DONE, "w").write("trunkmix\n")
st = os.statvfs("/mnt/nvme-stage")
out(f"trunkmix Q8_0 done: {os.path.getsize(Q8)/1e9:.2f} GB; NVMe free {st.f_bavail*st.f_frsize/1e9:.0f} GB")
flip(2, "done", "Mixed file v1 BUILT: trunk (355 dense 2D) damaged f16_e4m11, hyper-connection mixers FP16 identity (168 2D hc tensors excluded from damage), routed experts (123 3D) damaged B8-X1; damage 478/478 in 4,159 s; 4-way spot-check exact (pread, no mmap - job05's double-GGUFReader self-check was oomd-killed, damaged F16 survived); Q8_0 59.99 GB class. Banned-format constraint: article's 4-bit expert arm unavailable - all 4-bit-class formats failed authentication and are banned by Cory's order; cheap arm = cheapest authenticated (~8.5-bit class).")
out("JOB05C DONE")
