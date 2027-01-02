#!/usr/bin/env python3
"""Phase 2 pipeline, per-candidate stage: damage the F16 master
(surgical byte rewrite, authkit fp64 semantics, 8 parallel workers —
per-tensor independent, deterministic, identical to serial) ->
llama-quantize to Q8_0 -> delete the damaged F16 intermediate.
CAND is baked in at submit time (__CAND__).
Damage set: every weight tensor except token_embd.weight and
output.weight; 1D tensors stay clean; 3D expert tensors damaged per
expert 2D slice. Self-check before quantize: one damaged tensor
recomputed exactly, one clean tensor byte-compared.
Desktop headroom rule: niced; workers = 8.
"""
import json, os, shutil, subprocess, sys, threading, time
from multiprocessing import Process

os.nice(10)
# NETWORK WATCH (Cory standing order, Dec 13 10:52 AM): snapshot outbound, log, never block.
NET_DESTS=set()
_net_stop=threading.Event()
def _net_watch():
    import re as _re
    while not _net_stop.is_set():
        try:
            r=subprocess.run("ss -tp state established", shell=True, capture_output=True, text=True, timeout=10)
            for line in r.stdout.splitlines():
                if "llama-" not in line and "ggml-rpc" not in line:
                    continue
                ips=_re.findall(r"(\d+\.\d+\.\d+\.\d+):(\d+)", line)
                if len(ips)>=2:
                    peer=".".join(ips[1][0].split("."))+":"+ips[1][1] if False else f"{ips[1][0]}:{ips[1][1]}"
                    if ips[1][0].startswith("127."):
                        continue
                    NET_DESTS.add(peer)
        except Exception:
            pass
        _net_stop.wait(5.0)

os.environ.setdefault("OMP_NUM_THREADS", "8")

CAND = "splitmix"
# authkit spec names carry the carrier suffix for the block formats
SPEC = "f16_e4m11"
SPEC_TRAVEL = "blk_int8el_b16_fp16"
def spec_for(shape):
    return SPEC_TRAVEL if len(shape) == 3 else SPEC
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
GGUF_PY = "~/src/llama.cpp/gguf-py"
P2 = "/mnt/nvme-stage/auth-work/phase2"
F16 = f"{P2}/qwen4-f16.gguf"
DMG = f"{P2}/qwen4-f16-{CAND}.gguf"
Q8 = f"{P2}/qwen4-q8_0-{CAND}.gguf"
DONE = f"{P2}/qwen4-q8_0-{CAND}.DONE"
ACT = "~/joe-link/activity.json"
ENV = dict(os.environ)
ENV["LD_LIBRARY_PATH"] = LLAMA + ":" + ENV.get("LD_LIBRARY_PATH", "")
sys.path.insert(0, "~/amd-tools")
sys.path.insert(0, GGUF_PY)
SKIP = {"token_embd.weight", "output.weight"}

try:
    import numpy  # noqa: F401
except ImportError:
    if not os.environ.get("CAND_REEXEC"):
        os.environ["CAND_REEXEC"] = "1"
        os.execv("/usr/bin/python3",
                 ["/usr/bin/python3", os.path.abspath(__file__)])
    raise


def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

STEP_NAMES = ["copy F16 master", "damage tensors", "self-check",
              "requantize Q8_0"]
STEP_STATE = {s: 0.0 for s in STEP_NAMES}

def activity(progress, state="running", step=None, frac=None):
    if step is not None:
        STEP_STATE[step] = frac
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "9070 XT (gfx1201)",
                       "working_on": "spillover pipeline",
                       "started": time.strftime("%I:%M %p"),
                       "state": state, "progress": progress,
                       "steps": [{"name": s,
                                  "fraction": STEP_STATE[s]}
                                 for s in STEP_NAMES]}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

def free_gb():
    st = os.statvfs("/mnt/nvme-stage")
    return st.f_bavail * st.f_frsize / 1e9

def damage_list():
    from gguf import GGUFReader
    r = GGUFReader(F16)
    out = []
    for t in r.tensors:
        if t.name in SKIP or "weight" not in t.name or len(t.shape) < 2:
            continue
        off = getattr(t, "data_offset", None)
        if off is None:
            off = t.data.ctypes.data - r.data.ctypes.data
        out.append((t.name, int(off),
                    tuple(int(x) for x in t.data.shape)))
    return out

def damage_pass(items):
    """Streaming damage: ONE pass, pread/pwrite only (no mmap), with
    POSIX_FADV_DONTNEED after every tensor on both files. The mmap
    worker design (8, then 3 parallel GGUFReaders) fault-stormed the
    112 GB master and systemd-oomd killed the whole joe-link unit
    twice (05:11 and 05:18, pressure 63.66% > 50% for > 20 s). This
    pass keeps RSS and page cache flat by construction."""
    import ctypes
    import numpy as np
    import authkit
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    POSIX_FADV_DONTNEED = 4
    fdr = os.open(F16, os.O_RDONLY)
    fdw = os.open(DMG, os.O_RDWR)
    t0 = time.time()

    def damage_2d(off, rows, cols, spec):
        # quantize one 2D unit in row blocks whose flat size is a
        # multiple of 32 (authkit blocks run over the row-major flat
        # stream; row-boundary splits at 32-element alignment are
        # exactly equivalent to whole-matrix damage). Needed for
        # per_layer_token_embd.weight: (160003584, 128), 41 GB.
        rpc = max(1, (256 * 1024 * 1024 // 2) // cols)
        while rpc * cols % 32 != 0:
            rpc += 1
        done_rows = 0
        while done_rows < rows:
            take = min(rpc, rows - done_rows)
            boff = off + done_rows * cols * 2
            raw = os.pread(fdr, take * cols * 2, boff)
            a = np.frombuffer(raw, dtype=np.float16).reshape(take,
                                                             cols)
            o = authkit.quantize_matrix(
                a.astype(np.float64), spec).astype(np.float16)
            os.pwrite(fdw, np.ascontiguousarray(o).tobytes(), boff)
            del a, o, raw
            libc.posix_fadvise(fdr, boff, take * cols * 2,
                               POSIX_FADV_DONTNEED)
            libc.posix_fadvise(fdw, boff, take * cols * 2,
                               POSIX_FADV_DONTNEED)
            done_rows += take

    for i, (name, off, shape) in enumerate(items):
        if len(shape) == 2:
            damage_2d(off, shape[0], shape[1], spec_for(shape))
        else:
            per = shape[1] * shape[2]
            for sl in range(shape[0]):
                damage_2d(off + sl * per * 2, shape[1], shape[2], spec_for(shape))
        if (i + 1) % 20 == 0:
            hb(f"damage: {i+1}/{len(items)} "
               f"({(time.time()-t0)/60:.1f} min)")
    os.close(fdr)
    os.close(fdw)
    return time.time() - t0


def _heartbeat():
    while True:
        time.sleep(45)
        try:
            sz = (os.path.getsize(DMG) / 1e9
                  if os.path.exists(DMG) else 0)
        except Exception:
            sz = -1
        hb(f"... working ({CAND}) dmg={sz:.1f} GB "
           f"free={free_gb():.0f} GB")


def main():
    import threading
    threading.Thread(target=_heartbeat, daemon=True).start()
    if os.path.exists(DONE):
        hb(f"{CAND}: DONE marker exists, skip")
        return
    dmg_ready = (os.path.exists(DMG) and
                 os.path.getsize(DMG) == os.path.getsize(F16))
    need = 65 if dmg_ready else 180
    if free_gb() < need:
        hb(f"ABORT: only {free_gb():.0f} GB free, need ~{need}")
        raise SystemExit(2)
    items = damage_list()
    hb(f"{CAND}: damage set = {len(items)} tensors")
    activity(f"damage — {CAND}: copying F16 master", step="copy F16 master", frac=0.1)
    t0 = time.time()
    if not (os.path.exists(DMG) and os.path.getsize(DMG) ==
            os.path.getsize(F16)):
        shutil.copyfile(F16, DMG)
    hb(f"copy done in {time.time()-t0:.0f}s")
    activity(f"damage — {CAND}: damaging tensors", step="copy F16 master", frac=1.0)
    activity(f"damage — {CAND}: 0 of {len(items)} tensors", step="damage tensors", frac=0.05)
    dt_dmg = damage_pass(items)
    hb(f"damage done in {dt_dmg:.0f}s")
    activity(f"damage — {CAND}: self-check", step="damage tensors", frac=1.0)
    # self-check
    import numpy as np
    import authkit
    from gguf import GGUFReader
    rm, rd = GGUFReader(F16), GGUFReader(DMG)
    bm = {t.name: t for t in rm.tensors}
    bd = {t.name: t for t in rd.tensors}
    name0 = items[0][0]
    a = np.array(bm[name0].data)
    _spec0 = SPEC_TRAVEL if a.ndim == 3 else SPEC
    if a.ndim == 2:
        want = authkit.quantize_matrix(
            a.astype(np.float64), _spec0).astype(np.float16)
    else:
        want = authkit.quantize_matrix(
            a[0].astype(np.float64), _spec0).astype(np.float16)
        a = a[0]
        got_full = np.array(bd[name0].data)
        got = got_full[0]
    if a.ndim == 2:
        got = np.array(bd[name0].data)
    assert np.array_equal(got, want), f"self-check FAILED on {name0}"
    clean = [t.name for t in rm.tensors if t.name not in
             {i[0] for i in items} and t.name.endswith("weight")][0]
    assert np.array_equal(np.array(bm[clean].data),
                          np.array(bd[clean].data)), \
        f"clean tensor {clean} differs!"
    hb(f"self-check OK (damaged {name0} exact; clean {clean} identical)")
    activity(f"requantize — {CAND} to Q8_0", step="self-check", frac=1.0)
    activity(f"requantize — {CAND} to Q8_0", step="requantize Q8_0", frac=0.1)
    if not (os.path.exists(Q8) and os.path.getsize(Q8) > 55e9):
        if os.path.exists(Q8):
            os.remove(Q8)  # partial from a killed run; never accept
        # quantize with a cache-dropper thread: the plain run's
        # 112 GB mmap stream tripped systemd-oomd (67.74%, 06:28).
        import ctypes, threading
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        _stop = threading.Event()

        def _dropper():
            fds = []
            for _path in (DMG, Q8):
                try:
                    fds.append(os.open(_path, os.O_RDONLY))
                except Exception:
                    pass
            while not _stop.is_set():
                for _fd in fds:
                    try:
                        libc.posix_fadvise(_fd, 0, 0, 4)
                    except Exception:
                        pass
                time.sleep(8)
            for _fd in fds:
                os.close(_fd)

        threading.Thread(target=_dropper, daemon=True).start()
        p = subprocess.run(
            f"{LLAMA}/llama-quantize --allow-requantize {DMG} {Q8} "
            f"Q8_0 8", shell=True, env=ENV, capture_output=True,
            text=True, timeout=6900)
        _stop.set()
        if p.returncode != 0:
            hb(f"ABORT: quantize rc={p.returncode}: "
               f"{(p.stdout + p.stderr)[-800:]}")
            raise SystemExit(2)
    os.remove(DMG)
    open(DONE, "w").write(CAND + "\n")
    activity(f"{CAND}: Q8_0 built ({os.path.getsize(Q8)/1e9:.2f} GB)",
             state="done", step="requantize Q8_0", frac=1.0)
    hb(f"{CAND}: Q8_0 done ({os.path.getsize(Q8)/1e9:.2f} GB), "
       f"nvme free {free_gb():.0f} GB")

if __name__ == "__main__":
    main()
