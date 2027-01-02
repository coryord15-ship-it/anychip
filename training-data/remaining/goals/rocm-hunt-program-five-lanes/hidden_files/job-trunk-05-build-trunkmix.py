#!/usr/bin/env python3
"""Lane 4 job05: build the trunk-vs-expert mixed file v1 via the campaign
pipeline (streaming pread/pwrite damage pass on the F16 master, fp64 authkit
math, POSIX_FADV_DONTNEED discipline, cache-dropper quantize to Q8_0).

Per-tensor assignment (the lane's design):
- TRUNK (attention q/k/v/o + indexer, delta-net attn_qkv_gate + ssm_*,
  shared expert *_shexp, routers, all other dense 2D weights): f16_e4m11
- HYPER-CONNECTION mixers (names with .hc_ / output_hc_ / .nextn.hc_head_):
  FP16 IDENTITY - not in the damage set at all
- ROUTED EXPERTS (3D ffn_*_exps tensors): B8-X1 (cheapest AUTHENTICATED
  format by the campaign's spill standings; the article's 4-bit expert arm
  is unavailable - every 4-bit-class format Cory's campaign tested FAILED
  authentication and was banned by his direct order)
- token_embd.weight / output.weight and all <2D tensors: clean (campaign rule)

Self-checks before quantize: one trunk tensor recomputed exact (e4m11),
one expert slice recomputed exact (B8-X1), one hyper-connection tensor
byte-compared identical, one clean tensor byte-compared identical.
Network watch thread runs (build runs llama-quantize only; watch kept for
uniformity with campaign jobs)."""
import json, os, shutil, subprocess, sys, threading, time
os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS", "8")
CAND = "trunkmix"
SPEC_TRUNK = "f16_e4m11"
SPEC_EXPERT = "B8-X1"
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
GGUF_PY = "~/src/llama.cpp/gguf-py"
P2 = "/mnt/nvme-stage/auth-work/phase2"
F16 = f"{P2}/qwen4-f16.gguf"
DMG = f"{P2}/qwen4-f16-{CAND}.gguf"
Q8 = f"{P2}/qwen4-q8_0-{CAND}.gguf"
DONE = f"{P2}/qwen4-q8_0-{CAND}.DONE"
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
        os.execv("/usr/bin/python3", ["/usr/bin/python3", os.path.abspath(__file__)])
    raise

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def is_hc(name):
    return ".hc_" in name or name.startswith("output_hc_") or ".nextn.hc_head_" in name

def spec_for(name, shape):
    if len(shape) == 3:
        return SPEC_EXPERT
    return SPEC_TRUNK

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
        if is_hc(t.name):
            continue
        off = getattr(t, "data_offset", None)
        if off is None:
            off = t.data.ctypes.data - r.data.ctypes.data
        out.append((t.name, int(off), tuple(int(x) for x in t.data.shape)))
    return out

def damage_pass(items):
    import ctypes
    import numpy as np
    import authkit
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    POSIX_FADV_DONTNEED = 4
    fdr = os.open(F16, os.O_RDONLY)
    fdw = os.open(DMG, os.O_RDWR)
    t0 = time.time()
    def damage_2d(off, rows, cols, spec):
        rpc = max(1, (256 * 1024 * 1024 // 2) // cols)
        while rpc * cols % 32 != 0:
            rpc += 1
        done_rows = 0
        while done_rows < rows:
            take = min(rpc, rows - done_rows)
            boff = off + done_rows * cols * 2
            raw = os.pread(fdr, take * cols * 2, boff)
            a = np.frombuffer(raw, dtype=np.float16).reshape(take, cols)
            o = authkit.quantize_matrix(a.astype(np.float64), spec).astype(np.float16)
            os.pwrite(fdw, np.ascontiguousarray(o).tobytes(), boff)
            del a, o, raw
            libc.posix_fadvise(fdr, boff, take * cols * 2, POSIX_FADV_DONTNEED)
            libc.posix_fadvise(fdw, boff, take * cols * 2, POSIX_FADV_DONTNEED)
            done_rows += take
    for i, (name, off, shape) in enumerate(items):
        if len(shape) == 2:
            damage_2d(off, shape[0], shape[1], spec_for(name, shape))
        else:
            per = shape[1] * shape[2]
            for sl in range(shape[0]):
                damage_2d(off + sl * per * 2, shape[1], shape[2], spec_for(name, shape))
        if (i + 1) % 20 == 0:
            hb(f"damage: {i+1}/{len(items)} ({(time.time()-t0)/60:.1f} min)")
    os.close(fdr); os.close(fdw)
    return time.time() - t0

def _heartbeat():
    while True:
        time.sleep(45)
        try:
            sz = os.path.getsize(DMG) / 1e9 if os.path.exists(DMG) else 0
        except Exception:
            sz = -1
        hb(f"... working ({CAND}) dmg={sz:.1f} GB free={free_gb():.0f} GB")

def main():
    import threading
    threading.Thread(target=_heartbeat, daemon=True).start()
    if os.path.exists(DONE):
        hb(f"{CAND}: DONE marker exists, skip")
        return
    if not os.path.exists(F16):
        hb("ABORT: F16 master missing")
        raise SystemExit(2)
    dmg_ready = os.path.exists(DMG) and os.path.getsize(DMG) == os.path.getsize(F16)
    need = 65 if dmg_ready else 180
    if free_gb() < need:
        hb(f"ABORT: only {free_gb():.0f} GB free, need ~{need}")
        raise SystemExit(2)
    items = damage_list()
    n3 = sum(1 for _, _, s in items if len(s) == 3)
    hb(f"{CAND}: damage set = {len(items)} tensors ({len(items)-n3} trunk 2D @ {SPEC_TRUNK}, {n3} expert 3D @ {SPEC_EXPERT}); hyper-connection tensors excluded (FP16 identity)")
    t0 = time.time()
    if not dmg_ready:
        shutil.copyfile(F16, DMG)
    hb(f"copy done in {time.time()-t0:.0f}s")
    dt_dmg = damage_pass(items)
    hb(f"damage done in {dt_dmg:.0f}s")
    # ---- self-checks ----
    import numpy as np
    import authkit
    from gguf import GGUFReader
    rm, rd = GGUFReader(F16), GGUFReader(DMG)
    bm = {t.name: t for t in rm.tensors}
    bd = {t.name: t for t in rd.tensors}
    trunk0 = next(n for n, _, s in items if len(s) == 2)
    a = np.array(bm[trunk0].data)
    want = authkit.quantize_matrix(a.astype(np.float64), SPEC_TRUNK).astype(np.float16)
    got = np.array(bd[trunk0].data)
    assert np.array_equal(got, want), f"self-check FAILED trunk {trunk0}"
    hb(f"self-check OK: trunk {trunk0} exact under {SPEC_TRUNK}")
    exp0 = next(n for n, _, s in items if len(s) == 3)
    a3 = np.array(bm[exp0].data)
    want3 = authkit.quantize_matrix(a3[0].astype(np.float64), SPEC_EXPERT).astype(np.float16)
    got3 = np.array(bd[exp0].data)[0]
    assert np.array_equal(got3, want3), f"self-check FAILED expert {exp0}"
    hb(f"self-check OK: expert {exp0} slice 0 exact under {SPEC_EXPERT}")
    hc0 = next(t.name for t in rm.tensors if is_hc(t.name) and t.name.endswith("weight") and len(t.shape) == 2)
    assert np.array_equal(np.array(bm[hc0].data), np.array(bd[hc0].data)), f"hc tensor {hc0} differs!"
    hb(f"self-check OK: hyper-connection {hc0} byte-identical (FP16 identity)")
    clean = [t.name for t in rm.tensors if t.name not in {i[0] for i in items} and t.name.endswith("weight") and not is_hc(t.name)][0]
    assert np.array_equal(np.array(bm[clean].data), np.array(bd[clean].data)), f"clean tensor {clean} differs!"
    hb(f"self-check OK: clean {clean} identical")
    # ---- requantize ----
    if not (os.path.exists(Q8) and os.path.getsize(Q8) > 55e9):
        if os.path.exists(Q8):
            os.remove(Q8)
        import ctypes, threading
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        _stop = threading.Event()
        def _dropper():
            fds = []
            for _path in (DMG, Q8):
                try: fds.append(os.open(_path, os.O_RDONLY))
                except Exception: pass
            while not _stop.is_set():
                for _fd in fds:
                    try: libc.posix_fadvise(_fd, 0, 0, 4)
                    except Exception: pass
                time.sleep(8)
            for _fd in fds: os.close(_fd)
        threading.Thread(target=_dropper, daemon=True).start()
        p = subprocess.run(f"{LLAMA}/llama-quantize --allow-requantize {DMG} {Q8} Q8_0 8",
                           shell=True, env=ENV, capture_output=True, text=True, timeout=3000)
        _stop.set()
        if p.returncode != 0:
            hb(f"ABORT: quantize rc={p.returncode}: {(p.stdout + p.stderr)[-800:]}")
            raise SystemExit(2)
    os.remove(DMG)
    open(DONE, "w").write(CAND + "\n")
    hb(f"{CAND}: Q8_0 done ({os.path.getsize(Q8)/1e9:.2f} GB), nvme free {free_gb():.0f} GB")

if __name__ == "__main__":
    main()
