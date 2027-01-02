import subprocess, os, sys, time, json, signal, select

DIR = os.path.expanduser("~/fp8-hammer")
FAMILY = "f2"
WATCHDOG = 300
PRIMARY = set(["census"])
CELLS = [ln for ln in """census e4m3 NN 64 64 64
census e5m2 NN 64 64 64
census e4m3 NT 64 64 64
census e5m2 NT 64 64 64
census e4m3 TN 64 64 64
census e5m2 TN 64 64 64
census e4m3 TT 64 64 64
census e5m2 TT 64 64 64
census e4m3 NN 128 128 128
census e5m2 NN 128 128 128
census e4m3 NT 128 128 128
census e5m2 NT 128 128 128
census e4m3 TN 128 128 128
census e5m2 TN 128 128 128
census e4m3 TT 128 128 128
census e5m2 TT 128 128 128
census e4m3 NN 256 256 256
census e5m2 NN 256 256 256
census e4m3 NT 256 256 256
census e5m2 NT 256 256 256
census e4m3 TN 256 256 256
census e5m2 TN 256 256 256
census e4m3 TT 256 256 256
census e5m2 TT 256 256 256
census e4m3 NN 512 512 512
census e5m2 NN 512 512 512
census e4m3 NT 512 512 512
census e5m2 NT 512 512 512
census e4m3 TN 512 512 512
census e5m2 TN 512 512 512
census e4m3 TT 512 512 512
census e5m2 TT 512 512 512
census e4m3 NN 1024 1024 1024
census e5m2 NN 1024 1024 1024
census e4m3 NT 1024 1024 1024
census e5m2 NT 1024 1024 1024
census e4m3 TN 1024 1024 1024
census e5m2 TN 1024 1024 1024
census e4m3 TT 1024 1024 1024
census e5m2 TT 1024 1024 1024
census e4m3 NN 2048 2048 2048
census e5m2 NN 2048 2048 2048
census e4m3 NT 2048 2048 2048
census e5m2 NT 2048 2048 2048
census e4m3 TN 2048 2048 2048
census e5m2 TN 2048 2048 2048
census e4m3 TT 2048 2048 2048
census e5m2 TT 2048 2048 2048
census e4m3 NN 128 128 4096
census e5m2 NN 128 128 4096
census e4m3 NT 128 128 4096
census e5m2 NT 128 128 4096
census e4m3 TN 128 128 4096
census e5m2 TN 128 128 4096
census e4m3 TT 128 128 4096
census e5m2 TT 128 128 4096
census e4m3 NN 128 128 16384
census e5m2 NN 128 128 16384
census e4m3 NT 128 128 16384
census e5m2 NT 128 128 16384
census e4m3 TN 128 128 16384
census e5m2 TN 128 128 16384
census e4m3 TT 128 128 16384
census e5m2 TT 128 128 16384
census e4m3 NN 256 256 8192
census e5m2 NN 256 256 8192
census e4m3 NT 256 256 8192
census e5m2 NT 256 256 8192
census e4m3 TN 256 256 8192
census e5m2 TN 256 256 8192
census e4m3 TT 256 256 8192
census e5m2 TT 256 256 8192
census e4m3 NN 512 512 4096
census e5m2 NN 512 512 4096
census e4m3 NT 512 512 4096
census e5m2 NT 512 512 4096
census e4m3 TN 512 512 4096
census e5m2 TN 512 512 4096
census e4m3 TT 512 512 4096
census e5m2 TT 512 512 4096
census e4m3 NN 512 512 16384
census e5m2 NN 512 512 16384
census e4m3 NT 512 512 16384
census e5m2 NT 512 512 16384
census e4m3 TN 512 512 16384
census e5m2 TN 512 512 16384
census e4m3 TT 512 512 16384
census e5m2 TT 512 512 16384
census e4m3 NN 256 256 16384
census e5m2 NN 256 256 16384
census e4m3 NT 256 256 16384
census e5m2 NT 256 256 16384
census e4m3 TN 256 256 16384
census e5m2 TN 256 256 16384
census e4m3 TT 256 256 16384
census e5m2 TT 256 256 16384
census e4m3 NN 4 4 65536
census e5m2 NN 4 4 65536
census e4m3 NT 4 4 65536
census e5m2 NT 4 4 65536
census e4m3 TN 4 4 65536
census e5m2 TN 4 4 65536
census e4m3 TT 4 4 65536
census e5m2 TT 4 4 65536
census e4m3 NN 16 2 1048576
census e5m2 NN 16 2 1048576
census e4m3 NT 16 2 1048576
census e5m2 NT 16 2 1048576
census e4m3 TN 16 2 1048576
census e5m2 TN 16 2 1048576
census e4m3 TT 16 2 1048576
census e5m2 TT 16 2 1048576
census e4m3 NN 4 4 262144
census e5m2 NN 4 4 262144
census e4m3 NT 4 4 262144
census e5m2 NT 4 4 262144
census e4m3 TN 4 4 262144
census e5m2 TN 4 4 262144
census e4m3 TT 4 4 262144
census e5m2 TT 4 4 262144
census e4m3 NN 8 8 131072
census e5m2 NN 8 8 131072
census e4m3 NT 8 8 131072
census e5m2 NT 8 8 131072
census e4m3 TN 8 8 131072
census e5m2 TN 8 8 131072
census e4m3 TT 8 8 131072
census e5m2 TT 8 8 131072
census e4m3 NN 16 16 65536
census e5m2 NN 16 16 65536
census e4m3 NT 16 16 65536
census e5m2 NT 16 16 65536
census e4m3 TN 16 16 65536
census e5m2 TN 16 16 65536
census e4m3 TT 16 16 65536
census e5m2 TT 16 16 65536
census e4m3 NN 32 4 1048576
census e5m2 NN 32 4 1048576
census e4m3 NT 32 4 1048576
census e5m2 NT 32 4 1048576
census e4m3 TN 32 4 1048576
census e5m2 TN 32 4 1048576
census e4m3 TT 32 4 1048576
census e5m2 TT 32 4 1048576
census e4m3 NN 128 128 1
census e5m2 NN 128 128 1
census e4m3 NT 128 128 1
census e5m2 NT 128 128 1
census e4m3 TN 128 128 1
census e5m2 TN 128 128 1
census e4m3 TT 128 128 1
census e5m2 TT 128 128 1
census e4m3 NN 128 128 2
census e5m2 NN 128 128 2
census e4m3 NT 128 128 2
census e5m2 NT 128 128 2
census e4m3 TN 128 128 2
census e5m2 TN 128 128 2
census e4m3 TT 128 128 2
census e5m2 TT 128 128 2
census e4m3 NN 128 128 4
census e5m2 NN 128 128 4
census e4m3 NT 128 128 4
census e5m2 NT 128 128 4
census e4m3 TN 128 128 4
census e5m2 TN 128 128 4
census e4m3 TT 128 128 4
census e5m2 TT 128 128 4
census e4m3 NN 128 128 8
census e5m2 NN 128 128 8
census e4m3 NT 128 128 8
census e5m2 NT 128 128 8
census e4m3 TN 128 128 8
census e5m2 TN 128 128 8
census e4m3 TT 128 128 8
census e5m2 TT 128 128 8
census e4m3 NN 128 128 24
census e5m2 NN 128 128 24
census e4m3 NT 128 128 24
census e5m2 NT 128 128 24
census e4m3 TN 128 128 24
census e5m2 TN 128 128 24
census e4m3 TT 128 128 24
census e5m2 TT 128 128 24
census e4m3 NN 128 128 40
census e5m2 NN 128 128 40
census e4m3 NT 128 128 40
census e5m2 NT 128 128 40
census e4m3 TN 128 128 40
census e5m2 TN 128 128 40
census e4m3 TT 128 128 40
census e5m2 TT 128 128 40
census e4m3 NN 128 128 100
census e5m2 NN 128 128 100
census e4m3 NT 128 128 100
census e5m2 NT 128 128 100
census e4m3 TN 128 128 100
census e5m2 TN 128 128 100
census e4m3 TT 128 128 100
census e5m2 TT 128 128 100
census e4m3 NN 128 128 1000
census e5m2 NN 128 128 1000
census e4m3 NT 128 128 1000
census e5m2 NT 128 128 1000
census e4m3 TN 128 128 1000
census e5m2 TN 128 128 1000
census e4m3 TT 128 128 1000
census e5m2 TT 128 128 1000
census e4m3 NN 128 128 4104
census e5m2 NN 128 128 4104
census e4m3 NT 128 128 4104
census e5m2 NT 128 128 4104
census e4m3 TN 128 128 4104
census e5m2 TN 128 128 4104
census e4m3 TT 128 128 4104
census e5m2 TT 128 128 4104
census e4m3 NN 1 128 4096
census e5m2 NN 1 128 4096
census e4m3 NT 1 128 4096
census e5m2 NT 1 128 4096
census e4m3 TN 1 128 4096
census e5m2 TN 1 128 4096
census e4m3 TT 1 128 4096
census e5m2 TT 1 128 4096
census e4m3 NN 128 1 4096
census e5m2 NN 128 1 4096
census e4m3 NT 128 1 4096
census e5m2 NT 128 1 4096
census e4m3 TN 128 1 4096
census e5m2 TN 128 1 4096
census e4m3 TT 128 1 4096
census e5m2 TT 128 1 4096
census e4m3 NN 3 128 4096
census e5m2 NN 3 128 4096
census e4m3 NT 3 128 4096
census e5m2 NT 3 128 4096
census e4m3 TN 3 128 4096
census e5m2 TN 3 128 4096
census e4m3 TT 3 128 4096
census e5m2 TT 3 128 4096
census e4m3 NN 128 3 4096
census e5m2 NN 128 3 4096
census e4m3 NT 128 3 4096
census e5m2 NT 128 3 4096
census e4m3 TN 128 3 4096
census e5m2 TN 128 3 4096
census e4m3 TT 128 3 4096
census e5m2 TT 128 3 4096
census e4m3 NN 7 128 4096
census e5m2 NN 7 128 4096
census e4m3 NT 7 128 4096
census e5m2 NT 7 128 4096
census e4m3 TN 7 128 4096
census e5m2 TN 7 128 4096
census e4m3 TT 7 128 4096
census e5m2 TT 7 128 4096
census e4m3 NN 128 7 4096
census e5m2 NN 128 7 4096
census e4m3 NT 128 7 4096
census e5m2 NT 128 7 4096
census e4m3 TN 128 7 4096
census e5m2 TN 128 7 4096
census e4m3 TT 128 7 4096
census e5m2 TT 128 7 4096
census e4m3 NN 15 128 4096
census e5m2 NN 15 128 4096
census e4m3 NT 15 128 4096
census e5m2 NT 15 128 4096
census e4m3 TN 15 128 4096
census e5m2 TN 15 128 4096
census e4m3 TT 15 128 4096
census e5m2 TT 15 128 4096
census e4m3 NN 128 15 4096
census e5m2 NN 128 15 4096
census e4m3 NT 128 15 4096
census e5m2 NT 128 15 4096
census e4m3 TN 128 15 4096
census e5m2 TN 128 15 4096
census e4m3 TT 128 15 4096
census e5m2 TT 128 15 4096
census e4m3 NN 33 33 33
census e5m2 NN 33 33 33
census e4m3 NT 33 33 33
census e5m2 NT 33 33 33
census e4m3 TN 33 33 33
census e5m2 TN 33 33 33
census e4m3 TT 33 33 33
census e5m2 TT 33 33 33
census e4m3 NN 1023 1023 1023
census e5m2 NN 1023 1023 1023
census e4m3 NT 1023 1023 1023
census e5m2 NT 1023 1023 1023
census e4m3 TN 1023 1023 1023
census e5m2 TN 1023 1023 1023
census e4m3 TT 1023 1023 1023
census e5m2 TT 1023 1023 1023
census e4m3 NN 2049 2049 2049
census e5m2 NN 2049 2049 2049
census e4m3 NT 2049 2049 2049
census e5m2 NT 2049 2049 2049
census e4m3 TN 2049 2049 2049
census e5m2 TN 2049 2049 2049
census e4m3 TT 2049 2049 2049
census e5m2 TT 2049 2049 2049
census e4m3 NN 4097 127 8192
census e5m2 NN 4097 127 8192
census e4m3 NT 4097 127 8192
census e5m2 NT 4097 127 8192
census e4m3 TN 4097 127 8192
census e5m2 TN 4097 127 8192
census e4m3 TT 4097 127 8192
census e5m2 TT 4097 127 8192
census e4m3 NN 127 4097 8192
census e5m2 NN 127 4097 8192
census e4m3 NT 127 4097 8192
census e5m2 NT 127 4097 8192
census e4m3 TN 127 4097 8192
census e5m2 TN 127 4097 8192
census e4m3 TT 127 4097 8192
census e5m2 TT 127 4097 8192""".strip().splitlines() if ln.strip()]
RES = os.path.join(DIR, "results", FAMILY + ".jsonl")
os.makedirs(os.path.join(DIR, "results"), exist_ok=True)
env = dict(os.environ); env["TENSILE_AUTO_GSU_ALGO"] = "1"

def optval(toks, name, dflt):
    for i, t in enumerate(toks):
        if t == name and i + 1 < len(toks): return toks[i + 1]
    return dflt

def sig_from_cell(cell):
    t = cell.split()
    m = t[0]
    if m in ("pick",):
        return (m, t[1], t[2], t[3], t[4], t[5], optval(t, "--fill", "dyadic"))
    if m in ("census", "wsflip"):
        return (m, t[1], t[2], t[3], t[4], t[5])
    if m == "ldpad":
        return (m, t[1], t[2], t[3], t[4], t[5], optval(t, "--padA", "0"), optval(t, "--padB", "0"))
    if m == "batch":
        return (m, t[1], t[2], t[3], t[4], t[5], t[6], t[7] if len(t) > 7 else "full")
    if m == "splitk":
        return (m, t[1], t[2], t[3], t[4], t[5], t[6])
    return (m,) + tuple(t[1:])

def sig_from_json(d):
    m = d.get("mode")
    try:
        if m == "pick":
            return (m, d["fmt"], d["layout"], str(d["M"]), str(d["N"]), str(d["K"]), d.get("fill", "dyadic"))
        if m in ("census", "wsflip"):
            return (m, d["fmt"], d["layout"], str(d["M"]), str(d["N"]), str(d["K"]))
        if m == "ldpad":
            return (m, d["fmt"], d["layout"], str(d["M"]), str(d["N"]), str(d["K"]),
                    str(d["ldpad"]["padA"]), str(d["ldpad"]["padB"]))
        if m == "batch":
            return (m, d["fmt"], d["layout"], str(d["M"]), str(d["N"]), str(d["K"]), str(d["B"]), d["stride"])
        if m == "splitk":
            return (m, d["fmt"], str(d["M"]), str(d["N"]), str(d["K"]), str(d["chunks"]), d["accum"])
    except Exception:
        return None
    return None

def load_done():
    done = set()
    if os.path.exists(RES):
        for ln in open(RES):
            try:
                d = json.loads(ln)
            except Exception:
                continue
            if d.get("mode") in PRIMARY:
                s = sig_from_json(d)
                if s: done.add(s)
    return done

def append_line(ln):
    with open(RES, "a") as f:
        f.write(ln + "\n"); f.flush()

def gaveup_record(cell, why):
    t = cell.split(); m = t[0]
    base = {"mode": m, "error": "driver_gave_up: " + why, "driver_verdict": True}
    if m in ("pick", "census", "wsflip", "ldpad"):
        base.update({"fmt": t[1], "layout": t[2], "M": int(t[3]), "N": int(t[4]), "K": int(t[5])})
    if m == "pick": base["fill"] = optval(t, "--fill", "dyadic")
    if m == "ldpad": base["ldpad"] = {"padA": int(optval(t, "--padA", "0")), "padB": int(optval(t, "--padB", "0"))}
    if m == "batch":
        base.update({"fmt": t[1], "layout": t[2], "M": int(t[3]), "N": int(t[4]), "K": int(t[5]),
                     "B": int(t[6]), "stride": t[7] if len(t) > 7 else "full"})
    if m == "splitk":
        base.update({"fmt": t[1], "M": int(t[2]), "N": int(t[3]), "K": int(t[4]),
                     "chunks": int(t[5]), "accum": t[6]})
    return json.dumps(base)

attempts = {}
t0 = time.time()
done = load_done()
pending = [c for c in CELLS if sig_from_cell(c) not in done]
print(f"DRIVER {FAMILY}: {len(CELLS)} cells, {len(done)} already recorded, {len(pending)} pending, watchdog {WATCHDOG}s", flush=True)
seg_fail_streak = 0

while pending:
    seg = os.path.join(DIR, "seg_" + FAMILY + ".txt")
    with open(seg, "w") as f: f.write("\n".join(pending) + "\n")
    proc = subprocess.Popen([os.path.join(DIR, "fp8bench"), "run", seg],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env, preexec_fn=os.setsid)
    last_progress = 0; last_line_t = time.time(); killed = None; got_any = False
    while True:
        r, _, _ = select.select([proc.stdout], [], [], 5)
        if r:
            ln = proc.stdout.readline()
            if ln == "": break
            last_line_t = time.time()
            ln = ln.strip()
            if not ln.startswith("{"): continue
            try: d = json.loads(ln)
            except Exception: continue
            if "progress" in d:
                last_progress = d["progress"]; continue
            if d.get("mode") in ("header", "footer"): continue
            append_line(ln); got_any = True
            if d.get("mode") in PRIMARY:
                s = sig_from_json(d)
                if s: done.add(s)
                el = time.time() - t0
                if len(done) % 10 == 0:
                    print(f"[{FAMILY}] {len(done)}/{len(CELLS)} cells, {el:.0f}s elapsed", flush=True)
        else:
            if proc.poll() is not None:
                try:
                    rest = proc.stdout.read() or ""
                    for ln in rest.splitlines():
                        ln = ln.strip()
                        if not ln.startswith("{"): continue
                        try: d = json.loads(ln)
                        except Exception: continue
                        if "progress" in d or d.get("mode") in ("header", "footer"): continue
                        append_line(ln)
                        if d.get("mode") in PRIMARY:
                            s = sig_from_json(d)
                            if s: done.add(s)
                except Exception: pass
                break
            if time.time() - last_line_t > WATCHDOG:
                killed = "watchdog"
                try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception: pass
                break
    try: proc.wait(timeout=10)
    except Exception:
        try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception: pass
    new_pending = [c for c in pending if sig_from_cell(c) not in done]
    if len(new_pending) == len(pending):
        seg_fail_streak += 1
    else:
        seg_fail_streak = 0
    # identify lost in-flight cell
    if last_progress >= 1 and len(new_pending) < len(pending) + 1:
        cand = pending[last_progress - 1] if last_progress - 1 < len(pending) else None
        if cand is not None and sig_from_cell(cand) not in done and cand in new_pending:
            attempts[cand] = attempts.get(cand, 0) + 1
            why = "watchdog_kill" if killed else "process_died"
            print(f"[{FAMILY}] cell lost ({why}, attempt {attempts[cand]}): {cand}", flush=True)
            if attempts[cand] >= 3:
                append_line(gaveup_record(cand, why))
                done.add(sig_from_cell(cand))
                new_pending = [c for c in new_pending if c != cand]
    pending = new_pending
    if seg_fail_streak >= 4:
        print(f"[{FAMILY}] ABORT: 4 consecutive segments with no progress", flush=True)
        break
    if pending:
        print(f"[{FAMILY}] segment end: {len(done)}/{len(CELLS)} done, {len(pending)} pending; restarting", flush=True)

print(f"DRIVER {FAMILY} DONE: {len(done)}/{len(CELLS)} cells recorded, {time.time()-t0:.0f}s", flush=True)
