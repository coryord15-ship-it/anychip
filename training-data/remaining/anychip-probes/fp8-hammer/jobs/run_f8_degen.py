import subprocess, os, json, time
DIR = os.path.expanduser("~/fp8-hammer")
env = dict(os.environ); env["TENSILE_AUTO_GSU_ALGO"] = "1"
CELLS = [ln.split() for ln in """e4m3 NN m0
e5m2 NN m0
e4m3 NT m0
e5m2 NT m0
e4m3 NN n0
e5m2 NN n0
e4m3 NT n0
e5m2 NT n0
e4m3 NN k0
e5m2 NN k0
e4m3 NT k0
e5m2 NT k0
e4m3 NN one
e5m2 NN one
e4m3 NT one
e5m2 NT one
e4m3 NN k1
e5m2 NN k1
e4m3 NT k1
e5m2 NT k1
e4m3 NN mn1
e5m2 NN mn1
e4m3 NT mn1
e5m2 NT mn1
e4m3 NN aliasA
e5m2 NN aliasA
e4m3 NT aliasA
e5m2 NT aliasA
e4m3 NN aliasB
e5m2 NN aliasB
e4m3 NT aliasB
e5m2 NT aliasB""".strip().splitlines() if ln.strip()]
RES = os.path.join(DIR, "results", "f8_degen.jsonl")
os.makedirs(os.path.join(DIR, "results"), exist_ok=True)
t0 = time.time()
with open(RES, "a") as out:
    for i, c in enumerate(CELLS):
        fmt, lay, cs = c
        rec = {"mode": "degen_cell", "fmt": fmt, "layout": lay, "case": cs, "stages": {}}
        try:
            r = subprocess.run([os.path.join(DIR, "fp8bench"), "degen", fmt, lay, cs],
                               capture_output=True, text=True, timeout=60, env=env)
            rec["rc"] = r.returncode
            for ln in (r.stdout or "").splitlines():
                if ln.startswith('{"mode":"degen"'):
                    d = json.loads(ln)
                    rec["stages"][d["stage"]] = d.get("status")
                    if "max_abs_finite" in d: rec["max_abs_finite"] = d["max_abs_finite"]
            rec["illegal_access"] = "illegal memory access" in (r.stderr or "")
            if r.returncode not in (0,):
                rec["verdict"] = "crash_or_signal"
            elif rec["illegal_access"]:
                rec["verdict"] = "illegal_memory_access"
            else:
                last = rec["stages"].get("sync", rec["stages"].get("matmul", -1))
                rec["verdict"] = "clean" if last == 0 else f"refused_status_{last}"
        except subprocess.TimeoutExpired:
            rec["verdict"] = "hang_timeout_60s"; rec["rc"] = None
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(f"[degen] {i+1}/{len(CELLS)} {fmt} {lay} {cs}: {rec.get('verdict')} {time.time()-t0:.0f}s", flush=True)
print(f"DEGEN DONE {len(CELLS)} cells {time.time()-t0:.0f}s", flush=True)
