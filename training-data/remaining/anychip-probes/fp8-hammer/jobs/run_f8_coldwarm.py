import subprocess, os, json, time
DIR = os.path.expanduser("~/fp8-hammer")
env = dict(os.environ); env["TENSILE_AUTO_GSU_ALGO"] = "1"
CELLS = [ln.split() for ln in """e4m3 NT 512 512 4096
e5m2 NT 512 512 4096
e4m3 NT 16 2 1048576
e5m2 NT 16 2 1048576
e4m3 NT 128 128 16384
e5m2 NT 128 128 16384
e4m3 NT 2048 2048 4096
e5m2 NT 2048 2048 4096
e4m3 NT 4 4 65536
e5m2 NT 4 4 65536
e4m3 NT 1024 1024 1024
e5m2 NT 1024 1024 1024
e4m3 NT 256 256 32768
e5m2 NT 256 256 32768
e4m3 NT 100 100 100
e5m2 NT 100 100 100
e4m3 NT 4096 64 4096
e5m2 NT 4096 64 4096
e4m3 NT 1 4096 6656
e5m2 NT 1 4096 6656
e4m3 NT 768 768 2048
e5m2 NT 768 768 2048
e4m3 NT 32 4 1048576
e5m2 NT 32 4 1048576
e4m3 NT 16384 128 512
e5m2 NT 16384 128 512
e4m3 NT 96 80 1000
e5m2 NT 96 80 1000
e4m3 NT 512 512 16384
e5m2 NT 512 512 16384
e4m3 NT 64 4096 4096
e5m2 NT 64 4096 4096""".strip().splitlines() if ln.strip()]
RES = os.path.join(DIR, "results", "f8_coldwarm.jsonl")
os.makedirs(os.path.join(DIR, "results"), exist_ok=True)
t0 = time.time()
def pickidx(fmt, lay, M, N, K, warm):
    r = subprocess.run([os.path.join(DIR, "fp8bench"), "pickidx", fmt, lay, M, N, K, str(warm)],
                       capture_output=True, text=True, timeout=180, env=env)
    for ln in (r.stdout or "").splitlines():
        if ln.startswith('{"mode":"pickidx"'):
            return json.loads(ln)
    return {"error": "no pickidx line", "rc": r.returncode}
with open(RES, "a") as out:
    for i, c in enumerate(CELLS):
        fmt, lay, M, N, K = c
        cold = pickidx(fmt, lay, M, N, K, 0)
        warm = pickidx(fmt, lay, M, N, K, 30)
        rec = {"mode": "coldwarm", "fmt": fmt, "layout": lay, "M": int(M), "N": int(N), "K": int(K),
               "cold_index": cold.get("pick_index"), "warm_index": warm.get("pick_index"),
               "cold_n": cold.get("n_candidates"), "warm_n": warm.get("n_candidates"),
               "drift": cold.get("pick_index") != warm.get("pick_index"),
               "cold_error": cold.get("error"), "warm_error": warm.get("error")}
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(f"[coldwarm] {i+1}/{len(CELLS)} {fmt} {M}x{N}x{K} cold={rec['cold_index']} warm={rec['warm_index']} drift={rec['drift']} {time.time()-t0:.0f}s", flush=True)
print(f"COLDWARM DONE {len(CELLS)} cells {time.time()-t0:.0f}s", flush=True)
