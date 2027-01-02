#!/usr/bin/env python3
"""Survey C+D part 1 (retry): CD1 died silently — a recursive glob over the
whole /mnt/win-c volume produced no output for 600s and the agent's stall
watchdog killed it. This version targets the known LM Studio models dir
directly (maxdepth find), prints before every step, one bench config per
print. Same protocol: spilled Qwen4-35B-A3B UD-Q4_K_M on the 9070,
--n-cpu-moe curve first, then threads / mmap / NUMA at the best offload."""
import os, re, subprocess, time
os.nice(10)
HOME = "~"
BENCH = f"{HOME}/src/llama.cpp/build-hip1201/bin/llama-bench"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=1800, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
ENV = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"}
out("[hb] cd1b start")
rc, o = run("find ~/.lmstudio/models -maxdepth 3 -iname '*35B-A3B*Q4_K_M*' 2>/dev/null | head -6; echo ---; ls ~/.lmstudio/models/ 2>/dev/null", timeout=120)
out(o[-900:])
cands = [l.strip() for l in o.splitlines() if "35B-A3B" in l and l.strip().endswith(".gguf")]
MODEL = next((c for c in cands if "00001" in c), cands[0] if cands else None)
out(f"MODEL: {MODEL}")
if not MODEL:
    out("MODEL NOT FOUND - stop"); raise SystemExit
rc, help_o = run(f"{BENCH} --help 2>&1 | grep -iE 'cpu-moe|numa|mmap|poll' | head -10", timeout=120, env=ENV)
out("== bench flags"); out(help_o)
def bench(tag, extra):
    out(f"[hb] bench {tag} starting")
    t0 = time.time()
    rc, o = run(f"{BENCH} -m '{MODEL}' -p 512 -n 128 -ngl 99 -r 2 {extra} 2>&1 | grep -E 'tg128|pp512|rror' | head -4", timeout=1800, env=ENV)
    tg = re.findall(r"tg128 \|\s*([\d.]+)", o)
    pp = re.findall(r"pp512 \|\s*([\d.]+)", o)
    out(f"[{tag}] extra='{extra}' rc={rc} pp={pp} tg={tg} ({time.time()-t0:.0f}s)")
    if not tg: out(o[-400:])
    return float(tg[0]) if tg else None
res = {}
for nc in [10, 20, 30, 40]:
    res[f"ncmoe{nc}"] = bench(f"ncmoe{nc}", f"--n-cpu-moe {nc}")
valid = {k: v for k, v in res.items() if v}
best_nc = max(valid, key=valid.get) if valid else "ncmoe20"
nc_val = best_nc.replace("ncmoe", "")
out(f"best offload: {best_nc} (anchor ncmoe20={res.get('ncmoe20')})")
for t in [4, 8, 12]:
    res[f"t{t}"] = bench(f"threads{t}", f"--n-cpu-moe {nc_val} -t {t}")
res["anchor2"] = bench("anchor2", f"--n-cpu-moe {nc_val}")
res["nommap"] = bench("nommap", f"--n-cpu-moe {nc_val} --no-mmap")
res["anchor3"] = bench("anchor3", f"--n-cpu-moe {nc_val}")
if "numa" in help_o:
    res["numa"] = bench("numa-dist", f"--n-cpu-moe {nc_val} --numa distribute")
out(f"RESULTS: {res}")
out("CD1B DONE")
