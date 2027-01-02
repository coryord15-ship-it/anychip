#!/usr/bin/env python3
"""Survey C+D part 1: deliberately spilled llama.cpp on the 9070 (Qwen4-35B-A3B
UD-Q4_K_M, expert offload to RAM). One variable at a time, interleaved anchor:
(1) --n-cpu-moe counts, (2) CPU threads in the spill path, (3) mmap on/off,
(4) NUMA mode if supported. Metric: tg128 (llama-bench, build-hip1201, masked
to the 9070, TENSILE_AUTO_GSU_ALGO=1)."""
import glob, os, re, subprocess, time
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
cands = sorted(glob.glob("~/.lmstudio/models/**/*35B-A3B*UD-Q4_K_M*.gguf", recursive=True) +
               glob.glob("/mnt/win-c/**/*35B-A3B*Q4_K_M*.gguf", recursive=True))
out(f"model candidates: {cands}")
MODEL = next((c for c in cands if "00001" in c or "of-" not in c), cands[0] if cands else None)
out(f"MODEL: {MODEL}")
rc, help_o = run(f"{BENCH} --help 2>&1 | grep -iE 'cpu-moe|numa|mmap|poll|threads' | head -12", timeout=120, env=ENV)
out("== bench flags"); out(help_o)
def bench(tag, extra):
    t0 = time.time()
    rc, o = run(f"{BENCH} -m '{MODEL}' -p 512 -n 128 -ngl 99 -r 2 {extra} 2>&1 | grep -E 'tg128|pp512|error|Error' | head -4", timeout=1800, env=ENV)
    tg = re.findall(r"tg128 \|\s*([\d.]+)", o)
    pp = re.findall(r"pp512 \|\s*([\d.]+)", o)
    out(f"[{tag}] extra='{extra}' rc={rc} pp={pp} tg={tg} ({time.time()-t0:.0f}s)")
    if rc != 0 or not tg: out(o[-500:])
    return float(tg[0]) if tg else None
res = {}
# (1) offload counts
for nc in [10, 20, 30, 40]:
    res[f"ncmoe{nc}"] = bench(f"ncmoe{nc}", f"--n-cpu-moe {nc}")
anchor = res.get("ncmoe20")
best_nc = max((v, k) for k, v in res.items() if v) [1] if any(res.values()) else "ncmoe20"
nc_val = best_nc.replace("ncmoe", "")
out(f"anchor(ncmoe20)={anchor} best={best_nc}")
# (2) threads at best offload
for t in [4, 8, 12]:
    res[f"t{t}"] = bench(f"threads{t}", f"--n-cpu-moe {nc_val} -t {t}")
res["anchor2"] = bench("anchor2", f"--n-cpu-moe {nc_val}")
# (3) mmap off (flag name from help; try --no-mmap)
res["nommap"] = bench("nommap", f"--n-cpu-moe {nc_val} --no-mmap")
res["anchor3"] = bench("anchor3", f"--n-cpu-moe {nc_val}")
# (4) numa distribute if the flag exists
if "numa" in help_o:
    res["numa"] = bench("numa-dist", f"--n-cpu-moe {nc_val} --numa distribute")
out(f"RESULTS: {res}")
out("CD1 DONE")
