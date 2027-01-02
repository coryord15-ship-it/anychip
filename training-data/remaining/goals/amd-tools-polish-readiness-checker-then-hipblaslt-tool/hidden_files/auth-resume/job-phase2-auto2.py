#!/usr/bin/env python3
"""AUTO run, part 2: llama-bench with llama-fit-params' own fitted
arguments applied verbatim (extracted from the tool's stdout, not
transcribed). This is the stack's own placement decision — no
hand-pinned -ngl/--n-cpu-moe from the campaign."""
import json, os, re, subprocess, time

os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-blk_int8el_b16.gguf"
OUT = "/mnt/nvme-stage/auth-work/phase2/results/AUTO__blk_int8el_b16.json"
env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0"
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

p = subprocess.run(f"{LLAMA}/llama-fit-params -m {MODEL} -c 512",
                   shell=True, env=env, capture_output=True, text=True,
                   timeout=900)
fitted = None
for line in (p.stdout + p.stderr).splitlines():
    line = line.strip()
    if line.startswith("-c 512"):
        fitted = line
        break
hb(f"fitted args: {fitted[:160]}...")
assert fitted, "no fitted args found"

t0 = time.time()
fitted_bench = fitted.replace("-c 512 ", "", 1)
hb(f"bench args (fit minus -c, which llama-bench rejects): "
   f"{fitted_bench[:120]}...")
p = subprocess.run(f"{LLAMA}/llama-bench -m {MODEL} {fitted_bench}",
                   shell=True, env=env, capture_output=True, text=True,
                   timeout=3600)
out = p.stdout + p.stderr
pp = re.search(r"pp512\s*\|\s*([\d.]+)", out)
tg = re.search(r"tg128\s*\|\s*([\d.]+)", out)
hb(f"bench fitted rc={p.returncode} "
   f"pp={pp.group(1) if pp else None} tg={tg.group(1) if tg else None}"
   f" ({time.time()-t0:.0f}s)")
rec = json.load(open(OUT))
rec["runs"]["bench_fitted"] = {
    "rc": p.returncode, "seconds": time.time() - t0,
    "fitted_args": fitted_bench,
    "pp512": float(pp.group(1)) if pp else None,
    "tg128": float(tg.group(1)) if tg else None,
    "tail": out[-800:]}
json.dump(rec, open(OUT, "w"), indent=1)
hb("AUTO FITTED BENCH RECORDED")
print("=== done ===")
