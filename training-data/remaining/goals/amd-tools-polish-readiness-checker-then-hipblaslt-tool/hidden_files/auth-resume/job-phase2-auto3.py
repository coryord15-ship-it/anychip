#!/usr/bin/env python3
"""AUTO run, part 3: llama-cli with llama-fit-params' fitted args
verbatim (llama-bench ignored the -ot tensor overrides and tried to
allocate 34.8 GB on the 9070; cli honors them). Speed from the cli's
own [ Prompt: X t/s | Generation: Y t/s ] line, 128 tokens."""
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
assert fitted, "no fitted args"
t0 = time.time()
p = subprocess.run(
    f"{LLAMA}/llama-cli -m {MODEL} {fitted} "
    "-p 'The city of Paris is the capital of France. The city of "
    "Berlin is the capital of' -n 128 --temp 0 --seed 1234 "
    "--no-warmup", shell=True, env=env, capture_output=True, text=True,
    timeout=3600)
out = p.stdout + p.stderr
m = re.search(r"\[\s*Prompt:\s*([\d.]+) t/s \|\s*Generation:\s*"
              r"([\d.]+) t/s\s*\]", out)
hb(f"cli fitted rc={p.returncode} "
   f"prompt={m.group(1) if m else None} "
   f"gen={m.group(2) if m else None} ({time.time()-t0:.0f}s)")
if p.returncode != 0:
    for line in out.splitlines()[-6:]:
        hb("  " + line[:200])
rec = json.load(open(OUT))
rec["runs"]["cli_fitted"] = {
    "rc": p.returncode, "seconds": time.time() - t0,
    "fitted_args": fitted,
    "prompt_tps": float(m.group(1)) if m else None,
    "gen_tps": float(m.group(2)) if m else None,
    "tail": out[-600:]}
json.dump(rec, open(OUT, "w"), indent=1)
hb("AUTO CLI FITTED RECORDED")
print("=== done ===")
