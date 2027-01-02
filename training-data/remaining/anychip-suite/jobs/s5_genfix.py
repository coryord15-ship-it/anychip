#!/usr/bin/env python3
"""Battery session 5 — #1661/#1767 generation-divergence redo.
The legs job's tail window caught only llama-cli's interactive
exit banner; this reruns with the smoke-form invocation and
extracts the completion after the echoed prompt."""
import json, os, subprocess, time
OUT = os.path.expanduser("~/battery-out")
S5 = os.path.join(OUT, "s5")
BIN = os.path.expanduser("~/wave4-llama/src/build-s5/bin")
GGUF = os.path.join(S5, "fp8_test.gguf")
res = {"boundary": {"vehicle": "build-s5 llama-cli, fp8_test.gguf, greedy temp 0, n=64",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def run(cmd, timeout=420):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
PROMPT = "The capital of France is"
outs = {}
for d in ("ROCm0", "Vulkan0"):
    rc, out = run(f"{BIN}/llama-cli -m {GGUF} -p '{PROMPT}' -n 64 --temp 0 "
                  f"-ngl 99 --device {d} --no-warmup --fit off 2>/dev/null")
    idx = out.find(PROMPT)
    comp = out[idx + len(PROMPT):] if idx >= 0 else out
    comp = comp.split("llama_perf")[0].strip()
    outs[d] = comp
    res[f'gen_{d}'] = {'rc': rc, 'completion': comp[:500]}
    print(f"--- {d} rc={rc} ---\n{comp[:300]}", flush=True)
a, b = outs["ROCm0"], outs["Vulkan0"]
first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
res['divergence'] = {'identical': a == b, 'first_diff_char': first,
                     'len_rocm': len(a), 'len_vulkan': len(b)}
with open(os.path.join(OUT, 's5_genfix.json'), 'w') as f:
    json.dump(res, f, indent=1)
print("genfix complete", flush=True)
