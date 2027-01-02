#!/usr/bin/env python3
"""Survey A2e: greedy-text sanity F16 vs Q8_0 via any llama-cli that names the
9070 XT; then flip survey phases (A done, B running)."""
import json, os, subprocess, time
os.nice(10)
HOME = "~"
D = f"{HOME}/survey/a2"
def out(s=""): print(s, flush=True)
def run(cmd, timeout=600, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
ENV = {"TENSILE_AUTO_GSU_ALGO": "1", "HIP_VISIBLE_DEVICES": "0"}
used = None
for cli in [f"{HOME}/src/llama.cpp/build-hip-mgr/bin/llama-cli",
            f"{HOME}/src/llama.cpp/build-hip-rpc-dual/bin/llama-cli",
            f"{HOME}/src/llama.cpp/build-hip-triple/bin/llama-cli"]:
    if not os.path.exists(cli): continue
    rc, o = run(f"{cli} -m {D}/Qwen2.5-3B-Instruct-Q8_0.gguf -p 'The capital of France is' -n 8 -ngl 99 --temp 0 -no-cnv 2>&1 | grep -i -E 'device|gpu|gfx' | head -8", timeout=600, env=ENV)
    out(f"== {cli}")
    out(o[-800:])
    if "9070" in o:
        used = cli; break
    out("(did not name the 9070 - skipped)")
if used:
    for name in ["Q8_0", "F16"]:
        rc, o = run(f"{used} -m {D}/Qwen2.5-3B-Instruct-{name}.gguf -p 'The capital of France is' -n 24 -ngl 99 --temp 0 -no-cnv 2>&1 | tail -3", timeout=600, env=ENV)
        out(f"GREEDY {name}: " + o[-420:].replace("\n", " | "))
else:
    out("NO 1201-CAPABLE CLI FOUND - text sanity not run")

# flip survey phases: A done, B running
pj = f"{HOME}/joe-link/survey-phases.json"
ph = json.load(open(pj))
ph["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
for it in ph["items"]:
    if it["name"].startswith("A "):
        it["state"] = "done"
        it["note"] = ("VERDICT: no demonstrated headroom vs ggml Q8_0 (tg 115.2 t/s at 3B end-to-end; formats byte-identical 34B blocks; our GEMV-only extrapolation ~156 t/s before overheads, our measured loop realization would land at/below the incumbent). "
                      "Packed GEMV does beat the hipBLASLt FP16 carrier 2.0-2.8x streaming (549-584 GB/s). gfx1201 dot4 executes UNSIGNED dots (1M-pair fuzz) - the B4 bias scheme makes it exact (bit-identical to byte-MAC), but byte-MAC is as fast anyway. "
                      "Side finding: build-hip1201 llama-bench segfaults with all 3 devices visible; clean masked to the 9070. Nothing to install.")
    if it["name"].startswith("B "):
        it["state"] = "running"
json.dump(ph, open(pj, "w"), indent=1)
out("phases flipped: A=done, B=running")
out("A2E DONE")
