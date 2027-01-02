#!/usr/bin/env python3
"""Are both cards COMPUTING, or is the 5700 just holding
memory? Fire a 512-token generation at the live server and
sample both cards' GPU utilization every 2 s while it runs.
Peak use per card is the evidence."""
import subprocess, time, threading, re

def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"

result = {}

def gen():
    result["out"] = run("curl -s --max-time 300 http://127.0.0.1:8080/v1/chat/completions "
                        "-H 'Content-Type: application/json' "
                        "-d '{\"messages\":[{\"role\":\"user\",\"content\":\"Write a detailed story about a blacksmith who crafts a sword for a wandering knight, in several paragraphs.\"}],"
                        "\"max_tokens\":512,\"temperature\":0.7}' | head -c 200", 320)

t = threading.Thread(target=gen)
t.start()
peaks = {0: 0.0, 1: 0.0, 2: 0.0}
samples = 0
while t.is_alive():
    out = run("rocm-smi --showuse 2>/dev/null | grep -E 'GPU use'", 30)
    vals = re.findall(r"GPU\[(\d+)\].*?:\s*([\d.]+)", out)
    for gi, v in vals:
        peaks[int(gi)] = max(peaks[int(gi)], float(v))
    samples += 1
    time.sleep(2)
t.join()
print("SAMPLES:", samples, flush=True)
print("PEAK_GPU_USE_PCT:", peaks, flush=True)
print("GEN_SENT:", "choices" in result.get("out", ""), flush=True)
print("DONE_WORKING_CHECK", flush=True)
