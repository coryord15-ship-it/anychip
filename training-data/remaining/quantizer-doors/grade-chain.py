#!/usr/bin/env python3
"""Door 3 grading chain: shadow grade -> Q4_K_M grade -> perplexity both.
Sequential via fill_submit (one PC job at a time). Logs to grade-chain.log."""
import base64, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FS = os.path.join(HERE, "fill_submit.py")
BIN_DIR = r"D:\tools\llamacpp-vulkan-current"
OUT = r"D:\our-exl3\doors\grade-door3"
SHADOW = r"D:\our-exl3\doors\shadow\qwen4-door3-shadow-q8.gguf"
BASE = r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LOG = os.path.join(HERE, "grade-chain.log")

def run(name, body, cfg, timeout_s):
    with open(LOG, "a") as lf:
        lf.write(f"\n##### CHAIN SUBMIT {name} cfg={cfg} #####\n"); lf.flush()
        r = subprocess.run([sys.executable, FS, name, os.path.join(HERE, body),
                            json.dumps(cfg), str(timeout_s), "7200", name],
                           stdout=lf, stderr=subprocess.STDOUT)
        lf.write(f"##### CHAIN {name} fill_submit rc={r.returncode} #####\n"); lf.flush()
    return r.returncode

grade = os.path.join(HERE, "door-grade-body.py")
run("door3-grade-shadow", grade,
    {"model": SHADOW, "label": "door3-shadow", "outdir": OUT,
     "server_bin": os.path.join(BIN_DIR, "llama-server.exe"),
     "port": 8931, "n_cpu_moe": 41, "resume": 1}, 7000)
run("door3-grade-q4km", grade,
    {"model": BASE, "label": "q4km", "outdir": OUT,
     "server_bin": os.path.join(BIN_DIR, "llama-server.exe"),
     "port": 8932, "n_cpu_moe": 41, "resume": 1}, 7000)
run("door3-ppl-probe", os.path.join(HERE, "ppl-probe-body.py"), {}, 300)
with open(LOG, "a") as lf:
    lf.write("\n##### CHAIN ALL DONE #####\n")
