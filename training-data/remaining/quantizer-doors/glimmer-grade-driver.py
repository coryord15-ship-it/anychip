#!/usr/bin/env python3
"""Glimmer grading chain: fixed-set+needle+degen for shadow and Q4_K_M baseline
(dense, partial offload to fit the 16 GB card), then perplexity on the held-out
text for both. Sequential via fill_submit. Resumable: grade bodies resume
per-item from their results files; the ppl job is idempotent."""
import base64, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FS = os.path.join(HERE, "fill_submit.py")
BIN_DIR = r"D:\tools\llamacpp-vulkan-current"
OUT = r"D:\our-exl3\doors\glimmer\grade"
SHADOW = r"D:\our-exl3\doors\glimmer\glimmer-shadow-q8.gguf"
BASE = r"D:\our-exl3\doors\glimmer\glimmer-baseline-q4km.gguf"
LOG = os.path.join(HERE, "build-glimmer-grade.log")

def log(m):
    with open(LOG, "a") as lf:
        lf.write(m + "\n"); lf.flush()
    print(m, flush=True)

def run(name, body, cfg, timeout_s):
    log(f"##### GRADE SUBMIT {name} #####")
    with open(LOG, "a") as lf:
        r = subprocess.run([sys.executable, FS, name, os.path.join(HERE, body),
                            json.dumps(cfg), str(timeout_s), "7200", name],
                           stdout=lf, stderr=subprocess.STDOUT)
    log(f"##### GRADE {name} fill_submit rc={r.returncode} #####")
    return r.returncode

grade = os.path.join(HERE, "glimmer-grade-body.py")
rc = run("glimmer-grade-shadow", grade,
         {"model": SHADOW, "label": "glimmer-shadow", "outdir": OUT,
          "server_bin": os.path.join(BIN_DIR, "llama-server.exe"),
          "port": 8931, "ngl": 22, "ctx": 8192, "resume": 1}, 7000)
if rc != 0:
    log("GLIMMER_GRADE_ABORTED at grade-shadow"); sys.exit(1)
rc = run("glimmer-grade-q4km", grade,
         {"model": BASE, "label": "glimmer-q4km", "outdir": OUT,
          "server_bin": os.path.join(BIN_DIR, "llama-server.exe"),
          "port": 8932, "ngl": 36, "ctx": 8192, "resume": 1}, 7000)
if rc != 0:
    log("GLIMMER_GRADE_ABORTED at grade-q4km"); sys.exit(1)
text_b64 = base64.b64encode(open(os.path.join(HERE, "ppl-text.txt"), "rb").read()).decode()
rc = run("glimmer-ppl", os.path.join(HERE, "glimmer-ppl-body.py"),
         {"runs": [{"label": "glimmer-shadow", "model": SHADOW, "ngl": 22},
                   {"label": "glimmer-q4km", "model": BASE, "ngl": 99}],
          "text_b64": text_b64, "bin_dir": BIN_DIR, "outdir": OUT, "ctx": 512}, 7000)
if rc != 0:
    log("GLIMMER_GRADE_ABORTED at ppl"); sys.exit(1)
log("GLIMMER_GRADE_COMPLETE")
