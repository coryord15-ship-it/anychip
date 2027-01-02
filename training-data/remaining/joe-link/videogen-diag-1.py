# videogen-diag-1.py -- read-only diagnosis for the rehearsal HIP failure.
# Prints the ComfyUI server log from the failed run, then runs tiny isolated
# GPU micro-tests with the portable's embedded python to find which operation
# class fails. Writes nothing except stdout. All tests are small and bounded.
import os
import subprocess
import sys
import time

START = time.time()
ROOT = r"D:\videogen"
PORTABLE_DIR = os.path.join(ROOT, "ComfyUI_windows_portable")
COMFY = os.path.join(PORTABLE_DIR, "ComfyUI")
EMBED_PY = os.path.join(PORTABLE_DIR, "python_embeded", "python.exe")
SERVER_LOG = os.path.join(ROOT, "logs", "comfy-server.log")


def log(msg):
    print(msg, flush=True)


log("=== VIDEOGEN DIAG 1 ===")

# --- part 1: the failed run's server log ---
if os.path.isfile(SERVER_LOG):
    with open(SERVER_LOG, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    log("server log: %d chars" % len(text))
    log("--- LOG BEGIN ---")
    if len(text) <= 28000:
        log(text)
    else:
        log(text[:14000])
        log("... [middle omitted] ...")
        log(text[-14000:])
    log("--- LOG END ---")
else:
    log("server log MISSING: %s" % SERVER_LOG)

# --- part 2: GPU micro-tests in the embedded python ---
TESTS = r"""
import traceback

def run(name, fn):
    try:
        fn()
        print("TEST %s: PASS" % name)
    except Exception as e:
        print("TEST %s: FAIL %s: %s" % (name, type(e).__name__, str(e)[:300]))

import torch
print("torch", torch.__version__, "hip", torch.version.hip)
print("arch_list", torch.cuda.get_arch_list())
print("device", torch.cuda.get_device_name(0))

def t1():
    a = torch.randn(256, 256, device="cuda")
    b = (a + a).sum().item()
    assert b == b
run("tensor_add", t1)

def t2():
    m = torch.nn.Linear(512, 512).half().to("cuda")
    x = torch.randn(4, 512, device="cuda", dtype=torch.float16)
    y = m(x)
    assert y.shape == (4, 512)
run("linear_fp16_to_cuda", t2)

def t3():
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    c = a @ a
    torch.cuda.synchronize()
    assert c.shape == (1024, 1024)
run("matmul_fp16", t3)

def t4():
    t = torch.empty(1024, pin_memory=True)
    assert t.is_pinned()
run("pinned_memory", t4)

def t5():
    import torch.nn.functional as F
    q = torch.randn(1, 8, 64, 64, device="cuda", dtype=torch.float16)
    out = F.scaled_dot_product_attention(q, q, q)
    torch.cuda.synchronize()
    assert out.shape == q.shape
run("sdpa_fp16", t5)

def t6():
    m = torch.nn.Conv2d(16, 16, 3, padding=1).half().to("cuda")
    x = torch.randn(1, 16, 64, 64, device="cuda", dtype=torch.float16)
    y = m(x)
    torch.cuda.synchronize()
    assert y.shape == (1, 16, 64, 64)
run("conv2d_fp16", t6)
print("MICROTESTS DONE")
"""
try:
    out = subprocess.run([EMBED_PY, "-B", "-s", "-c", TESTS], capture_output=True, text=True,
                         timeout=600, encoding="utf-8", errors="replace", cwd=COMFY)
    for line in (out.stdout or "").strip().splitlines():
        log("micro: %s" % line)
    if out.returncode != 0:
        log("micro-tests process exit %d; stderr tail: %s" % (out.returncode, (out.stderr or "")[-600:]))
except Exception as e:
    log("micro-tests error: %s" % e)

log("=== DIAG DONE in %.1f s ===" % (time.time() - START))
