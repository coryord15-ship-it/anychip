#!/usr/bin/env python3
"""Build llama-perplexity + llama-bench in the rpc-dual tree (the only
build whose tools can drive the 5700 and the iGPU-over-RPC paths;
hip-mgr segfaults on gfx1010 and its cli has RPC disabled).
Incremental: compiles the two tools against the existing libs.
Niced, -j8 (headroom rule)."""
import os, subprocess, time
os.nice(10)

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

t0 = time.time()
p = subprocess.Popen(
    "nice -n 10 cmake --build "
    "~/src/llama.cpp/build-hip-rpc-dual "
    "--target llama-perplexity llama-bench -j 8 2>&1 | tail -25",
    shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    text=True)
last = time.time()
for line in p.stdout:
    print(line, end="", flush=True)
    if time.time() - last > 60:
        last = time.time()
        hb(f"build still running ({int(time.time()-t0)}s)")
rc = p.wait()
hb(f"build rc={rc} in {time.time()-t0:.0f}s")
r = subprocess.run("ls -la ~/src/llama.cpp/build-hip-rpc-dual"
                   "/bin/llama-perplexity "
                   "~/src/llama.cpp/build-hip-rpc-dual/bin/"
                   "llama-bench 2>&1", shell=True, capture_output=True,
                   text=True)
print(r.stdout + r.stderr)
print("=== done ===")
