#!/usr/bin/env python3
"""Stage 4 diagnosis, two questions:
(1) Why did the merged-libpath SGEMM abort on the iGPU?
    Compare the merged dir against the real PFX library
    dir, and rerun the stock-lib SGEMM on the iGPU with
    the libpath pointed straight at the PFX library dir.
(2) Why was the iGPU flat during the server run? Read the
    stage 4 server log's own placement lines."""
import subprocess, os

WORK = "~/joe-link/gap-probe"
PFX = "~/rocblas-gfx1036-install"
MERGED = "~/rocblas-merged-library"

def run(cmd, timeout=180, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("PFX_LAYOUT: " + run(f"find {PFX} -name 'TensileLibrary*' | head -6; find {PFX} -type d -name library", 60)[1].replace("\n", " | "), flush=True)
print("MERGED_1036: " + run(f"ls {MERGED} | grep -ci gfx1036; ls {MERGED} | grep -i 'gfx1036' | head -6; ls {MERGED} | wc -l", 30)[1].replace("\n", " | "), flush=True)
rc, pfxlib = run(f"find {PFX} -type d -name library | head -1", 30)
pfxlib = pfxlib.strip()
print(f"PFX_LIBDIR: {pfxlib}", flush=True)
if pfxlib:
    print("PFXLIB_1036: " + run(f"ls {pfxlib} | grep -ci gfx1036; ls {pfxlib} | grep -i gfx1036 | head -6", 30)[1].replace("\n", " | "), flush=True)
    rc, out = run(f"ROCBLAS_TENSILE_LIBPATH={pfxlib} timeout 240 {WORK}/sgemmstock 2>&1 | grep -av TensileLibrary | grep -E 'SGEMM512|SPOT i=0 ' | head -2",
                  280, {"HIP_VISIBLE_DEVICES": "2"})
    print(f"SGEMM_IGPU_PFXLIBPATH rc={rc}: " + out.replace("\n", " | ")[:300], flush=True)
print("SERVER_PLACEMENT: " + run(f"grep -aiE 'tensor.*(ROCm|CPU)|override|offload|ffn' {WORK}/stage4-server.log | grep -av TensileLibrary | head -16", 30)[1][:1400], flush=True)
print("SERVER_DEVICES: " + run(f"grep -aiE 'ROCm[0-9]|device 0|device 1|ggml_cuda_init' {WORK}/stage4-server.log | grep -av TensileLibrary | head -8", 30)[1][:800], flush=True)
print("DONE_DIAG4", flush=True)
