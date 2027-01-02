# Job: sglang gfx1201 bring-up install (test 3, part 1)
# Run ONLY when the FP8-2000 campaign is finished (Cory's priority order).
# Route follows the community-proven RDNA path from sglang #30599 comments:
# build sgl-kernel from source for the arch, no CUDA flashinfer, torch ROCm.
import subprocess, os, sys, threading, time

HOME = os.path.expanduser("~")
VENV = os.path.join(HOME, "sglang-test-venv")
SRC = os.path.join(HOME, "sglang-src")
LOG = os.path.expanduser("~/first-tests/sglang")
os.makedirs(LOG, exist_ok=True)

def run_hb(cmd, timeout=3600, env=None, cwd=None):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env=e, cwd=cwd)
    t0 = time.time()
    def hb():
        while p.poll() is None:
            time.sleep(60)
            print(f"  ...heartbeat {int(time.time()-t0)}s :: {cmd[:80]}", flush=True)
    threading.Thread(target=hb, daemon=True).start()
    out, _ = p.communicate(timeout=timeout)
    print(out[-3000:], flush=True)
    return p.returncode

print("== venv + torch 2.11.0 rocm7.2 (system ROCm is 7.2.4) ==", flush=True)
run_hb(f"python3 -m venv {VENV} && {VENV}/bin/pip install -U pip -q", 600)
rc = run_hb(f"{VENV}/bin/pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/rocm7.2", 3600)
print("torch rc", rc, flush=True)
# FALLBACK LADDER if torch 2.11 fights sglang's pins: torch==2.9.1 rocm7.2 index,
# then the #31137 PR branch instead of main. Record which rung worked.

print("== clone sglang main ==", flush=True)
if not os.path.isdir(SRC):
    run_hb(f"git clone --depth 1 https://github.com/sgl-project/sglang {SRC}", 1800)
print(run_hb(f"cd {SRC} && git log --oneline -2 && git rev-parse HEAD", 120), flush=True)

print("== sgl-kernel allowlist state on main (decision point) ==", flush=True)
print(run_hb(f"grep -n 'gfx' {SRC}/sgl-kernel/setup_rocm.py | head -30", 60), flush=True)
patched = run_hb(f"grep -c 'gfx1201' {SRC}/sgl-kernel/setup_rocm.py", 60)
# run_hb prints the count inside its output block; the patch step below is
# idempotent and only fires if the build rejects the arch — see build log.
print("== build sgl-kernel for gfx1201 ==", flush=True)
env = {"AMDGPU_TARGET": "gfx1201", "PYTORCH_ROCM_ARCH": "gfx1201",
       "ROCM_PATH": "/opt/rocm", "MAX_JOBS": "8"}
rc = run_hb(f"nice -n 10 {VENV}/bin/python setup_rocm.py bdist_wheel", 5400, env=env,
            cwd=os.path.join(SRC, "sgl-kernel"))
print("sgl-kernel build rc", rc, flush=True)
if rc != 0:
    print("BUILD FAILED on main. Next rung: apply the #31137-style RDNA patch "
          "(add gfx1201 to RDNA_TARGETS + WARP_SIZE=32 host fix + TopK LDS cap) "
          "as a TEST-ONLY local change, log the diff here, rebuild.", flush=True)
    print(run_hb(f"grep -n 'RDNA_TARGETS\\|WARP_SIZE\\|sys.exit' {SRC}/sgl-kernel/setup_rocm.py | head", 60), flush=True)
    print("FTSGLANG_INSTALL_NEEDS_PATCH", flush=True)
    sys.exit(0)
rc = run_hb(f"{VENV}/bin/pip install --force-reinstall --no-deps {SRC}/sgl-kernel/dist/*.whl", 600)
print("wheel install rc", rc, flush=True)

print("== install sglang python package (no-deps, then filtered deps) ==", flush=True)
rc = run_hb(f"{VENV}/bin/pip install -e . --no-deps", 1200, cwd=os.path.join(SRC, "python"))
print("sglang editable rc", rc, flush=True)
# runtime deps minus CUDA-only packages (flashinfer must NOT be the CUDA build)
deps = ("transformers accelerate safetensors huggingface_hub tokenizers "
        "fastapi uvicorn pydantic requests aiohttp numpy pillow psutil "
        "setproctitle tqdm zmq pybase64 orjson partial-json-parser "
        "interegular lark outlines xgrammar torchcodec 2>/dev/null || true")
run_hb(f"{VENV}/bin/pip install {deps.split(' 2>')[0]}", 2400)
run_hb(f"{VENV}/bin/pip uninstall -y flashinfer-python flashinfer-cubin flashinfer 2>/dev/null; true", 300)

print("== import test ==", flush=True)
rc = run_hb(f"HIP_VISIBLE_DEVICES=0 {VENV}/bin/python -c \"import torch, sgl_kernel, sglang; "
            f"print('torch', torch.__version__); print('arch', torch.cuda.get_device_properties(0).gcnArchName); "
            f"print('sglang import OK')\"", 600)
print("import rc", rc, flush=True)
print("FTSGLANG_INSTALL_DONE", flush=True)
