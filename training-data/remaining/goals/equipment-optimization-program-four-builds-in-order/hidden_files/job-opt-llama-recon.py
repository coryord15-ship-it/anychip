#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=120):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e:
        return -9, f"TIMEOUT/ERR {e}"

hb("recon start")
# power control
rc,o=run("for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); dev=$(cat $d/device 2>/dev/null); if [ \"$v\" = \"0x1002\" ] && { [ \"$dev\" = \"0x731f\" ] || [ \"$dev\" = \"0xab38\" ]; }; then echo on | sudo -n tee $d/power/control >/dev/null 2>&1; echo \"$d dev=$dev control=$(cat $d/power/control)\"; fi; done")
out("PWR "+o.strip().replace("\n"," | "))
rc,o=run("ls -la ~/src/ 2>/dev/null; echo ---HOME---; ls -la ~ | head -60; echo ---JOELINK---; ls -la ~/joe-link/ | head -80")
out(o[:6000])
rc,o=run("cat ~/joe-link/opt-llama-phases.json 2>/dev/null; echo ===PLAN===; cat ~/joe-link/opt-plan-phases.json 2>/dev/null")
out("PHASES "+o[:4000])
rc,o=run("find ~ -maxdepth 4 -name 'llama.cpp' -o -maxdepth 4 -name '*llama*' 2>/dev/null | head -60; echo ---; ls -d ~/src/llama* ~/llama* ~/src/* 2>/dev/null")
out("LLAMA_FIND "+o[:4000])
hb("llama inventory")
rc,o=run("""
for d in ~/src/llama.cpp ~/llama.cpp ~/src/llama*; do if [ -d "$d" ]; then echo "== $d =="; ls "$d" | head -40; git -C "$d" log --oneline -3 2>/dev/null; git -C "$d" status --short 2>/dev/null | head -20; git -C "$d" rev-parse HEAD 2>/dev/null; ls "$d/build" 2>/dev/null | head -40; find "$d" -maxdepth 3 -name 'llama-cli' -o -maxdepth 3 -name 'llama-bench' 2>/dev/null; fi; done
""")
out("LLAMA_INV "+o[:6000])
rc,o=run("ls -R ~/hip-kernel 2>/dev/null | head -200; echo ---SIZES---; du -sh ~/hip-kernel/* 2>/dev/null; find ~/hip-kernel -name '*.cpp' -o -name '*.h' -o -name '*.hip*' -o -name '*.so' | head -60")
out("HIPKERNEL "+o[:6000])
hb("ggml hip dispatch")
rc,o=run("""
D=$(ls -d ~/src/llama.cpp 2>/dev/null || ls -d ~/llama.cpp 2>/dev/null); echo CLONE=$D
ls $D/ggml/src/ggml-hip/ 2>/dev/null; ls $D/ggml/src/ 2>/dev/null | head -40
grep -rn "q8_0" $D/ggml/src/ggml-hip/*.cu $D/ggml/src/ggml-hip/*.cuh 2>/dev/null | head -120
""")
out("GGML_HIP "+o[:8000])
rc,o=run("""
D=$(ls -d ~/src/llama.cpp 2>/dev/null); grep -rn "mul_mat_vec_q\\|vec_dot_q8_0\\|GGML_TYPE_Q8_0" $D/ggml/src/ggml-hip/ 2>/dev/null | head -120; echo ===CMAKE===; grep -rn "gfx1010\\|GGML_HIP\\|AMDGPU_TARGETS\\|CMAKE_HIP_ARCH" $D/build/CMakeCache.txt 2>/dev/null | head -40; cat $D/build/CMakeCache.txt 2>/dev/null | grep -i -E "hip|gfx|rocm" | head -40
""")
out("DISPATCH "+o[:8000])
hb("models")
rc,o=run("find /mnt ~/ -maxdepth 5 -name '*.gguf' 2>/dev/null | head -40; echo ---; ls -lh ~/hip-kernel/b5/weights/ 2>/dev/null | head -20; ls /mnt/nvme-stage/auth-models/ 2>/dev/null; du -sh /mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct 2>/dev/null; ls ~/hip-kernel/b5/*.so ~/hip-kernel/b5/*.cpp 2>/dev/null; ls -lh ~/hip-kernel/b5/")
out("MODELS "+o[:6000])
rc,o=run("rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -20; rocm-smi --showmeminfo vram 2>/dev/null | grep Used; hipcc --version 2>/dev/null | head -3; ls /opt/rocm/bin/hipcc 2>/dev/null; which hipcc")
out("GPUINFO "+o[:3000])
hb("recon done")
out("[done] opt-llama-recon")
