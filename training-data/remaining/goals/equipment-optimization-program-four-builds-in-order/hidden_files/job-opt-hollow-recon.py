#!/usr/bin/env python3
import os, subprocess, time, json
os.environ.setdefault("OMP_NUM_THREADS","8")
try: os.nice(10)
except: pass
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def run(cmd, timeout=180):
    try:
        r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "")+(r.stderr or "")
    except Exception as e:
        return -9, f"TIMEOUT/ERR {e}"
hb("recon start")
rc,o=run("for a in 0000:07:00.0 0000:07:00.1; do echo on | sudo -n tee /sys/bus/pci/devices/$a/power/control >/dev/null 2>&1; echo \"$a control=$(cat /sys/bus/pci/devices/$a/power/control)\"; done; cat /opt/rocm/.info/version; df -h /home | tail -1; nproc; free -g | head -2")
out("SYS "+o.replace("\n"," | ")[:2000])
rc,o=run("cat ~/joe-link/opt-hollow-phases.json; echo ===; cat ~/joe-link/opt-plan-phases.json")
out("PHASES "+o[:5000])
rc,o=run("ls ~/src/; echo ---; git -C ~/src/rocm-libraries log --oneline -2 2>/dev/null; git -C ~/src/rocm-libraries rev-parse HEAD 2>/dev/null; ls ~/src/rocm-libraries/projects/ 2>/dev/null; echo ---INSTALLS---; ls -d ~/*gfx1010* ~/*install* 2>/dev/null; du -sh ~/rocblas-gfx1010-install 2>/dev/null; ls ~/rocblas-gfx1010-install 2>/dev/null")
out("SRC "+o[:5000])
rc,o=run("ls ~/src/rocm-libraries/projects/rocrand/ ~/src/rocm-libraries/projects/rocsparse/ ~/src/rocm-libraries/projects/hipsolver/ 2>/dev/null | head -100; echo ---MIOpen---; ls -d ~/src/MIOpen* ~/src/miopen* 2>/dev/null; find ~/src -maxdepth 2 -iname '*miopen*' 2>/dev/null | head")
out("PROJ "+o[:5000])
rc,o=run("ls ~/src/rocm-libraries/projects/rocblas/ 2>/dev/null | head; find ~ -maxdepth 3 -name '*.md' -path '*rocblas*' 2>/dev/null | head; ls ~/src/rocm-libraries-1010lt 2>/dev/null | head; find ~/ -maxdepth 2 -name '*GFX1010*' 2>/dev/null | head; ls ~/joe-link/*.md 2>/dev/null | head -20")
out("BLAS "+o[:4000])
rc,o=run("grep -rn 'GFX1010\\|gfx1010' ~/src/rocm-libraries/projects/rocblas/GFX1010-ROCBLAS.md 2>/dev/null | head -5; cat ~/src/rocm-libraries/projects/rocblas/GFX1010-ROCBLAS.md 2>/dev/null | head -80")
out("RECIPE "+o[:5000])
rc,o=run("for p in rocrand rocsparse hipsolver rocsolver rocblas; do d=~/src/rocm-libraries/projects/$p; echo \"== $p ==\"; ls $d/CMakeLists.txt $d/README.md 2>/dev/null; grep -m5 -i 'AMDGPU_TARGETS\\|GPU_TARGETS\\|CMAKE_HIP_ARCH' $d/CMakeLists.txt 2>/dev/null; done; cmake --version | head -1; /opt/rocm/bin/hipcc --version | head -2; python3 -c 'import numpy; print(numpy.__version__)'")
out("CMAKE "+o[:4000])
hb("recon done")
out("[done] opt-hollow-recon")
