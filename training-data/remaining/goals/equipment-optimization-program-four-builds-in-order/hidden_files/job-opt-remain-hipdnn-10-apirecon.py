import subprocess, os
os.nice(10)
def run(cmd, timeout=120):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
def show(label, cmd, lim=2600):
    print(f"=== {label} ==="); print(run(cmd)[:lim])
show("install lib full", "ls -la ~/hipdnn-gfx1201-1010-install/lib/ | head -30; ls ~/hipdnn-gfx1201-1010-install/include/hipdnn/ 2>/dev/null; find ~/hipdnn-gfx1201-1010-install/include -maxdepth 2 -type d | head -20")
show("backend C API create", "grep -rn 'hipdnnCreate\\|hipdnnBackendCreateDescriptor' ~/hipdnn-gfx1201-1010-install/include/hipdnn/backend/*.h 2>/dev/null | head -8; find ~/hipdnn-gfx1201-1010-install/include -name '*.h' | head -20")
show("example plugin presets", "cat ~/src/rocm-libraries/projects/hipdnn/samples/example_engine_plugin/CMakePresets.json | head -60")
show("conv sample files", "ls ~/src/rocm-libraries/projects/hipdnn/samples/convolution/; grep -rn 'PLUGIN\\|plugin' ~/src/rocm-libraries/projects/hipdnn/samples/convolution/*.cpp ~/src/rocm-libraries/projects/hipdnn/samples/convolution/*.md 2>/dev/null | head -15")
print("[done] apirecon")
import time; print("HOLD", flush=True); time.sleep(20)
