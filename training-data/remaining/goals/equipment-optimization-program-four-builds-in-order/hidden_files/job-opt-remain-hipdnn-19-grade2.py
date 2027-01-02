import subprocess, os
os.nice(10)
def run(cmd, timeout=900, env=None):
    e = dict(os.environ); e.update(env or {})
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
    return (r.stdout + r.stderr).strip(), r.returncode
INST = "~/hipdnn-gfx1201-1010-install"
out, _ = run(f"ls {INST}/include/hipdnn/frontend/ | head; ls {INST}/include/hipdnn/data_sdk/utilities/ 2>/dev/null | head -5; find {INST}/include -name 'Tensor.hpp' -o -name 'hipdnn_frontend.hpp' | head")
print(out)
cmd = (f"/opt/rocm/bin/hipcc -std=c++17 -O2 --offload-arch=gfx1201 --offload-arch=gfx1010 "
       f"-I{INST}/include -I{INST}/include/hipdnn -I{INST}/include/hipdnn/data_sdk -I{INST}/include/hipdnn/frontend -I{INST}/include/hipdnn/backend ~/hipdnn-grade/grade.cpp -o ~/hipdnn-grade/grade "
       f"-L{INST}/lib -lhipdnn_backend -Wl,-rpath,{INST}/lib 2>&1; echo COMPILE_RC=$?")
out, _ = run(cmd)
print(out[-1200:])
if "COMPILE_RC=0" in out:
    for vis, expect, label in [("0", "9070", "gfx1201"), ("1", "5700", "gfx1010")]:
        if vis == "1":
            out2, _ = run("sudo -n sh -c 'echo on > /sys/bus/pci/devices/0000:07:00.0/power/control; echo on > /sys/bus/pci/devices/0000:07:00.1/power/control'; cat /sys/bus/pci/devices/0000:07:00.0/power/control")
            print("POWER_CONTROL_5700", out2)
        env = {"HIP_VISIBLE_DEVICES": vis, "TENSILE_AUTO_GSU_ALGO": "1"}
        out, rc = run(f"~/hipdnn-grade/grade {expect}; echo GRADE_RC=$?", env=env)
        print(f"--- GRADE {label} ---"); print(out)
print("[done] hipdnn-grade2")
import time; print("HOLD", flush=True); time.sleep(20)
