#!/usr/bin/env python3
"""Battery session 5 — recon 2: Vulkan build deps, build-static
inventory, fan/OD interfaces, 5700 second-function fix state,
stage9-proof contents, rocm-smi power read/set surface."""
import json, os, subprocess, time

OUT = os.path.expanduser("~/battery-out")
res = {"boundary": {"job": "s5_recon2", "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def sh(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    except Exception as e:
        return f"ERR {str(e)[:150]}"

SRC = os.path.expanduser("~/wave4-llama/src")
res['build_dirs'] = sh(f"ls -d {SRC}/build*/ 2>/dev/null")
res['build_static_bin'] = sh(f"ls {SRC}/build-static/bin/ 2>/dev/null | head -40")
res['static_devices'] = sh(f"{SRC}/build-static/bin/llama-cli --list-devices 2>&1 | head -12", timeout=60)
res['vk_dev'] = sh("ls /usr/include/vulkan/vulkan.h 2>/dev/null && echo vk-headers-YES || echo vk-headers-NO; "
                   "ls /usr/lib/x86_64-linux-gnu/libvulkan.so 2>/dev/null && echo libvulkan-dev-YES || echo libvulkan-dev-NO; "
                   "ls /usr/lib/x86_64-linux-gnu/cmake/glslang 2>/dev/null | head -3; "
                   f"ls {SRC}/ggml/src/ggml-vulkan/ | head -20; "
                   f"grep -n 'FetchContent\\|find_package' {SRC}/ggml/src/ggml-vulkan/CMakeLists.txt | head -15")
res['fan_card1'] = sh("ls /sys/class/drm/card1/device/hwmon/hwmon7/ | tr '\\n' ' '; echo; "
                      "cat /sys/class/drm/card1/device/hwmon/hwmon7/pwm1_enable 2>/dev/null; "
                      "cat /sys/class/drm/card1/device/hwmon/hwmon7/temp1_input 2>/dev/null")
res['rocm_smi_surface'] = sh("rocm-smi --help 2>&1 | grep -iE 'setfan|setcap|poweroverdrive|setsclk|setperf|showpower|showclocks' | head -12; "
                             "rocm-smi --showpower 2>/dev/null | head -8; "
                             "rocm-smi -d 0 --showclocks 2>/dev/null | head -8")
res['pci_funcs'] = sh("for f in 0000:03:00.0 0000:03:00.1 0000:07:00.0 0000:07:00.1; do "
                      "echo \"$f control=$(cat /sys/bus/pci/devices/$f/power/control 2>/dev/null)\"; done")
res['stage9'] = sh("ls ~/stage9-proof/ | head -25; ls ~/wave4-llama 2>/dev/null")
res['c1_readme'] = sh("head -50 ~/fp8-2000-run-zb/c1_vulkan/README.md 2>/dev/null")
res['ggufpy'] = sh(f"PYTHONPATH={SRC}/gguf-py ~/torch211-venv/bin/python -c 'import gguf; print(\"gguf import OK\")' 2>&1 | head -3")
res['hipcc'] = sh("ls /opt/rocm/bin/hipcc /opt/rocm/bin/amdclang++ 2>/dev/null; ls ~/torch211-venv/lib/python3.*/site-packages/torch/include/ATen/native/hip 2>/dev/null | head -2")

with open(os.path.join(OUT, 's5_recon2.json'), 'w') as f:
    json.dump(res, f, indent=1)
for k, v in res.items():
    if k != 'boundary':
        print(f"===== {k}\n{str(v)[:1200]}", flush=True)
print("recon2 complete", flush=True)
