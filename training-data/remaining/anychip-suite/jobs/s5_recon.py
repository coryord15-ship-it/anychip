#!/usr/bin/env python3
"""Battery session 5 — recon (read-only): llama.cpp builds/backends,
FP8 GGUF availability, Vulkan stack, 5700 fix state, power controls."""
import json, os, subprocess, time

OUT = os.path.expanduser("~/battery-out")
os.makedirs(OUT, exist_ok=True)
res = {"boundary": {"job": "s5_recon", "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def sh(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    except Exception as e:
        return f"ERR {str(e)[:150]}"

# ---- devices / clocks ----
res['rocm_smi'] = sh("rocm-smi --showproductname --showuniqueid 2>/dev/null | head -30")
res['drm_cards'] = sh("for c in /sys/class/drm/card[0-9]; do echo \"$c -> $(readlink -f $c/device) vendor=$(cat $c/device/vendor 2>/dev/null)\"; done")
res['hwmon_map'] = sh("for h in /sys/class/drm/card[0-9]/device/hwmon/hwmon*; do echo \"$h name=$(cat $h/name 2>/dev/null)\"; done")
beat("devices probed")

# ---- power / fan / voltage controls (9070 = card1, 5700 = card2) ----
for card, nm in (("card1", "gfx1201"), ("card2", "gfx1010")):
    d = f"/sys/class/drm/{card}/device"
    res[f'power_{nm}'] = {
        'control': sh(f"cat {d}/power/control 2>/dev/null"),
        'cap': sh(f"cat {d}/hwmon/hwmon*/power1_cap 2>/dev/null"),
        'cap_default': sh(f"cat {d}/hwmon/hwmon*/power1_cap_default 2>/dev/null"),
        'cap_max': sh(f"cat {d}/hwmon/hwmon*/power1_cap_max 2>/dev/null"),
        'cap_min': sh(f"cat {d}/hwmon/hwmon*/power1_cap_min 2>/dev/null"),
        'power1_input': sh(f"cat {d}/hwmon/hwmon*/power1_input 2>/dev/null"),
        'pwm1': sh(f"cat {d}/hwmon/hwmon*/pwm1 2>/dev/null; cat {d}/hwmon/hwmon*/pwm1_enable 2>/dev/null"),
        'fan1_input': sh(f"cat {d}/hwmon/hwmon*/fan1_input 2>/dev/null"),
        'od_clk_present': sh(f"ls {d}/pp_od_clk_voltage 2>/dev/null && echo PRESENT || echo absent"),
        'perflevel': sh(f"cat {d}/power_dpm_force_performance_level 2>/dev/null"),
        'sclk_states': sh(f"cat {d}/pp_dpm_sclk 2>/dev/null | head -12"),
        'writable_test': sh(f"test -w {d}/hwmon/hwmon*/power1_cap && echo cap-writable || echo cap-not-writable; test -w {d}/pp_od_clk_voltage && echo od-writable || echo od-not-writable"),
    }
res['sudo'] = sh("sudo -n true 2>&1 && echo sudo-ok || echo sudo-no")
beat("power controls probed")

# ---- llama.cpp tree + builds ----
SRC = os.path.expanduser("~/wave4-llama/src")
res['llama_tree'] = sh(f"ls {SRC} 2>/dev/null | head -20; git -C {SRC} log --oneline -1 2>/dev/null; git -C {SRC} status --porcelain 2>/dev/null | head -5")
res['llama_builds'] = sh(f"ls -d {SRC}/build* 2>/dev/null; for b in {SRC}/build*/; do echo \"== $b\"; ls $b/bin 2>/dev/null | head -8; grep -E 'GGML_HIP|GGML_VULKAN|GGML_STATIC|CMAKE_BUILD_TYPE' $b/CMakeCache.txt 2>/dev/null; done")
res['fp8_type_in_tree'] = sh(f"grep -rn 'F8_E4M3\\|GGML_TYPE_COUNT' {SRC}/ggml/include/ggml.h | head -8; grep -n 'f8_e4m3\\|F8_E4M3' {SRC}/ggml/src/ggml.c | head -5")
beat("llama tree probed")

# ---- FP8 GGUF models on disk ----
res['gguf_files'] = sh("find /mnt/nvme-stage ~/models ~/wave4-llama -name '*.gguf' 2>/dev/null | head -30")
res['gguf_py'] = sh("ls ~/wave4-llama/src/gguf-py 2>/dev/null | head -5; ~/torch211-venv/bin/python -c 'import gguf; print(\"gguf-py OK\", gguf.__version__ if hasattr(gguf,\"__version__\") else \"\")' 2>&1 | head -2")
beat("gguf probed")

# ---- Vulkan stack ----
res['vulkaninfo'] = sh("vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|apiVersion|driverName|GPU id' | head -20")
res['glslang'] = sh("glslangValidator --version 2>/dev/null | head -2; which glslangValidator spirv-as")
res['vk_fp8_ext'] = sh("vulkaninfo 2>/dev/null | grep -i 'float8\\|shader_float8' | head -6")
beat("vulkan probed")

# ---- 5700 emulated-path assets ----
res['s5700_assets'] = sh("ls -d ~/hipblaslt-gfx1010-install ~/rocblas-gfx1010-install ~/stage9-proof 2>/dev/null; ls ~/hipblaslt-gfx1010-install/lib 2>/dev/null | head -5; ls ~/stage9-proof 2>/dev/null | head -10")
res['torch_devices'] = sh("~/torch211-venv/bin/python -c \"import torch; print(torch.__version__); [print(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]\" 2>&1 | head -6", timeout=180)
beat("5700 assets probed")

# ---- C1 harness ----
res['c1'] = sh("ls ~/workspace 2>/dev/null | head -2; ls ~/fp8-2000-run-zb/c1_vulkan/ 2>/dev/null | head; find ~ -maxdepth 3 -name 'vk_host*' 2>/dev/null | head; find ~ -maxdepth 4 -path '*c1_vulkan*' -name '*.md' 2>/dev/null | head -3")
res['battery_out'] = sh("ls ~/battery-out/ | head -40; ls ~/battery-out/s2 2>/dev/null | head")

with open(os.path.join(OUT, 's5_recon.json'), 'w') as f:
    json.dump(res, f, indent=1)
for k, v in res.items():
    print(f"--- {k}: {str(v)[:400]}", flush=True)
beat("recon complete")
