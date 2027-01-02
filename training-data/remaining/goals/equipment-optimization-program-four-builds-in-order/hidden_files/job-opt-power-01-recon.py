#!/usr/bin/env python3
# opt-power-01-recon: Build 6 step 1 - inventory amdgpu controls on the 9070 XT
# BY NAME, record stock verbatim, check writability, locate bench harnesses.
# NO setting changes except writing the CURRENT power cap value back unchanged.
import subprocess, os, json, sys, glob, time

os.environ.setdefault("OMP_NUM_THREADS", "8")
NICE = ["nice", "-n", "10"]

def sh(cmd, timeout=120):
    try:
        p = subprocess.run(NICE + ["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

def hb(msg=""):
    print(f"[hb] {msg}", flush=True)

def flip(path, idx, state, note=None):
    try:
        d = json.load(open(path))
        items = d if isinstance(d, list) else d.get("items", [])
        if 0 <= idx < len(items):
            items[idx]["state"] = state
            if note: items[idx]["note"] = note
        json.dump(d, open(path, "w"), indent=1)
    except Exception as e:
        print("FLIP_FAIL", path, idx, e, flush=True)

POWER = "~/joe-link/opt-power-phases.json"
PLAN = "~/joe-link/opt-plan-phases.json"
flip(PLAN, 6, "running")
flip(POWER, 0, "running")
hb("recon start")

print("=== CMDLINE ===", flush=True)
rc, o = sh("cat /proc/cmdline"); print(o, flush=True)
print("=== KERNEL ===", flush=True)
rc, o = sh("uname -r; cat /sys/module/amdgpu/parameters/ppfeaturemask 2>/dev/null || echo 'ppfeaturemask param file absent'", timeout=30); print(o, flush=True)

print("=== DRM DEVICES ===", flush=True)
devices = []
for devdir in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
    def rd(p):
        try: return open(p).read().strip()
        except Exception: return ""
    vendor = rd(devdir + "/vendor"); device = rd(devdir + "/device")
    name = rd(devdir + "/product_name") or rd(devdir + "/label")
    uevent = rd(devdir + "/uevent")
    driver = ""
    try: driver = os.path.basename(os.readlink(devdir + "/driver"))
    except Exception: pass
    info = {"path": devdir, "vendor": vendor, "device": device, "product_name": name, "driver": driver, "uevent": uevent[:300]}
    devices.append(info)
    print(json.dumps(info), flush=True)

# Identify the 9070 XT: use rocm-smi mapping + device id. gfx1201 PCI device id is 0x7550.
rc, o = sh("/opt/rocm/bin/rocm-smi --showproductname --showid 2>&1 | head -40", timeout=60)
print("=== ROCM-SMI PRODUCT ===", flush=True); print(o, flush=True)
rc, o = sh("/opt/rocm/bin/rocm-smi --showallinfo 2>&1 | head -80", timeout=60)
print("=== ROCM-SMI ALLINFO (head) ===", flush=True); print(o, flush=True)

target = None
for d in devices:
    if d["device"] == "0x7550":
        target = d["path"]
if not target:
    # fallback: ask rocm-smi which card index, then match via drm path listing in /sys/class/drm
    print("WARN: no 0x7550 device id found in sysfs scan", flush=True)
print("TARGET_9070XT_SYSFS =", target, flush=True)

if target:
    print("=== 9070XT CONTROLS ===", flush=True)
    for f in ["pp_od_clk_voltage", "pp_dpm_sclk", "pp_dpm_mclk", "pp_power_profile_mode", "power_dpm_state", "power_dpm_force_performance_level"]:
        p = f"{target}/{f}"
        rc, o = sh(f"ls -la {p} 2>&1; echo '--- content ---'; cat {p} 2>&1 | head -40", timeout=30)
        print(f"--- {f} ---\n{o}", flush=True)
    hw = glob.glob(target + "/hwmon/hwmon*")
    print("HWMON dirs:", hw, flush=True)
    for h in hw:
        print("hwmon name:", open(h + "/name").read().strip() if os.path.exists(h + "/name") else "?", flush=True)
        for f in sorted(os.listdir(h)):
            if f.startswith(("power", "freq", "temp", "in", "fan")):
                try: v = open(os.path.join(h, f)).read().strip()
                except Exception as e: v = f"ERR {e}"
                print(f"  {f} = {v} (writable={os.access(os.path.join(h,f), os.W_OK)})", flush=True)
    # writability test: write CURRENT power1_cap back unchanged via sudo
    caps = [h for h in hw if os.path.exists(h + "/power1_cap")]
    if caps:
        h = caps[0]
        cur = open(h + "/power1_cap").read().strip()
        rc, o = sh(f"echo {cur} | sudo -n tee {h}/power1_cap >/dev/null 2>&1; echo rc=$?; cat {h}/power1_cap", timeout=30)
        print(f"POWER_CAP_WRITEBACK_TEST cur={cur} result: {o}", flush=True)
    # OD write test: do NOT write in recon. Only perms:
    print("pp_od_clk_voltage os.access W_OK (as cory, pre-sudo):", os.access(target + "/pp_od_clk_voltage", os.W_OK), flush=True)
    rc, o = sh(f"sudo -n test -w {target}/pp_od_clk_voltage && echo SUDO_WRITABLE || echo SUDO_NOT_WRITABLE", timeout=30)
    print("OD sudo writability:", o, flush=True)
    rc, o = sh(f"sudo -n test -w {caps[0]}/power1_cap && echo SUDO_WRITABLE || echo SUDO_NOT_WRITABLE", timeout=30) if caps else (0, "no hwmon")
    print("CAP sudo writability:", o, flush=True)

print("=== STOCK TELEMETRY (rocm-smi) ===", flush=True)
rc, o = sh("/opt/rocm/bin/rocm-smi --showclocks --showpower --showtemp --showvoltage 2>&1 | head -60", timeout=60)
print(o, flush=True)

print("=== HARNESS LOCATIONS ===", flush=True)
rc, o = sh("ls -la ~/ltbench2 2>/dev/null; ls -d ~/src/llama.cpp* ~/llama.cpp* ~/llama.cpp* 2>/dev/null; find ~/src -maxdepth 3 -name 'llama-bench' 2>/dev/null | head; find ~ -maxdepth 4 -name 'llama-bench' 2>/dev/null | head", timeout=60)
print(o, flush=True)
rc, o = sh("find ~ /mnt/nvme-stage ~/.lmstudio/models -iname '*qwen2.5-0.5b*.gguf' 2>/dev/null | head; find ~ -iname '*.gguf' -size -3G 2>/dev/null | grep -v trunkmix | head -10", timeout=120)
print("SMALL MODELS:", o, flush=True)
rc, o = sh("ls ~/hipblaslt-override 2>/dev/null | head; echo ---; df -h ~ | tail -1; nproc", timeout=30)
print(o, flush=True)

flip(POWER, 0, "done", "Recon done in job opt-power-01 (see record-build6 for the verbatim inventory).")
print("RECON_DONE target=", target, flush=True)
