# ==== AnyChip power_state_hold: sensor discovery (runs BEFORE the
# hold probe). Question: is there a trustworthy clock source on this
# Windows box? Checks ADL (atiadlxx.dll) end to end - init, adapter
# enumeration, idle activity, OD clock ranges, OD6 power - cross-checks
# adapter names against the Vulkan enumeration, and looks for any
# other sensor tooling already on the box. Prints everything; the
# hold probe is only built on a source that passes here.
import json
import os
import re
import subprocess
import sys
import time

RESULTS = {"job": "anychip-pstate-hold-discovery", "checks": {},
           "adapters": [], "errors": []}


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def main():
    ck = RESULTS["checks"]
    dll_path = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"),
                            "System32", "atiadlxx.dll")
    ck["atiadlxx_present"] = os.path.exists(dll_path)
    result_line("dll", {"path": dll_path, "present": ck["atiadlxx_present"]})

    reader = None
    for enum_mode in (1, 0):
        try:
            reader = ADLReader(enum_connected=enum_mode)
            ads = reader.adapters()
            ck["adl_enum_mode"] = enum_mode
            ck["adl_adapter_count"] = len(ads)
            if ads:
                break
            reader.close()
            reader = None
        except Exception as exc:
            RESULTS["errors"].append(f"ADL init enum={enum_mode}: "
                                     f"{type(exc).__name__}: {exc}")
    result_line("adl_init", {"ok": reader is not None,
                             "enum_mode": ck.get("adl_enum_mode"),
                             "adapters": ck.get("adl_adapter_count")})

    if reader is not None:
        for ad in reader.adapters():
            row = dict(ad)
            idle = []
            for _ in range(3):
                a = reader.activity(ad["index"])
                if a:
                    idle.append(a)
                time.sleep(1.0)
            row["idle_activity"] = idle
            row["od_max"] = reader.od_max_clocks(ad["index"])
            row["power"] = reader.power_w(ad["index"])
            RESULTS["adapters"].append(row)
            result_line("adapter", row)

    # Vulkan cross-check: the names ADL reports must match these.
    try:
        cx = Compute("9070")
        vk_names = [d[1] for d in cx.devices]
    except Exception as exc:
        vk_names = []
        RESULTS["errors"].append(f"Vulkan enum: {type(exc).__name__}: {exc}")
    ck["vulkan_devices"] = vk_names
    result_line("vulkan", {"devices": vk_names})

    # 5700 XT fix state (Cory's correction, Dec 26 12:12 PM: the 5700
    # is measured WITH our fix set, never in its default state). The
    # headline fix is Linux sysfs power/control=on on both functions;
    # the Windows-side equivalents are the active power scheme and
    # PCIe link-state power management (ASPM). Read both, plus the
    # 5700's PnPCapabilities value when the registry exposes it.
    fix = {}
    try:
        out = subprocess.run(["powercfg", "/getactivescheme"],
                             capture_output=True, text=True,
                             timeout=20).stdout
        fix["active_scheme"] = out.strip()
        q = subprocess.run(
            ["powercfg", "/query", "SCHEME_CURRENT",
             "501a4d13-42af-4429-9fd1-a8218c268e20",
             "ee12f906-d277-404b-b6da-e5fa1a576df5"],
            capture_output=True, text=True, timeout=20).stdout
        m = re.search(r"Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)",
                      q)
        fix["pcie_aspm_ac_index"] = int(m.group(1), 16) if m else None
        fix["pcie_aspm_meaning"] = {0: "Off", 1: "Moderate power savings",
                                    2: "Maximum power savings"}.get(
                                        fix["pcie_aspm_ac_index"],
                                        "unknown")
    except Exception as exc:
        fix["error"] = f"{type(exc).__name__}: {exc}"
    for ad in RESULTS["adapters"]:
        if "5700" in ad["name"]:
            fix["adapter_5700"] = ad["name"]
    ck["fix_state"] = fix
    result_line("fix_state", fix)

    # Any other sensor tooling already installed? (Presence only -
    # nothing is installed or downloaded by this probe.)
    candidates = [
        r"C:\Program Files\HWiNFO64\HWiNFO64.exe",
        r"C:\Program Files (x86)\HWiNFO64\HWiNFO64.exe",
        r"C:\Program Files\GPU-Z\GPU-Z.exe",
        r"C:\Program Files\LibreHardwareMonitor\LibreHardwareMonitor.exe",
        r"C:\Program Files\AMD\CNext\CNext\RadeonSoftware.exe",
        r"C:\Program Files\AMD\Performance Profile Client\AMDRyzenMaster.exe",
    ]
    ck["other_tooling"] = {p: os.path.exists(p) for p in candidates}
    result_line("tooling", ck["other_tooling"])

    print("RESULT " + json.dumps({"kind": "summary", **RESULTS},
                                 separators=(",", ":")), flush=True)
    print("=== ANYCHIP-PSTATE-DISCOVERY DONE (status=done) ===", flush=True)


main()
