# ==== AnyChip power_state_hold probe (card 19).
# Per device: idle baseline -> 70 s sustained fp32 GEMV burn (the
# packed-dot harness kernel, fmt 5) -> clocks sampled every ~2 s via
# ADL -> sustained clocks graded against the card's own stated maxes.
# Verdicts: HOLDS / SAGS with core% and mem% of max; mem% is the
# P2-signature number. Sensor source verified in the discovery job
# (adapter names vs Vulkan, idle activity low, 5700 XT mem anchor).
import base64
import json
import math
import os
import re
import struct
import subprocess
import time

import numpy as np

DEVICE_MATCHES = ["9070", "5700", "Graphics"]  # Vulkan index order 0,1,2
ROWS, K = 4096, 4096
LOAD_S = 70
RESULTS = {"job": "anychip-pstate-hold", "devices": [], "errors": []}
STEP = [0]
TOTAL = [3]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=pstate done={STEP[0]} total={TOTAL[0]} "
          f"value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


ASPM_SUB = "501a4d13-42af-4429-9fd1-a8218c268e20"     # SUB_PCIEXPRESS
ASPM_SETTING = "ee12f906-d277-404b-b6da-e5fa1a576df5"  # ASPM


def pcie_aspm_ac():
    """Current PCIe link-state power management AC index (0=Off)."""
    q = subprocess.run(["powercfg", "/query", "SCHEME_CURRENT",
                        ASPM_SUB, ASPM_SETTING],
                       capture_output=True, text=True, timeout=20).stdout
    m = re.search(r"Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)", q)
    return int(m.group(1), 16) if m else None


def ensure_5700_awake():
    """The Windows equivalent of our Linux 5700 power fix
    (power/control=on on both functions - the card is not allowed to
    power down). On Windows the lane's equivalent state is PCIe ASPM
    Off in the active scheme. Read it; if it is not Off, set it Off
    and read back. Returns the fix-state record either way - a 5700
    grade is only meaningful with this state verified.
    """
    state = {"fix": "pcie_aspm_off (Windows equivalent of Linux "
                    "power/control=on)"}
    try:
        before = pcie_aspm_ac()
        state["aspm_ac_before"] = before
        if before == 0:
            state["applied"] = "already_off"
        else:
            subprocess.run(["powercfg", "/setacvalueindex",
                            "SCHEME_CURRENT", ASPM_SUB, ASPM_SETTING, "0"],
                           capture_output=True, text=True, timeout=20)
            subprocess.run(["powercfg", "/setactive", "SCHEME_CURRENT"],
                           capture_output=True, text=True, timeout=20)
            after = pcie_aspm_ac()
            state["aspm_ac_after"] = after
            state["applied"] = "set_off" if after == 0 else "set_failed"
        scheme = subprocess.run(["powercfg", "/getactivescheme"],
                                capture_output=True, text=True,
                                timeout=20).stdout
        state["active_scheme"] = scheme.strip()
    except Exception as exc:
        state["error"] = f"{type(exc).__name__}: {exc}"
    return state


def adl_key(name):
    low = name.lower()
    if "9070" in low:
        return "9070"
    if "5700" in low:
        return "5700"
    if "graphics" in low:
        return "graphics"
    return None


class Burn:
    def __init__(self, match):
        self.cx = Compute(match)
        self.pipe, _ = self.cx.make_pipeline(
            base64.b64decode(GEMV_SPV_B64), 16)
        rng = np.random.default_rng(20261226)
        a = rng.standard_normal(ROWS * K).astype(np.float32)
        b = rng.standard_normal(K).astype(np.float32)
        self.ba = self._buf(a.tobytes())
        self.bb = self._buf(b.tobytes())
        self.bo = self.cx.make_buffer(256 * 4)
        self.cx.bind(self.pipe, [self.ba, self.bb, self.bo])

    def _buf(self, data):
        buf = self.cx.make_buffer(max(len(data), 4))
        buf.write(data)
        return buf

    def chunk(self, reps):
        return self.cx.run(self.pipe,
                           struct.pack("<IIII", 5, ROWS, K, reps), 256)

    def sink(self):
        return math.fsum(struct.unpack("<256f", self.bo.read(256 * 4)))


def main():
    reader = ADLReader()
    adapters = reader.adapters()
    by_key = {}
    for ad in adapters:
        k = adl_key(ad["name"])
        if k:
            by_key[k] = ad
    result_line("adapters", {"found": [a["name"] for a in adapters],
                             "matched": sorted(by_key.keys())})

    power_dead = {}

    def read_sample(ad):
        a = reader.activity(ad["index"])
        if a is None:
            return None
        pw = None
        # Per-adapter availability: the 9070 exposes no PMLog power
        # sensor on this driver; that must not starve the other
        # adapters' power reads (first version's global counter did).
        if power_dead.get(ad["index"], 0) < 3:
            got = reader.power_w(ad["index"])
            if got:
                pw = got["power_w"]
            else:
                power_dead[ad["index"]] = \
                    power_dead.get(ad["index"], 0) + 1
        return {"core_mhz": a["core_mhz"], "mem_mhz": a["mem_mhz"],
                "power_w": pw, "activity_pct": a["activity_pct"],
                "vddc_mv": a["vddc_mv"], "perf_level": a["perf_level"]}

    # Idle baseline: 6 ticks x 2 s, all adapters.
    idle = {ad["index"]: [] for ad in adapters}
    for _ in range(6):
        for ad in adapters:
            s = read_sample(ad)
            if s:
                idle[ad["index"]].append(s)
        time.sleep(2.0)
    for ad in adapters:
        rows = idle[ad["index"]]
        if rows:
            result_line("idle", {
                "device": ad["name"],
                "core_mhz": _median([r["core_mhz"] for r in rows]),
                "mem_mhz": _median([r["mem_mhz"] for r in rows]),
                "power_w": _median([r["power_w"] for r in rows]),
                "activity_pct": _median([r["activity_pct"] for r in rows]),
            })

    for match in DEVICE_MATCHES:
        key = match.lower()
        ad = by_key.get(key)
        rec = {"match": match}
        if ad is None:
            rec["error"] = "no ADL adapter matched"
            RESULTS["devices"].append(rec)
            result_line("device_error", rec)
            progress(match + "-no-adl")
            continue
        rec["adl_name"] = ad["name"]
        if key == "5700":
            # Cory's correction (Dec 26, 12:12 PM): the 5700 is only
            # measured with our fix set active. Apply/verify the
            # Windows power fix BEFORE its burn and record the state.
            rec["fix_state"] = ensure_5700_awake()
            result_line("fix_state", {"device": ad["name"],
                                      **rec["fix_state"]})
        try:
            burn = Burn(match)
        except Exception as exc:
            rec["error"] = f"Vulkan burn setup: {type(exc).__name__}: {exc}"
            RESULTS["devices"].append(rec)
            result_line("device_error", rec)
            progress(match + "-no-vulkan")
            continue
        rec["vulkan_name"] = burn.cx.device_name
        rec["vulkan_index"] = burn.cx.device_index

        # Calibrate chunk size to ~2 s of work on THIS device.
        t8 = burn.chunk(8)
        reps = int(8 * (SAMPLE_PERIOD_S / max(t8, 1e-3)))
        reps = max(4, min(reps, 4096))
        rec["chunk_reps"] = reps
        rec["calib_s_per_8reps"] = t8

        samples = []
        elems = 0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < LOAD_S:
            secs = burn.chunk(reps)
            elems += ROWS * K * reps
            s = read_sample(ad)
            if s:
                s["t"] = time.perf_counter() - t0
                samples.append(s)
        wall = time.perf_counter() - t0
        rec["burn_wall_s"] = wall
        rec["gelem_s"] = elems / wall / 1e9
        rec["sink"] = burn.sink()
        rec["samples"] = samples

        sustained = summarize(samples)
        od = reader.od_max_clocks(ad["index"])
        spec = spec_for(ad["name"])
        if od:
            max_core, max_mem, src = (od["core_max_mhz"],
                                      od["mem_max_mhz"], "driver_od")
        elif spec:
            max_core, max_mem, src = (spec["core_max_mhz"],
                                      spec["mem_max_mhz"], "spec")
        else:
            max_core = sustained["core_max_mhz"]
            max_mem = sustained["mem_max_mhz"]
            src = "observed_max_only"
        rec["max_core_mhz"] = max_core
        rec["max_mem_mhz"] = max_mem
        rec["od_max"] = od
        rec["spec"] = spec
        grade = grade_device(sustained, max_core, max_mem, src)
        # Source anchors, re-verified every run (the PMLog indices
        # were identified by these same anchors in the fnprobe): the
        # sustained memory clock must sit in the card's known GDDR
        # band and activity must show the burn really loaded the card.
        # A failed anchor voids the grade - no verdict on a suspect
        # source.
        anchors = {"9070": (2300, 2700, 90), "5700": (1650, 1850, 90),
                   "graphics": (None, None, 80)}
        lo, hi, act_min = anchors[key]
        anchor_ok = True
        if lo is not None:
            anchor_ok = (sustained["mem_mhz"] is not None
                         and lo <= sustained["mem_mhz"] <= hi)
        if sustained["activity_pct"] is None \
                or sustained["activity_pct"] < act_min:
            anchor_ok = False
        rec["source_anchor_ok"] = anchor_ok
        if not anchor_ok:
            grade["verdict"] = "UNGRADEABLE"
            grade["flags"] = grade["flags"] + ["source_anchor_failed"]
        rec.update(grade)
        RESULTS["devices"].append(rec)
        result_line("device", {
            "device": ad["name"], "vulkan_name": rec["vulkan_name"],
            "verdict": grade["verdict"],
            "core_pct": grade["core_pct_of_max"],
            "mem_pct": grade["mem_pct_of_max"],
            "p2_signature": grade["p2_signature"],
            "sustained_core_mhz": sustained["core_mhz"],
            "sustained_mem_mhz": sustained["mem_mhz"],
            "max_core_mhz": max_core, "max_mem_mhz": max_mem,
            "max_source": src,
            "sustained_power_w": sustained["power_w"],
            "activity_pct": sustained["activity_pct"],
            "gelem_s": rec["gelem_s"],
        })
        progress(match + "-" + grade["verdict"].lower())
        del burn

    print("RESULT " + json.dumps({"kind": "summary", **RESULTS},
                                 separators=(",", ":")), flush=True)
    print("=== ANYCHIP-PSTATE-HOLD DONE (status=done) ===", flush=True)


main()
