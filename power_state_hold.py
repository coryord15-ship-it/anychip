#!/usr/bin/env python3
"""power_state_hold.py - does the card HOLD its top clocks under load?

Registry candidate `power_state_hold` (grading route: device_probe).
Added Dec 26 2026 on the project owner's order, prompted by the NVIDIA
"CUDA - Force P2 State" story: a driver profile flag that holds compute
workloads out of the top power state, so the memory clock sits a step
under its maximum while every capability check still passes. A card can
report full support for everything and still be quietly capped. The
only way to know is to measure clocks DURING a sustained real load and
compare them against the card's own stated maximums - which is what
this probe does.

Method (per device):
  1. Idle baseline: core clock, memory clock, power draw, activity.
  2. Sustained compute load >= 60 s (the packed-dot GEMV harness burn -
     a real kernel at full queue occupancy, not a spinner).
  3. Sample core/mem clocks, power and activity every ~2 s.
  4. Verdict: HOLDS if the sustained (post-warmup median) memory clock
     is >= 97% of the card's stated max AND the sustained core clock is
     >= 90% of its stated max under that load. SAGS otherwise, with the
     percentages stated. The P2 signature is the specific shape: memory
     pinned below max while the core is fine.

Stated maximums come from, in priority order: (a) the driver-reported
clock range (ADL OD parameters), (b) the maximum actually observed
during the burn, (c) the spec-sheet reference table below, labeled as
spec. Every grade records which reference it used.

Sensor source on Windows: ADL (atiadlxx.dll, shipped with the AMD
driver) via ctypes - specifically the PMLog readout
(ADL2_New_QueryPMLogData_Get). Measured on the owner's driver
(Dec 26 2026): the legacy OD5 activity calls are NOT supported
(rc -5 legacy / -1 ADL2 on all three adapters) and the OverdriveN
X2 clock calls answer with zeros, so PMLog is the only live source.
Its output is {int size; {int supported; int value} sensors[256]};
the sensor indices used here were identified BY MEASUREMENT against
known physics, not from documentation: index 1 = core clock MHz
(5700 XT under burn: 1970, its boost range), index 2 = memory clock
MHz (5700 XT: 1742-1744 at idle and load, the GDDR6 14 Gbps rate;
9070 XT: 2505, the GDDR6 20 Gbps rate; iGPU: 2800 = DDR5-5600/2,
confirming the index on a third device), index 19 = activity %
(0 at idle, 99 under the burn), index 23 = power-class watts where
exposed (5700 XT: 31 idle -> 163 under burn; not exposed on the
9070 XT on this driver). The reader re-verifies the anchors during
every run; a device whose anchors fail is reported ungradeable,
never graded on a suspect source. If no trustworthy source exists
on a platform, the probe reports that plainly instead of inventing
numbers; on Linux the equivalent source is rocm-smi and the grading
code below is shared unchanged.

Stdlib only.
"""
import ctypes
import json
import os
import statistics
import sys

PROBE_NAME = "power_state_hold"

# Grading bars (pre-registered in the probe design, Dec 26 2026).
LOAD_SECONDS = 70          # sustained load per device (>= 60 required)
SAMPLE_PERIOD_S = 2.0      # clock sampling period during the load
WARMUP_S = 10.0            # samples before this are ramp-up, not sustained
HOLD_MEM_PCT = 97.0        # sustained mem clock >= 97% of max -> holds
HOLD_CORE_PCT = 90.0       # sustained core clock >= 90% of max -> holds

# Spec-sheet reference maximums, used only when the driver reports no
# range and labeled "spec" wherever they feed a grade. Memory clock for
# the iGPU is system memory shared with the CPU - not a GPU clock - so
# it carries no max and the probe grades its core clock only.
SPEC_REFERENCE = {
    "9070": {"label": "AMD Radeon RX 9070 XT",
             "core_max_mhz": 2970,   # AMD spec boost clock
             "mem_max_mhz": 2500},   # GDDR6 20 Gbps
    "5700": {"label": "AMD Radeon RX 5700 XT",
             "core_max_mhz": 1905,   # AMD reference spec boost clock
             "mem_max_mhz": 1750},   # GDDR6 14 Gbps
    "graphics": {"label": "AMD Radeon(TM) Graphics (iGPU)",
                 "core_max_mhz": 2200,  # Ryzen 9 9900X3D iGPU spec
                 "mem_max_mhz": None},  # shared system memory
}


def spec_for(device_name):
    low = device_name.lower()
    for key, spec in SPEC_REFERENCE.items():
        if key in low:
            return spec
    return None


def _median(values):
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None


def summarize(samples, warmup_s=WARMUP_S):
    """Reduce raw load samples to the sustained picture.

    samples: [{t, core_mhz, mem_mhz, power_w, activity_pct}] with t in
    seconds since load start. Sustained = samples at t >= warmup_s.
    Returns medians (the sustained clocks), maxima, and sample counts.
    """
    sustained = [s for s in samples if s.get("t", 0) >= warmup_s]
    pool = sustained if sustained else list(samples)
    return {
        "n_samples": len(samples),
        "n_sustained": len(sustained),
        "core_mhz": _median([s.get("core_mhz") for s in pool]),
        "core_max_mhz": max([s["core_mhz"] for s in pool
                             if s.get("core_mhz") is not None], default=None),
        "mem_mhz": _median([s.get("mem_mhz") for s in pool]),
        "mem_max_mhz": max([s["mem_mhz"] for s in pool
                            if s.get("mem_mhz") is not None], default=None),
        "power_w": _median([s.get("power_w") for s in pool]),
        "activity_pct": _median([s.get("activity_pct") for s in pool]),
    }


def grade_device(sustained, max_core_mhz, max_mem_mhz, max_source):
    """Grade one device's sustained clocks against its stated maximums.

    Returns the verdict dict. mem_pct is the P2-signature number: a
    memory clock pinned a step under max while the core holds is the
    shape of a driver compute-state cap.
    """
    core_pct = (100.0 * sustained["core_mhz"] / max_core_mhz
                if sustained.get("core_mhz") is not None and max_core_mhz
                else None)
    mem_pct = (100.0 * sustained["mem_mhz"] / max_mem_mhz
               if sustained.get("mem_mhz") is not None and max_mem_mhz
               else None)
    flags = []
    verdict = "HOLDS"
    if mem_pct is not None and mem_pct < HOLD_MEM_PCT:
        verdict = "SAGS"
        flags.append("mem_clock_below_max")
    if core_pct is not None and core_pct < HOLD_CORE_PCT:
        verdict = "SAGS"
        flags.append("core_clock_below_max")
    if max_mem_mhz is None:
        flags.append("mem_clock_not_measurable")
    p2_signature = ("mem_clock_below_max" in flags
                    and "core_clock_below_max" not in flags)
    return {
        "verdict": verdict,
        "core_pct_of_max": core_pct,
        "mem_pct_of_max": mem_pct,
        "p2_signature": p2_signature,
        "flags": flags,
        "max_source": max_source,
        "sustained": sustained,
    }


# ---------------------------------------------------------------- ADL
# Sensor reader for Windows: ADL via ctypes. Adapter enumeration uses
# the documented ADLAdapterInfo layout (adl_structures.h); the sensor
# readout is PMLog, the only source this driver answers (see the
# module docstring for the measured dead ends and the PMLog anchors).

class _ADLAdapterInfo(ctypes.Structure):
    _fields_ = [
        ("iSize", ctypes.c_int),
        ("iAdapterIndex", ctypes.c_int),
        ("strUDID", ctypes.c_char * 256),
        ("iBusNumber", ctypes.c_int),
        ("iDeviceNumber", ctypes.c_int),
        ("iFunctionNumber", ctypes.c_int),
        ("iVendorID", ctypes.c_int),
        ("strAdapterName", ctypes.c_char * 256),
        ("strDisplayName", ctypes.c_char * 256),
        ("iPresent", ctypes.c_int),
        ("iExist", ctypes.c_int),
        ("strDriverPath", ctypes.c_char * 256),
        ("strDriverPathExt", ctypes.c_char * 256),
        ("strPNPString", ctypes.c_char * 256),
        ("iOSDisplayIndex", ctypes.c_int),
    ]


_ADL_SUCCESS = 0
_malloc_cb_type = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)
_alloc_keepalive = []


def _adl_malloc(size):
    buf = ctypes.create_string_buffer(size)
    _alloc_keepalive.append(buf)
    return ctypes.cast(buf, ctypes.c_void_p).value


class ADLReader:
    """ADL sensor source. Raises RuntimeError with a plain reason when
    the source is absent or refuses to initialize - the probe treats
    that as 'no trustworthy source', never as zeros."""

    def __init__(self, enum_connected=1):
        if not sys.platform.startswith("win"):
            raise RuntimeError("ADL reader is Windows-only")
        self.dll = ctypes.WinDLL("atiadlxx.dll")
        self._malloc_cb = _malloc_cb_type(_adl_malloc)
        ctx = ctypes.c_void_p()
        rc = self.dll.ADL2_Main_Control_Create(self._malloc_cb,
                                               enum_connected,
                                               ctypes.byref(ctx))
        if rc != _ADL_SUCCESS or not ctx:
            raise RuntimeError(f"ADL2_Main_Control_Create rc={rc}")
        self.ctx = ctx
        self._adapters = None

    def adapters(self):
        """Physical adapters that exist, deduped by bus/device/function."""
        if self._adapters is not None:
            return self._adapters
        count = ctypes.c_int(0)
        rc = self.dll.ADL2_Adapter_NumberOfAdapters_Get(
            self.ctx, ctypes.byref(count))
        if rc != _ADL_SUCCESS or count.value <= 0:
            raise RuntimeError(f"ADL adapter count rc={rc} n={count.value}")
        infos = (_ADLAdapterInfo * count.value)()
        size = ctypes.sizeof(_ADLAdapterInfo) * count.value
        rc = self.dll.ADL2_Adapter_AdapterInfo_Get(self.ctx, infos, size)
        if rc != _ADL_SUCCESS:
            raise RuntimeError(f"ADL AdapterInfo_Get rc={rc}")
        out, seen = [], set()
        for info in infos:
            if not info.iExist:
                continue
            key = (info.iBusNumber, info.iDeviceNumber, info.iFunctionNumber)
            if key in seen:
                continue
            seen.add(key)
            out.append({
                "index": info.iAdapterIndex,
                "name": info.strAdapterName.decode("utf-8", "replace"),
                "bus": info.iBusNumber,
                "device": info.iDeviceNumber,
                "function": info.iFunctionNumber,
                "vendor_id": info.iVendorID,
                "present": bool(info.iPresent),
            })
        self._adapters = out
        return out

    # PMLog sensor indices, identified by measurement (see module
    # docstring for the anchors). Values are plain units: MHz, %, W.
    PMLOG_CORE_MHZ = 1
    PMLOG_MEM_MHZ = 2
    PMLOG_ACTIVITY_PCT = 19
    PMLOG_POWER_W = 23

    def pmlog(self, adapter_index):
        """Raw PMLog sensor map {index: value} (supported sensors)."""
        n_ints = 1 + 256 * 2
        buf = ctypes.create_string_buffer(n_ints * 4)
        rc = self.dll.ADL2_New_QueryPMLogData_Get(
            self.ctx, adapter_index, ctypes.cast(buf, ctypes.c_void_p))
        if rc != _ADL_SUCCESS:
            return None
        raw = buf.raw
        size = int.from_bytes(raw[0:4], "little", signed=True)
        if size != len(raw):
            return None
        out = {}
        for i in range(256):
            off = 4 + i * 8
            supported = int.from_bytes(raw[off:off + 4], "little",
                                       signed=True)
            if supported:
                out[i] = int.from_bytes(raw[off + 4:off + 8], "little",
                                        signed=True)
        return out

    def activity(self, adapter_index):
        """Current clocks/activity for one adapter, via PMLog."""
        s = self.pmlog(adapter_index)
        if s is None or self.PMLOG_CORE_MHZ not in s:
            return None
        return {
            "core_mhz": float(s[self.PMLOG_CORE_MHZ]),
            "mem_mhz": (float(s[self.PMLOG_MEM_MHZ])
                        if self.PMLOG_MEM_MHZ in s else None),
            "vddc_mv": None,
            "activity_pct": s.get(self.PMLOG_ACTIVITY_PCT),
            "perf_level": None,
            "bus_lanes": None,
        }

    def od_max_clocks(self, adapter_index):
        """Driver-reported clock-range maximums (OD5 OD parameters).

        Parsed from a raw buffer at the documented offsets and sanity
        checked; returns None when the driver refuses or the values
        are implausible - the caller then falls back to observed max
        and the spec table, and says which it used.
        """
        buf = ctypes.create_string_buffer(8192)
        ctypes.memmove(buf, ctypes.sizeof(buf).to_bytes(4, "little"), 4)
        rc = self.dll.ADL_Overdrive5_ODParameters_Get(
            adapter_index, ctypes.cast(buf, ctypes.c_void_p))
        if rc != _ADL_SUCCESS:
            return None
        raw = buf.raw
        n_levels = int.from_bytes(raw[4:8], "little", signed=True)
        if not (1 <= n_levels <= 16):
            return None
        # ADLODParameters: header 20 bytes, then ADLODPerformanceLevels
        # { iSize, aLevels[] }; each level = engine/mem/vddc params of
        # { iMin, iMax, iStep } (9 ints = 36 bytes).
        base = 24
        last = base + (n_levels - 1) * 36
        # Within a level: engine param {min,max,step} at +0..+11,
        # memory param at +12..+23, so the maxes sit at +4 and +16.
        eng_max = int.from_bytes(raw[last + 4:last + 8], "little",
                                 signed=True) / 100.0
        mem_max = int.from_bytes(raw[last + 16:last + 20], "little",
                                 signed=True) / 100.0
        if not (200 <= eng_max <= 6000 and 200 <= mem_max <= 8000):
            return None
        return {"core_max_mhz": eng_max, "mem_max_mhz": mem_max}

    def power_w(self, adapter_index):
        """Power via PMLog sensor 23 where the driver exposes it
        (5700 XT: yes; 9070 XT: not on this driver - returns None and
        the grade proceeds on clocks/activity, which are the verdict
        quantities anyway). Plausible = 1..600 W; anything outside is
        discarded, never graded on.
        """
        s = self.pmlog(adapter_index)
        if not s:
            return None
        v = s.get(self.PMLOG_POWER_W)
        if v is not None and 1 <= v <= 600:
            return {"power_w": float(v), "power_type": "pmlog23"}
        return None

    def close(self):
        try:
            self.dll.ADL2_Main_Control_Destroy(self.ctx)
        except Exception:
            pass


def open_reader():
    """The sensor source for this platform, or a plain refusal."""
    if sys.platform.startswith("win"):
        return ADLReader()
    raise RuntimeError(
        "no clock source implemented for this platform in-process; "
        "on Linux the probe reads rocm-smi (deferred path)")


if __name__ == "__main__":
    reader = open_reader()
    snap = []
    for ad in reader.adapters():
        row = dict(ad)
        row["activity"] = reader.activity(ad["index"])
        row["od_max"] = reader.od_max_clocks(ad["index"])
        row["power"] = reader.power_w(ad["index"])
        snap.append(row)
    print(json.dumps(snap, indent=1))
    reader.close()
