# AnyChip power_state_hold - assembled hold-probe job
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

"""vkhost2.py - vkhost + optional shader-integer-dot-product device
feature (needed to create pipelines using OpSDotKHR). Copy of vkhost.py
with Compute(int_dot=True) chaining
VkPhysicalDeviceShaderIntegerDotProductFeatures into device creation.

Loads the system Vulkan loader (vulkan-1.dll / libvulkan.so.1), creates a
compute-only device on a name-matched physical device, and runs compute
pipelines over host-visible coherent storage buffers. Written for the
AnyChip packed-format probes; generic enough to reuse.
"""
import ctypes
import sys
import time

VK_SUCCESS = 0
VK_STRUCTURE_TYPE_APPLICATION_INFO = 0
VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1
VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2
VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3
VK_STRUCTURE_TYPE_SUBMIT_INFO = 4
VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5
VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8
VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12
VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 37
VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 38
VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16
VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18
VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29
VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30
VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32
VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33
VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35
VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 40
VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34
VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x20
VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x2
VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x4
VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7
VK_SHADER_STAGE_COMPUTE_BIT = 0x20
VK_PIPELINE_BIND_POINT_COMPUTE = 1
VK_QUEUE_COMPUTE_BIT = 0x2
VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0
VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x800


class VkError(Exception):
    pass


def _chk(rc, what):
    if rc != VK_SUCCESS:
        raise VkError(f"{what} failed (VkResult {rc})")


class _AppInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("pApplicationName", ctypes.c_char_p),
                ("applicationVersion", ctypes.c_uint32),
                ("pEngineName", ctypes.c_char_p),
                ("engineVersion", ctypes.c_uint32),
                ("apiVersion", ctypes.c_uint32)]


class _InstanceCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32), ("pApplicationInfo", ctypes.c_void_p),
                ("enabledLayerCount", ctypes.c_uint32),
                ("ppEnabledLayerNames", ctypes.c_void_p),
                ("enabledExtensionCount", ctypes.c_uint32),
                ("ppEnabledExtensionNames", ctypes.c_void_p)]


class _QueueCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32), ("queueFamilyIndex", ctypes.c_uint32),
                ("queueCount", ctypes.c_uint32),
                ("pQueuePriorities", ctypes.POINTER(ctypes.c_float))]


class _DeviceCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32), ("queueCreateInfoCount", ctypes.c_uint32),
                ("pQueueCreateInfos", ctypes.c_void_p),
                ("enabledLayerCount", ctypes.c_uint32),
                ("ppEnabledLayerNames", ctypes.c_void_p),
                ("enabledExtensionCount", ctypes.c_uint32),
                ("ppEnabledExtensionNames", ctypes.c_void_p),
                ("pEnabledFeatures", ctypes.c_void_p)]


class _BufferCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32), ("size", ctypes.c_uint64),
                ("usage", ctypes.c_uint32), ("sharingMode", ctypes.c_uint32),
                ("queueFamilyIndexCount", ctypes.c_uint32),
                ("pQueueFamilyIndices", ctypes.c_void_p)]


class _MemReq(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint64), ("alignment", ctypes.c_uint64),
                ("memoryTypeBits", ctypes.c_uint32)]


class _MemAlloc(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("allocationSize", ctypes.c_uint64),
                ("memoryTypeIndex", ctypes.c_uint32)]


class _Binding(ctypes.Structure):
    _fields_ = [("binding", ctypes.c_uint32), ("descriptorType", ctypes.c_uint32),
                ("descriptorCount", ctypes.c_uint32),
                ("stageFlags", ctypes.c_uint32),
                ("pImmutableSamplers", ctypes.c_void_p)]


class _SetLayoutCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32), ("bindingCount", ctypes.c_uint32),
                ("pBindings", ctypes.c_void_p)]


class _PushRange(ctypes.Structure):
    _fields_ = [("stageFlags", ctypes.c_uint32), ("offset", ctypes.c_uint32),
                ("size", ctypes.c_uint32)]


class _PipeLayoutCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32), ("setLayoutCount", ctypes.c_uint32),
                ("pSetLayouts", ctypes.c_void_p),
                ("pushConstantRangeCount", ctypes.c_uint32),
                ("pPushConstantRanges", ctypes.c_void_p)]


class _ShaderCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32), ("codeSize", ctypes.c_size_t),
                ("pCode", ctypes.c_void_p)]


class _StageCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32), ("stage", ctypes.c_uint32),
                ("module", ctypes.c_void_p), ("pName", ctypes.c_char_p),
                ("pSpecializationInfo", ctypes.c_void_p)]


class _ComputePipeCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32), ("stage", _StageCI),
                ("layout", ctypes.c_void_p), ("basePipelineHandle", ctypes.c_void_p),
                ("basePipelineIndex", ctypes.c_int32)]


class _PoolSize(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("descriptorCount", ctypes.c_uint32)]


class _PoolCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32), ("maxSets", ctypes.c_uint32),
                ("poolSizeCount", ctypes.c_uint32), ("pPoolSizes", ctypes.c_void_p)]


class _SetAlloc(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("descriptorPool", ctypes.c_void_p),
                ("descriptorSetCount", ctypes.c_uint32),
                ("pSetLayouts", ctypes.c_void_p)]


class _BufInfo(ctypes.Structure):
    _fields_ = [("buffer", ctypes.c_void_p), ("offset", ctypes.c_uint64),
                ("range", ctypes.c_uint64)]


class _WriteSet(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("dstSet", ctypes.c_void_p), ("dstBinding", ctypes.c_uint32),
                ("dstArrayElement", ctypes.c_uint32),
                ("descriptorCount", ctypes.c_uint32),
                ("descriptorType", ctypes.c_uint32),
                ("pImageInfo", ctypes.c_void_p), ("pBufferInfo", ctypes.c_void_p),
                ("pTexelBufferView", ctypes.c_void_p)]


class _PoolCmdCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32), ("queueFamilyIndex", ctypes.c_uint32)]


class _CmdAlloc(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("commandPool", ctypes.c_void_p), ("level", ctypes.c_uint32),
                ("commandBufferCount", ctypes.c_uint32)]


class _CmdBegin(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32), ("pInheritanceInfo", ctypes.c_void_p)]


class _Submit(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("waitSemaphoreCount", ctypes.c_uint32),
                ("pWaitSemaphores", ctypes.c_void_p),
                ("pWaitDstStageMask", ctypes.c_void_p),
                ("commandBufferCount", ctypes.c_uint32),
                ("pCommandBuffers", ctypes.c_void_p),
                ("signalSemaphoreCount", ctypes.c_uint32),
                ("pSignalSemaphores", ctypes.c_void_p)]


class _FenceCI(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int32), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32)]


class Buf:
    __slots__ = ("handle", "memory", "size", "ptr")

    def __init__(self, handle, memory, size, ptr):
        self.handle, self.memory, self.size, self.ptr = handle, memory, size, ptr

    def write(self, data: bytes):
        ctypes.memmove(self.ptr, data, len(data))

    def read(self, nbytes=None):
        return ctypes.string_at(self.ptr, self.size if nbytes is None else nbytes)


class Pipeline:
    __slots__ = ("handle", "layout", "dset", "push_size")

    def __init__(self, handle, layout, dset, push_size):
        self.handle, self.layout, self.dset, self.push_size = handle, layout, dset, push_size


class Compute:
    def __init__(self, device_match=None, int_dot=False):
        self._int_dot = int_dot
        if sys.platform.startswith("win"):
            self.vk = ctypes.WinDLL("vulkan-1.dll")
        else:
            self.vk = ctypes.CDLL("libvulkan.so.1")
        vk = self.vk
        # The 64-bit fence timeout must not be truncated to a C int.
        vk.vkWaitForFences.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                       ctypes.POINTER(ctypes.c_void_p),
                                       ctypes.c_uint32, ctypes.c_uint64]
        vk.vkWaitForFences.restype = ctypes.c_int
        app = _AppInfo(VK_STRUCTURE_TYPE_APPLICATION_INFO, None, b"anychip-probe",
                       0, b"anychip", 0, (1 << 22) | (2 << 12))
        ici = _InstanceCI(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, None, 0,
                          ctypes.cast(ctypes.byref(app), ctypes.c_void_p),
                          0, None, 0, None)
        inst = ctypes.c_void_p()
        _chk(vk.vkCreateInstance(ctypes.byref(ici), None, ctypes.byref(inst)),
             "vkCreateInstance")
        self.instance = inst

        count = ctypes.c_uint32(0)
        _chk(vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(count), None),
             "vkEnumeratePhysicalDevices(count)")
        devs = (ctypes.c_void_p * count.value)()
        _chk(vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(count),
                                            ctypes.cast(devs, ctypes.c_void_p)),
             "vkEnumeratePhysicalDevices(list)")
        self.devices = []
        chosen = None
        for i in range(count.value):
            name, dtype = self._device_name(devs[i])
            self.devices.append((i, name, dtype))
            if device_match and device_match.lower() in name.lower():
                chosen = devs[i]
                self.device_name = name
                self.device_index = i
        if chosen is None:
            if device_match:
                raise VkError(f"no Vulkan device matching {device_match!r}; "
                              f"found: {[d[1] for d in self.devices]}")
            discrete = [d for d in self.devices if d[2] == 2]
            pick = discrete[0] if discrete else self.devices[0]
            chosen = devs[pick[0]]
            self.device_name, self.device_index = pick[1], pick[0]
        self.phys = chosen

        qcount = ctypes.c_uint32(0)
        vk.vkGetPhysicalDeviceQueueFamilyProperties(chosen, ctypes.byref(qcount),
                                                    None)
        qprops = ctypes.create_string_buffer(24 * qcount.value)
        vk.vkGetPhysicalDeviceQueueFamilyProperties(chosen, ctypes.byref(qcount),
                                                    qprops)
        self.qfamily = None
        for i in range(qcount.value):
            flags = int.from_bytes(qprops[24 * i:24 * i + 4], "little")
            if flags & VK_QUEUE_COMPUTE_BIT:
                self.qfamily = i
                break
        if self.qfamily is None:
            raise VkError("no compute queue family")

        memprops = ctypes.create_string_buffer(1024)
        vk.vkGetPhysicalDeviceMemoryProperties(chosen, memprops)
        self.mem_type_count = int.from_bytes(memprops[0:4], "little")
        self.mem_types = []
        for i in range(self.mem_type_count):
            off = 4 + 8 * i
            self.mem_types.append(int.from_bytes(memprops[off:off + 4], "little"))

        prio = ctypes.c_float(1.0)
        qci = _QueueCI(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, None, 0,
                       self.qfamily, 1,
                       ctypes.cast(ctypes.byref(prio),
                                   ctypes.POINTER(ctypes.c_float)))
        dot_feat = None
        pnext = None
        if self._int_dot:
            # VkPhysicalDeviceShaderIntegerDotProductFeatures:
            # sType=1000280000, shaderIntegerDotProduct at offset 16.
            dot_feat = ctypes.create_string_buffer(64)
            ctypes.memmove(dot_feat, (1000280000).to_bytes(
                4, "little", signed=True), 4)
            ctypes.memmove(ctypes.addressof(dot_feat) + 16,
                           (1).to_bytes(4, "little"), 4)
            pnext = ctypes.addressof(dot_feat)
        dci = _DeviceCI(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, None, 0, 1,
                        ctypes.cast(ctypes.byref(qci), ctypes.c_void_p),
                        0, None, 0, None, pnext)
        dev = ctypes.c_void_p()
        _chk(vk.vkCreateDevice(chosen, ctypes.byref(dci), None, ctypes.byref(dev)),
             "vkCreateDevice")
        self.device = dev
        queue = ctypes.c_void_p()
        vk.vkGetDeviceQueue(dev, self.qfamily, 0, ctypes.byref(queue))
        self.queue = queue

        pool = ctypes.c_void_p()
        pci = _PoolCmdCI(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, None, 0,
                         self.qfamily)
        _chk(vk.vkCreateCommandPool(dev, ctypes.byref(pci), None, ctypes.byref(pool)),
             "vkCreateCommandPool")
        self.cmd_pool = pool
        fence = ctypes.c_void_p()
        fci = _FenceCI(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, None, 0)
        _chk(vk.vkCreateFence(dev, ctypes.byref(fci), None, ctypes.byref(fence)),
             "vkCreateFence")
        self.fence = fence

    def _device_name(self, phys):
        props = ctypes.create_string_buffer(1024)
        self.vk.vkGetPhysicalDeviceProperties(phys, props)
        dtype = int.from_bytes(props[16:20], "little")
        raw = props[20:20 + 256]
        name = raw.split(b"\x00")[0].decode("utf-8", "replace")
        return name, dtype

    def make_buffer(self, size):
        vk = self.vk
        bci = _BufferCI(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, None, 0, size,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0, 0, None)
        handle = ctypes.c_void_p()
        _chk(vk.vkCreateBuffer(self.device, ctypes.byref(bci), None,
                               ctypes.byref(handle)), "vkCreateBuffer")
        req = _MemReq()
        vk.vkGetBufferMemoryRequirements(self.device, handle, ctypes.byref(req))
        want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        # Prefer DEVICE_LOCAL host-visible memory (VRAM over the BAR):
        # plain host-visible types can land in system RAM (GTT), which
        # turns a GPU throughput probe into a PCIe probe.
        type_idx = None
        for require_local in (True, False):
            for i in range(self.mem_type_count):
                if not (req.memoryTypeBits >> i) & 1:
                    continue
                flags = self.mem_types[i]
                if (flags & want) != want:
                    continue
                if require_local and not flags & 0x1:  # DEVICE_LOCAL
                    continue
                type_idx = i
                break
            if type_idx is not None:
                break
        if type_idx is None:
            raise VkError("no host-visible coherent memory type for buffer")
        mem = ctypes.c_void_p()
        mai = _MemAlloc(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, None, req.size,
                        type_idx)
        _chk(vk.vkAllocateMemory(self.device, ctypes.byref(mai), None,
                                 ctypes.byref(mem)), "vkAllocateMemory")
        _chk(vk.vkBindBufferMemory(self.device, handle, mem, 0),
             "vkBindBufferMemory")
        ptr = ctypes.c_void_p()
        _chk(vk.vkMapMemory(self.device, mem, 0, size, 0, ctypes.byref(ptr)),
             "vkMapMemory")
        return Buf(handle, mem, size, ptr.value)

    def make_pipeline(self, spv: bytes, push_size: int, n_buffers=3):
        vk = self.vk
        bindings = (_Binding * n_buffers)()
        for i in range(n_buffers):
            bindings[i] = _Binding(i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                   VK_SHADER_STAGE_COMPUTE_BIT, None)
        slci = _SetLayoutCI(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                            None, 0, n_buffers,
                            ctypes.cast(bindings, ctypes.c_void_p))
        set_layout = ctypes.c_void_p()
        _chk(vk.vkCreateDescriptorSetLayout(self.device, ctypes.byref(slci), None,
                                            ctypes.byref(set_layout)),
             "vkCreateDescriptorSetLayout")
        rng = _PushRange(VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size)
        plci = _PipeLayoutCI(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, None, 0,
                             1, ctypes.cast(ctypes.byref(set_layout), ctypes.c_void_p),
                             1 if push_size else 0,
                             ctypes.cast(ctypes.byref(rng), ctypes.c_void_p) if push_size else None)
        layout = ctypes.c_void_p()
        _chk(vk.vkCreatePipelineLayout(self.device, ctypes.byref(plci), None,
                                       ctypes.byref(layout)), "vkCreatePipelineLayout")
        code = ctypes.create_string_buffer(spv, len(spv))
        sci = _ShaderCI(16, None, 0, len(spv),
                        ctypes.cast(code, ctypes.c_void_p))
        module = ctypes.c_void_p()
        _chk(vk.vkCreateShaderModule(self.device, ctypes.byref(sci), None,
                                     ctypes.byref(module)), "vkCreateShaderModule")
        stage = _StageCI(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, None,
                         0, VK_SHADER_STAGE_COMPUTE_BIT, module, b"main", None)
        cpci = _ComputePipeCI(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, None,
                              0, stage, layout, None, 0)
        pipe = ctypes.c_void_p()
        _chk(vk.vkCreateComputePipelines(self.device, None, 1, ctypes.byref(cpci),
                                         None, ctypes.byref(pipe)),
             "vkCreateComputePipelines")
        pool_size = _PoolSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n_buffers)
        poolci = _PoolCI(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, None, 0, 1,
                         1, ctypes.cast(ctypes.byref(pool_size), ctypes.c_void_p))
        pool = ctypes.c_void_p()
        _chk(vk.vkCreateDescriptorPool(self.device, ctypes.byref(poolci), None,
                                       ctypes.byref(pool)), "vkCreateDescriptorPool")
        sai = _SetAlloc(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, None, pool,
                        1, ctypes.cast(ctypes.byref(set_layout), ctypes.c_void_p))
        dset = ctypes.c_void_p()
        _chk(vk.vkAllocateDescriptorSets(self.device, ctypes.byref(sai),
                                         ctypes.byref(dset)), "vkAllocateDescriptorSets")
        return Pipeline(pipe, layout, dset, push_size), pool

    def bind(self, pipe: Pipeline, buffers):
        infos = (_BufInfo * len(buffers))()
        writes = (_WriteSet * len(buffers))()
        for i, b in enumerate(buffers):
            infos[i] = _BufInfo(b.handle, 0, b.size)
            writes[i] = _WriteSet(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, None,
                                  pipe.dset, i, 0, 1,
                                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, None,
                                  ctypes.cast(ctypes.byref(infos, i * ctypes.sizeof(_BufInfo)), ctypes.c_void_p),
                                  None)
        self.vk.vkUpdateDescriptorSets(self.device, len(buffers), writes, 0, None)

    def run(self, pipe: Pipeline, push: bytes, groups: int):
        vk = self.vk
        cai = _CmdAlloc(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, None,
                        self.cmd_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1)
        cmd = ctypes.c_void_p()
        _chk(vk.vkAllocateCommandBuffers(self.device, ctypes.byref(cai),
                                         ctypes.byref(cmd)), "vkAllocateCommandBuffers")
        cbi = _CmdBegin(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, None, 0, None)
        _chk(vk.vkBeginCommandBuffer(cmd, ctypes.byref(cbi)), "vkBeginCommandBuffer")
        vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.handle)
        vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout,
                                   0, 1, ctypes.byref(ctypes.c_void_p(pipe.dset.value)),
                                   0, None)
        if push:
            vk.vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                  len(push), push)
        vk.vkCmdDispatch(cmd, groups, 1, 1)
        _chk(vk.vkEndCommandBuffer(cmd), "vkEndCommandBuffer")
        _chk(vk.vkResetFences(self.device, 1, ctypes.byref(self.fence)),
             "vkResetFences")
        submit = _Submit(VK_STRUCTURE_TYPE_SUBMIT_INFO, None, 0, None, None, 1,
                         ctypes.cast(ctypes.byref(cmd), ctypes.c_void_p), 0, None)
        t0 = time.perf_counter()
        _chk(vk.vkQueueSubmit(self.queue, 1, ctypes.byref(submit), self.fence),
             "vkQueueSubmit")
        _chk(vk.vkWaitForFences(self.device, 1, ctypes.byref(self.fence), 1,
                                (1 << 64) - 1), "vkWaitForFences")
        elapsed = time.perf_counter() - t0
        vk.vkFreeCommandBuffers(self.device, self.cmd_pool, 1, ctypes.byref(cmd))
        return elapsed

    def wait_idle(self):
        self.vk.vkQueueWaitIdle(self.queue)

GEMV_SPV_B64 = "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"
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

    power_dead = {"n": 0}

    def read_sample(ad):
        a = reader.activity(ad["index"])
        if a is None:
            return None
        pw = None
        if power_dead["n"] < 3:
            got = reader.power_w(ad["index"])
            if got:
                pw = got["power_w"]
            else:
                power_dead["n"] += 1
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
