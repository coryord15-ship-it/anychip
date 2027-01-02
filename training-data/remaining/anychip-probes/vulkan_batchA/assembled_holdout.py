# AnyChip T9 holdout fence - assembled job body
"""fmtquant.py - host-side format machinery for AnyChip Vulkan batch A.

The quantizer below is a verbatim-semantics copy of the repo's
format_simulator.quantize_one (same rounding, same top-field/overflow
rules), so the GPU probe grades exactly the formats the simulator graded.
On top of it: a bit-pattern codebook per format (pattern -> decoded value)
and an encoder (value -> pattern) proven locally to satisfy
decode(encode(quantize_one(x))) == quantize_one(x) on the full sim set.

fp4_e1m2 wart, documented: with bias 0 and a reserved top field, the
scalar quantizer's subnormal path can round up to 2.0 (the q=4 carry),
a value whose bit pattern (E=1,M=0) the reserved semantics would call
+inf. The packed decoder therefore treats e1m2's top field numerically
(E=1 decodes as (1+M/4)*2^1), which reproduces every value the scalar
quantizer emits; values the scalar quantizer sends to inf (overflow)
are counted and excluded from dot vectors, exactly as the simulator
excludes them from its error statistics.
"""
import math

# Candidate dicts, built exactly as format_simulator.candidate_from_registry
# builds them (registry anatomy + _REGISTRY_SEMANTICS overrides).
FORMATS = {
    "fp4_e2m1": {"name": "fp4_e2m1", "exponent": 2, "mantissa": 1, "sign": 1,
                 "overflow": "clamp", "top_field": "full"},
    "fp4_e1m2": {"name": "fp4_e1m2", "exponent": 1, "mantissa": 2, "sign": 1},
    "fp8_e4m3": {"name": "fp8_e4m3", "exponent": 4, "mantissa": 3, "sign": 1,
                 "overflow": "clamp", "top_field": "fn"},
    "fp8_e5m2": {"name": "fp8_e5m2", "exponent": 5, "mantissa": 2, "sign": 1},
    "fp8_e3m4": {"name": "fp8_e3m4", "exponent": 3, "mantissa": 4, "sign": 1},
}
FORMAT_ORDER = ["fp4_e2m1", "fp4_e1m2", "fp8_e4m3", "fp8_e5m2", "fp8_e3m4"]
FMT_CODE = {name: i for i, name in enumerate(FORMAT_ORDER)}  # shader ids 0..4


def _round_ties_even(scaled):
    floor = math.floor(scaled)
    frac = scaled - floor
    if frac > 0.5 or (frac == 0.5 and floor % 2 == 1):
        floor += 1
    return int(floor)


def _params(cand):
    exp = cand["exponent"]
    return {
        "name": cand["name"], "exponent": exp, "mantissa": cand["mantissa"],
        "sign": cand.get("sign", 1), "bias": cand.get("bias", 2 ** (exp - 1) - 1),
        "subnormals": cand.get("subnormals", True),
        "overflow": cand.get("overflow", "inf"),
        "top_field": cand.get("top_field", "reserved"),
    }


def _max_unbiased(p):
    top = 2 ** p["exponent"] - (2 if p["top_field"] == "reserved" else 1)
    return top - p["bias"]


def max_finite(cand):
    p = _params(cand)
    max_unbiased = _max_unbiased(p)
    if p["top_field"] == "fn":
        return (1.0 + (2 ** p["mantissa"] - 2) / 2.0 ** p["mantissa"]) * 2.0 ** max_unbiased
    return (2.0 - 2.0 ** (-p["mantissa"])) * 2.0 ** max_unbiased


def quantize_one(value, cand):
    """Verbatim-semantics copy of format_simulator.quantize_one."""
    p = _params(cand)
    x = float(value)
    if math.isnan(x):
        return float("nan")
    if p["sign"] == 0 and x < 0:
        raise ValueError("unsigned candidate cannot hold negatives")
    if math.isinf(x):
        return x
    if x == 0.0:
        return 0.0
    sign = -1.0 if x < 0 else 1.0
    ax = abs(x)
    bias, mant = p["bias"], p["mantissa"]
    max_unbiased = _max_unbiased(p)
    min_norm_unbiased = 1 - bias
    mf, me = math.frexp(ax)
    unbiased = me - 1

    def overflow_result():
        if p["overflow"] == "clamp":
            return sign * max_finite(cand)
        return sign * float("inf")

    if unbiased > max_unbiased:
        return overflow_result()
    if unbiased >= min_norm_unbiased:
        frac = mf * 2.0 - 1.0
        q = _round_ties_even(frac * 2.0 ** mant)
        if q >= 2 ** mant:
            q = 0
            unbiased += 1
            if unbiased > max_unbiased:
                return overflow_result()
        if p["top_field"] == "fn" and unbiased == max_unbiased and q >= 2 ** mant - 1:
            return sign * max_finite(cand)
        return sign * (1.0 + q / 2.0 ** mant) * 2.0 ** unbiased
    if not p["subnormals"]:
        if ax < 2.0 ** min_norm_unbiased - 2.0 ** (min_norm_unbiased - mant - 1):
            return 0.0
        return sign * 2.0 ** min_norm_unbiased
    step = 2.0 ** (min_norm_unbiased - mant)
    q = _round_ties_even(ax / step)
    if q == 0:
        return 0.0
    return sign * q * step


def decode_pattern(cand, code):
    """Decode one bit pattern (sign in the top bit of the format width)."""
    p = _params(cand)
    e, m = p["exponent"], p["mantissa"]
    total = 1 + e + m
    sign = -1.0 if (code >> (total - 1)) & 1 else 1.0
    efield = (code >> m) & (2 ** e - 1)
    mfield = code & (2 ** m - 1)
    top = 2 ** e - 1
    if p["top_field"] == "reserved" and efield == top:
        return sign * float("inf") if mfield == 0 else float("nan")
    if p["top_field"] == "fn" and efield == top and mfield == 2 ** m - 1:
        return float("nan")
    if efield == 0:
        return sign * (mfield / 2.0 ** m) * 2.0 ** (1 - p["bias"])
    return sign * (1.0 + mfield / 2.0 ** m) * 2.0 ** (efield - p["bias"])


def _decode_pattern_packed(cand, code):
    """Decoder used for encoding: identical to decode_pattern except
    fp4_e1m2's top field decodes numerically (see module docstring)."""
    if cand["name"] == "fp4_e1m2":
        p = _params(cand)
        m = p["mantissa"]
        sign = -1.0 if (code >> (1 + p["exponent"] + m - 1)) & 1 else 1.0
        efield = (code >> m) & (2 ** p["exponent"] - 1)
        mfield = code & (2 ** m - 1)
        if efield == 0:
            return sign * (mfield / 2.0 ** m) * 2.0 ** (1 - p["bias"])
        return sign * (1.0 + mfield / 2.0 ** m) * 2.0 ** (efield - p["bias"])
    return decode_pattern(cand, code)


def build_encoder(cand):
    """Return (encode_fn, table) where table maps pattern -> value as the
    packed decoder sees it. encode_fn maps a quantized float to a pattern."""
    total = 1 + cand["exponent"] + cand["mantissa"]
    table = {code: _decode_pattern_packed(cand, code) for code in range(2 ** total)}
    by_value = {}
    for code, val in table.items():
        if math.isnan(val):
            continue
        key = (val, math.copysign(1.0, val))
        by_value.setdefault(key, code)
    # +0.0 and -0.0 compare equal; keep both sign keys (setdefault above
    # already keyed on the sign of the decoded value).

    def encode(qval):
        key = (qval, math.copysign(1.0, qval))
        if key in by_value:
            return by_value[key]
        # -0.0 from quantize_one is returned as +0.0 (it returns literal
        # 0.0), so a bare 0.0 key must exist:
        if qval == 0.0 and (0.0, 1.0) in by_value:
            return by_value[(0.0, 1.0)]
        raise KeyError(f"no pattern decodes to {qval!r} for {cand['name']}")

    return encode, table


def quantize_array_np(values, cand):
    """Vectorized numpy twin of quantize_one (same structure as the repo's
    _quantize_array). Validated locally to agree exactly with quantize_one
    on the sim set plus boundary stress values."""
    import numpy as np
    p = _params(cand)
    x = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(x)
    out[np.isnan(x)] = np.nan
    finite = np.isfinite(x)
    out[np.isinf(x)] = x[np.isinf(x)]
    work = finite & (x != 0.0)
    if not np.any(work):
        return out
    sign = np.where(x < 0, -1.0, 1.0)
    ax = np.abs(x)
    bias, mant = p["bias"], p["mantissa"]
    max_unb = _max_unbiased(p)
    min_norm_unb = 1 - bias
    mf, me = np.frexp(np.where(work, ax, 1.0))
    unb = me - 1
    maxfin = max_finite(cand)
    res = np.zeros_like(x)

    def overflow_vals(mask):
        return sign[mask] * (maxfin if p["overflow"] == "clamp" else np.inf)

    over = work & (unb > max_unb)
    res[over] = overflow_vals(over)
    normal = work & ~over & (unb >= min_norm_unb)
    if np.any(normal):
        frac = mf[normal] * 2.0 - 1.0
        q = np.round(frac * 2.0 ** mant)  # np.round is ties-to-even
        u = unb[normal].astype(np.float64)
        carry = q >= 2.0 ** mant
        q = np.where(carry, 0.0, q)
        u = np.where(carry, u + 1.0, u)
        mag = (1.0 + q / 2.0 ** mant) * 2.0 ** u
        vals = sign[normal] * mag
        vals = np.where(u > max_unb, overflow_vals(normal), vals)
        if p["top_field"] == "fn":
            vals = np.where((u == max_unb) & (q >= 2 ** mant - 1),
                            sign[normal] * maxfin, vals)
        res[normal] = vals
    below = work & ~over & (unb < min_norm_unb)
    if np.any(below):
        if not p["subnormals"]:
            thresh = 2.0 ** min_norm_unb - 2.0 ** (min_norm_unb - mant - 1)
            res[below] = np.where(ax[below] < thresh, 0.0,
                                  sign[below] * 2.0 ** min_norm_unb)
        else:
            step = 2.0 ** (min_norm_unb - mant)
            q = np.round(ax[below] / step)
            res[below] = sign[below] * q * step
    out[work] = res[work]
    return out


def format_metrics(orig, quant):
    """The simulator's headline metrics over finite-covered values."""
    import numpy as np
    o = np.asarray(orig, dtype=np.float64)
    q = np.asarray(quant, dtype=np.float64)
    covered = np.isfinite(o) & np.isfinite(q)
    overflowed = int(np.sum(np.isfinite(o) & np.isinf(q)))
    oc, qc = o[covered], q[covered]
    if oc.size == 0:
        return {"rel_rms_error": None, "rms_error": None, "snr_db": None,
                "exact_fraction": None, "overflow_count": overflowed,
                "covered": 0}
    err = np.abs(qc - oc)
    rms = float(np.sqrt(np.mean(err * err)))
    anchor = float(np.sqrt(np.mean(oc * oc)))
    return {
        "rel_rms_error": (rms / anchor) if anchor else None,
        "rms_error": rms,
        "snr_db": (20.0 * math.log10(anchor / rms)) if rms else None,
        "exact_fraction": float(np.mean(err == 0.0)),
        "overflow_count": overflowed,
        "covered": int(oc.size),
    }


def sim_value_sets():
    """The exact value sets of sim_new_types.py (same seed, same order),
    split into the three graded subsets."""
    import random
    rng = random.Random(20261226)
    house = [math.pi, 1.1, -0.3, 100.0, 0.007, 2.0]
    small = [rng.gauss(0.0, 0.05) for _ in range(4000)]
    unit = [rng.gauss(0.0, 1.0) for _ in range(4000)]
    wide = [rng.uniform(-300.0, 300.0) for _ in range(500)]
    return {"house+unit": house + unit, "weight_small": small, "wide": wide}


def dot_anchor(a_vals, b_vals):
    return math.fsum(x * y for x, y in zip(a_vals, b_vals))

"""vkhost.py - minimal ctypes Vulkan compute host (no SDK, no deps).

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
    def __init__(self, device_match=None):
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
        dci = _DeviceCI(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, None, 0, 1,
                        ctypes.cast(ctypes.byref(qci), ctypes.c_void_p),
                        0, None, 0, None, None)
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
# ==== AnyChip paper test T9 (Vulkan-lane form): holdout shape fence.
# Batch A's format/throughput verdict came from ONE shape
# (1024x4096). This fence re-runs the same gemv probe at shapes the
# original campaign never measured - (512,8192), (2048,2048),
# (256,16384), (4096,1024) - plus the original shape as control, and
# checks whether the pick (fp32 first on this path; e4m3 the best
# packed) holds everywhere or is a point. The ROCm kernel-pick form
# of T9 belongs to the Linux lane; this is the same question asked of
# the lane that is live today.
import base64
import json
import math
import os
import struct

import numpy as np

SHAPES = [(1024, 4096), (512, 8192), (2048, 2048), (256, 16384),
          (4096, 1024)]
FORMATS_RUN = ["fp32", "fp8_e4m3", "fp8_e5m2", "fp8_e3m4", "fp4_e2m1"]
TARGET_ELEMS = 33_554_432
RESULTS = {"job": "anychip-t-holdout-fence", "device": {}, "shapes": [],
           "errors": []}
ENCODERS = {name: build_encoder(FORMATS[name]) for name in FORMAT_ORDER}


def pack_codes(codes, bits):
    codes = np.asarray(codes, dtype=np.uint32)
    if bits == 4:
        pad = (-len(codes)) % 8
        if pad:
            codes = np.concatenate([codes, np.zeros(pad, np.uint32)])
        w = codes.reshape(-1, 8)
        word = np.zeros(len(w), np.uint32)
        for j in range(8):
            word |= w[:, j] << (4 * j)
        return word.tobytes()
    pad = (-len(codes)) % 4
    if pad:
        codes = np.concatenate([codes, np.zeros(pad, np.uint32)])
    w = codes.reshape(-1, 4)
    word = np.zeros(len(w), np.uint32)
    for j in range(4):
        word |= w[:, j] << (8 * j)
    return word.tobytes()


def codes_np(qvals_np, cand):
    encode, _ = ENCODERS[cand["name"]]
    uniq, inv = np.unique(qvals_np, return_inverse=True)
    lut = np.array([encode(float(u)) for u in uniq], dtype=np.uint32)
    return lut[inv]


class Gpu:
    def __init__(self, gemv_spv):
        self.cx = Compute("9070")
        self.pipe, _ = self.cx.make_pipeline(gemv_spv, 16)

    def gemv(self, fmt_code, packed_a, packed_b, rows, k, reps, groups=256):
        cx = self.cx
        ba = cx.make_buffer(max(len(packed_a), 4))
        ba.write(packed_a)
        bb = cx.make_buffer(max(len(packed_b), 4))
        bb.write(packed_b)
        bo = cx.make_buffer(groups * 4)
        cx.bind(self.pipe, [ba, bb, bo])
        cx.run(self.pipe, struct.pack("<IIII", fmt_code, rows, k, 1), groups)
        secs = cx.run(self.pipe, struct.pack("<IIII", fmt_code, rows, k,
                                             reps), groups)
        raw = bo.read(groups * 4)
        sink = math.fsum(struct.unpack(f"<{groups}f", raw))
        return secs, sink


def main():
    print("ANYCHIP T9 - HOLDOUT SHAPE FENCE (VULKAN LANE, 9070 XT)",
          flush=True)
    gpu = Gpu(base64.b64decode(GEMV_SPV_B64))
    cx = gpu.cx
    for idx, name, dtype in cx.devices:
        print(f"DEVICE {idx}: {name} (type {dtype})", flush=True)
    print(f"SELECTED index={cx.device_index} name={cx.device_name}",
          flush=True)
    RESULTS["device"] = {"index": cx.device_index, "name": cx.device_name}
    rng = np.random.default_rng(20261226)
    step = 0
    total = len(SHAPES) * len(FORMATS_RUN)
    for rows, k in SHAPES:
        reps = max(1, TARGET_ELEMS // (rows * k))
        a_vals = rng.standard_normal(rows * k) * 0.05
        b_vals = rng.standard_normal(k) * 0.3
        shape_rec = {"rows": rows, "k": k, "reps": reps, "formats": []}
        for name in FORMATS_RUN:
            try:
                if name == "fp32":
                    pa = a_vals.astype(np.float32).tobytes()
                    pb = b_vals.astype(np.float32).tobytes()
                    code = 5
                else:
                    cand = FORMATS[name]
                    qa = quantize_array_np(a_vals, cand)
                    qb = quantize_array_np(b_vals, cand)
                    pa = pack_codes(codes_np(qa, cand),
                                    4 if name.startswith("fp4") else 8)
                    pb = pack_codes(codes_np(qb, cand),
                                    4 if name.startswith("fp4") else 8)
                    code = FMT_CODE[name]
                secs, sink = gpu.gemv(code, pa, pb, rows, k, reps)
                rec = {"format": name, "seconds": secs,
                       "gelem_per_s": rows * k * reps / secs / 1e9,
                       "sink": sink}
            except Exception as exc:
                rec = {"format": name,
                       "error": f"{type(exc).__name__}: {exc}"}
                RESULTS["errors"].append(f"{rows}x{k} {name}: {rec['error']}")
            shape_rec["formats"].append(rec)
            print("RESULT " + json.dumps({"kind": "shape_format",
                                          "rows": rows, "k": k, **rec}),
                  flush=True)
            step += 1
            print(f"PROGRESS label=holdout done={step} total={total} "
                  f"value={rows}x{k}-{name}", flush=True)
        RESULTS["shapes"].append(shape_rec)
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-holdout.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-T-HOLDOUT-FENCE DONE (status=done) ===", flush=True)


main()
