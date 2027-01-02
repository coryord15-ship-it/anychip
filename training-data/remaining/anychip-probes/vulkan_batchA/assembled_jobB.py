# AnyChip Vulkan batch B - assembled job body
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

"""gguf.py - minimal GGUF reader + K-quant dequantizer (numpy).

Just enough to extract one real weight tensor from a GGUF file:
parses the header/metadata/tensor directory, then dequantizes F32, F16,
Q4_K or Q6_K tensor data. Dequantizers are written twice (vectorized +
scalar reference) and the caller can cross-check them.
"""
import struct

import numpy as np

GGUF_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
              8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
              13: "Q5_K", 14: "Q6_K", 15: "Q8_K"}
_KV_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class _Reader:
    def __init__(self, fh):
        self.fh = fh

    def read(self, n):
        data = self.fh.read(n)
        if len(data) != n:
            raise ValueError("short read")
        return data

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8", "replace")

    def skip_value(self, vtype):
        if vtype == 8:  # STRING
            n = self.u64()
            self.fh.seek(n, 1)
        elif vtype == 9:  # ARRAY
            etype = self.u32()
            count = self.u64()
            if etype == 8:
                for _ in range(count):
                    self.string()
            else:
                self.fh.seek(_KV_SIZE[etype] * count, 1)
        else:
            self.fh.seek(_KV_SIZE[vtype], 1)

    def read_value(self, vtype):
        if vtype == 8:
            return self.string()
        if vtype == 4:
            return self.u32()
        if vtype == 6:
            return struct.unpack("<f", self.read(4))[0]
        self.skip_value(vtype)
        return None


def read_directory(path):
    """Return (metadata, tensors, data_start). tensors: list of dicts with
    name, dims, type_id, type, offset, count."""
    with open(path, "rb") as fh:
        r = _Reader(fh)
        magic = r.read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file: {path}")
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        meta = {}
        for _ in range(n_kv):
            key = r.string()
            vtype = r.u32()
            val = r.read_value(vtype)
            if val is not None:
                meta[key] = val
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.u32()
            dims = [r.u64() for _ in range(n_dims)]
            type_id = r.u32()
            offset = r.u64()
            count = 1
            for d in dims:
                count *= d
            tensors.append({"name": name, "dims": dims, "type_id": type_id,
                            "type": GGUF_TYPES.get(type_id, f"type{type_id}"),
                            "offset": offset, "count": count})
        pos = fh.tell()
        alignment = int(meta.get("general.alignment", 32))
        data_start = (pos + alignment - 1) // alignment * alignment
        return meta, tensors, data_start


def _get_scale_min_k4(j, q):
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), \
           (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def dequant_q4_k(data, n):
    nb = n // 256
    blocks = np.frombuffer(data[:nb * 144], dtype=np.uint8).reshape(nb, 144)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32).ravel()
    dmin = blocks[:, 2:4].copy().view(np.float16).astype(np.float32).ravel()
    q = blocks[:, 4:16]
    qs = blocks[:, 16:144].reshape(nb, 4, 32)
    sc = np.empty((nb, 8), np.float32)
    mn = np.empty((nb, 8), np.float32)
    for j in range(8):
        if j < 4:
            sc[:, j] = q[:, j] & 63
            mn[:, j] = q[:, j + 4] & 63
        else:
            sc[:, j] = (q[:, j + 4] & 0xF) | ((q[:, j - 4] >> 6) << 4)
            mn[:, j] = (q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)
    dsc = d[:, None] * sc
    dm = dmin[:, None] * mn
    lo = (qs & 0xF).astype(np.float32)
    hi = (qs >> 4).astype(np.float32)
    out = np.empty((nb, 4, 64), np.float32)
    out[:, :, :32] = dsc[:, [0, 2, 4, 6], None] * lo - dm[:, [0, 2, 4, 6], None]
    out[:, :, 32:] = dsc[:, [1, 3, 5, 7], None] * hi - dm[:, [1, 3, 5, 7], None]
    return out.reshape(-1)


def dequant_q4_k_scalar(data, n):
    """Reference implementation, one block at a time."""
    out = np.empty(n, np.float32)
    for b in range(n // 256):
        blk = data[b * 144:(b + 1) * 144]
        d = float(np.frombuffer(blk[0:2], dtype=np.float16)[0])
        dmin = float(np.frombuffer(blk[2:4], dtype=np.float16)[0])
        q = blk[4:16]
        qs = blk[16:144]
        base = b * 256
        for g in range(4):
            for half in range(2):
                sc, mn = _get_scale_min_k4(2 * g + half, q)
                for l in range(32):
                    byte = qs[g * 32 + l]
                    nib = (byte & 0xF) if half == 0 else (byte >> 4)
                    out[base + g * 64 + half * 32 + l] = d * sc * nib - dmin * mn
    return out


def dequant_q6_k(data, n):
    nb = n // 256
    blocks = np.frombuffer(data[:nb * 210], dtype=np.uint8).reshape(nb, 210)
    ql = blocks[:, 0:128]
    qh = blocks[:, 128:192]
    sc = blocks[:, 192:208].copy().view(np.int8).astype(np.float32)
    d = blocks[:, 208:210].copy().view(np.float16).astype(np.float32).ravel()
    idx = (np.arange(128) // 32) * 2 + (np.arange(128) % 32) // 16
    out = np.empty((nb, 256), np.float32)
    for half in range(2):
        qlh = ql[:, half * 64:(half + 1) * 64]
        qhh = qh[:, half * 32:(half + 1) * 32]
        q1 = (qlh[:, 0:32] & 0xF) | ((qhh & 0x3) << 4)
        q2 = (qlh[:, 32:64] & 0xF) | (((qhh >> 2) & 0x3) << 4)
        q3 = (qlh[:, 0:32] >> 4) | (((qhh >> 4) & 0x3) << 4)
        q4 = (qlh[:, 32:64] >> 4) | (((qhh >> 6) & 0x3) << 4)
        vals = np.stack([q1, q2, q3, q4], axis=1).reshape(-1, 128).astype(np.float32) - 32.0
        sch = sc[:, half * 8:(half + 1) * 8][:, idx]
        out[:, half * 128:(half + 1) * 128] = d[:, None] * sch * vals
    return out.reshape(-1)


def dequant_q6_k_scalar(data, n):
    out = np.empty(n, np.float32)
    idx = (np.arange(128) // 32) * 2 + (np.arange(128) % 32) // 16
    for b in range(n // 256):
        blk = data[b * 210:(b + 1) * 210]
        ql, qh = blk[0:128], blk[128:192]
        sc = np.frombuffer(blk[192:208], dtype=np.int8).astype(np.float32)
        d = float(np.frombuffer(blk[208:210], dtype=np.float16)[0])
        base = b * 256
        for half in range(2):
            for p in range(128):
                l = p % 32
                chunk = p // 32
                ql_byte = ql[half * 64 + (chunk % 2) * 32 + l]
                qh_byte = qh[half * 32 + l]
                lo = (ql_byte & 0xF) if chunk < 2 else (ql_byte >> 4)
                hi_bits = (qh_byte >> (2 * chunk)) & 0x3
                q = (lo | (hi_bits << 4)) - 32
                out[base + half * 128 + p] = d * sc[half * 8 + idx[p]] * q
    return out


def extract_tensor(path, tensor, data_start, max_elems):
    """Read and dequantize up to max_elems elements of one tensor."""
    n = min(tensor["count"], max_elems)
    tid = tensor["type_id"]
    if tid == 0:
        nbytes, conv = n * 4, lambda b: np.frombuffer(b, dtype=np.float32).astype(np.float32)
    elif tid == 1:
        nbytes, conv = n * 2, lambda b: np.frombuffer(b, dtype=np.float16).astype(np.float32)
    elif tid == 12:
        n = (n // 256) * 256
        nbytes, conv = n // 256 * 144, lambda b: dequant_q4_k(b, n)
    elif tid == 14:
        n = (n // 256) * 256
        nbytes, conv = n // 256 * 210, lambda b: dequant_q6_k(b, n)
    else:
        raise ValueError(f"unsupported tensor type {tensor['type']}")
    with open(path, "rb") as fh:
        fh.seek(data_start + tensor["offset"])
        raw = fh.read(nbytes)
    if len(raw) != nbytes:
        raise ValueError("short tensor read")
    return conv(raw), n


def pick_tensor(tensors, min_elems):
    """First big K-quant 2D weight tensor; else biggest F16/F32."""
    for t in tensors:
        if t["type_id"] in (12, 14) and t["count"] >= min_elems and len(t["dims"]) >= 2:
            return t
    for t in tensors:
        if t["type_id"] in (12, 14) and t["count"] >= min_elems:
            return t
    plain = [t for t in tensors if t["type_id"] in (0, 1)]
    if plain:
        return max(plain, key=lambda t: t["count"])
    return None

PROBE_SPV_B64 = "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"
GEMV_SPV_B64 = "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"
# ==== AnyChip Vulkan batch A - main driver (runs on the PC as a Joe Link
# job, or locally against lavapipe with ANYCHIP_DEV_MATCH=llvmpipe). ====
import base64
import glob
import json
import math
import os
import random
import struct
import sys
import time

import numpy as np

DEV_MATCH = os.environ.get("ANYCHIP_DEV_MATCH", "9070")
NO_MODEL = os.environ.get("ANYCHIP_NO_MODEL") == "1"
TP_ROWS = int(os.environ.get("ANYCHIP_TP_ROWS", "1024"))
TP_K = int(os.environ.get("ANYCHIP_TP_K", "4096"))
TP_REPS = int(os.environ.get("ANYCHIP_TP_REPS", "8"))
TP_GROUPS = 256

ENCODERS = {name: build_encoder(FORMATS[name]) for name in FORMAT_ORDER}
def fresh_results():
    return {"job": "anychip-vulkan-batchB-5700-igpu", "device": {},
            "subsets": [], "real_tensor": None, "throughput": [],
            "errors": []}


RESULTS = fresh_results()
TOTAL_STEPS = [2 * (15 + 6 + (0 if NO_MODEL else 5))]
STEP = [0]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=batchA done={STEP[0]} total={TOTAL_STEPS[0]} "
          f"value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec}, separators=(",", ":")),
          flush=True)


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


def pack_py_list(qvals, cand):
    encode, _ = ENCODERS[cand["name"]]
    codes = [encode(v) for v in qvals]
    return pack_codes(codes, 4 if cand["name"].startswith("fp4") else 8)


def codes_np(qvals_np, cand):
    encode, _ = ENCODERS[cand["name"]]
    uniq, inv = np.unique(qvals_np, return_inverse=True)
    lut = np.array([encode(float(u)) for u in uniq], dtype=np.uint32)
    return lut[inv]


class Gpu:
    def __init__(self, probe_spv, gemv_spv):
        self.cx = Compute(DEV_MATCH)
        self.probe_pipe, _ = self.cx.make_pipeline(probe_spv, 12)
        self.gemv_pipe, _ = self.cx.make_pipeline(gemv_spv, 16)

    def probe(self, fmt_code, mode, packed_a, packed_b, n):
        cx = self.cx
        buf_a = cx.make_buffer(max(len(packed_a), 4))
        buf_a.write(packed_a)
        buf_b = cx.make_buffer(max(len(packed_b), 4))
        buf_b.write(packed_b)
        out_floats = 32 if mode == 0 else n
        buf_o = cx.make_buffer(max(out_floats * 4, 4))
        cx.bind(self.probe_pipe, [buf_a, buf_b, buf_o])
        push = struct.pack("<III", fmt_code, mode, n)
        groups = 32 if mode == 0 else (n + 255) // 256
        cx.run(self.probe_pipe, push, groups)
        raw = buf_o.read(out_floats * 4)
        return list(struct.unpack(f"<{out_floats}f", raw))

    def gemv(self, fmt_code, packed_a, packed_b, rows, k, reps):
        cx = self.cx
        buf_a = cx.make_buffer(max(len(packed_a), 4))
        buf_a.write(packed_a)
        buf_b = cx.make_buffer(max(len(packed_b), 4))
        buf_b.write(packed_b)
        buf_o = cx.make_buffer(TP_GROUPS * 4)
        cx.bind(self.gemv_pipe, [buf_a, buf_b, buf_o])
        push = struct.pack("<IIII", fmt_code, rows, k, 1)
        cx.run(self.gemv_pipe, push, TP_GROUPS)  # warmup
        push = struct.pack("<IIII", fmt_code, rows, k, reps)
        secs = cx.run(self.gemv_pipe, push, TP_GROUPS)
        raw = buf_o.read(TP_GROUPS * 4)
        sink = math.fsum(struct.unpack(f"<{TP_GROUPS}f", raw))
        return secs, sink


def grade_pair(gpu, label, a_list, b_list):
    """Correctness grade of one (A, B) pair across all five formats."""
    out = []
    for name in FORMAT_ORDER:
        cand = FORMATS[name]
        qa = [quantize_one(x, cand) for x in a_list]
        qb = [quantize_one(x, cand) for x in b_list]
        kept = [i for i in range(len(a_list))
                if math.isfinite(qa[i]) and math.isfinite(qb[i])]
        rec = {"set": label, "format": name, "n_in": len(a_list),
               "kept": len(kept),
               "overflow_a": sum(1 for v in qa if math.isinf(v)),
               "overflow_b": sum(1 for v in qb if math.isinf(v))}
        if kept:
            ka = [qa[i] for i in kept]
            kb = [qb[i] for i in kept]
            packed_a = pack_py_list(ka, cand)
            packed_b = pack_py_list(kb, cand)
            code = FMT_CODE[name]
            dec_a = gpu.probe(code, 1, packed_a, packed_b, len(kept))
            dec_b = gpu.probe(code, 2, packed_a, packed_b, len(kept))
            mism_a = sum(1 for g, h in zip(dec_a, ka) if g != h)
            mism_b = sum(1 for g, h in zip(dec_b, kb) if g != h)
            partials = gpu.probe(code, 0, packed_a, packed_b, len(kept))
            gpu_dot = math.fsum(partials)
            anchor_q = math.fsum(x * y for x, y in zip(ka, kb))
            anchor_o = math.fsum(a_list[i] * b_list[i] for i in kept)
            rec.update({
                "decode_mismatch_a": mism_a, "decode_mismatch_b": mism_b,
                "gpu_dot": gpu_dot, "anchor_quantized_dot": anchor_q,
                "anchor_original_dot": anchor_o,
                "err_vs_quantized": (abs(gpu_dot - anchor_q) / abs(anchor_q)
                                     if anchor_q else None),
                "err_vs_original": (abs(gpu_dot - anchor_o) / abs(anchor_o)
                                    if anchor_o else None),
            })
        out.append(rec)
        result_line("subset", rec)
        progress(f"{label}-{name}")
    return out


def subsets_leg(gpu):
    sets = sim_value_sets()
    rng = random.Random(777)
    b_streams = {
        "house+unit": [rng.gauss(0.0, 1.0) for _ in range(len(sets["house+unit"]))],
        "weight_small": [rng.gauss(0.0, 0.05) for _ in range(len(sets["weight_small"]))],
        "wide": [rng.uniform(-300.0, 300.0) for _ in range(len(sets["wide"]))],
    }
    for label in ("house+unit", "weight_small", "wide"):
        RESULTS["subsets"].extend(grade_pair(gpu, label, sets[label],
                                             b_streams[label]))


def real_tensor_leg(gpu):
    rec = {"status": "not attempted"}
    try:
        paths = sorted(glob.glob(r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF\*.gguf"))
        chosen = None
        for path in paths:
            _meta, tensors, ds = read_directory(path)
            t = pick_tensor(tensors, 4_300_000)
            if t is not None:
                chosen = (path, t, ds)
                break
        if chosen is None:
            rec = {"status": "no Q4_K/Q6_K tensor with >= 4.3M elements found",
                   "files_scanned": [os.path.basename(p) for p in paths]}
            RESULTS["real_tensor"] = rec
            result_line("real_tensor", rec)
            for name in FORMAT_ORDER:
                progress(f"real-{name}-skipped")
            return
        path, t, ds = chosen
        vals, n = extract_tensor(path, t, ds, 4_200_000)
        rec = {"status": "ok", "file": os.path.basename(path),
               "tensor": t["name"], "type": t["type"], "dims": t["dims"],
               "extracted": int(n),
               "stats": {"mean": float(vals.mean()), "std": float(vals.std()),
                         "min": float(vals.min()), "max": float(vals.max())}}
        if t["type_id"] in (12, 14):
            conv = dequant_q4_k_scalar if t["type_id"] == 12 else dequant_q6_k_scalar
            per_block = 144 if t["type_id"] == 12 else 210
            with open(path, "rb") as fh:
                fh.seek(ds + t["offset"])
                raw = fh.read(per_block * 40)
            ref = conv(raw, 256 * 40)
            rec["dequant_scalar_check_max_diff"] = float(
                np.abs(ref - vals[:256 * 40]).max())
        grades = []
        v64 = vals.astype(np.float64)
        for name in FORMAT_ORDER:
            q = quantize_array_np(v64, FORMATS[name])
            g = {"format": name, **format_metrics(v64, q)}
            grades.append(g)
            result_line("real_format", {"tensor": t["name"], **g})
        rec["elementwise"] = grades
        a_list = [float(x) for x in vals[:8506]]
        b_list = [float(x) for x in vals[8506:17012]]
        rec["gpu_grade"] = grade_pair(gpu, "real", a_list, b_list)
        RESULTS["real_tensor"] = rec
    except Exception as exc:
        rec = {"status": f"failed: {type(exc).__name__}: {exc}"}
        RESULTS["real_tensor"] = rec
        RESULTS["errors"].append(rec["status"])
        result_line("real_tensor", rec)
        for name in FORMAT_ORDER:
            progress(f"real-{name}-failed")


def throughput_leg(gpu):
    rng = np.random.default_rng(4242)
    a_vals = rng.standard_normal(TP_ROWS * TP_K) * 0.05
    b_vals = rng.standard_normal(TP_K) * 0.3
    for name in FORMAT_ORDER + ["fp32"]:
        try:
            if name == "fp32":
                packed_a = a_vals.astype(np.float32).tobytes()
                packed_b = b_vals.astype(np.float32).tobytes()
                code = 5
            else:
                cand = FORMATS[name]
                qa = quantize_array_np(a_vals, cand)
                qb = quantize_array_np(b_vals, cand)
                if not (np.all(np.isfinite(qa)) and np.all(np.isfinite(qb))):
                    raise ValueError("non-finite quantized throughput values")
                packed_a = pack_codes(codes_np(qa, cand),
                                      4 if name.startswith("fp4") else 8)
                packed_b = pack_codes(codes_np(qb, cand),
                                      4 if name.startswith("fp4") else 8)
                code = FMT_CODE[name]
            secs, sink = gpu.gemv(code, packed_a, packed_b, TP_ROWS, TP_K,
                                  TP_REPS)
            elems = TP_ROWS * TP_K * TP_REPS
            rec = {"format": name, "rows": TP_ROWS, "k": TP_K, "reps": TP_REPS,
                   "seconds": secs, "gelem_per_s": elems / secs / 1e9,
                   "sink": sink}
        except Exception as exc:
            rec = {"format": name,
                   "error": f"{type(exc).__name__}: {exc}"}
            RESULTS["errors"].append(f"throughput {name}: {rec['error']}")
        RESULTS["throughput"].append(rec)
        result_line("throughput", rec)
        progress(f"throughput-{name}")


def run_one_device(match):
    global RESULTS, DEV_MATCH
    DEV_MATCH = match
    RESULTS = fresh_results()
    probe_spv = base64.b64decode(PROBE_SPV_B64)
    gemv_spv = base64.b64decode(GEMV_SPV_B64)
    gpu = Gpu(probe_spv, gemv_spv)
    cx = gpu.cx
    for idx, name, dtype in cx.devices:
        print(f"DEVICE {idx}: {name} (type {dtype})", flush=True)
    print(f"SELECTED index={cx.device_index} name={cx.device_name}",
          flush=True)
    RESULTS["device"] = {"index": cx.device_index, "name": cx.device_name,
                         "all": [n for _i, n, _t in cx.devices]}
    subsets_leg(gpu)
    if not NO_MODEL:
        real_tensor_leg(gpu)
    throughput_leg(gpu)
    return RESULTS


def main():
    print("ANYCHIP VULKAN BATCH B - packed-format probes on 5700 XT + iGPU",
          flush=True)
    combined = {"job": "anychip-vulkan-batchB-5700-igpu", "devices": {}}
    for match in ("5700", "Graphics"):
        try:
            res = run_one_device(match)
            combined["devices"][res["device"].get("name", match)] = res
        except Exception as exc:
            combined["devices"][match] = {
                "error": f"{type(exc).__name__}: {exc}"}
            print(f"DEVICE {match} FAILED: {type(exc).__name__}: {exc}",
                  flush=True)
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-batchB.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(combined, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    blob = json.dumps(combined, separators=(",", ":")).encode()
    print("RESULTS_JSON_B64_BEGIN", flush=True)
    b64 = base64.b64encode(blob).decode()
    for i in range(0, len(b64), 1000):
        print(b64[i:i + 1000], flush=True)
    print("RESULTS_JSON_B64_END", flush=True)
    print("=== ANYCHIP-VULKAN-BATCHB-5700-IGPU DONE (status=done) ===",
          flush=True)


main()
