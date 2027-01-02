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

BS_SPV_B64 = 'AwIjBwAAAQALAAgA3gAAAAAAAAARAAIAAQAAAAsABgABAAAAR0xTTC5zdGQuNDUwAAAAAA4AAwAAAAAAAQAAAA8ACQAFAAAABAAAAG1haW4AAAAARgAAAFsAAACGAAAA1wAAABAABgAEAAAAEQAAAAABAAABAAAAAQAAAAMAAwACAAAAwgEAAAUABAAEAAAAbWFpbgAAAAAFAAUACwAAAGRlY0EodTE7AAAAAAUAAwAKAAAAaQAAAAUAAwANAAAAdwAAAAUABAAPAAAAQnVmQQAAAAAGAAUADwAAAAAAAABkYXRhAAAAAAUABAARAAAAYnVmQQAAAAAFAAQAGgAAAGNvZGUAAAAABQAEACUAAABCdWZMAAAAAAYABQAlAAAAAAAAAGRhdGEAAAAABQAEACcAAABidWZMAAAAAAUABAAoAAAAUHVzaAAAAAAGAAQAKAAAAAAAAABmbXQABgAFACgAAAABAAAAbW9kZQAAAAAGAAQAKAAAAAIAAABuAAAABgAEACgAAAADAAAAawAAAAYABAAoAAAABAAAAGJsawAFAAMAKgAAAHBjAAAFAAQANgAAAEJ1ZlMAAAAABgAFADYAAAAAAAAAZGF0YQAAAAAFAAQAOAAAAGJ1ZlMAAAAABQADAEMAAAB0aWQABQAIAEYAAABnbF9Mb2NhbEludm9jYXRpb25JRAAAAAAFAAQAUwAAAHdvcmRzAAAABQADAFoAAAB3AAAABQAIAFsAAABnbF9HbG9iYWxJbnZvY2F0aW9uSUQAAAAFAAQAZgAAAGJhc2UAAAAABQADAGkAAABqAAAABQADAHEAAABpAAAABQAEAHwAAABCdWZPAAAAAAYABQB8AAAAAAAAAGRhdGEAAAAABQAEAH4AAABidWZPAAAAAAUABACAAAAAcGFyYW0AAAAFAAcAhgAAAGdsX051bVdvcmtHcm91cHMAAAAABQADAI4AAABhY2MABQAEAJAAAABzdHJpZGUAAAUAAwCUAAAAaQAAAAUABACgAAAAcGFyYW0AAAAFAAQApAAAAEJ1ZkIAAAAABgAFAKQAAAAAAAAAZGF0YQAAAAAFAAQApgAAAGJ1ZkIAAAAABQAEALIAAAB0cmVlAAAAAAUAAwC5AAAAcwAAAAUABgDXAAAAZ2xfV29ya0dyb3VwSUQAAEcABAAOAAAABgAAAAQAAABHAAMADwAAAAMAAABIAAQADwAAAAAAAAAYAAAASAAFAA8AAAAAAAAAIwAAAAAAAABHAAMAEQAAABgAAABHAAQAEQAAACEAAAAAAAAARwAEABEAAAAiAAAAAAAAAEcABAAkAAAABgAAAAQAAABHAAMAJQAAAAMAAABIAAQAJQAAAAAAAAAYAAAASAAFACUAAAAAAAAAIwAAAAAAAABHAAMAJwAAABgAAABHAAQAJwAAACEAAAAEAAAARwAEACcAAAAiAAAAAAAAAEcAAwAoAAAAAgAAAEgABQAoAAAAAAAAACMAAAAAAAAASAAFACgAAAABAAAAIwAAAAQAAABIAAUAKAAAAAIAAAAjAAAACAAAAEgABQAoAAAAAwAAACMAAAAMAAAASAAFACgAAAAEAAAAIwAAABAAAABHAAQANQAAAAYAAAAEAAAARwADADYAAAADAAAASAAEADYAAAAAAAAAGAAAAEgABQA2AAAAAAAAACMAAAAAAAAARwADADgAAAAYAAAARwAEADgAAAAhAAAAAQAAAEcABAA4AAAAIgAAAAAAAABHAAQARgAAAAsAAAAbAAAARwAEAFsAAAALAAAAHAAAAEcABAB7AAAABgAAAAQAAABHAAMAfAAAAAMAAABIAAUAfAAAAAAAAAAjAAAAAAAAAEcABAB+AAAAIQAAAAMAAABHAAQAfgAAACIAAAAAAAAARwAEAIYAAAALAAAAGAAAAEcABACjAAAABgAAAAQAAABHAAMApAAAAAMAAABIAAQApAAAAAAAAAAYAAAASAAFAKQAAAAAAAAAIwAAAAAAAABHAAMApgAAABgAAABHAAQApgAAACEAAAACAAAARwAEAKYAAAAiAAAAAAAAAEcABADXAAAACwAAABoAAABHAAQA3QAAAAsAAAAZAAAAEwACAAIAAAAhAAMAAwAAAAIAAAAVAAQABgAAACAAAAAAAAAAIAAEAAcAAAAHAAAABgAAABYAAwAIAAAAIAAAACEABAAJAAAACAAAAAcAAAAdAAMADgAAAAYAAAAeAAMADwAAAA4AAAAgAAQAEAAAAAIAAAAPAAAAOwAEABAAAAARAAAAAgAAABUABAASAAAAIAAAAAEAAAArAAQAEgAAABMAAAAAAAAAKwAEABIAAAAVAAAAAwAAACAABAAXAAAAAgAAAAYAAAArAAQABgAAABwAAAAEAAAAKwAEAAYAAAAeAAAABwAAACsABAAGAAAAIgAAAA8AAAAdAAMAJAAAAAgAAAAeAAMAJQAAACQAAAAgAAQAJgAAAAIAAAAlAAAAOwAEACYAAAAnAAAAAgAAAB4ABwAoAAAABgAAAAYAAAAGAAAABgAAAAYAAAAgAAQAKQAAAAkAAAAoAAAAOwAEACkAAAAqAAAACQAAACAABAArAAAACQAAAAYAAAArAAQABgAAAC4AAAAAAQAAIAAEADIAAAACAAAACAAAAB0AAwA1AAAACAAAAB4AAwA2AAAANQAAACAABAA3AAAAAgAAADYAAAA7AAQANwAAADgAAAACAAAAKwAEABIAAAA6AAAABAAAABcABABEAAAABgAAAAMAAAAgAAQARQAAAAEAAABEAAAAOwAEAEUAAABGAAAAAQAAACsABAAGAAAARwAAAAAAAAAgAAQASAAAAAEAAAAGAAAAKwAEABIAAABLAAAAAQAAACsABAAGAAAATgAAAAEAAAAUAAIATwAAACsABAASAAAAVAAAAAIAAAArAAQABgAAAFgAAAAIAAAAOwAEAEUAAABbAAAAAQAAAB0AAwB7AAAACAAAAB4AAwB8AAAAewAAACAABAB9AAAAAgAAAHwAAAA7AAQAfQAAAH4AAAACAAAAOwAEAEUAAACGAAAAAQAAACAABACNAAAABwAAAAgAAAArAAQACAAAAI8AAAAAAAAAHQADAKMAAAAIAAAAHgADAKQAAACjAAAAIAAEAKUAAAACAAAApAAAADsABAClAAAApgAAAAIAAAAcAAQAsAAAAAgAAAAuAAAAIAAEALEAAAAEAAAAsAAAADsABACxAAAAsgAAAAQAAAAgAAQAtQAAAAQAAAAIAAAAKwAEAAYAAAC3AAAAAgAAACsABAAGAAAAuAAAAAgBAAArAAQABgAAALoAAACAAAAAOwAEAEUAAADXAAAAAQAAACwABgBEAAAA3QAAAC4AAABOAAAATgAAADYABQACAAAABAAAAAAAAAADAAAA+AACAAUAAAA7AAQABwAAAEMAAAAHAAAAOwAEAAcAAABTAAAABwAAADsABAAHAAAAWgAAAAcAAAA7AAQABwAAAGYAAAAHAAAAOwAEAAcAAABpAAAABwAAADsABAAHAAAAcQAAAAcAAAA7AAQABwAAAIAAAAAHAAAAOwAEAI0AAACOAAAABwAAADsABAAHAAAAkAAAAAcAAAA7AAQABwAAAJQAAAAHAAAAOwAEAAcAAACgAAAABwAAADsABAAHAAAAuQAAAAcAAABBAAUASAAAAEkAAABGAAAARwAAAD0ABAAGAAAASgAAAEkAAAA+AAMAQwAAAEoAAABBAAUAKwAAAEwAAAAqAAAASwAAAD0ABAAGAAAATQAAAEwAAACqAAUATwAAAFAAAABNAAAATgAAAPcAAwBSAAAAAAAAAPoABABQAAAAUQAAAFIAAAD4AAIAUQAAAEEABQArAAAAVQAAACoAAABUAAAAPQAEAAYAAABWAAAAVQAAAIAABQAGAAAAVwAAAFYAAAAeAAAAhgAFAAYAAABZAAAAVwAAAFgAAAA+AAMAUwAAAFkAAABBAAUASAAAAFwAAABbAAAARwAAAD0ABAAGAAAAXQAAAFwAAAA+AAMAWgAAAF0AAAD5AAIAXgAAAPgAAgBeAAAA9gAEAGAAAABhAAAAAAAAAPkAAgBiAAAA+AACAGIAAAA9AAQABgAAAGMAAABaAAAAPQAEAAYAAABkAAAAUwAAALAABQBPAAAAZQAAAGMAAABkAAAA+gAEAGUAAABfAAAAYAAAAPgAAgBfAAAAPQAEAAYAAABnAAAAWgAAAIQABQAGAAAAaAAAAGcAAABYAAAAPgADAGYAAABoAAAAPgADAGkAAABHAAAA+QACAGoAAAD4AAIAagAAAPYABABsAAAAbQAAAAAAAAD5AAIAbgAAAPgAAgBuAAAAPQAEAAYAAABvAAAAaQAAALAABQBPAAAAcAAAAG8AAABYAAAA+gAEAHAAAABrAAAAbAAAAPgAAgBrAAAAPQAEAAYAAAByAAAAZgAAAD0ABAAGAAAAcwAAAGkAAACAAAUABgAAAHQAAAByAAAAcwAAAD4AAwBxAAAAdAAAAD0ABAAGAAAAdQAAAHEAAABBAAUAKwAAAHYAAAAqAAAAVAAAAD0ABAAGAAAAdwAAAHYAAACwAAUATwAAAHgAAAB1AAAAdwAAAPcAAwB6AAAAAAAAAPoABAB4AAAAeQAAAHoAAAD4AAIAeQAAAD0ABAAGAAAAfwAAAHEAAAA9AAQABgAAAIEAAABxAAAAPgADAIAAAACBAAAAOQAFAAgAAACCAAAACwAAAIAAAABBAAYAMgAAAIMAAAB+AAAAEwAAAH8AAAA+AAMAgwAAAIIAAAD5AAIAegAAAPgAAgB6AAAA+QACAG0AAAD4AAIAbQAAAD0ABAAGAAAAhAAAAGkAAACAAAUABgAAAIUAAACEAAAASwAAAD4AAwBpAAAAhQAAAPkAAgBqAAAA+AACAGwAAAD5AAIAYQAAAPgAAgBhAAAAQQAFAEgAAACHAAAAhgAAAEcAAAA9AAQABgAAAIgAAACHAAAAhAAFAAYAAACJAAAAiAAAAC4AAAA9AAQABgAAAIoAAABaAAAAgAAFAAYAAACLAAAAigAAAIkAAAA+AAMAWgAAAIsAAAD5AAIAXgAAAPgAAgBgAAAA/QABAPgAAgBSAAAAPgADAI4AAACPAAAAQQAFAEgAAACRAAAAhgAAAEcAAAA9AAQABgAAAJIAAACRAAAAhAAFAAYAAACTAAAAkgAAAC4AAAA+AAMAkAAAAJMAAABBAAUASAAAAJUAAABbAAAARwAAAD0ABAAGAAAAlgAAAJUAAAA+AAMAlAAAAJYAAAD5AAIAlwAAAPgAAgCXAAAA9gAEAJkAAACaAAAAAAAAAPkAAgCbAAAA+AACAJsAAAA9AAQABgAAAJwAAACUAAAAQQAFACsAAACdAAAAKgAAABUAAAA9AAQABgAAAJ4AAACdAAAAsAAFAE8AAACfAAAAnAAAAJ4AAAD6AAQAnwAAAJgAAACZAAAA+AACAJgAAAA9AAQABgAAAKEAAACUAAAAPgADAKAAAAChAAAAOQAFAAgAAACiAAAACwAAAKAAAAA9AAQABgAAAKcAAACUAAAAQQAGADIAAACoAAAApgAAABMAAACnAAAAPQAEAAgAAACpAAAAqAAAAIUABQAIAAAAqgAAAKIAAACpAAAAPQAEAAgAAACrAAAAjgAAAIEABQAIAAAArAAAAKsAAACqAAAAPgADAI4AAACsAAAA+QACAJoAAAD4AAIAmgAAAD0ABAAGAAAArQAAAJAAAAA9AAQABgAAAK4AAACUAAAAgAAFAAYAAACvAAAArgAAAK0AAAA+AAMAlAAAAK8AAAD5AAIAlwAAAPgAAgCZAAAAPQAEAAYAAACzAAAAQwAAAD0ABAAIAAAAtAAAAI4AAABBAAUAtQAAALYAAACyAAAAswAAAD4AAwC2AAAAtAAAAOAABAC3AAAAtwAAALgAAAA+AAMAuQAAALoAAAD5AAIAuwAAAPgAAgC7AAAA9gAEAL0AAAC+AAAAAAAAAPkAAgC/AAAA+AACAL8AAAA9AAQABgAAAMAAAAC5AAAArAAFAE8AAADBAAAAwAAAAEcAAAD6AAQAwQAAALwAAAC9AAAA+AACALwAAAA9AAQABgAAAMIAAABDAAAAPQAEAAYAAADDAAAAuQAAALAABQBPAAAAxAAAAMIAAADDAAAA9wADAMYAAAAAAAAA+gAEAMQAAADFAAAAxgAAAPgAAgDFAAAAPQAEAAYAAADHAAAAQwAAAD0ABAAGAAAAyAAAAEMAAAA9AAQABgAAAMkAAAC5AAAAgAAFAAYAAADKAAAAyAAAAMkAAABBAAUAtQAAAMsAAACyAAAAygAAAD0ABAAIAAAAzAAAAMsAAABBAAUAtQAAAM0AAACyAAAAxwAAAD0ABAAIAAAAzgAAAM0AAACBAAUACAAAAM8AAADOAAAAzAAAAEEABQC1AAAA0AAAALIAAADHAAAAPgADANAAAADPAAAA+QACAMYAAAD4AAIAxgAAAOAABAC3AAAAtwAAALgAAAD5AAIAvgAAAPgAAgC+AAAAPQAEAAYAAADRAAAAuQAAAMIABQAGAAAA0gAAANEAAABOAAAAPgADALkAAADSAAAA+QACALsAAAD4AAIAvQAAAD0ABAAGAAAA0wAAAEMAAACqAAUATwAAANQAAADTAAAARwAAAPcAAwDWAAAAAAAAAPoABADUAAAA1QAAANYAAAD4AAIA1QAAAEEABQBIAAAA2AAAANcAAABHAAAAPQAEAAYAAADZAAAA2AAAAEEABQC1AAAA2gAAALIAAAATAAAAPQAEAAgAAADbAAAA2gAAAEEABgAyAAAA3AAAAH4AAAATAAAA2QAAAD4AAwDcAAAA2wAAAPkAAgDWAAAA+AACANYAAAD9AAEAOAABADYABQAIAAAACwAAAAAAAAAJAAAANwADAAcAAAAKAAAA+AACAAwAAAA7AAQABwAAAA0AAAAHAAAAOwAEAAcAAAAaAAAABwAAAD0ABAAGAAAAFAAAAAoAAADCAAUABgAAABYAAAAUAAAAFQAAAEEABgAXAAAAGAAAABEAAAATAAAAFgAAAD0ABAAGAAAAGQAAABgAAAA+AAMADQAAABkAAAA9AAQABgAAABsAAAANAAAAPQAEAAYAAAAdAAAACgAAAMcABQAGAAAAHwAAAB0AAAAeAAAAhAAFAAYAAAAgAAAAHAAAAB8AAADCAAUABgAAACEAAAAbAAAAIAAAAMcABQAGAAAAIwAAACEAAAAiAAAAPgADABoAAAAjAAAAQQAFACsAAAAsAAAAKgAAABMAAAA9AAQABgAAAC0AAAAsAAAAhAAFAAYAAAAvAAAALQAAAC4AAAA9AAQABgAAADAAAAAaAAAAgAAFAAYAAAAxAAAALwAAADAAAABBAAYAMgAAADMAAAAnAAAAEwAAADEAAAA9AAQACAAAADQAAAAzAAAAPQAEAAYAAAA5AAAACgAAAEEABQArAAAAOwAAACoAAAA6AAAAPQAEAAYAAAA8AAAAOwAAAIYABQAGAAAAPQAAADkAAAA8AAAAQQAGADIAAAA+AAAAOAAAABMAAAA9AAAAPQAEAAgAAAA/AAAAPgAAAIUABQAIAAAAQAAAADQAAAA/AAAA/gACAEAAAAA4AAEA'
# ==== AnyChip card 13: block-scaled fp4, shader-graded on the real
# blk.10 Qwen4 tensor (4,199,936 Q4_K weights, same extraction as
# batch A). Configs: e2m1/e1m2 x blocks 32/64/128 x scales
# max_fp32 (ideal) / max_e8m0. Per config: shader decode writeback ->
# element rel RMS; shader dots vs 8 seeded unit-gaussian activations
# (the sim's dot_rel_rms draws, seed 20261226) -> dot rel RMS; and
# the host sim grades the SAME full tensor for a direct comparison.
# Registered prediction: shader e2m1/b32/max_fp32 = 0.08-0.13 rel RMS.
import base64
import glob
import json
import math
import os
import struct

import numpy as np

ENCODERS = {name: build_encoder(FORMATS[name]) for name in FORMAT_ORDER}

GGUF_CAP = 4_200_000
GROUPS = 256
DRAWS = 8
DRAW_SEED = 20261226
RESULTS = {"job": "anychip-blockscale-fp4-shader",
           "prediction_e2m1_b32_ideal": [0.08, 0.13],
           "configs": [], "errors": []}
STEP = [0]
TOTAL = [0]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=blockscale done={STEP[0]} total={TOTAL[0]} "
          f"value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def build_lut():
    lut = np.zeros(5 * 256, dtype=np.float32)
    for name in FORMAT_ORDER:
        _enc, table = ENCODERS[name]
        f = FMT_CODE[name]
        bits = 4 if name.startswith("fp4") else 8
        for code in range(2 ** bits):
            v = table[code]
            lut[f * 256 + code] = np.float32(v) if math.isfinite(v) else v
    return lut.tobytes()


def e8m0_scale(raw):
    if raw <= 0:
        return 1.0
    return float(2.0 ** math.ceil(math.log2(raw)))


def block_scales(vals, cand, blk, mode):
    n = len(vals)
    nblk = (n + blk - 1) // blk
    padded = np.zeros(nblk * blk)
    padded[:n] = vals
    blocks = padded.reshape(nblk, blk)
    amax = np.max(np.abs(blocks), axis=1)
    raw = amax / max_finite(cand)
    if mode == "max_fp32":
        s = raw.copy()
    else:
        s = np.array([e8m0_scale(r) for r in raw])
    s[amax == 0.0] = 1.0
    return s


def codes_for_scaled(vals, scales, blk, cand):
    n = len(vals)
    nblk = len(scales)
    padded = np.zeros(nblk * blk)
    padded[:n] = vals
    scaled = (padded.reshape(nblk, blk) / scales[:, None]).ravel()[:n]
    q = quantize_array_np(scaled, cand)
    encode, _table = ENCODERS[cand["name"]]
    uniq, inv = np.unique(q, return_inverse=True)
    lut = np.array([encode(float(u)) for u in uniq], dtype=np.uint32)
    return lut[inv]


def pack4(codes):
    codes = np.asarray(codes, dtype=np.uint32)
    pad = (-len(codes)) % 8
    if pad:
        codes = np.concatenate([codes, np.zeros(pad, np.uint32)])
    w = codes.reshape(-1, 8)
    word = np.zeros(len(w), np.uint32)
    for j in range(8):
        word |= w[:, j] << (4 * j)
    return word.tobytes()


class Bs:
    def __init__(self, match, lut_bytes):
        self.cx = Compute(match)
        self.pipe, _ = self.cx.make_pipeline(
            base64.b64decode(BS_SPV_B64), 20, n_buffers=5)
        self.lut = self.cx.make_buffer(len(lut_bytes))
        self.lut.write(lut_bytes)

    def _buf(self, data):
        b = self.cx.make_buffer(max(len(data), 4))
        b.write(data)
        return b

    def decode(self, fmt_code, pa, scales_b, n, blk):
        cx = self.cx
        ba, bs = self._buf(pa), self._buf(scales_b)
        bb = cx.make_buffer(4)
        bo = cx.make_buffer(n * 4)
        cx.bind(self.pipe, [ba, bs, bb, bo, self.lut])
        words = (n + 7) // 8
        groups = (words + 255) // 256
        cx.run(self.pipe, struct.pack("<IIIII", fmt_code, 1, n, 0, blk),
               groups)
        return np.frombuffer(bo.read(n * 4), dtype=np.float32).copy()

    def dot(self, fmt_code, pa, scales_b, b_bytes, k, blk):
        cx = self.cx
        ba, bs, bb = self._buf(pa), self._buf(scales_b), self._buf(b_bytes)
        bo = cx.make_buffer(GROUPS * 4)
        cx.bind(self.pipe, [ba, bs, bb, bo, self.lut])
        cx.run(self.pipe, struct.pack("<IIIII", fmt_code, 0, 0, k, blk),
               GROUPS)
        return math.fsum(struct.unpack(f"<{GROUPS}f",
                                       bo.read(GROUPS * 4)))


def main():
    print("ANYCHIP CARD 13 - BLOCK-SCALED FP4 SHADER PROBE", flush=True)
    paths = sorted(glob.glob(
        r"D:\models\llm\unsloth\Qwen4-35B-A3B-GGUF\*.gguf"))
    vals = None
    tensor_name = None
    for path in paths:
        _meta, tensors, ds = read_directory(path)
        t = pick_tensor(tensors, 4_300_000)
        if t is None:
            continue
        v, n = extract_tensor(path, t, ds, GGUF_CAP)
        if n >= 4_000_000:
            vals, tensor_name = np.asarray(v, dtype=np.float64), t["name"]
            break
    if vals is None:
        RESULTS["errors"].append("tensor extraction failed")
        print("TENSOR_EXTRACTION_FAILED", flush=True)
        print("=== ANYCHIP-BLOCKSCALE-FP4-SHADER DONE (status=done) ===",
              flush=True)
        return
    RESULTS["tensor"] = tensor_name
    RESULTS["n_values"] = int(len(vals))
    print(f"TENSOR {tensor_name} n={len(vals)} "
          f"std={float(np.std(vals)):.5f}", flush=True)
    result_line("tensor", {"name": tensor_name, "n": int(len(vals)),
                           "std": float(np.std(vals))})

    rng = np.random.default_rng(DRAW_SEED)
    draws = [rng.standard_normal(len(vals)) for _ in range(DRAWS)]
    anchors = [float(np.dot(vals, a)) for a in draws]
    anchor_rms = math.sqrt(float(np.mean(np.square(anchors))))

    gpu = Bs("9070", build_lut())
    RESULTS["device"] = gpu.cx.device_name
    print(f"DEVICE -> index {gpu.cx.device_index} {gpu.cx.device_name}",
          flush=True)

    configs = [(fmt, blk, mode)
               for fmt in ("fp4_e2m1", "fp4_e1m2")
               for blk in (32, 64, 128)
               for mode in ("max_fp32", "max_e8m0")]
    TOTAL[0] = len(configs)
    denom = math.sqrt(float(np.mean(vals ** 2)))
    for fmt_name, blk, mode in configs:
        cand = FORMATS[fmt_name]
        scales = block_scales(vals, cand, blk, mode)
        codes = codes_for_scaled(vals, scales, blk, cand)
        pa = pack4(codes)
        scales_b = scales.astype(np.float32).tobytes()
        dec = gpu.decode(FMT_CODE[fmt_name], pa, scales_b, len(vals),
                         blk).astype(np.float64)
        # host reference dequantization (fp64) for the mismatch count
        nblk = len(scales)
        padded = np.zeros(nblk * blk)
        blocks = codes.astype(np.uint32)
        _enc, table = ENCODERS[fmt_name]
        tvals = np.array([table[int(c)] for c in range(16)])
        ref = (tvals[blocks].reshape(-1)[:len(vals)]
               * np.repeat(scales, blk)[:len(vals)])
        near = int(np.sum(np.abs(dec - ref)
                          > 1e-6 * np.maximum(1.0, np.abs(ref))))
        elem_rms = float(np.sqrt(np.mean((dec - vals) ** 2)) / denom)
        errs = []
        for a in draws:
            d = gpu.dot(FMT_CODE[fmt_name], pa, scales_b,
                        a.astype(np.float32).tobytes(), len(vals), blk)
            errs.append(d)
        # dot error uses fp64 anchors; per-draw shader-vs-anchor diffs
        diffs = [e - a0 for e, a0 in zip(errs, anchors)]
        dot_rms = float(math.sqrt(float(np.mean(np.square(diffs))))
                        / anchor_rms)
        # host sim on the same full tensor (its own dequant path)
        sim_q = (tvals[blocks].reshape(-1)[:len(vals)]
                 * np.repeat(scales, blk)[:len(vals)])
        sim_elem = float(np.sqrt(np.mean((sim_q - vals) ** 2)) / denom)
        sim_diffs = [float(np.dot(sim_q, a)) - a0
                     for a, a0 in zip(draws, anchors)]
        sim_dot = float(math.sqrt(float(np.mean(np.square(sim_diffs))))
                        / anchor_rms)
        rec = {"format": fmt_name, "block": blk, "scale_mode": mode,
               "shader_elem_rel_rms": elem_rms,
               "shader_dot_rel_rms": dot_rms,
               "sim_elem_rel_rms": sim_elem,
               "sim_dot_rel_rms": sim_dot,
               "decode_near_mismatches": near}
        RESULTS["configs"].append(rec)
        result_line("config", rec)
        progress(f"{fmt_name}-b{blk}-{mode}")
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-blockscale.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-BLOCKSCALE-FP4-SHADER DONE (status=done) ===",
          flush=True)


main()
