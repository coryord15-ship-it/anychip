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

GEMV_SPV_B64 = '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'
GEMV2_SPV_B64 = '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'
GEMV_I8_SPV_B64 = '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'
# ==== AnyChip card 12: packed-dot v2 (vectorized LUT unpack + int-dot
# fast path), judged against batch A's fp32 bar of 108.9 Gelem/s.
# Legs per device: (1) v2 LUT decode check on batch A's synthetic sets
# (0 mismatches required) + single-row dot check vs the fp64 anchor;
# (2) throughput at batch A's shape: v1 fp32 (same-session reference),
# v1 scalar fp8_e4m3 (bridge to batch A), v2 x 5 formats, int8 sdot.
import base64
import json
import math
import os
import random
import struct

import numpy as np

DEVICES = os.environ.get("ANYCHIP_DEVICES", "9070,5700,Graphics").split(",")
TP_ROWS = int(os.environ.get("ANYCHIP_TP_ROWS", "1024"))
TP_K = int(os.environ.get("ANYCHIP_TP_K", "4096"))
TP_REPS = int(os.environ.get("ANYCHIP_TP_REPS", "8"))
TP_GROUPS = 256
BAR_FP32 = 108.9

ENCODERS = {name: build_encoder(FORMATS[name]) for name in FORMAT_ORDER}
RESULTS = {"job": "anychip-packed-dot-v2", "bar_fp32_gelem_s": BAR_FP32,
           "devices": [], "errors": []}
STEP = [0]
TOTAL = [0]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=packeddot done={STEP[0]} total={TOTAL[0]} "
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
    def __init__(self, match, lut_bytes):
        self.cx = Compute(match)
        self.v1_pipe, _ = self.cx.make_pipeline(
            base64.b64decode(GEMV_SPV_B64), 16)
        self.v2_pipe, _ = self.cx.make_pipeline(
            base64.b64decode(GEMV2_SPV_B64), 20, n_buffers=4)
        self.lut_buf = self.cx.make_buffer(len(lut_bytes))
        self.lut_buf.write(lut_bytes)
        self.i8_cx = None
        self.i8_pipe = None
        try:
            self.i8_cx = Compute(match, int_dot=True)
            self.i8_pipe, _ = self.i8_cx.make_pipeline(
                base64.b64decode(GEMV_I8_SPV_B64), 12)
        except Exception as exc:
            RESULTS["errors"].append(
                f"int8 pipeline {match}: {type(exc).__name__}: {exc}")
            result_line("int8_unavailable",
                        {"match": match, "error": str(exc)})

    def _buf(self, data):
        b = self.cx.make_buffer(max(len(data), 4))
        b.write(data)
        return b

    def v1_gemv(self, fmt_code, pa, pb, rows, k, reps):
        cx = self.cx
        ba, bb = self._buf(pa), self._buf(pb)
        bo = cx.make_buffer(TP_GROUPS * 4)
        cx.bind(self.v1_pipe, [ba, bb, bo])
        cx.run(self.v1_pipe, struct.pack("<IIII", fmt_code, rows, k, 1),
               TP_GROUPS)
        secs = cx.run(self.v1_pipe,
                      struct.pack("<IIII", fmt_code, rows, k, reps),
                      TP_GROUPS)
        sink = math.fsum(struct.unpack(f"<{TP_GROUPS}f",
                                       bo.read(TP_GROUPS * 4)))
        return secs, sink

    def v2_decode(self, fmt_code, mode, pa, pb, n):
        cx = self.cx
        ba, bb = self._buf(pa), self._buf(pb)
        bo = cx.make_buffer(max(n * 4, 4))
        cx.bind(self.v2_pipe, [ba, bb, bo, self.lut_buf])
        per_word = 8 if fmt_code <= 1 else 4
        words = (n + per_word - 1) // per_word
        groups = (words + 255) // 256
        cx.run(self.v2_pipe,
               struct.pack("<IIIII", fmt_code, mode, n, 0, 0), groups)
        return list(struct.unpack(f"<{n}f", bo.read(n * 4)))

    def v2_dot1(self, fmt_code, pa, pb, k):
        cx = self.cx
        ba, bb = self._buf(pa), self._buf(pb)
        bo = cx.make_buffer(TP_GROUPS * 4)
        cx.bind(self.v2_pipe, [ba, bb, bo, self.lut_buf])
        cx.run(self.v2_pipe,
               struct.pack("<IIIII", fmt_code, 0, 1, k, 1), 1)
        return struct.unpack("<f", bo.read(4))[0]

    def v2_gemv(self, fmt_code, pa, pb, rows, k, reps):
        cx = self.cx
        ba, bb = self._buf(pa), self._buf(pb)
        bo = cx.make_buffer(TP_GROUPS * 4)
        cx.bind(self.v2_pipe, [ba, bb, bo, self.lut_buf])
        cx.run(self.v2_pipe,
               struct.pack("<IIIII", fmt_code, 0, rows, k, 1), TP_GROUPS)
        secs = cx.run(self.v2_pipe,
                      struct.pack("<IIIII", fmt_code, 0, rows, k, reps),
                      TP_GROUPS)
        sink = math.fsum(struct.unpack(f"<{TP_GROUPS}f",
                                       bo.read(TP_GROUPS * 4)))
        return secs, sink

    def i8_gemv(self, pa, pb, rows, k, reps, groups=TP_GROUPS):
        cx = self.i8_cx
        ba = cx.make_buffer(max(len(pa), 4))
        ba.write(pa)
        bb = cx.make_buffer(max(len(pb), 4))
        bb.write(pb)
        bo = cx.make_buffer(groups * 4)
        cx.bind(self.i8_pipe, [ba, bb, bo])
        cx.run(self.i8_pipe, struct.pack("<III", rows, k, 1), groups)
        secs = cx.run(self.i8_pipe, struct.pack("<III", rows, k, reps),
                      groups)
        sink = math.fsum(struct.unpack(f"<{groups}f", bo.read(groups * 4)))
        return secs, sink


def decode_check_leg(gpu, dev_rec):
    sets = sim_value_sets()
    rng = random.Random(777)
    b_streams = {
        "house+unit": [rng.gauss(0.0, 1.0)
                       for _ in range(len(sets["house+unit"]))],
        "weight_small": [rng.gauss(0.0, 0.05)
                         for _ in range(len(sets["weight_small"]))],
        "wide": [rng.uniform(-300.0, 300.0)
                 for _ in range(len(sets["wide"]))],
    }
    total_mism = 0
    for label in ("house+unit", "weight_small", "wide"):
        a_list, b_list = sets[label], b_streams[label]
        for name in FORMAT_ORDER:
            cand = FORMATS[name]
            qa = [quantize_one(x, cand) for x in a_list]
            qb = [quantize_one(x, cand) for x in b_list]
            kept = [i for i in range(len(a_list))
                    if math.isfinite(qa[i]) and math.isfinite(qb[i])]
            ka = [qa[i] for i in kept]
            kb = [qb[i] for i in kept]
            bits = 4 if name.startswith("fp4") else 8
            pa = pack_codes(codes_np(np.array(ka), cand), bits)
            pb = pack_codes(codes_np(np.array(kb), cand), bits)
            code = FMT_CODE[name]
            dec_a = gpu.v2_decode(code, 1, pa, pb, len(ka))
            dec_b = gpu.v2_decode(code, 2, pa, pb, len(kb))
            mism = (sum(1 for g, h in zip(dec_a, ka) if g != h)
                    + sum(1 for g, h in zip(dec_b, kb) if g != h))
            total_mism += mism
            # single-row dot check over the kept values, zero-padded
            pad = (-len(ka)) % 8
            ka_p = ka + [0.0] * pad
            kb_p = kb + [0.0] * pad
            pa_p = pack_codes(codes_np(np.array(ka_p), cand), bits)
            pb_p = pack_codes(codes_np(np.array(kb_p), cand), bits)
            gpu_dot = gpu.v2_dot1(code, pa_p, pb_p, len(ka_p))
            anchor = math.fsum(x * y for x, y in zip(ka, kb))
            rel = (abs(gpu_dot - anchor) / abs(anchor)) if anchor else 0.0
            rec = {"set": label, "format": name, "kept": len(kept),
                   "decode_mismatches": mism, "dot_rel_err": rel}
            dev_rec["decode_checks"].append(rec)
            result_line("decode_check",
                        {"device": gpu.cx.device_name, **rec})
            progress(f"decode-{label}-{name}")
    dev_rec["decode_mismatches_total"] = total_mism
    return total_mism


def throughput_leg(gpu, dev_rec):
    rng = np.random.default_rng(4242)
    a_vals = rng.standard_normal(TP_ROWS * TP_K) * 0.05
    b_vals = rng.standard_normal(TP_K) * 0.3
    elems = TP_ROWS * TP_K * TP_REPS

    def rec_tp(label, secs, sink=None):
        rec = {"variant": label, "seconds": secs,
               "gelem_per_s": elems / secs / 1e9, "sink": sink}
        dev_rec["throughput"].append(rec)
        result_line("throughput", {"device": gpu.cx.device_name, **rec})
        progress(f"tp-{label}")
        return rec

    # v1 fp32 same-session reference
    secs, sink = gpu.v1_gemv(5, a_vals.astype(np.float32).tobytes(),
                             b_vals.astype(np.float32).tobytes(),
                             TP_ROWS, TP_K, TP_REPS)
    rec_tp("v1_fp32", secs, sink)
    # v1 scalar fp8_e4m3 bridge to batch A
    cand = FORMATS["fp8_e4m3"]
    qa = quantize_array_np(a_vals, cand)
    qb = quantize_array_np(b_vals, cand)
    secs, sink = gpu.v1_gemv(FMT_CODE["fp8_e4m3"],
                             pack_codes(codes_np(qa, cand), 8),
                             pack_codes(codes_np(qb, cand), 8),
                             TP_ROWS, TP_K, TP_REPS)
    rec_tp("v1_fp8_e4m3_scalar", secs, sink)
    # v2, all five formats
    for name in FORMAT_ORDER:
        cand = FORMATS[name]
        qa = quantize_array_np(a_vals, cand)
        qb = quantize_array_np(b_vals, cand)
        bits = 4 if name.startswith("fp4") else 8
        secs, sink = gpu.v2_gemv(FMT_CODE[name],
                                 pack_codes(codes_np(qa, cand), bits),
                                 pack_codes(codes_np(qb, cand), bits),
                                 TP_ROWS, TP_K, TP_REPS)
        rec_tp(f"v2_{name}", secs, sink)
    # int8 sdot fast path
    if gpu.i8_pipe is not None:
        sa = float(np.max(np.abs(a_vals))) / 127.0
        sb = float(np.max(np.abs(b_vals))) / 127.0
        ca = np.clip(np.round(a_vals / sa), -127, 127).astype(np.int8)
        cb = np.clip(np.round(b_vals / sb), -127, 127).astype(np.int8)
        pa = ca.view(np.uint8).tobytes()
        pb = cb.view(np.uint8).tobytes()
        # liveness: single-row int dot must equal the host int anchor
        _s, sink1 = gpu.i8_gemv(pa[:TP_K], pb, 1, TP_K, 1, groups=1)
        anchor_int = int(np.sum(ca[:TP_K].astype(np.int64)
                                * cb.astype(np.int64)))
        live_rel = (abs(sink1 - anchor_int) / abs(anchor_int)
                    if anchor_int else 0.0)
        dq_a = (ca.astype(np.float64) * sa)
        dq_b = (cb.astype(np.float64) * sb)
        err_a = float(np.sqrt(np.mean((dq_a - a_vals) ** 2))
                      / np.sqrt(np.mean(a_vals ** 2)))
        err_b = float(np.sqrt(np.mean((dq_b - b_vals) ** 2))
                      / np.sqrt(np.mean(b_vals ** 2)))
        secs, sink = gpu.i8_gemv(pa, pb, TP_ROWS, TP_K, TP_REPS)
        rec = rec_tp("int8_sdot", secs, sink)
        rec.update({"liveness_dot_rel_err": live_rel,
                    "int8_elem_rel_rms_a": err_a,
                    "int8_elem_rel_rms_b": err_b,
                    "scale_a": sa, "scale_b": sb})
        result_line("int8_grade", {"device": gpu.cx.device_name, **rec})


def main():
    print("ANYCHIP CARD 12 - PACKED-DOT V2", flush=True)
    lut_bytes = build_lut()
    n_dev = len(DEVICES)
    TOTAL[0] = n_dev * (15 + 8)
    for match in DEVICES:
        dev_rec = {"match": match, "decode_checks": [], "throughput": []}
        try:
            gpu = Gpu(match, lut_bytes)
            dev_rec["device"] = gpu.cx.device_name
            dev_rec["index"] = gpu.cx.device_index
            dev_rec["all_devices"] = [n for _i, n, _t in gpu.cx.devices]
            print(f"DEVICE {match!r} -> index {gpu.cx.device_index} "
                  f"{gpu.cx.device_name}", flush=True)
            result_line("device", {"match": match,
                                   "name": gpu.cx.device_name,
                                   "index": gpu.cx.device_index})
            decode_check_leg(gpu, dev_rec)
            throughput_leg(gpu, dev_rec)
            if match == "9070":
                tp = {r["variant"]: r["gelem_per_s"]
                      for r in dev_rec["throughput"]}
                best_packed = max(
                    (v, k) for k, v in tp.items() if k.startswith("v2_"))
                dev_rec["bar"] = {
                    "bar_fp32_batchA": BAR_FP32,
                    "v1_fp32_same_session": tp.get("v1_fp32"),
                    "best_packed_v2": {"variant": best_packed[1],
                                       "gelem_per_s": best_packed[0]},
                    "bar_cleared": best_packed[0] > BAR_FP32}
                result_line("bar", dev_rec["bar"])
        except Exception as exc:
            dev_rec["error"] = f"{type(exc).__name__}: {exc}"
            RESULTS["errors"].append(f"{match}: {dev_rec['error']}")
            result_line("device_error", dev_rec)
        RESULTS["devices"].append(dev_rec)
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-packeddot.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-PACKED-DOT-V2 DONE (status=done) ===", flush=True)


main()
