# AnyChip card 8 - assembled job body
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
# ==== AnyChip card 8: cross-processor split matrix (paper test T4).
# One fixed task - batched fp32 dot, rows=1024, k=4096, reps=2 - forced
# onto every subset of the roster {CPU, 9070 XT, 5700 XT, iGPU}: 4
# singles, 6 pairs, 4 triples, the full set. Row-split: each member
# dots its share of rows against the full B vector.
# Per subset we measure: per-member compute time, distribution cost
# (buffer create+upload of the A share and B per GPU member), gather
# cost (sink readback), and two totals - a concurrent model (slowest
# member + joints) and a serial bound (sum + joints). Correctness:
# the combined sink is checked against the fp64 anchor (reps x anchor).
# The Qwen4 decode slice from T4's design is NOT run: it would need a
# loaded model server, and LM Studio stays untouched by house rule.
import base64
import itertools
import json
import math
import os
import struct
import time

import numpy as np

ROWS, K, REPS = 1024, 4096, 2
GROUPS = 256
RESULTS = {"job": "anychip-crossproc-split-matrix",
           "task": {"rows": ROWS, "k": K, "reps": REPS, "fmt": "fp32"},
           "devices": {}, "legs": [], "errors": []}
STEP = [0]
TOTAL = 15


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=splitmatrix done={STEP[0]} total={TOTAL} "
          f"value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


class GpuMember:
    def __init__(self, match, spv):
        self.cx = Compute(match)
        self.pipe, _ = self.cx.make_pipeline(spv, 16)
        self.name = self.cx.device_name

    def run_share(self, a_share, b, rows):
        """Returns (compute_s, distribute_s, gather_s, sink)."""
        cx = self.cx
        t0 = time.perf_counter()
        ba = cx.make_buffer(max(a_share.nbytes, 4))
        ba.write(a_share.tobytes())
        bb = cx.make_buffer(max(b.nbytes, 4))
        bb.write(b.tobytes())
        bo = cx.make_buffer(GROUPS * 4)
        cx.bind(self.pipe, [ba, bb, bo])
        t1 = time.perf_counter()
        cx.run(self.pipe, struct.pack("<IIII", 5, rows, K, 1), GROUPS)
        secs = cx.run(self.pipe, struct.pack("<IIII", 5, rows, K, REPS),
                      GROUPS)
        t2 = time.perf_counter()
        raw = bo.read(GROUPS * 4)
        t3 = time.perf_counter()
        sink = math.fsum(struct.unpack(f"<{GROUPS}f", raw))
        return secs, (t1 - t0), (t3 - t2), sink


def main():
    print("ANYCHIP CARD 8 - CROSS-PROCESSOR SPLIT MATRIX", flush=True)
    gemv_spv = base64.b64decode(GEMV_SPV_B64)
    rng = np.random.default_rng(99)
    A = (rng.standard_normal((ROWS, K)) * 0.05).astype(np.float32)
    B = (rng.standard_normal(K) * 0.3).astype(np.float32)
    anchor1 = float(np.dot(A.astype(np.float64), B.astype(np.float64)).sum())
    anchor = anchor1 * REPS
    print(f"ANCHOR fp64 (reps={REPS}): {anchor}", flush=True)

    members = {}
    try:
        members["cpu"] = {"kind": "cpu", "name": "Ryzen 9 9900X3D (numpy)"}
    except Exception as exc:
        RESULTS["errors"].append(f"cpu: {exc}")
    for key, match in (("9070", "9070"), ("5700", "5700"),
                       ("igpu", "Graphics")):
        try:
            gm = GpuMember(match, gemv_spv)
            members[key] = {"kind": "gpu", "name": gm.name, "gpu": gm}
            print(f"MEMBER {key}: {gm.name} index={gm.cx.device_index}",
                  flush=True)
        except Exception as exc:
            RESULTS["errors"].append(f"{key}: {type(exc).__name__}: {exc}")
            print(f"MEMBER {key} FAILED: {exc}", flush=True)
    RESULTS["devices"] = {k: v["name"] for k, v in members.items()}
    keys = [k for k in ("cpu", "9070", "5700", "igpu") if k in members]

    subsets = []
    for r in (1, 2, 3, 4):
        subsets.extend(itertools.combinations(keys, r))
    elems_total = ROWS * K * REPS
    for subset in subsets:
        label = "+".join(subset)
        try:
            bounds = np.linspace(0, ROWS, len(subset) + 1).astype(int)
            per_member = []
            sink_total = 0.0
            joint = 0.0
            for mi, key in enumerate(subset):
                r0, r1 = int(bounds[mi]), int(bounds[mi + 1])
                share = A[r0:r1]
                m = members[key]
                if m["kind"] == "cpu":
                    t0 = time.perf_counter()
                    s = float(np.dot(share.astype(np.float32), B).sum())
                    # fp32 numpy sink is per-rep; scale to REPS like GPU
                    comp = time.perf_counter() - t0
                    # numpy did 1 rep; run remaining reps for timing honesty
                    t0 = time.perf_counter()
                    for _ in range(REPS - 1):
                        s += float(np.dot(share.astype(np.float32), B).sum())
                    comp += time.perf_counter() - t0
                    per_member.append({"member": key, "rows": r1 - r0,
                                       "compute_s": comp, "distribute_s": 0.0,
                                       "gather_s": 0.0})
                    sink_total += s
                else:
                    secs, dist, gath, sink = m["gpu"].run_share(
                        share, B, r1 - r0)
                    per_member.append({"member": key, "rows": r1 - r0,
                                       "compute_s": secs,
                                       "distribute_s": dist,
                                       "gather_s": gath})
                    joint += dist + gath
                    sink_total += sink
            comp_max = max(p["compute_s"] for p in per_member)
            comp_sum = sum(p["compute_s"] for p in per_member)
            t_conc = comp_max + joint
            t_ser = comp_sum + joint
            rec = {"subset": label, "members": list(subset),
                   "per_member": per_member,
                   "joint_s": joint,
                   "concurrent_s": t_conc, "serial_s": t_ser,
                   "gelem_concurrent": elems_total / t_conc / 1e9,
                   "gelem_serial": elems_total / t_ser / 1e9,
                   "sink": sink_total,
                   "sink_rel_err_vs_anchor": abs(sink_total - anchor)
                   / abs(anchor)}
            RESULTS["legs"].append(rec)
            result_line("leg", {"subset": label,
                                "gelem_concurrent": rec["gelem_concurrent"],
                                "joint_s": joint,
                                "sink_rel_err": rec["sink_rel_err_vs_anchor"]})
        except Exception as exc:
            RESULTS["errors"].append(f"{label}: {type(exc).__name__}: {exc}")
            result_line("leg_error", {"subset": label, "error": str(exc)})
        progress(label)

    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-crossproc.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-CROSSPROC-SPLIT-MATRIX DONE (status=done) ===",
          flush=True)


main()
