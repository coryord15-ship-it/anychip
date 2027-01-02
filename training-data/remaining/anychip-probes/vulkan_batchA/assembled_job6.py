# AnyChip card 6 - assembled job body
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

SPLITACC_SPV_B64 = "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"
GEMV_SPV_B64 = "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"
# ==== AnyChip card 6: GPU split-fp32 (3xBF16) + accumulation check.
# Runs on the RX 9070 XT (verified by enumerated name).
# Legs:
#  1. split3 correctness: one long dot, weights split into 3 bf16 pieces,
#     three fp32 partial streams in shader; graded vs the fp64 anchor on
#     the original weights and on the reconstructed weights.
#  2. split3 throughput: batched dot 1024x4096x8, vs the fp32 gemv path
#     from batch A at the same shape.
#  3. accumulation: fp16-valued inputs, k=65536 sequential dots, fp32
#     accumulator vs fp16-rounded accumulator in shader; fp64 anchor on
#     the host over the same inputs (batch 1's CPU design, on GPU).
import base64
import json
import math
import os
import struct

import numpy as np

RESULTS = {"job": "anychip-gpu-split-accum-9070", "device": {},
           "split": {}, "accum": {}, "errors": []}
STEP = [0]
TOTAL = 5


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=splitacc done={STEP[0]} total={TOTAL} "
          f"value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def bf16_round(x):
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def split3(w):
    w0 = bf16_round(w)
    w1 = bf16_round(w - w0)
    w2 = bf16_round(w - w0 - w1)
    return w0, w1, w2


class Gpu:
    def __init__(self, split_spv, gemv_spv):
        self.cx = Compute("9070")
        self.split_pipe, _ = self.cx.make_pipeline(split_spv, 16, n_buffers=5)
        self.gemv_pipe, _ = self.cx.make_pipeline(gemv_spv, 16, n_buffers=3)

    def buf(self, arr):
        b = self.cx.make_buffer(max(arr.nbytes, 4))
        b.write(arr.astype(np.float32).tobytes())
        return b

    def run_split(self, mode, bufs, push, groups, out_floats):
        out = self.cx.make_buffer(max(out_floats * 4, 4))
        self.cx.bind(self.split_pipe, bufs + [out])
        secs = self.cx.run(self.split_pipe, push, groups)
        raw = out.read(out_floats * 4)
        return secs, list(struct.unpack(f"<{out_floats}f", raw))

    def run_gemv_fp32(self, a, b, rows, k, reps, groups=256):
        ba = self.cx.make_buffer(max(a.nbytes, 4))
        ba.write(a.astype(np.float32).tobytes())
        bb = self.cx.make_buffer(max(b.nbytes, 4))
        bb.write(b.astype(np.float32).tobytes())
        out = self.cx.make_buffer(groups * 4)
        self.cx.bind(self.gemv_pipe, [ba, bb, out])
        push = struct.pack("<IIII", 5, rows, k, 1)
        self.cx.run(self.gemv_pipe, push, groups)
        push = struct.pack("<IIII", 5, rows, k, reps)
        return self.cx.run(self.gemv_pipe, push, groups)


def main():
    print("ANYCHIP CARD 6 - GPU SPLIT-FP32 + ACCUMULATION (9070 XT)",
          flush=True)
    split_spv = base64.b64decode(SPLITACC_SPV_B64)
    gemv_spv = base64.b64decode(GEMV_SPV_B64)
    gpu = Gpu(split_spv, gemv_spv)
    cx = gpu.cx
    for idx, name, dtype in cx.devices:
        print(f"DEVICE {idx}: {name} (type {dtype})", flush=True)
    print(f"SELECTED index={cx.device_index} name={cx.device_name}",
          flush=True)
    RESULTS["device"] = {"index": cx.device_index, "name": cx.device_name,
                         "all": [n for _i, n, _t in cx.devices]}
    rng = np.random.default_rng(20261226)

    # ---- leg 1: split correctness on one long dot
    k = 8192
    w = (rng.standard_normal(k) * 0.05).astype(np.float32)
    a = rng.standard_normal(k).astype(np.float32)
    w0, w1, w2 = split3(w)
    recon = (w0.astype(np.float64) + w1.astype(np.float64)
             + w2.astype(np.float64))
    anchor_orig = float(np.dot(a.astype(np.float64), w.astype(np.float64)))
    anchor_recon = float(np.dot(a.astype(np.float64), recon))
    repr_rel = float(np.sqrt(np.mean((recon - w.astype(np.float64)) ** 2))
                     / np.sqrt(np.mean(w.astype(np.float64) ** 2)))
    bufs = [gpu.buf(w0), gpu.buf(w1), gpu.buf(w2), gpu.buf(a)]
    _s, partials = gpu.run_split(3, bufs, struct.pack("<IIII", 3, 1, k, 1),
                                 32, 96)
    gpu_total = math.fsum(partials)
    rec = {"k": k, "repr_rel_rms_fp64": repr_rel,
           "gpu_dot": gpu_total, "anchor_original": anchor_orig,
           "anchor_reconstructed": anchor_recon,
           "err_vs_original": abs(gpu_total - anchor_orig) / abs(anchor_orig),
           "err_vs_reconstructed": (abs(gpu_total - anchor_recon)
                                    / abs(anchor_recon))}
    RESULTS["split"]["correctness"] = rec
    result_line("split_correctness", rec)
    progress("split-correctness")

    # ---- leg 2: split throughput vs fp32 at batch A's shape
    rows, kk, reps = 1024, 4096, 8
    W = (rng.standard_normal(rows * kk) * 0.05).astype(np.float32)
    B = (rng.standard_normal(kk) * 0.3).astype(np.float32)
    W0, W1, W2 = split3(W)
    bufs = [gpu.buf(W0), gpu.buf(W1), gpu.buf(W2), gpu.buf(B)]
    gpu.run_split(0, bufs, struct.pack("<IIII", 0, rows, kk, 1), 256, 256)
    secs_split, _ = gpu.run_split(
        0, bufs, struct.pack("<IIII", 0, rows, kk, reps), 256, 256)
    secs_fp32 = gpu.run_gemv_fp32(W, B, rows, kk, reps)
    elems = rows * kk * reps
    rec = {"rows": rows, "k": kk, "reps": reps,
           "split3_gelem_s": elems / secs_split / 1e9,
           "fp32_gelem_s": elems / secs_fp32 / 1e9,
           "split3_seconds": secs_split, "fp32_seconds": secs_fp32,
           "note": "split components travel as three fp32 streams in this "
                   "harness (bandwidth artifact); the compute shape - 3 "
                   "partial streams, fp32 accumulators - is the measured "
                   "quantity"}
    RESULTS["split"]["throughput"] = rec
    result_line("split_throughput", rec)
    progress("split-throughput")

    # ---- leg 3: accumulation precision over long sequential dots
    trials, ka = 8, 65536
    A = rng.standard_normal((trials, ka)).astype(np.float16)
    Bm = rng.standard_normal((trials, ka)).astype(np.float16)
    A32 = A.astype(np.float32)
    B32 = Bm.astype(np.float32)
    anchors = [float(np.dot(A[t].astype(np.float64),
                            Bm[t].astype(np.float64)))
               for t in range(trials)]
    ba = gpu.buf(A32.ravel())
    bb = gpu.buf(B32.ravel())
    dummy = gpu.buf(np.zeros(4, np.float32))
    outbuf = cx.make_buffer(trials * 4)
    cx.bind(gpu.split_pipe, [ba, bb, dummy, dummy, outbuf])
    push = struct.pack("<IIII", 1, trials, ka, 1)
    cx.run(gpu.split_pipe, push, trials)
    acc32 = list(struct.unpack(f"<{trials}f", outbuf.read(trials * 4)))
    progress("acc-fp32")
    push = struct.pack("<IIII", 2, trials, ka, 1)
    cx.run(gpu.split_pipe, push, trials)
    acc16 = list(struct.unpack(f"<{trials}f", outbuf.read(trials * 4)))
    progress("acc-fp16")

    def rel_stats(vals):
        diffs = [vals[t] - anchors[t] for t in range(trials)]
        num = math.sqrt(sum(d * d for d in diffs) / trials)
        den = math.sqrt(sum(x * x for x in anchors) / trials)
        return {"dot_rel_rms": num / den,
                "worst_rel_err": max(abs(diffs[t]) / abs(anchors[t])
                                     for t in range(trials)),
                "values": vals}

    rec = {"trials": trials, "k": ka,
           "acc_fp32": rel_stats(acc32), "acc_fp16": rel_stats(acc16),
           "anchors": anchors,
           "note": "inputs rounded to fp16; products exact in fp32; "
                   "acc16 rounds the accumulator to fp16 after every add "
                   "(bit-manipulation roundF16 path); sequential order, thread 0 per "
                   "workgroup - batch 1's CPU design on GPU"}
    RESULTS["accum"] = rec
    result_line("accum", {k2: v for k2, v in rec.items()
                          if k2 not in ("anchors",)})
    progress("accum-done")

    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-splitacc.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    blob = json.dumps(RESULTS, separators=(",", ":")).encode()
    print("RESULTS_JSON_B64_BEGIN", flush=True)
    b64 = base64.b64encode(blob).decode()
    for i in range(0, len(b64), 1000):
        print(b64[i:i + 1000], flush=True)
    print("RESULTS_JSON_B64_END", flush=True)
    print("=== ANYCHIP-GPU-SPLIT-ACCUM-9070 DONE (status=done) ===",
          flush=True)


main()
