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
SKIP_SPV_B64 = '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'
# ==== AnyChip card 15: skipping 2:4 sparsity kernel vs dense fp32.
# Bar (pre-registered): >= 1.5x dense fp32 throughput at the measured
# 2:4 error (0.355) on the 9070 XT. Shapes: batch A (1024x4096x8)
# plus the T9 fence shapes. Correctness: single-row dot vs the fp64
# anchor over the masked values; masked error re-graded in-session.
import base64
import json
import math
import os
import struct

import numpy as np

GROUPS = 256
BAR = 1.5
SHAPES = [(1024, 4096, 8), (512, 8192, 8), (2048, 2048, 8),
          (256, 16384, 8), (4096, 1024, 8)]
RESULTS = {"job": "anychip-sparsity-skip-24", "bar_speedup": BAR,
           "shapes": [], "errors": []}
STEP = [0]
TOTAL = [0]


def progress(label):
    STEP[0] += 1
    print(f"PROGRESS label=sparsityskip done={STEP[0]} "
          f"total={TOTAL[0]} value={label}", flush=True)


def result_line(kind, rec):
    print("RESULT " + json.dumps({"kind": kind, **rec},
                                 separators=(",", ":")), flush=True)


def structured_mask_24(w):
    """Keep the 2 largest-|value| elements per group of 4 (card 7's
    rule). Returns (masked, kept_values, kept_idx) with kept in
    position order."""
    n = len(w)
    g = np.abs(w).reshape(-1, 4)
    order = np.argsort(g, axis=1)
    keep = np.zeros_like(g, dtype=bool)
    rows = np.arange(g.shape[0])
    keep[rows, order[:, 2]] = True
    keep[rows, order[:, 3]] = True
    w4 = w.reshape(-1, 4)
    masked = (w4 * keep).ravel()
    rows = np.arange(g.shape[0])
    first = np.argmax(keep, axis=1)
    keep2 = keep.copy()
    keep2[rows, first] = False
    second = np.argmax(keep2, axis=1)
    idx = np.stack([first, second], axis=1).astype(np.uint32)
    vals = np.stack([w4[rows, first], w4[rows, second]], axis=1)
    return masked, vals, idx


def pack_idx(idx):
    per = idx[:, 0] | (idx[:, 1] << 2)
    pad = (-len(per)) % 8
    if pad:
        per = np.concatenate([per, np.zeros(pad, np.uint32)])
    w = per.reshape(-1, 8).astype(np.uint32)
    word = np.zeros(len(w), np.uint32)
    for j in range(8):
        word |= w[:, j] << (4 * j)
    return word.tobytes()


class Gpu:
    def __init__(self, match):
        self.cx = Compute(match)
        self.dense_pipe, _ = self.cx.make_pipeline(
            base64.b64decode(GEMV_SPV_B64), 16)
        self.skip_pipe, _ = self.cx.make_pipeline(
            base64.b64decode(SKIP_SPV_B64), 12, n_buffers=4)

    def _buf(self, data):
        b = self.cx.make_buffer(max(len(data), 4))
        b.write(data)
        return b

    def dense(self, a_bytes, b_bytes, rows, k, reps):
        cx = self.cx
        ba, bb = self._buf(a_bytes), self._buf(b_bytes)
        bo = cx.make_buffer(GROUPS * 4)
        cx.bind(self.dense_pipe, [ba, bb, bo])
        cx.run(self.dense_pipe, struct.pack("<IIII", 5, rows, k, 1),
               GROUPS)
        secs = cx.run(self.dense_pipe,
                      struct.pack("<IIII", 5, rows, k, reps), GROUPS)
        sink = math.fsum(struct.unpack(f"<{GROUPS}f",
                                       bo.read(GROUPS * 4)))
        return secs, sink

    def skip(self, v_bytes, i_bytes, b_bytes, rows, k, reps):
        cx = self.cx
        bv, bi, bb = (self._buf(v_bytes), self._buf(i_bytes),
                      self._buf(b_bytes))
        bo = cx.make_buffer(GROUPS * 4)
        cx.bind(self.skip_pipe, [bv, bi, bb, bo])
        cx.run(self.skip_pipe, struct.pack("<III", rows, k, 1), GROUPS)
        secs = cx.run(self.skip_pipe,
                      struct.pack("<III", rows, k, reps), GROUPS)
        sink = math.fsum(struct.unpack(f"<{GROUPS}f",
                                       bo.read(GROUPS * 4)))
        return secs, sink


def main():
    print("ANYCHIP CARD 15 - SKIPPING 2:4 SPARSITY KERNEL", flush=True)
    gpu = Gpu("9070")
    RESULTS["device"] = gpu.cx.device_name
    print(f"DEVICE -> index {gpu.cx.device_index} {gpu.cx.device_name}",
          flush=True)
    TOTAL[0] = 1 + len(SHAPES) * 2
    # correctness: rows=1 dot vs fp64 anchor over masked values
    rng = np.random.default_rng(99)
    a1 = rng.standard_normal(4096) * 0.05
    b1 = rng.standard_normal(4096) * 0.3
    m1, v1, i1 = structured_mask_24(a1)
    _s, sink = gpu.skip(v1.astype(np.float32).tobytes(), pack_idx(i1),
                        b1.astype(np.float32).tobytes(), 1, 4096, 1)
    anchor = float(np.dot(m1, b1))
    rel = abs(sink - anchor) / abs(anchor) if anchor else 0.0
    err24 = float(np.sqrt(np.mean((m1 - a1) ** 2))
                  / np.sqrt(np.mean(a1 ** 2)))
    RESULTS["correctness"] = {"dot_rel_err": rel,
                              "masked_elem_rel_rms": err24}
    result_line("correctness", RESULTS["correctness"])
    progress("correctness")
    for rows, k, reps in SHAPES:
        rng = np.random.default_rng(4242)
        a = rng.standard_normal(rows * k) * 0.05
        b = rng.standard_normal(k) * 0.3
        b_bytes = b.astype(np.float32).tobytes()
        secs_d, sink_d = gpu.dense(a.astype(np.float32).tobytes(),
                                   b_bytes, rows, k, reps)
        tp_d = rows * k * reps / secs_d / 1e9
        result_line("throughput", {"variant": "dense_fp32",
                                   "rows": rows, "k": k,
                                   "gelem_per_s": tp_d, "sink": sink_d})
        progress(f"dense-{rows}x{k}")
        masked, vals, idx = structured_mask_24(a)
        secs_s, sink_s = gpu.skip(vals.astype(np.float32).tobytes(),
                                  pack_idx(idx), b_bytes, rows, k,
                                  reps)
        tp_s = rows * k * reps / secs_s / 1e9
        rec = {"rows": rows, "k": k, "reps": reps,
               "dense_gelem_s": tp_d, "skip24_gelem_s": tp_s,
               "speedup": tp_s / tp_d,
               "bar_cleared": (tp_s / tp_d) >= BAR,
               "dense_sink": sink_d, "skip_sink": sink_s,
               "masked_elem_rel_rms": float(
                   np.sqrt(np.mean((masked - a) ** 2))
                   / np.sqrt(np.mean(a ** 2)))}
        RESULTS["shapes"].append(rec)
        result_line("shape", rec)
        progress(f"skip-{rows}x{k}")
    main_shape = RESULTS["shapes"][0]
    RESULTS["verdict"] = {
        "shape": "1024x4096x8 (batch A)",
        "speedup": main_shape["speedup"],
        "bar": BAR, "bar_cleared": main_shape["bar_cleared"]}
    try:
        agent_dir = os.path.dirname(os.path.dirname(os.getcwd()))
        rpath = os.path.join(agent_dir, "anychip-results-sparsityskip.json")
        with open(rpath, "w", encoding="utf-8") as fh:
            json.dump(RESULTS, fh)
        print("RESULTS_FILE_WRITTEN " + rpath, flush=True)
    except Exception as exc:
        print(f"RESULTS_FILE_WRITE_FAILED: {type(exc).__name__}: {exc}",
              flush=True)
    print("=== ANYCHIP-SPARSITY-SKIP-24 DONE (status=done) ===",
          flush=True)


main()
