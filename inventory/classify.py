"""Classify compute devices from topology and memory, never from names.

iGPU vs dGPU uses ROCm/KFD properties, PCI topology, memory type, APU
flags, and Vulkan device type. Marketing name strings are ignored.
"""
from __future__ import annotations

from inventory.silicon import is_apu_silicon, is_unified_apu_silicon

CLASSES = ("cpu", "igpu", "dgpu", "npu", "soc-unified", "other")
STATUSES = (
    "available",
    "driver-missing",
    "disabled",
    "passthrough",
    "unsupported",
)
NPU_DRIVERS = ("amdxdna", "intel_vpu", "intel_npu", "ane")
PASSTHROUGH_DRIVERS = ("vfio-pci", "vfio_pci", "pci-stub")
INTEGRATED_VK = (
    "integrated_gpu",
    "physical_device_type_integrated_gpu",
    "vk_physical_device_type_integrated_gpu",
)
DISCRETE_VK = (
    "discrete_gpu",
    "physical_device_type_discrete_gpu",
    "vk_physical_device_type_discrete_gpu",
)


def _norm(value):
    if value is None:
        return None
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def _truthy(value):
    if value is True:
        return True
    if value is False or value is None:
        return False
    text = str(value).strip().lower()
    return text in ("1", "true", "yes", "y", "apu", "integrated")


def classify_status(signals):
    """Return a recorded status. Never BLOCKED."""
    signals = signals or {}
    driver = _norm(signals.get("driver") or signals.get("driver_name"))
    if signals.get("passthrough") or driver in PASSTHROUGH_DRIVERS:
        return "passthrough", "device bound to a VFIO/passthrough driver"
    if signals.get("disabled") or signals.get("enabled") is False:
        return "disabled", "device present but disabled in firmware or OS"
    if signals.get("unsupported"):
        return "unsupported", signals.get("unsupported_reason") or (
            "device class is detected; runs are not implemented")
    if signals.get("driver_missing") or (
            signals.get("hardware_present") and not driver
            and signals.get("kind") != "cpu"):
        return "driver-missing", "hardware present; driver not bound"
    return "available", None


def classify_device(signals):
    """Return (class, evidence list). Name strings are not consulted."""
    signals = dict(signals or {})
    evidence = []
    kind = _norm(signals.get("kind") or signals.get("adapter_kind"))
    driver = _norm(signals.get("driver") or signals.get("driver_name"))
    npu_driver = _norm(signals.get("npu_driver"))
    vk = _norm(signals.get("vulkan_device_type"))
    memory = _norm(signals.get("memory_kind") or signals.get("memory_type"))
    unified = _truthy(signals.get("unified_memory")) or memory == "unified"
    apu = _truthy(signals.get("kfd_apu") or signals.get("apu"))
    integrated = _truthy(signals.get("pci_integrated") or signals.get("integrated"))
    dedicated = memory in ("dedicated", "vram", "discrete")
    shared = memory in ("shared", "gtt", "system")
    pci_discrete = _truthy(signals.get("pci_discrete"))
    if is_apu_silicon({"arch": signals.get("arch"),
                       "vendor_id": signals.get("vendor_id"),
                       "device_id": signals.get("device_id")}):
        apu = True
    if is_unified_apu_silicon({"arch": signals.get("arch"),
                               "vendor_id": signals.get("vendor_id"),
                               "device_id": signals.get("device_id")}):
        unified = True

    if kind == "cpu" or signals.get("cpu_package") is not None:
        evidence.append("cpu package/CCD identity")
        return "cpu", evidence

    if (kind == "npu" or npu_driver in NPU_DRIVERS
            or driver in NPU_DRIVERS
            or _truthy(signals.get("npu"))):
        evidence.append(
            f"npu driver/kind ({npu_driver or driver or kind or 'npu'})")
        return "npu", evidence

    if unified or kind == "soc-unified" or _truthy(signals.get("soc_unified")):
        evidence.append("unified/shared SoC memory (not dedicated VRAM)")
        return "soc-unified", evidence

    # GPU path: topology and memory only.
    igpu_votes = []
    dgpu_votes = []
    if vk in INTEGRATED_VK:
        igpu_votes.append(f"vulkan device type {vk}")
    if vk in DISCRETE_VK:
        dgpu_votes.append(f"vulkan device type {vk}")
    if apu:
        igpu_votes.append("KFD/APU integrated flag")
    if integrated:
        igpu_votes.append("PCI topology marks the function integrated")
    if shared:
        igpu_votes.append("memory kind shared/GTT")
    if dedicated:
        dgpu_votes.append("memory kind dedicated VRAM")
    # boot_vga is recorded, but it does not vote. boot_vga=0 only means
    # this function is not the firmware console; boot_vga=1 can still be
    # a discrete card. Dedicated memory and topology decide the class.
    if pci_discrete and dedicated and not apu and not integrated:
        dgpu_votes.append("PCI topology marks the function discrete")
    kfd_local = signals.get("kfd_local_mem_size")
    kfd_system = signals.get("uses_system_memory")
    if _truthy(kfd_system) and not dedicated:
        igpu_votes.append("KFD node uses system memory")
    if kfd_local == 0 and (apu or integrated or shared):
        igpu_votes.append("KFD local_mem_size is 0 with integrated signals")

    if igpu_votes and not dgpu_votes:
        evidence.extend(igpu_votes)
        return "igpu", evidence
    if dgpu_votes and not igpu_votes:
        evidence.extend(dgpu_votes)
        return "dgpu", evidence
    if igpu_votes and dgpu_votes:
        # Dedicated VRAM on a discrete PCI function wins over a shared
        # marketing name; conflicting topology is recorded, class follows
        # the stronger discrete signal when dedicated memory is present.
        if dedicated and not apu and not integrated and not shared:
            evidence.extend(dgpu_votes)
            evidence.append("conflict: " + "; ".join(igpu_votes))
            return "dgpu", evidence
        evidence.extend(igpu_votes)
        evidence.append("conflict: " + "; ".join(dgpu_votes))
        return "igpu", evidence

    if kind in ("gpu", "igpu", "dgpu"):
        evidence.append(
            "GPU without integrated/discrete topology signals; "
            "name string is not used")
        return "other", evidence
    evidence.append("no class signals beyond kind")
    return "other", evidence


def class_matches(device_class, wanted):
    """True when --class <wanted> selects this device class."""
    if not wanted:
        return True
    wanted = _norm(wanted).replace("_", "-")
    device_class = _norm(device_class).replace("_", "-")
    if wanted in ("gpu", "gpus"):
        return device_class in ("igpu", "dgpu", "soc-unified")
    if wanted in ("igpu", "dgpu", "npu", "cpu", "other"):
        return device_class == wanted
    if wanted in ("soc-unified", "soc", "unified"):
        return device_class == "soc-unified"
    return device_class == wanted
