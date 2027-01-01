"""Per-class probe families. A family runs only when it applies."""
from __future__ import annotations

CPU_FAMILIES = (
    "insn_lat", "cache_lat", "membw", "c2c_lat", "avx512_cost",
    "boost_wake", "mitigation_cost",
)
GPU_FAMILIES = (
    "graphics_pipeline", "frame_time", "ray_tracing", "video_codec",
    "fp64_math", "memory_model",
)
PLATFORM_FAMILIES = (
    "pcie_dma", "nvme_usb4", "power_transients", "thermals",
    "error_recovery", "perf_per_watt",
)
NPU_FAMILIES = ("npu_detect",)
INTERFERENCE_FAMILY = "interference"
AI_FAMILIES = (
    "rank_flip_block_scale", "floor_ceiling_census", "scale_statistics",
    "accumulator_autopsy", "lane_schism", "pick_atlas", "role_grading",
)
AI_BOX_FAMILIES = (
    "unified_memory",
    "bandwidth_roofline",
    "prefill_vs_decode",
    "long_context_falloff",
    "backend_shootout",
    "npu_reality",
    "native_vs_emulated_formats",
    "small_chassis_thermals",
    "two_box_clustering",
    "sharing_the_box",
    "perf_per_watt_idle",
    "non_chat_workloads",
)


def families_for(device):
    """Families that apply to this device class / ISA."""
    klass = (device or {}).get("class")
    status = (device or {}).get("status")
    if status in ("disabled", "passthrough", "driver-missing"):
        return []
    if klass == "cpu":
        return list(CPU_FAMILIES) + ["membw"]
    if klass in ("igpu", "dgpu"):
        return list(GPU_FAMILIES) + list(AI_FAMILIES) + [
            "pcie_dma", "power_transients", "thermals", "perf_per_watt",
        ]
    if klass == "soc-unified":
        return list(GPU_FAMILIES) + list(AI_FAMILIES) + list(AI_BOX_FAMILIES) + [
            "power_transients", "thermals", "perf_per_watt", "membw",
        ]
    if klass == "npu":
        return list(NPU_FAMILIES)
    return ["detect"]


def family_applies(device, family):
    return family in families_for(device)
