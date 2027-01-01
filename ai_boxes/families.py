"""Phase 11 AI-box battery families."""
from __future__ import annotations

FAMILIES = (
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

FAMILY_TITLES = {
    "unified_memory": "Real unified memory: GPU-usable vs advertised",
    "bandwidth_roofline": "Bandwidth roofline vs claimed; decode as % of bound",
    "prefill_vs_decode": "Prefill vs decode by model size, reported separately",
    "long_context_falloff": "Long-context falloff at 8K / 32K / 128K",
    "backend_shootout": "Backend shootout and wrong-kernel-pick findings",
    "npu_reality": "NPU reality check and exposure-gap report",
    "native_vs_emulated_formats": "Native vs emulated formats per box",
    "small_chassis_thermals": "Small-chassis 30-minute sustained thermals",
    "two_box_clustering": "Two-box clustering: pipeline vs tensor split",
    "sharing_the_box": "Sharing the box: concurrent users and the swap cliff",
    "perf_per_watt_idle": "Perf per watt and idle draw for 24/7 boxes",
    "non_chat_workloads": "Non-chat: image/video generation and game-dev",
}

BOXES = ("strix-halo", "dgx-spark", "apple-m4-max")

BOX_TITLES = {
    "strix-halo": "AMD Ryzen AI Halo / Strix Halo (Ryzen AI Max+ 395)",
    "dgx-spark": "NVIDIA DGX Spark (GB10)",
    "apple-m4-max": "Apple Silicon (M4 Max representative)",
}

# Dry-run timing table: fake seconds, not measurements.
FAKE_FAMILY_BASE_S = {name: 0.004 for name in FAMILIES}
FAKE_FAMILY_BASE_S["small_chassis_thermals"] = 0.008
FAKE_FAMILY_BASE_S["two_box_clustering"] = 0.007
FAKE_FAMILY_BASE_S["long_context_falloff"] = 0.006

DEEP_FAMILIES = frozenset({
    "long_context_falloff",
    "small_chassis_thermals",
    "two_box_clustering",
    "sharing_the_box",
})

FAMILY_CELLS = {
    "unified_memory": (
        ("advertised", 64, "capacity"),
        ("gpu_usable", 64, "capacity"),
        ("largest_load", 64, "model"),
    ),
    "bandwidth_roofline": (
        ("claimed_bw", 64, "gbs"),
        ("measured_bw", 64, "gbs"),
        ("decode_pct_bound", 64, "workload"),
    ),
    "prefill_vs_decode": (
        ("prefill", 64, "small"),
        ("decode", 64, "small"),
        ("prefill", 256, "medium"),
        ("decode", 256, "medium"),
        ("prefill", 1024, "large"),
        ("decode", 1024, "large"),
    ),
    "long_context_falloff": (
        ("decode", 8192, "kv"),
        ("decode", 32768, "kv"),
        ("decode", 131072, "kv"),
    ),
    "backend_shootout": (
        ("backend_a", 64, "shootout"),
        ("backend_b", 64, "shootout"),
        ("wrong_pick", 64, "kernel_pick"),
    ),
    "npu_reality": (
        ("what_runs", 64, "npu"),
        ("shipping_apps", 64, "exposure"),
    ),
    "native_vs_emulated_formats": (
        ("fp16", 64, "format"),
        ("bf16", 64, "format"),
        ("fp8", 64, "format"),
        ("int8", 64, "format"),
        ("int4", 64, "format"),
    ),
    "small_chassis_thermals": (
        ("power_mode", 64, "30min"),
        ("throttle_onset", 64, "sustained"),
    ),
    "two_box_clustering": (
        ("pipeline", 64, "split"),
        ("tensor", 64, "split"),
        ("scaling", 64, "efficiency"),
    ),
    "sharing_the_box": (
        ("concurrent", 64, "requests"),
        ("side_by_side", 64, "game_editor"),
        ("swap_cliff", 64, "memory"),
    ),
    "perf_per_watt_idle": (
        ("perf_w", 64, "load"),
        ("idle_draw", 64, "idle"),
    ),
    "non_chat_workloads": (
        ("image_gen", 64, "diffusion"),
        ("video_gen", 64, "diffusion"),
        ("shader_compile", 64, "gamedev"),
        ("asset_bake", 64, "gamedev"),
    ),
}

BACKENDS = {
    "strix-halo": ("rocm", "vulkan"),
    "dgx-spark": ("cuda",),
    "apple-m4-max": ("mlx", "llama.cpp-metal"),
}

NPU_FOR_BOX = {
    "strix-halo": "amd-xdna2",
    "dgx-spark": None,
    "apple-m4-max": "apple-ane",
}

CLUSTER_LINKS = {
    "strix-halo": ("usb4", "ethernet"),
    "dgx-spark": ("connectx-7", "ethernet"),
    "apple-m4-max": ("thunderbolt", "ethernet"),
}
