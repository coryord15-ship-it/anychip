"""Shader-engine topology from driver facts, never from a marketing name."""
from __future__ import annotations

TOPOLOGY_FIELDS = (
    "shader_engines",
    "shader_arrays_per_engine",
    "compute_units_per_shader_array",
    "enabled_cus",
    "topology_source",
)


def topology_from_mapping(raw):
    raw = raw or {}
    se = raw.get("shader_engines")
    sa = raw.get("shader_arrays_per_engine")
    cu_sa = raw.get("compute_units_per_shader_array") or raw.get("cu_per_simd_array")
    enabled = raw.get("enabled_cus")
    source = raw.get("topology_source") or raw.get("source")
    if se is None and sa is None and cu_sa is None and enabled is None:
        return None
    product = None
    if se is not None and sa is not None and cu_sa is not None:
        product = int(se) * int(sa) * int(cu_sa)
    return {
        "shader_engines": int(se) if se is not None else None,
        "shader_arrays_per_engine": int(sa) if sa is not None else None,
        "compute_units_per_shader_array": int(cu_sa) if cu_sa is not None else None,
        "enabled_cus": int(enabled) if enabled is not None else product,
        "product": product,
        "topology_source": source or "driver",
        "from_name": False,
    }


def parse_kfd_topology(props):
    props = props or {}

    def _int(key):
        value = props.get(key)
        if value is None or value == "":
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    array_count = _int("array_count")
    sa_per_se = _int("simd_arrays_per_engine")
    cu_per = _int("cu_per_simd_array")
    simd_count = _int("simd_count")
    simd_per_cu = _int("simd_per_cu")
    shader_engines = None
    if array_count is not None and sa_per_se:
        shader_engines = array_count // sa_per_se
    enabled = None
    if simd_count is not None and simd_per_cu:
        enabled = simd_count // simd_per_cu
    if shader_engines is None and enabled is None:
        return None
    return topology_from_mapping({
        "shader_engines": shader_engines,
        "shader_arrays_per_engine": sa_per_se,
        "compute_units_per_shader_array": cu_per,
        "enabled_cus": enabled,
        "topology_source": "kfd",
    })


def attach_topology(device, sighting):
    topo = topology_from_mapping(sighting)
    if not topo:
        return device
    current = device.get("topology")
    if current and current.get("topology_source") == "driver":
        return device
    device["topology"] = topo
    device["shader_engines"] = topo.get("shader_engines")
    device["shader_arrays_per_engine"] = topo.get("shader_arrays_per_engine")
    device["compute_units_per_shader_array"] = topo.get(
        "compute_units_per_shader_array")
    device["enabled_cus"] = topo.get("enabled_cus")
    device["topology_source"] = topo.get("topology_source")
    return device
