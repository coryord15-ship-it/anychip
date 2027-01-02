"""Map --device to a torch index and pin visibility before torch init."""
from __future__ import annotations

import os


def _norm(value):
    return str(value or "").strip().lower()


def resolve_run_device(device_id=None, *, fixtures=None, inventory=None):
    """Return the inventory record for the chosen device, or None."""
    from inventory.collect import collect_inventory
    from inventory.select import find_device, resolve_selection

    report = inventory or collect_inventory(fixtures=fixtures)
    if device_id:
        found = find_device(report, device_id)
        if found is None:
            raise ValueError(f"unknown device {device_id!r}")
        return found
    selection = resolve_selection(report, device_class="dgpu")
    selected = selection.get("selected") or []
    if selected:
        return selected[0]
    gpus = [
        d for d in (report.get("devices") or [])
        if d.get("class") in ("dgpu", "igpu", "soc-unified")
    ]
    return gpus[0] if gpus else None


def torch_index_for(device, agents=None):
    """Pick a HIP/CUDA index from inventory, then cross-check ROCm agents."""
    if not device:
        return 0
    hip = device.get("hip_index")
    pci = _norm(device.get("pci"))
    arch = _norm(device.get("arch"))
    if agents:
        for i, agent in enumerate(agents):
            agent_pci = _norm(agent.get("pci"))
            agent_arch = _norm(agent.get("arch"))
            if pci and agent_pci and pci == agent_pci:
                return i
            if hip is not None and i == int(hip):
                if not arch or not agent_arch or arch == agent_arch:
                    return i
    if hip is not None:
        return int(hip)
    return 0


def list_rocm_agents():
    try:
        from adapters.rocm import RocmAdapter
        listing = RocmAdapter().enumerate_devices()
        return listing.get("devices") or []
    except Exception:
        return []


def pin_selected_device(device, *, agents=None, env=None):
    """Set HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES before torch init."""
    env = os.environ if env is None else env
    agents = list_rocm_agents() if agents is None else agents
    index = torch_index_for(device, agents=agents)
    vendor = _norm((device or {}).get("vendor"))
    already = env.get("HIP_VISIBLE_DEVICES") or env.get("CUDA_VISIBLE_DEVICES")
    # Pin only when the caller has not already restricted visibility.
    if not already:
        if vendor in ("nvidia",):
            env["CUDA_VISIBLE_DEVICES"] = str(index)
        else:
            env["HIP_VISIBLE_DEVICES"] = str(index)
            env["CUDA_VISIBLE_DEVICES"] = str(index)
    visible = env.get("HIP_VISIBLE_DEVICES") or env.get("CUDA_VISIBLE_DEVICES")
    torch_index = 0 if visible is not None and "," not in str(visible) else index
    return {
        "inventory_id": (device or {}).get("stable_id"),
        "alias_arch": (device or {}).get("arch"),
        "pci": (device or {}).get("pci"),
        "hip_index": index,
        "torch_index": torch_index,
        "visible": visible,
        "name": (device or {}).get("name"),
        "class": (device or {}).get("class"),
    }
