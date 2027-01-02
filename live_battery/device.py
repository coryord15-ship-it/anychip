"""Map --device to a torch index and pin visibility before torch init."""
from __future__ import annotations

import json
import os
import subprocess
import sys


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


def _pci_key(value):
    text = _norm(value)
    if not text:
        return ""
    if text.count(":") == 1:
        return "0000:" + text
    return text


def _name_key(value):
    return " ".join(_norm(value).replace("amd ", "").split())


def names_match(left, right):
    a = _name_key(left)
    b = _name_key(right)
    if not a or not b:
        return False
    return a == b or a in b or b in a


def _arch_key(value):
    text = _norm(value)
    return text.split(":", 1)[0] if text else ""


def torch_index_for(device, agents=None):
    """Pick a HIP/CUDA index by PCI bus id, then by device name.

    A chosen device is never mapped to index 0 just because no match
    was found.
    """
    if not device:
        return 0
    pci = _pci_key(device.get("pci"))
    name = device.get("name")
    agents = list(agents or [])
    if pci:
        for i, agent in enumerate(agents):
            if _pci_key(agent.get("pci")) == pci:
                return i
    if name:
        matched = [
            i for i, agent in enumerate(agents)
            if names_match(name, agent.get("name"))
        ]
        if len(matched) == 1:
            return matched[0]
        if len(matched) > 1:
            raise ValueError(
                f"device name {name!r} matches more than one torch/HIP device")
    arch = _arch_key(device.get("arch"))
    if arch:
        matched = [
            i for i, agent in enumerate(agents)
            if _arch_key(agent.get("arch")) == arch
        ]
        if len(matched) == 1:
            return matched[0]
        if len(matched) > 1:
            raise ValueError(
                f"device arch {arch!r} matches more than one torch/HIP device")
    hip = device.get("hip_index")
    if hip is not None and agents:
        index = int(hip)
        if 0 <= index < len(agents):
            agent = agents[index]
            agent_pci = _pci_key(agent.get("pci"))
            if pci and agent_pci and agent_pci != pci:
                raise ValueError(
                    f"HIP index {index} PCI {agent_pci} does not match "
                    f"chosen device PCI {pci}")
            if name and agent.get("name") and not names_match(name, agent.get("name")):
                raise ValueError(
                    f"HIP index {index} name {agent.get('name')!r} does not "
                    f"match chosen device {name!r}")
            return index
    if hip is not None and not agents:
        # Inventory already cross-checked this HIP index against PCI.
        return int(hip)
    raise ValueError(
        "cannot map chosen device to a torch/HIP index by PCI bus id or name: "
        f"pci={device.get('pci')!r} name={device.get('name')!r}")


def torch_device_identity(torch_mod, index):
    """Return the visible torch device name and PCI bus id when present."""
    cuda = getattr(torch_mod, "cuda", None)
    name = None
    pci = None
    if cuda is None:
        return {"name": None, "pci": None}
    try:
        props = cuda.get_device_properties(int(index))
    except Exception:
        props = None
    if props is not None:
        name = getattr(props, "name", None)
        pci = (
            getattr(props, "pci_bus_id", None)
            or getattr(props, "pciBusId", None)
            or getattr(props, "pci", None)
        )
    if not name and hasattr(cuda, "get_device_name"):
        try:
            name = cuda.get_device_name(int(index))
        except Exception:
            name = None
    return {"name": name, "pci": pci}


def verify_pinned_device(device, pin, torch_mod):
    """Fail loudly when the visible torch device is not the chosen device."""
    index = int((pin or {}).get("torch_index") or 0)
    seen = torch_device_identity(torch_mod, index)
    want_pci = _pci_key((device or {}).get("pci"))
    seen_pci = _pci_key(seen.get("pci"))
    want_name = (device or {}).get("name")
    seen_name = seen.get("name")
    pci_ok = bool(want_pci and seen_pci and want_pci == seen_pci)
    name_ok = names_match(want_name, seen_name)
    if pci_ok or name_ok:
        return seen
    raise ValueError(
        "torch device mismatch: chose "
        f"pci={want_pci or (device or {}).get('pci')!r} "
        f"name={want_name!r}, torch index {index} sees "
        f"pci={seen_pci or seen.get('pci')!r} name={seen_name!r}")


_TORCH_AGENT_SCRIPT = """
import json
agents = []
try:
    import torch
    cuda = getattr(torch, "cuda", None)
    count = int(cuda.device_count()) if cuda is not None and cuda.is_available() else 0
    for index in range(count):
        props = cuda.get_device_properties(index)
        agents.append({
            "name": props.name,
            "arch": getattr(props, "gcnArchName", None),
            "pci": getattr(props, "pci_bus_id", None),
        })
except Exception:
    agents = []
print(json.dumps(agents))
"""


def list_torch_agents(python=None, timeout=60):
    """List torch devices in a subprocess, with visibility pins cleared."""
    env = dict(os.environ)
    for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(key, None)
    try:
        proc = subprocess.run(
            [python or sys.executable, "-c", _TORCH_AGENT_SCRIPT],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=env,
        )
    except Exception:
        return []
    lines = [
        line.strip() for line in (proc.stdout or "").splitlines()
        if line.strip().startswith("[")
    ]
    if not lines:
        return []
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError:
        return []
    return payload if isinstance(payload, list) else []


def _usable(agents):
    return bool(agents) and any(
        agent.get("name") or agent.get("pci") or agent.get("arch")
        for agent in agents
        if isinstance(agent, dict)
    )


def list_rocm_agents():
    try:
        from adapters.rocm import RocmAdapter
        listing = RocmAdapter().enumerate_devices()
        agents = listing.get("devices") or []
    except Exception:
        agents = []
    if _usable(agents):
        return agents
    return list_torch_agents()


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
