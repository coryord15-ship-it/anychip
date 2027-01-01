"""Read-only enabled-unit census for GPUs and CPUs.

Readers, in fallback order for a GPU: rocminfo, KFD topology, DRM
sysfs, Vulkan shader-core properties. CPU: /proc/cpuinfo and sysfs
core/CCD maps. Missing readers record a wall. Nothing is written to
the device.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from unit_variation.common import (
    READ_ONLY_RULE,
    STANDING_RULE,
    assert_not_blocked,
    hash_serial,
    parse_int,
    read_text,
    run_cmd,
    sku_id_for_device,
    wall,
    which,
)

# Owner expectation for the live 9070 XT census. Not a claimed-spec
# field: specs/rx-9070-xt.json leaves navi_codename null because AMD's
# product pages fetched for that file do not name the die.
EXPECTATIONS = {
    "rx-9070-xt": {
        "sku_id": "rx-9070-xt",
        "die": "Navi 48",
        "enabled_cus": 64,
        "full_enablement": True,
        "note": (
            "Owner expectation: full Navi 48, 64 CUs enabled. Live census "
            "is the owner's step. AMD's product page claims 64 Compute "
            "Units. The Navi 48 name is the owner's expected die identity; "
            "specs/rx-9070-xt.json leaves navi_codename null."
        ),
    },
}

CLAIMED_UNITS = {
    "rx-9070-xt": {"kind": "gpu", "cus": 64, "unit": "CU"},
    "rx-5700-xt": {"kind": "gpu", "cus": 40, "unit": "CU"},
    "ryzen-9-9900x3d": {"kind": "cpu", "cores": 12, "threads": 24, "unit": "cores"},
}

RDNA_ARCH_PREFIXES = ("gfx10", "gfx11", "gfx12")

_ROCMINFO_CU = re.compile(r"Compute Unit:\s+(\d+)")
_ROCMINFO_SIMD = re.compile(r"SIMDs per CU:\s+(\d+)")
_ROCMINFO_SE = re.compile(r"Shader Engines:\s+(\d+)")
_ROCMINFO_SA = re.compile(r"Shader Arrs\. per Eng\.:\s+(\d+)")
_ROCMINFO_NAME = re.compile(r"Name:\s+(gfx\d+)")
_ROCMINFO_MARKETING = re.compile(r"Marketing Name:\s+(.+)")
_ROCMINFO_UUID = re.compile(r"Uuid:\s+(\S+)")

_VK_SE = re.compile(r"shaderEngineCount\s*=\s*(\d+)")
_VK_SA = re.compile(r"shaderArraysPerEngineCount\s*=\s*(\d+)")
_VK_CU_PER_SA = re.compile(r"computeUnitsPerShaderArray\s*=\s*(\d+)")
_VK_SIMD = re.compile(r"simdPerComputeUnit\s*=\s*(\d+)")


def find_rocminfo():
    for cand in ("/opt/rocm/bin/rocminfo", "/opt/rocm-7.2.4/bin/rocminfo"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return which("rocminfo")


def parse_rocminfo_census(text, *, arch=None):
    """Parse enabled CU / SE / SIMD fields from rocminfo text."""
    if not text:
        return None
    blocks = re.split(r"\n\*{5,}\nAgent\s+\d+\n\*{5,}\n", text)
    agents = []
    search_blocks = blocks if len(blocks) > 1 else [text]
    for block in search_blocks:
        name_m = _ROCMINFO_NAME.search(block)
        if not name_m:
            continue
        found_arch = name_m.group(1)
        if arch and found_arch != arch:
            continue
        uuid_m = _ROCMINFO_UUID.search(block)
        marketing_m = _ROCMINFO_MARKETING.search(block)
        cu_m = _ROCMINFO_CU.search(block)
        simd_m = _ROCMINFO_SIMD.search(block)
        se_m = _ROCMINFO_SE.search(block)
        sa_m = _ROCMINFO_SA.search(block)
        agents.append({
            "arch": found_arch,
            "name": marketing_m.group(1).strip() if marketing_m else None,
            "enabled_cus": int(cu_m.group(1)) if cu_m else None,
            "simds_per_cu": int(simd_m.group(1)) if simd_m else None,
            "shader_engines": int(se_m.group(1)) if se_m else None,
            "shader_arrays_per_engine": int(sa_m.group(1)) if sa_m else None,
            "uuid_hash": hash_serial(uuid_m.group(1)) if uuid_m else None,
            "reader": "rocminfo",
        })
    if not agents:
        return None
    return agents[0] if arch or len(agents) == 1 else {"agents": agents}


def parse_kfd_properties(text):
    props = {}
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        props[parts[0]] = parts[1]
    simd_count = parse_int(props.get("simd_count"))
    simd_per_cu = parse_int(props.get("simd_per_cu"))
    array_count = parse_int(props.get("array_count"))
    simd_arrays_per_engine = parse_int(props.get("simd_arrays_per_engine"))
    cu_per_simd_array = parse_int(props.get("cu_per_simd_array"))
    enabled_cus = None
    if simd_count is not None and simd_per_cu:
        enabled_cus = simd_count // simd_per_cu
    shader_engines = None
    if array_count is not None and simd_arrays_per_engine:
        shader_engines = array_count // simd_arrays_per_engine
    return {
        "simd_count": simd_count,
        "simd_per_cu": simd_per_cu,
        "array_count": array_count,
        "simd_arrays_per_engine": simd_arrays_per_engine,
        "cu_per_simd_array": cu_per_simd_array,
        "enabled_cus": enabled_cus,
        "shader_engines": shader_engines,
        "reader": "kfd_topology",
        "raw_keys": sorted(props),
    }


def read_kfd_nodes(kfd_root="/sys/class/kfd/kfd/topology/nodes"):
    root = Path(kfd_root)
    if not root.is_dir():
        return [], wall(
            "KFD topology nodes not readable",
            path=str(root), reader="kfd_topology")
    nodes = []
    walls = []
    for path in sorted(root.iterdir(), key=lambda p: p.name):
        props_text = read_text(path / "properties")
        if not props_text:
            continue
        parsed = parse_kfd_properties(props_text)
        name = (read_text(path / "name") or "").strip() or None
        parsed["node"] = path.name
        parsed["name"] = name
        parsed["path"] = str(path)
        # CPU nodes have simd_count 0; keep GPU nodes with CUs.
        if parsed.get("enabled_cus"):
            nodes.append(parsed)
    if not nodes:
        walls.append(wall(
            "KFD topology listed no GPU nodes with SIMD/CU counts",
            path=str(root), reader="kfd_topology"))
    return nodes, (walls[0] if walls else None)


def parse_vulkan_shader_cores(text):
    if not text:
        return None
    se = _VK_SE.search(text)
    sa = _VK_SA.search(text)
    cu_sa = _VK_CU_PER_SA.search(text)
    simd = _VK_SIMD.search(text)
    if not (se and sa and cu_sa):
        return None
    shader_engines = int(se.group(1))
    arrays = int(sa.group(1))
    cu_per = int(cu_sa.group(1))
    enabled = shader_engines * arrays * cu_per
    return {
        "shader_engines": shader_engines,
        "shader_arrays_per_engine": arrays,
        "compute_units_per_shader_array": cu_per,
        "simd_per_cu": int(simd.group(1)) if simd else None,
        "enabled_cus": enabled,
        "reader": "vulkan",
    }


def read_drm_cards(drm_root="/sys/class/drm"):
    root = Path(drm_root)
    cards = []
    if not root.is_dir():
        return cards, wall(
            "DRM sysfs not readable", path=str(root), reader="drm_sysfs")
    for path in sorted(root.iterdir()):
        if not re.fullmatch(r"card\d+", path.name):
            continue
        device = path / "device"
        vendor = (read_text(device / "vendor") or "").strip() or None
        vbios = (read_text(device / "vbios_version") or "").strip() or None
        unique = (read_text(device / "unique_id") or "").strip() or None
        cards.append({
            "card": path.name,
            "vendor": vendor,
            "device": (read_text(device / "device") or "").strip() or None,
            "vbios_version": vbios,
            "serial_hash": hash_serial(unique) if unique else None,
            "reader": "drm_sysfs",
            "path": str(device),
        })
    if not cards:
        return cards, wall(
            "no DRM card nodes found", path=str(root), reader="drm_sysfs")
    return cards, None


def _parse_cpu_list(text):
    cpus = []
    if not text:
        return cpus
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            try:
                cpus.extend(range(int(a), int(b) + 1))
            except ValueError:
                continue
        elif part.isdigit():
            cpus.append(int(part))
    return cpus


def read_cpu_census(*, cpuinfo_text=None, sys_cpu_root="/sys/devices/system/cpu"):
    walls = []
    text = cpuinfo_text
    if text is None:
        text = read_text("/proc/cpuinfo")
    if not text:
        walls.append(wall(
            "/proc/cpuinfo not readable", path="/proc/cpuinfo",
            reader="cpuinfo"))
        text = ""
    blocks = []
    cur = {}
    for line in text.splitlines():
        if not line.strip():
            if cur:
                blocks.append(cur)
                cur = {}
            continue
        if ":" in line:
            key, _, value = line.partition(":")
            cur[key.strip()] = value.strip()
    if cur:
        blocks.append(cur)
    physical = set()
    for block in blocks:
        phys = block.get("physical id")
        core = block.get("core id")
        if phys is not None and core is not None:
            physical.add((phys, core))
    logical = len(blocks) or None
    cores = len(physical) or None
    root = Path(sys_cpu_root)
    present = _parse_cpu_list(read_text(root / "present") or "")
    online = _parse_cpu_list(read_text(root / "online") or "")
    possible = _parse_cpu_list(read_text(root / "possible") or "")
    if not present and not online and sys_cpu_root == "/sys/devices/system/cpu":
        if not root.is_dir():
            walls.append(wall(
                "CPU sysfs not readable", path=str(root), reader="cpu_sysfs"))
    ccds = []
    if root.is_dir():
        seen = {}
        try:
            cpu_dirs = sorted(
                p for p in root.iterdir()
                if p.name.startswith("cpu") and p.name[3:].isdigit()
            )
        except OSError as exc:
            cpu_dirs = []
            walls.append(wall(str(exc), path=str(root), reader="cpu_sysfs"))
        for cpu_dir in cpu_dirs:
            shared = read_text(cpu_dir / "cache" / "index3" / "shared_cpu_list")
            size = read_text(cpu_dir / "cache" / "index3" / "size")
            if not shared:
                continue
            key = shared.strip()
            if key in seen:
                continue
            seen[key] = {
                "id": f"l3:{key}",
                "shared_cpu_list": key,
                "cpus": _parse_cpu_list(key),
                "l3": (size or "").strip() or None,
            }
        ccds = list(seen.values())
    if not ccds:
        walls.append(wall(
            "CCD topology needs readable L3 shared_cpu_list maps",
            path=str(root / "cpu0" / "cache" / "index3"),
            reader="cpu_sysfs"))
    fused_offline = None
    if possible and online:
        fused_offline = len(set(possible) - set(online))
    return {
        "kind": "cpu",
        "logical_cpus": logical,
        "enabled_cores": cores,
        "present_logical": len(present) or None,
        "online_logical": len(online) or None,
        "possible_logical": len(possible) or None,
        "offline_logical": fused_offline,
        "ccds": ccds,
        "enabled_ccds": len(ccds) or None,
        "reader": "cpuinfo+sysfs",
        "walls": walls,
    }


def _wgp_count(enabled_cus, arch):
    if enabled_cus is None:
        return None
    arch = str(arch or "")
    if any(arch.startswith(prefix) for prefix in RDNA_ARCH_PREFIXES):
        if enabled_cus % 2 == 0:
            return enabled_cus // 2
    return None


def _fused_off(enabled, claimed):
    if enabled is None or claimed is None:
        return {
            "readable": False,
            "fused_off": None,
            "note": (
                "fused-off count needs both an enabled census and a claimed "
                "SKU unit count"
            ),
        }
    if enabled > claimed:
        return {
            "readable": True,
            "fused_off": None,
            "note": (
                f"enabled {enabled} exceeds claimed {claimed}; "
                "fused-off left unread rather than guessed"
            ),
        }
    fused = claimed - enabled
    return {
        "readable": True,
        "fused_off": fused,
        "full_enablement": fused == 0,
        "note": (
            "enabled equals claimed SKU units; no fused-off units versus "
            "the SKU claim"
            if fused == 0
            else f"{fused} units fused off versus the SKU claim"
        ),
    }


def _pick_gpu_reader(attempts):
    for item in attempts:
        if item and item.get("enabled_cus") is not None:
            return item
    return None


def census_gpu(*, device="gfx1201", rocminfo_text=None, kfd_root=None,
               drm_root=None, vulkaninfo_text=None, live=False,
               attribution=None, hwmon_root=None, hip_devices=None):
    sku_id = sku_id_for_device(device)
    arch = {
        "rx-9070-xt": "gfx1201",
        "rx-5700-xt": "gfx1010",
    }.get(sku_id, device if str(device).startswith("gfx") else None)
    walls = []
    fallbacks = []
    readers = {}

    roc_text = rocminfo_text
    if roc_text is None and live:
        tool = find_rocminfo()
        if not tool:
            walls.append(wall(
                "rocminfo not available", path="rocminfo", reader="rocminfo"))
        else:
            rc, out, err = run_cmd([tool], timeout=60)
            roc_text = out or err
            if rc != 0 and not parse_rocminfo_census(roc_text, arch=arch):
                walls.append(wall(
                    f"rocminfo rc={rc}: {(err or out).strip()[:200]}",
                    path=tool, reader="rocminfo"))
    roc = parse_rocminfo_census(roc_text, arch=arch) if roc_text else None
    if roc and roc.get("agents"):
        roc = None
    readers["rocminfo"] = roc
    if roc_text and not roc:
        walls.append(wall(
            "rocminfo text had no matching gfx agent",
            path="rocminfo", reader="rocminfo"))

    kfd_nodes = []
    kfd_wall = None
    if kfd_root or live:
        kfd_nodes, kfd_wall = read_kfd_nodes(
            kfd_root or "/sys/class/kfd/kfd/topology/nodes")
        if kfd_wall:
            walls.append(kfd_wall)
    kfd = kfd_nodes[0] if kfd_nodes else None
    readers["kfd_topology"] = kfd

    drm_cards = []
    drm_wall = None
    if drm_root or live:
        drm_cards, drm_wall = read_drm_cards(drm_root or "/sys/class/drm")
        if drm_wall:
            walls.append(drm_wall)
    readers["drm_sysfs"] = drm_cards

    vk_text = vulkaninfo_text
    if vk_text is None and live:
        tool = which("vulkaninfo")
        if not tool:
            walls.append(wall(
                "vulkaninfo not available", path="vulkaninfo",
                reader="vulkan"))
        else:
            rc, out, err = run_cmd([tool], timeout=60)
            vk_text = out or err
            if rc != 0 and "shaderEngineCount" not in (vk_text or ""):
                walls.append(wall(
                    f"vulkaninfo rc={rc}: {(err or out).strip()[:200]}",
                    path=tool, reader="vulkan"))
    vk = parse_vulkan_shader_cores(vk_text) if vk_text else None
    readers["vulkan"] = vk
    if vk_text and not vk:
        walls.append(wall(
            "vulkaninfo did not expose shaderEngineCount / "
            "computeUnitsPerShaderArray",
            path="vulkaninfo", reader="vulkan"))

    chosen = _pick_gpu_reader([roc, kfd, vk])
    if roc is None and chosen is not None:
        fallbacks.append({
            "from": "rocminfo",
            "to": chosen.get("reader"),
            "reason": "rocminfo path missing or unread; fallback reader used",
        })
    elif roc is None and kfd is None and vk is None:
        fallbacks.append({
            "from": "rocminfo",
            "to": None,
            "reason": (
                "no legitimate CU reader succeeded; wall recorded. "
                "A missing native path is a candidate for a Phase 4 "
                "fix-pack draft; nothing posts without owner approval."
            ),
        })

    enabled_cus = chosen.get("enabled_cus") if chosen else None
    shader_engines = None
    if chosen:
        shader_engines = chosen.get("shader_engines")
    if shader_engines is None and roc:
        shader_engines = roc.get("shader_engines")
    if shader_engines is None and kfd:
        shader_engines = kfd.get("shader_engines")
    if shader_engines is None and vk:
        shader_engines = vk.get("shader_engines")

    claimed = (CLAIMED_UNITS.get(sku_id) or {}).get("cus")
    fused = _fused_off(enabled_cus, claimed)
    drm0 = None
    attribution_verdict = None
    try:
        from trust.attribution import (
            MISMATCH,
            build_inventory,
            check_attribution,
            drm_card_name,
        )
        inventory = build_inventory(
            drm_root=drm_root or "/sys/class/drm",
            hwmon_root=hwmon_root or "/sys/class/hwmon",
            hip_devices=hip_devices,
        )
        if attribution:
            attribution_verdict = check_attribution(attribution, inventory)
            if not attribution_verdict.get("ok"):
                walls.append(wall(
                    MISMATCH,
                    path="attribution",
                    reader="attribution"))
                rec_status_mismatch = True
            else:
                rec_status_mismatch = False
                matched = drm_card_name(
                    (attribution_verdict.get("device") or {}).get("drm_card"))
                for card in drm_cards:
                    if card.get("card") == matched:
                        drm0 = card
                        break
        else:
            rec_status_mismatch = False
            if len(inventory.get("devices") or []) > 1 and live:
                # Multiple cards: do not silently take the first AMD node.
                walls.append(wall(
                    "multiple DRM cards present; pass attribution "
                    "(hwmon, PCI, HIP index, DRM card) before stamping",
                    path="attribution",
                    reader="attribution"))
    except Exception:
        rec_status_mismatch = False
        inventory = {"devices": []}
    if drm0 is None:
        for card in drm_cards:
            if (card.get("vendor") or "").lower() in ("0x1002", "1002"):
                drm0 = card
                break
        if drm0 is None and drm_cards:
            drm0 = drm_cards[0]

    rec = {
        "schema": 1,
        "kind": "gpu",
        "sku_id": sku_id,
        "device": device,
        "arch": arch or (roc or {}).get("arch"),
        "status": "ok" if enabled_cus is not None else "wall",
        "enabled_cus": enabled_cus,
        "enabled_wgps": _wgp_count(enabled_cus, arch or (roc or {}).get("arch")),
        "enabled_ses": shader_engines,
        "total_cus": None,
        "total_note": (
            "Total silicon CU count is recorded only when a reader exposes "
            "a max/total distinct from the enabled count. Drivers typically "
            "report enabled units; unread total stays null."
        ),
        "claimed_cus": claimed,
        "fused_off": fused,
        "reader_used": None if not chosen else chosen.get("reader"),
        "readers": {
            "rocminfo": roc,
            "kfd_topology": kfd,
            "vulkan": vk,
            "drm_sysfs": drm0,
        },
        "serial_hash": (
            (drm0 or {}).get("serial_hash")
            or (roc or {}).get("uuid_hash")
        ),
        "bios_version": (drm0 or {}).get("vbios_version"),
        "attribution": attribution_verdict,
        "walls": walls,
        "fallbacks": fallbacks,
        "expectation": EXPECTATIONS.get(sku_id),
        "read_only": True,
        "read_only_rule": READ_ONLY_RULE,
        "standing_rule": STANDING_RULE,
        "emulation_path": {
            "needed": enabled_cus is None,
            "fixpack": "DRAFT - NOT POSTED",
            "approval": "nothing posts without owner approval",
            "note": (
                "If every CU reader walls, a fallback or emulation reader "
                "is a Phase 4 fix-pack candidate for the relevant upstream "
                "repo. This run does not post it."
            ),
        },
    }
    if rec_status_mismatch:
        rec["status"] = "wall"
        rec["wall_reason"] = "attribution mismatch"
    elif rec["status"] == "wall":
        rec["wall_reason"] = (
            "no read-only CU reader returned an enabled count"
        )
    return assert_not_blocked(rec, "census")


def census_cpu(*, device="9900x3d", cpuinfo_text=None, sys_cpu_root=None,
               live=False):
    sku_id = sku_id_for_device(device)
    kwargs = {}
    if cpuinfo_text is not None:
        kwargs["cpuinfo_text"] = cpuinfo_text
    if sys_cpu_root is not None:
        kwargs["sys_cpu_root"] = sys_cpu_root
    raw = read_cpu_census(**kwargs)
    claimed = CLAIMED_UNITS.get(sku_id) or {}
    fused = _fused_off(raw.get("enabled_cores"), claimed.get("cores"))
    rec = {
        "schema": 1,
        "kind": "cpu",
        "sku_id": sku_id,
        "device": device,
        "status": "ok" if raw.get("enabled_cores") is not None else "wall",
        "enabled_cores": raw.get("enabled_cores"),
        "enabled_threads": raw.get("logical_cpus"),
        "enabled_ccds": raw.get("enabled_ccds"),
        "ccds": raw.get("ccds"),
        "online_logical": raw.get("online_logical"),
        "possible_logical": raw.get("possible_logical"),
        "offline_logical": raw.get("offline_logical"),
        "claimed_cores": claimed.get("cores"),
        "claimed_threads": claimed.get("threads"),
        "fused_off": fused,
        "reader_used": raw.get("reader"),
        "walls": raw.get("walls") or [],
        "fallbacks": [],
        "expectation": None,
        "read_only": True,
        "read_only_rule": READ_ONLY_RULE,
        "standing_rule": STANDING_RULE,
        "emulation_path": {
            "needed": raw.get("enabled_cores") is None,
            "fixpack": "DRAFT - NOT POSTED",
            "approval": "nothing posts without owner approval",
        },
    }
    if rec["status"] == "wall":
        rec["wall_reason"] = "CPU core census unread"
        rec["fallbacks"].append({
            "from": "cpuinfo",
            "to": "cpu_sysfs",
            "reason": "cpuinfo unread; sysfs present/online is the fallback",
        })
    return assert_not_blocked(rec, "census")


def census_device(device, **kwargs):
    sku_id = sku_id_for_device(device)
    if sku_id == "ryzen-9-9900x3d" or str(device).lower() in (
            "cpu", "9900x3d", "ryzen-9-9900x3d"):
        cpu_keys = ("cpuinfo_text", "sys_cpu_root", "live")
        return census_cpu(
            device=device,
            **{k: kwargs[k] for k in cpu_keys if k in kwargs})
    gpu_keys = (
        "rocminfo_text", "kfd_root", "drm_root", "vulkaninfo_text", "live",
        "attribution", "hwmon_root", "hip_devices")
    return census_gpu(
        device=device,
        **{k: kwargs[k] for k in gpu_keys if k in kwargs})


def resolve_fixture_payload(payload, *, base_dir=None):
    """Load sidecar fixture dumps named by *_file / relative roots."""
    payload = dict(payload or {})
    base = Path(base_dir) if base_dir else None

    def _resolve(rel):
        if not rel:
            return None
        path = Path(rel)
        if not path.is_absolute() and base is not None:
            path = base / path
        return path

    if payload.get("rocminfo_file") and not payload.get("rocminfo"):
        path = _resolve(payload["rocminfo_file"])
        payload["rocminfo"] = read_text(path) if path else None
    if payload.get("vulkaninfo_file") and not payload.get("vulkaninfo"):
        path = _resolve(payload["vulkaninfo_file"])
        payload["vulkaninfo"] = read_text(path) if path else None
    if payload.get("cpuinfo_file") and not payload.get("cpuinfo"):
        path = _resolve(payload["cpuinfo_file"])
        payload["cpuinfo"] = read_text(path) if path else None
    for key in ("kfd_root", "drm_root", "sys_cpu_root"):
        if payload.get(key):
            path = _resolve(payload[key])
            payload[key] = str(path) if path else payload[key]
    return payload


def score_census_fixture(payload, *, base_dir=None):
    """Run the census against fixture dumps. Does not touch live devices."""
    payload = resolve_fixture_payload(payload, base_dir=base_dir)
    device = payload.get("device") or payload.get("sku_id") or "gfx1201"
    rec = census_device(
        device,
        rocminfo_text=payload.get("rocminfo"),
        kfd_root=payload.get("kfd_root"),
        drm_root=payload.get("drm_root"),
        vulkaninfo_text=payload.get("vulkaninfo"),
        cpuinfo_text=payload.get("cpuinfo"),
        sys_cpu_root=payload.get("sys_cpu_root"),
        live=False,
    )
    rec["fixture"] = True
    rec["label"] = payload.get("label") or (
        "FIXTURE DATA - not a real measurement")
    return rec
