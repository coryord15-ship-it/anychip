"""ROCm adapter: wraps rocminfo, rocm-smi, and the existing doctor/checker.

ROCm-specific paths live here so later tools can talk to a device
without assuming /opt/rocm or a gfx target. Missing tools are walls.
"""
from __future__ import annotations

import os
import re
import tempfile

from adapters.base import (
    Adapter,
    ok_result,
    run_cmd,
    wall_result,
    which,
)

# Same agent parse the doctor uses (rocm_doctor.section_devices).
_AGENT_RE = re.compile(
    r"Name:\s+(gfx\d+)\s+.*?Compute Unit:\s+(\d+)", re.S)
_MARKETING_RE = re.compile(
    r"Name:\s+(gfx\d+).*?Marketing Name:\s+(.+)", re.S)
_UUID_RE = re.compile(r"Name:\s+(gfx\d+).*?Uuid:\s+(\S+)", re.S)


def _import_doctor():
    try:
        import rocm_doctor
        return rocm_doctor
    except Exception:
        return None


def _import_checker():
    try:
        import gfx_target_check2
        return gfx_target_check2
    except Exception:
        return None


def _import_psh():
    try:
        import power_state_hold
        return power_state_hold
    except Exception:
        return None


def find_rocminfo():
    for cand in ("/opt/rocm/bin/rocminfo", "/opt/rocm-7.2.4/bin/rocminfo"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return which("rocminfo")


def find_rocm_smi():
    for cand in ("/opt/rocm/bin/rocm-smi", "/opt/rocm-7.2.4/bin/rocm-smi"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return which("rocm-smi")


def find_rocm_root():
    for cand in ("/opt/rocm", "/opt/rocm-7.2.4"):
        if os.path.isdir(cand):
            return cand
    return None


def read_rocm_version():
    doctor = _import_doctor()
    root = find_rocm_root()
    if doctor and root:
        return doctor.read_rocm_version(root)
    if root:
        checker = _import_checker()
        if checker:
            ver = checker.rocm_version(root)
            return None if ver == "unknown" else ver
    return None


def read_driver_version():
    rc, out, err = run_cmd(["modinfo", "amdgpu"], timeout=15)
    text = out or err
    for line in text.splitlines():
        if line.lower().startswith("version"):
            return line.split(":", 1)[-1].strip() or None
    return None


# Published gfx1010 side-installs. Pins match GitHub release
# gfx1010-installs-rocm7.2.4. The adapter reports these; it never
# downloads them.
GFX1010_RELEASE = {
    "tag": "gfx1010-installs-rocm7.2.4",
    "url": (
        "https://github.com/coryord15-ship-it/anychip/releases/tag/"
        "gfx1010-installs-rocm7.2.4"
    ),
    "rocm": "7.2.4",
    "rocm_libraries": "a834f960",
    "recipe": "gfx1010-runner/BUILD-RECIPE.md",
    "assets": {
        "hipblaslt": {
            "name": "hipblaslt-gfx1010-install.tar.gz",
            "bytes": 73644809,
            "sha256": (
                "648812a8c8fc412f7e817dd3421a7fc63348e569c3156ad88a413aa5b037e9fd"
            ),
            "url": (
                "https://github.com/coryord15-ship-it/anychip/releases/"
                "download/gfx1010-installs-rocm7.2.4/"
                "hipblaslt-gfx1010-install.tar.gz"
            ),
        },
        "rocblas": {
            "name": "rocblas-gfx1010-install.tar.gz",
            "bytes": 12829579,
            "sha256": (
                "98d120891f0c0b82bf8f0f9b91d6c23e7a8e4ec0d9bf15fbf8b2dcb57f0db1f9"
            ),
            "url": (
                "https://github.com/coryord15-ship-it/anychip/releases/"
                "download/gfx1010-installs-rocm7.2.4/"
                "rocblas-gfx1010-install.tar.gz"
            ),
        },
    },
}


def _install_present(path):
    if not path or not os.path.isdir(path):
        return False
    return (
        os.path.isdir(os.path.join(path, "lib"))
        or os.path.isdir(os.path.join(path, "library"))
    )


def gfx1010_hipblaslt_path():
    env = os.environ.get("ANYCHIP_HIPBLASLT_GFX1010_INSTALL")
    if env:
        return os.path.expanduser(env)
    return os.path.expanduser("~/hipblaslt-gfx1010-install")


def gfx1010_rocblas_path():
    return os.path.expanduser("~/rocblas-gfx1010-install")


def gfx1010_library_status():
    """Local gfx1010 side-install status. Missing paths point at the release.

    Never downloads. CI and GPU-less machines only read the filesystem.
    """
    libraries = {}
    missing = []
    for key, path in (
        ("hipblaslt", gfx1010_hipblaslt_path()),
        ("rocblas", gfx1010_rocblas_path()),
    ):
        present = _install_present(path)
        entry = {
            "present": present,
            "path": path,
        }
        if not present:
            missing.append(key)
            entry["published"] = dict(GFX1010_RELEASE["assets"][key])
            entry["release"] = GFX1010_RELEASE["url"]
            entry["recipe"] = GFX1010_RELEASE["recipe"]
            entry["note"] = (
                "gfx1010 library path missing; published install is pinned "
                "by SHA256 and is not downloaded by this adapter"
            )
        libraries[key] = entry
    return {
        "arch": "gfx1010",
        "libraries": libraries,
        "missing": missing,
        "release": {
            "tag": GFX1010_RELEASE["tag"],
            "url": GFX1010_RELEASE["url"],
            "rocm": GFX1010_RELEASE["rocm"],
            "rocm_libraries": GFX1010_RELEASE["rocm_libraries"],
            "recipe": GFX1010_RELEASE["recipe"],
        },
    }


def parse_rocminfo_agents(text):
    """Parse rocminfo text into GPU agent dicts. CPU agents are skipped."""
    if not text:
        return []
    agents = []
    # Split on Agent N headers when present; otherwise fall back to the
    # doctor's global regex.
    blocks = re.split(r"\n\*{5,}\nAgent\s+\d+\n\*{5,}\n", text)
    if len(blocks) <= 1:
        for target, cus in _AGENT_RE.findall(text):
            agents.append({
                "arch": target,
                "cus": int(cus),
                "name": None,
                "uuid": None,
            })
        return agents
    for block in blocks:
        m = re.search(r"Name:\s+(gfx\d+)", block)
        if not m:
            continue
        arch = m.group(1)
        cus_m = re.search(r"Compute Unit:\s+(\d+)", block)
        name_m = re.search(r"Marketing Name:\s+(.+)", block)
        uuid_m = re.search(r"Uuid:\s+(\S+)", block)
        type_m = re.search(r"Device Type:\s+(\S+)", block)
        pci_m = re.search(
            r"(?:Pci Bus|PCI Bus|BDFID|Domain:Bus:Device\.Function):\s+"
            r"([0-9a-fA-F:.]+)",
            block,
        )
        agents.append({
            "arch": arch,
            "cus": int(cus_m.group(1)) if cus_m else None,
            "name": name_m.group(1).strip() if name_m else None,
            "uuid": uuid_m.group(1).strip() if uuid_m else None,
            "pci": pci_m.group(1).strip() if pci_m else None,
            "device_type": type_m.group(1).strip() if type_m else None,
        })
    return agents


def _device_id(index, arch):
    return f"rocm:{index}:{arch}"


class RocmAdapter(Adapter):
    name = "rocm"
    vendor = "amd"

    def _boundary_extra(self):
        return {
            "rocm": read_rocm_version(),
            "driver": read_driver_version(),
            "rocm_root": find_rocm_root(),
        }

    def enumerate_devices(self):
        extra = self._boundary_extra()
        rocminfo = find_rocminfo()
        walls = []
        devices = []
        if not rocminfo:
            walls.append(self.adapter_wall(
                "rocminfo not available", path="rocminfo"))
            # Fall back to the doctor's enumerator when the module loads;
            # it uses the same rocminfo paths.
            doctor = _import_doctor()
            if doctor is not None:
                try:
                    section = doctor.section_devices()
                except Exception as exc:
                    walls.append(self.adapter_wall(
                        f"rocm_doctor.section_devices failed: {exc}",
                        path="rocm_doctor.section_devices"))
                    section = None
                if section and section.get("agents"):
                    for i, agent in enumerate(section["agents"]):
                        arch = agent.get("target")
                        devices.append(self._device_from_agent(i, {
                            "arch": arch,
                            "cus": agent.get("cus"),
                            "name": None,
                            "uuid": None,
                        }))
        else:
            rc, out, err = run_cmd([rocminfo], timeout=60)
            text = out or err
            if rc != 0 and not parse_rocminfo_agents(text):
                walls.append(self.adapter_wall(
                    f"rocminfo rc={rc}: {(err or out).strip()[:200]}",
                    path=rocminfo))
            else:
                for i, agent in enumerate(parse_rocminfo_agents(text)):
                    devices.append(self._device_from_agent(i, agent))
        if not devices and not walls:
            walls.append(self.adapter_wall(
                "rocminfo enumerated no gfx agents", path="rocminfo"))
        evidence = (
            ", ".join(f"{d['arch']} ({d.get('name') or 'unnamed'})"
                      for d in devices)
            if devices else (walls[0]["reason"] if walls else "no devices")
        )
        return ok_result(
            adapter=self.name, vendor=self.vendor,
            payload={"devices": devices, "walls": walls},
            evidence=evidence, extra_boundary=extra,
        )

    def _device_from_agent(self, index, agent):
        arch = agent.get("arch")
        device = {
            "id": _device_id(index, arch),
            "adapter": self.name,
            "vendor": self.vendor,
            "kind": "gpu",
            "index": index,
            "arch": arch,
            "name": agent.get("name"),
            "sku": agent.get("name"),
            "cus": agent.get("cus"),
            "uuid": agent.get("uuid"),
            "pci": agent.get("pci"),
        }
        if not device["name"]:
            device["name_unknown_reason"] = (
                "rocminfo agent has no Marketing Name")
        if arch == "gfx1010":
            device["gfx1010_libraries"] = gfx1010_library_status()
        # gfx1151 is the ROCm LLVM target for Ryzen AI Max APUs
        # (unified / dynamic+carveout memory). Classification uses this
        # ISA id, never a marketing name.
        device_type = (agent.get("device_type") or "").strip().upper()
        if device_type == "APU":
            device["apu"] = True
            device["kfd_apu"] = True
            device["device_type"] = "APU"
        if arch == "gfx1151":
            device["memory_kind"] = "unified"
            device["unified_memory"] = True
            device["soc_unified"] = True
            device["kind"] = "soc-unified"
        elif device_type == "APU":
            device["memory_kind"] = "shared"
        return device

    def _resolve(self, device_id):
        listing = self.enumerate_devices()
        devices = listing.get("devices") or []
        for dev in devices:
            if device_id in (dev.get("id"), dev.get("arch"), str(dev.get("index"))):
                return dev, listing
        return None, listing

    def read_identity(self, device_id):
        extra = self._boundary_extra()
        dev, listing = self._resolve(device_id)
        if dev is None:
            reason = "device not enumerated by ROCm adapter"
            if listing.get("walls"):
                reason = listing["walls"][0]["reason"]
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason=reason, path="rocminfo", extra_boundary=extra,
            )
        clang = None
        root = find_rocm_root()
        checker = _import_checker()
        if checker and root:
            clang_path = checker.find_tool(
                root, "llvm/bin/clang++", "bin/clang++",
                "llvm/bin/clang", "bin/clang")
            if clang_path:
                rc, out, err = run_cmd([clang_path, "--version"], timeout=15)
                clang = (out or err).splitlines()[0] if (out or err) else clang_path
        extra = dict(extra)
        extra["clang"] = clang
        extra["driver"] = extra.get("driver") or read_driver_version()
        identity = {
            "vendor": self.vendor,
            "arch": dev.get("arch"),
            "sku": dev.get("sku") or dev.get("name"),
            "name": dev.get("name"),
            "firmware": None,
            "driver": extra.get("driver"),
            "rocm": extra.get("rocm"),
            "clang": clang,
            "cus": dev.get("cus"),
            "uuid": dev.get("uuid"),
        }
        if dev.get("arch") == "gfx1010":
            identity["gfx1010_libraries"] = gfx1010_library_status()
        return ok_result(
            adapter=self.name, vendor=self.vendor, device=dev["id"],
            payload={"identity": identity},
            evidence=f"{dev.get('arch')} identity from rocminfo",
            extra_boundary=extra,
        )

    def read_sensors(self, device_id):
        extra = self._boundary_extra()
        dev, listing = self._resolve(device_id)
        if dev is None:
            reason = "device not enumerated by ROCm adapter"
            if listing.get("walls"):
                reason = listing["walls"][0]["reason"]
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason=reason, path="rocm-smi", extra_boundary=extra,
            )
        psh = _import_psh()
        smi = find_rocm_smi()
        if psh is None and not smi:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=dev["id"],
                reason="rocm-smi not available", path="rocm-smi",
                extra_boundary=extra,
            )
        try:
            if psh is not None and smi:
                reader = psh.RocmSmiReader(rocm_smi=smi)
            elif psh is not None:
                reader = psh.RocmSmiReader()
            else:
                return wall_result(
                    adapter=self.name, vendor=self.vendor, device=dev["id"],
                    reason="power_state_hold reader not importable",
                    path="power_state_hold", extra_boundary=extra,
                )
            adapters = reader.adapters()
            index = dev.get("index") or 0
            if index >= len(adapters):
                reader.close()
                return wall_result(
                    adapter=self.name, vendor=self.vendor, device=dev["id"],
                    reason=f"rocm-smi listed {len(adapters)} adapters, "
                           f"index {index} missing",
                    path="rocm-smi", extra_boundary=extra,
                )
            act = reader.activity(index) or {}
            pwr = reader.power_w(index) or {}
            reader.close()
        except Exception as exc:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=dev["id"],
                reason=f"rocm-smi reader unavailable: {exc}",
                path="rocm-smi", extra_boundary=extra,
            )
        sensors = {
            "core_mhz": act.get("core_mhz"),
            "mem_mhz": act.get("mem_mhz"),
            "activity_pct": act.get("activity_pct"),
            "temp_c": act.get("temp_c"),
            "power_w": pwr.get("power_w"),
            "source": "rocm-smi via power_state_hold.RocmSmiReader",
        }
        if all(sensors[k] is None for k in
               ("core_mhz", "mem_mhz", "temp_c", "power_w")):
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=dev["id"],
                reason="rocm-smi returned no clock/power/temp fields",
                path="rocm-smi", extra_boundary=extra,
            )
        return ok_result(
            adapter=self.name, vendor=self.vendor, device=dev["id"],
            payload={"sensors": sensors},
            evidence="live rocm-smi reading",
            extra_boundary=extra,
        )

    def compile_and_run_probe(self, device_id, probe=None):
        extra = self._boundary_extra()
        dev, listing = self._resolve(device_id)
        if dev is None:
            reason = "device not enumerated by ROCm adapter"
            if listing.get("walls"):
                reason = listing["walls"][0]["reason"]
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason=reason, path="hipcc", extra_boundary=extra,
            )
        root = find_rocm_root()
        hipcc = None
        if root:
            for rel in ("bin/hipcc", "bin/amdclang++"):
                cand = os.path.join(root, rel)
                if os.path.isfile(cand) and os.access(cand, os.X_OK):
                    hipcc = cand
                    break
        hipcc = hipcc or which("hipcc")
        if not hipcc:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=dev["id"],
                reason="hipcc not available to compile a ROCm probe",
                path="hipcc", extra_boundary=extra,
            )
        source = probe or r"""
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void k(int* x) { if (threadIdx.x == 0) *x = 1; }
int main() {
    int *d = nullptr, h = 0;
    if (hipMalloc(&d, sizeof(int)) != hipSuccess) return 1;
    hipMemset(d, 0, sizeof(int));
    k<<<1,1>>>(d);
    if (hipDeviceSynchronize() != hipSuccess) return 1;
    hipMemcpy(&h, d, sizeof(int), hipMemcpyDeviceToHost);
    std::printf("probe_ok %d\n", h);
    return h == 1 ? 0 : 1;
}
"""
        arch = dev.get("arch") or "gfx1201"
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "probe.cpp")
            exe = os.path.join(tmp, "probe")
            with open(src, "w", encoding="utf-8") as fh:
                fh.write(source)
            rc, out, err = run_cmd(
                [hipcc, f"--offload-arch={arch}", "-o", exe, src],
                timeout=120,
            )
            if rc != 0:
                return wall_result(
                    adapter=self.name, vendor=self.vendor, device=dev["id"],
                    reason=f"hipcc compile failed rc={rc}: {(err or out)[:240]}",
                    path=hipcc, extra_boundary=extra,
                )
            rc, out, err = run_cmd([exe], timeout=60)
            if rc != 0:
                return wall_result(
                    adapter=self.name, vendor=self.vendor, device=dev["id"],
                    reason=f"probe run failed rc={rc}: {(err or out)[:240]}",
                    path=exe, extra_boundary=extra,
                )
        extra = dict(extra)
        extra["clang"] = hipcc
        return ok_result(
            adapter=self.name, vendor=self.vendor, device=dev["id"],
            payload={"probe": {"compiled": True, "ran": True,
                               "stdout": (out or "").strip()}},
            evidence="hipcc compiled and ran the probe",
            extra_boundary=extra,
        )

    def list_isa(self, device_id):
        extra = self._boundary_extra()
        dev, listing = self._resolve(device_id)
        if dev is None:
            reason = "device not enumerated by ROCm adapter"
            if listing.get("walls"):
                reason = listing["walls"][0]["reason"]
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason=reason, path="rocminfo", extra_boundary=extra,
            )
        rocminfo = find_rocminfo()
        isa = []
        if rocminfo:
            rc, out, err = run_cmd([rocminfo], timeout=60)
            text = out or err
            # Collect ISA lines that sit in the matching agent block.
            blocks = re.split(r"\n\*{5,}\nAgent\s+\d+\n\*{5,}\n", text)
            target = None
            for block in blocks:
                m = re.search(r"Name:\s+(gfx\d+)", block)
                if m and m.group(1) == dev.get("arch"):
                    target = block
                    break
            blob = target or text
            for line in blob.splitlines():
                if re.search(r"\bISA\b|amdgcn-amd-amdhsa", line, re.I):
                    isa.append(line.strip())
        if not isa and dev.get("arch"):
            isa = [dev["arch"]]
            evidence = "arch name from enumeration; rocminfo ISA lines unread"
        else:
            evidence = "ISA lines from rocminfo" if isa else "no ISA lines"
        if not isa:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=dev["id"],
                reason="no ISA information available", path="rocminfo",
                extra_boundary=extra,
            )
        return ok_result(
            adapter=self.name, vendor=self.vendor, device=dev["id"],
            payload={"isa": isa, "arch": dev.get("arch")},
            evidence=evidence, extra_boundary=extra,
        )
