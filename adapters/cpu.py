"""CPU adapter: Linux /proc, /sys, cpuinfo flags, optional perf.

Windows and missing files are tolerated: unread fields stay null and
unavailable paths are recorded as walls.
"""
from __future__ import annotations

import os
import platform
import sys
import tempfile

from adapters.base import (
    Adapter,
    ok_result,
    read_text,
    run_cmd,
    wall_result,
    which,
)


def _cpuinfo_blocks(text):
    if not text:
        return []
    blocks, cur = [], {}
    for line in text.splitlines():
        if not line.strip():
            if cur:
                blocks.append(cur)
                cur = {}
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            cur[k.strip()] = v.strip()
    if cur:
        blocks.append(cur)
    return blocks


def _sys_cpu_file(cpu_index, *parts):
    path = os.path.join("/sys/devices/system/cpu", f"cpu{cpu_index}", *parts)
    text = read_text(path)
    return text.strip() if text else None


class CpuAdapter(Adapter):
    name = "cpu"
    vendor = None

    def enumerate_devices(self):
        walls = []
        identity = self._host_identity()
        if identity.get("wall"):
            walls.append(identity["wall"])
        vendor = identity.get("vendor")
        device = {
            "id": "cpu:0",
            "adapter": self.name,
            "vendor": vendor,
            "kind": "cpu",
            "index": 0,
            "arch": identity.get("arch"),
            "name": identity.get("name"),
            "sku": identity.get("name"),
        }
        return ok_result(
            adapter=self.name, vendor=vendor,
            payload={"devices": [device], "walls": walls},
            evidence=identity.get("name") or "host CPU",
        )

    def _host_identity(self):
        info = {
            "vendor": None,
            "name": None,
            "arch": platform.machine() or None,
            "flags": [],
            "logical_cpus": None,
            "wall": None,
        }
        if sys.platform.startswith("linux"):
            text = read_text("/proc/cpuinfo")
            if text is None:
                info["wall"] = self.adapter_wall(
                    "/proc/cpuinfo missing", path="/proc/cpuinfo")
            else:
                blocks = _cpuinfo_blocks(text)
                info["logical_cpus"] = len(blocks) or None
                first = blocks[0] if blocks else {}
                vendor_id = first.get("vendor_id") or first.get("CPU implementer")
                if vendor_id in ("AuthenticAMD", "AMD"):
                    info["vendor"] = "amd"
                elif vendor_id in ("GenuineIntel", "Intel"):
                    info["vendor"] = "intel"
                elif vendor_id:
                    info["vendor"] = vendor_id
                info["name"] = (first.get("model name")
                                or first.get("Processor")
                                or first.get("cpu model"))
                flags = first.get("flags") or first.get("Features") or ""
                info["flags"] = flags.split() if flags else []
        elif sys.platform.startswith("win"):
            info["name"] = platform.processor() or None
            info["vendor"] = None
        else:
            # Other Unix: try /proc anyway, then platform.
            text = read_text("/proc/cpuinfo")
            if text:
                blocks = _cpuinfo_blocks(text)
                first = blocks[0] if blocks else {}
                info["name"] = first.get("model name") or first.get("cpu model")
            if not info["name"]:
                info["name"] = platform.processor() or None
            if not info["name"]:
                info["wall"] = self.adapter_wall(
                    f"no CPU identity source on platform {sys.platform!r}",
                    path="cpuinfo")
        if not info["name"]:
            info["name"] = platform.processor() or platform.machine() or "cpu"
        return info

    def read_identity(self, device_id):
        listing = self.enumerate_devices()
        devices = listing.get("devices") or []
        if device_id not in ("cpu:0", "0", "cpu", None) and not any(
                d.get("id") == device_id for d in devices):
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason="CPU adapter enumerates a single host CPU as cpu:0",
                path="cpu",
            )
        ident = self._host_identity()
        driver = None
        firmware = None
        if sys.platform.startswith("linux"):
            firmware = (read_text("/sys/devices/system/cpu/cpu0/microcode/version")
                        or read_text("/proc/cpuinfo"))
            if firmware and "microcode" in (read_text("/proc/cpuinfo") or ""):
                for line in (read_text("/proc/cpuinfo") or "").splitlines():
                    if line.lower().startswith("microcode"):
                        firmware = line.split(":", 1)[-1].strip()
                        break
            # Kernel is the closest "driver" for a CPU.
            driver = platform.release()
        extra = {"driver": driver, "firmware": firmware}
        return ok_result(
            adapter=self.name, vendor=ident.get("vendor"), device="cpu:0",
            payload={
                "identity": {
                    "vendor": ident.get("vendor"),
                    "arch": ident.get("arch"),
                    "sku": ident.get("name"),
                    "name": ident.get("name"),
                    "firmware": firmware if isinstance(firmware, str)
                    and len(firmware) < 80 else None,
                    "driver": driver,
                    "logical_cpus": ident.get("logical_cpus"),
                },
            },
            evidence="CPU identity from OS sources",
            extra_boundary=extra,
        )

    def read_sensors(self, device_id):
        sensors = {
            "core_mhz": None,
            "temp_c": None,
            "power_w": None,
            "source": None,
        }
        walls = []
        if sys.platform.startswith("linux"):
            khz = _sys_cpu_file(0, "cpufreq", "scaling_cur_freq")
            if khz and khz.isdigit():
                sensors["core_mhz"] = int(khz) / 1000.0
                sensors["source"] = "sysfs cpufreq"
            else:
                text = read_text("/proc/cpuinfo") or ""
                for line in text.splitlines():
                    if line.lower().startswith("cpu mhz"):
                        try:
                            sensors["core_mhz"] = float(line.split(":", 1)[1])
                            sensors["source"] = "/proc/cpuinfo cpu MHz"
                        except ValueError:
                            pass
                        break
            # hwmon temps: first readable temp*_input, millidegree C.
            hwmon = "/sys/class/hwmon"
            if os.path.isdir(hwmon):
                for name in sorted(os.listdir(hwmon)):
                    tpath = os.path.join(hwmon, name, "temp1_input")
                    raw = read_text(tpath)
                    if raw and raw.strip().lstrip("-").isdigit():
                        sensors["temp_c"] = int(raw.strip()) / 1000.0
                        break
            power_path = "/sys/class/powercap/intel-rapl:0/energy_uj"
            if not os.path.isfile(power_path):
                walls.append(self.adapter_wall(
                    "CPU package power counter not readable",
                    path=power_path, device_id="cpu:0"))
        else:
            walls.append(self.adapter_wall(
                f"CPU sensors not implemented for platform {sys.platform!r}",
                path="cpu-sensors", device_id="cpu:0"))
        if sensors["core_mhz"] is None and sensors["temp_c"] is None:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device="cpu:0",
                reason="no CPU clock or temperature source readable",
                path="cpu-sensors",
            )
        rec = ok_result(
            adapter=self.name, vendor=self.vendor, device="cpu:0",
            payload={"sensors": sensors, "walls": walls},
            evidence=sensors.get("source") or "partial CPU sensors",
        )
        return rec

    def compile_and_run_probe(self, device_id, probe=None, *,
                              cflags=None, timeout=30, argv=None,
                              source_paths=None, include_dirs=None):
        cc = which("cc") or which("gcc") or which("clang")
        if not cc:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device="cpu:0",
                reason="no C compiler on PATH", path="cc",
            )
        source = probe or r"""
#include <stdio.h>
int main(void) { puts("probe_ok"); return 0; }
"""
        suffix = ".c"
        flags = list(cflags) if cflags else ["-O0"]
        extra_argv = list(argv) if argv else []
        with tempfile.TemporaryDirectory() as tmp:
            exe = os.path.join(tmp, "probe.exe" if sys.platform.startswith("win")
                               else "probe")
            cmd = [cc, *flags, "-o", exe]
            for inc in include_dirs or []:
                cmd.extend(["-I", inc])
            if source_paths:
                cmd.extend(list(source_paths))
            else:
                src = os.path.join(tmp, "probe" + suffix)
                with open(src, "w", encoding="utf-8") as fh:
                    fh.write(source)
                cmd.append(src)
            rc, out, err = run_cmd(cmd, timeout=60)
            if rc != 0:
                return wall_result(
                    adapter=self.name, vendor=self.vendor, device="cpu:0",
                    reason=f"CPU probe compile failed rc={rc}: {(err or out)[:240]}",
                    path=cc,
                )
            rc, out, err = run_cmd([exe, *extra_argv], timeout=timeout)
            if rc != 0:
                return wall_result(
                    adapter=self.name, vendor=self.vendor, device="cpu:0",
                    reason=f"CPU probe run failed rc={rc}: {(err or out)[:240]}",
                    path=exe,
                )
        return ok_result(
            adapter=self.name, vendor=self.vendor, device="cpu:0",
            payload={"probe": {"compiled": True, "ran": True,
                               "stdout": (out or "").strip(),
                               "compiler": cc}},
            evidence=f"compiled and ran with {cc}",
        )

    def list_isa(self, device_id):
        ident = self._host_identity()
        flags = list(ident.get("flags") or [])
        perf = {
            "perf_binary": which("perf"),
            "event_sources": [],
        }
        src_dir = "/sys/bus/event_source/devices"
        if os.path.isdir(src_dir):
            try:
                perf["event_sources"] = sorted(os.listdir(src_dir))
            except OSError:
                perf["event_sources"] = []
        if not flags:
            # Still report arch; flags unread is a wall alongside.
            rec = ok_result(
                adapter=self.name, vendor=ident.get("vendor"), device="cpu:0",
                payload={
                    "isa": [ident.get("arch")] if ident.get("arch") else [],
                    "flags": [],
                    "perf": perf,
                    "walls": [self.adapter_wall(
                        "CPU ISA flags unread", path="cpuinfo",
                        device_id="cpu:0")],
                },
                evidence="arch only; flags unread",
            )
            return rec
        return ok_result(
            adapter=self.name, vendor=ident.get("vendor"), device="cpu:0",
            payload={"isa": flags, "flags": flags, "perf": perf,
                     "arch": ident.get("arch")},
            evidence="CPU flags from cpuinfo",
        )
