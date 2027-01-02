"""Background amdgpu hwmon sampler. Missing sensors stay null."""
from __future__ import annotations

import threading
import time
from pathlib import Path


def _read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _read_number(path):
    text = _read_text(path)
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def find_hwmon(root="/sys/class/hwmon", pci=None):
    """Return the hwmon directory for an amdgpu card, or None."""
    base = Path(root)
    if not base.is_dir():
        return None
    pci = (pci or "").lower()
    fallback = None
    for node in sorted(base.iterdir()):
        name = (_read_text(node / "name") or "").lower()
        if name != "amdgpu":
            continue
        if fallback is None:
            fallback = node
        device = node / "device"
        try:
            resolved = str(device.resolve()).lower()
        except OSError:
            resolved = ""
        if pci and pci in resolved:
            return node
    # A PCI address was requested. Do not fall back to another amdgpu
    # sensor, which could be the iGPU.
    if pci:
        return None
    return fallback


def read_hwmon_sample(hwmon):
    """One compact sensor sample. Missing files become null."""
    sample = {
        "t_s": time.time(),
        "power_w": None,
        "temp_c": None,
        "temp_junction_c": None,
        "sclk_mhz": None,
    }
    if hwmon is None:
        return sample
    hwmon = Path(hwmon)
    power = _read_number(hwmon / "power1_average")
    if power is None:
        power = _read_number(hwmon / "power1_input")
    if power is not None:
        # amdgpu reports microwatts.
        sample["power_w"] = power / 1_000_000.0 if power > 1000 else power
    temp = _read_number(hwmon / "temp1_input")
    if temp is not None:
        sample["temp_c"] = temp / 1000.0 if temp > 200 else temp
    junction = _read_number(hwmon / "temp2_input")
    if junction is None:
        junction = _read_number(hwmon / "temp3_input")
    if junction is not None:
        sample["temp_junction_c"] = (
            junction / 1000.0 if junction > 200 else junction)
    sclk = _read_number(hwmon / "freq1_input")
    if sclk is not None:
        sample["sclk_mhz"] = sclk / 1_000_000.0 if sclk > 10000 else sclk
    return sample


class PowerSampler:
    """Sample hwmon at about 4 Hz on a background thread."""

    def __init__(self, hwmon=None, *, hz=4.0, pci=None, hwmon_root=None):
        self.pci = pci
        self.hwmon = Path(hwmon) if hwmon else find_hwmon(
            hwmon_root or "/sys/class/hwmon", pci=pci)
        self.unavailable_reason = None
        if self.hwmon is None and pci:
            self.unavailable_reason = (
                f"no hwmon matched PCI {pci}; power was not sampled "
                "from another amdgpu sensor"
            )
        elif self.hwmon is None:
            self.unavailable_reason = "no amdgpu hwmon sensor was found"
        self.period = 1.0 / float(hz or 4.0)
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self.started = None

    def start(self):
        if self._thread is not None:
            return self
        self.started = time.time()
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="anychip-power-sampler", daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        while not self._stop.is_set():
            sample = read_hwmon_sample(self.hwmon)
            if self.started is not None:
                sample["t_s"] = round(sample["t_s"] - self.started, 4)
            self.samples.append(sample)
            self._stop.wait(self.period)

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return self.series()

    def series(self):
        return {
            "hz": round(1.0 / self.period, 3),
            "n": len(self.samples),
            "hwmon": str(self.hwmon) if self.hwmon else None,
            "power_unavailable": self.unavailable_reason,
            "samples": list(self.samples),
        }

    def average_power(self, start_s, end_s, *, min_duration_s=0.0):
        """Mean power for samples whose timestamps fall in the cell window."""
        if min_duration_s and end_s - start_s < min_duration_s:
            return None
        vals = [
            s.get("power_w") for s in self.samples
            if s.get("power_w") is not None
            and start_s <= float(s.get("t_s") or 0) <= end_s
        ]
        if not vals:
            return None
        return sum(vals) / len(vals)
