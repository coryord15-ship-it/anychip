"""Torch preflight for the live battery. Does not install anything."""
from __future__ import annotations

import json
import sys


PREFLIGHT_HELP = (
    "Torch preflight failed. Point --torch-python at the interpreter "
    "that already has torch and a GPU, for example "
    "`python3 -m anychip.firsttimer --sha <SHA> --torch-python <venv-with-torch>/bin/python`. "
    "This command does not install torch or modify that environment."
)


def probe_torch(torch_mod=None):
    """Import torch and report version, HIP, and devices."""
    report = {
        "ok": False,
        "torch_version": None,
        "hip_version": None,
        "cuda_available": False,
        "device_count": 0,
        "device_names": [],
        "reason": None,
    }
    torch = torch_mod
    if torch is None:
        try:
            import torch as torch_mod_imported
            torch = torch_mod_imported
        except Exception as exc:
            report["reason"] = f"torch import failed: {exc}"
            return report
    report["torch_version"] = getattr(torch, "__version__", None)
    version = getattr(torch, "version", None)
    report["hip_version"] = getattr(version, "hip", None) if version else None
    cuda = getattr(torch, "cuda", None)
    try:
        available = bool(cuda is not None and cuda.is_available())
    except Exception as exc:
        report["reason"] = f"torch.cuda.is_available failed: {exc}"
        return report
    report["cuda_available"] = available
    if not available:
        report["reason"] = "torch.cuda.is_available() is false"
        return report
    try:
        count = int(cuda.device_count())
    except Exception as exc:
        report["reason"] = f"torch.cuda.device_count failed: {exc}"
        return report
    report["device_count"] = count
    names = []
    for index in range(count):
        try:
            names.append(cuda.get_device_name(index))
        except Exception:
            try:
                props = cuda.get_device_properties(index)
                names.append(getattr(props, "name", None))
            except Exception:
                names.append(None)
    report["device_names"] = names
    if count <= 0:
        report["reason"] = "torch reports zero GPU devices"
        return report
    report["ok"] = True
    return report


def format_preflight(report):
    lines = [
        f"torch: {report.get('torch_version')}",
        f"hip: {report.get('hip_version')}",
        f"cuda_available: {report.get('cuda_available')}",
        f"device_count: {report.get('device_count')}",
        "devices: " + ", ".join(
            str(name) for name in (report.get("device_names") or [])),
    ]
    if not report.get("ok"):
        lines.append(report.get("reason") or "preflight failed")
        lines.append(PREFLIGHT_HELP)
    return "\n".join(lines) + "\n"


def main(argv=None):
    report = probe_torch()
    sys.stdout.write(format_preflight(report))
    sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")
    return 0 if report.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
