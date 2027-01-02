"""Optional GPU clock pin for the census. Never calls sudo."""
from __future__ import annotations

import shutil
import subprocess


def _run(args):
    return subprocess.run(
        args, capture_output=True, text=True, timeout=20)


def read_perf_level():
    exe = shutil.which("rocm-smi")
    if not exe:
        return None, "rocm-smi is not on PATH"
    try:
        proc = _run([exe, "--showperflevel"])
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    text = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    if proc.returncode != 0:
        return None, text or f"rocm-smi --showperflevel exited {proc.returncode}"
    return text, None


def pin_clocks_high():
    """Set perf level high. Does not retry with sudo."""
    exe = shutil.which("rocm-smi")
    if not exe:
        return {"pinned": False, "reason": "rocm-smi is not on PATH", "perf_level": None}
    before, before_reason = read_perf_level()
    try:
        proc = _run([exe, "--setperflevel", "high"])
    except Exception as exc:
        return {
            "pinned": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "perf_level": before,
            "sudo": False,
        }
    text = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    after, after_reason = read_perf_level()
    if proc.returncode != 0:
        return {
            "pinned": False,
            "reason": text or f"rocm-smi --setperflevel high exited {proc.returncode}",
            "perf_level": after or before,
            "sudo": False,
        }
    return {
        "pinned": True,
        "reason": None,
        "perf_level": after or "high",
        "previous_perf_level": before,
        "previous_reason": before_reason or after_reason,
        "sudo": False,
    }


def restore_perf_level_auto():
    exe = shutil.which("rocm-smi")
    if not exe:
        return {"restored": False, "reason": "rocm-smi is not on PATH"}
    try:
        proc = _run([exe, "--setperflevel", "auto"])
    except Exception as exc:
        return {"restored": False, "reason": f"{type(exc).__name__}: {exc}"}
    text = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    if proc.returncode != 0:
        return {
            "restored": False,
            "reason": text or f"rocm-smi --setperflevel auto exited {proc.returncode}",
        }
    level, reason = read_perf_level()
    return {"restored": True, "reason": reason, "perf_level": level}
