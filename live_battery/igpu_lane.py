"""iGPU lane. Runs only when torch can see the gfx1036 device."""
from __future__ import annotations


def find_igpu(torch):
    if torch is None or not getattr(torch, "cuda", None) or not torch.cuda.is_available():
        return None, "no torch GPU device is visible"
    for index in range(int(torch.cuda.device_count())):
        props = torch.cuda.get_device_properties(index)
        arch = str(getattr(props, "gcnArchName", "") or getattr(props, "name", ""))
        if "gfx1036" in arch or "igpu" in arch.lower():
            return index, None
    return None, "gfx1036 iGPU is not visible to this torch build"


def run_igpu_gemm(torch, fmt="fp32", size=32):
    index, reason = find_igpu(torch)
    if index is None:
        return {
            "status": "wall",
            "coverage_status": "wall",
            "metric": None,
            "wall_reason": reason,
            "device_run": False,
            "processor": "gfx1036",
        }
    from live_battery.runner import TorchLiveRunner
    runner = TorchLiveRunner(torch_mod=torch, device_index=index)
    cell = {"id": "igpu", "format": fmt if fmt in ("fp16", "fp32", "bf16") else "fp32",
            "family": "pick_atlas", "layout": "NN"}
    outcome = dict(runner.run(cell, size=size, reps=5, stage=2))
    outcome["processor"] = "gfx1036"
    outcome["device_run"] = outcome.get("status") == "ok"
    outcome["coverage_status"] = "measured" if outcome.get("device_run") else "wall"
    return outcome
