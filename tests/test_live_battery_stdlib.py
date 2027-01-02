"""Live battery must run with stdlib plus torch, without trust extras."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "fixtures" / "inventory" / "owner-rig.json"

BLOCKED = (
    "cryptography",
    "jsonschema",
    "yaml",
    "nacl",
    "requests",
    "numpy",
)


def test_trust_attribution_import_does_not_load_cryptography():
    proc = subprocess.run(
        [
            sys.executable, "-c",
            "import sys; import trust.attribution as a; "
            "assert a.normalize_pci('03:00.0') == '0000:03:00.0'; "
            "assert 'cryptography' not in sys.modules; "
            "assert 'trust.keys' not in sys.modules; "
            "assert 'trust.bundle' not in sys.modules",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_live_battery_preflight_and_one_cell_without_extra_deps(tmp_path):
    out = tmp_path / "live"
    script = tmp_path / "run_blocked.py"
    script.write_text(textwrap.dedent(f"""
        import importlib.abc
        import json
        import sys
        import types
        from pathlib import Path

        BLOCKED = {BLOCKED!r}

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in BLOCKED:
                    raise ModuleNotFoundError(
                        "blocked non-stdlib import: " + fullname)
                return None

        sys.meta_path.insert(0, Blocker())
        for name in list(sys.modules):
            if name.split(".", 1)[0] in BLOCKED:
                del sys.modules[name]

        # CI has no GPU torch. Provide a torch stand-in so the live path
        # still runs under the import blocker.
        torch = types.ModuleType("torch")
        torch.__version__ = "0.0-fixture"
        torch.float32 = "fp32"
        torch.float16 = "fp16"
        torch.bfloat16 = "bf16"
        torch.float64 = "fp64"
        torch.int8 = "int8"
        torch.float8_e4m3fn = "fp8"
        torch.float8_e5m2 = "bf8"
        version = types.ModuleType("torch.version")
        version.hip = "fixture"
        torch.version = version

        class Props:
            name = "AMD Radeon RX 9070 XT"
            gcnArchName = "gfx1201"
            pci_bus_id = "0000:03:00.0"

        class Cuda:
            def is_available(self):
                return True
            def device_count(self):
                return 1
            def get_device_name(self, index):
                return Props.name
            def get_device_properties(self, index):
                return Props()
            def synchronize(self):
                return None
            class Event:
                def __init__(self, enable_timing=False):
                    pass
                def record(self):
                    pass
                def elapsed_time(self, other):
                    return 1.0
                def synchronize(self):
                    pass

        class Tensor:
            def __init__(self, shape, dtype="fp32"):
                self.shape = shape
                self.dtype = dtype
            def stride(self):
                rows, cols = self.shape if len(self.shape) == 2 else (1, 1)
                return (cols, 1)
            def transpose(self, a, b):
                return self
            def contiguous(self):
                return self
            def to(self, dtype):
                return Tensor(self.shape, dtype)

        cuda = Cuda()
        torch.cuda = cuda
        torch.randn = lambda *a, **k: Tensor((a[0], a[1]) if len(a) > 1 else (1, 1))
        torch.randint = lambda *a, **k: Tensor(a[2] if len(a) > 2 else (1, 1))
        torch.tensor = lambda *a, **k: Tensor((1, 1))
        torch.matmul = lambda a, b: a
        torch._int_mm = lambda a, b: a
        sys.modules["torch"] = torch
        sys.modules["torch.version"] = version

        sys.path.insert(0, {str(ROOT)!r})
        import live_battery.__main__ as live

        rc = live.main(["--preflight"])
        if rc != 0:
            raise SystemExit(rc)

        out = Path({str(out)!r})
        rc = live.main([
            "--live", "--catalog", "planned", "--device", "gpu0",
            "--fixtures", {str(FIX)!r},
            "--formats", "fp16", "--max-cells", "1",
            "--out", str(out), "--job-id", "stdlib-live",
        ])
        if rc != 0:
            raise SystemExit(rc)
        summary = json.loads((out / "summary.json").read_text())
        if summary.get("device_name") != "AMD Radeon RX 9070 XT":
            raise SystemExit("missing torch device name: " + repr(summary))
        if not str(summary.get("device") or "").startswith("torch:hip:"):
            raise SystemExit("device label is not a torch backend: " + repr(summary.get("device")))
        if "gpu0" not in str(summary.get("device")):
            raise SystemExit("device label missing inventory id: " + repr(summary.get("device")))
        for name in BLOCKED:
            if name in sys.modules:
                raise SystemExit("imported blocked module " + name)
        print("stdlib-live-ok")
    """), encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "stdlib-live-ok" in proc.stdout
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["device_name"] == "AMD Radeon RX 9070 XT"
