"""First-timer entry point: flag parsing, summary files, and SHA gate. No GPU."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import anychip_cli
from anychip import firsttimer

ROOT = Path(__file__).resolve().parent.parent


def _remove_tree(path):
    path = Path(path)
    if not path.exists():
        return
    for child in sorted(path.rglob("*"), reverse=True):
        if child.is_file() or child.is_symlink():
            child.unlink()
        elif child.is_dir():
            child.rmdir()
    path.rmdir()


def test_sha_is_required(capsys):
    rc = firsttimer.main([], cwd=ROOT)
    assert rc == 2
    err = capsys.readouterr().err
    assert "--sha" in err
    assert "required" in err


def test_flag_defaults_with_required_sha():
    args = firsttimer.parse_args(["--sha", "abc123"])
    assert args.sha == "abc123"
    assert args.device is None
    assert args.no_live is False
    assert args.quick is False
    assert args.torch_python is None
    assert args.out is None
    assert args.max_cells is None
    assert args.formats is None
    assert args.deep is False
    assert args.soak is False
    assert args.list_torch is False


def test_flag_parsing_reads_every_option():
    args = firsttimer.parse_args([
        "--sha", "abc123",
        "--device", "gpu0",
        "--no-live",
        "--out", "results/first-timer/demo",
    ])
    assert args.sha == "abc123"
    assert args.device == "gpu0"
    assert args.no_live is True
    assert args.out == "results/first-timer/demo"


def test_unknown_flag_exits(capsys):
    with pytest.raises(SystemExit) as exc:
        firsttimer.parse_args(["--sha", "abc123", "--install-aiter"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "unrecognized arguments" in err


def test_first_device_prefers_short_alias():
    inventory = {
        "devices": [
            {"stable_id": "pci-a", "aliases": ["gpu0", "gfx1201"], "class": "dgpu"},
            {"stable_id": "pci-b", "aliases": ["gpu1"], "class": "dgpu"},
        ]
    }
    assert firsttimer.first_device_id(inventory) == "gpu0"


def test_first_device_prefers_dgpu_over_cpu_and_igpu():
    inventory = {
        "devices": [
            {"stable_id": "cpu:0", "aliases": ["cpu"], "class": "cpu"},
            {"stable_id": "pci-igpu", "aliases": ["igpu"], "class": "igpu"},
            {"stable_id": "pci-a", "aliases": ["gpu0", "gfx1201"], "class": "dgpu"},
        ]
    }
    assert firsttimer.first_device_id(inventory) == "gpu0"
    assert firsttimer.device_pick_warning(inventory, "gpu0") == ""


def test_summary_writer_records_pass_fail_and_skipped(tmp_path):
    steps = [
        {
            "name": "version",
            "cmd": "anychip --version",
            "exit": 0,
            "seconds": 0.2,
            "status": "pass",
            "note": "",
        },
        {
            "name": "pytest",
            "cmd": "pytest -q",
            "exit": 1,
            "seconds": 1.5,
            "status": "fail",
            "note": "step exited 1",
        },
        {
            "name": "runbook-run-live",
            "cmd": "anychip run --live --catalog planned --device gpu0",
            "exit": None,
            "seconds": None,
            "status": "skipped",
            "note": "--no-live skipped the RUNBOOK live sequence",
        },
    ]
    summary = firsttimer.build_summary(
        sha="deadbeef",
        device="gpu0",
        started="2027-01-02T00:00:00Z",
        finished="2027-01-02T00:01:00Z",
        steps=steps,
    )
    assert summary["ok"] is False
    assert summary["sha"] == "deadbeef"
    assert summary["device"] == "gpu0"
    assert [step["status"] for step in summary["steps"]] == [
        "pass", "fail", "skipped",
    ]
    firsttimer.write_summary(tmp_path, summary)
    written = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert written["steps"][1]["exit"] == 1
    assert written["steps"][2]["status"] == "skipped"
    text = (tmp_path / "SUMMARY.md").read_text(encoding="utf-8")
    assert "SHA: deadbeef" in text
    assert "Device: gpu0" in text
    assert "pytest: fail" in text
    assert "Share SUMMARY.md and summary.json with your assistant." in text


def test_sha_mismatch_stops_before_venv():
    calls = []

    def runner(cmd, cwd):
        calls.append(list(cmd))
        if cmd[:2] == ["git", "rev-parse"] and cmd[-1] == "HEAD":
            return firsttimer.CommandResult(0, "aaa\n")
        if cmd[:3] == ["git", "rev-parse", "--verify"]:
            return firsttimer.CommandResult(0, "bbb\n")
        raise AssertionError(f"unexpected command after SHA mismatch: {cmd}")

    out = ROOT / "results" / "first-timer" / "test-sha-mismatch"
    rc = firsttimer.main(
        ["--sha", "bbb", "--no-live", "--out", str(out)],
        runner=runner,
        cwd=ROOT,
    )
    assert rc == 1
    assert calls[0] == ["git", "rev-parse", "HEAD"]
    assert not any("venv" in cmd for cmd in calls)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["steps"][0]["name"] == "sha-check"
    assert summary["steps"][0]["status"] == "fail"
    assert summary["ok"] is False
    _remove_tree(out)


def test_mocked_no_live_run_records_suite_steps():
    calls = []

    def runner(cmd, cwd):
        calls.append(list(cmd))
        if cmd[:2] == ["git", "rev-parse"]:
            return firsttimer.CommandResult(0, "abc123\n")
        if cmd[-2:] == ["inventory", "--json"] or (
                len(cmd) >= 2 and cmd[1] == "inventory"):
            payload = {"devices": [
                {"stable_id": "cpu:0", "aliases": ["cpu"], "class": "cpu"},
                {"stable_id": "pci-a", "aliases": ["gpu0"], "class": "dgpu"},
            ]}
            return firsttimer.CommandResult(0, json.dumps(payload))
        if "init" in cmd:
            payload = {"chip_id": "gfx1201", "path": "chips/amd/gfx1201"}
            return firsttimer.CommandResult(0, json.dumps(payload))
        return firsttimer.CommandResult(0, "ok\n")

    out = ROOT / "results" / "first-timer" / "test-mocked-run"
    rc = firsttimer.main(
        ["--sha", "abc123", "--no-live", "--out", str(out)],
        runner=runner,
        cwd=ROOT,
    )
    assert rc == 0
    joined = [" ".join(cmd) for cmd in calls]
    assert joined[0] == "git rev-parse HEAD"
    assert any(item.endswith("-m venv .venv") for item in joined)
    assert any("deps check" in item for item in joined)
    assert any(item.endswith("--version") for item in joined)
    assert any("chip init --device gpu0 --json" in item for item in joined)
    assert any("questions stats" in item for item in joined)
    assert any(item.endswith("-m pytest -q") for item in joined)
    pytest_at = next(i for i, item in enumerate(joined) if item.endswith("-m pytest -q"))
    init_at = next(i for i, item in enumerate(joined) if "chip init" in item)
    assert pytest_at < init_at
    assert not any("run --live" in item for item in joined)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["device"] == "gpu0"
    assert summary["device_class"] == "dgpu"
    assert summary["device_note"] == ""
    assert summary["ok"] is True
    text_log = (out / "log.txt").read_text(encoding="utf-8")
    assert "device picked: gpu0" in text_log
    assert "warning:" not in text_log
    statuses = {step["name"]: step["status"] for step in summary["steps"]}
    assert statuses["runbook-run-live"] == "skipped"
    text = (out / "SUMMARY.md").read_text(encoding="utf-8")
    assert "Share SUMMARY.md and summary.json with your assistant." in text
    assert "Power: not sampled (live run skipped)" in text
    assert "Power: sampled" not in text
    assert "Duration_s:" not in text
    _remove_tree(out)


def test_explicit_cpu_pick_warns_when_dgpu_present():
    def runner(cmd, cwd):
        if cmd[:2] == ["git", "rev-parse"]:
            return firsttimer.CommandResult(0, "abc123\n")
        if cmd[-2:] == ["inventory", "--json"] or (
                len(cmd) >= 2 and cmd[1] == "inventory"):
            payload = {"devices": [
                {"stable_id": "cpu:0", "aliases": ["cpu"], "class": "cpu"},
                {"stable_id": "pci-a", "aliases": ["gpu0"], "class": "dgpu"},
            ]}
            return firsttimer.CommandResult(0, json.dumps(payload))
        if "init" in cmd:
            payload = {"chip_id": "cpu", "path": "chips/amd/cpu"}
            return firsttimer.CommandResult(0, json.dumps(payload))
        return firsttimer.CommandResult(0, "ok\n")

    out = ROOT / "results" / "first-timer" / "test-cpu-warning"
    rc = firsttimer.main(
        ["--sha", "abc123", "--device", "cpu", "--no-live", "--out", str(out)],
        runner=runner,
        cwd=ROOT,
    )
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["device"] == "cpu"
    assert summary["device_class"] == "cpu"
    assert "discrete GPU" in summary["device_note"]
    text_log = (out / "log.txt").read_text(encoding="utf-8")
    assert "device picked: cpu" in text_log
    assert "warning:" in text_log
    _remove_tree(out)


def test_rig_combo_firsttimer_picks_9070xt_without_warning(tmp_path):
    """FIXTURE DATA: 9070 XT + Raphael iGPU; default pick is the dGPU."""
    from inventory.collect import live_pci_sightings, merge_sightings

    pci_root = tmp_path / "pci"
    for pci, device, boot, vram, gtt in (
        ("0000:03:00.0", "0x744c", "0", 17163091968, 68719476736),
        ("0000:0c:00.0", "0x164e", "1", 536870912, 33285996544),
    ):
        path = pci_root / pci
        path.mkdir(parents=True)
        (path / "vendor").write_text("0x1002\n", encoding="utf-8")
        (path / "device").write_text(f"{device}\n", encoding="utf-8")
        (path / "class").write_text("0x030000\n", encoding="utf-8")
        (path / "boot_vga").write_text(f"{boot}\n", encoding="utf-8")
        (path / "mem_info_vram_total").write_text(f"{vram}\n", encoding="utf-8")
        (path / "mem_info_gtt_total").write_text(f"{gtt}\n", encoding="utf-8")
        (path / "enable").write_text("1\n", encoding="utf-8")
    sightings = live_pci_sightings(pci_root)
    sightings.extend([
        {
            "source": "cpu",
            "adapter": "cpu",
            "kind": "cpu",
            "cpu_package": 0,
            "class_signals": {"kind": "cpu", "cpu_package": 0},
        },
        {
            "source": "kfd",
            "adapter": "kfd",
            "kind": "gpu",
            "arch": "gfx1201",
            "pci": "0000:03:00.0",
            "class_signals": {"kind": "gpu", "arch": "gfx1201"},
        },
        {
            "source": "kfd",
            "adapter": "kfd",
            "kind": "gpu",
            "arch": "gfx1036",
            "pci": "0000:0c:00.0",
            "class_signals": {"kind": "gpu", "arch": "gfx1036", "kfd_apu": True},
        },
    ])
    devices = merge_sightings(sightings)
    by_arch = {d.get("arch"): d for d in devices if d.get("arch")}
    assert by_arch["gfx1201"]["class"] == "dgpu"
    assert by_arch["gfx1036"]["class"] == "igpu"
    inventory = {"devices": devices}
    picked = firsttimer.first_device_id(inventory)
    picked_dev = [
        device for device in devices
        if picked in [device.get("stable_id"), *(device.get("aliases") or [])]
    ][0]
    assert picked_dev["class"] == "dgpu"
    assert picked_dev["arch"] == "gfx1201"
    assert firsttimer.device_pick_warning(inventory, picked) == ""
    igpu = by_arch["gfx1036"]
    igpu_id = "igpu" if "igpu" in (igpu.get("aliases") or []) else igpu["stable_id"]
    assert "discrete GPU" in firsttimer.device_pick_warning(inventory, igpu_id)


def test_torch_python_flag_and_live_argv():
    args = firsttimer.parse_args([
        "--sha", "abc123",
        "--torch-python", "/opt/gpu-venv/bin/python",
    ])
    assert args.torch_python == "/opt/gpu-venv/bin/python"
    cmd = firsttimer.live_battery_argv(
        args.torch_python, device="gpu0", out="results/run-live", quick=True,
        max_cells=4, formats="fp16,fp32")
    assert cmd[:3] == ["/opt/gpu-venv/bin/python", "-m", "live_battery"]
    assert "--live" in cmd and "--quick" in cmd
    assert cmd[cmd.index("--max-cells") + 1] == "4"
    assert cmd[cmd.index("--formats") + 1] == "fp16,fp32"
    parsed = firsttimer.parse_args([
        "--sha", "abc123", "--max-cells", "4", "--formats", "fp16,fp32",
    ])
    assert parsed.max_cells == 4
    assert parsed.formats == "fp16,fp32"
    assert cmd[cmd.index("--device") + 1] == "gpu0"
    env = firsttimer.live_battery_env(ROOT, base={"PYTHONPATH": "/extra"})
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(ROOT.resolve())
    assert env["PYTHONPATH"].endswith("/extra")
    assert firsttimer.preflight_argv(args.torch_python) == [
        "/opt/gpu-venv/bin/python", "-m", "live_battery", "--preflight",
    ]


def test_torch_preflight_pass_and_fail_paths():
    from live_battery.preflight import probe_torch

    class OkCuda:
        def is_available(self):
            return True

        def device_count(self):
            return 1

        def get_device_name(self, index):
            return "AMD Radeon RX 9070 XT"

    class OkTorch:
        __version__ = "2.11.0+rocm7.2"
        version = type("V", (), {"hip": "7.2"})()
        cuda = OkCuda()

    ok = probe_torch(OkTorch())
    assert ok["ok"] is True
    assert ok["torch_version"] == "2.11.0+rocm7.2"
    assert ok["hip_version"] == "7.2"
    assert ok["device_names"] == ["AMD Radeon RX 9070 XT"]

    class NoCuda:
        def is_available(self):
            return False

    class NoTorch:
        __version__ = "2.11.0"
        version = type("V", (), {"hip": None})()
        cuda = NoCuda()

    bad = probe_torch(NoTorch())
    assert bad["ok"] is False
    assert "is_available" in (bad.get("reason") or "")


def test_firsttimer_live_uses_torch_python_and_stops_on_preflight_fail():
    calls = []

    def runner(cmd, cwd, env=None):
        calls.append({"cmd": list(cmd), "env": env})
        if cmd[:2] == ["git", "rev-parse"]:
            return firsttimer.CommandResult(0, "abc123\n")
        if cmd[-2:] == ["inventory", "--json"] or (
                len(cmd) >= 2 and cmd[1] == "inventory"):
            payload = {"devices": [
                {"stable_id": "pci-a", "aliases": ["gpu0"], "class": "dgpu"},
            ]}
            return firsttimer.CommandResult(0, json.dumps(payload))
        if "init" in cmd:
            payload = {"chip_id": "gfx1201", "path": "chips/amd/gfx1201"}
            return firsttimer.CommandResult(0, json.dumps(payload))
        if cmd[-1:] == ["--preflight"] or "--preflight" in cmd:
            report = {
                "ok": False,
                "torch_version": None,
                "hip_version": None,
                "reason": "torch import failed",
            }
            return firsttimer.CommandResult(
                2, "torch import failed\n" + json.dumps(report) + "\n")
        return firsttimer.CommandResult(0, "ok\n")

    out = ROOT / "results" / "first-timer" / "test-torch-preflight-fail"
    rc = firsttimer.main(
        ["--sha", "abc123", "--torch-python", "/opt/gpu-venv/bin/python",
         "--out", str(out)],
        runner=runner,
        cwd=ROOT,
    )
    assert rc == 1
    live_cmds = [c["cmd"] for c in calls if "live_battery" in c["cmd"]]
    assert live_cmds
    assert all(c["cmd"][0] == "/opt/gpu-venv/bin/python" for c in calls
               if "live_battery" in c["cmd"])
    assert any(c.get("env") and str(ROOT) in (c["env"].get("PYTHONPATH") or "")
               for c in calls if "live_battery" in c["cmd"])
    assert not any(c["cmd"][-2:] == ["--live", "--catalog"] or (
        "--live" in c["cmd"] and "live_battery" in c["cmd"]) for c in calls)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    statuses = {step["name"]: step["status"] for step in summary["steps"]}
    assert statuses["runbook-torch-preflight"] == "fail"
    assert statuses["runbook-run-live"] == "skipped"
    text = (out / "SUMMARY.md").read_text(encoding="utf-8")
    assert "Torch:" in text
    assert summary["ok"] is False
    assert "torch preflight failed" in text
    _remove_tree(out)


def test_firsttimer_live_preflight_pass_records_torch_fields():
    def runner(cmd, cwd, env=None):
        if cmd[:2] == ["git", "rev-parse"]:
            return firsttimer.CommandResult(0, "abc123\n")
        if cmd[-2:] == ["inventory", "--json"] or (
                len(cmd) >= 2 and cmd[1] == "inventory"):
            payload = {"devices": [
                {"stable_id": "pci-a", "aliases": ["gpu0"], "class": "dgpu"},
            ]}
            return firsttimer.CommandResult(0, json.dumps(payload))
        if "init" in cmd:
            payload = {"chip_id": "gfx1201", "path": "chips/amd/gfx1201"}
            return firsttimer.CommandResult(0, json.dumps(payload))
        if "--preflight" in cmd:
            report = {
                "ok": True,
                "torch_version": "2.11.0+rocm7.2",
                "hip_version": "7.2",
                "device_names": ["AMD Radeon RX 9070 XT"],
                "cuda_available": True,
                "device_count": 1,
            }
            return firsttimer.CommandResult(0, json.dumps(report) + "\n")
        if "live_battery" in cmd and "--live" in cmd:
            live_out = Path(cmd[cmd.index("--out") + 1])
            live_out.mkdir(parents=True, exist_ok=True)
            (live_out / "summary.json").write_text(json.dumps({
                "stage": "full",
                "counts": {"measured": 2, "emulated": 0, "skipped": 1, "wall": 0},
                "duration_s": 1.5,
                "power_samples": 6,
                "torch_version": "2.11.0+rocm7.2",
                "hip_version": "7.2",
                "device_name": "AMD Radeon RX 9070 XT",
            }) + "\n", encoding="utf-8")
            return firsttimer.CommandResult(0, "ok\n")
        return firsttimer.CommandResult(0, "ok\n")

    out = ROOT / "results" / "first-timer" / "test-torch-preflight-pass"
    rc = firsttimer.main(
        ["--sha", "abc123", "--torch-python", "/opt/gpu-venv/bin/python",
         "--out", str(out)],
        runner=runner,
        cwd=ROOT,
    )
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["torch_version"] == "2.11.0+rocm7.2"
    assert summary["hip_version"] == "7.2"
    assert summary["torch_device_name"] == "AMD Radeon RX 9070 XT"
    assert summary["counts"]["measured"] == 2
    text = (out / "SUMMARY.md").read_text(encoding="utf-8")
    assert "Torch: 2.11.0+rocm7.2" in text
    assert "HIP: 7.2" in text
    assert "Torch device: AMD Radeon RX 9070 XT" in text
    assert "emulation-todo.json" in text
    _remove_tree(out)


def test_outside_clone_prints_human_commands(tmp_path, capsys):
    rc = firsttimer.main(["--sha", "abc123", "--no-live"], cwd=tmp_path)
    assert rc == 2
    err = capsys.readouterr().err
    assert "git clone https://github.com/coryord15-ship-it/anychip.git" in err
    assert "git checkout <SHA>" in err
    assert "git rev-parse HEAD" in err
    assert "python -m anychip.firsttimer --sha <SHA>" in err


def test_firsttimer_output_folder_redacts_home_and_username():
    import getpass

    user = getpass.getuser()
    home_python = f"/home/{user}/gpu-venv/bin/python"

    def runner(cmd, cwd, env=None):
        if cmd[:2] == ["git", "rev-parse"]:
            return firsttimer.CommandResult(0, "abc123\n")
        if cmd[-2:] == ["inventory", "--json"] or (
                len(cmd) >= 2 and cmd[1] == "inventory"):
            payload = {"devices": [
                {"stable_id": "pci-a", "aliases": ["gpu0"], "class": "dgpu"},
            ]}
            return firsttimer.CommandResult(0, json.dumps(payload))
        if "init" in cmd:
            payload = {"chip_id": "gfx1201", "path": "chips/amd/gfx1201"}
            return firsttimer.CommandResult(0, json.dumps(payload))
        if "--preflight" in cmd:
            report = {
                "ok": True,
                "torch_version": "2.11.0+rocm7.2",
                "hip_version": "7.2",
                "device_names": ["AMD Radeon RX 9070 XT"],
            }
            return firsttimer.CommandResult(
                0, f"using {home_python}\n" + json.dumps(report) + "\n")
        if "live_battery" in cmd and "--live" in cmd:
            live_out = Path(cmd[cmd.index("--out") + 1])
            live_out.mkdir(parents=True, exist_ok=True)
            (live_out / "summary.json").write_text(json.dumps({
                "stage": "full",
                "counts": {"measured": 1, "emulated": 0,
                           "needs_emulation": 0, "wall": 0},
                "duration_s": 0.2,
                "power_samples": 1,
            }) + "\n", encoding="utf-8")
            return firsttimer.CommandResult(0, f"ran {home_python}\n")
        return firsttimer.CommandResult(0, f"clone python {home_python}\n")

    out = ROOT / "results" / "first-timer" / "test-redact-home"
    rc = firsttimer.main(
        ["--sha", "abc123", "--torch-python", home_python,
         "--out", str(out), "--max-cells", "1", "--formats", "fp16"],
        runner=runner,
        cwd=ROOT,
    )
    assert rc == 0
    blobs = []
    for path in out.rglob("*"):
        if path.is_file():
            blobs.append(path.read_text(encoding="utf-8", errors="replace"))
    text = "\n".join(blobs)
    assert "/home/" not in text
    assert user not in text
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    live_cmds = [
        step["cmd"] for step in summary["steps"]
        if step["name"] == "runbook-run-live"
    ]
    assert live_cmds and "--max-cells 1" in live_cmds[0]
    assert "--formats fp16" in live_cmds[0]
    _remove_tree(out)


def test_quick_preflight_failure_does_not_fail_the_run():
    def runner(cmd, cwd, env=None):
        if cmd[:2] == ["git", "rev-parse"]:
            return firsttimer.CommandResult(0, "abc123\n")
        if cmd[-2:] == ["inventory", "--json"] or (
                len(cmd) >= 2 and cmd[1] == "inventory"):
            payload = {"devices": [
                {"stable_id": "pci-a", "aliases": ["gpu0"], "class": "dgpu"},
            ]}
            return firsttimer.CommandResult(0, json.dumps(payload))
        if "init" in cmd:
            payload = {"chip_id": "gfx1201", "path": "chips/amd/gfx1201"}
            return firsttimer.CommandResult(0, json.dumps(payload))
        if "--preflight" in cmd:
            report = {"ok": False, "reason": "torch import failed"}
            return firsttimer.CommandResult(2, json.dumps(report) + "\n")
        return firsttimer.CommandResult(0, "ok\n")

    out = ROOT / "results" / "first-timer" / "test-quick-preflight"
    rc = firsttimer.main(
        ["--sha", "abc123", "--quick", "--torch-python",
         "/opt/gpu-venv/bin/python", "--out", str(out)],
        runner=runner,
        cwd=ROOT,
    )
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["ok"] is True
    _remove_tree(out)


def _write_fake_python(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    path.chmod(0o755)


def test_discover_picks_newest_gpu_torch_for_chosen_device(tmp_path, monkeypatch):
    home = tmp_path / "home"
    older = home / "torch211-venv" / "bin" / "python"
    newer = home / "torch1201-venv" / "bin" / "python"
    empty = home / "gpu-venv" / "bin" / "python"
    hidden = home / ".venv-torch57" / "bin" / "python"
    device_name = "AMD Radeon RX 9070 XT"
    for path in (older, newer, empty, hidden):
        _write_fake_python(path)
    reports = {
        str(older): {
            "ok": True, "torch_version": "2.11.0+rocm7.2", "hip_version": "7.2",
            "cuda_available": True, "device_count": 1, "device_names": [device_name],
        },
        str(newer): {
            "ok": True, "torch_version": "2.14.1+rocm7.2", "hip_version": "7.2",
            "cuda_available": True, "device_count": 1, "device_names": [device_name],
        },
        str(empty): {
            "ok": False, "torch_version": None, "hip_version": None,
            "cuda_available": False, "device_names": [],
            "reason": "torch import failed",
        },
        str(hidden): {
            "ok": True, "torch_version": "2.5.1", "hip_version": "6.2",
            "cuda_available": True, "device_count": 1,
            "device_names": ["AMD Radeon Graphics"],
        },
    }
    monkeypatch.setattr(firsttimer.Path, "home", classmethod(lambda cls: home))

    def runner(cmd, cwd, env=None, timeout=None):
        if cmd[:2] == ["git", "rev-parse"]:
            return firsttimer.CommandResult(0, "abc123\n")
        if cmd[-2:] == ["inventory", "--json"] or (
                len(cmd) >= 2 and cmd[1] == "inventory"):
            payload = {"devices": [{
                "stable_id": "pci-a",
                "aliases": ["gpu0"],
                "class": "dgpu",
                "name": device_name,
                "arch": "gfx1201",
            }]}
            return firsttimer.CommandResult(0, json.dumps(payload))
        if "init" in cmd:
            payload = {"chip_id": "gfx1201", "path": "chips/amd/gfx1201"}
            return firsttimer.CommandResult(0, json.dumps(payload))
        if "--preflight" in cmd:
            report = reports.get(cmd[0]) or {
                "ok": False, "reason": "torch import failed", "cuda_available": False,
            }
            return firsttimer.CommandResult(
                0 if report.get("ok") else 2, json.dumps(report) + "\n")
        if "live_battery" in cmd and "--live" in cmd:
            live_out = Path(cmd[cmd.index("--out") + 1])
            live_out.mkdir(parents=True, exist_ok=True)
            (live_out / "summary.json").write_text(json.dumps({
                "stage": "full",
                "counts": {"measured": 1, "emulated": 0, "needs_emulation": 0, "wall": 0},
                "duration_s": 1.25,
                "power_samples": 3,
                "torch_version": "2.14.1+rocm7.2",
                "hip_version": "7.2",
                "device_name": device_name,
            }) + "\n", encoding="utf-8")
            assert cmd[0] == str(newer)
            return firsttimer.CommandResult(0, "ok\n")
        return firsttimer.CommandResult(0, "ok\n")

    out = ROOT / "results" / "first-timer" / "test-torch-discover"
    rc = firsttimer.main(
        ["--sha", "abc123", "--out", str(out)],
        runner=runner,
        cwd=ROOT,
    )
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["torch_version"] == "2.14.1+rocm7.2"
    assert "2.14.1" in summary["torch_pick"]
    versions = {row["torch_version"] for row in summary["torch_candidates"]}
    assert {"2.14.1+rocm7.2", "2.11.0+rocm7.2", "2.5.1"} <= versions
    igpu = [
        row for row in summary["torch_candidates"]
        if row["torch_version"] == "2.5.1"
    ][0]
    assert igpu["eligible"] is False
    assert "does not include the chosen device" in igpu["why"]
    text = (out / "SUMMARY.md").read_text(encoding="utf-8")
    assert "Duration_s: 1.25" in text
    assert "Power: sampled" in text
    log = (out / "log.txt").read_text(encoding="utf-8")
    assert "torch candidates:" in log
    assert "2.11.0+rocm7.2" in log
    assert "torch1201-venv" in summary["torch_pick"] or "2.14.1" in summary["torch_pick"]
    _remove_tree(out)


def test_list_torch_prints_candidates_and_exits(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    py = home / "torch211-venv" / "bin" / "python"
    _write_fake_python(py)
    monkeypatch.setattr(firsttimer, "discover_torch_pythons", lambda **kwargs: [py])

    def runner(cmd, cwd, env=None, timeout=None):
        if cmd[0] == str(py):
            return firsttimer.CommandResult(0, json.dumps({
                "ok": True, "torch_version": "2.11.0+rocm7.2", "hip_version": "7.2",
                "cuda_available": True, "device_names": ["AMD Radeon RX 9070 XT"],
            }) + "\n")
        return firsttimer.CommandResult(2, json.dumps({
            "ok": False, "reason": "torch import failed", "cuda_available": False,
        }) + "\n")

    rc = firsttimer.main(["--list-torch"], runner=runner, cwd=tmp_path)
    assert rc == 0
    text = capsys.readouterr().out
    assert "torch candidates:" in text
    assert "2.11.0+rocm7.2" in text
    assert "picked" in text


def test_summary_power_unavailable_reason():
    text = firsttimer.render_summary_md({
        "ok": True,
        "power_samples": 0,
        "power_unavailable": "no hwmon matched PCI 0000:03:00.0",
        "counts": {},
    })
    assert "Power: unavailable: no hwmon matched PCI 0000:03:00.0" in text
    assert "Duration_s:" not in text


def test_cli_dispatches_firsttimer(monkeypatch):
    seen = {}

    def fake_main(argv=None, **kwargs):
        seen["argv"] = list(argv or [])
        return 0

    monkeypatch.setattr(firsttimer, "main", fake_main)
    rc = anychip_cli.main(["firsttimer", "--no-live", "--device", "gpu0"])
    assert rc == 0
    assert seen["argv"] == ["--no-live", "--device", "gpu0"]


def test_no_shell_entry_remains():
    assert not (ROOT / "scripts" / "firsttimer").exists()
    assert not (ROOT / "scripts" / "firsttimer.sh").exists()
    assert not (ROOT / "scripts" / "firsttimer_lib.py").exists()
