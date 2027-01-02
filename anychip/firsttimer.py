"""Human-launched AnyChip first-timer run.

Launch from inside an existing clone:

    python -m anychip.firsttimer --sha <SHA>
    anychip firsttimer --sha <SHA>

The command verifies HEAD before it creates a virtual environment,
installs the package, or runs any suite command. It does not clone,
fetch, or execute code obtained during the same run.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from live_battery.hygiene import redact_obj, redact_text


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z")


def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="anychip firsttimer",
        description=(
            "Human-launched AnyChip first-timer run. "
            "Writes summary.json, SUMMARY.md, and log.txt."
        ),
    )
    parser.add_argument(
        "--sha",
        required=True,
        help="commit that HEAD must equal; required",
    )
    parser.add_argument(
        "--device",
        default=None,
        help=(
            "device id or alias (default: first discrete GPU from "
            "anychip inventory, otherwise the first listed device)"
        ),
    )
    parser.add_argument(
        "--no-live",
        action="store_true",
        help="skip the RUNBOOK live GPU sequence",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="stage-0 live pass only; default is the full measured battery",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="results directory (default: results/first-timer/<UTC timestamp>)",
    )
    parser.add_argument(
        "--max-cells",
        type=int,
        default=None,
        help="pass through to the live battery; limit how many cells run",
    )
    parser.add_argument(
        "--formats",
        default=None,
        help="pass through to the live battery; comma-separated formats",
    )
    parser.add_argument(
        "--torch-python",
        default=None,
        help=(
            "interpreter that already has torch and a GPU; "
            "default is the python that launched firsttimer when it can "
            "import torch with a GPU available"
        ),
    )
    return parser


def parse_args(argv=None):
    return build_parser().parse_args(argv)


def device_class_of(inventory, device_id):
    """Return the inventory class for a device id or alias."""
    for device in (inventory or {}).get("devices") or []:
        aliases = [str(alias) for alias in (device.get("aliases") or [])]
        ids = {str(device.get("stable_id") or ""), *aliases}
        if str(device_id) in ids:
            return device.get("class")
    return None


def discrete_gpu_present(inventory):
    return any(
        (device.get("class") == "dgpu")
        for device in (inventory or {}).get("devices") or []
    )


def device_pick_warning(inventory, device_id):
    """Warn when the picked device is a CPU or iGPU and a dGPU exists."""
    klass = device_class_of(inventory, device_id)
    if klass in ("cpu", "igpu") and discrete_gpu_present(inventory):
        return (
            f"picked device {device_id} has class {klass}, and a discrete "
            "GPU is present; pass --device with the discrete GPU id if "
            "that is the chip to measure"
        )
    return ""


def _device_alias(device):
    aliases = [str(alias) for alias in (device.get("aliases") or [])]
    for alias in ("gpu0", "gpu1", "gpu2", "igpu", "npu0", "cpu"):
        if alias in aliases:
            return alias
    stable = device.get("stable_id")
    if stable:
        return str(stable)
    if aliases:
        return aliases[0]
    raise ValueError("inventory device has no id")


def first_device_id(inventory):
    """Return a default device id, preferring a discrete GPU when present."""
    devices = list((inventory or {}).get("devices") or [])
    if not devices:
        raise ValueError("inventory listed no devices")
    for device in devices:
        if device.get("class") == "dgpu":
            return _device_alias(device)
    return _device_alias(devices[0])


def chip_fields(init_payload):
    """Read chip-id and folder path from anychip chip init --json."""
    if not isinstance(init_payload, dict):
        raise ValueError("chip init JSON is not an object")
    chip_id = init_payload.get("chip_id")
    path = init_payload.get("path")
    if not chip_id or not path:
        raise ValueError("chip init JSON missing chip_id or path")
    return str(chip_id), str(path)


def normalize_step(step):
    status = step.get("status")
    if status not in ("pass", "fail", "skipped"):
        raise ValueError(f"bad step status: {status!r}")
    return {
        "name": str(step.get("name") or ""),
        "cmd": str(step.get("cmd") or ""),
        "exit": step.get("exit"),
        "seconds": step.get("seconds"),
        "status": status,
        "note": str(step.get("note") or ""),
    }


def build_summary(*, sha, device, started, finished, steps):
    normalized = [normalize_step(step) for step in steps]
    failed = any(step["status"] == "fail" for step in normalized)
    return {
        "sha": sha,
        "device": device,
        "started": started,
        "finished": finished,
        "steps": normalized,
        "ok": not failed,
    }


def render_summary_md(summary):
    lines = [
        "AnyChip first-timer summary",
        "",
        f"SHA: {summary.get('sha')}",
        f"Device: {summary.get('device')}",
        f"Started: {summary.get('started')}",
        f"Finished: {summary.get('finished')}",
        f"Result: {'pass' if summary.get('ok') else 'fail'}",
        f"Stage: {summary.get('stage')}",
        (
            "Cells: measured {measured}, emulated {emulated}, "
            "needs-emulation {needs_emulation}, wall {wall}".format(
                **{
                    "measured": (summary.get("counts") or {}).get("measured", 0),
                    "emulated": (summary.get("counts") or {}).get("emulated", 0),
                    "needs_emulation": (summary.get("counts") or {}).get(
                        "needs_emulation",
                        (summary.get("counts") or {}).get("skipped", 0)),
                    "wall": (summary.get("counts") or {}).get("wall", 0),
                })
        ),
        "Needs emulation: formats with no native path and no verified emulation yet are listed in emulation-todo.json.",
        f"Duration_s: {summary.get('duration_s')}",
        f"Power samples: {summary.get('power_samples')}",
        f"Power: {summary.get('power_unavailable') or 'sampled'}",
        f"Torch: {summary.get('torch_version')}",
        f"HIP: {summary.get('hip_version')}",
        f"Torch device: {summary.get('torch_device_name')}",
        "",
        "Steps:",
    ]
    for step in summary.get("steps") or []:
        exit_code = step.get("exit")
        exit_text = "-" if exit_code is None else str(exit_code)
        seconds = step.get("seconds")
        seconds_text = "-" if seconds is None else str(seconds)
        lines.append(
            f"- {step.get('name')}: {step.get('status')} "
            f"(exit {exit_text}, {seconds_text} s)"
        )
        if step.get("cmd"):
            lines.append(f"  command: {step.get('cmd')}")
        if step.get("note"):
            lines.append(f"  note: {step.get('note')}")
    lines.extend([
        "",
        "Share SUMMARY.md and summary.json with your assistant.",
        "",
    ])
    return "\n".join(lines)


def write_summary(out_dir, summary):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    md_path = out / "SUMMARY.md"
    safe = redact_obj(summary)
    summary_path.write_text(
        json.dumps(safe, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(redact_text(render_summary_md(safe)), encoding="utf-8")
    return summary_path, md_path


def find_clone(start=None):
    """Return the clone root, or None when start is outside an AnyChip clone."""
    start = Path(start or Path.cwd()).resolve()
    for candidate in (start, *start.parents):
        if (candidate / "anychip_cli.py").is_file() and (candidate / ".git").exists():
            return candidate
    return None


def outside_clone_message():
    return "\n".join([
        "anychip firsttimer must run from inside an existing clone.",
        "The human runs these commands, then launches the first-timer command:",
        "  git clone https://github.com/coryord15-ship-it/anychip.git",
        "  cd anychip",
        "  git checkout <SHA>",
        "  git rev-parse HEAD",
        "  python -m anychip.firsttimer --sha <SHA>",
    ])


class CommandResult:
    def __init__(self, returncode, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout or ""
        self.stderr = stderr or ""


def run_command(cmd, cwd, env=None):
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        env=env,
    )
    return CommandResult(proc.returncode, proc.stdout, proc.stderr)


def torch_python_candidates(explicit=None, launcher=None):
    """Return the interpreter to probe, preferring an explicit path."""
    if explicit:
        return [str(explicit)]
    return [str(launcher or sys.executable)]


def live_battery_argv(torch_python, *, device, out, quick=False,
                      max_cells=None, formats=None):
    """Argument list for the live battery. No shell string."""
    cmd = [
        str(torch_python), "-m", "live_battery",
        "--live", "--catalog", "planned",
        "--device", str(device),
        "--out", str(out),
    ]
    if quick:
        cmd.append("--quick")
    if max_cells is not None:
        cmd.extend(["--max-cells", str(int(max_cells))])
    if formats:
        cmd.extend(["--formats", str(formats)])
    return cmd


def live_battery_env(repo, base=None):
    env = dict(base or os.environ)
    root = str(Path(repo).resolve())
    current = env.get("PYTHONPATH") or ""
    env["PYTHONPATH"] = root if not current else root + os.pathsep + current
    return env


def preflight_argv(torch_python):
    return [str(torch_python), "-m", "live_battery", "--preflight"]


def parse_preflight_report(text):
    report = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                report = json.loads(line)
            except json.JSONDecodeError:
                continue
    return report


def _tail(text, limit=40):
    lines = (text or "").splitlines()
    return "\n".join(lines[-limit:])


def _inside(repo, path):
    repo = Path(repo).resolve()
    path = Path(path).resolve()
    return path == repo or repo in path.parents


class FirstTimerRun:
    def __init__(self, repo, args, runner=None):
        self.repo = Path(repo)
        self.args = args
        self.runner = runner or run_command
        self.steps = []
        self.failed = False
        self.device = args.device or ""
        self.device_class = ""
        self.device_note = ""
        self.chip_id = ""
        self.chip_path = ""
        self.torch_report = {}
        self.head_sha = ""
        self.out = None
        self.log_path = None
        self.started = utc_now()

    def log(self, text):
        line = text if text.endswith("\n") else text + "\n"
        sys.stdout.write(line)
        if self.log_path is not None:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(redact_text(line))

    def record(self, name, cmd, exit_code, seconds, status, note=""):
        self.steps.append({
            "name": name,
            "cmd": redact_text(cmd),
            "exit": exit_code,
            "seconds": seconds,
            "status": status,
            "note": redact_text(note),
        })
        if status == "fail":
            self.failed = True

    def skip(self, name, cmd, note):
        self.log("")
        self.log(f"== {name} ==")
        self.log(f"skipped: {note}")
        self.record(name, cmd, None, None, "skipped", note)

    def run_step(self, name, cmd, env=None):
        display = " ".join(cmd)
        self.log("")
        self.log(f"== {name} ==")
        self.log(f"command: {display}")
        start = time.time()
        try:
            result = self.runner(cmd, self.repo, env=env)
        except TypeError:
            result = self.runner(cmd, self.repo)
        seconds = round(time.time() - start, 3)
        output = (result.stdout or "") + (result.stderr or "")
        if self.log_path is not None:
            safe_output = redact_text(output)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(safe_output)
                if safe_output and not safe_output.endswith("\n"):
                    fh.write("\n")
        self.log(f"exit: {result.returncode}")
        self.log(f"seconds: {seconds}")
        self.log("output tail:")
        tail = _tail(output)
        if tail:
            self.log(tail)
        status = "pass" if result.returncode == 0 else "fail"
        note = "" if status == "pass" else f"step exited {result.returncode}"
        self.record(name, display, result.returncode, seconds, status, note)
        return result

    def resolve_torch_python(self):
        """Pick --torch-python, or the launcher if it already has a GPU torch."""
        explicit = getattr(self.args, "torch_python", None)
        for candidate in torch_python_candidates(explicit, sys.executable):
            env = live_battery_env(self.repo)
            try:
                result = self.runner(preflight_argv(candidate), self.repo, env=env)
            except TypeError:
                result = self.runner(preflight_argv(candidate), self.repo)
            report = parse_preflight_report(
                (result.stdout or "") + "\n" + (result.stderr or ""))
            if result.returncode == 0 and report.get("ok"):
                self.torch_report = report
                return candidate
            if explicit:
                self.torch_report = report
                return candidate
        return None

    def finish(self):
        summary = build_summary(
            sha=self.head_sha,
            device=self.device,
            started=self.started,
            finished=utc_now(),
            steps=self.steps,
        )
        summary["device_class"] = self.device_class
        summary["device_note"] = self.device_note
        live_summary = {}
        if self.out is not None:
            live_path = Path(self.out) / "run-live" / "summary.json"
            if live_path.is_file():
                try:
                    live_summary = json.loads(
                        live_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    live_summary = {}
        counts = live_summary.get("counts") or {}
        summary["stage"] = live_summary.get("stage") or (
            "stage-0" if getattr(self.args, "quick", False) else (
                "skipped" if self.args.no_live else "full"))
        summary["counts"] = {
            "measured": counts.get("measured", 0),
            "emulated": counts.get("emulated", 0),
            "skipped": counts.get("skipped", 0),
            "needs_emulation": counts.get("needs_emulation", counts.get("skipped", 0)),
            "wall": counts.get("wall", 0),
        }
        summary["duration_s"] = live_summary.get("duration_s")
        summary["power_samples"] = live_summary.get("power_samples") or 0
        summary["power_unavailable"] = live_summary.get("power_unavailable")
        summary["torch_version"] = (
            live_summary.get("torch_version")
            or (self.torch_report or {}).get("torch_version"))
        summary["hip_version"] = (
            live_summary.get("hip_version")
            or (self.torch_report or {}).get("hip_version"))
        summary["torch_device_name"] = (
            live_summary.get("device_name")
            or ((self.torch_report or {}).get("device_names") or [None])[0])
        if self.out is not None:
            write_summary(self.out, summary)
            self.log("")
            self.log(f"Results: {self.out}")
        self.log("Share SUMMARY.md/summary.json with your assistant.")
        return 1 if self.failed else 0

    def verify_sha(self):
        result = self.runner(["git", "rev-parse", "HEAD"], self.repo)
        head = (result.stdout or "").strip()
        self.head_sha = head
        wanted = self.args.sha
        resolved = self.runner(
            ["git", "rev-parse", "--verify", f"{self.args.sha}^{{commit}}"],
            self.repo,
        )
        if resolved.returncode == 0 and (resolved.stdout or "").strip():
            wanted = resolved.stdout.strip()
        if result.returncode != 0 or not head or head != wanted:
            self.record(
                "sha-check",
                "git rev-parse HEAD",
                1,
                0,
                "fail",
                f"HEAD {head or '(unknown)'} does not equal --sha {wanted}",
            )
            return False
        self.record(
            "sha-check",
            "git rev-parse HEAD",
            0,
            0,
            "pass",
            f"HEAD equals {head}",
        )
        self.log(f"clone verified at {head}")
        return True

    def prepare_out(self):
        out = self.args.out or f"results/first-timer/{utc_stamp()}"
        out_path = Path(out)
        if not out_path.is_absolute():
            out_path = self.repo / out_path
        if not _inside(self.repo, out_path):
            raise ValueError(f"--out must stay inside the clone: {out}")
        out_path.mkdir(parents=True, exist_ok=True)
        self.out = out_path
        self.log_path = out_path / "log.txt"
        self.log_path.write_text("", encoding="utf-8")

    def execute(self):
        # HEAD is checked before the results directory, the venv, pip, or
        # any suite command.
        if not self.verify_sha():
            self.prepare_out()
            return self.finish()

        self.prepare_out()
        venv_python = self.repo / ".venv" / "bin" / "python"
        anychip = self.repo / ".venv" / "bin" / "anychip"

        venv = self.run_step("venv", [sys.executable, "-m", "venv", ".venv"])
        if venv.returncode != 0:
            self.skip(
                "pip-install",
                "python -m pip install -e .[dev]",
                "virtual environment was not created",
            )
            self._skip_suite("package install did not finish")
            self._live_or_skip(installed=False)
            return self.finish()

        pip = self.run_step(
            "pip-install",
            [str(venv_python), "-m", "pip", "install", "-e", ".[dev]"],
        )
        installed = pip.returncode == 0
        if not installed:
            self._skip_suite("package install did not finish")
            self._live_or_skip(installed=False)
            return self.finish()

        self.run_step("deps-check", [str(anychip), "deps", "check"])
        self.run_step("version", [str(anychip), "--version"])

        inv = self.run_step(
            "inventory",
            [str(anychip), "inventory", "--json"],
        )
        inventory = {}
        if inv.returncode == 0:
            try:
                inventory = json.loads(inv.stdout)
            except json.JSONDecodeError:
                inventory = {}
        if not self.device and inventory:
            try:
                self.device = first_device_id(inventory)
            except ValueError:
                self.device = ""
                self.log("could not read the first inventory device")
        if self.device:
            self.device_class = device_class_of(inventory, self.device) or ""
            self.device_note = device_pick_warning(inventory, self.device)
            self.log(
                f"device picked: {self.device}"
                + (f" class={self.device_class}" if self.device_class else "")
            )
            if self.device_note:
                self.log(f"warning: {self.device_note}")
            self.record(
                "device-pick",
                "anychip inventory --json",
                0,
                0,
                "pass",
                self.device_note or f"picked {self.device}",
            )

        # Tests run before chip init. chip init can add a unit folder, and
        # compare tests must stay hermetic, but the suite still runs first.
        self.run_step("questions-stats", [str(anychip), "questions", "stats"])
        self.run_step("pytest", [str(venv_python), "-m", "pytest", "-q"])

        if not self.device:
            self.skip(
                "chip-init",
                "anychip chip init --device <id>",
                "no device id was available",
            )
        else:
            init = self.run_step(
                "chip-init",
                [str(anychip), "chip", "init", "--device", self.device, "--json"],
            )
            if init.returncode == 0:
                try:
                    self.chip_id, self.chip_path = chip_fields(json.loads(init.stdout))
                except (ValueError, json.JSONDecodeError):
                    self.chip_id = ""
                    self.chip_path = ""

        self._live_or_skip(installed=True)
        return self.finish()

    def _skip_suite(self, note):
        self.skip("deps-check", "anychip deps check", note)
        self.skip("version", "anychip --version", note)
        self.skip("inventory", "anychip inventory --json", note)
        self.skip("chip-init", "anychip chip init --device <id>", note)
        self.skip("questions-stats", "anychip questions stats", note)
        self.skip("pytest", "pytest -q", note)

    def _live_or_skip(self, installed):
        anychip = str(self.repo / ".venv" / "bin" / "anychip")
        if self.args.no_live:
            note = "--no-live skipped the RUNBOOK live sequence"
            self.skip("runbook-inventory", "anychip inventory --device <id>", note)
            self.skip("runbook-plan", "anychip plan --catalog planned --device <id>", note)
            self.skip(
                "runbook-run-live",
                "anychip run --live --catalog planned --device <id>",
                note,
            )
            self.skip("runbook-verify", "anychip validate <chip-path>", note)
            self.skip("runbook-report", "anychip report <chip-id>", note)
            self.skip(
                "runbook-submit",
                "anychip submit",
                "submit is optional and this command never posts, signs, or opens a pull request",
            )
            return
        if not installed:
            note = "package install did not finish"
            self.skip("runbook-inventory", "anychip inventory --device <id>", note)
            self.skip("runbook-plan", "anychip plan --catalog planned --device <id>", note)
            self.skip(
                "runbook-run-live",
                "anychip run --live --catalog planned --device <id>",
                note,
            )
            self.skip("runbook-verify", "anychip validate <chip-path>", note)
            self.skip("runbook-report", "anychip report <chip-id>", note)
            self.skip(
                "runbook-submit",
                "anychip submit",
                "submit is optional and this command never posts, signs, or opens a pull request",
            )
            return

        if self.device:
            self.run_step(
                "runbook-inventory",
                [anychip, "inventory", "--json", "--device", self.device],
            )
            self.run_step(
                "runbook-plan",
                [
                    anychip, "plan", "--catalog", "planned", "--json",
                    "--device", self.device, "--out", str(self.out / "plan"),
                ],
            )
            # Default live path is the full measured battery. --quick
            # keeps the stage-0 validity and census pass. The battery
            # runs under --torch-python so the owner's existing torch
            # environment is used without installing into it.
            torch_python = self.resolve_torch_python()
            required = not self.args.quick
            if not torch_python:
                note = (
                    "torch preflight failed: no torch interpreter was "
                    "available; pass --torch-python with the python that "
                    "already has torch and a GPU"
                )
                self.log(note)
                if required:
                    self.record(
                        "runbook-torch-preflight",
                        "python -m live_battery --preflight",
                        2, 0, "fail", note)
                else:
                    self.skip("runbook-torch-preflight",
                              "python -m live_battery --preflight", note)
                self.skip("runbook-run-live",
                          "python -m live_battery --live", note)
            else:
                env = live_battery_env(self.repo)
                pre = self.run_step(
                    "runbook-torch-preflight",
                    preflight_argv(torch_python),
                    env=env,
                )
                report = parse_preflight_report(
                    (pre.stdout or "") + "\n" + (pre.stderr or ""))
                self.torch_report = report
                if pre.returncode != 0 or not report.get("ok"):
                    note = (
                        "torch preflight failed; pass --torch-python "
                        "with the interpreter that already has torch "
                        "and a GPU. This command does not install torch."
                    )
                    self.log(note)
                    if self.steps and self.steps[-1]["name"] == "runbook-torch-preflight":
                        self.steps[-1]["note"] = redact_text(note)
                        if self.args.quick:
                            self.steps[-1]["status"] = "skipped"
                            self.failed = any(
                                step["status"] == "fail" for step in self.steps)
                        else:
                            self.steps[-1]["status"] = "fail"
                            self.failed = True
                    self.skip(
                        "runbook-run-live",
                        "python -m live_battery --live",
                        note,
                    )
                else:
                    live_cmd = live_battery_argv(
                        torch_python,
                        device=self.device,
                        out=self.out / "run-live",
                        quick=self.args.quick,
                        max_cells=getattr(self.args, "max_cells", None),
                        formats=getattr(self.args, "formats", None),
                    )
                    self.run_step("runbook-run-live", live_cmd, env=env)
        else:
            note = "no device id was available"
            self.skip("runbook-inventory", "anychip inventory --device <id>", note)
            self.skip("runbook-plan", "anychip plan --catalog planned --device <id>", note)
            self.skip(
                "runbook-run-live",
                "anychip run --live --catalog planned --device <id>",
                note,
            )

        # CLI anychip verify needs a submission bundle. This run does not
        # create one. anychip validate is the real command that checks
        # attribution and counting_basis on the chip folder.
        if self.chip_path:
            self.run_step("runbook-verify", [anychip, "validate", self.chip_path])
        else:
            self.skip(
                "runbook-verify",
                "anychip validate <chip-path>",
                "chip init did not return a chip folder; CLI anychip verify needs a bundle path",
            )
        if self.chip_id:
            self.run_step("runbook-report", [anychip, "report", self.chip_id])
        else:
            self.skip(
                "runbook-report",
                "anychip report <chip-id>",
                "chip init did not return a chip-id",
            )
        self.skip(
            "runbook-submit",
            "anychip submit",
            "submit is optional and this command never posts, signs, or opens a pull request",
        )


def main(argv=None, *, runner=None, cwd=None):
    args = parse_args(argv)
    repo = find_clone(cwd)
    if repo is None:
        print(outside_clone_message(), file=sys.stderr)
        return 2
    run = FirstTimerRun(repo, args, runner=runner)
    try:
        return run.execute()
    except ValueError as exc:
        print(f"anychip firsttimer: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
