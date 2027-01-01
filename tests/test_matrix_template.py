"""Phase 10 matrix-repo-template tests. Fixture submissions are FIXTURE DATA."""
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "matrix-repo-template"
FIX = TEMPLATE / "submissions" / "fixtures"


def test_template_docs_and_security_files_exist():
    for name in (
        "README.md", "SETUP.md", "SECURITY.md", "CONTRIBUTING.md",
        "CODEOWNERS", "LICENSE", "build_matrix.py",
    ):
        assert (TEMPLATE / name).is_file(), name
    readme = (TEMPLATE / "README.md").read_text(encoding="utf-8")
    assert "NATIVE" in readme and "EMULATED" in readme and "WALL" in readme
    assert "Apple Metal" in readme
    assert "probe, test, build, emulate" in readme
    assert "7 days" in readme or "7-day" in readme
    assert "Nothing posts without owner approval" in readme
    assert "pull_request_target" in readme
    assert "self-hosted" in readme
    setup = (TEMPLATE / "SETUP.md").read_text(encoding="utf-8")
    for needle in (
        "Branch protection",
        "Secret scanning",
        "Push protection",
        "Dependabot",
        "Private vulnerability reporting",
        "GitHub Actions",
        "force pushes",
    ):
        assert needle in setup, needle
    owners = (TEMPLATE / "CODEOWNERS").read_text(encoding="utf-8")
    assert "coryord15-ship-it" in owners
    gh_owners = (TEMPLATE / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    assert "coryord15-ship-it" in gh_owners


def test_fixture_submissions_are_labelled_and_signed():
    readme = (FIX / "README.md").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in readme
    files = sorted(FIX.glob("*.json"))
    assert files
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data.get("fixture") is True, path.name
        assert "FIXTURE DATA" in data.get("label", ""), path.name
        assert data["signature"]["alg"] == "ed25519"
        blob = json.dumps(data)
        assert "BLOCKED" not in blob
        for sample in data.get("samples") or []:
            assert "serial" not in sample
            if sample.get("serial_hash"):
                assert sample["serial_hash"].startswith("sha256:")


def test_check_submission_and_outlier_flagging():
    files = [str(p) for p in sorted(FIX.glob("*.json"))]
    proc = subprocess.run(
        [sys.executable, str(TEMPLATE / "scripts" / "check_submission.py"),
         *files],
        capture_output=True, text=True, cwd=str(TEMPLATE),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    proc = subprocess.run(
        [sys.executable, str(TEMPLATE / "scripts" / "flag_outliers.py"),
         *files],
        capture_output=True, text=True, cwd=str(TEMPLATE),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "human review" in proc.stdout
    assert "fixture-rx-9070-xt-outlier" in proc.stdout
    proc = subprocess.run(
        [sys.executable, str(TEMPLATE / "scripts" / "detect_duplicates.py"),
         *files],
        capture_output=True, text=True, cwd=str(TEMPLATE),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_build_matrix_from_fixture_submissions(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(TEMPLATE / "build_matrix.py"),
         "--include-fixtures", "--out", str(tmp_path)],
        capture_output=True, text=True, cwd=str(TEMPLATE),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    md = (tmp_path / "MATRIX.md").read_text(encoding="utf-8")
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "FIXTURE DATA" in md
    assert "FIXTURE DATA" in html
    assert "Apple Silicon (Metal)" in md
    assert "no baseline yet" in md
    assert "NATIVE" in md
    assert "EMULATED" in md
    assert "WALL" in md
    assert "NPU" in md
    summary = json.loads(proc.stdout)
    assert summary["bundles"] == 6
    assert summary["fixture"] is True


def test_tampered_fixture_fails_check(tmp_path):
    src = FIX / "rx-9070-xt-a.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    data["records"][0]["measured"] = 12345.0
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(data), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(TEMPLATE / "scripts" / "check_submission.py"),
         str(tampered)],
        capture_output=True, text=True, cwd=str(TEMPLATE),
    )
    assert proc.returncode != 0
    assert "mismatch" in proc.stdout or "FAIL" in proc.stdout


def test_workflows_yaml_and_security_rules():
    workflows = TEMPLATE / ".github" / "workflows"
    files = list(workflows.glob("*.yml"))
    assert files
    for path in files:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict), path.name
        text = path.read_text(encoding="utf-8")
        data_on = data.get("on", data.get(True)) or {}
        if isinstance(data_on, dict):
            assert "pull_request_target" not in data_on
        jobs = data.get("jobs") or {}
        for job in jobs.values():
            runs_on = job.get("runs-on")
            assert runs_on == "ubuntu-latest", path.name
        assert "ubuntu-latest" in text
        # Third-party / GitHub actions pinned to 40-char SHAs.
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("uses:"):
                ref = stripped.split("uses:", 1)[1].strip().split()[0]
                assert "@" in ref, line
                sha = ref.split("@", 1)[1]
                assert len(sha) == 40, line
                assert all(c in "0123456789abcdef" for c in sha), line
    submissions = yaml.safe_load(
        (workflows / "submissions.yml").read_text(encoding="utf-8"))
    # PyYAML 1.1 parses the key `on` as boolean True.
    trigger = submissions.get("on", submissions.get(True))
    assert "pull_request" in trigger
    assert "pull_request_target" not in trigger
    assert submissions["permissions"]["contents"] == "read"
    dependabot = yaml.safe_load(
        (TEMPLATE / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    ecosystems = {u["package-ecosystem"] for u in dependabot["updates"]}
    assert "pip" in ecosystems
    assert "github-actions" in ecosystems
    codeql = (workflows / "codeql.yml").read_text(encoding="utf-8")
    assert "github/codeql-action/init@" in codeql


def test_actionlint_if_installed():
    proc = subprocess.run(["which", "actionlint"], capture_output=True, text=True)
    if proc.returncode != 0:
        # CI installs actionlint; locally the YAML tests still cover structure.
        return
    actionlint = proc.stdout.strip()
    proc = subprocess.run(
        [actionlint, "-no-color"],
        capture_output=True, text=True,
        cwd=str(TEMPLATE),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
