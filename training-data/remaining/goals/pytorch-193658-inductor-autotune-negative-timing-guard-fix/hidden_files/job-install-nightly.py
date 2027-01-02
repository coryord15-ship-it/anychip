# Joe Link job body: fix193658-nightly-install (Dec 28, Cory's upgrade order)
# Builds an ISOLATED venv at D:\tools\fix193658-nightly-venv with a
# current-main-class Windows ROCm torch from AMD's official whl-next index
# (the same index + recipe the Dec 28 issue-#2 lane proved on this PC,
# with the gfx1201 device package instead of gfx1010):
#   rocm[device-gfx1201]==10.2.0, torch==2.15.0+rocm10.2.0, numpy, pytest
# Nothing standing is touched: no system python, no D:\tools\issue2-stock-venv,
# no D:\tools\fix193658\venv. NO GPU use in this job (import check only);
# device gates run in a later job in an idle window. Q-tip never loaded.
import json, os, subprocess, sys

VENV = r"D:\tools\fix193658-nightly-venv"
INDEX = "https://stable.repo.amd.com/rocm/whl-next/"
LOG = r"D:\tools\fix193658-nightly-install.log"


def run(cmd, timeout=1200):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    out = (r.stdout or "") + (r.stderr or "")
    with open(LOG, "a", encoding="utf-8", errors="replace") as f:
        f.write("+ " + " ".join(str(c) for c in cmd) + "\n" + out + "\n")
    return r.returncode, out


def main():
    print("PROGRESS label=fix193658-nightly-install done=0 total=4 value=venv", flush=True)
    if os.path.exists(LOG):
        os.remove(LOG)
    py = sys.executable
    print("AGENT_PYTHON", py, sys.version, flush=True)
    vpy = os.path.join(VENV, "Scripts", "python.exe")
    if not os.path.exists(vpy):
        rc, out = run([py, "-m", "venv", VENV], timeout=600)
        print("VENV_CREATE rc", rc, flush=True)
        if rc != 0:
            print("RESULT_JSON " + json.dumps({"fatal": "venv create failed", "log": LOG}))
            return
    else:
        print("VENV already exists, reusing", flush=True)

    print("PROGRESS label=fix193658-nightly-install done=1 total=4 value=pip-upgrade", flush=True)
    rc, out = run([vpy, "-m", "pip", "install", "--upgrade", "pip", "-q"], timeout=900)
    print("PIP_UPGRADE rc", rc, flush=True)

    print("PROGRESS label=fix193658-nightly-install done=2 total=4 value=install-torch", flush=True)
    specs = ["rocm[device-gfx1201]==10.2.0", "torch==2.15.0+rocm10.2.0", "numpy"]
    rc, out = run([vpy, "-m", "pip", "install", "-q", "--index-url", INDEX] + specs,
                  timeout=4200)
    if rc != 0:
        print("INSTALL primary failed rc", rc, "- retrying with PyPI as extra index", flush=True)
        rc, out = run([vpy, "-m", "pip", "install", "-q", "--index-url", INDEX,
                       "--extra-index-url", "https://pypi.org/simple"] + specs,
                      timeout=4200)
    print("INSTALL_TORCH rc", rc, flush=True)
    if rc != 0:
        print("RESULT_JSON " + json.dumps({"fatal": "torch install failed", "log": LOG}))
        return

    print("PROGRESS label=fix193658-nightly-install done=3 total=4 value=install-pytest", flush=True)
    rc, out = run([vpy, "-m", "pip", "install", "-q", "--index-url", INDEX,
                   "--extra-index-url", "https://pypi.org/simple", "pytest"],
                  timeout=1200)
    print("INSTALL_PYTEST rc", rc, flush=True)

    print("PROGRESS label=fix193658-nightly-install done=4 total=4 value=import-check", flush=True)
    probe = (
        "import json\n"
        "info = {}\n"
        "try:\n"
        "    import torch\n"
        "    info['torch'] = torch.__version__\n"
        "    info['hip'] = torch.version.hip\n"
        "except Exception as e:\n"
        "    info['torch_error'] = str(e)[:300]\n"
        "try:\n"
        "    import triton\n"
        "    info['triton'] = triton.__version__\n"
        "except Exception as e:\n"
        "    info['triton_error'] = str(e)[:200]\n"
        "try:\n"
        "    import pytest\n"
        "    info['pytest'] = pytest.__version__\n"
        "except Exception as e:\n"
        "    info['pytest_error'] = str(e)[:200]\n"
        "print('IMPORT_JSON ' + json.dumps(info))\n"
    )
    rc, out = run([vpy, "-c", probe], timeout=600)
    line = next((l for l in out.splitlines() if l.startswith("IMPORT_JSON")), None)
    print(line if line else "IMPORT probe produced no JSON; tail: " + out.strip()[-500:], flush=True)
    print("RESULT_JSON " + json.dumps({"venv": VENV, "index": INDEX,
                                      "specs": specs, "import_line": line, "log": LOG}))
    print("=== FIX193658 NIGHTLY INSTALL DONE (status=done) ===", flush=True)


main()
