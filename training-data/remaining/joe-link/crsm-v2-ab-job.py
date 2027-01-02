# combined-launcher.py -- runs the combined grid+cache test
# under the ROCm venv Python (the live agent's own Python has
# no torch). Payload is base64-embedded; see build_combined.py.
import subprocess
import sys

VENV_PY = (r"D:\YourProject\gpu-driver-research\windows"
           r"\venv-rocm10\Scripts\python.exe")
PAYLOAD_PATH = r"~\AppData\Local\Temp\combined_payload.py"
B64 = "TRAINING_PAYLOAD payloads/21d74318463e8bde.b64.txt"


def main():
    import base64
    with open(PAYLOAD_PATH, "wb") as f:
        f.write(base64.b64decode(B64))
    print(f"payload written: {PAYLOAD_PATH}", flush=True)
    rc = subprocess.call([VENV_PY, PAYLOAD_PATH])
    print(f"COMBINED EXIT: {rc}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
