#!/usr/bin/env python3
"""Assemble the power_state_hold job bodies.

discovery job = repo power_state_hold.py + vkhost2.py + discovery main
hold job      = repo power_state_hold.py + vkhost2.py + GEMV_SPV_B64
                + hold main

The sensor/grading code is read verbatim from the repo module so the
PC job runs exactly the code the repo ships and tests cover.
"""
import base64
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.expanduser("~/workspace/repo-fix/anychip")
VK = os.path.join(HERE, "vulkan_batchA")


def read(path):
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def build():
    sensor = read(os.path.join(REPO, "power_state_hold.py"))
    vkhost = read(os.path.join(VK, "vkhost2.py"))
    gemv_b64 = base64.b64encode(
        open(os.path.join(VK, "gemv.spv"), "rb").read()).decode()

    discovery = "".join([
        "# AnyChip power_state_hold - assembled discovery job\n",
        sensor, "\n", vkhost, "\n",
        read(os.path.join(HERE, "pstate_discovery_main.py")),
    ])
    hold = "".join([
        "# AnyChip power_state_hold - assembled hold-probe job\n",
        sensor, "\n", vkhost, "\n",
        f'GEMV_SPV_B64 = "{gemv_b64}"\n',
        read(os.path.join(HERE, "pstate_hold_main.py")),
    ])
    for name, code in (("assembled_pstate_discovery.py", discovery),
                       ("assembled_pstate_hold.py", hold)):
        out = os.path.join(HERE, name)
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(code)
        print(f"wrote {out} ({len(code)} chars)")


if __name__ == "__main__":
    build()
